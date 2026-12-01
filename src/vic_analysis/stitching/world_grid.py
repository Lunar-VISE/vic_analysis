import shutil
from pathlib import Path
from typing import Literal, NamedTuple, Self

import numpy as np
import xarray as xr
from astropy.io import fits
from pydantic import BaseModel
from scipy.spatial import KDTree

from vic_analysis.detector_specs import FILTER_SIZE, NUM_DARK_ROWS
from vic_analysis.median_tracker import ExactMedianTracker
from vic_analysis.stitching.detector_model import VIC_WHOLE_FRAME, DetectorRegion
from vic_analysis.stitching.geometric_image import GeometricImage
from vic_analysis.stitching.spatial_utilities import ExtentPolygon
from vic_analysis.stitching.vic_model import LVVIC, ProjectionType
from vic_analysis.stitching.writers.uniform_grid_writer import UniformGridWriter
from vic_analysis.stitching.writers.world_image_writer import WorldImageWriter


class GridSize(NamedTuple):
    zmin: float
    zmax: float
    xmin: float
    xmax: float
    zsize: int
    xsize: int


def get_grid_size(point_cloud: xr.DataArray, spacing: float) -> GridSize:
    xmin, zmin = point_cloud.min(dim="observation").values[[0, 2]]
    xmax, zmax = point_cloud.max(dim="observation").values[[0, 2]]

    zsize = (zmax - zmin) / spacing
    xsize = (xmax - xmin) / spacing

    return GridSize(zmin, zmax, xmin, xmax, int(zsize), int(xsize))


class WorldGridMetadata(BaseModel):
    median_distance: float = 0.0
    npoints: int = 0
    nimages: int = 0

    @classmethod
    def from_json(cls, fp: Path | str) -> Self:
        with open(fp, "r") as f:
            return cls.model_validate_json(f.read())

    def to_json(self, fp: Path | str) -> None:
        with open(Path(fp), "w") as f:
            f.write(self.model_dump_json(indent=2))


class WorldGrid:
    """A disk-backed grid whose full data arrays are loaded only on access."""

    _chunk_size = int(1e6)

    def __init__(
        self, name: str, storage_directory: Path | str, overwrite: bool = False
    ) -> None:
        self.name = name

        self.file = Path(storage_directory, name, "pointcloud.zarr")
        self.polygon_directory = Path(storage_directory, name, "polygons")
        self.meta_file = Path(storage_directory, name, "meta.json")
        self.ugrid_file = Path(storage_directory, name, "ugrid.zarr")

        self.writer: WorldImageWriter = WorldImageWriter(self.file)
        self.polygons: list[ExtentPolygon] = []
        self.meta = WorldGridMetadata()

        self._validate_files(overwrite)

        self.median_tracker = ExactMedianTracker(self.meta.median_distance)
        self.uniform_grid_writer = UniformGridWriter(self.ugrid_file)

    def _validate_files(self, overwrite: bool) -> None:
        if not self.file.exists():
            self.writer.create()
            self.polygon_directory.mkdir(parents=True, exist_ok=True)
            return

        if not self.file.is_dir():
            raise ValueError("File path must not be an existing file.")

        if overwrite:
            shutil.rmtree(self.polygon_directory)
            self.polygon_directory.mkdir(parents=True)
            self.writer.create(overwrite)
            self.meta = WorldGridMetadata()
            self.meta.to_json(self.meta_file)
        else:
            self.meta = WorldGridMetadata.from_json(self.meta_file)
            for i in self.polygon_directory.glob("*.json"):
                self.polygons.append(ExtentPolygon.from_json(i))

    def add_vic_image(
        self,
        vic: LVVIC,
        detector_image: np.ndarray,
        starting_column: int,
        projection_plane_distance: float,
        projection_type: ProjectionType,
        width: int = FILTER_SIZE[1],
        height: int = FILTER_SIZE[0],
    ) -> None:
        region = DetectorRegion(starting_column, height, width, NUM_DARK_ROWS)
        geoimg = GeometricImage.from_image(detector_image, detector_region=region)

        # Ray-traces uniform pixels to non-uniform 2D space
        camera_view = vic.image_to_space(
            geoimg, projection_plane_distance, projection_type
        )
        cam_tree = KDTree(camera_view)
        pixel_distances, _ = cam_tree.query(camera_view, k=[2])
        self.median_tracker.add(pixel_distances)

        poly = vic.get_flat_image_extent(
            VIC_WHOLE_FRAME, projection_plane_distance, fc=(0, 0, 0, 0), ec="k"
        )
        poly.to_json(self.polygon_directory / f"poly{self.nimages:04d}")

        self.writer.stage(camera_view, "point_cloud")
        self.writer.stage(pixel_distances.squeeze(), "pixel_distances")
        self.writer.stage(geoimg.values.squeeze(), "pixel_values")
        self.writer.append()

        self.meta.npoints += pixel_distances.size
        self.meta.nimages += 1
        self.meta.median_distance = self.median_tracker.median
        self.meta.to_json(self.meta_file)

        self.meta.median_distance = self.median_tracker.median
        self.meta.to_json(self.meta_file)

    def set_grid(self):
        grid_size = get_grid_size(self.point_cloud, self.median_distance)
        self.uniform_grid_writer.set_grid_parameters(
            np.linspace(grid_size.zmin, grid_size.zmax, grid_size.zsize),
            np.linspace(grid_size.xmin, grid_size.xmax, grid_size.xsize),
        )

    def update_grid(self):
        self.set_grid()
        self.uniform_grid_writer.update_grid()
        self.uniform_grid_writer.write_values_to_grid(
            self.point_cloud[:, 2], self.point_cloud[:, 0], self.pixel_values
        )

    def interpolate_nans(self, interp_dim: Literal["xdim", "zdim"] = "xdim"):
        self.set_grid()
        pano = self.panorama[::-1, :]
        if interp_dim == "xdim":
            pano_chunked = pano.chunk({"xdim": pano.sizes["xdim"], "zdim": 10})
            pano_interpolated = pano_chunked.interpolate_na("xdim", max_gap=1)
        elif interp_dim == "zdim":
            pano_chunked = pano.chunk({"zdim": pano.sizes["zdim"], "xdim": 100})
            pano_interpolated = pano_chunked.interpolate_na("zdim", max_gap=1)
        self.uniform_grid_writer.write_grid(pano_interpolated.values)

    def save_panorama_to_fits(self, new_name: str | None = None) -> None:
        hdu = fits.PrimaryHDU(self.panorama[::-1, :])
        hdu.header["BAND"] = self.name
        if new_name is None:
            savename = f"{self.name}_pano.fits"
        else:
            savename = f"{new_name}.fits"
        hdu.writeto(self.file.parent / savename, overwrite=True)

    @property
    def point_cloud(self) -> xr.DataArray:
        return self.writer.load()["point_cloud"]

    @property
    def pixel_values(self) -> xr.DataArray:
        return self.writer.load()["pixel_values"]

    @property
    def median_distance(self) -> float:
        return self.meta.median_distance

    @property
    def nimages(self) -> int:
        return self.meta.nimages

    @property
    def npoints(self) -> int:
        return self.meta.npoints

    @property
    def panorama(self) -> xr.DataArray:
        return self.uniform_grid_writer.load()["grid_values"][::-1, :]
