from pathlib import Path
from typing import NamedTuple

import numpy as np
import xarray as xr
import xarray_regrid  # noqa

from vic_analysis.detector_specs import VIC_FILTER_REGIONS
from vic_analysis.read.parse_vic_binary import is_valid_band_name
from vic_analysis.stitching.spatial_utilities import (
    ExtentPolygon,
    extent_intersect,
)
from vic_analysis.stitching.world_grid import WorldGrid


def get_extent(da: xr.DataArray) -> ExtentPolygon:
    xcrd = da.coords["xdim"]
    zcrd = da.coords["zdim"]

    xmin = float(xcrd.min())
    xmax = float(xcrd.max())
    ymin = float(zcrd.min())
    ymax = float(zcrd.max())
    return ExtentPolygon.from_bounds([xmin, ymin, xmax, ymax], fc=(0, 0, 0, 0), ec="k")


class MeanResolution(NamedTuple):
    xres: float
    zres: float


class Coords(NamedTuple):
    x: np.ndarray
    z: np.ndarray


def calc_mean_resolution(pano_list: list[xr.DataArray]) -> MeanResolution:
    for pano in pano_list:
        poly = get_extent(pano)
        xres = abs(poly.bounds.left - poly.bounds.right) / pano.sizes["xdim"]
        zres = abs(poly.bounds.top - poly.bounds.bottom) / pano.sizes["zdim"]
    return MeanResolution(xres, zres)


def get_intersection(pano_list: list[xr.DataArray]) -> ExtentPolygon:
    poly_list = [get_extent(i) for i in pano_list]
    return extent_intersect(poly_list, ec="r")


def get_new_coordinates(pano_list: list[xr.DataArray]) -> Coords:
    full_extent = get_intersection(pano_list)
    mean_res = calc_mean_resolution(pano_list)
    xcrds = np.arange(full_extent.bounds.left, full_extent.bounds.right, mean_res.xres)
    zcrds = np.arange(full_extent.bounds.bottom, full_extent.bounds.top, mean_res.zres)
    return Coords(xcrds, zcrds)


def make_cube(stitched_directory: str | Path) -> xr.DataArray:
    infp = Path(stitched_directory)

    panoramas = []
    wvls = []
    for i in infp.iterdir():
        if not i.is_dir():
            continue

        name = i.stem
        if not is_valid_band_name(name):
            raise ValueError(f"{name} is not a valid band name.")

        wg = WorldGrid(name, infp, overwrite=False)

        panoramas.append(wg.panorama)
        wvls.append(VIC_FILTER_REGIONS.region_set[name].info.band_center_wavelength)

    crds = get_new_coordinates(panoramas)

    target_grid = xr.Dataset(coords={"xdim": crds.x, "zdim": crds.z})
    regridded_panos: list[xr.DataArray] = [
        i.regrid.linear(target_grid) for i in panoramas
    ]

    cube = xr.concat(regridded_panos, dim="wavelength", coords="minimal").chunk(
        {"xdim": 5000, "zdim": 5000, "wavelength": 1}
    )

    wvl_order = np.argsort(np.asarray(wvls))
    cube = cube[wvl_order, :, :]

    return cube
