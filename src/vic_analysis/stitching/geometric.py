"""
Geometric Stitching
---
Stitches VIC images using a geometric camera model. The pipeline is as follows:

**INGESTION >> RAY-TRACING >> UNIFORM GRIDDING >> CUBE STACKING**

    1. **Image Ingestion:** Takes a dense 2D numpy array representing an image and
    turns it into a `GeometricImage` object. Also, attaches a DetectorRegion
    to this image to locate the set of pixels within the context of the full
    VIC detector plate.

    2. **Ray-Tracing:** Uses the `cameratransform` package to ray trace
    image pixels into the real world. By default, it uses a flat 2D plane at a
    set distance, but a 3D mesh can be used to improve accuracy.

        2a. If the image is projected into 3D space, this data is then projected
        onto a 2D plane for viewing.

    3. **Uniform Gridding:** The result of ray-tracing provides a non-uniform
    point cloud. Using a KDTree from `scipy`, a uniform grid spacing is found
    for a set of projected VIC images. The uniform grid is then filled in using
    linear interpolation (or nearest neighbor to save time).

    4. **Cube Stacking:** Once all bands have been stitched to the same uniform
    grid, a spectral cube can be made by stacking individual bands.
"""

from pathlib import Path

from vic_analysis.detector_specs import BandName
from vic_analysis.read.lv_pipeline import read_l0_pipeline_file
from vic_analysis.read.parse_vic_binary import is_valid_band_name
from vic_analysis.stitching.detector_model import VIC_DETECTOR
from vic_analysis.stitching.vic_model import LVVIC, ProjectionType
from vic_analysis.stitching.world_grid import WorldGrid


def stitch_band(
    band_name: BandName,
    single_band_file: str | Path,
    output_directory: str | Path,
    projection_type: ProjectionType = "uniform_distance",
    interpolate_panorama: bool = False,
) -> None:
    """
    Coordinates stitching of a single band in a .fits file.

    Parameters
    ----------
    band_name: BandName
        Name of band to be stitched. Used to retrieve Detector Region.
    single_band_file: str | Path
        Filepath to data.
    output_directory: str | Path
        File location to save the resulting grid directory to.
    """
    VIC = LVVIC()

    filedata = read_l0_pipeline_file(single_band_file)
    region = VIC_DETECTOR.get_region(band_name)

    grid = WorldGrid(band_name, output_directory, overwrite=True)

    az_deg = filedata.get_azimuth_angles(115)
    for n in range(len(filedata)):
        detector_image = filedata.image.array[:, :, n]
        azimuth = az_deg[n]
        VIC.rotate_to(azimuth)

        grid.add_vic_image(VIC, detector_image, region.left, 3, projection_type)
        print(
            f"   {n + 1} images of {len(filedata)} ({(n + 1) / len(filedata):.2%}). Stored points: {grid.npoints}",
            end="\r",
        )

    grid.update_grid()

    if interpolate_panorama:
        grid.interpolate_nans()

    grid.save_panorama_to_fits()


def stitch_directory(
    source_directory: str | Path,
    output_directory: str | Path,
    projection_type: ProjectionType = "uniform_distance",
    interpolate_panorama: bool = False,
) -> None:
    """Stitch a directory of single band .fits files."""
    for file in Path(source_directory).glob("*.fits"):
        name = file.stem.capitalize()
        if not is_valid_band_name(name):
            raise RuntimeError(f"{name} is not a valid band name.")
        stitch_band(name, file, output_directory, projection_type, interpolate_panorama)


if __name__ == "__main__":
    stitch_directory(
        "F:/panorama_testing/vic_pano2_100626_90degrees/single_band_splits/",
        "F:/panorama_testing/vic_pano2_100626_90degrees/stitched_panoramas/",
    )
