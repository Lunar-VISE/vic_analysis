from pathlib import Path

import click
from click_option_group import MutuallyExclusiveOptionGroup, optgroup

from vic_analysis.read.parse_vic_binary import is_valid_band_name
from vic_analysis.stitching.geometric import stitch_band, stitch_directory
from vic_analysis.stitching.vic_model import is_valid_projection

GROUP_CONTEXT = {"default_map": {"proj_type": "uniform_distance"}}


@click.command(context_settings=GROUP_CONTEXT)
@click.argument(
    "input",
    type=click.STRING,
    help="Either a directory of single-band .fits files. or a single, single-band .fits file.",
)
@click.option(
    "--name",
    "-n",
    type=click.STRING,
    default=None,
    help="Name of the band that is being stitched. Otherwise, the name will be taken from the .fits file name.",
)
@click.option(
    "--output",
    "-o",
    type=click.STRING,
    default=None,
    help="Directory to output the stitching results.",
)
@optgroup.group(
    "Projection Type",
    cls=MutuallyExclusiveOptionGroup,
    help="Sets the projective geometry for stitching.",
)
@optgroup.option(
    "-u",
    "--uniform_distance",
    "proj_type",
    flag_value="uniform_distance",
    help="Intersect each ray at a uniform distance. [DEFAULT]",
)
@optgroup.option(
    "-f",
    "--flat_plane",
    "proj_type",
    flag_value="flat_plane",
    help="Intersect each ray with a flat plane normal to the Y axis.",
)
@optgroup.option(
    "-c",
    "--cylinder",
    "proj_type",
    flag_value="cylinder",
    help="Intersect each ray with a cylinder mesh of a specified radius.",
)
@click.option(
    "--interpolate",
    "-i",
    is_flag=True,
    help="Interpolate NAN values within stitched panorama.",
)
def main(input, name, output, proj_type, interpolate):
    """Stitches a single band .fits file into a panorama."""
    in_path = Path(input)
    if not in_path.exists():
        raise FileNotFoundError(in_path)

    if not is_valid_projection(proj_type):
        raise RuntimeError(f"{proj_type} is not a valid projection.")

    if output is None:
        out_path = Path.cwd()
    else:
        out_path = Path(output)

    if not out_path.is_dir():
        out_path.mkdir(parents=True)

    if in_path.is_file():
        if name is None:
            name = in_path.stem.capitalize()
        if not is_valid_band_name(name):
            raise RuntimeError(f"{name} is not a valid band name.")

        stitch_band(
            name,
            input,
            output_directory=out_path,
            projection_type=proj_type,
            interpolate_panorama=interpolate,
        )

    if in_path.is_dir():
        stitch_directory(in_path, out_path, proj_type, interpolate)
