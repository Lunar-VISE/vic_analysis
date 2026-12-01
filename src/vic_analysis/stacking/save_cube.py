from itertools import product
from pathlib import Path

import dask
import numpy as np
import xarray as xr
from astropy.io import fits

FITS_BLOCK_SIZE = 2880


def iter_chunks(
    da: xr.DataArray,
):
    """Yield (delayed_chunk, output_slices) pairs."""
    chunk_boundaries = da.chunks
    if chunk_boundaries is None:
        raise RuntimeError("Data Array is not chunked.")

    delayed = da.data.to_delayed()

    chunk_slices = [
        [
            slice(
                sum(chunks[:i]),
                sum(chunks[: i + 1]),
            )
            for i in range(len(chunks))
        ]
        for chunks in chunk_boundaries
    ]

    for index in product(*(range(len(chunks)) for chunks in chunk_boundaries)):
        slices = tuple(chunk_slices[dim][i] for dim, i in enumerate(index))

        yield delayed[index], slices


def save_cube_to_fits(
    cube: xr.DataArray, output_dir: str | Path, output_name: str
) -> None:
    """
    Saves a full cube to a fits file.
    """
    savename = Path(output_dir, output_name).with_suffix(".fits")
    create_placeholder_fits(cube, savename)
    write_chunked_cube_data(cube, savename)


def create_placeholder_fits(da: xr.DataArray, output_filename: str | Path):
    dummy_array = np.zeros((1, 1, 1), dtype=np.float32)
    hdu = fits.PrimaryHDU(data=dummy_array)
    header = hdu.header
    header["NAXIS1"] = da.sizes["xdim"]
    header["NAXIS2"] = da.sizes["zdim"]
    header["NAXIS3"] = da.sizes["wavelength"]
    header.tofile(output_filename, overwrite=True)
    header_length = len(header.tostring())
    data_length = da.size * abs(header["BITPIX"]) // 8
    padded_data_length = (
        (data_length + FITS_BLOCK_SIZE - 1) // FITS_BLOCK_SIZE * FITS_BLOCK_SIZE
    )
    with open(output_filename, "rb+") as fobj:
        fobj.truncate(header_length + padded_data_length)


def write_chunked_cube_data(da: xr.DataArray, output_filename: str | Path):
    with fits.open(output_filename, mode="update", memmap=True) as hdul:
        for chunk, slice in iter_chunks(da):
            print(f"  Saving slice: {slice}", end="\r")
            chunk_arr = dask.compute(chunk)[0].astype(np.float32)
            hdul[0].data[*slice] = chunk_arr


if __name__ == "__main__":
    import tracemalloc

    from .make_cube import make_cube

    tracemalloc.start()
    cube = make_cube(
        "F:/panorama_testing/vic_pano2_100626_90degrees/stitched_panoramas_cylinder/"
    )

    save_cube_to_fits(
        cube, "F:/panorama_testing/vic_pano2_100626_90degrees/", "cube_DN_sorted"
    )

    current, peak = tracemalloc.get_traced_memory()
    print(f"Current memory usage: {current / 1024 / 1024 / 1024:.2f} GB")
    print(f"Peak memory usage: {peak / 1024 / 1024 / 1024:.2f} GB")
