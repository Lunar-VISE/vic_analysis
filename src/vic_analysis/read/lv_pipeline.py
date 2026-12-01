from dataclasses import dataclass
from pathlib import Path
from typing import Self, overload

import numpy as np
from astropy.io import fits
from astropy.io.fits import Header, ImageHDU, PrimaryHDU

from vic_analysis.detector_specs import BAND_NAMES, ID_TO_BAND, BandName
from vic_analysis.numpy_dynamic_indexing import slice_along
from vic_analysis.read.cube_format import CubeFormat
from vic_analysis.read.data_loader import load_data
from vic_analysis.ui.model.image_data import ImageData


@dataclass
class VICHeader:
    band_id: int
    image_id: int
    azimuth_position: int
    nrows: int
    ncols: int
    integration_time: int

    @classmethod
    def from_fits_header(cls, header: fits.Header) -> Self:
        return cls(
            band_id=header["BAND_ID"],
            image_id=header["IMG_ID"],
            azimuth_position=header["AZ_POS"],
            nrows=header["NUM_ROWS"],
            ncols=header["NUM_COLS"],
            integration_time=header["VNIR_INT"],
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.nrows, self.ncols)

    def to_dict(self) -> dict:
        return {
            "BAND_ID": self.band_id,
            "IMG_ID": self.image_id,
            "AZ_POS": self.azimuth_position,
            "NUM_ROWS": self.nrows,
            "NUM_COLS": self.ncols,
            "VNIR_INT": self.integration_time,
        }


class L0FileContents:
    def __init__(self) -> None:
        self.image_list: list[ImageHDU] = []
        self.header_list: list[VICHeader] = []
        self._current_index = 0

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> tuple[ImageHDU, VICHeader]:
        if self._current_index < len(self.image_list):
            return_val = (
                self.image_list[self._current_index],
                self.header_list[self._current_index],
            )
            self._current_index += 1
            return return_val
        raise StopIteration

    @property
    def img_ids(self) -> list[int]:
        return [i.image_id for i in self.header_list]

    @property
    def band_ids(self) -> list[int]:
        return [i.band_id for i in self.header_list]

    @property
    def azimuth_positions(self) -> list[int]:
        return [i.azimuth_position for i in self.header_list]

    @property
    def integration_times(self) -> list[int]:
        return [i.integration_time for i in self.header_list]


class VICL0File:
    def __init__(self, filepath: Path | str) -> None:
        self.fp = filepath
        self.contents: L0FileContents = L0FileContents()
        self.file: fits.HDUList | None = None

    def __enter__(self) -> L0FileContents:
        self.file: fits.HDUList = fits.open(self.fp)
        for _n, i in enumerate(self.file):
            if isinstance(i, ImageHDU):
                self.contents.image_list.append(i)
                self.contents.header_list.append(VICHeader.from_fits_header(i.header))
        return self.contents

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.file is not None:
            self.file.close()


@dataclass
class L0FileData:
    image: ImageData
    metadata: list[VICHeader]

    def __post_init__(self) -> None:
        nimgs = self.image.array.shape[self.image.format.band_axis]
        if nimgs != len(self.metadata):
            raise ValueError(
                f"Number of images {nimgs} does not match metadata list {len(self.metadata)}"
            )

    @property
    def is_all_one_band(self) -> bool:
        first_entry = next(i.band_id for i in self.metadata)
        return all(i.band_id == first_entry for i in self.metadata)

    def write_to_fits(self, savedir: Path | str, savename: str | None = None) -> None:

        if not Path(savedir).exists():
            Path(savedir).mkdir(parents=True)

        hdul = fits.HDUList()
        hdul.append(PrimaryHDU())
        fmt = self.image.format
        img = fmt.convert_to(self.image.array, "BRC")
        for n, i in enumerate(self.metadata):
            hdr = Header(i.to_dict())
            imghdu = ImageHDU(img[n, :, :], hdr)
            hdul.append(imghdu)

        if savename is None:
            if self.is_all_one_band:
                savename = next(ID_TO_BAND[i.band_id] for i in self.metadata)
            else:
                savename = f"L0data_{len(self.metadata)}images"
        savefp = Path(savedir, savename).with_suffix(".fits")
        hdul.writeto(savefp, overwrite=True)

    @classmethod
    def from_fits(cls, filepath: Path | str) -> Self:
        image_bands: list[np.ndarray] = []
        metadata_list: list[VICHeader] = []
        with fits.open(filepath) as hdul:
            for hdu in hdul[1:]:
                image_bands.append(hdu.data)
                metadata_list.append(VICHeader.from_fits_header(hdu.header))
        arr = np.stack(image_bands, axis=-1)
        imgdata = ImageData(arr, CubeFormat.RCB)
        return cls(imgdata, metadata_list)

    def __len__(self) -> int:
        return len(self.metadata)

    def get_azimuth_angles(self, total_rotation: float) -> list[float]:
        azpos = np.asarray([i.azimuth_position for i in self.metadata])
        az_step = total_rotation / (azpos.max() - azpos.min())
        half_turn = total_rotation / 2
        az_degrees_edge = (azpos - azpos[0]) * az_step
        az_degrees_center = az_degrees_edge - half_turn
        return list(az_degrees_center)


def get_single_band(l0filedata: L0FileData, bandname: BandName) -> L0FileData:
    single_band_arrays = []
    single_band_metadata = []
    fmt = l0filedata.image.format
    for n, i in enumerate(l0filedata.metadata):
        if ID_TO_BAND[i.band_id] == bandname:
            img = slice_along(l0filedata.image.array, n, fmt.band_axis)
            single_band_arrays.append(img)
            single_band_metadata.append(i)
    single_band_stack = np.stack(single_band_arrays, axis=-1)
    single_band_imgdata = ImageData(single_band_stack, CubeFormat.RCB)
    return L0FileData(single_band_imgdata, single_band_metadata)


@overload
def read_l0_pipeline_file(
    filepath: Path | str,
    bandname: BandName | None = None,
) -> L0FileData: ...


@overload
def read_l0_pipeline_file(
    filepath: Path | str,
    bandname: list[BandName],
) -> list[L0FileData]: ...


def read_l0_pipeline_file(
    filepath: Path | str,
    bandname: BandName | list[BandName] | None = None,
) -> L0FileData | list[L0FileData]:
    """
    Reads a processed L0 VIC file into memory as an L0FileData object.

    Parameters
    ----------
    filepath: Path | str
        File path to L0 LASP output VIC file.
    bandname: BandName | list[BandName] | None
        If desired, the name(s) of the band(s) to sort the file by. If None (default),
        the file is not sorted and all VIC slivers are returned.

    Returns
    -------
    L0FileData | list[L0FileData]
        Either a single object or a list of objects depending on whether a
        single band name or a list of band names is supplied.
    """
    imgdat = load_data(filepath)
    with VICL0File(filepath) as f:
        metadata = f.header_list

    filedata = L0FileData(imgdat, metadata)
    if bandname is None:
        return filedata
    elif isinstance(bandname, str):
        return get_single_band(filedata, bandname)
    elif isinstance(bandname, list):
        single_band_splits = []
        for i in bandname:
            single_band_splits.append(get_single_band(filedata, i))
        return single_band_splits


def split_l0_file_by_band(l0filepath: Path | str, savedir: Path | str) -> None:
    """
    Splits a l0 processed VIC .fits file into 7 .fits file, one for each VIC band.

    Parameters
    ----------
    l0filepath: Path | str
        File path to the processed L0 VIC File, as output by LASP pipeline.
    savedir: Path | str
        Directory to save split .fits files to.

    Returns
    -------
    None
    """
    l0_data = read_l0_pipeline_file(l0filepath, BAND_NAMES)
    print("Data Loaded.")
    for filedata in l0_data:
        bname = ID_TO_BAND[next(i for i in filedata.metadata).band_id]
        print(f"Saving {bname} of {len(BAND_NAMES)}...", end="\r")
        filedata.write_to_fits(savedir)
    print(f"\033[KBands saved to: {savedir}")
