import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypeGuard

from vic_analysis.detector_specs import BAND_NAMES, ID_TO_BAND, BandName

type CameraType = Literal["VNIR", "IR"]
camera_types: list[CameraType] = ["VNIR", "IR"]

type FileData = dict[BandName, list[FileInfo]]


def is_valid_band_name(val: str) -> TypeGuard[BandName]:
    return val in BAND_NAMES


def _is_camera_type(value: str) -> TypeGuard[CameraType]:
    return value in camera_types


@dataclass
class FileInfo:
    """
    Stores metadata info that can be found in panorama file names.
    """

    camera: CameraType
    date: datetime
    integration: float
    measurement_id: int
    image_size: tuple[int, int]
    filepath: Path

    @property
    def vic_band(self) -> BandName:
        return ID_TO_BAND[self.measurement_id]


def parse_file_name(file_path: str | Path) -> FileInfo:
    """
    Parses a file path into a FileInfo object.

    Parameters
    ----------
    file_path: str | Path
        Full file path to data.

    Returns
    -------
    FileInfo
        Information about the file from the file name.
    """
    pattern = (
        r"(?P<camera>VNIR|IR)_"
        r"(?P<date_and_time>\d{8}_\d{6}_\d+)_"
        r"IT(?P<integration_time>\d+)_"
        r"(?P<measurement_id>\d+)_"
        r"(?P<columns>\d+)x"
        r"(?P<rows>\d+)"
    )
    file_path = Path(file_path)
    file_name = file_path.stem
    match = re.match(pattern, file_name)
    if match is None:
        raise ValueError(f"Invalid file name: {file_name}")

    date_string = "%Y%m%d_%H%M%S_%f"

    cam = match["camera"]
    if not _is_camera_type(cam):
        raise ValueError("Invalid Camera Type")

    dt = datetime.strptime(match["date_and_time"], date_string).replace(tzinfo=UTC)

    return FileInfo(
        cam,
        dt,
        float(match["integration_time"]),
        measurement_id=int(match["measurement_id"]),
        image_size=(int(match["rows"]), int(match["columns"])),
        filepath=file_path,
    )
