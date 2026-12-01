from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
import xarray as xr

from .dataset_writer import ArrayEncoding, ZarrWriter

type DataVar = Literal["point_cloud", "pixel_distances", "pixel_values"]
type DataVarEntry = dict[DataVar, tuple[tuple[str, ...], np.ndarray]]


class WorldImageWriter:
    _template: ClassVar[xr.Dataset] = xr.Dataset(
        data_vars={
            "point_cloud": (
                ("observation", "dimension"),
                np.empty((0, 3), dtype=np.float32),
            ),
            "pixel_distances": (
                ("observation",),
                np.empty(0, dtype=np.float32),
            ),
            "pixel_values": (
                ("observation",),
                np.empty(0, dtype=np.float32),
            ),
        },
        coords={
            "observation": np.empty(0, np.int64),
            "dimension": ["x", "y", "z"],
        },
    )

    _encoding: ClassVar[ArrayEncoding] = {
        "point_cloud": {"chunks": (1_000_000, 3)},
        "pixel_distances": {"chunks": (1_000_000,)},
        "pixel_values": {"chunks": (1_000_000,)},
        "observation": {"chunks": (1_000_000,)},
    }

    max_chunk_size: ClassVar[int] = 1_000_000

    def __init__(self, path: Path | str, append_dim: str = "observation") -> None:
        self.writer = ZarrWriter(path, append_dim)
        self._data_queue: DataVarEntry = {}

    def create(self, overwrite: bool = False):
        self.writer.create(self._template, self._encoding, overwrite)

    def append(self) -> None:
        queue_data_size = next(i for i in self._data_queue.values())[1].shape[0]
        if not all(i[1].shape[0] == queue_data_size for i in self._data_queue.values()):
            raise ValueError("All data entries in queue must be the same size.")

        batch = xr.Dataset(
            data_vars=self._data_queue,
            coords={"observation": (("observation",), np.arange(queue_data_size))},
        )

        self.writer.append(batch)

    def load(self) -> xr.Dataset:
        return self.writer.load()

    def stage(self, data_array: np.ndarray, data_var: DataVar) -> None:
        self._data_queue |= self.data_var_dispatch[data_var](data_array)

    @property
    def data_var_dispatch(self) -> dict[DataVar, Callable[[np.ndarray], DataVarEntry]]:
        return {
            "point_cloud": self._make_point_cloud,
            "pixel_distances": self._make_pixel_distances,
            "pixel_values": self._make_pixel_values,
        }

    @staticmethod
    def _make_point_cloud(
        array: np.ndarray,
    ) -> DataVarEntry:
        return {
            "point_cloud": (
                ("observation", "dimension"),
                array,
            ),
        }

    @staticmethod
    def _make_pixel_distances(
        array: np.ndarray,
    ) -> DataVarEntry:
        return {"pixel_distances": (("observation",), array)}

    @staticmethod
    def _make_pixel_values(
        array: np.ndarray,
    ) -> DataVarEntry:
        return {"pixel_values": (("observation",), array)}
