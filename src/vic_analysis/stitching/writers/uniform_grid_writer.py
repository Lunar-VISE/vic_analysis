from pathlib import Path
from typing import ClassVar

import numpy as np
import xarray as xr
from scipy.stats import binned_statistic_2d

from .dataset_writer import ArrayEncoding, ZarrWriter


class UniformGridWriter:
    _grid_chunk_square = 1_000
    _encoding: ClassVar[ArrayEncoding] = {
        "grid_coordinates": {"chunks": (_grid_chunk_square, _grid_chunk_square, 2)},
        "zdim": {"chunks": (1_000_000,)},
        "xdim": {"chunks": (1_000_000,)},
        "coordinate": {"chunks": (1_000_000,)},
    }

    def __init__(
        self,
        path: Path | str,
        zcoords: np.ndarray | None = None,
        xcoords: np.ndarray | None = None,
    ) -> None:
        self.writer = ZarrWriter(path)

        if xcoords is not None and zcoords is not None:
            self.set_grid_parameters(zcoords, xcoords)
            self.update_grid()

    def create(self, overwrite: bool = False) -> None:
        self.writer.create(self._template, self._encoding, overwrite)

    def set_grid_parameters(self, zcoords: np.ndarray, xcoords: np.ndarray):
        self.zsize = zcoords.size
        self.xsize = xcoords.size
        self.zcoords = zcoords
        self.xcoords = xcoords

    def update_grid(self):
        self._template: xr.Dataset = xr.Dataset(
            data_vars={
                "grid_coordinates": (
                    ("zdim", "xdim", "coordinate"),
                    np.empty((self.zsize, self.xsize, 2), dtype=np.float32),
                ),
                "grid_values": (
                    ("zdim", "xdim"),
                    np.empty((self.zsize, self.xsize), dtype=np.float32),
                ),
            },
            coords={
                "zdim": self.zcoords,
                "xdim": self.xcoords,
                "coordinate": ["z", "x"],
            },
        )
        self.create(overwrite=True)
        self.write_uniform_grid()

    def write_uniform_grid(self) -> None:
        n = self._grid_chunk_square
        zchunk_sections = np.arange(n, len(self.zcoords), n)
        zchunk_idx = np.array_split(self.zcoords, zchunk_sections, axis=0)

        xchunk_sections = np.arange(n, len(self.xcoords), n)
        xchunk_idx = np.array_split(self.xcoords, xchunk_sections, axis=0)

        zoffset = 0
        for z in zchunk_idx:
            xoffset = 0
            for x in xchunk_idx:
                small_grid = np.stack(np.meshgrid(z, x), axis=-1)

                grid_dset = xr.Dataset(
                    data_vars={
                        "grid_coordinates": (
                            ("xdim", "zdim", "coordinate"),
                            small_grid,
                        )
                    },
                    coords={"zdim": (("zdim",), z), "xdim": (("xdim",), x)},
                )

                self.writer.overwrite(
                    grid_dset,
                    {
                        "zdim": slice(zoffset, zoffset + z.size),
                        "xdim": slice(xoffset, xoffset + x.size),
                    },
                )
                xoffset += x.size
            zoffset += z.size

    def write_values_to_grid(
        self, zpoints: xr.DataArray, xpoints: xr.DataArray, values: xr.DataArray
    ) -> None:
        self.grid, _, _, _ = binned_statistic_2d(
            zpoints,
            xpoints,
            values,
            "mean",
            (self.zsize, self.xsize),
        )
        self.write_grid(self.grid)

    def write_grid(self, gridded_values: np.ndarray):
        if (ndim := gridded_values.ndim) != 2:
            raise ValueError(f"Gridded Values should be 2D, not: {ndim}")
        self.grid = gridded_values
        val_dset = xr.Dataset(
            data_vars={"grid_values": (("zdim", "xdim"), self.grid)},
            coords={
                "zdim": (("zdim",), self.zcoords),
                "xdim": (("xdim",), self.xcoords),
            },
        )
        self.writer.overwrite(val_dset, {"zdim": slice(None), "xdim": slice(None)})

    def load(self) -> xr.Dataset:
        return self.writer.load()

    @property
    def grid_coords(self) -> xr.DataArray:
        return self.writer.load()["grid_coordinates"]


# if __name__ == "__main__":
# import matplotlib.pyplot as plt

# zcoords = np.linspace(-3, 3, 3300)
# xcoords = np.linspace(-1.3, 6.4, 16032)

# ugrid = UniformGridWriter("D:/vic_grid_test/uniform_grid.zarr", zcoords, xcoords)
