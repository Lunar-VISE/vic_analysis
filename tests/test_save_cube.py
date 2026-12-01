import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import xarray as xr
from astropy.io import fits

from vic_analysis.stacking.save_cube import save_cube_to_fits


class SaveCubeTests(unittest.TestCase):
    def test_saves_chunked_cube_without_fits_truncation_warning(self) -> None:
        cube = xr.DataArray(
            np.arange(3 * 8 * 9, dtype=np.float32).reshape(3, 8, 9),
            dims=("wavelength", "zdim", "xdim"),
        ).chunk({"wavelength": 1, "zdim": 4, "xdim": 3})

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "cube.fits"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                save_cube_to_fits(cube, directory, "cube")
                with fits.open(output_path, memmap=True) as hdul:
                    actual = hdul[0].data.copy()

            truncation_warnings = [
                warning
                for warning in caught
                if "File may have been truncated" in str(warning.message)
            ]
            self.assertEqual(truncation_warnings, [])
            np.testing.assert_array_equal(actual, cube.data)


if __name__ == "__main__":
    unittest.main()
