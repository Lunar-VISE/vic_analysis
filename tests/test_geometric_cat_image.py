import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts import geometric_cat_image
from vic_analysis.stitching.spatial_utilities import ExtentPolygon


class WorldGridPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.storage_path = Path(self.temporary_directory.name) / "grid"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _add_image(self, grid: geometric_cat_image.WorldGrid) -> None:
        camera_view = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        polygon = ExtentPolygon(
            np.array([[0, 1], [0, 0], [1, 0], [1, 1]]), ec="k", fc=(0, 0, 0, 0)
        )
        vic = Mock()
        vic.image_to_flatspace.return_value = camera_view
        vic.get_flat_image_extent.return_value = polygon
        tree = Mock()
        tree.query.return_value = (np.array([[0.25], [0.75]]), np.array([[1], [0]]))

        with (
            patch.object(geometric_cat_image, "DetectorRegion"),
            patch.object(geometric_cat_image.GeometricImage, "from_image"),
            patch.object(geometric_cat_image, "KDTree", return_value=tree),
        ):
            grid.add_vic_image(vic, np.zeros((1, 1)), 0, 3)

    def test_add_load_and_save_keeps_data_on_disk(self) -> None:
        grid = geometric_cat_image.WorldGrid(self.storage_path)
        self._add_image(grid)
        self.assertEqual(grid.npoints, 2)
        self.assertEqual(len(list(self.storage_path.glob("image_*.npz"))), 1)

        loaded_grid = geometric_cat_image.WorldGrid.load(self.storage_path)
        self._add_image(loaded_grid)
        loaded_grid.save()

        self.assertEqual(loaded_grid.npoints, 4)
        np.testing.assert_array_equal(
            loaded_grid.point_cloud,
            np.array(
                [[1, 2, 3], [4, 5, 6], [1, 2, 3], [4, 5, 6]], dtype=np.float32
            ),
        )
        self.assertEqual(loaded_grid.median_distance.median, 0.5)
        self.assertEqual(len(loaded_grid.extent_polygons), 2)
        self.assertTrue((self.storage_path / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
