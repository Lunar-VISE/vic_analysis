import unittest

import numpy as np

from vic_analysis.stitching.spatial_utilities import ExtentPolygon


class ExtentPolygonTests(unittest.TestCase):
    def test_accepts_corner_order_in_image_coordinates(self) -> None:
        xy = np.array([[2, 1], [1, 8], [10, 9], [11, 2]])

        ExtentPolygon._validate_xy(xy)

    def test_rejects_corner_order_with_y_axis_increasing_upward(self) -> None:
        xy = np.array([[2, 9], [1, 2], [10, 1], [11, 8]])

        with self.assertRaisesRegex(ValueError, "ordered top left"):
            ExtentPolygon._validate_xy(xy)


if __name__ == "__main__":
    unittest.main()
