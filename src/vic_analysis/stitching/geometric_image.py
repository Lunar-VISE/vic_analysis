from dataclasses import dataclass
from typing import Self

import numpy as np
import numpy.typing as npt

from .detector_model import DetectorRegion


@dataclass
class GeometricImage:
    values: npt.NDArray[np.float32]
    indices: npt.NDArray[np.int32]
    height: int
    width: int
    pixel_coords: npt.NDArray[np.uint]

    def __len__(self) -> int:
        return self.values.size

    def __post_init__(self) -> None:
        self._validate_array_dimensions()
        self._validate_array_sizes()

    def _validate_array_dimensions(self) -> None:
        if self.values.ndim != 1:
            raise ValueError("Pixel values should be a 1D array in C-order.")
        if self.indices.ndim != 1:
            raise ValueError("Indices should be a 1D array of integers.")
        if self.pixel_coords.ndim != 2:
            raise ValueError("Pixel coordinates should be a 2D array.")

    def _validate_array_sizes(self) -> None:
        if self.values.size != self.indices.size:
            raise ValueError("Values and indices must be the same size.")
        if self.values.size != self.pixel_coords.shape[0]:
            raise ValueError(
                "The number of rows in pixel coordinates must be the same as"
                "the size of pixel values."
            )

    def to_image(self) -> npt.NDArray[np.float32]:
        img_array = np.full(self.width * self.height, fill_value=np.nan)
        img_array[self.indices] = self.values
        return img_array.reshape(self.height, self.width)

    @classmethod
    def from_image(
        cls,
        image: npt.NDArray,
        *,
        topmost_pixel: int = 0,
        leftmost_pixel: int = 0,
        detector_region: DetectorRegion | None = None,
    ) -> Self:
        if image.ndim != 2:
            raise ValueError(f"Invalid Image Size: {image.shape}")

        rows, columns = np.indices(image.shape)
        pixel_coords = np.column_stack([columns.ravel(), rows.ravel()])

        if detector_region is not None:
            leftmost_pixel = detector_region.left
            topmost_pixel = detector_region.top

        pixel_coords[:, 0] += leftmost_pixel
        pixel_coords[:, 1] += topmost_pixel

        indices = np.arange(image.size, dtype=np.int32)

        return cls(
            values=image.ravel(),
            indices=indices,
            height=image.shape[0],
            width=image.shape[1],
            pixel_coords=pixel_coords,
        )
