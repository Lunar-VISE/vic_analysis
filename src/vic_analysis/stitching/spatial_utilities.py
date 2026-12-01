from collections.abc import Iterable
from copy import copy
from pathlib import Path
from typing import Any, NamedTuple, Self

import numpy as np
from matplotlib.patches import Polygon as MplPolygon
from pydantic import BaseModel, ConfigDict, Field
from shapely import intersection_all, union_all
from shapely.geometry import Polygon


def get_flat_indices(index: tuple[slice, slice], shape: tuple[int, int]) -> np.ndarray:
    return np.ravel_multi_index(np.ogrid[*index], shape).ravel()


class Bounds(NamedTuple):
    left: float
    bottom: float
    right: float
    top: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.left + self.right) / 2, (self.top + self.bottom) / 2)

    @property
    def four_corners(self) -> np.ndarray:
        return np.array(
            [
                [self.left, self.top],
                [self.left, self.bottom],
                [self.right, self.bottom],
                [self.right, self.top],
            ]
        )


class ExtentPolygon(BaseModel):
    """
    `ExtentPolygon`
    ---
    `pydantic` model representing the extent of a region as a polygon.

    Parameters
    ----------
    xy: list[list[float]]
        List of lists representing all four corners of the extent. Order is:
        top left, bottom left, bottom right, top right.
    mplkwargs: dict[str, Any]
        Matplotlib keyword arguments that will affect the visuals of the
        resulting polygon object.
    """

    model_config = ConfigDict(extra="forbid")

    xy: list[list[float]]
    mplkwargs: dict[str, Any] = Field(default_factory=dict)

    def __init__(self, xy: np.ndarray, **kwargs: Any) -> None:
        super().__init__(xy=np.asarray(xy).tolist(), mplkwargs=kwargs)
        self._validate_xy(np.asarray(self.xy))

    @property
    def _mplkwargs(self) -> dict[str, Any]:
        return self.mplkwargs

    @property
    def spoly(self) -> Polygon:
        return Polygon(self.xy)

    @property
    def mpoly(self) -> MplPolygon:
        return MplPolygon(self.xy, **self._mplkwargs)

    @property
    def topleft(self) -> np.ndarray:
        return np.asarray(self.xy[0])

    @property
    def bottomleft(self) -> np.ndarray:
        return np.asarray(self.xy[1])

    @property
    def bottomright(self) -> np.ndarray:
        return np.asarray(self.xy[2])

    @property
    def topright(self) -> np.ndarray:
        return np.asarray(self.xy[3])

    @property
    def bounds(self) -> Bounds:
        left = max(self.topleft[0], self.bottomleft[0])
        right = max(self.topright[0], self.bottomright[0])
        top = max(self.topleft[1], self.topright[1])
        bottom = max(self.bottomleft[1], self.bottomright[1])
        return Bounds(left, bottom, right, top)

    @property
    def center(self) -> tuple[float, float]:
        return self.bounds.center

    @staticmethod
    def _validate_xy(xy: np.ndarray) -> None:
        if xy.shape != (4, 2):
            raise ValueError("Extent must contain exactly four 2D points.")
        if not np.isfinite(xy).all():
            raise ValueError("Extent points must be finite.")

        top_left, bottom_left, bottom_right, top_right = xy
        if not (
            (top_left[0] + bottom_left[0]) <= (top_right[0] + bottom_right[0])
            and (top_left[1] + top_right[1]) >= (bottom_left[1] + bottom_right[1])
        ):
            raise ValueError(
                "Points must be ordered top left, bottom left, bottom right, top right."
            )

        edges = np.roll(xy, -1, axis=0) - xy
        cross_products = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(
            edges[:, 0], -1
        )
        if np.any(cross_products == 0) or not (
            np.all(cross_products > 0) or np.all(cross_products < 0)
        ):
            raise ValueError("Extent points must form a non-degenerate convex polygon.")

    @classmethod
    def from_bounds(cls, bounds: list[float] | Bounds, **mplkwargs) -> Self:
        """
        Builds a square extent from boundaries.

        Parameters
        ----------
        extent: list[float] | Bounds
            List of bounds in this order: left, bottom, right, top. Or `Bounds`
            object.
        """
        if isinstance(bounds, list):
            bnds = Bounds(
                left=bounds[0], bottom=bounds[1], right=bounds[2], top=bounds[3]
            )
        else:
            bnds = bounds
        return cls(bnds.four_corners, **mplkwargs)

    @classmethod
    def from_json(cls, filepath: Path | str) -> Self:
        with open(filepath, "r") as f:
            return cls.model_validate_json(f.read())

    def to_json(self, filepath: Path | str) -> None:
        with open(Path(filepath).with_suffix(".json"), "w") as f:
            f.write(self.model_dump_json(indent=2))


def extent_union(polygons: Iterable[ExtentPolygon]) -> ExtentPolygon:
    sample_poly = next(i for i in polygons)
    combined_polygon = union_all([i.spoly for i in polygons])
    if not isinstance(combined_polygon, Polygon):
        raise TypeError(f"Not a polygon: {combined_polygon}")
    xy = np.asarray(list(combined_polygon.exterior.coords)[:-1])
    return ExtentPolygon(xy, **sample_poly._mplkwargs)


def extent_intersect(polygons: Iterable[ExtentPolygon], **mplkwargs) -> ExtentPolygon:
    sample_poly = next(i for i in polygons)
    kwargs = copy(sample_poly._mplkwargs)
    kwargs |= mplkwargs
    combined_polygon = intersection_all([i.spoly for i in polygons])
    if not isinstance(combined_polygon, Polygon):
        raise TypeError(f"Not a polygon: {combined_polygon}")
    xy = list(combined_polygon.exterior.coords)[:-1]
    xy[2], xy[0] = xy[0], xy[2]
    return ExtentPolygon(np.asarray(xy), **kwargs)
