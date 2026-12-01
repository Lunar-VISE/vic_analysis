from typing import Literal, TypeGuard

import matplotlib.pyplot as plt
import numpy as np
import trimesh as tri
from cameratransform import SpatialOrientation
from cameratransform.camera import Camera, RectilinearProjection
from matplotlib.axes import Axes

from vic_analysis.stitching.cylinder_intersection import intersect_rays_with_cylinder

from .detector_model import DetectorRegion
from .geometric_image import GeometricImage
from .spatial_utilities import ExtentPolygon

type ProjectionType = Literal["cylinder", "uniform_distance", "flat_plane"]


def is_valid_projection(value: str) -> TypeGuard[ProjectionType]:
    return value in ["cylinder", "uniform_distance", "flat_plane"]


class LVVIC(Camera):
    """
    LV-VIC
    ------
    Geometric camera model for the Lunar-VISE Visible Infrared Camera (LV-VIC)

    Attributes
    ----------
    center_x: float
        The x-coordinate of the image center in pixels.
    center_y: float
        The y-coordinate of the image center in pixels.
    focal_length_px: float
        The focal length of the camera in pixels.
    sensor_height_m: float
        The height of the camera sensor in meters.
    sensor_width_m: float
        The width of the camera sensor in meters.

    Camera Geometry
    ---------------
    Y-axis points to the scene, X axis is the direction of rotation and Z axis
    is directly upward. (0, 0, 0) occurs in the center of the VIC assembly.
    """

    focal_length_m: float = 12.65e-3  # m
    pixel_pitch_m: float = 2.2e-6  # m
    image_height: int = 2004  # pixels
    image_width: int = 2752  # pixels
    center_y: int = 1159  # pixels
    center_x: int = 999  # pixels
    pupil_offset_x = 76e-3  # m
    pupil_offset_z = 0  # m
    pupil_offset_y = 122e-3  # m

    def __init__(self):
        default_orientation = SpatialOrientation(
            elevation_m=1,
            tilt_deg=81.8,
            roll_deg=0,
            heading_deg=0,
        )
        super().__init__(projection=self._prj, orientation=default_orientation)

    @property
    def focal_length_px(self) -> float:
        return self.focal_length_m / self.pixel_pitch_m

    @property
    def sensor_height_m(self) -> float:
        return self.image_height * self.pixel_pitch_m

    @property
    def sensor_width_m(self) -> float:
        return self.image_width * self.pixel_pitch_m

    @property
    def _prj(self) -> RectilinearProjection:
        return RectilinearProjection(
            focallength_mm=self.focal_length_m * 10**3,
            center_x_px=self.center_x,
            center_y_px=self.center_y,
            image_width_px=self.image_width,
            image_height_px=self.image_height,
            sensor_width_mm=self.sensor_width_m * 10**3,
            sensor_height_mm=self.sensor_height_m * 10**3,
        )

    def get_flat_image_extent(
        self, region: DetectorRegion, distance_to_flat: float, **kwargs
    ) -> ExtentPolygon:
        default_kwargs = {"fc": (0, 0, 0, 0), "ec": "k"}
        kwargs = {**default_kwargs, **kwargs}
        return ExtentPolygon(
            np.asarray(self.spaceFromImage(region.corners, Y=distance_to_flat))[
                :, [0, 2]
            ],
            **kwargs,
        )

    def _image_to_cylinder(self, image: GeometricImage, radius: float) -> np.ndarray:
        origin, direction = self.getRay(image.pixel_coords)
        origin = np.asarray(origin, dtype=np.float32)
        direction = np.asarray(direction, dtype=np.float32)
        return intersect_rays_with_cylinder(origin, direction, radius)

    def _image_to_mesh(self, image: GeometricImage, radius: float) -> np.ndarray:
        cyl: tri.Trimesh = tri.creation.cylinder(
            radius=radius, height=radius * 2, sections=48
        )
        cyl.apply_translation([0, 0, 0])
        mesh = cyl.vertices[cyl.faces]
        return np.asarray(self.spaceFromImage(image.pixel_coords, mesh=mesh))

    def _image_to_plane(
        self, image: GeometricImage, distance_to_flat: float
    ) -> np.ndarray:
        return np.asarray(self.spaceFromImage(image.pixel_coords, Y=distance_to_flat))

    def _image_to_distance(
        self, image: GeometricImage, distance_to_flat: float
    ) -> np.ndarray:
        return np.asarray(self.spaceFromImage(image.pixel_coords, D=distance_to_flat))

    def image_to_space(
        self, image: GeometricImage, spacing: float, projection_type: ProjectionType
    ) -> np.ndarray:
        if projection_type == "cylinder":
            space_arr = self._image_to_cylinder(image, spacing)
        if projection_type == "uniform_distance":
            space_arr = self._image_to_distance(image, spacing)
        if projection_type == "flat_plane":
            space_arr = self._image_to_plane(image, spacing)

        return space_arr

    def rotate_to(self, azimuth_degree_postion: float):
        az_radians = np.pi * azimuth_degree_postion / 180
        self.pos_y_m = self.pupil_offset_y * np.cos(
            az_radians + np.tan(self.pupil_offset_x / self.pupil_offset_y)
        )
        self.pos_x_m = self.pupil_offset_y * np.sin(
            az_radians + np.tan(self.pupil_offset_x / self.pupil_offset_y)
        )
        self.heading_deg = azimuth_degree_postion


def plot_vic_position(VIC: LVVIC, ax: Axes | None = None):
    if ax is None:
        _f, ax = plt.subplots()
    ax.scatter(VIC.pos_x_m, VIC.pos_y_m, color="k")
    ax.quiver(
        VIC.pos_x_m,
        VIC.pos_y_m,
        10 * np.sin(np.pi * VIC.heading_deg / 180),
        10 * np.cos(np.pi * VIC.heading_deg / 180),
        color="k",
    )
    return ax
