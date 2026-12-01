import numpy as np


def intersect_rays_with_cylinder(
    ray_origin: np.ndarray, ray_directions: np.ndarray, radius: float
):
    x0, y0, _z0 = ray_origin

    dx = ray_directions[:, 0]
    dy = ray_directions[:, 1]

    # Defining quadratic coefficients
    a = dx**2 + dy**2
    b = 2 * ((x0 * dx) + (y0 * dy))
    c = x0**2 + y0**2 - radius**2

    discriminant = b**2 - (4.0 * a * c)
    valid_rays = (discriminant >= 0.0) & (a > 0.0)
    sqrt_disc = np.sqrt(np.maximum(discriminant, 0.0))

    denom = 2 * np.where(a > 0.0, a, 1.0)  # Avoids divide by zero
    t1 = (-b - sqrt_disc) / denom
    t2 = (-b + sqrt_disc) / denom

    t = np.where(t1 >= 0.0, t1, t2)
    valid_rays &= t >= 0.0

    points = ray_origin + t[:, None] * ray_directions

    points[~valid_rays] = np.nan

    return points
