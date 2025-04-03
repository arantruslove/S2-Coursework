import jax.numpy as jnp


def compute_theta(i, N, alpha):
    """
    Compute the angular position of a hole on the circle.

    Args:
        i (int): Index of the hole (1-based).
        N (float): Total number of holes around the full circle.
        alpha (float): Angular offset for the section, in radians.

    Returns:
        float: Angular position (theta) in radians.
    """
    return ((2 * jnp.pi) / N) * (i - 1) + alpha


def compute_hole_pos(r, x0, y0, theta):
    """
    Compute the Cartesian (x, y) position of a hole from polar coordinates.

    Args:
        r (float): Radius of the circle.
        x0 (float): x-coordinate of the section center.
        y0 (float): y-coordinate of the section center.
        theta (float): Angular position of the hole, in radians.

    Returns:
        tuple: x and y coordinates of the hole (x_pos, y_pos).
    """
    x_pos = x0 + r * jnp.cos(theta)
    y_pos = y0 + r * jnp.sin(theta)

    return x_pos, y_pos


def rotate_axis(x, y, theta):
    """
    Rotate a 2D vector (x, y) anticlockwise by a given angle theta.

    Args:
        x (float): x-component of the vector.
        y (float): y-component of the vector.
        theta (float): Angle to rotate by, in radians.

    Returns:
        tuple: Rotated coordinates (x_rot, y_rot).
    """
    x_rot = x * jnp.cos(theta) + y * jnp.sin(theta)
    y_rot = x * jnp.sin(theta) - y * jnp.cos(theta)
    return x_rot, y_rot
