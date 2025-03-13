import torch
import jax.numpy as jnp


def compute_theta(i, N, alpha):
    """Compute the angle from the section parameters."""
    return ((2 * jnp.pi) / N) * (i - 1) + alpha


def compute_hole_pos(r, x0, y0, theta):
    """
    Compute the hole x,y position and angle from the circle radius, total number
    of holes and individual section parameters.
    """
    x_pos = x0 + r * jnp.cos(theta)
    y_pos = y0 + r * jnp.sin(theta)

    return x_pos, y_pos


def rotate_axis(x, y, theta):
    """Rotate the axis by theta radians anticlockwise."""
    x_rot = x * jnp.cos(theta) + y * jnp.sin(theta)
    y_rot = x * jnp.sin(theta) - y * jnp.cos(theta)
    return x_rot, y_rot
