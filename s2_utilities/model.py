import jax.numpy as jnp

from s2_utilities.data_loader import load_hole_data
from s2_utilities.geometry import rotate_axis, compute_theta, compute_hole_pos


def gauss_pdf_2d(delta_r, delta_t, sigma_r, sigma_t):
    """
    Compute the Gaussian likelihood given the difference between the points along the
    radial and tangential axes and the standard deviations along the radial and
    tangential axes.
    """
    constant = 1 / (2 * jnp.pi * sigma_r * sigma_t)
    return constant * jnp.exp(
        -(delta_r**2) / (2 * sigma_r**2) - (delta_t**2) / (2 * sigma_t**2)
    )


def holes_to_likelihood(x_true, y_true, x_pred, y_pred, theta, sigma_r, sigma_t):
    x_diff = x_pred - x_true
    y_diff = y_pred - y_true
    rad_diff, tang_diff = rotate_axis(x_diff, y_diff, theta)

    likelihood = gauss_pdf_2d(rad_diff, tang_diff, sigma_r, sigma_t)
    return likelihood


class Model:
    def __init__(self):
        """
        Load in the true hole positions and corresponding section numbers.
        Compute the number of holes per section.
        """
        self.x_true, self.y_true, self.indices, self.sections = load_hole_data()

    def hole_position(self, i, N, r, x0, y0, alpha):
        theta = compute_theta(i, N, alpha)
        x_pos, y_pos = compute_hole_pos(r, x0, y0, theta)
        return x_pos, y_pos, theta

    def hole_positions(self, N, r, x0_vals, y0_vals, alpha_vals):
        x0 = x0_vals[self.sections]
        y0 = y0_vals[self.sections]
        alpha = alpha_vals[self.sections]

        return self.hole_position(self.indices, N, r, x0, y0, alpha)

    def anisotropic_nll(self, N, r, sigma_r, sigma_t, x0_vals, y0_vals, alpha_vals):
        x_pred, y_pred, theta = self.hole_positions(N, r, x0_vals, y0_vals, alpha_vals)

        likelihoods = holes_to_likelihood(
            self.x_true, self.y_true, x_pred, y_pred, theta, sigma_r, sigma_t
        )

        log_likelihoods = jnp.log(likelihoods)
        return -jnp.sum(log_likelihoods)

    def isotropic_nll(self, N, r, sigma, x0_vals, y0_vals, alpha_vals):
        return self.anisotropic_nll(N, r, sigma, sigma, x0_vals, y0_vals, alpha_vals)
