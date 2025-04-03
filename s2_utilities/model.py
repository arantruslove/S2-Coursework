import jax.numpy as jnp

from s2_utilities.data_loader import load_hole_data
from s2_utilities.geometry import rotate_axis, compute_theta, compute_hole_pos


def gauss_pdf_2d(delta_r, delta_t, sigma_r, sigma_t):
    """
    Compute the 2D Gaussian probability density from radial and tangential
    displacements.

    Args:
        delta_r (float): Radial displacement.
        delta_t (float): Tangential displacement.
        sigma_r (float): Standard deviation in the radial direction.
        sigma_t (float): Standard deviation in the tangential direction.

    Returns:
        float: Likelihood value.
    """
    constant = 1 / (2 * jnp.pi * sigma_r * sigma_t)
    return constant * jnp.exp(
        -(delta_r**2) / (2 * sigma_r**2) - (delta_t**2) / (2 * sigma_t**2)
    )


def hole_to_likelihood(x_true, y_true, x_pred, y_pred, theta, sigma_r, sigma_t):
    """
    Compute the likelihood for a single hole given the model predicted position and
    uncertainties.

    Args:
        x_true (float): True x-coordinate of the hole.
        y_true (float): True y-coordinate of the hole.
        x_pred (float): Predicted x-coordinate of the hole.
        y_pred (float): Predicted y-coordinate of the hole.
        theta (float): Angular position of the hole (in radians).
        sigma_r (float): Standard deviation in the radial direction.
        sigma_t (float): Standard deviation in the tangential direction.

    Returns:
        float: Likelihood of the hole's position under the Gaussian model.
    """
    x_diff = x_pred - x_true
    y_diff = y_pred - y_true
    rad_diff, tang_diff = rotate_axis(x_diff, y_diff, theta)

    likelihood = gauss_pdf_2d(rad_diff, tang_diff, sigma_r, sigma_t)
    return likelihood


class Model:
    """Bayesian model for the Antikythera calendar ring hole positions."""

    def __init__(self):
        """
        Initialise the model by loading true hole data.

        Attributes:
            x_true (jnp.ndarray): True x-coordinates of holes.
            y_true (jnp.ndarray): True y-coordinates of holes.
            indices (jnp.ndarray): Indices of holes (1-based).
            sections (jnp.ndarray): Section ID of each hole (0-based).
        """
        self.x_true, self.y_true, self.indices, self.sections = load_hole_data()

    def hole_position(self, i, N, r, x0, y0, alpha):
        """
        Compute predicted position and angle of a single hole.

        Args:
            i (jnp.ndarray): Hole indices.
            N (float): Number of holes in the full ring.
            r (float): Radius of the calendar ring.
            x0 (jnp.ndarray): x-coordinate of the centre of each section.
            y0 (jnp.ndarray): y-coordinate of the centre of each section.
            alpha (jnp.ndarray): Rotation angle of each section (radians).

        Returns:
            tuple: Predicted x, y positions and theta angles.
        """
        theta = compute_theta(i, N, alpha)
        x_pos, y_pos = compute_hole_pos(r, x0, y0, theta)
        return x_pos, y_pos, theta

    def hole_positions(self, N, r, x0_vals, y0_vals, alpha_vals):
        """
        Vectorized computation of predicted hole positions.

        Args:
            N (float): Number of holes in the full ring.
            r (float): Radius of the calendar ring.
            x0_vals (jnp.ndarray): x-coordinates for the centre of each section.
            y0_vals (jnp.ndarray): y-coordinates for the centre of each section.
            alpha_vals (jnp.ndarray): Angular offset for each section (radians).

        Returns:
            tuple: Arrays of predicted x, y positions and angles for all holes.
        """
        x0 = x0_vals[self.sections]
        y0 = y0_vals[self.sections]
        alpha = alpha_vals[self.sections]

        return self.hole_position(self.indices, N, r, x0, y0, alpha)

    def anisotropic_nll(self, N, r, sigma_r, sigma_t, x0_vals, y0_vals, alpha_vals):
        """
        Compute the negative log-likelihood under the radial/tangential model.

        Args:
            N (float): Number of holes.
            r (float): Radius of the calendar ring.
            sigma_r (float): Radial noise standard deviation.
            sigma_t (float): Tangential noise standard deviation.
            x0_vals (jnp.ndarray): x-coordinates for the centre of each section.
            y0_vals (jnp.ndarray): y-coordinates for the centre of each section.
            alpha_vals (jnp.ndarray): Angular offsets for each section.

        Returns:
            float: Total negative log-likelihood.
        """
        x_pred, y_pred, theta = self.hole_positions(N, r, x0_vals, y0_vals, alpha_vals)

        likelihoods = hole_to_likelihood(
            self.x_true, self.y_true, x_pred, y_pred, theta, sigma_r, sigma_t
        )

        log_likelihoods = jnp.log(likelihoods)
        return -jnp.sum(log_likelihoods)

    def isotropic_nll(self, N, r, sigma, x0_vals, y0_vals, alpha_vals):
        """
        Compute the negative log-likelihood under the isotropic model.

        Args:
            N (float): Number of holes.
            r (float): Radius of the calendar ring.
            sigma_r (float): Radial noise standard deviation.
            sigma_t (float): Tangential noise standard deviation.
            x0_vals (jnp.ndarray): x-coordinates for the centre of each section.
            y0_vals (jnp.ndarray): y-coordinates for the centre of each section.
            alpha_vals (jnp.ndarray): Angluer offsets for each section.

        Returns:
            float: Total negative log-likelihood.
        """
        return self.anisotropic_nll(N, r, sigma, sigma, x0_vals, y0_vals, alpha_vals)
