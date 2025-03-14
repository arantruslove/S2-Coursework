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


def hole_to_likelihood(true_hole, predicted_hole, theta, sigma_r, sigma_t):
    # Computing x, y diffs
    x_y_diff = true_hole - predicted_hole

    # Converting x, y diffs to radial and tangential components
    rad_diff, tang_diff = rotate_axis(x_y_diff, theta)

    # Computing the likelihoods of the entries
    likelihood_val = gauss_pdf_2d(rad_diff, tang_diff, sigma_r, sigma_t)

    # Return the product of all the likelihood values
    return likelihood_val


def params_to_likelihood(true_hole, i, N, r, sigma_r, sigma_t, x0, y0, alpha):
    theta = compute_theta(i, N, alpha)
    predicted_hole = compute_hole_pos(r, x0, y0, theta)

    likelihood_val = hole_to_likelihood(
        true_hole, predicted_hole, theta, sigma_r, sigma_t
    )

    return likelihood_val


class Likelihood:
    def __init__(self):
        """
        Load in the true hole positions and corresponding section numbers.
        Compute the number of holes per section.s
        """
        self.true_hole_data = load_hole_data()
        self.x_true = self.true_hole_data[:, 0]
        self.y_true = self.true_hole_data[:, 1]
        self.indices = self.true_hole_data[:, 2].astype(jnp.int32)
        self.sections = self.true_hole_data[:, 3].astype(jnp.int32)

    def anisotropic_nll(
        self,
        N,
        r,
        sigma_r,
        sigma_t,
        x00,
        x01,
        x02,
        x03,
        x04,
        x05,
        x06,
        x07,
        y00,
        y01,
        y02,
        y03,
        y04,
        y05,
        y06,
        y07,
        alpha0,
        alpha1,
        alpha2,
        alpha3,
        alpha4,
        alpha5,
        alpha6,
        alpha7,
    ):
        x_vals = jnp.array([x00, x01, x02, x03, x04, x05, x06, x07])
        y_vals = jnp.array([y00, y01, y02, y03, y04, y05, y06, y07])
        alpha_vals = jnp.array(
            [alpha0, alpha1, alpha2, alpha3, alpha4, alpha5, alpha6, alpha7]
        )

        x0 = x_vals[self.sections]
        y0 = y_vals[self.sections]
        alpha = alpha_vals[self.sections]

        theta = compute_theta(self.indices, N, alpha)
        x_pos, y_pos = compute_hole_pos(r, x0, y0, theta)

        x_diff = x_pos - self.x_true
        y_diff = y_pos - self.y_true
        rad_diff, tang_diff = rotate_axis(x_diff, y_diff, theta)

        likelihoods = gauss_pdf_2d(rad_diff, tang_diff, sigma_r, sigma_t)
        log_likelihoods = jnp.log(likelihoods)

        return -jnp.sum(log_likelihoods)
