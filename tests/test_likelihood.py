import pytest
import jax
import jax.numpy as jnp
from copy import deepcopy

from s2_utilities.model import Model

jax.config.update("jax_enable_x64", True)

# Initialising model
model = Model()


def log_likelihood(*args):
    """Define the log likelihood taking each parameter individually as inputs."""
    N = args[0]
    r = args[1]
    sigma_r = args[2]
    sigma_t = args[3]
    x0_vals = jnp.array(args[4:12])
    y0_vals = jnp.array(args[12:20])
    alpha_vals = jnp.array(args[20:])
    return -model.anisotropic_nll(N, r, sigma_r, sigma_t, x0_vals, y0_vals, alpha_vals)


def finite_diff_grad(fn, *args, index=0, epsilon=1e-5):
    """
    Compute the gradient through the central difference scheme for a single parameter.
    """
    args = list(args)
    args_plus = deepcopy(args)
    args_minus = deepcopy(args)
    args_plus[index] = args[index] + epsilon
    args_minus[index] = args[index] - epsilon

    deriv = (fn(*args_plus) - fn(*args_minus)) / (2 * epsilon)
    return deriv


def finite_diff_all(fn, *args, epsilon=1e-5):
    """
    Compute the gradient using the central difference scheme for all of the parameters.
    """
    derivs = []
    for i in range(len(args)):
        deriv = finite_diff_grad(fn, *args, index=i, epsilon=epsilon)
        derivs.append(deriv)
    return jnp.array(derivs)


@pytest.mark.parametrize(
    "N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals",
    [
        (
            300.0,
            70.0,
            10.0,
            11.0,
            jnp.array([60.0] * 8),
            jnp.array([100.0] * 8),
            jnp.array([-2.0] * 8),
        ),
        (
            200.0,
            60.0,
            9.0,
            8.0,
            jnp.array([50.0] * 8),
            jnp.array([110.0] * 8),
            jnp.array([-1.5] * 8),
        ),
        (
            100.0,
            50.0,
            6.0,
            7.0,
            jnp.array([40.0] * 8),
            jnp.array([130.0] * 8),
            jnp.array([-3.0] * 8),
        ),
    ],
)
def test_log_likelihood(N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals):
    """Test the log likelihood numerical derivatives match the autograd derivatives."""
    # Finite difference
    num_derivs = finite_diff_all(
        log_likelihood, N, r, sigma_r, sigma_t, *x_vals, *y_vals, *alpha_vals
    )

    # JAX Autograd
    argnums = list(range(0, 28))
    log_likelihood_autograd = jax.grad(log_likelihood, argnums=argnums)
    autograd_derivs = log_likelihood_autograd(
        N, r, sigma_r, sigma_t, *x_vals, *y_vals, *alpha_vals
    )
    autograd_derivs = jnp.array(autograd_derivs)

    # Check derivatives match
    assert jnp.allclose(num_derivs, autograd_derivs, atol=1e-6)
