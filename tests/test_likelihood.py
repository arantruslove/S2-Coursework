import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import pandas as pd
from copy import deepcopy


from s2_utilities.likelihood import Likelihood

jax.config.update("jax_enable_x64", True)

likelihood = Likelihood()


def log_likelihood(*args):
    N = args[0]
    r = args[1]
    sigma_r = args[2]
    sigma_t = args[3]
    x0_vals = jnp.array(args[4:12])
    y0_vals = jnp.array(args[12:20])
    alpha_vals = jnp.array(args[20:])
    return -likelihood.anisotropic_nll(
        N, r, sigma_r, sigma_t, x0_vals, y0_vals, alpha_vals
    )


def finite_diff_grad(fn, *args, index=0, epsilon=1e-5):
    args = list(args)
    args_plus = deepcopy(args)
    args_minus = deepcopy(args)
    args_plus[index] = args[index] + epsilon
    args_minus[index] = args[index] - epsilon

    deriv = (fn(*args_plus) - fn(*args_minus)) / (2 * epsilon)
    return deriv


def finite_diff_all(fn, *args, epsilon=1e-5):
    derivs = []
    for i in range(len(args)):
        deriv = finite_diff_grad(fn, *args, index=i, epsilon=epsilon)
        derivs.append(deriv)
    return jnp.array(derivs)


argnums = list(range(0, 28))
log_likelihood_autograd = jax.grad(log_likelihood, argnums=argnums)

N = 355.0
r = 78.0
sigma_r = 10.0
sigma_t = 10.0
x_vals = jnp.array([80.0] * 8)
y_vals = jnp.array([100.0] * 8)
alpha_vals = jnp.array([-2.0] * 8)


def test_likelihood():
    num_derivs = finite_diff_all(
        log_likelihood, N, r, sigma_r, sigma_t, *x_vals, *y_vals, *alpha_vals
    )

    autograd_derivs = log_likelihood_autograd(
        N, r, sigma_r, sigma_t, *x_vals, *y_vals, *alpha_vals
    )
    autograd_derivs = jnp.array(autograd_derivs)
    assert jnp.allclose(num_derivs, autograd_derivs, rtol=1e-6)
