from copy import deepcopy
import torch
import pytest
import pandas as pd

from s2_utilities.likelihood import Likelihood

likelihood = Likelihood()


def log_likelihood(*args):
    return -likelihood.anisotropic_nll(*args)


def get_params():
    N = torch.tensor(355.0, requires_grad=True, dtype=torch.float64)
    r = torch.tensor(78.0, requires_grad=True, dtype=torch.float64)
    sigma_r = torch.tensor(10.0, requires_grad=True, dtype=torch.float64)
    sigma_t = torch.tensor(10.0, requires_grad=True, dtype=torch.float64)
    x_vals = torch.tensor([80.0] * 8, requires_grad=True, dtype=torch.float64)
    y_vals = torch.tensor([100.0] * 8, requires_grad=True, dtype=torch.float64)
    alpha_vals = torch.tensor([-2.0] * 8, requires_grad=True, dtype=torch.float64)
    return N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals


def finite_diff_grad(fn, *args, index=0, tensor_index=None, epsilon=1e-5):
    args = list(args)
    args_plus = deepcopy(args)
    args_minus = deepcopy(args)

    if isinstance(tensor_index, int):
        args_plus[index][tensor_index] = args[index][tensor_index] + epsilon
        args_minus[index][tensor_index] = args[index][tensor_index] - epsilon

    else:
        args_plus[index] = args[index] + epsilon
        args_minus[index] = args[index] - epsilon

    deriv = (fn(*args_plus) - fn(*args_minus)) / (2 * epsilon)
    return deriv


def test_diff_N():
    N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals = get_params()

    num_deriv = finite_diff_grad(
        log_likelihood, N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals, index=0
    ).item()

    nll = log_likelihood(N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals)
    nll.backward()
    autograd_deriv = N.grad.item()

    print(num_deriv)
    print(autograd_deriv)
    assert autograd_deriv == pytest.approx(num_deriv, rel=1e-6)
    assert autograd_deriv == pytest.approx(2.907083, rel=1e-6)


def test_diff_r():
    N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals = get_params()

    num_deriv = finite_diff_grad(
        log_likelihood, N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals, index=1
    ).item()

    nll = log_likelihood(N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals)
    nll.backward()
    autograd_deriv = r.grad.item()

    print(num_deriv)
    print(autograd_deriv)
    assert autograd_deriv == pytest.approx(num_deriv, rel=1e-6)
    assert autograd_deriv == pytest.approx(-35.030373, rel=1e-6)


def test_diff_sigma_r():
    N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals = get_params()

    num_deriv = finite_diff_grad(
        log_likelihood, N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals, index=2
    ).item()

    nll = log_likelihood(N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals)
    nll.backward()
    autograd_deriv = sigma_r.grad.item()

    print(num_deriv)
    print(autograd_deriv)
    assert autograd_deriv == pytest.approx(num_deriv, rel=1e-6)
    assert autograd_deriv == pytest.approx(145.258536, rel=1e-6)


def test_diff_sigma_r():
    N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals = get_params()

    num_deriv = finite_diff_grad(
        log_likelihood, N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals, index=3
    ).item()

    nll = log_likelihood(N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals)
    nll.backward()
    autograd_deriv = sigma_t.grad.item()

    print(num_deriv)
    print(autograd_deriv)
    assert autograd_deriv == pytest.approx(num_deriv, rel=1e-6)
    assert autograd_deriv == pytest.approx(85.224132, rel=1e-6)


def test_diff_x_vals():
    N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals = get_params()

    # Finite difference
    with torch.no_grad():
        num_derivs = []
        for i in range(len(x_vals)):
            num_deriv = finite_diff_grad(
                log_likelihood,
                N,
                r,
                sigma_r,
                sigma_t,
                x_vals,
                y_vals,
                alpha_vals,
                index=4,
                tensor_index=i,
            )
            num_derivs.append(num_deriv.item())

    # Autograd
    nll = log_likelihood(N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals)
    nll.backward()

    num_derivs = torch.tensor(num_derivs, dtype=torch.float64)
    autograd_derivs = x_vals.grad

    # Displaying results
    df = pd.DataFrame(
        {"Finite Diff Grad": num_derivs, "Autograd Grad": autograd_derivs}
    )
    print(df)

    REFERENCE = torch.tensor(
        [-0.3194, -8.0098, -3.6471, -14.9145, -0.3642, -1.0693, -0.6816, -1.9492],
        dtype=torch.float64,
    )
    assert torch.allclose(autograd_derivs, num_derivs, atol=1e-6)
    assert torch.allclose(autograd_derivs, REFERENCE, atol=1e-4)


def test_diff_y_vals():
    N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals = get_params()

    # Finite difference
    with torch.no_grad():
        num_derivs = []
        for i in range(len(x_vals)):
            num_deriv = finite_diff_grad(
                log_likelihood,
                N,
                r,
                sigma_r,
                sigma_t,
                x_vals,
                y_vals,
                alpha_vals,
                index=5,
                tensor_index=i,
            )
            num_derivs.append(num_deriv.item())

    # Autograd
    nll = log_likelihood(N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals)
    nll.backward()

    num_derivs = torch.tensor(num_derivs, dtype=torch.float64)
    autograd_derivs = y_vals.grad

    # Displaying results
    df = pd.DataFrame(
        {"Finite Diff Grad": num_derivs, "Autograd Grad": autograd_derivs}
    )
    print(df)

    REFERENCE = torch.tensor(
        [0.6352, 12.4006, 4.0973, 10.6571, 0.1550, 0.4283, 0.2511, 0.5970],
        dtype=torch.float64,
    )
    assert torch.allclose(autograd_derivs, num_derivs, atol=1e-6)
    assert torch.allclose(autograd_derivs, REFERENCE, atol=1e-4)


def test_diff_alpha_vals():
    N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals = get_params()

    # Finite difference
    with torch.no_grad():
        num_derivs = []
        for i in range(len(x_vals)):
            num_deriv = finite_diff_grad(
                log_likelihood,
                N,
                r,
                sigma_r,
                sigma_t,
                x_vals,
                y_vals,
                alpha_vals,
                index=6,
                tensor_index=i,
            )
            num_derivs.append(num_deriv.item())

    # Autograd
    nll = log_likelihood(N, r, sigma_r, sigma_t, x_vals, y_vals, alpha_vals)
    nll.backward()

    num_derivs = torch.tensor(num_derivs, dtype=torch.float64)
    autograd_derivs = alpha_vals.grad

    # Displaying results
    df = pd.DataFrame(
        {"Finite Diff Grad": num_derivs, "Autograd Grad": autograd_derivs}
    )
    print(df)

    REFERENCE = torch.tensor(
        [
            -43.2732,
            -828.8822,
            -268.8874,
            -706.9794,
            -11.3474,
            -31.8701,
            -19.2270,
            -51.8445,
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(autograd_derivs, num_derivs, atol=1e-6)
    assert torch.allclose(autograd_derivs, REFERENCE, atol=1e-4)
