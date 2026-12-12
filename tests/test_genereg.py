from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import nnls

from dls_gui import LinearKernel, Regularizer, genereg, solution_grid

EXAMPLES = Path(__file__).parents[1] / "example_repos" / "genereg2py" / "examples"


def test_solution_grid():
    s, h = solution_grid(1e-9, 1e-6, 31)
    np.testing.assert_allclose(np.diff(np.log(s)), h, rtol=1e-12)
    assert (s[0], s[-1]) == pytest.approx((1e-9, 1e-6), rel=1e-12)
    s, h = solution_grid(0.0, 3.0, 4, spacing="linear")
    np.testing.assert_allclose(s, [0, 1, 2, 3])
    assert h == 1.0
    with pytest.raises(ValueError):
        solution_grid(0.0, 1.0, 10)


def test_identity_norm_is_quadrature():
    f = np.random.default_rng(0).random(20)
    reg = Regularizer("identity", 20, 0.3)
    assert reg.value(f) @ reg.value(f) == pytest.approx(0.3 * f @ f)


def test_curvature_of_linear_and_quadratic():
    s, h = solution_grid(0.0, 2.0, 41, spacing="linear")
    reg = Regularizer("curvature", 41, h)
    np.testing.assert_allclose(reg.value(3 * s + 1), 0, atol=1e-10)
    # ∫ (f'')^2 ds = 4 (s_max − s_min) for f = s^2, over the n_s − 2 interior points.
    assert reg.value(s**2) @ reg.value(s**2) == pytest.approx(4 * 2.0 * 39 / 40)


def test_curvature_zero_ends_rows():
    reg = Regularizer("curvature_zero_ends", 10, 0.5)
    L = reg.matrix
    assert L.shape == (12, 10)
    Of = L @ np.ones(10)
    np.testing.assert_allclose(Of[2:-2], 0, atol=1e-12)
    assert np.all(Of[[0, 1, -2, -1]] != 0)


def test_edge_preserving():
    f = np.sin(np.linspace(0, 3, 15))
    h = 0.2
    zero = Regularizer("edge_preserving", 15, h)
    np.testing.assert_allclose(zero.value(f), Regularizer("curvature", 15, h).value(f))
    reg = Regularizer("edge_preserving", 15, h, alpha=0.05)
    eps = 1e-6
    fd = np.column_stack(
        [(reg.value(f + eps * e) - reg.value(f - eps * e)) / (2 * eps) for e in np.eye(15)]
    )
    np.testing.assert_allclose(reg.jacobian(f), fd, rtol=1e-6, atol=1e-8)


def linear_problem(seed=0, noise=0.002):
    """Laplace transform on log grids: g(t) = ∫ f(ln s) exp(−ts) d ln s + 0.05 + noise."""
    rng = np.random.default_rng(seed)
    s, h = solution_grid(1e-2, 1e2, 40)
    t = np.geomspace(1e-3, 1e2, 80)
    K = h * np.exp(-np.outer(t, s))
    f_true = np.exp(-(np.log(s) ** 2) / 0.5)
    b = np.ones((80, 1))
    g = K @ f_true + 0.05 + noise * rng.standard_normal(80)
    return s, h, K, b, g


def test_fixed_lambda_matches_normal_equations():
    s, h, K, b, g = linear_problem()
    reg = Regularizer("curvature", s.size, h)
    lam = 1e-5
    r = genereg(g, LinearKernel(K), reg, s, b=b, lam=lam, sigma=0.002, tol=1e-12)
    A = np.hstack([b, K])
    L = np.hstack([np.zeros((reg.matrix.shape[0], 1)), reg.matrix])
    x = np.linalg.solve(A.T @ A + lam * L.T @ L, A.T @ g)
    np.testing.assert_allclose(r.a, x[:1], rtol=1e-8)
    np.testing.assert_allclose(r.f, x[1:], rtol=1e-7, atol=1e-9)
    # Eqs. (47), (48): σ^2 diag(M^-1 A^T A M^-1), M = A^T A + λ L^T L.
    Minv = np.linalg.inv(A.T @ A + lam * L.T @ L)
    err = 0.002 * np.sqrt(np.diag(Minv @ A.T @ A @ Minv))
    np.testing.assert_allclose(np.concatenate([r.a_err, r.f_err]), err, rtol=1e-8)


def test_fixed_lambda_positive_matches_nnls():
    s, h, K, _, g = linear_problem(noise=0.05)
    g = g - 0.05
    reg = Regularizer("curvature", s.size, h)
    lam = 1e-7
    r = genereg(g, LinearKernel(K), reg, s, lam=lam, sigma=0.05, positive=True, tol=1e-12)
    rhs = np.concatenate([g, np.zeros(s.size - 2)])
    f = nnls(np.vstack([K, np.sqrt(lam) * reg.matrix]), rhs)[0]
    np.testing.assert_allclose(r.f, f, atol=1e-8)
    assert np.all(r.f >= 0)
    assert np.all(r.f_err[~r.free] == 0)


@pytest.mark.parametrize("positive", [False, True])
def test_sc_lambda_estimates_sigma(positive):
    s, h, K, b, g = linear_problem()
    r = genereg(g, LinearKernel(K), Regularizer("curvature", s.size, h), s, b=b, positive=positive)
    assert r.sigma == pytest.approx(0.002, rel=0.2)
    assert r.a[0] == pytest.approx(0.05, abs=0.02)
    assert 1e-12 < r.lam < 1e2


class StorageModulus:
    """G'(ω_i) = h Σ_j (ω_i τ_j)^2 / (1 + (ω_i τ_j)^2) 10^f_j, the kernel of genereg.f [CAK1]."""

    def __init__(self, omega, tau, h):
        x = np.outer(omega, tau) ** 2
        self.A = h * x / (1 + x)

    def value(self, f):
        return self.A @ 10**f

    def jacobian(self, f):
        return self.A * (10**f * np.log(10))


def fortran_example(name):
    omega, g = np.loadtxt(EXAMPLES / name / "genereg.dat").T
    ref = np.loadtxt(EXAMPLES / name / "genereg.sol")
    tau, h = solution_grid(1e-7, 1e2, 100)
    return omega, g, ref, tau, h


@pytest.mark.skipif(not EXAMPLES.exists(), reason="GENEREG examples not cloned")
def test_fortran_fig1a():
    # genereg.par: SC method, curvature, relative errors, σ estimated. Fortran output:
    # λ = 0.84575284e-3, σ = 0.19789332e-1.
    omega, g, ref, tau, h = fortran_example("fig1a")
    r = genereg(g, StorageModulus(omega, tau, h), Regularizer("curvature", 100, h), tau, sigma_i=g)
    assert np.log10(r.lam) == pytest.approx(np.log10(0.84575284e-3), abs=2e-3)
    assert r.sigma == pytest.approx(0.19789332e-1, rel=1e-4)
    np.testing.assert_allclose(r.f, ref[:, 1], atol=5e-3)
    np.testing.assert_allclose(r.f_err, ref[:, 3], atol=2e-3 * ref[:, 3].max())


@pytest.mark.skipif(not EXAMPLES.exists(), reason="GENEREG examples not cloned")
def test_fortran_fig1b():
    # Two stages as in the GENEREG main program: curvature with σ estimated, then the
    # edge-preserving term (α = 2) with σ held and every SC evaluation started from the
    # stage-1 solution. Fortran output: λ = 0.25055864e-1.
    omega, g, ref, tau, h = fortran_example("fig1b")
    kernel = StorageModulus(omega, tau, h)
    r1 = genereg(g, kernel, Regularizer("curvature", 100, h), tau, sigma_i=g)
    r = genereg(
        g,
        kernel,
        Regularizer("edge_preserving", 100, h, alpha=2.0),
        tau,
        sigma_i=g,
        sigma=r1.sigma,
        f0=r1.f,
        lam_start=np.log10(r1.lam),
    )
    assert np.log10(r.lam) == pytest.approx(np.log10(0.25055864e-1), abs=2e-3)
    np.testing.assert_allclose(r.f, ref[:, 1], atol=1e-2)
    np.testing.assert_allclose(r.f_err, ref[:, 3], atol=5e-3 * ref[:, 3].max())
