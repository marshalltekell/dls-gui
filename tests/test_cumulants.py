import numpy as np
import pytest

from dls_gui import (
    cumulants_linear,
    cumulants_nonlinear,
    moments_nonlinear,
    synthetic_measurement,
)
from dls_gui.physics import diffusion_coefficient

T, ETA = 298.15, 8.9e-4
METHODS = [cumulants_linear, cumulants_nonlinear, moments_nonlinear]
NONLINEAR = [cumulants_nonlinear, moments_nonlinear]


def gaussian_radii(mean, rel_sd):
    R = np.linspace(mean * (1 - 6 * rel_sd), mean * (1 + 6 * rel_sd), 401)
    return R, np.exp(-0.5 * ((R - mean) / (rel_sd * mean)) ** 2)


def true_moments(R, n, q):
    # Intensity-weighted Γ̄ and σ_D^2 = μ_2 / Γ̄^2; Ch. 8 Eqs. (38), (39); Frisken Eq. (15)
    gamma = diffusion_coefficient(R, T, ETA) * q**2
    b2 = n * R**6
    gamma_mean = (b2 * gamma).sum() / b2.sum()
    mu2 = (b2 * (gamma - gamma_mean) ** 2).sum() / b2.sum()
    return gamma_mean, mu2 / gamma_mean**2


def measure(R, n=None, **kw):
    return synthetic_measurement(R, n, temperature=T, viscosity=ETA, **kw)


# --- every method --------------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("order", [2, 3])
def test_monodisperse_recovers_inputs_exactly(method, order):
    m = measure(50e-9, beta=0.8)
    r = method(m, order=order)
    assert r.R_app == pytest.approx(50e-9, rel=1e-10)
    assert r.beta == pytest.approx(0.8, rel=1e-10)
    assert r.baseline == pytest.approx(1.0, abs=1e-10)
    assert r.sigma_D2 == pytest.approx(0.0, abs=1e-10)
    assert r.gamma_mean == pytest.approx(r.D_mean * m.q**2, rel=1e-14)
    assert (r.mu3 is None) == (order == 2)


@pytest.mark.parametrize("method", METHODS)
def test_narrow_distribution_recovers_moments(method):
    R, n = gaussian_radii(50e-9, 0.1)
    m = measure(R, n)
    gamma_mean, sigma_D2 = true_moments(R, n, m.q)
    r = method(m)
    assert r.gamma_mean == pytest.approx(gamma_mean, rel=1e-4)
    assert r.sigma_D2 == pytest.approx(sigma_D2, abs=1e-3)


@pytest.mark.parametrize("method", METHODS)
def test_third_order_reduces_truncation_bias(method):
    R, n = gaussian_radii(50e-9, 0.1)
    m = measure(R, n)
    gamma_mean, _ = true_moments(R, n, m.q)
    err2 = abs(method(m, order=2).gamma_mean / gamma_mean - 1)
    err3 = abs(method(m, order=3).gamma_mean / gamma_mean - 1)
    assert err3 < err2


@pytest.mark.parametrize("method", METHODS)
def test_invalid_order_raises(method):
    with pytest.raises(ValueError, match="order"):
        method(measure(50e-9), order=4)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("cutoff", [0.0, 1.0, -0.1])
def test_invalid_cutoff_raises(method, cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        method(measure(50e-9), cutoff=cutoff)


@pytest.mark.parametrize("method", METHODS)
def test_too_few_points_raises(method):
    m = measure(50e-9, tau=np.logspace(-3, 0, 20))
    with pytest.raises(ValueError, match="points in the fit range"):
        method(m, cutoff=0.1)


# --- linear fit ----------------------------------------------------------------------------------


def test_linear_fit_stops_at_cutoff():
    m = measure(50e-9)
    r = cumulants_linear(m, cutoff=0.5)
    y = m.g2_minus_1
    assert np.all(y[: r.n_points] > 0.5 * y.max())
    assert y[r.n_points] <= 0.5 * y.max()


def test_linear_noisy_data_within_experimental_uncertainty():
    # Ch. 8 text after Eq. (44): D̄ to about 1 %, σ_D^2 to about ±0.02
    R, n = gaussian_radii(50e-9, 0.1)
    m = measure(R, n, noise=1e-3, rng=0)
    gamma_mean, sigma_D2 = true_moments(R, n, m.q)
    r = cumulants_linear(m)
    assert r.gamma_mean == pytest.approx(gamma_mean, rel=1e-2)
    assert r.sigma_D2 == pytest.approx(sigma_D2, abs=0.02)


# --- nonlinear fits: floating baseline (Frisken 2001) --------------------------------------------


@pytest.mark.parametrize("method", NONLINEAR)
def test_nonlinear_recovers_baseline_where_linear_is_biased(method):
    R, n = gaussian_radii(50e-9, 0.1)
    m = measure(R, n, baseline=1.002)
    gamma_mean, sigma_D2 = true_moments(R, n, m.q)

    linear = cumulants_linear(m)
    assert abs(linear.sigma_D2 - sigma_D2) > 5e-3  # B ≠ 1 breaks Eq. (17)

    r = method(m, order=3)
    assert r.baseline == pytest.approx(1.002, abs=1e-5)
    assert r.gamma_mean == pytest.approx(gamma_mean, rel=1e-4)
    assert r.sigma_D2 == pytest.approx(sigma_D2, abs=1e-4)


def test_moments_fit_stable_as_points_are_added():
    # Frisken Sec. 3: Eq. (23) gives consistent parameters as more points are fitted, once the
    # data reach the baseline
    R, n = gaussian_radii(50e-9, 0.1)
    m = measure(R, n, baseline=1.002, noise=1e-3, rng=0)
    fits = [moments_nonlinear(m, cutoff=c) for c in (0.03, 0.01, 0.003, None)]
    ref = fits[-1]
    for r in fits:
        assert r.gamma_mean == pytest.approx(ref.gamma_mean, abs=2 * r.stderr["gamma_mean"])


def test_cumulants_nonlinear_on_all_points_raises():
    # Eq. (18) grows as exp(+κ_2 τ^2) at large τ
    R, n = gaussian_radii(50e-9, 0.1)
    with pytest.raises(ValueError, match="moments_nonlinear"):
        cumulants_nonlinear(measure(R, n), cutoff=None)


def test_standard_errors_match_scatter_over_noise_seeds():
    R, n = gaussian_radii(50e-9, 0.1)
    fits = [moments_nonlinear(measure(R, n, noise=1e-3, rng=seed)) for seed in range(40)]
    scatter = np.std([r.gamma_mean for r in fits])
    stderr = np.mean([r.stderr["gamma_mean"] for r in fits])
    assert stderr == pytest.approx(scatter, rel=0.3)


@pytest.mark.parametrize("method", NONLINEAR)
def test_sigma_weights_change_the_fit(method):
    R, n = gaussian_radii(50e-9, 0.1)
    m = measure(R, n, noise=1e-3, rng=0)
    sigma = np.linspace(1e-3, 1e-2, m.tau.size)
    assert method(m, sigma=sigma).gamma_mean != method(m).gamma_mean


@pytest.mark.parametrize("method", NONLINEAR)
def test_stderr_keys(method):
    m = measure(50e-9, noise=1e-3, rng=0)
    assert set(method(m, order=2).stderr) == {"baseline", "beta", "gamma_mean", "mu2"}
    assert set(method(m, order=3).stderr) == {"baseline", "beta", "gamma_mean", "mu2", "mu3"}
