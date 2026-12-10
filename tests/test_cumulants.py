import numpy as np
import pytest

from dls_gui import cumulants, synthetic_measurement
from dls_gui.physics import diffusion_coefficient

T, ETA = 298.15, 8.9e-4


def gaussian_radii(mean, rel_sd):
    R = np.linspace(mean * (1 - 6 * rel_sd), mean * (1 + 6 * rel_sd), 401)
    return R, np.exp(-0.5 * ((R - mean) / (rel_sd * mean)) ** 2)


def true_moments(R, n, d=3):
    # Eqs. (38), (39), (48)
    D = diffusion_coefficient(R, T, ETA)
    b2 = n * R ** (2 * d)
    D_mean = (b2 * D).sum() / b2.sum()
    sigma_D2 = (b2 * D**2).sum() / b2.sum() / D_mean**2 - 1
    R_app = (n * R ** (2 * d)).sum() / (n * R ** (2 * d - 1)).sum()
    return D_mean, sigma_D2, R_app


def test_monodisperse_recovers_inputs_exactly():
    m = synthetic_measurement(50e-9, beta=0.8, temperature=T, viscosity=ETA)
    r = cumulants(m)
    assert r.R_app == pytest.approx(50e-9, rel=1e-10)
    assert r.beta == pytest.approx(0.8, rel=1e-10)
    assert r.sigma_D2 == pytest.approx(0.0, abs=1e-10)
    assert r.gamma_mean == pytest.approx(r.D_mean * m.q**2, rel=1e-14)


def test_narrow_distribution_recovers_moments():
    R, n = gaussian_radii(50e-9, 0.1)
    D_mean, sigma_D2, R_app = true_moments(R, n)
    r = cumulants(synthetic_measurement(R, n, temperature=T, viscosity=ETA))
    assert r.D_mean == pytest.approx(D_mean, rel=1e-4)
    assert r.R_app == pytest.approx(R_app, rel=1e-4)
    assert r.sigma_D2 == pytest.approx(sigma_D2, abs=1e-3)


def test_noisy_data_within_experimental_uncertainty():
    # Ch. 8 text after Eq. (44): D̄ to about 1 %, σ_D^2 to about ±0.02
    R, n = gaussian_radii(50e-9, 0.1)
    D_mean, sigma_D2, _ = true_moments(R, n)
    r = cumulants(synthetic_measurement(R, n, temperature=T, viscosity=ETA, noise=1e-3, rng=0))
    assert r.D_mean == pytest.approx(D_mean, rel=1e-2)
    assert r.sigma_D2 == pytest.approx(sigma_D2, abs=0.02)


def test_fit_stops_at_cutoff():
    m = synthetic_measurement(50e-9)
    r = cumulants(m, cutoff=0.5)
    y = m.g2_minus_1
    assert np.all(y[: r.n_points] > 0.5 * y.max())
    assert y[r.n_points] <= 0.5 * y.max()


@pytest.mark.parametrize("cutoff", [0.0, 1.0, -0.1])
def test_invalid_cutoff_raises(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        cumulants(synthetic_measurement(50e-9), cutoff=cutoff)


def test_too_few_points_raises():
    m = synthetic_measurement(50e-9, tau=np.logspace(-3, 0, 20))
    with pytest.raises(ValueError, match="at least 4"):
        cumulants(m)
