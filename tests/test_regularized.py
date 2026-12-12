import numpy as np
import pytest

from dls_gui import (
    fit_regularized,
    g1_kernel,
    intensity_rayleigh,
    pdf_grid,
    size_distribution,
    solution_grid,
    synthetic_measurement,
)
from dls_gui.physics import diffusion_coefficient, field_correlation


def test_kernel_matches_field_correlation():
    m = synthetic_measurement(100e-9)
    R, h = solution_grid(10e-9, 1e-6, 50)
    b2 = np.random.default_rng(0).random(50)
    D = diffusion_coefficient(R, m.temperature, m.viscosity)
    np.testing.assert_allclose(
        g1_kernel(m, R, h) @ (b2 / (h * b2.sum())), field_correlation(m.tau, m.q, D, b2)
    )


@pytest.fixture(scope="module")
def lognormal():
    R, n = pdf_grid(size_distribution("lognormal", 100e-9, 0.2))
    m = synthetic_measurement(R, n, beta=0.8, noise=1e-3, rng=0)
    return R, n, m


def test_recovers_apparent_radius_and_noise(lognormal):
    R, n, m = lognormal
    r = fit_regularized(m, 5e-9, 2e-6, beta=0.8, baseline=1.0)
    b2 = n * intensity_rayleigh(R, m)
    # R_app = 1 / <1/R>_I, the radius of the mean decay rate.
    R_app = b2.sum() / (b2 / R).sum()
    assert 1 / (r.h * np.sum(r.intensity / r.R)) == pytest.approx(R_app, rel=0.02)
    assert r.sigma == pytest.approx(1e-3, rel=0.2)
    assert r.chi2_reduced == pytest.approx(1, abs=0.2)
    for G in (r.intensity, r.number, r.volume):
        assert np.all(G >= 0)
        assert r.h * G.sum() == pytest.approx(1)


def test_given_sigma_gives_unit_scale(lognormal):
    _, _, m = lognormal
    r = fit_regularized(m, 5e-9, 2e-6, beta=0.8, baseline=1.0, sigma=np.full(m.tau.size, 1e-3))
    assert r.sigma == pytest.approx(1, rel=0.2)
