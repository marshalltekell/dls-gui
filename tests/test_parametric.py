import numpy as np
import pytest

from dls_gui import (
    fit_size_distribution,
    intensity_mie,
    intensity_rayleigh,
    model_g2_minus_1,
    pdf_grid,
    size_distribution,
    synthetic_measurement,
)
from dls_gui.parametric import CV_MIN

FAMILIES = ["normal", "lognormal", "gamma"]
MODELS = [(intensity_rayleigh, None), (intensity_mie, 1.45)]


def measure(family, mean, cv, intensity, n_p, **kw):
    R, n = pdf_grid(size_distribution(family, mean, cv))
    return synthetic_measurement(
        R, n, intensity=intensity, particle_refractive_index=n_p, beta=0.8, **kw
    )


def test_model_matches_synthetic_measurement():
    R, n = pdf_grid(size_distribution("gamma", 50e-9, 0.3))
    m = synthetic_measurement(R, n, beta=0.7, baseline=1.001)
    np.testing.assert_allclose(
        model_g2_minus_1(R, n, m, beta=0.7, baseline=1.001), m.g2_minus_1, rtol=1e-14
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("intensity, n_p", MODELS)
def test_noise_free_recovers_inputs(family, intensity, n_p):
    m = measure(family, 100e-9, 0.2, intensity, n_p)
    r = fit_size_distribution(
        m, family, intensity=intensity, particle_refractive_index=n_p, beta=0.8, baseline=1.0
    )
    assert r.mean == pytest.approx(100e-9, rel=1e-8)
    assert r.cv == pytest.approx(0.2, rel=1e-8)


@pytest.mark.parametrize("family", FAMILIES)
def test_noisy_fit_within_three_stderr(family):
    m = measure(family, 100e-9, 0.2, intensity_rayleigh, None, noise=1e-3, rng=0)
    r = fit_size_distribution(m, family, beta=0.8, baseline=1.0)
    assert abs(r.mean - 100e-9) < 3 * r.stderr["mean"]
    assert abs(r.cv - 0.2) < 3 * r.stderr["cv"]
    assert -1 <= r.correlation <= 1


def test_beta_and_baseline_held_constant():
    R, n = pdf_grid(size_distribution("lognormal", 100e-9, 0.2))
    m = synthetic_measurement(R, n, beta=0.75, baseline=1.001)
    r = fit_size_distribution(m, "lognormal", beta=0.75, baseline=1.001)
    assert (r.beta, r.baseline) == (0.75, 1.001)
    assert r.cv == pytest.approx(0.2, rel=1e-8)


def test_mismatched_constants_stop_at_cv_bound():
    # β too low and B too high: the fit runs to the monodisperse limit and stops at CV_MIN.
    m = measure("lognormal", 100e-9, 0.2, intensity_rayleigh, None)
    r = fit_size_distribution(m, "lognormal", beta=0.75, baseline=1.001)
    assert r.cv == pytest.approx(CV_MIN)


def test_defaults_from_cumulants_linear():
    m = measure("lognormal", 100e-9, 0.2, intensity_rayleigh, None)
    r = fit_size_distribution(m, "lognormal")
    assert r.baseline == 1.0
    assert r.beta == pytest.approx(0.8, rel=1e-2)


def test_rejects_unknown_family():
    m = measure("gamma", 100e-9, 0.2, intensity_rayleigh, None)
    with pytest.raises(ValueError, match="family"):
        fit_size_distribution(m, "weibull")
