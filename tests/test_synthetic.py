import numpy as np
import pytest

from dls_gui import intensity_mie, intensity_rgd, synthetic_measurement
from dls_gui.physics import diffusion_coefficient, field_correlation


def test_monodisperse_is_single_exponential():
    # Eqs. (27), (34): g_2 − 1 = β exp(−2 q^2 D_0 τ)
    m = synthetic_measurement(50e-9, beta=0.7)
    D0 = diffusion_coefficient(50e-9, m.temperature, m.viscosity)
    expected = 0.7 * np.exp(-2 * m.q**2 * D0 * m.tau)
    np.testing.assert_allclose(m.g2_minus_1, expected, rtol=1e-12)


def test_field_correlation_is_one_at_zero_lag():
    assert field_correlation([0.0], 1e7, [1e-12, 5e-12], [1.0, 3.0])[0] == pytest.approx(1.0)


def test_field_correlation_weights_are_normalized():
    a = field_correlation(np.logspace(-6, -2, 5), 1e7, [1e-12, 5e-12], [1.0, 3.0])
    b = field_correlation(np.logspace(-6, -2, 5), 1e7, [1e-12, 5e-12], [10.0, 30.0])
    np.testing.assert_allclose(a, b, rtol=1e-14)


def test_intensity_weights_scale_as_R_to_2d():
    # Eqs. (45), (46): equal numbers of R and 2R spheres (d = 3) scatter in ratio 1 : 2^6
    R = np.array([50e-9, 100e-9])
    m = synthetic_measurement(R, beta=1.0)
    D = diffusion_coefficient(R, m.temperature, m.viscosity)
    f = (np.exp(-(m.q**2) * D[0] * m.tau) + 64 * np.exp(-(m.q**2) * D[1] * m.tau)) / 65
    np.testing.assert_allclose(m.g2_minus_1, f**2, rtol=1e-12)


def test_noise_is_reproducible_with_seed():
    a = synthetic_measurement(50e-9, noise=1e-3, rng=1)
    b = synthetic_measurement(50e-9, noise=1e-3, rng=1)
    np.testing.assert_array_equal(a.g2_minus_1, b.g2_minus_1)


def test_intensity_model_is_used():
    R = np.array([50e-9, 100e-9])
    for model in (intensity_rgd, intensity_mie):
        m = synthetic_measurement(R, intensity=model, particle_refractive_index=1.45, beta=1.0)
        D = diffusion_coefficient(R, m.temperature, m.viscosity)
        expected = field_correlation(m.tau, m.q, D, model(R, m, 1.45)) ** 2
        np.testing.assert_allclose(m.g2_minus_1, expected, rtol=1e-12)


def test_baseline_offsets_g2():
    # Frisken (2001) Eq. (2): g_2 = B + β [g_1]^2
    a = synthetic_measurement(50e-9)
    b = synthetic_measurement(50e-9, baseline=1.002)
    np.testing.assert_allclose(b.g2_minus_1 - a.g2_minus_1, 0.002, rtol=1e-12)
