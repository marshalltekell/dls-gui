import math

import numpy as np
import pytest

from dls_gui import intensity_mie, intensity_rayleigh, intensity_rgd, synthetic_measurement
from dls_gui.scattering import sphere_form_factor

M = synthetic_measurement(50e-9)  # supplies θ = 173°, λ_0 = 633 nm, n = 1.33
R = np.linspace(5e-9, 150e-9, 30)


def relative(b2):
    return b2 / b2[0]


def test_rayleigh_scales_as_R6():
    assert intensity_rayleigh([1e-9, 2e-9], M)[1] / intensity_rayleigh([1e-9, 2e-9], M)[0] == (
        pytest.approx(64.0, rel=1e-14)
    )


def reference_amplitude(x, terms=30):
    # 3 (sin x − x cos x) / x^3 = 3 Σ_k (−1)^k (2k + 2) x^(2k) / (2k + 3)!, summed far past
    # convergence; accurate to machine precision for x ≤ 2
    return sum(
        3 * (-1) ** k * (2 * k + 2) * x ** (2 * k) / math.factorial(2 * k + 3) for k in range(terms)
    )


@pytest.mark.parametrize("x", [0.0, 1e-6, 1e-3, 0.0999, 0.1, 0.1001, 0.5, 1.0, 2.0])
def test_form_factor_matches_reference_series(x):
    assert sphere_form_factor(x)[0] == pytest.approx(reference_amplitude(x) ** 2, rel=1e-13)


def test_form_factor_first_zero():
    # first zero: tan x = x at x = 4.493409457909064
    assert sphere_form_factor(4.493409457909064)[0] == pytest.approx(0.0, abs=1e-25)


def test_rgd_reduces_to_rayleigh_as_qR_to_0():
    r = np.array([1e-10, 2e-10])
    # qR ≈ 5e-3, so P = 1 − (qR)^2/5 + ... departs from 1 by ≈ 5e-6
    np.testing.assert_allclose(
        relative(intensity_rgd(r, M)), relative(intensity_rayleigh(r, M)), rtol=1e-5
    )


def test_mie_reduces_to_rayleigh_for_small_spheres():
    b2 = intensity_mie([1e-9, 2e-9], M, 1.45)
    assert b2[1] / b2[0] == pytest.approx(64.0, rel=1e-3)


def test_mie_reduces_to_rgd_as_m_to_1():
    # deviation scales with m − 1; largest near the form-factor zero
    mie = intensity_mie(R, M, M.solvent_refractive_index * (1 + 1e-4))
    np.testing.assert_allclose(relative(mie), relative(intensity_rgd(R, M)), rtol=1e-3)


def test_mie_absorption_sign_convention_is_irrelevant():
    np.testing.assert_allclose(intensity_mie(R, M, 1.6 + 0.1j), intensity_mie(R, M, 1.6 - 0.1j))


def test_mie_needs_particle_index():
    with pytest.raises(ValueError, match="particle_refractive_index"):
        intensity_mie(R, M, None)


def test_models_share_signature():
    for model in (intensity_rayleigh, intensity_rgd, intensity_mie):
        assert model(R, M, 1.45).shape == R.shape
