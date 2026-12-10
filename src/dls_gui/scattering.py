"""Scattered intensity b_j^2 of homogeneous spheres at the measurement angle (SI units).

All functions share the signature (radius, measurement, particle_refractive_index) and return
b_j^2 up to a factor common to every radius. Only these ratios enter Eq. (36) of Egelhaaf et
al. (2025), Ch. 8, which is normalized by Σ_j b_j^2. Each model drops different common factors,
so values from different models must not be combined. Vertically polarized incident light is
assumed, detected in the horizontal scattering plane.
"""

import miepython
import numpy as np

from .measurement import Measurement


def intensity_rayleigh(
    radius, measurement: Measurement, particle_refractive_index: complex | None = None
) -> np.ndarray:
    """b_j^2 ∝ R_j^6, the limit qR ≪ 1.

    Egelhaaf et al. (2025), Ch. 8 "Dynamic light scattering", Eqs. (45), (46) with d = 3
    (homogeneous spheres). The contrast factor is common to all radii and is dropped, so
    `measurement` and `particle_refractive_index` are unused.

    Parameters
    ----------
    radius : float or numpy.ndarray
        Particle radii R_j (m).
    measurement : Measurement
        Unused; kept for a common signature.
    particle_refractive_index : complex, optional
        Unused; kept for a common signature.
    """
    R = np.atleast_1d(np.asarray(radius, dtype=float))
    return R**6


def sphere_form_factor(x) -> np.ndarray:
    """Form factor of a homogeneous sphere P(x) = [3 (sin x − x cos x) / x^3]^2, x = qR.

    Bohren and Huffman (1983), "Absorption and Scattering of Light by Small Particles", Sec. 6.2,
    p. 163 (unnumbered): f(θ) = 3 (sin u − u cos u) / u^3 with u = 2x sin(θ/2) = qR, and P = f^2.
    Also Guinier and Fournet (1955), "Small-Angle Scattering of X-Rays", Wiley. P = b^2(q) / b^2(0)
    as defined in Egelhaaf et al. (2025), Ch. 8, Section 3.2.1, point 7.

    For x < 0.1 the closed form loses digits to cancellation in sin x − x cos x, so the
    series 1 − x^2/10 + x^4/280 − x^6/15120 is used instead (error < 1e-13). Series order and
    cutoff follow sasmodels `sas_3j1x_x` (SasView, models/lib/sas_3j1x_x.c).

    Parameters
    ----------
    x : float or numpy.ndarray
        qR (dimensionless).
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    small = np.abs(x) < 0.1
    xs = np.where(small, 1.0, x)  # placeholder where the series is used, avoids 0/0
    x2 = x**2
    series = 1 + x2 * (-1 / 10 + x2 * (1 / 280 + x2 * (-1 / 15120)))
    amplitude = np.where(small, series, 3 * (np.sin(xs) - xs * np.cos(xs)) / xs**3)
    return amplitude**2


def intensity_rgd(
    radius, measurement: Measurement, particle_refractive_index: complex | None = None
) -> np.ndarray:
    """b_j^2 ∝ R_j^6 P(q R_j), Rayleigh-Gans-Debye.

    Bohren and Huffman (1983), Eq. (6.9): S_1 = −(ik^3/2π)(m − 1) v f(θ, φ), so for vertically
    polarized light |S_1|^2 ∝ (m − 1)^2 v^2 f^2 ∝ R^6 P(qR). Valid for |m − 1| ≪ 1 and
    kd|m − 1| ≪ 1 with d = 2R, Eqs. (6.2), (6.3); m = n_p/n and k = 2πn/λ_0. The contrast
    factor (m − 1)^2 is common to all radii and is dropped, so `particle_refractive_index` is
    unused. P from `sphere_form_factor`; q from `measurement.q`.

    Parameters
    ----------
    radius : float or numpy.ndarray
        Particle radii R_j (m).
    measurement : Measurement
        Supplies q (m^-1).
    particle_refractive_index : complex, optional
        Unused; kept for a common signature.
    """
    R = np.atleast_1d(np.asarray(radius, dtype=float))
    return R**6 * sphere_form_factor(measurement.q * R)


def intensity_mie(
    radius, measurement: Measurement, particle_refractive_index: complex
) -> np.ndarray:
    """b_j^2 ∝ |S_1(θ; m, x_j)|^2, Mie theory for homogeneous spheres.

    For vertically polarized incident light the intensity scattered into the horizontal plane is
    I_0 |S_1|^2 / (k^2 r^2); Bohren and Huffman (1983), "Absorption and Scattering of Light by
    Small Particles", Sec. 4.4, p. 113. I_0, k and r are common to all radii and are dropped.
    S_1 from miepython with norm="wiscombe" (unnormalized, so the size dependence is kept).

    m = n_p / n,  x_j = k R_j = 2πn R_j / λ_0,  μ = cos θ.

    Parameters
    ----------
    radius : float or numpy.ndarray
        Particle radii R_j (m).
    measurement : Measurement
        Supplies n, λ_0 and θ.
    particle_refractive_index : complex
        Particle refractive index n_p + i κ_p (dimensionless); κ_p is the absorption index.
    """
    if particle_refractive_index is None:
        raise ValueError("intensity_mie needs particle_refractive_index")
    R = np.atleast_1d(np.asarray(radius, dtype=float))
    n = measurement.solvent_refractive_index
    m = complex(particle_refractive_index) / n
    x = 2 * np.pi * n * R / measurement.wavelength
    mu = np.cos(measurement.angle)
    return np.array([abs(miepython.S1_S2(m, xj, mu, norm="wiscombe")[0][0]) ** 2 for xj in x])
