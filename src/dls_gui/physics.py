"""Physical relations shared across analysis methods (SI units)."""

import numpy as np
from scipy.constants import k as k_B


def diffusion_coefficient(radius, temperature: float, viscosity: float):
    """Stokes-Einstein diffusion coefficient D_0 = k_B T / (6πηR) (m^2/s).

    Egelhaaf et al. (2025), Ch. 8 "Dynamic light scattering", Eq. (33).

    Parameters
    ----------
    radius : float or numpy.ndarray
        Hydrodynamic radius R (m).
    temperature : float
        Temperature T (K).
    viscosity : float
        Solvent dynamic viscosity η (Pa·s).
    """
    return k_B * temperature / (6 * np.pi * viscosity * np.asarray(radius, dtype=float))


def hydrodynamic_radius(diffusion, temperature: float, viscosity: float):
    """Radius from Eq. (33) solved for R: R = k_B T / (6πηD) (m).

    Egelhaaf et al. (2025), Ch. 8, Eq. (33); with D = D̄ this is R_app, Eq. (47).

    Parameters
    ----------
    diffusion : float or numpy.ndarray
        Diffusion coefficient D (m^2/s).
    temperature : float
        Temperature T (K).
    viscosity : float
        Solvent dynamic viscosity η (Pa·s).
    """
    return k_B * temperature / (6 * np.pi * viscosity * np.asarray(diffusion, dtype=float))


def field_correlation(tau, q: float, diffusion, intensity_weights) -> np.ndarray:
    """Intermediate scattering function f^M(q, τ) of a dilute polydisperse suspension.

    f^M(q, τ) = Σ_j b_j^2 exp(-q^2 D_j τ) / Σ_j b_j^2

    Egelhaaf et al. (2025), Ch. 8 "Dynamic light scattering", Eq. (36).

    Parameters
    ----------
    tau : numpy.ndarray
        Delay times τ (s).
    q : float
        Scattering vector magnitude q (m^-1).
    diffusion : numpy.ndarray
        Diffusion coefficients D_j (m^2/s).
    intensity_weights : numpy.ndarray
        Scattered intensities n_j b_j^2 (any scale; normalized here).
    """
    tau = np.asarray(tau, dtype=float)
    D = np.atleast_1d(np.asarray(diffusion, dtype=float))
    b2 = np.atleast_1d(np.asarray(intensity_weights, dtype=float))
    return np.exp(-(q**2) * np.outer(tau, D)) @ b2 / b2.sum()
