"""Method of cumulants (second order) for DLS correlation data (SI units)."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial

from .measurement import Measurement
from .physics import hydrodynamic_radius


@dataclass(frozen=True)
class CumulantsResult:
    """Second-order cumulants fit of one measurement.

    Attributes
    ----------
    D_mean : float
        Intensity-weighted mean diffusion coefficient D̄ (m^2/s), Eq. (38).
    sigma_D2 : float
        Relative variance σ_D^2 of the intensity-weighted distribution of D (dimensionless),
        Eq. (39). Equal to the ISO 22412 polydispersity index.
    R_app : float
        Apparent hydrodynamic radius R_app = k_B T / (6πηD̄) (m), Eq. (47).
    gamma_mean : float
        Mean decay rate Γ̄ = D̄ q^2 of f^M(q, τ) (s^-1).
    beta : float
        Coherence factor β (dimensionless), Eq. (27).
    n_points : int
        Number of leading data points used in the fit.
    """

    D_mean: float
    sigma_D2: float
    R_app: float
    gamma_mean: float
    beta: float
    n_points: int


def cumulants(measurement: Measurement, cutoff: float = 0.1) -> CumulantsResult:
    """Fit ln[g_2(τ) − 1] with a quadratic in τ (second-order cumulants).

    Combining Eq. (27), g_2 − 1 = β (f^M)^2, with Eq. (44) truncated after the second term:

        ln[g_2(τ) − 1] = ln β − 2 D̄ q^2 τ + σ_D^2 (D̄ q^2 τ)^2

    so a fit c_0 + c_1 τ + c_2 τ^2 gives

        β = exp(c_0),  D̄ = −c_1 / (2 q^2),  σ_D^2 = 4 c_2 / c_1^2.

    Egelhaaf et al. (2025), Ch. 8 "Dynamic light scattering", Eqs. (27), (38), (39), (44), (47).

    The fit is a linear least-squares fit of ln[g_2 − 1] (ref. [18, 20] of Ch. 8). Points are
    weighted by g_2 − 1, since for constant noise on g_2 − 1 the standard deviation of
    ln[g_2 − 1] scales as 1 / (g_2 − 1).

    Parameters
    ----------
    measurement : Measurement
        Correlation data and experimental conditions.
    cutoff : float
        Fit the leading points up to the first one where g_2 − 1 falls to or below
        cutoff × max(g_2 − 1). Eq. (44) is an expansion in D̄ q^2 τ, so later points add bias.
    """
    if not 0 < cutoff < 1:
        raise ValueError(f"cutoff must be in (0, 1), got {cutoff}")

    tau = measurement.tau
    y = measurement.g2_minus_1
    below = np.flatnonzero(y <= cutoff * y.max())
    n = below[0] if below.size else y.size
    if n < 4:
        raise ValueError(f"only {n} points above cutoff; need at least 4 for a quadratic fit")

    t, yy = tau[:n], y[:n]
    c0, c1, c2 = Polynomial.fit(t, np.log(yy), deg=2, w=yy).convert().coef

    q2 = measurement.q**2
    D_mean = float(-c1 / (2 * q2))
    return CumulantsResult(
        D_mean=D_mean,
        sigma_D2=float(4 * c2 / c1**2),
        R_app=float(hydrodynamic_radius(D_mean, measurement.temperature, measurement.viscosity)),
        gamma_mean=float(D_mean * q2),
        beta=float(np.exp(c0)),
        n_points=int(n),
    )
