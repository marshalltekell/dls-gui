"""Least-squares fit of a parametric number size distribution to DLS correlation data (SI units).

The model is the forward model of `synthetic.model_g2_minus_1`, with n_j = P(R_j) from
`distributions.size_distribution` on the grid of `distributions.pdf_grid`. The mean R_av and
coefficient of variation cv are fitted; β and B are held constant.

References
----------
Egelhaaf et al. (2025), Ch. 8 "Dynamic light scattering", Eqs. (27), (33), (36).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .cumulants import cumulants_linear
from .distributions import pdf_grid, size_distribution
from .measurement import Measurement
from .scattering import intensity_rayleigh
from .synthetic import model_g2_minus_1

# Lower bound on cv. Far below what DLS resolves; keeps the grid of `pdf_grid` from collapsing
# (r_min = r_max) when the fit runs to the monodisperse limit.
CV_MIN = 1e-4


@dataclass(frozen=True)
class DistributionFitResult:
    """Parametric size-distribution fit of one measurement.

    Attributes
    ----------
    family : str
        "normal", "lognormal" or "gamma".
    mean : float
        Mean radius R_av of the number distribution (m).
    cv : float
        Coefficient of variation σ_R / R_av of the number distribution (dimensionless).
    beta : float
        Coherence factor β (dimensionless); held constant.
    baseline : float
        Long-time baseline B of g_2 (dimensionless); held constant.
    stderr : dict
        Standard errors of "mean" (m) and "cv" (dimensionless).
    correlation : float
        Correlation coefficient of the fitted R_av and cv.
    chi2_reduced : float
        Sum of squared (weighted) residuals divided by degrees of freedom.
    n_grid : int
        Number of radii in the grid of P(R).
    """

    family: str
    mean: float
    cv: float
    beta: float
    baseline: float
    stderr: dict
    correlation: float
    chi2_reduced: float
    n_grid: int


def fit_size_distribution(
    measurement: Measurement,
    family: str,
    *,
    intensity: Callable = intensity_rayleigh,
    particle_refractive_index: complex | None = None,
    mean: float | None = None,
    cv: float | None = None,
    beta: float | None = None,
    baseline: float | None = None,
    n_grid: int = 401,
    sigma=None,
) -> DistributionFitResult:
    """Fit R_av and cv of a number distribution P(R) to g_2(τ) − 1, with β and B held constant.

    g_2(τ) = B + β [f^M(q, τ)]^2,  f^M from Eq. (36) with n_j = P(R_j)    Ch. 8 Eqs. (27), (36)

    Every point is fitted. Bounds R_av > 0 and cv ≥ CV_MIN (trust-region reflective). The fit runs in
    R_av / R_av,0, with R_av,0 the starting mean, so both parameters are of order one.

    Parameters
    ----------
    measurement : Measurement
        Correlation data and experimental conditions.
    family : str
        "normal", "lognormal" or "gamma"; see `size_distribution`.
    intensity : callable
        Scattering model from `dls_gui.scattering`.
    particle_refractive_index : complex, optional
        Particle refractive index n_p (dimensionless); required by intensity_mie.
    mean : float, optional
        Starting R_av (m). Default: R_app from `cumulants_linear`.
    cv : float, optional
        Starting cv (dimensionless). Default: √σ_D^2 from `cumulants_linear`.
    beta : float, optional
        Coherence factor β, held constant. Default: β from `cumulants_linear`.
    baseline : float, optional
        Baseline B, held constant. Default: B from `cumulants_linear` (1).
    n_grid : int
        Number of radii in the grid of P(R); see `pdf_grid`.
    sigma : numpy.ndarray, optional
        Standard deviation of each g_2 − 1 point; residuals are divided by it.
    """
    if None in (mean, cv, beta, baseline):
        start = cumulants_linear(measurement, order=2)
        mean = start.R_app if mean is None else mean
        cv = np.sqrt(start.sigma_D2) if cv is None else cv
        beta = start.beta if beta is None else beta
        baseline = start.baseline if baseline is None else baseline
    size_distribution(family, mean, cv)  # checks family and the starting values

    y = measurement.g2_minus_1
    w = np.ones(y.size) if sigma is None else 1 / np.asarray(sigma, dtype=float)
    mean0 = float(mean)

    def residual(p):
        R, n = pdf_grid(size_distribution(family, p[0] * mean0, p[1]), n_points=n_grid)
        model = model_g2_minus_1(
            R,
            n,
            measurement,
            intensity=intensity,
            particle_refractive_index=particle_refractive_index,
            beta=beta,
            baseline=baseline,
        )
        return w * (model - y)

    fit = least_squares(
        residual,
        [1.0, max(cv, CV_MIN)],
        bounds=([0.0, CV_MIN], [np.inf, np.inf]),
        method="trf",
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
    )

    # Covariance from the Jacobian, scaled by the reduced χ^2 (as scipy.optimize.curve_fit
    # with absolute_sigma=False); R_av mapped back from R_av / R_av,0.
    dof = y.size - 2
    chi2 = float(np.sum(fit.fun**2) / dof)
    cov = np.linalg.pinv(fit.jac.T @ fit.jac) * chi2
    se = np.sqrt(np.diag(cov))

    return DistributionFitResult(
        family=family,
        mean=float(fit.x[0] * mean0),
        cv=float(fit.x[1]),
        beta=float(beta),
        baseline=float(baseline),
        stderr={"mean": float(se[0] * mean0), "cv": float(se[1])},
        correlation=float(cov[0, 1] / (se[0] * se[1])),
        chi2_reduced=chi2,
        n_grid=int(n_grid),
    )
