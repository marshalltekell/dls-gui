"""Method of cumulants for DLS correlation data: linear and nonlinear fits (SI units).

References
----------
Egelhaaf et al. (2025), Ch. 8 "Dynamic light scattering", Eqs. (27), (38), (39), (44), (47).
Frisken (2001), Appl. Opt. 40, 4087-4091, Eqs. (2), (12)-(13), (16), (18), (22), (23).
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import least_squares

from .measurement import Measurement
from .physics import hydrodynamic_radius


@dataclass(frozen=True)
class CumulantsResult:
    """Cumulants fit of one measurement.

    The second and third cumulants equal the second and third moments about the mean,
    κ_2 = μ_2 and κ_3 = μ_3 (Frisken Eqs. 12, 13), so one set of fields serves every method.

    Attributes
    ----------
    gamma_mean : float
        Mean decay rate Γ̄ = κ_1 of f^M(q, τ) (s^-1).
    mu2 : float
        Second moment about the mean μ_2 = κ_2 of the decay-rate distribution (s^-2).
    mu3 : float or None
        Third moment about the mean μ_3 = κ_3 (s^-3); None for a second-order fit.
    sigma_D2 : float
        Relative variance σ_D^2 = μ_2 / Γ̄^2 (dimensionless), Ch. 8 Eq. (39). Equal to the
        ISO 22412 polydispersity index.
    D_mean : float
        Intensity-weighted mean diffusion coefficient D̄ = Γ̄ / q^2 (m^2/s), Ch. 8 Eq. (38).
    R_app : float
        Apparent hydrodynamic radius R_app = k_B T / (6πηD̄) (m), Ch. 8 Eq. (47).
    beta : float
        Coherence factor β (dimensionless).
    baseline : float
        Long-time baseline B of g_2 (dimensionless); fixed at 1 in the linear fit.
    n_points : int
        Number of leading data points used in the fit.
    stderr : dict or None
        Standard errors of the fitted parameters, keyed by field name; nonlinear fits only.
    chi2_reduced : float or None
        Sum of squared (weighted) residuals divided by degrees of freedom; nonlinear fits only.
    method : str
        Fitted form of g_2: "cumulant" (Frisken Eq. 18; linear and cumulant fits) or "moment"
        (Frisken Eq. 23).
    """

    gamma_mean: float
    mu2: float
    mu3: float | None
    sigma_D2: float
    D_mean: float
    R_app: float
    beta: float
    baseline: float
    n_points: int
    stderr: dict | None = None
    chi2_reduced: float | None = None
    method: str = "cumulant"


def _n_fit_points(y: np.ndarray, cutoff: float | None, n_params: int) -> int:
    """Leading points up to the first one where y falls to or below cutoff × max(y)."""
    if cutoff is None:
        n = y.size
    else:
        if not 0 < cutoff < 1:
            raise ValueError(f"cutoff must be in (0, 1), got {cutoff}")
        below = np.flatnonzero(y <= cutoff * y.max())
        n = int(below[0]) if below.size else y.size
    if n < n_params + 1:
        raise ValueError(f"only {n} points in the fit range; need at least {n_params + 1}")
    return n


def _check_order(order: int) -> None:
    if order not in (2, 3):
        raise ValueError(f"order must be 2 or 3, got {order}")


def _result(
    measurement, gamma_mean, mu2, mu3, beta, baseline, n, stderr=None, chi2=None, method="cumulant"
):
    D_mean = float(gamma_mean / measurement.q**2)
    return CumulantsResult(
        gamma_mean=float(gamma_mean),
        mu2=float(mu2),
        mu3=None if mu3 is None else float(mu3),
        sigma_D2=float(mu2 / gamma_mean**2),
        D_mean=D_mean,
        R_app=float(hydrodynamic_radius(D_mean, measurement.temperature, measurement.viscosity)),
        beta=float(beta),
        baseline=float(baseline),
        n_points=int(n),
        stderr=stderr,
        chi2_reduced=None if chi2 is None else float(chi2),
        method=method,
    )


def cumulants_linear(
    measurement: Measurement, cutoff: float = 0.1, order: int = 2
) -> CumulantsResult:
    """Linear least-squares fit of ln[g_2(τ) − 1], baseline fixed at B = 1.

    Siegert relation g_2 − 1 = β [g_1]^2 (Frisken Eq. 2 with B = 1; Ch. 8 Eq. 27) applied to
    the cumulant expansion of ln g_1 (Frisken Eq. 16; Ch. 8 Eq. 44):

        ln[g_2(τ) − 1] = ln β − 2Γ̄τ + κ_2 τ^2 − (κ_3/3) τ^3

    so a polynomial fit c_0 + c_1 τ + c_2 τ^2 [+ c_3 τ^3] gives

        β = exp(c_0),  Γ̄ = −c_1/2,  μ_2 = κ_2 = c_2,  μ_3 = κ_3 = −3 c_3.

    Frisken prints this as her Eq. (17) with ln(β)/2 − Γ̄τ + κ_2 τ^2/2! − κ_3 τ^3/3! on the
    right, which equals (1/2) ln[g_2 − 1]; the factor 1/2 is missing from her left side.

    Points are weighted by g_2 − 1, since for constant noise on g_2 − 1 the standard deviation
    of ln[g_2 − 1] scales as 1 / (g_2 − 1).

    Parameters
    ----------
    measurement : Measurement
        Correlation data and experimental conditions.
    cutoff : float
        Fit the leading points up to the first one where g_2 − 1 falls to or below
        cutoff × max(g_2 − 1). The expansion is in Γ̄τ, so later points add bias.
    order : int
        2 (fit Γ̄, μ_2) or 3 (also μ_3).
    """
    _check_order(order)
    y = measurement.g2_minus_1
    n = _n_fit_points(y, cutoff, order + 1)
    t, yy = measurement.tau[:n], y[:n]
    c = Polynomial.fit(t, np.log(yy), deg=order, w=yy).convert().coef
    mu3 = -3 * c[3] if order == 3 else None
    return _result(measurement, -c[1] / 2, c[2], mu3, np.exp(c[0]), 1.0, n)


def _cumulant_model(s, p):
    """Frisken Eq. (18) minus 1 in s = Γ_0 τ: (B − 1) + β exp(−2gs + m_2 s^2 − m_3 s^3/3)."""
    a, beta, g, m2 = p[:4]
    m3 = p[4] if p.size == 5 else 0.0
    return a + beta * np.exp(-2 * g * s + m2 * s**2 - m3 * s**3 / 3)


def _moment_model(s, p):
    """Frisken Eq. (23) minus 1 in s = Γ_0 τ: (B − 1) + β e^(−2gs) (1 + m_2 s^2/2 − m_3 s^3/6)^2."""
    a, beta, g, m2 = p[:4]
    m3 = p[4] if p.size == 5 else 0.0
    return a + beta * np.exp(-2 * g * s) * (1 + m2 * s**2 / 2 - m3 * s**3 / 6) ** 2


_MODELS = {"cumulant": _cumulant_model, "moment": _moment_model}


def fitted_g2_minus_1(result: CumulantsResult, tau) -> np.ndarray:
    """g_2(τ) − 1 of a fitted model at lag times τ (s).

    Evaluates Frisken (2001) Eq. (18) or Eq. (23), as given by `result.method`, minus 1:

        g_2(τ) − 1 = (B − 1) + β exp(−2Γ̄τ + μ_2 τ^2 − (μ_3/3) τ^3)               Eq. (18)
        g_2(τ) − 1 = (B − 1) + β exp(−2Γ̄τ) (1 + (μ_2/2!) τ^2 − (μ_3/3!) τ^3)^2   Eq. (23)

    with μ_3 = 0 for a second-order fit.
    """
    tau = np.asarray(tau, dtype=float)
    p = [result.baseline - 1, result.beta, result.gamma_mean, result.mu2]
    if result.mu3 is not None:
        p.append(result.mu3)
    return _MODELS[result.method](tau, np.array(p))


def _fit_nonlinear(method, measurement, cutoff, order, sigma):
    model = _MODELS[method]
    _check_order(order)
    n_params = order + 2  # B, β, Γ̄, μ_2 [, μ_3]
    y = measurement.g2_minus_1
    n = _n_fit_points(y, cutoff, n_params)
    tau, yy = measurement.tau[:n], y[:n]
    w = np.ones(n) if sigma is None else 1 / np.asarray(sigma, dtype=float)[:n]

    # Starting values from the second-order linear fit (baseline 1, μ_3 = 0). The fit runs in
    # s = Γ_0 τ with Γ_0 the starting Γ̄, so every parameter is of order one.
    start = cumulants_linear(measurement, order=2)
    gamma0 = start.gamma_mean
    s = gamma0 * tau
    p0 = np.array([0.0, start.beta, 1.0, start.mu2 / gamma0**2] + [0.0] * (order - 2))
    with np.errstate(over="ignore"):
        if not np.all(np.isfinite(model(s, p0))):
            raise ValueError(
                "model overflows at the largest τ in the fit range; Eq. (18) diverges at large "
                "τ, so use a smaller cutoff or moments_nonlinear"
            )

    fit = least_squares(
        lambda p: w * (model(s, p) - yy), p0, method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14
    )
    a, beta, g, m2 = fit.x[:4]
    m3 = fit.x[4] if order == 3 else None

    # Covariance from the Jacobian, scaled by the reduced χ^2 (as scipy.optimize.curve_fit
    # with absolute_sigma=False), then mapped back to dimensional parameters.
    dof = n - n_params
    chi2 = float(np.sum(fit.fun**2) / dof)
    cov = np.linalg.pinv(fit.jac.T @ fit.jac) * chi2
    se = np.sqrt(np.diag(cov))
    scale = [1.0, 1.0, gamma0, gamma0**2, gamma0**3]
    names = ["baseline", "beta", "gamma_mean", "mu2", "mu3"]
    stderr = {k: float(se[i] * scale[i]) for i, k in enumerate(names[:n_params])}

    return _result(
        measurement,
        g * gamma0,
        m2 * gamma0**2,
        None if m3 is None else m3 * gamma0**3,
        beta,
        1 + a,
        n,
        stderr,
        chi2,
        method,
    )


def cumulants_nonlinear(
    measurement: Measurement, cutoff: float | None = 0.1, order: int = 2, sigma=None
) -> CumulantsResult:
    """Nonlinear least-squares fit of the cumulant form of g_2, baseline B free.

        g_2(τ) = B + β exp(−2Γ̄τ + κ_2 τ^2 − (κ_3/3) τ^3)          Frisken (2001), Eq. (18)

    The +κ_2 τ^2 term makes the model grow without bound at large τ, so by default only the
    leading points are fitted (see `cutoff`).

    Parameters
    ----------
    measurement : Measurement
        Correlation data and experimental conditions.
    cutoff : float or None
        Fit the leading points up to the first one where g_2 − 1 falls to or below
        cutoff × max(g_2 − 1); None fits every point.
    order : int
        2 (fit B, β, Γ̄, μ_2) or 3 (also μ_3).
    sigma : numpy.ndarray, optional
        Standard deviation of each g_2 − 1 point; residuals are divided by it.
    """
    return _fit_nonlinear("cumulant", measurement, cutoff, order, sigma)


def moments_nonlinear(
    measurement: Measurement, cutoff: float | None = None, order: int = 2, sigma=None
) -> CumulantsResult:
    """Nonlinear least-squares fit of the moment form of g_2, baseline B free.

        g_2(τ) = B + β exp(−2Γ̄τ) (1 + (μ_2/2!) τ^2 − (μ_3/3!) τ^3)^2   Frisken (2001), Eq. (23)

    from the Siegert relation (Eq. 2) and the expansion of g_1 in moments about the mean
    (Eq. 22). The prefactor exp(−2Γ̄τ) keeps the model bounded at large τ, so by default every
    point is fitted.

    Parameters
    ----------
    measurement : Measurement
        Correlation data and experimental conditions.
    cutoff : float or None
        Fit the leading points up to the first one where g_2 − 1 falls to or below
        cutoff × max(g_2 − 1); None (default) fits every point.
    order : int
        2 (fit B, β, Γ̄, μ_2) or 3 (also μ_3).
    sigma : numpy.ndarray, optional
        Standard deviation of each g_2 − 1 point; residuals are divided by it.
    """
    return _fit_nonlinear("moment", measurement, cutoff, order, sigma)
