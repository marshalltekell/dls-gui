"""Size distributions from DLS data by GENEREG regularization of g_1(τ) (SI units).

The intensity-weighted distribution G_I(ln R) of hydrodynamic radii is found from the field
correlation function

    g_1(τ) = ∫ G_I(ln R) exp(−q^2 D(R) τ) d ln R,  D(R) = k_B T / (6πηR)

the continuous form of Ch. 8 Eq. (36) with Eq. (33), discretized on a log grid of R as in
Roths Eq. (32). g_1 is taken from the data by the Siegert relation g_2 = B + β g_1^2 (Ch. 8
Eq. 27). Number and volume distributions follow from G_I by dividing by the scattered intensity
per particle b^2(R).

References
----------
Egelhaaf et al. (2025), Ch. 8 "Dynamic light scattering", Eqs. (27), (33), (36).
Roths, Marth, Weese, Honerkamp (2001), Comput. Phys. Commun. 139, 279-296.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .cumulants import _n_fit_points, cumulants_linear
from .genereg import LinearKernel, Regularizer, genereg, solution_grid
from .measurement import Measurement
from .physics import diffusion_coefficient
from .scattering import intensity_rayleigh

# Decades of log10 λ searched for λ_SC from 10^-2. λ_SC of g_1 data on a curvature regularizer
# is typically 1e-10 to 1e-6, beyond the 12 decades of the GENEREG examples.
LAM_RANGE = 20.0


@dataclass(frozen=True)
class RegularizedFitResult:
    """Regularized size distribution of one measurement.

    The distributions are densities per unit ln R, each normalized to Σ_j h G(ln R_j) = 1.

    Attributes
    ----------
    R : numpy.ndarray
        Radii R_j (m), log-spaced.
    h : float
        Grid step Δ ln R (dimensionless).
    intensity : numpy.ndarray
        Intensity-weighted distribution G_I(ln R_j).
    intensity_err : numpy.ndarray
        Standard error of G_I(ln R_j), Roths Eq. (47), on the same scale.
    number : numpy.ndarray
        Number-weighted distribution G_N ∝ G_I / b^2(R).
    volume : numpy.ndarray
        Volume-weighted distribution G_V ∝ G_N R^3.
    lam : float
        Regularization parameter λ.
    sigma : float
        Estimated error scale σ (Roths Eq. 24): the standard deviation of g_2 − 1 if `sigma`
        was not given, otherwise the factor on the given standard deviations (≈ 1 if they are
        correct).
    beta : float
        Coherence factor β (dimensionless); held constant.
    baseline : float
        Long-time baseline B of g_2 (dimensionless); held constant.
    n_points : int
        Number of leading data points used.
    g1 : numpy.ndarray
        g_1(τ) from the data, at the points used.
    g1_fit : numpy.ndarray
        g_1(τ) of the regularized solution, at the points used.
    chi2_reduced : float
        ‖(g_1 − g_1,fit) / (σ σ_i)‖^2 / n_points.
    """

    R: np.ndarray
    h: float
    intensity: np.ndarray
    intensity_err: np.ndarray
    number: np.ndarray
    volume: np.ndarray
    lam: float
    sigma: float
    beta: float
    baseline: float
    n_points: int
    g1: np.ndarray
    g1_fit: np.ndarray
    chi2_reduced: float


def g1_kernel(measurement: Measurement, R, h: float, tau=None) -> np.ndarray:
    """K_ij = h exp(−q^2 D(R_j) τ_i), so that g_1(τ_i) = Σ_j K_ij G_I(ln R_j).

    Ch. 8 Eqs. (33), (36); quadrature as Roths Eq. (32).

    Parameters
    ----------
    measurement : Measurement
        Delay times τ and experimental conditions.
    R : numpy.ndarray
        Radii R_j (m) of a log grid with step h in ln R.
    h : float
        Grid step Δ ln R.
    tau : numpy.ndarray, optional
        Delay times τ_i (s). Default: measurement.tau.
    """
    tau = measurement.tau if tau is None else np.asarray(tau, dtype=float)
    D = diffusion_coefficient(R, measurement.temperature, measurement.viscosity)
    return h * np.exp(-(measurement.q**2) * np.outer(tau, D))


def fit_regularized(
    measurement: Measurement,
    r_min: float,
    r_max: float,
    *,
    n_grid: int = 100,
    regularization: str = "curvature",
    alpha: float = 0.0,
    n_alpha: int = 1,
    positive: bool = True,
    lam: float | None = None,
    beta: float | None = None,
    baseline: float | None = None,
    cutoff: float = 1e-3,
    sigma=None,
    intensity: Callable = intensity_rayleigh,
    particle_refractive_index: complex | None = None,
) -> RegularizedFitResult:
    """Intensity-, number- and volume-weighted distributions of R from g_2(τ) − 1 by GENEREG.

    g_1 = √((g_2 − B) / β)  (Ch. 8 Eq. 27), with β and B held constant. Noise of standard
    deviation s_i on g_2 − 1 gives s_i / (2β g_1) on g_1, which sets the error model σ_i of
    Roths Eq. (5).

    Parameters
    ----------
    measurement : Measurement
        Correlation data and experimental conditions.
    r_min, r_max : float
        Ends of the log grid of R (m).
    n_grid : int
        Number of radii in the grid.
    regularization : str
        Kind of `Regularizer`: "identity", "curvature", "curvature_zero_ends" or
        "edge_preserving".
    alpha : float
        Edge preservation parameter α (edge_preserving only).
    n_alpha : int
        GNC levels for edge_preserving (Roths Eq. 51).
    positive : bool
        Constrain G_I ≥ 0.
    lam : float, optional
        Fixed regularization parameter λ. Default: λ_SC (Roths Sec. 3.2).
    beta : float, optional
        Coherence factor β, held constant. Default: β from `cumulants_linear`.
    baseline : float, optional
        Baseline B, held constant. Default: B from `cumulants_linear` (1).
    cutoff : float
        Use the leading points up to the first one where (g_2 − B)/β falls to or below
        cutoff × its maximum.
    sigma : numpy.ndarray, optional
        Standard deviation of each g_2 − 1 point; then σ ≈ 1 is expected. Default: equal,
        unknown standard deviation, estimated as σ.
    intensity : callable
        Scattering model from `dls_gui.scattering`, for b^2(R).
    particle_refractive_index : complex, optional
        Particle refractive index n_p (dimensionless); required by intensity_mie.
    """
    if beta is None or baseline is None:
        start = cumulants_linear(measurement, order=2)
        beta = start.beta if beta is None else beta
        baseline = start.baseline if baseline is None else baseline

    y = (measurement.g2_minus_1 - (baseline - 1)) / beta
    n = _n_fit_points(y, cutoff, 2)
    g1 = np.sqrt(y[:n])
    s_g2 = np.ones(n) if sigma is None else np.asarray(sigma, dtype=float)[:n]
    sigma_i = s_g2 / (2 * beta * g1)

    R, h = solution_grid(r_min, r_max, n_grid, spacing="log")
    kernel = LinearKernel(g1_kernel(measurement, R, h, measurement.tau[:n]))
    reg = Regularizer(regularization, n_grid, h, alpha)
    r = genereg(
        g1,
        kernel,
        reg,
        R,
        sigma_i=sigma_i,
        lam=lam,
        positive=positive,
        n_alpha=n_alpha,
        lam_range=LAM_RANGE,
    )

    def normalize(G):
        return G / (h * G.sum())

    area = h * r.f.sum()
    number = r.f / intensity(R, measurement, particle_refractive_index)
    return RegularizedFitResult(
        R=R,
        h=float(h),
        intensity=r.f / area,
        intensity_err=r.f_err / area,
        number=normalize(number),
        volume=normalize(number * R**3),
        lam=r.lam,
        sigma=r.sigma,
        beta=float(beta),
        baseline=float(baseline),
        n_points=int(n),
        g1=g1,
        g1_fit=r.fit,
        chi2_reduced=r.chi2 / (r.sigma**2 * n),
    )
