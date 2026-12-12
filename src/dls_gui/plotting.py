"""Matplotlib figures of DLS correlation data (SI units), in the package style.

The style (style/dls.mplstyle) is applied inside each call only, so the caller's rcParams are
left unchanged. Plot functions take an optional Axes and return the Axes.
"""

import contextlib
import functools
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from .cumulants import CumulantsResult, fitted_g2_minus_1
from .distributions import pdf_grid, size_distribution
from .measurement import Measurement
from .parametric import DistributionFitResult
from .regularized import RegularizedFitResult
from .scattering import intensity_rayleigh
from .synthetic import model_g2_minus_1

STYLE = Path(__file__).parent / "style" / "dls.mplstyle"

# Single-panel figure size (in)
WIDTH = 0.75 * 5.6
HEIGHT = 0.6 * 4.2


@contextlib.contextmanager
def dls_style():
    """Set the style's rcParams while the block runs; restore only those keys afterwards.

    plt.style.context would restore every rcParam, including 'interactive', which the inline
    notebook backend switches on when it first loads; restoring it hides later figures.
    """
    rc = matplotlib.rc_params_from_file(STYLE, use_default_template=False)
    orig = {k: matplotlib.rcParams[k] for k in rc}
    matplotlib.rcParams.update(rc)
    try:
        yield
    finally:
        matplotlib.rcParams.update(orig)


def styled(fn):
    """Run a plot function under `dls_style`."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with dls_style():
            return fn(*args, **kwargs)

    return wrapper


@styled
def subplots(ncols: int = 1):
    """Figure with a row of `ncols` Axes in the package style; returns (fig, ax or axes)."""
    return plt.subplots(1, ncols, figsize=(ncols * WIDTH, HEIGHT), layout="constrained")


def save_figure(fig, directory, name: str, dpi: int = 300) -> Path:
    """Save `fig` as `directory`/`name`.png, creating `directory` if needed; return the path."""
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path, dpi=dpi)
    return path


def _plot_vs_tau(ax, tau, y, ylabel, xscale, label, color):
    if ax is None:
        _, ax = subplots()
    ax.plot(tau, y, linewidth=1, color=color, label=label)
    ax.set_xscale(xscale)
    ax.set_xlim(tau[0], tau[-1])
    ax.set_xlabel(r"$\tau$ (s)")
    ax.set_ylabel(ylabel)
    if label is not None:
        ax.legend(loc="best", fontsize=8)
    return ax


@styled
def plot_g2(measurement: Measurement, ax=None, xscale: str = "log", label=None, color="k"):
    """g_2(τ) − 1 against τ.

    Parameters
    ----------
    measurement : Measurement
        Correlation data.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new single-panel figure if None.
    xscale : str
        "log" or "linear".
    label : str, optional
        Legend entry.
    color : str
        Line color.
    """
    return _plot_vs_tau(
        ax, measurement.tau, measurement.g2_minus_1, r"$g_2(\tau) - 1$", xscale, label, color
    )


@styled
def plot_size_distribution(radius, weights, ax=None, label=None, color="k", linestyle="-"):
    """Normalized size distribution P(R) against R, with ∫ P(R) dR = 1 (trapezoidal rule).

    Plotted in nm and nm^-1; inputs in SI units.

    Parameters
    ----------
    radius : numpy.ndarray
        Radii R_j (m), increasing.
    weights : numpy.ndarray
        Weights at each R_j (any scale), e.g. number weights n_j.
    ax, label, color
        As in `plot_g2`.
    linestyle : str
        Matplotlib line style.
    """
    R = np.asarray(radius, dtype=float)
    w = np.asarray(weights, dtype=float)
    P = w / np.trapezoid(w, R)  # m^-1
    if ax is None:
        _, ax = subplots()
    # set_xlim/set_ylim switch autoscaling off; switch it back on so each curve rescales the axes.
    ax.autoscale(enable=True)
    ax.plot(1e9 * R, 1e-9 * P, linewidth=1, color=color, linestyle=linestyle, label=label)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"$R$ (nm)")
    ax.set_ylabel(r"$P(R)$ (nm$^{-1}$)")
    if label is not None:
        ax.legend(loc="best", fontsize=8)
    return ax


@styled
def plot_g1_squared(
    measurement: Measurement,
    beta: float,
    baseline: float = 1.0,
    ax=None,
    xscale: str = "log",
    label=None,
    color="k",
):
    """(g_2(τ) − B)/β = [f^M(q, τ)]^2 against τ.

    Siegert relation g_2 = B + β [f^M]^2; Egelhaaf et al. (2025), Ch. 8, Eq. (27);
    Frisken (2001), Eq. (2).

    Parameters
    ----------
    measurement : Measurement
        Correlation data.
    beta : float
        Coherence factor β (dimensionless).
    baseline : float
        Long-time baseline B of g_2 (dimensionless).
    ax, xscale, label, color
        As in `plot_g2`.
    """
    y = (measurement.g2_minus_1 + 1 - baseline) / beta
    return _plot_vs_tau(
        ax, measurement.tau, np.asarray(y), r"$(g_2(\tau) - B)/\beta$", xscale, label, color
    )


@styled
def plot_cumulants_fit(
    measurement: Measurement,
    result: CumulantsResult,
    ax=None,
    xscale: str = "log",
    annotate: bool = True,
    fit_label: str | None = None,
):
    """g_2(τ) − 1 against τ: data as scatter, fit as a red dashed line over the fitted points.

    With `annotate`, the upper right corner shows the apparent hydrodynamic diameter
    D_app = 2 R_app (nm) and PDI = σ_D^2 (Ch. 8 Eq. 39).

    Parameters
    ----------
    measurement : Measurement
        Correlation data.
    result : CumulantsResult
        Fit of `measurement`; the line covers its first `result.n_points` lag times.
    ax, xscale
        As in `plot_g2`.
    annotate : bool
        Show D_app and PDI.
    fit_label : str, optional
        Name of the fit, shown in the lower left corner.
    """
    tau = measurement.tau
    t_fit = tau[: result.n_points]
    if ax is None:
        _, ax = subplots()
    ax.scatter(tau, measurement.g2_minus_1, s=6, color="k")
    ax.plot(t_fit, fitted_g2_minus_1(result, t_fit), linewidth=1, color="r", linestyle="--")
    ax.set_xscale(xscale)
    ax.set_xlim(tau[0], tau[-1])
    ax.set_xlabel(r"$\tau$ (s)")
    ax.set_ylabel(r"$g_2(\tau) - 1$")
    box = {"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "k", "linewidth": 1}
    if annotate:
        D_app = 2e9 * result.R_app  # nm
        text = rf"$D_{{\mathrm{{app}}}}$ = {D_app:.1f} nm" + f"\nPDI = {result.sigma_D2:.3f}"
        ax.text(
            0.95, 0.95, text, transform=ax.transAxes, ha="right", va="top", fontsize=10, bbox=box
        )
    if fit_label is not None:
        ax.text(
            0.05,
            0.05,
            fit_label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            bbox=box,
        )
    return ax


@styled
def plot_distribution_fit(
    measurement: Measurement,
    result: DistributionFitResult,
    intensity=intensity_rayleigh,
    particle_refractive_index: complex | None = None,
    ax=None,
    xscale: str = "log",
    annotate: bool = True,
    fit_label: str | None = None,
):
    """g_2(τ) − 1 against τ: data as scatter, size-distribution fit as a red dashed line.

    The fit line is `model_g2_minus_1` for P(R) of `result` on the grid of `pdf_grid`.
    With `annotate`, the upper right corner shows the mean diameter D_av = 2 R_av and the
    standard deviation σ_D = 2σ_R = 2 cv R_av (nm), each ± its standard error. The standard
    error of σ_R includes the covariance of R_av and cv:

        var(σ_R) = cv^2 var(R_av) + R_av^2 var(cv) + 2 cv R_av cov(R_av, cv)

    Parameters
    ----------
    measurement : Measurement
        Correlation data.
    result : DistributionFitResult
        Fit of `measurement`.
    intensity, particle_refractive_index
        Scattering model and n_p used in the fit; see `fit_size_distribution`.
    ax, xscale
        As in `plot_g2`.
    annotate : bool
        Show D_av and σ_D.
    fit_label : str, optional
        Name of the fit, shown in the lower left corner.
    """
    tau = measurement.tau
    R, n = pdf_grid(
        size_distribution(result.family, result.mean, result.cv), n_points=result.n_grid
    )
    fit = model_g2_minus_1(
        R,
        n,
        measurement,
        intensity=intensity,
        particle_refractive_index=particle_refractive_index,
        beta=result.beta,
        baseline=result.baseline,
    )
    if ax is None:
        _, ax = subplots()
    ax.scatter(tau, measurement.g2_minus_1, s=6, color="k")
    ax.plot(tau, fit, linewidth=1, color="r", linestyle="--")
    ax.set_xscale(xscale)
    ax.set_xlim(tau[0], tau[-1])
    ax.set_xlabel(r"$\tau$ (s)")
    ax.set_ylabel(r"$g_2(\tau) - 1$")
    box = {"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "k", "linewidth": 1}
    if annotate:
        R, cv = result.mean, result.cv
        se_R, se_cv = result.stderr["mean"], result.stderr["cv"]
        cov = result.correlation * se_R * se_cv
        se_sd = np.sqrt(cv**2 * se_R**2 + R**2 * se_cv**2 + 2 * cv * R * cov)
        D_av, D_se = 2e9 * R, 2e9 * se_R  # nm
        sd_D, sd_D_se = 2e9 * cv * R, 2e9 * se_sd  # nm
        text = (
            rf"$D_{{\mathrm{{av}}}}$ = {D_av:.1f} $\pm$ {D_se:.1f} nm"
            + "\n"
            + rf"$\sigma_D$ = {sd_D:.1f} $\pm$ {sd_D_se:.1f} nm"
        )
        ax.text(
            0.95, 0.95, text, transform=ax.transAxes, ha="right", va="top", fontsize=10, bbox=box
        )
    if fit_label is not None:
        ax.text(
            0.05,
            0.05,
            fit_label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            bbox=box,
        )
    return ax


@styled
def plot_regularized_fit(
    measurement: Measurement,
    result: RegularizedFitResult,
    ax=None,
    xscale: str = "log",
    fit_label: str | None = None,
):
    """g_2(τ) − 1 against τ: data as scatter, regularized fit as a red dashed line over the
    fitted points.

    The fit line is g_2 − 1 = B − 1 + β g_1,fit^2 (Ch. 8 Eq. 27), with g_1,fit the g_1 of the
    regularized solution.

    Parameters
    ----------
    measurement : Measurement
        Correlation data.
    result : RegularizedFitResult
        Fit of `measurement`; the line covers its first `result.n_points` lag times.
    ax, xscale
        As in `plot_g2`.
    fit_label : str, optional
        Name of the fit, shown in the lower left corner.
    """
    tau = measurement.tau
    t_fit = tau[: result.n_points]
    fit = result.baseline - 1 + result.beta * result.g1_fit**2
    if ax is None:
        _, ax = subplots()
    ax.scatter(tau, measurement.g2_minus_1, s=6, color="k")
    ax.plot(t_fit, fit, linewidth=1, color="r", linestyle="--")
    ax.set_xscale(xscale)
    ax.set_xlim(tau[0], tau[-1])
    ax.set_xlabel(r"$\tau$ (s)")
    ax.set_ylabel(r"$g_2(\tau) - 1$")
    if fit_label is not None:
        box = {"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "k", "linewidth": 1}
        ax.text(
            0.05,
            0.05,
            fit_label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            bbox=box,
        )
    return ax
