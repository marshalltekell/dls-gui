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

from .measurement import Measurement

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
def plot_size_distribution(radius, weights, ax=None, label=None, color="k"):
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
    """
    R = np.asarray(radius, dtype=float)
    w = np.asarray(weights, dtype=float)
    P = w / np.trapezoid(w, R)  # m^-1
    if ax is None:
        _, ax = subplots()
    # set_xlim/set_ylim switch autoscaling off; switch it back on so each curve rescales the axes.
    ax.autoscale(enable=True)
    ax.plot(1e9 * R, 1e-9 * P, linewidth=1, color=color, label=label)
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
