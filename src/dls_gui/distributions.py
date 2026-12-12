"""Parametric particle size distributions P(R), evaluated on radius grids (SI units).

Each family is set by its mean R_av and coefficient of variation cv = σ_R / R_av of the number
distribution, by matching the first two moments.
"""

import numpy as np
from scipy import stats

FAMILIES = ("normal", "lognormal", "gamma")


def size_distribution(family: str, mean: float, cv: float):
    """Frozen scipy.stats distribution of R with mean R_av = `mean` and σ_R = cv R_av.

    normal:     truncated to R > 0; loc = R_av, scale = σ_R. Truncation raises the mean, by
                about 0.05 σ_R at cv = 0.5, and is negligible for cv ≲ 0.25.
    lognormal:  s = √ln(1 + cv^2), scale = R_av / √(1 + cv^2).
    gamma:      a = 1 / cv^2, scale = σ_R^2 / R_av.

    Parameters
    ----------
    family : str
        "normal", "lognormal" or "gamma".
    mean : float
        Mean radius R_av (m).
    cv : float
        Coefficient of variation σ_R / R_av (dimensionless).
    """
    if mean <= 0:
        raise ValueError(f"mean must be > 0, got {mean}")
    if cv <= 0:
        raise ValueError(f"cv must be > 0, got {cv}")
    sd = cv * mean
    if family == "normal":
        return stats.truncnorm(-1 / cv, np.inf, loc=mean, scale=sd)
    if family == "lognormal":
        return stats.lognorm(s=np.sqrt(np.log(1 + cv**2)), scale=mean / np.sqrt(1 + cv**2))
    if family == "gamma":
        return stats.gamma(a=1 / cv**2, scale=sd**2 / mean)
    raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")


def pdf_grid(
    dist,
    n_points: int = 401,
    tail: float = 1e-6,
    r_min: float | None = None,
    r_max: float | None = None,
):
    """Evenly spaced radii over [r_min, r_max], and the probability density P(R) of `dist` 
    at those radii.

    When not specific, the min and max of the range default to the corresponding tail of
    `dist`: r_min = F^-1(tail), r_max = F^-1(1 − tail), with F the cumulative distribution 
    function.

    Parameters
    ----------
    dist : scipy.stats distribution
        Distribution of R (m) with support on R ≥ 0: from `size_distribution`, or any frozen
        continuous distribution, e.g. scipy.stats.weibull_min(c=2, scale=15e-9). Distributions with 
        both positive and negative values must be truncated at R = 0 first.
    n_points : int
        Number of radii.
    tail : float
        Probability left out of each tail; sets the limits not given.
    r_min, r_max : float, optional
        Smallest and largest radius (m); 0 < r_min < r_max.

    Returns
    -------
    R : numpy.ndarray
        Radii R_j (m).
    P : numpy.ndarray
        Probability density P(R_j) (m^-1); usable as number weights n_j.
    """
    if not 0 < tail < 0.5:
        raise ValueError(f"tail must be in (0, 0.5), got {tail}")
    # Allow rounding error: truncnorm puts its lower bound at loc + a·scale, which for
    # a = −R_av/σ_R can come out a few ulp below 0.
    lower = dist.support()[0]
    if lower < -1e-12 * dist.std():
        raise ValueError(f"dist must have support on R >= 0; its lower bound is {lower}")
    lo = dist.ppf(tail) if r_min is None else r_min
    hi = dist.ppf(1 - tail) if r_max is None else r_max
    if not 0 < lo < hi:
        raise ValueError(f"need 0 < r_min < r_max, got r_min = {lo}, r_max = {hi}")
    R = np.linspace(lo, hi, n_points)
    return R, dist.pdf(R)
