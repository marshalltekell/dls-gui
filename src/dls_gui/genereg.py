"""Generalized nonlinear regularization (GENEREG) for ill-posed inverse problems.

Port of the Fortran program GENEREG, release 1.2 (1999), by Roths, Weese and Honerkamp. The
problem is

    g(t) = K[f](t) + Σ_j a_j b_j(t)                                            Roths Eq. (3)

with data g_i = g(t_i) + σ σ_i ε_i (Eq. 5). f is found on a grid s_1, ..., s_ns by minimizing

    V_λ[f, a] = ‖g' − (K'[f] + B'a)‖^2 + λ ‖O[f]‖^2                            Eq. (35)

with primes denoting division by σ_i (Eqs. 6-8). λ is fixed or set by the self-consistent (SC)
method (Sec. 3.2, Weese 1992 Sec. 3.2). The kernel K may be nonlinear; it is any object with
methods value(f) and jacobian(f) (see `LinearKernel`).

Numerical method (Fortran routine in brackets):
- Gauss-Newton minimization with the step-size search of MINREG; the coefficients a are
  eliminated by projecting the data rows onto the orthogonal complement of B' [MINREG].
- Positivity f ≥ 0 by non-negative least squares for each Gauss-Newton step; scipy's nnls
  replaces MIQFWC.
- Graduated non-convexity for the edge-preserving term, Eq. (51) [MINREG, MINMOD = 2].
- SC criterion, Eqs. (40)-(45) [CASCCR]; root in log10 λ bracketed as in CALAMB, then found with
  Brent's method instead of CALAMB's regula falsi.
- Error bars, Eqs. (46)-(48) [DINRIO, CAERMD].

References
----------
Roths, Marth, Weese, Honerkamp (2001), Comput. Phys. Commun. 139, 279-296.
Weese (1992), Comput. Phys. Commun. 69, 99-111.
"""

import dataclasses
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.optimize import brentq, nnls

REGULARIZERS = ("identity", "curvature", "curvature_zero_ends", "edge_preserving")


def solution_grid(s_min: float, s_max: float, n_s: int, spacing: str = "log"):
    """Grid s_j on which f is found, and the quadrature step h_s.

    linear:  s_j = s_min + (j − 1) h_s,  h_s = (s_max − s_min) / (n_s − 1)     Roths Eqs. (30), (31)
    log:     s_j = s_min q^(j − 1),  q = (s_max / s_min)^(1 / (n_s − 1)),  h_s = ln q
             (f is then a density per unit ln s)                              [SEDIPR, DISMOD = 2]

    Parameters
    ----------
    s_min, s_max : float
        Ends of the grid; 0 < s_min < s_max for the log grid.
    n_s : int
        Number of grid points, ≥ 3.
    spacing : str
        "log" or "linear".

    Returns
    -------
    s : numpy.ndarray
        Grid points s_j.
    h : float
        Quadrature step h_s (in s, or in ln s for the log grid).
    """
    if n_s < 3:
        raise ValueError(f"n_s must be >= 3, got {n_s}")
    if not s_min < s_max:
        raise ValueError(f"need s_min < s_max, got {s_min}, {s_max}")
    if spacing == "linear":
        s = np.linspace(s_min, s_max, n_s)
        return s, (s_max - s_min) / (n_s - 1)
    if spacing == "log":
        if s_min <= 0:
            raise ValueError(f"log grid needs s_min > 0, got {s_min}")
        s = np.geomspace(s_min, s_max, n_s)
        return s, np.log(s_max / s_min) / (n_s - 1)
    raise ValueError(f"spacing must be 'log' or 'linear', got {spacing!r}")


@dataclass(frozen=True)
class LinearKernel:
    """Linear operator K[f]_i = Σ_j K_ij f_j, quadrature weights included in K_ij (Roths Eq. 32).

    Attributes
    ----------
    matrix : numpy.ndarray
        K_ij, shape (n, n_s).
    """

    matrix: np.ndarray

    def value(self, f: np.ndarray) -> np.ndarray:
        return self.matrix @ f

    def jacobian(self, f: np.ndarray) -> np.ndarray:
        return self.matrix


@dataclass(frozen=True)
class Regularizer:
    """Discretized regularization operator O[f], with ‖O[f]‖^2 ≈ ∫ O[f](s)^2 ds (Roths Eq. 34).

    kind                  rows      O[f]_j                                             [SEDIPR]
    identity              n_s       √h f_j                                  (L = 1, Eq. 16)
    curvature             n_s − 2   √h (f_j+2 − 2f_j+1 + f_j) / h^2         (L = ∂_s^2, Eq. 16)
    curvature_zero_ends   n_s + 2   as curvature, with f_0 = f_-1 = f_ns+1 = f_ns+2 = 0
    edge_preserving       n_s − 2   √h ψ_α((f_j+2 − 2f_j+1 + f_j) / h^2),
                                    ψ_α(x) = x (1 + (αx)^2)^(-1/4)          (Eqs. 20, 33)

    edge_preserving with α = 0 equals curvature.

    Attributes
    ----------
    kind : str
        One of REGULARIZERS.
    n_s : int
        Number of grid points.
    h : float
        Quadrature step h_s from `solution_grid`.
    alpha : float
        Edge preservation parameter α (units of s^2 / f); edge_preserving only.
    """

    kind: str
    n_s: int
    h: float
    alpha: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in REGULARIZERS:
            raise ValueError(f"kind must be one of {REGULARIZERS}, got {self.kind!r}")
        if self.n_s < 3:
            raise ValueError(f"n_s must be >= 3, got {self.n_s}")
        if self.h <= 0:
            raise ValueError(f"h must be > 0, got {self.h}")
        if self.alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {self.alpha}")

    @property
    def matrix(self) -> np.ndarray:
        """Matrix L of the linear kinds; for edge_preserving, L of its α = 0 limit."""
        n, h = self.n_s, self.h
        if self.kind == "identity":
            return np.sqrt(h) * np.eye(n)
        c = np.sqrt(h) / h**2
        if self.kind == "curvature_zero_ends":
            # Row i holds the stencil on f_i-2, f_i-1, f_i (1-based), dropping f outside 1..n_s.
            L = np.zeros((n + 2, n))
            for i in range(n + 2):
                for j, w in ((i - 2, 1.0), (i - 1, -2.0), (i, 1.0)):
                    if 0 <= j < n:
                        L[i, j] = c * w
            return L
        L = np.zeros((n - 2, n))
        idx = np.arange(n - 2)
        L[idx, idx] = c
        L[idx, idx + 1] = -2 * c
        L[idx, idx + 2] = c
        return L

    @property
    def is_linear(self) -> bool:
        return self.kind != "edge_preserving" or self.alpha == 0

    def value(self, f: np.ndarray) -> np.ndarray:
        """O[f] [CARO]."""
        if self.is_linear:
            return self.matrix @ f
        h = self.h
        x = (f[2:] - 2 * f[1:-1] + f[:-2]) / h**2
        return np.sqrt(h) * x * (1 + (self.alpha * x) ** 2) ** -0.25

    def jacobian(self, f: np.ndarray) -> np.ndarray:
        """DO[f] = ∂O[f]_j / ∂f_k [CADRO]; ψ_α'(x) = (1 + (αx)^2 / 2) / (1 + (αx)^2)^(5/4)."""
        L = self.matrix
        if self.is_linear:
            return L
        x = (f[2:] - 2 * f[1:-1] + f[:-2]) / self.h**2
        ax2 = (self.alpha * x) ** 2
        return ((1 + ax2 / 2) / (1 + ax2) ** 1.25)[:, None] * L


@dataclass(frozen=True)
class GeneregResult:
    """Regularized solution of one inverse problem.

    Attributes
    ----------
    s : numpy.ndarray
        Grid points s_j.
    f : numpy.ndarray
        Solution f_j; exactly 0 where the positivity constraint is active.
    f_err : numpy.ndarray
        Standard error δ(f_j), Roths Eq. (47); 0 where the constraint is active.
    a : numpy.ndarray
        Coefficients a_j of the additional linear terms.
    a_err : numpy.ndarray
        Standard errors δ(a_j), Eq. (48).
    lam : float
        Regularization parameter λ.
    sigma : float
        Error scale σ of Eq. (5): estimated (Eq. 24) or as given.
    alpha : float
        Edge preservation parameter α of the final solution.
    fit : numpy.ndarray
        K[f](t_i) + Σ_j a_j b_j(t_i).
    chi2 : float
        ‖g' − (K'[f] + B'a)‖^2, Eq. (45).
    free : numpy.ndarray
        Boolean mask of the f_j not held at 0 by the positivity constraint.
    """

    s: np.ndarray
    f: np.ndarray
    f_err: np.ndarray
    a: np.ndarray
    a_err: np.ndarray
    lam: float
    sigma: float
    alpha: float
    fit: np.ndarray
    chi2: float
    free: np.ndarray


class _Problem:
    """Scaled data and operators: g' = g / σ_i, K' = K / σ_i, B' = B / σ_i (Roths Eqs. 6-8)."""

    def __init__(self, g, kernel, sigma_i, b):
        self.w = 1 / sigma_i
        self.g = g * self.w
        self.kernel = kernel
        self.n = g.size
        self.B = np.zeros((self.n, 0)) if b is None else b * self.w[:, None]
        self.m = self.B.shape[1]
        self.QB = qr(self.B, mode="economic")[0] if self.m else self.B

    def K(self, f):
        return self.w * self.kernel.value(f)

    def DK(self, f):
        return self.w[:, None] * self.kernel.jacobian(f)

    def project(self, v):
        """(I − P_B) v, P_B the projector onto the range of B' (Roths Eq. A.20)."""
        return v - self.QB @ (self.QB.T @ v) if self.m else v

    def coefficients(self, g, f):
        """a minimizing ‖g − K'[f] − B'a‖ for fixed f (Eq. A.21)."""
        if not self.m:
            return np.zeros(0)
        return np.linalg.lstsq(self.B, g - self.K(f), rcond=None)[0]

    def model(self, g, f):
        return self.K(f) + self.B @ self.coefficients(g, f)

    def residual(self, g, f, lam, reg):
        """Residual vector of V_λ with a eliminated: ((I − P_B)(g − K'[f]), −√λ O[f])."""
        return np.concatenate([self.project(g - self.K(f)), -np.sqrt(lam) * reg.value(f)])

    def jacobian(self, f, lam, reg, cols):
        """Jacobian of the residual, sign reversed, in the columns `cols` of f."""
        return np.vstack(
            [self.project(self.DK(f)[:, cols]), np.sqrt(lam) * reg.jacobian(f)[:, cols]]
        )


def _gnc_levels(reg: Regularizer, n_alpha: int):
    """α_k = α̃ (k − 1) / (n_α − 1), k = 1..n_α (Roths Eq. 51); one level without GNC."""
    if n_alpha < 2 or reg.kind != "edge_preserving":
        return [reg]
    return [dataclasses.replace(reg, alpha=al) for al in np.linspace(0, reg.alpha, n_alpha)]


def _line_search(V, f, d, step, positive):
    """Step length along d from the search of MINREG: compare step and step/2, then keep doubling
    (or halving) while V decreases; with positivity the step is capped at 1, so f stays ≥ 0."""
    v1, v2 = V(f + step * d), V(f + step / 2 * d)
    if v1 <= v2:
        factor = 2.0
    else:
        v1, factor, step = v2, 0.5, step / 2
    for _ in range(200):
        trial = min(step * factor, 1.0) if positive else step * factor
        v3 = V(f + trial * d)
        if not v3 < v1:
            break
        v1, step = v3, trial
        if positive and step >= 1:
            break
    return step, v1


def _minimize(prob, g, lam, reg, f, free, *, positive, fresh, tol, maxiter, n_alpha):
    """Minimize V_λ (Eq. 35) for the data vector g by Gauss-Newton [MINREG].

    f_j outside `free` are held at 0. With `positive`, every f_j is constrained to f_j ≥ 0 and
    `free` is updated to the inactive set. `fresh` limits the first three steps to 2^-24, 2^-16
    and 2^-8, as MINREG does for a new start.
    """
    f = np.where(free, f, 0.0)
    levels = _gnc_levels(reg, n_alpha)
    for k, reg_k in enumerate(levels):
        tol_k = tol / 10 if k < len(levels) - 1 else tol
        if positive:
            f = np.maximum(f, 0.0)
        step = 1.0

        def V(x, reg_k=reg_k):
            r = prob.residual(g, x, lam, reg_k)
            return r @ r

        for nit in range(1, maxiter + 1):
            r = prob.residual(g, f, lam, reg_k)
            v_start = r @ r
            if positive:
                J = prob.jacobian(f, lam, reg_k, slice(None))
                target = nnls(J, r + J @ f, maxiter=50 * f.size)[0]
                free = target > 0
                d = target - f
            else:
                d = np.zeros_like(f)
                d[free] = np.linalg.lstsq(prob.jacobian(f, lam, reg_k, free), r, rcond=None)[0]
            if fresh and nit < 4:
                step = min(step, 2.0 ** ((nit - 4) * 8))
            step, v1 = _line_search(V, f, d, step, positive)
            f = f + step * d
            if abs(v1 - v_start) <= tol_k * v1:
                break
        else:
            warnings.warn(f"Gauss-Newton did not converge in {maxiter} iterations", stacklevel=3)
    if positive:
        f = np.where(free, f, 0.0)
    return f, free


def _qr_free(prob, f, lam, reg, free):
    """QR decomposition (B', DK'[f]; Z, √λ DO[f]) = (Q_1; Q_2) R in the free columns (Eq. 40)."""
    top = np.hstack([prob.B, prob.DK(f)[:, free]])
    bottom = np.hstack(
        [np.zeros((reg.value(f).size, prob.m)), np.sqrt(lam) * reg.jacobian(f)[:, free]]
    )
    Q, R = qr(np.vstack([top, bottom]), mode="economic")
    return Q[: prob.n], Q[prob.n :], R


def _sc_criterion(prob, lam, reg, state, free, sigma, opts):
    """SC criterion λ X / (σ^2 T) − 1, whose root is λ_SC [CASCCR].

    From Roths Eq. (43) set to zero:
        X = O[f − h]^T Q Q_2^T O[h],  T = trace(Q^T Q Q_2^T Q_2 Q_1^T Q_1),  Q_1^T Q_1 = I − Q_2^T Q_2
    f, a minimize V_λ for g'; h, c minimize it for g'_f = K'[f] + B'a (Eqs. 38, 39); Q_1, Q_2, R
    from Eq. (40) at h; Q from (Z, √λ DO[f − h]) = Q R (Eq. 42). Constrained f_j (not in `free`)
    stay at 0. If sigma is None, σ is estimated from Eqs. (24), (44), (45):
        σ^2 = (‖g' − g'_f‖^2 − ‖g'_f − K'[h] − B'c‖^2) / (trace((Q_2^T Q_2)^2) + n − m_x)
    with m_x the number of free unknowns. (Eq. 44 as printed omits n − m_x; it follows from
    Eq. B.4 with P_λ = Q_1 Q_1^T, and CASCCR includes it.)

    Each call starts from state["f0"] if set (INIMOD = 1), otherwise from the last solution,
    which is stored in state["f"].

    Returns the criterion and σ.
    """
    min_opts = {"positive": False, "fresh": False, **opts}
    start = state["f"] if state.get("f0") is None else state["f0"]
    f, _ = _minimize(prob, prob.g, lam, reg, start, free, **min_opts)
    gf = prob.model(prob.g, f)
    h, _ = _minimize(prob, gf, lam, reg, f, free, **min_opts)
    state["f"] = f

    _, Q2, R = _qr_free(prob, h, lam, reg, free)
    D = np.hstack([np.zeros((Q2.shape[0], prob.m)), np.sqrt(lam) * reg.jacobian(f - h)[:, free]])
    Q = solve_triangular(R, D.T, trans="T").T
    X = lam * (reg.value(f - h) @ Q @ (Q2.T @ reg.value(h)))
    A, C = Q.T @ Q, Q2.T @ Q2
    T = np.trace(A @ C) - np.trace(A @ C @ C)

    if sigma is None:
        mx = R.shape[0]
        num = np.sum((prob.g - gf) ** 2) - np.sum((gf - prob.model(gf, h)) ** 2)
        sigma = np.sqrt(num / (np.trace(C @ C) + prob.n - mx))
    return X / (sigma**2 * T) - 1, sigma


def _sc_lambda(prob, reg, state, free, sigma, x_start, lam_step, lam_range, lam_precision, opts):
    """log10 λ_SC: bracket the root by steps of lam_step from x_start, as CALAMB does, then
    Brent's method to a bracket width lam_precision. Returns log10 λ_SC and σ there."""
    cache = {}

    def F(x):
        if x not in cache:
            cache[x] = _sc_criterion(prob, 10.0**x, reg, state, free, sigma, opts)
        return cache[x][0]

    def check(x):
        if abs(x - x_start) > lam_range:
            raise RuntimeError(
                f"no root of the SC criterion within {lam_range} decades of log10 λ = {x_start}"
            )

    if F(x_start) > 0:
        hi = x_start
        while F(hi - lam_step) > 0:
            hi -= lam_step
            check(hi)
        lo = hi - lam_step
    else:
        lo = x_start
        while F(lo + lam_step) < 0:
            lo += lam_step
            check(lo)
        hi = lo + lam_step
    x = brentq(F, lo, hi, xtol=lam_precision)
    F(x)
    return x, cache[x][1]


def genereg(
    g,
    kernel,
    regularizer: Regularizer,
    s=None,
    *,
    sigma_i=None,
    b=None,
    lam: float | None = None,
    sigma: float | None = None,
    positive: bool = False,
    f0=None,
    n_alpha: int = 1,
    lam_start: float = -2.0,
    lam_step: float = 1.0,
    lam_range: float = 12.0,
    lam_precision: float = 1e-4,
    tol: float = 1e-5,
    maxiter: int = 200,
) -> GeneregResult:
    """Regularized solution f, a of g = K[f] + B a (Roths Eqs. 3, 10, 11).

    With lam None, λ = λ_SC [CARSSC]; with positivity, the two-pass procedure of Roths Sec. 4.3:
    λ'_SC without the constraint, the active set at λ'_SC, then λ_SC with that set held at 0 and
    σ held at its first-pass value. With lam given, the solution at that λ [CARSFR].

    Parameters
    ----------
    g : numpy.ndarray
        Data g_i, shape (n,).
    kernel : object
        K, with methods value(f) -> (n,) and jacobian(f) -> (n, n_s); e.g. `LinearKernel`.
    regularizer : Regularizer
        O[f] on the grid of f.
    s : numpy.ndarray, optional
        Grid points s_j, stored in the result.
    sigma_i : numpy.ndarray, optional
        Error model σ_i of Eq. (5). Default: 1 (absolute errors).
    b : numpy.ndarray, optional
        b_j(t_i) of the additional linear terms, shape (n, m). Default: none.
    lam : float, optional
        Fixed regularization parameter λ. Default: λ_SC.
    sigma : float, optional
        Known error scale σ of Eq. (5). Default: estimated (Eq. 24).
    positive : bool
        Constrain f_j ≥ 0 (Eq. 49).
    f0 : numpy.ndarray, optional
        Starting f, used as the start of every SC evaluation (INIMOD = 1). Default: 0, with
        each SC evaluation starting from the solution of the one before.
    n_alpha : int
        GNC levels n_α of Eq. (51) for edge_preserving; 1 minimizes at α directly.
    lam_start, lam_step, lam_range : float
        Start, step and largest excursion of log10 λ in the search for a bracket of λ_SC
        (LAMBST, LAMBSP, LAMBRA).
    lam_precision : float
        Width in log10 λ of the final bracket of λ_SC (LAMBPR).
    tol : float
        Gauss-Newton stops when |ΔV| ≤ tol V (GNPR).
    maxiter : int
        Largest number of Gauss-Newton iterations (GNIT).
    """
    g = np.asarray(g, dtype=float)
    sigma_i = np.ones_like(g) if sigma_i is None else np.asarray(sigma_i, dtype=float)
    if np.any(sigma_i <= 0):
        raise ValueError("sigma_i must be > 0")
    if b is not None:
        b = np.asarray(b, dtype=float).reshape(g.size, -1)
    prob = _Problem(g, kernel, sigma_i, b)
    n_s = regularizer.n_s
    f = np.zeros(n_s) if f0 is None else np.array(f0, dtype=float)
    free = np.ones(n_s, dtype=bool)
    opts = {"tol": tol, "maxiter": maxiter, "n_alpha": n_alpha}

    if lam is None:
        f, free = _minimize(
            prob, prob.g, 10.0**lam_start, regularizer, f, free, positive=False, fresh=True, **opts
        )
        state = {"f": f, "f0": f0}
        search = (lam_step, lam_range, lam_precision, opts)
        x, sig = _sc_lambda(prob, regularizer, state, free, sigma, lam_start, *search)
        if positive:
            f, free = _minimize(
                prob,
                prob.g,
                10.0**x,
                regularizer,
                state["f"],
                free,
                positive=True,
                fresh=False,
                **opts,
            )
            state["f"] = f
            x, sig = _sc_lambda(prob, regularizer, state, free, sig, x, *search)
        lam = 10.0**x
        f, free = _minimize(
            prob,
            prob.g,
            lam,
            regularizer,
            state["f"],
            free,
            positive=positive,
            fresh=False,
            **opts,
        )
    else:
        if lam < 0:
            raise ValueError(f"lam must be >= 0, got {lam}")
        f, free = _minimize(
            prob, prob.g, lam, regularizer, f, free, positive=positive, fresh=True, **opts
        )
        sig = sigma
        if sig is None:
            sig = _sc_criterion(prob, lam, regularizer, {"f": f}, free, None, opts)[1]

    # Error bars, Eqs. (47), (48): σ^2 diag(R^-1 Q_1^T (R^-1 Q_1^T)^T) at the final f [DINRIO].
    Q1, _, R = _qr_free(prob, f, lam, regularizer, free)
    err = sig * np.linalg.norm(solve_triangular(R, Q1.T), axis=1)
    f_err = np.zeros(n_s)
    f_err[free] = err[prob.m :]

    a = prob.coefficients(prob.g, f)
    fit_scaled = prob.K(f) + prob.B @ a
    return GeneregResult(
        s=np.arange(n_s, dtype=float) if s is None else np.asarray(s, dtype=float),
        f=f,
        f_err=f_err,
        a=a,
        a_err=err[: prob.m],
        lam=float(lam),
        sigma=float(sig),
        alpha=float(regularizer.alpha),
        fit=fit_scaled * sigma_i,
        chi2=float(np.sum((prob.g - fit_scaled) ** 2)),
        free=free,
    )
