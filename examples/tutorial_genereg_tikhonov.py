"""GENEREG and standard Tikhonov regularization of g_1 for a bimodal suspension of silica spheres.

Synthetic data as in tutorial_genereg.py with w = 0.1: number distribution
(1 − w) P_1(R) + w P_2(R), P_1: D = 14 ± 2 nm, P_2: D = 40 ± 8 nm; Mie scattering, with noise.

With a linear kernel, a linear regularizer, no additional terms and no positivity constraint,
GENEREG minimizes the Tikhonov functional (Roths Eq. 35)

    V_λ[f] = ‖g' − K' f‖^2 + λ ‖L f‖^2

whose minimizer is f = (K'^T K' + λ L^T L)^-1 K'^T g', computed here as the least-squares
solution of the stacked system [K'; √λ L] f = [g'; 0]. The two solutions are compared at λ = λ_SC.

Figure 1: intensity-weighted P(R), Tikhonov and GENEREG without positivity.
Figure 2: intensity-weighted P(R), Tikhonov and GENEREG with f ≥ 0 (Roths Eq. 49).
Densities per ln R are converted to P(R) = G(ln R) / R. The y axis is autoscaled to show
negative values of the Tikhonov solution.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dls_gui import (
    LinearKernel,
    Regularizer,
    g1_kernel,
    genereg,
    intensity_mie,
    pdf_grid,
    size_distribution,
    solution_grid,
    synthetic_measurement,
)
from dls_gui.plotting import plot_size_distribution, save_figure, subplots

OUTPUT_DIR = Path.home() / "Downloads"

N_SILICA = 1.45  # particle refractive index n_p of amorphous silica at 633 nm
BETA = 0.8
BASELINE = 1.0
NOISE = 1e-4  # standard deviation of the noise on g_2 − 1
SEED = 0
TAIL = 1e-6
W = 0.1  # number fraction of large particles
R_MIN, R_MAX = 1e-9, 1e-6  # ends of the grid of R (m)
N_GRID = 100
CUTOFF = 1e-3  # as fit_regularized
SMALL = size_distribution("normal", 7e-9, 1 / 7)
LARGE = size_distribution("normal", 20e-9, 0.2)

# Synthetic measurement
R_true, _ = pdf_grid(SMALL, r_min=SMALL.ppf(TAIL), r_max=LARGE.ppf(1 - TAIL))
n_true = (1 - W) * SMALL.pdf(R_true) + W * LARGE.pdf(R_true)
noisy = synthetic_measurement(
    R_true,
    n_true,
    intensity=intensity_mie,
    particle_refractive_index=N_SILICA,
    beta=BETA,
    baseline=BASELINE,
    noise=NOISE,
    rng=SEED,
)

# g_1 = √((g_2 − B) / β) (Ch. 8 Eq. 27) and σ_i = 1 / (2β g_1), as in fit_regularized
y = (noisy.g2_minus_1 - (BASELINE - 1)) / BETA
below = np.flatnonzero(y <= CUTOFF * y.max())
n = int(below[0]) if below.size else y.size
g1 = np.sqrt(y[:n])
sigma_i = 1 / (2 * BETA * g1)

R, h = solution_grid(R_MIN, R_MAX, N_GRID, spacing="log")
K = g1_kernel(noisy, R, h, noisy.tau[:n])
reg = Regularizer("curvature", N_GRID, h)

# GENEREG without positivity, λ = λ_SC
gen = genereg(g1, LinearKernel(K), reg, R, sigma_i=sigma_i, lam_range=20.0)
lam = gen.lam

# Tikhonov at the same λ: least squares of [K'; √λ L] f = [g'; 0] (Roths Eqs. 6-8, 35)
Kp = K / sigma_i[:, None]
gp = g1 / sigma_i
L = reg.matrix
A = np.vstack([Kp, np.sqrt(lam) * L])
rhs = np.concatenate([gp, np.zeros(L.shape[0])])
tik = np.linalg.lstsq(A, rhs, rcond=None)[0]

# GENEREG with positivity at the same λ
pos = genereg(g1, LinearKernel(K), reg, R, sigma_i=sigma_i, lam=lam, positive=True)

print(f"lambda_SC = {lam:.6e}")
print(f"max|f_GENEREG - f_Tikhonov| / max|f_Tikhonov| = "
      f"{np.max(np.abs(gen.f - tik)) / np.max(np.abs(tik)):.3e}")
print(f"min f_Tikhonov / max f_Tikhonov = {tik.min() / tik.max():.3e}")

# Figure 1: Tikhonov and GENEREG without positivity
fig1, ax = subplots()
plot_size_distribution(R, tik / R, ax=ax, label="Tikhonov")
plot_size_distribution(
    R, gen.f / R, ax=ax, label="GENEREG", color="r", linestyle="--"
)
ax.set_xlim(0, 50)
ax.autoscale(axis="y")
save_figure(fig1, OUTPUT_DIR, "genereg_tikhonov_unconstrained")

# Figure 2: Tikhonov and GENEREG with positivity
fig2, ax = subplots()
plot_size_distribution(R, tik / R, ax=ax, label="Tikhonov")
plot_size_distribution(
    R, pos.f / R, ax=ax, label="GENEREG, f ≥ 0", color="r", linestyle="--"
)
ax.set_xlim(0, 50)
ax.autoscale(axis="y")
save_figure(fig2, OUTPUT_DIR, "genereg_tikhonov_positive")

plt.show()
