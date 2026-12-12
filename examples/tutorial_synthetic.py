"""Synthetic DLS data for silica spheres in water (number distributions of R).

Figure 1: Rayleigh, RGD and Mie scattering models, normal distribution, R = 100 nm, cv = 0.2.
Figure 2: Mie scattering model, normal (truncated at R = 0), lognormal and gamma distributions,
R = 14 nm, cv = 0.5; P(R) (left) and (g_2 − B)/β (right).
Figures 3a-3c: cumulants fits of one noisy Mie measurement, normal distribution, R = 100 nm,
cv = 0.2; second order, as in ISO 22412.
3a: linear cumulants fit. 3b: nonlinear cumulants fit. 3c: nonlinear moments fit.

cv = σ_R / R_av is the coefficient of variation of the number distribution.

Figures 1 and 2 show (g_2 − B)/β = [f^M(q, τ)]^2. Figure 3 shows g_2 − 1 (scatter) and the
fit over the fitted points (red dashed line), with the apparent diameter D_app = 2 R_app and
PDI = σ_D^2.
"""

from pathlib import Path

import matplotlib.pyplot as plt

from dls_gui import (
    cumulants_linear,
    cumulants_nonlinear,
    intensity_mie,
    intensity_rayleigh,
    intensity_rgd,
    moments_nonlinear,
    pdf_grid,
    size_distribution,
    synthetic_measurement,
)
from dls_gui.plotting import (
    plot_cumulants_fit,
    plot_g1_squared,
    plot_size_distribution,
    save_figure,
    subplots,
)

OUTPUT_DIR = Path.home() / "Downloads"

N_SILICA = 1.45  # particle refractive index n_p of amorphous silica at 633 nm
BETA = 0.8
BASELINE = 1.0
NOISE = 1e-3  # standard deviation of the noise on g_2 − 1
SEED = 0

FAMILIES = {"Normal": "normal", "Lognormal": "lognormal", "Gamma": "gamma"}
MODELS = {"Rayleigh": intensity_rayleigh, "RGD": intensity_rgd, "Mie": intensity_mie}
COLORS = ["tab:blue", "tab:orange", "tab:green"]


def measure(R, n, intensity, **kwargs):
    return synthetic_measurement(
        R,
        n,
        intensity=intensity,
        particle_refractive_index=N_SILICA,
        beta=BETA,
        baseline=BASELINE,
        **kwargs,
    )


def plot_fit(measurement, fit, fit_label, name):
    fig, ax = subplots()
    plot_cumulants_fit(measurement, fit(measurement, order=2), ax=ax, fit_label=fit_label)
    save_figure(fig, OUTPUT_DIR, name)


# Figure 1: scattering models
R, n = pdf_grid(size_distribution("normal", 100e-9, 0.2))
fig1, ax = subplots()
for (name, model), color in zip(MODELS.items(), COLORS):
    plot_g1_squared(measure(R, n, model), BETA, BASELINE, ax=ax, label=name, color=color)
save_figure(fig1, OUTPUT_DIR, "synthetic_models")

# Figure 2: size distributions, Mie
fig2, (ax_p, ax_g) = subplots(2)
for (name, family), color in zip(FAMILIES.items(), COLORS):
    R, n = pdf_grid(size_distribution(family, 14e-9, 0.5))
    plot_size_distribution(R, n, ax=ax_p, label=name, color=color)
    plot_g1_squared(measure(R, n, intensity_mie), BETA, BASELINE, ax=ax_g, label=name, color=color)
ax_p.set_xlim(0, 50)
save_figure(fig2, OUTPUT_DIR, "synthetic_distributions_mie")

# Figure 3: cumulants fits, Mie, with noise
R, n = pdf_grid(size_distribution("normal", 100e-9, 0.2))
noisy = measure(R, n, intensity_mie, noise=NOISE, rng=SEED)

# Figure 3a: linear cumulants fit
plot_fit(noisy, cumulants_linear, "Linear cumulants", "synthetic_cumulants_linear")

# Figure 3b: nonlinear cumulants fit
plot_fit(noisy, cumulants_nonlinear, "Nonlinear cumulants", "synthetic_cumulants_nonlinear")

# Figure 3c: nonlinear moments fit
plot_fit(noisy, moments_nonlinear, "Nonlinear moments", "synthetic_moments_nonlinear")

plt.show()
