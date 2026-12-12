"""Synthetic DLS data for silica spheres in water (number distributions of R).

Figure 1: Rayleigh, RGD and Mie scattering models, normal distribution, R = 100 nm, cv = 0.2.
Figure 2: Mie scattering model, normal (truncated at R = 0), lognormal and gamma distributions,
R = 14 nm, cv = 0.5; P(R) (left) and (g_2 − B)/β (right).

cv = σ_R / R_av is the coefficient of variation of the number distribution.

Each figure shows (g_2 − B)/β = [f^M(q, τ)]^2.
"""

from pathlib import Path

import matplotlib.pyplot as plt

from dls_gui import (
    intensity_mie,
    intensity_rayleigh,
    intensity_rgd,
    pdf_grid,
    size_distribution,
    synthetic_measurement,
)
from dls_gui.plotting import plot_g1_squared, plot_size_distribution, save_figure, subplots

OUTPUT_DIR = Path.home() / "Downloads"

N_SILICA = 1.45  # particle refractive index n_p of amorphous silica at 633 nm
BETA = 0.8
BASELINE = 1.0

FAMILIES = {"Normal": "normal", "Lognormal": "lognormal", "Gamma": "gamma"}
MODELS = {"Rayleigh": intensity_rayleigh, "RGD": intensity_rgd, "Mie": intensity_mie}
COLORS = ["tab:blue", "tab:orange", "tab:green"]


def measure(R, n, intensity):
    return synthetic_measurement(
        R,
        n,
        intensity=intensity,
        particle_refractive_index=N_SILICA,
        beta=BETA,
        baseline=BASELINE,
    )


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

plt.show()
