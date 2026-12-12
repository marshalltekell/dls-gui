"""Measured DLS data: Ludox AS-30 colloidal silica in water (data/ludox_water).

The points where the instrument records g_2 − 1 = 0 exactly (the end of the correlogram) are
dropped. β and B are those of the linear cumulants fit (Figure 2) in Figures 3-5.

Figure 1: g_2 − 1 of the measurement.
Figure 2: linear cumulants fit, second order, as in ISO 22412.
Figure 3: lognormal size-distribution fit, Mie scattering model. P(R) of the fit (left);
g_2 − 1 and the fit (right), with D_av = 2 R_av and σ_D = 2σ_R.
Figure 4: GENEREG fit, curvature regularizer, λ = λ_SC, Mie scattering model.
Number-weighted (left) and intensity-weighted (right) P(R). The fitted densities per ln R are
converted to P(R) = G(ln R) / R.
Figure 5: g_2 − 1 and the GENEREG fit, B − 1 + β g_1^2, over the fitted points.
"""

import dataclasses
import json
from pathlib import Path

import matplotlib.pyplot as plt

from dls_gui import (
    cumulants_linear,
    fit_regularized,
    fit_size_distribution,
    intensity_mie,
    load_measurement,
    pdf_grid,
    size_distribution,
)
from dls_gui.plotting import (
    plot_cumulants_fit,
    plot_distribution_fit,
    plot_g2,
    plot_regularized_fit,
    plot_size_distribution,
    save_figure,
    subplots,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "ludox_water"
OUTPUT_DIR = Path.home() / "Downloads"
NAME = "ludox_water"

R_MIN, R_MAX = 3e-9, 1e-6  # ends of the GENEREG grid of R (m)

raw = load_measurement(DATA_DIR)
keep = raw.g2_minus_1 != 0
measurement = dataclasses.replace(raw, tau=raw.tau[keep], g2_minus_1=raw.g2_minus_1[keep])
meta = json.loads((DATA_DIR / f"{NAME}.json").read_text())
n_p = meta["sample"]["particle_refractive_index"]

# Figure 1: measurement
fig1, ax = subplots()
plot_g2(measurement, ax=ax)
save_figure(fig1, OUTPUT_DIR, f"{NAME}_measurement")

# Figure 2: linear cumulants fit
cumulants = cumulants_linear(measurement, order=2)
fig2, ax = subplots()
plot_cumulants_fit(measurement, cumulants, ax=ax, fit_label="Linear cumulants")
save_figure(fig2, OUTPUT_DIR, f"{NAME}_cumulants_linear")

# Figure 3: lognormal size-distribution fit
fit = fit_size_distribution(
    measurement,
    "lognormal",
    intensity=intensity_mie,
    particle_refractive_index=n_p,
    beta=cumulants.beta,
    baseline=cumulants.baseline,
)
R_fit, n_fit = pdf_grid(size_distribution(fit.family, fit.mean, fit.cv))
fig3, (ax_p, ax_g) = subplots(2)
plot_size_distribution(R_fit, n_fit, ax=ax_p, label="Fit", color="r", linestyle="--")
plot_distribution_fit(
    measurement, fit, intensity_mie, n_p, ax=ax_g, fit_label="Lognormal distribution"
)
save_figure(fig3, OUTPUT_DIR, f"{NAME}_distribution_fit")

# Figure 4: GENEREG size distributions
reg = fit_regularized(
    measurement,
    R_MIN,
    R_MAX,
    beta=cumulants.beta,
    baseline=cumulants.baseline,
    intensity=intensity_mie,
    particle_refractive_index=n_p,
)
fig4, (ax_n, ax_i) = subplots(2)
plot_size_distribution(
    reg.R, reg.number / reg.R, ax=ax_n, label="GENEREG", color="r", linestyle="--"
)
plot_size_distribution(
    reg.R, reg.intensity / reg.R, ax=ax_i, label="GENEREG", color="r", linestyle="--"
)
for ax in (ax_n, ax_i):
    ax.set_xlim(0, 50)
save_figure(fig4, OUTPUT_DIR, f"{NAME}_genereg_distributions")

# Figure 5: GENEREG fit
fig5, ax = subplots()
plot_regularized_fit(measurement, reg, ax=ax, fit_label="GENEREG")
save_figure(fig5, OUTPUT_DIR, f"{NAME}_genereg_fit")

plt.show()
