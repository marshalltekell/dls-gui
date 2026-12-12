"""Synthetic DLS data for a bimodal suspension of silica spheres in water.

Number distribution: (1 − w) P_1(R) + w P_2(R), with P_1 and P_2 normal (truncated at R = 0);
P_1: D = 14 ± 2 nm (R_av = 7 nm, cv = 1/7), P_2: D = 40 ± 8 nm (R_av = 20 nm, cv = 0.2).
Mie scattering model, with noise. Four sets of figures: w = 0.1 (genereg_bimodal_10pct_*),
w = 0.01 (genereg_bimodal_1pct_*), w = 0.001 (genereg_bimodal_0.1pct_*) and w = 0.0001
(genereg_bimodal_0.01pct_*).

Figure 1: number distribution P(R).
Figure 2: g_2 − 1 of the noisy measurement.
Figure 3: linear cumulants fit, second order, as in ISO 22412.
Figure 4: GENEREG fit, curvature regularizer, λ = λ_SC; β and B held at their true values.
Number-weighted (left) and intensity-weighted (right) P(R), synthetic and fitted. The fitted
densities per ln R are converted to P(R) = G(ln R) / R.
Figure 5: g_2 − 1 and the GENEREG fit, B − 1 + β g_1^2, over the fitted points.
"""

from pathlib import Path

import matplotlib.pyplot as plt

from dls_gui import (
    cumulants_linear,
    fit_regularized,
    intensity_mie,
    pdf_grid,
    size_distribution,
    synthetic_measurement,
)
from dls_gui.plotting import (
    plot_cumulants_fit,
    plot_g2,
    plot_regularized_fit,
    plot_size_distribution,
    save_figure,
    subplots,
)

OUTPUT_DIR = Path.home() / "Downloads"

N_SILICA = 1.45  # particle refractive index n_p of amorphous silica at 633 nm
BETA = 0.8
BASELINE = 1.0
NOISE = 1e-4  # standard deviation of the noise on g_2 − 1
SEED = 0
TAIL = 1e-6
R_MIN, R_MAX = 1e-9, 1e-6  # ends of the GENEREG grid of R (m)
SMALL = size_distribution("normal", 7e-9, 1 / 7)
LARGE = size_distribution("normal", 20e-9, 0.2)


def bimodal_example(w, name):
    """Figures 1-5 for the number fraction w of large particles, saved as `name`_*."""
    # Bimodal number distribution n(R) = (1 − w) P_1(R) + w P_2(R)
    R, _ = pdf_grid(SMALL, r_min=SMALL.ppf(TAIL), r_max=LARGE.ppf(1 - TAIL))
    n = (1 - w) * SMALL.pdf(R) + w * LARGE.pdf(R)

    # Figure 1: number distribution
    fig1, ax = subplots()
    plot_size_distribution(R, n, ax=ax)
    save_figure(fig1, OUTPUT_DIR, f"{name}_distribution")

    # Figure 2: noisy measurement, Mie
    noisy = synthetic_measurement(
        R,
        n,
        intensity=intensity_mie,
        particle_refractive_index=N_SILICA,
        beta=BETA,
        baseline=BASELINE,
        noise=NOISE,
        rng=SEED,
    )
    fig2, ax = subplots()
    plot_g2(noisy, ax=ax)
    save_figure(fig2, OUTPUT_DIR, f"{name}_measurement")

    # Figure 3: linear cumulants fit
    fig3, ax = subplots()
    plot_cumulants_fit(
        noisy, cumulants_linear(noisy, order=2), ax=ax, fit_label="Linear cumulants"
    )
    save_figure(fig3, OUTPUT_DIR, f"{name}_cumulants_linear")

    # Figure 4: GENEREG size distributions
    fit = fit_regularized(
        noisy,
        R_MIN,
        R_MAX,
        beta=BETA,
        baseline=BASELINE,
        intensity=intensity_mie,
        particle_refractive_index=N_SILICA,
    )
    b2 = intensity_mie(R, noisy, N_SILICA)
    fig4, (ax_n, ax_i) = subplots(2)
    plot_size_distribution(R, n, ax=ax_n, label="Synthetic")
    plot_size_distribution(
        fit.R, fit.number / fit.R, ax=ax_n, label="GENEREG", color="r", linestyle="--"
    )
    plot_size_distribution(R, n * b2, ax=ax_i, label="Synthetic")
    plot_size_distribution(
        fit.R, fit.intensity / fit.R, ax=ax_i, label="GENEREG", color="r", linestyle="--"
    )
    for ax in (ax_n, ax_i):
        ax.set_xlim(0, 50)
    save_figure(fig4, OUTPUT_DIR, f"{name}_distributions")

    # Figure 5: GENEREG fit
    fig5, ax = subplots()
    plot_regularized_fit(noisy, fit, ax=ax, fit_label="GENEREG")
    save_figure(fig5, OUTPUT_DIR, f"{name}_fit")


bimodal_example(0.1, "genereg_bimodal_10pct")
bimodal_example(0.01, "genereg_bimodal_1pct")
bimodal_example(0.001, "genereg_bimodal_0.1pct")
bimodal_example(0.0001, "genereg_bimodal_0.01pct")

plt.show()
