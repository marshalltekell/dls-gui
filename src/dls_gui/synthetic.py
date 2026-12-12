"""Synthetic DLS data for dilute suspensions of homogeneous spheres in Brownian motion."""

import dataclasses
from collections.abc import Callable

import numpy as np

from .measurement import Measurement
from .physics import diffusion_coefficient, field_correlation
from .scattering import intensity_rayleigh


def model_g2_minus_1(
    radius,
    number_weights,
    conditions: Measurement,
    *,
    intensity: Callable = intensity_rayleigh,
    particle_refractive_index: complex | None = None,
    beta: float = 0.8,
    baseline: float = 1.0,
) -> np.ndarray:
    """g_2(τ) − 1 of a dilute suspension of spheres with a known size distribution.

    g_2(τ) = B + β [f^M(q, τ)]^2                        Eq. (27); Frisken (2001), Eq. (2)
    f^M(q, τ) from Eq. (36), with D_j from Eq. (33) and weights n_j b_j^2

    Egelhaaf et al. (2025), Ch. 8 "Dynamic light scattering". b_j^2 from `intensity`.

    Parameters
    ----------
    radius : float or numpy.ndarray
        Particle radii R_j (m).
    number_weights : numpy.ndarray
        Number of particles n_j at each R_j (any scale).
    conditions : Measurement
        Delay times τ and experimental conditions; its g_2 − 1 is not used.
    intensity : callable
        Scattering model from `dls_gui.scattering`: intensity_rayleigh, intensity_rgd or
        intensity_mie.
    particle_refractive_index : complex, optional
        Particle refractive index n_p (dimensionless); required by intensity_mie.
    beta : float
        Coherence factor β (dimensionless), Eq. (27).
    baseline : float
        Long-time baseline B of g_2 (dimensionless).
    """
    R = np.atleast_1d(np.asarray(radius, dtype=float))
    n = np.asarray(number_weights, dtype=float)
    D = diffusion_coefficient(R, conditions.temperature, conditions.viscosity)
    b2 = n * intensity(R, conditions, particle_refractive_index)
    return (baseline - 1) + beta * field_correlation(conditions.tau, conditions.q, D, b2) ** 2


def synthetic_measurement(
    radius,
    number_weights=None,
    *,
    intensity: Callable = intensity_rayleigh,
    particle_refractive_index: complex | None = None,
    tau=None,
    temperature: float = 298.15,
    viscosity: float = 8.9e-4,
    solvent_refractive_index: float = 1.33,
    wavelength: float = 633e-9,
    angle: float = np.deg2rad(173.0),
    beta: float = 0.8,
    baseline: float = 1.0,
    noise: float = 0.0,
    rng: np.random.Generator | int | None = None,
    name: str = "synthetic",
) -> Measurement:
    """Measurement whose g_2(τ) − 1 is computed from a known size distribution by
    `model_g2_minus_1`, plus optional Gaussian noise.

    Parameters
    ----------
    radius : float or numpy.ndarray
        Particle radii R_j (m).
    number_weights : numpy.ndarray, optional
        Number of particles n_j at each R_j (any scale). Default: equal.
    intensity : callable
        Scattering model from `dls_gui.scattering`: intensity_rayleigh, intensity_rgd or
        intensity_mie.
    particle_refractive_index : complex, optional
        Particle refractive index n_p (dimensionless); required by intensity_mie.
    tau : numpy.ndarray, optional
        Delay times τ (s). Default: 200 points log-spaced over [1e-7, 1] s.
    temperature, viscosity, solvent_refractive_index, wavelength, angle
        As in `Measurement` (K, Pa·s, -, m, rad).
    beta : float
        Coherence factor β (dimensionless), Eq. (27).
    baseline : float
        Long-time baseline B of g_2 (dimensionless); 1 for an ideal correlator.
    noise : float
        Standard deviation of additive Gaussian noise on g_2(τ) − 1.
    rng : numpy.random.Generator or int, optional
        Random generator or seed for the noise.
    name : str
        Sample label.
    """
    R = np.atleast_1d(np.asarray(radius, dtype=float))
    n = np.ones_like(R) if number_weights is None else np.asarray(number_weights, dtype=float)
    if tau is None:
        tau = np.logspace(-7, 0, 200)

    # Conditions first, so the scattering model can read q, n, λ_0 and θ from them.
    conditions = Measurement(
        tau=tau,
        g2_minus_1=np.zeros(np.size(tau)),
        temperature=temperature,
        viscosity=viscosity,
        solvent_refractive_index=solvent_refractive_index,
        wavelength=wavelength,
        angle=angle,
        name=name,
    )

    g2_minus_1 = model_g2_minus_1(
        R,
        n,
        conditions,
        intensity=intensity,
        particle_refractive_index=particle_refractive_index,
        beta=beta,
        baseline=baseline,
    )

    if noise > 0:
        g2_minus_1 = g2_minus_1 + np.random.default_rng(rng).normal(0.0, noise, g2_minus_1.size)

    return dataclasses.replace(conditions, g2_minus_1=g2_minus_1)
