"""A single DLS measurement: correlation function and experimental conditions (SI units)."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, eq=False)
class Measurement:
    """Intensity autocorrelation data from one DLS measurement.

    Attributes
    ----------
    tau : numpy.ndarray
        Delay times τ (s), strictly increasing, > 0.
    g2_minus_1 : numpy.ndarray
        Normalized intensity autocorrelation g_2(τ) − 1 (dimensionless).
    temperature : float
        Sample temperature T (K).
    viscosity : float
        Solvent dynamic viscosity η (Pa·s).
    solvent_refractive_index : float
        Solvent refractive index n (dimensionless).
    wavelength : float
        Laser wavelength λ_0 (m).
    angle : float
        Scattering angle θ (rad).
    name : str, optional
        Sample label.
    """

    tau: np.ndarray
    g2_minus_1: np.ndarray
    temperature: float
    viscosity: float
    solvent_refractive_index: float
    wavelength: float
    angle: float
    name: str = ""

    def __post_init__(self) -> None:
        tau = np.array(self.tau, dtype=float)
        g2 = np.array(self.g2_minus_1, dtype=float)

        if tau.ndim != 1 or g2.ndim != 1:
            raise ValueError("tau and g2_minus_1 must be 1-D arrays")
        if tau.size != g2.size:
            raise ValueError(f"tau ({tau.size}) and g2_minus_1 ({g2.size}) differ in length")
        if not np.all(np.isfinite(tau)) or not np.all(np.isfinite(g2)):
            raise ValueError("tau and g2_minus_1 must be finite")
        if np.any(tau <= 0):
            raise ValueError("tau must be > 0")
        if np.any(np.diff(tau) <= 0):
            raise ValueError("tau must be greater than 0 and strictly increasing")
        for field in (
            "temperature",
            "viscosity",
            "solvent_refractive_index",
            "wavelength",
            "angle",
        ):
            value = float(getattr(self, field))
            if not np.isfinite(value):
                raise ValueError(f"{field} must be finite, got {value}")
            object.__setattr__(self, field, value)
        for field in ("temperature", "viscosity", "solvent_refractive_index", "wavelength"):
            if getattr(self, field) <= 0:
                raise ValueError(f"{field} must be > 0, got {getattr(self, field)}")
        if not 0 < self.angle < np.pi:
            raise ValueError(f"angle must be in (0, π) rad, got {self.angle}; use np.deg2rad")
        object.__setattr__(self, "name", str(self.name))

        # Read-only copies, so a frozen Measurement cannot change through its arrays.
        tau.flags.writeable = False
        g2.flags.writeable = False
        object.__setattr__(self, "tau", tau)
        object.__setattr__(self, "g2_minus_1", g2)

    @property
    def q(self) -> float:
        """Scattering vector magnitude q = (4πn/λ_0) sin(θ/2) (m^-1).

        Egelhaaf et al. (2025), Ch. 8 "Dynamic light scattering", text following Eq. (34).
        """
        return 4 * np.pi * self.solvent_refractive_index / self.wavelength * np.sin(self.angle / 2)


def load_measurement(directory) -> Measurement:
    """Read `directory`/<name>.csv and `directory`/<name>.json, with <name> the directory name.

    The CSV has columns tau_s (s) and g2_minus_1; the JSON holds the instrument, sample and
    measurement conditions in SI units. The measurement is named <name>.
    """
    directory = Path(directory).expanduser()
    name = directory.name
    tau, g2_minus_1 = np.loadtxt(
        directory / f"{name}.csv", delimiter=",", skiprows=1, unpack=True, ndmin=2
    )
    meta = json.loads((directory / f"{name}.json").read_text())
    return Measurement(
        tau=tau,
        g2_minus_1=g2_minus_1,
        temperature=meta["measurement"]["temperature_K"],
        viscosity=meta["sample"]["solvent_viscosity_Pa_s"],
        solvent_refractive_index=meta["sample"]["solvent_refractive_index"],
        wavelength=meta["instrument"]["wavelength_m"],
        angle=meta["instrument"]["scattering_angle_rad"],
        name=name,
    )
