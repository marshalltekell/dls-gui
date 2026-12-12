import dataclasses
import json

import numpy as np
import pytest

from dls_gui import Measurement, load_measurement


def valid_kwargs(**overrides):
    kwargs = dict(
        tau=np.logspace(-6, 0, 10),
        g2_minus_1=np.linspace(0.9, 0.0, 10),
        temperature=298.15,
        viscosity=8.9e-4,
        solvent_refractive_index=1.33,
        wavelength=633e-9,
        angle=np.deg2rad(173.0),
    )
    kwargs.update(overrides)
    return kwargs


# --- normalization ---------------------------------------------------------------------------------


def test_arrays_become_float_ndarrays():
    m = Measurement(**valid_kwargs(tau=[1, 2, 3], g2_minus_1=[1, 0, 0]))
    assert isinstance(m.tau, np.ndarray) and m.tau.dtype == np.float64
    assert isinstance(m.g2_minus_1, np.ndarray) and m.g2_minus_1.dtype == np.float64


def test_scalars_become_float():
    m = Measurement(**valid_kwargs(temperature=np.float64(298), solvent_refractive_index=1))
    for field in ("temperature", "viscosity", "solvent_refractive_index", "wavelength", "angle"):
        assert type(getattr(m, field)) is float


def test_name_becomes_str():
    assert Measurement(**valid_kwargs()).name == ""
    assert Measurement(**valid_kwargs(name=3)).name == "3"


def test_arrays_are_copies():
    tau = np.logspace(-6, 0, 10)
    m = Measurement(**valid_kwargs(tau=tau))
    tau[0] = 99.0
    assert m.tau[0] == pytest.approx(1e-6)


# --- immutability ----------------------------------------------------------------------------------


def test_fields_cannot_be_reassigned():
    m = Measurement(**valid_kwargs())
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.temperature = 300.0


def test_arrays_are_read_only():
    m = Measurement(**valid_kwargs())
    with pytest.raises(ValueError):
        m.tau[0] = 1.0
    with pytest.raises(ValueError):
        m.g2_minus_1[0] = 1.0


# --- q ---------------------------------------------------------------------------------------------


def test_q():
    # q = (4πn/λ_0) sin(θ/2); at θ = π/3, sin(π/6) = 1/2, so q = 2πn/λ_0
    m = Measurement(**valid_kwargs(angle=np.pi / 3))
    assert m.q == pytest.approx(2 * np.pi * 1.33 / 633e-9, rel=1e-12)


# --- validation ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(tau=np.ones((2, 5)), g2_minus_1=np.ones((2, 5))), "1-D"),
        (dict(g2_minus_1=np.ones(9)), "differ in length"),
        (dict(g2_minus_1=np.r_[np.nan, np.ones(9)]), "finite"),
        (dict(tau=np.r_[0.0, np.logspace(-6, 0, 9)]), "> 0"),
        (dict(tau=np.r_[-1e-6, np.logspace(-6, 0, 9)]), "> 0"),
        (dict(tau=np.logspace(0, -6, 10)), "strictly increasing"),
        (dict(tau=np.r_[1e-6, np.logspace(-6, 0, 9)]), "strictly increasing"),
        (dict(temperature=np.inf), "finite"),
        (dict(viscosity=np.nan), "finite"),
        (dict(temperature=0.0), "temperature must be > 0"),
        (dict(viscosity=-1.0), "viscosity must be > 0"),
        (dict(solvent_refractive_index=0.0), "solvent_refractive_index must be > 0"),
        (dict(wavelength=-633e-9), "wavelength must be > 0"),
        (dict(angle=0.0), "angle"),
        (dict(angle=np.pi), "angle"),
        (dict(angle=173.0), "np.deg2rad"),
    ],
)
def test_invalid_input_raises(overrides, match):
    with pytest.raises(ValueError, match=match):
        Measurement(**valid_kwargs(**overrides))


# --- load_measurement ------------------------------------------------------------------------------


def test_load_measurement(tmp_path):
    directory = tmp_path / "sample"
    directory.mkdir()
    (directory / "sample.csv").write_text("tau_s,g2_minus_1\n1e-6,0.9\n2e-6,0.8\n4e-6,0.0\n")
    meta = {
        "instrument": {"wavelength_m": 632.8e-9, "scattering_angle_rad": 3.0},
        "sample": {"solvent_refractive_index": 1.33, "solvent_viscosity_Pa_s": 0.89e-3},
        "measurement": {"temperature_K": 298.15},
    }
    (directory / "sample.json").write_text(json.dumps(meta))
    m = load_measurement(directory)
    np.testing.assert_array_equal(m.tau, [1e-6, 2e-6, 4e-6])
    np.testing.assert_array_equal(m.g2_minus_1, [0.9, 0.8, 0.0])
    assert (m.temperature, m.viscosity) == (298.15, 0.89e-3)
    assert (m.solvent_refractive_index, m.wavelength, m.angle) == (1.33, 632.8e-9, 3.0)
    assert m.name == "sample"
