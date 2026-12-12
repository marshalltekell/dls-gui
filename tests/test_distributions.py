import numpy as np
import pytest
from scipy import stats

from dls_gui import pdf_grid, size_distribution


@pytest.mark.parametrize("family", ["lognormal", "gamma"])
@pytest.mark.parametrize("cv", [0.05, 0.2, 0.5, 1.0])
def test_moments_match(family, cv):
    dist = size_distribution(family, 14e-9, cv)
    assert dist.mean() == pytest.approx(14e-9, rel=1e-12)
    assert dist.std() == pytest.approx(cv * 14e-9, rel=1e-12)


def test_normal_moments_when_truncation_negligible():
    dist = size_distribution("normal", 100e-9, 0.2)
    assert dist.mean() == pytest.approx(100e-9, rel=1e-6)
    assert dist.std() == pytest.approx(20e-9, rel=1e-5)


def test_normal_truncated_at_zero():
    dist = size_distribution("normal", 14e-9, 0.5)
    assert dist.cdf(0.0) == 0.0
    assert dist.mean() > 14e-9


@pytest.mark.parametrize("family", ["normal", "lognormal", "gamma"])
def test_pdf_grid(family):
    dist = size_distribution(family, 14e-9, 0.5)
    R, P = pdf_grid(dist, n_points=2001)
    assert R.size == P.size == 2001
    assert R[0] > 0
    assert np.all(np.diff(R) > 0)
    assert np.trapezoid(P, R) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize(
    "args", [("weibull", 14e-9, 0.2), ("normal", 0.0, 0.2), ("normal", 14e-9, 0.0)]
)
def test_invalid_inputs(args):
    with pytest.raises(ValueError):
        size_distribution(*args)


def test_invalid_tail():
    with pytest.raises(ValueError):
        pdf_grid(size_distribution("gamma", 14e-9, 0.2), tail=0.5)


def test_pdf_grid_any_scipy_distribution():
    R, P = pdf_grid(stats.weibull_min(c=2, scale=15e-9), n_points=2001)
    assert R[0] > 0
    assert np.trapezoid(P, R) == pytest.approx(1.0, abs=1e-4)


def test_pdf_grid_rejects_negative_support():
    with pytest.raises(ValueError, match="support"):
        pdf_grid(stats.norm(loc=14e-9, scale=7e-9))


def test_pdf_grid_user_range():
    R, _ = pdf_grid(size_distribution("gamma", 14e-9, 0.5), r_min=1e-9, r_max=50e-9)
    assert R[0] == 1e-9
    assert R[-1] == 50e-9


def test_pdf_grid_one_limit_defaults_to_tail():
    dist = size_distribution("gamma", 14e-9, 0.5)
    R, _ = pdf_grid(dist, r_max=50e-9, tail=1e-4)
    assert R[0] == pytest.approx(dist.ppf(1e-4), rel=1e-12)
    assert R[-1] == 50e-9


@pytest.mark.parametrize(
    "limits", [{"r_min": 0.0}, {"r_min": -1e-9}, {"r_min": 30e-9, "r_max": 20e-9}]
)
def test_pdf_grid_invalid_range(limits):
    with pytest.raises(ValueError, match="r_min"):
        pdf_grid(size_distribution("gamma", 14e-9, 0.5), **limits)
