"""Tests for `Samples` in `utility.samples`."""

import re

import numpy as np
import pytest

import darkflipper as dfp

NAMES = ["a", "b", "S8"]
NAME_FIELDS = ["names", "derived_names"]
PER_ROW_FIELDS = ["weights", "log_weights", "chi_squared_statistic"]
ZERO_WEIGHTS = [("weights", 0.0), ("log_weights", -np.inf)]


@pytest.fixture(scope="module")
def points():
    return np.random.default_rng(0).normal(size=(10, 3))


def test_samples_keeps_fields(points):
    samples = dfp.Samples(points, NAMES, derived_names=("S8",))
    assert samples.points is points
    assert samples.names == NAMES
    assert samples.weights is None
    assert samples.log_weights is None
    assert samples.chi_squared_statistic is None
    assert samples.derived_names == ("S8",)


@pytest.mark.parametrize("field", PER_ROW_FIELDS)
def test_samples_accepts_per_row_arrays(points, field):
    value = np.ones(10)
    samples = dfp.Samples(points, NAMES, **{field: value})
    assert getattr(samples, field) is value


def test_samples_rejects_both_weights(points):
    with pytest.raises(ValueError, match="weights"):
        dfp.Samples(points, NAMES, weights=np.ones(10), log_weights=np.zeros(10))


def test_samples_rejects_unknown_derived_name(points):
    with pytest.raises(
        ValueError,
        match=r"`derived_names` contains names that `names` does not have: "
        r"\['Omega_m'\]; `names` has \['a', 'b', 'S8'\]",
    ):
        dfp.Samples(points, NAMES, derived_names=["Omega_m"])


def test_samples_rejects_column_count(points):
    with pytest.raises(ValueError, match="names"):
        dfp.Samples(points, NAMES[:2])


@pytest.mark.parametrize("field", PER_ROW_FIELDS)
def test_samples_rejects_row_count(points, field):
    with pytest.raises(ValueError, match=field):
        dfp.Samples(points, NAMES, **{field: np.ones(9)})


@pytest.mark.parametrize("shape", [(10,), (), (10, 3, 1)])
def test_samples_rejects_points_not_2d(shape):
    with pytest.raises(ValueError, match=r"`points` must be 2D"):
        dfp.Samples(np.zeros(shape), NAMES)


@pytest.mark.parametrize(
    "bad, message",
    [
        (-1.0, "`weights` must be >= 0; got 1 negative values."),
        (np.nan, "`weights` must be finite; got 1 NaN or inf values."),
        (np.inf, "`weights` must be finite; got 1 NaN or inf values."),
        (-np.inf, "`weights` must be finite; got 1 NaN or inf values."),
    ],
)
def test_samples_rejects_bad_weight(points, bad, message):
    weights = np.ones(10)
    weights[3] = bad
    with pytest.raises(ValueError, match=re.escape(message)):
        dfp.Samples(points, NAMES, weights=weights)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_samples_rejects_bad_log_weight(points, bad):
    log_weights = np.zeros(10)
    log_weights[3] = bad
    with pytest.raises(ValueError, match="`log_weights` must be"):
        dfp.Samples(points, NAMES, log_weights=log_weights)


@pytest.mark.parametrize("field, value", ZERO_WEIGHTS)
def test_samples_rejects_zero_total_weight(points, field, value):
    with pytest.raises(ValueError, match=f"`{field}` .*total"):
        dfp.Samples(points, NAMES, **{field: np.full(10, value)})


@pytest.mark.parametrize("field, value", ZERO_WEIGHTS)
def test_samples_accepts_single_zero_weight(points, field, value):
    weight_values = np.full(10, 1.0 if field == "weights" else 0.0)
    weight_values[3] = value
    samples = dfp.Samples(points, NAMES, **{field: weight_values})
    assert getattr(samples, field) is weight_values


def test_samples_accepts_non_finite_chi_squared_statistic(points):
    chi2 = np.ones(10)
    chi2[3] = -np.inf
    samples = dfp.Samples(points, NAMES, chi_squared_statistic=chi2)
    assert samples.chi_squared_statistic is chi2


@pytest.mark.parametrize("field", PER_ROW_FIELDS)
@pytest.mark.parametrize("value", [np.ones((10, 2)), 1.0])
def test_samples_rejects_per_row_array_not_1d(points, field, value):
    with pytest.raises(ValueError, match=rf"`{field}` must have shape \(n_samples,\)"):
        dfp.Samples(points, NAMES, **{field: value})


def test_samples_rejects_points_without_rows():
    message = "`points` must not be empty; got shape (0, 3); give at least one sample."
    with pytest.raises(ValueError, match=re.escape(message)):
        dfp.Samples(np.zeros((0, 3)), NAMES)


def test_samples_rejects_negative_chi_squared_statistic(points):
    chi2 = np.ones(10)
    chi2[[2, 5]] = -1.0
    message = "`chi_squared_statistic` must be >= 0; got 2 negative values."
    with pytest.raises(ValueError, match=re.escape(message)):
        dfp.Samples(points, NAMES, chi_squared_statistic=chi2)


@pytest.mark.parametrize("field", NAME_FIELDS)
def test_samples_rejects_repeated_names(points, field):
    with pytest.raises(ValueError, match=rf"`{field}` .*\['S8'\]"):
        dfp.Samples(points, **{"names": NAMES, field: ["a", "S8", "S8"]})


@pytest.mark.parametrize("field", NAME_FIELDS)
@pytest.mark.parametrize("value", ["S8", ["a", "b", 3], [["a"], "b", "S8"]])
def test_samples_rejects_names_not_str(points, field, value):
    kwargs = {"names": NAMES, field: value}
    with pytest.raises(ValueError, match=rf"`{field}` must be a list or tuple of str"):
        dfp.Samples(points, **kwargs)
