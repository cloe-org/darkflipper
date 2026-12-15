"""Tests for `Samples`, `as_arrays` and the weighted statistics in `utility.samples`."""

import re

import numpy as np
import pytest
from getdist import MCSamples

import darkflipper as dfp
from darkflipper.utility.samples import as_arrays, weighted_mean_cov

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


@pytest.fixture(scope="module")
def chain():
    rng = np.random.default_rng(1)
    return {
        "points": rng.normal(size=(10, 3)),
        "weights": rng.uniform(0.5, 1.5, size=10),
        "chi_squared_statistic": rng.chisquare(5, size=10),
    }


def _as_mcsamples(chain, **kwargs):
    with_chi2 = np.column_stack([chain["points"], chain["chi_squared_statistic"]])
    return MCSamples(samples=with_chi2, names=NAMES + ["chi2"], **kwargs)


def test_as_arrays_mcsamples_matches_samples(chain):
    samples = dfp.Samples(
        chain["points"],
        NAMES,
        weights=chain["weights"],
        chi_squared_statistic=chain["chi_squared_statistic"],
    )
    mcsamples = _as_mcsamples(chain, weights=chain["weights"])
    for got, expected in zip(
        as_arrays(mcsamples, ["S8", "a"]), as_arrays(samples, ["S8", "a"])
    ):
        assert got == pytest.approx(expected, rel=1e-12)


def test_as_arrays_returns_columns_of_params(chain):
    points, weights, chi2 = as_arrays(dfp.Samples(chain["points"], NAMES), ["S8", "a"])
    assert points == pytest.approx(chain["points"][:, [2, 0]], rel=1e-12)
    assert chi2 is None


def test_as_arrays_log_weights_match_weights(chain):
    log_weights = np.log(chain["weights"]) + 1000.0
    from_log = as_arrays(
        dfp.Samples(chain["points"], NAMES, log_weights=log_weights), NAMES
    )
    from_linear = as_arrays(
        dfp.Samples(chain["points"], NAMES, weights=chain["weights"]), NAMES
    )
    assert from_log[1] == pytest.approx(from_linear[1], rel=1e-12)
    assert from_linear[1] == pytest.approx(
        chain["weights"] / chain["weights"].sum(), rel=1e-12
    )


def test_as_arrays_equal_weights_without_weights(chain):
    _, weights, _ = as_arrays(dfp.Samples(chain["points"], NAMES), NAMES)
    assert weights == pytest.approx(np.full(10, 0.1), rel=1e-12)


def test_as_arrays_drops_non_finite_rows_with_warning():
    points = np.ones((10, 3))
    points[[2, 5], 0] = np.nan
    points[7, 1] = np.nan
    weights = np.ones(10)
    weights[2] = 3.0
    samples = dfp.Samples(points, NAMES, weights=weights)
    with pytest.warns(
        UserWarning,
        match=r"2 of 10 rows \(20%\).* 33\.3% of the posterior weight, "
        r"with a non-finite",
    ):
        kept, kept_weights, _ = as_arrays(samples, ["a", "S8"])
    assert np.shape(kept) == (8, 2)
    assert kept_weights == pytest.approx(np.full(8, 1 / 8), rel=1e-12)


def test_as_arrays_drops_non_finite_chi_squared_statistic(chain):
    chi2 = chain["chi_squared_statistic"].copy()
    chi2[4] = np.nan
    samples = dfp.Samples(chain["points"], NAMES, chi_squared_statistic=chi2)
    with pytest.warns(UserWarning, match="1 of 10 rows"):
        points, _, kept_chi2 = as_arrays(samples, NAMES)
    assert points == pytest.approx(np.delete(chain["points"], 4, axis=0), rel=1e-12)
    assert kept_chi2 == pytest.approx(np.delete(chi2, 4), rel=1e-12)


def test_as_arrays_never_reads_chi_squared_statistic_from_loglikes(chain):
    loglikes = np.arange(10.0)
    _, _, chi2 = as_arrays(_as_mcsamples(chain, loglikes=loglikes), NAMES)
    assert chi2 == pytest.approx(chain["chi_squared_statistic"], rel=1e-12)

    without_chi2 = MCSamples(samples=chain["points"], names=NAMES, loglikes=loglikes)
    assert as_arrays(without_chi2, NAMES)[2] is None


def test_as_arrays_without_params_drops_only_non_finite_chi_squared(chain):
    points = chain["points"].copy()
    points[2, 0] = np.nan
    chi2 = chain["chi_squared_statistic"].copy()
    chi2[4] = np.inf
    samples = dfp.Samples(points, NAMES, chi_squared_statistic=chi2)
    with pytest.warns(UserWarning, match="1 of 10 rows.*non-finite chi-squared"):
        kept, weights, kept_chi2 = as_arrays(samples, None)
    assert np.shape(kept) == (9, 0)
    assert weights == pytest.approx(np.full(9, 1 / 9), rel=1e-12)
    assert kept_chi2 == pytest.approx(np.delete(chi2, 4), rel=1e-12)


def test_as_arrays_unknown_params_error_names_samples_argument(chain):
    with pytest.raises(
        ValueError,
        match=r"`index` contains names that `baseline` does not have: \['w0'\]; "
        r"`baseline` has \['a', 'b', 'S8'\]",
    ):
        as_arrays(
            dfp.Samples(chain["points"], NAMES),
            ["w0"],
            params_argument_name="index",
            samples_argument_name="baseline",
        )


@pytest.mark.parametrize("params", ["a", [], 5, [["a"]], [0]])
def test_as_arrays_rejects_params_not_a_list_of_names(chain, params):
    with pytest.raises(ValueError, match=rf"`params` .*got {re.escape(repr(params))}"):
        as_arrays(dfp.Samples(chain["points"], NAMES), params)


def test_as_arrays_rejects_repeated_params(chain):
    with pytest.raises(ValueError, match=r"`params` .*\['a'\]"):
        as_arrays(dfp.Samples(chain["points"], NAMES), ["a", "S8", "a"])


def test_as_arrays_ignores_negative_mcsamples_chi2(chain):
    negative = dict(chain)
    negative["chi_squared_statistic"] = chain["chi_squared_statistic"].copy()
    negative["chi_squared_statistic"][[1, 6]] = -3.0
    with pytest.warns(UserWarning, match="`chi2` .*2 negative values.*not used"):
        points, _, chi2 = as_arrays(_as_mcsamples(negative), NAMES)
    assert chi2 is None
    assert points == pytest.approx(chain["points"], rel=1e-12)


@pytest.mark.parametrize(
    "weights, message",
    [
        (np.array([1.0, np.nan] + [1.0] * 8), "`weights` must be"),
        (np.zeros(10), "`weights` are all zero"),
    ],
)
def test_as_arrays_rejects_bad_mcsamples_weights(chain, weights, message):
    with pytest.raises(ValueError, match=message):
        as_arrays(_as_mcsamples(chain, weights=weights), NAMES)


def test_as_arrays_rejects_dropping_every_row(chain):
    points = chain["points"].copy()
    points[:, 1] = np.nan
    with pytest.raises(ValueError, match="no rows left"):
        as_arrays(dfp.Samples(points, NAMES), ["a", "b"])


def test_as_arrays_type_error_names_samples_argument(chain):
    with pytest.raises(ValueError, match="`baseline` must be a `Samples` or"):
        as_arrays(chain["points"], NAMES, samples_argument_name="baseline")


def test_as_arrays_dropping_every_row_names_samples_argument(chain):
    points = chain["points"].copy()
    points[:, 0] = np.nan
    with pytest.raises(ValueError, match="Every row of `baseline` with non-zero"):
        as_arrays(dfp.Samples(points, NAMES), ["a"], samples_argument_name="baseline")


def test_as_arrays_mcsamples_error_names_samples_argument(chain):
    weights = np.array([1.0, np.nan] + [1.0] * 8)
    with pytest.raises(ValueError, match="`baseline` cannot be read as `Samples`: "):
        as_arrays(
            _as_mcsamples(chain, weights=weights),
            NAMES,
            samples_argument_name="baseline",
        )


def test_weighted_mean_cov_divides_by_summed_weights():
    mean, cov = weighted_mean_cov(np.array([[0.0, 0.0], [2.0, -2.0]]), [3.0, 1.0])
    assert mean == pytest.approx([0.5, -0.5], rel=1e-12)
    assert cov == pytest.approx(np.array([[0.75, -0.75], [-0.75, 0.75]]), rel=1e-12)


def test_equal_tailed_interval_of_reweighted_gaussian():
    x = np.random.default_rng(2).normal(0.0, 2.0, size=50_000)
    # Weights turn N(0, 2^2) into N(0, 1).
    samples = dfp.Samples(x.reshape(-1, 1), ["a"], weights=np.exp(-3 * x**2 / 8))
    lower, upper = dfp.equal_tailed_interval(samples, "a", 0.95)
    assert (lower, upper) == pytest.approx((-1.96, 1.96), abs=0.03)


@pytest.mark.parametrize("level", [0, 1, -0.1, 1.5, np.nan, "0.95", None])
def test_equal_tailed_interval_rejects_level(chain, level):
    with pytest.raises(ValueError, match="level"):
        dfp.equal_tailed_interval(dfp.Samples(chain["points"], NAMES), "a", level)


def test_equal_tailed_interval_mcsamples_matches_samples(chain):
    samples = dfp.Samples(chain["points"], NAMES, weights=chain["weights"])
    mcsamples = _as_mcsamples(chain, weights=chain["weights"])
    assert dfp.equal_tailed_interval(mcsamples, "b", 0.68) == pytest.approx(
        dfp.equal_tailed_interval(samples, "b", 0.68), rel=1e-12
    )


@pytest.mark.parametrize("param", [5, ["a"]])
def test_equal_tailed_interval_rejects_param_not_str(chain, param):
    with pytest.raises(ValueError, match=r"`param` must be one str name"):
        dfp.equal_tailed_interval(dfp.Samples(chain["points"], NAMES), param, 0.68)


def test_equal_tailed_interval_rejects_unknown_param(chain):
    with pytest.raises(
        ValueError,
        match=r"`param` contains names that `samples` does not have: \['zz'\]",
    ):
        dfp.equal_tailed_interval(dfp.Samples(chain["points"], NAMES), "zz", 0.68)


def _with_nan_row(chain):
    points = chain["points"].copy()
    points[3, 0] = np.nan
    return dfp.Samples(points, NAMES)


def _with_negative_chi2(chain):
    negative = dict(chain, chi_squared_statistic=-chain["chi_squared_statistic"])
    return _as_mcsamples(negative)


@pytest.mark.parametrize("make_samples", [_with_nan_row, _with_negative_chi2])
def test_equal_tailed_interval_warnings_name_callers_line(chain, make_samples):
    with pytest.warns(UserWarning) as record:
        dfp.equal_tailed_interval(make_samples(chain), "a", 0.68)
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    "make_samples, message",
    [
        (_with_nan_row, r"Dropped 1 of 10 rows \(10%\) of `baseline`"),
        (_with_negative_chi2, "The `chi2` parameter of `baseline` has 10"),
    ],
)
def test_as_arrays_warnings_name_samples_argument(chain, make_samples, message):
    with pytest.warns(UserWarning, match=message):
        as_arrays(make_samples(chain), ["a"], samples_argument_name="baseline")
