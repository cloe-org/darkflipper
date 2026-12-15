"""Hold posterior samples, and compute their weighted mean, covariance and credible intervals."""

import numbers
import warnings
from collections import Counter
from dataclasses import dataclass

import numpy as np
from getdist import MCSamples

from .checks import _check_finite


@dataclass
class Samples:
    """
    Weighted posterior samples held as arrays.

    Parameters
    ----------
    points : array-like, shape (n_samples, n_names)
        Parameter values, one row per sample and one column per name.
    names : list or tuple of str
        Parameter names, one per column of `points`.
    weights : array-like, shape (n_samples,), optional
        Linear weight of each sample. Give at most one of `weights` and
        `log_weights`; with neither, all samples weigh the same.
    log_weights : array-like, shape (n_samples,), optional
        Natural logarithm of the weight of each sample.
    chi_squared_statistic : array-like, shape (n_samples,), optional
        Chi-squared statistic of each sample, without prior terms or
        constants; not the log-likelihood.
    derived_names : list or tuple of str, optional
        Names in `names` that are derived parameters (e.g. `S8`).

    Raises
    ------
    ValueError
        If the inputs are invalid or inconsistent (e.g. both `weights` and
        `log_weights` given, a negative weight or a finite negative chi-squared
        statistic).

    Examples
    --------
    >>> points = np.array([[0.3, 0.8, 0.81], [0.31, 0.79, 0.82]])
    >>> samples = Samples(points, ["Omega_m", "sigma8", "S8"],
    ...                   derived_names=["S8"])
    """

    points: np.ndarray
    names: list[str] | tuple[str, ...]
    weights: np.ndarray | None = None
    log_weights: np.ndarray | None = None
    chi_squared_statistic: np.ndarray | None = None
    derived_names: list[str] | tuple[str, ...] = ()

    def __post_init__(self):
        if self.weights is not None and self.log_weights is not None:
            raise ValueError(
                "Give at most one of `weights` and `log_weights`, not both."
            )

        _check_names(self.names, "names")
        _check_names(self.derived_names, "derived_names", self.names, "names")

        shape = np.shape(self.points)
        if len(shape) != 2:
            raise ValueError(
                f"`points` must be 2D (n_samples, n_names); got shape {shape}; "
                "use `points.reshape(-1, 1)` for one parameter."
            )
        n_rows, n_columns = shape
        if n_rows == 0:
            raise ValueError(
                f"`points` must not be empty; got shape {shape}; "
                "give at least one sample."
            )
        if n_columns != len(self.names):
            raise ValueError(
                f"`points` has {n_columns} columns but `names` has "
                f"{len(self.names)} entries; they must be equal."
            )

        for field in ("weights", "log_weights", "chi_squared_statistic"):
            value = getattr(self, field)
            if value is not None and np.shape(value) != (n_rows,):
                raise ValueError(
                    f"`{field}` must have shape (n_samples,) = ({n_rows},), one "
                    f"entry per row of `points`; got shape {np.shape(value)}."
                )

        if self.weights is not None:
            _check_weights(self.weights)
        if self.log_weights is not None:
            _check_log_weights(self.log_weights)

        if self.chi_squared_statistic is not None:
            n_negative = _count_negative(self.chi_squared_statistic)
            if n_negative:
                raise ValueError(
                    f"`chi_squared_statistic` must be >= 0; got {n_negative} "
                    "negative values."
                )


def as_arrays(
    samples, params, params_argument_name="params", samples_argument_name="samples"
):
    """
    Return the points, normalised weights and chi-squared statistics of samples.

    Rows with a non-finite value in `params` or in the chi-squared statistic are
    dropped with a warning.

    Parameters
    ----------
    samples : Samples or getdist.MCSamples
        Posterior samples. For an `MCSamples`, the chi-squared statistic is read
        from a parameter named `chi2`.
    params : list or tuple of str, or None
        Names of the parameters to return, in the order of the columns. `None`
        reads no parameter column, so only rows with a non-finite chi-squared
        statistic are dropped.
    params_argument_name : str, optional
        Name of the caller's argument that gave `params`, for error messages.
    samples_argument_name : str, optional
        Name of the caller's argument that gave `samples`, for error messages.

    Returns
    -------
    points : ndarray, shape (n_kept, n_params)
        Values of `params` in the rows kept; `n_params` is 0 if `params` is
        `None`.
    weights : ndarray, shape (n_kept,)
        Weights of the rows kept, normalised to sum to one.
    chi_squared_statistic : ndarray, shape (n_kept,), or None
        Chi-squared statistic of the rows kept, or `None` if there is none.

    Raises
    ------
    ValueError
        If `samples` or `params` is invalid, or no row with non-zero weight is
        left.

    Warns
    -----
    UserWarning
        If rows are dropped, or if the `chi2` of an `MCSamples` has finite negative
        values and is not used as the chi-squared statistic.
    """
    samples, n_negative_chi2 = _as_samples(samples, samples_argument_name)

    points = _columns(samples, params, params_argument_name, samples_argument_name)
    chi_squared_statistic = samples.chi_squared_statistic
    if chi_squared_statistic is not None:
        chi_squared_statistic = np.asarray(chi_squared_statistic, dtype=float)
    weights = _unnormalised_weights(samples)
    kept = _finite_rows(points, chi_squared_statistic)

    # stacklevel=3: metrics call this internal function, so name the user's line.
    if n_negative_chi2:
        warnings.warn(
            f"The `chi2` parameter of `{samples_argument_name}` has "
            f"{n_negative_chi2} negative values, so it is not used as the "
            "chi-squared statistic, which cannot be negative.",
            stacklevel=3,
        )

    cause = "a non-finite chi-squared statistic"
    if params is not None:
        cause = f"a non-finite value in {list(params)} or {cause}"
    kept_weights, dropped_message = _drop_non_finite_rows(
        weights, kept, cause, samples_argument_name
    )
    if dropped_message:
        warnings.warn(dropped_message, stacklevel=3)

    if chi_squared_statistic is not None:
        chi_squared_statistic = chi_squared_statistic[kept]
    return points[kept], kept_weights, chi_squared_statistic


def weighted_mean_cov(points, weights):
    """
    Return the weighted mean and covariance of points.

    The covariance is normalised by the summed weights.

    Parameters
    ----------
    points : ndarray, shape (n_samples, n_params)
        Parameter values, one row per sample.
    weights : array-like, shape (n_samples,)
        Weight of each sample.

    Returns
    -------
    mean : ndarray, shape (n_params,)
        Weighted mean of each parameter.
    cov : ndarray, shape (n_params, n_params)
        Weighted covariance of the parameters.
    """
    mean = np.average(points, axis=0, weights=weights)
    cov = np.cov(points, rowvar=False, aweights=weights, ddof=0)
    return mean, np.atleast_2d(cov)


def equal_tailed_interval(samples, param, level):
    """
    Return the equal-tailed credible interval of one parameter.

    Parameters
    ----------
    samples : Samples or getdist.MCSamples
        Posterior samples.
    param : str
        Name of the parameter.
    level : float
        Posterior weight inside the interval, strictly between 0 and 1
        (e.g. 0.68 or 0.95).

    Returns
    -------
    lower, upper : float
        Lower and upper bounds of the interval.

    Raises
    ------
    ValueError
        If `level` is not strictly between 0 and 1, `param` is not a name in
        `samples`, `samples` is invalid, or no row with non-zero weight is left.

    Warns
    -----
    UserWarning
        If rows are dropped, or if the `chi2` of an `MCSamples` has finite negative
        values and is not used as the chi-squared statistic.

    Examples
    --------
    >>> lower, upper = equal_tailed_interval(samples, "S8", 0.68)
    """
    if not (isinstance(level, numbers.Real) and 0 < level < 1):
        raise ValueError(
            f"`level` must be a number strictly between 0 and 1 (e.g. 0.68); "
            f"got {level!r}."
        )

    if not isinstance(param, str):
        raise ValueError(f"`param` must be one str name (e.g. 'S8'); got {param!r}.")

    points, weights, _ = as_arrays(samples, [param], params_argument_name="param")

    tail = (1 - level) / 2
    lower, upper = _weighted_quantiles(points[:, 0], weights, [tail, 1 - tail])
    return lower, upper


def _as_samples(samples, samples_argument_name):
    """
    Return `samples` as a `Samples`, and the number of finite negative `chi2`
    entries if `samples` is an `MCSamples` (0 otherwise).
    """
    if isinstance(samples, MCSamples):
        try:
            return _samples_from_mcsamples(samples)
        except ValueError as error:
            raise ValueError(
                f"`{samples_argument_name}` cannot be read as `Samples`: {error}"
            ) from error

    if not isinstance(samples, Samples):
        raise ValueError(
            f"`{samples_argument_name}` must be a `Samples` or `getdist.MCSamples`; "
            f"got {type(samples).__name__}."
        )
    return samples, 0


def _columns(samples, params, params_argument_name, samples_argument_name):
    """
    Return the columns of `points` named in `params` as floats. If `params` is
    `None`, return an array with no columns. Raise `ValueError` if `params` is
    invalid.
    """
    if params is None:
        return np.empty((np.shape(samples.points)[0], 0))

    names = list(samples.names)
    _check_names(params, params_argument_name, names, samples_argument_name)

    if len(params) == 0:
        raise ValueError(f"`{params_argument_name}` must not be empty; got {params!r}.")

    return np.asarray(samples.points, dtype=float)[
        :, [names.index(name) for name in params]
    ]


def _check_names(values, argument, allowed=None, allowed_owner=None):
    """
    Raise `ValueError` unless `values` is a list or tuple of unique `str` in `allowed`.
    """
    if not isinstance(values, (list, tuple)) or not all(
        isinstance(name, str) for name in values
    ):
        raise ValueError(
            f"`{argument}` must be a list or tuple of str names (e.g. ['S8']); "
            f"got {values!r}."
        )

    repeated = [name for name, count in Counter(values).items() if count > 1]
    if repeated:
        raise ValueError(f"`{argument}` must be unique; repeated names: {repeated}.")

    if allowed is not None:
        missing = [name for name in values if name not in allowed]
        if missing:
            raise ValueError(
                f"`{argument}` contains names that `{allowed_owner}` does not "
                f"have: {missing}; `{allowed_owner}` has {list(allowed)}."
            )


def _count_negative(values):
    """Return the number of finite negative entries of `values`."""
    values = np.asarray(values, dtype=float)
    return np.count_nonzero(np.isfinite(values) & (values < 0))


def _check_weights(weights):
    """Raise `ValueError` unless `weights` are finite, >= 0 and not all zero."""
    weights = np.asarray(weights, dtype=float)

    _check_finite(weights, "`weights`")

    n_negative = _count_negative(weights)
    if n_negative:
        raise ValueError(f"`weights` must be >= 0; got {n_negative} negative values.")

    if not np.any(weights > 0):
        raise ValueError("`weights` are all zero; the total must be > 0.")


def _check_log_weights(log_weights):
    """Raise `ValueError` unless `log_weights` are finite or -inf and not all -inf."""
    log_weights = np.asarray(log_weights, dtype=float)

    n_bad = np.count_nonzero(np.isnan(log_weights) | (log_weights == np.inf))
    if n_bad:
        raise ValueError(
            f"`log_weights` must be finite or -inf; got {n_bad} NaN or +inf values."
        )

    if np.all(log_weights == -np.inf):
        raise ValueError("`log_weights` are all -inf; the total weight must be > 0.")


def _samples_from_mcsamples(mcsamples):
    """
    Convert an `MCSamples` to a `Samples`, and count its finite negative `chi2`
    entries.
    """
    names = mcsamples.paramNames.list()
    derived_names = [
        param.name for param in mcsamples.paramNames.names if param.isDerived
    ]

    chi_squared_statistic, n_negative_chi2 = None, 0
    if "chi2" in names:
        if "chi2" not in derived_names:
            derived_names.append("chi2")
        chi_squared_statistic, n_negative_chi2 = _mcsamples_chi2(
            mcsamples.samples[:, names.index("chi2")]
        )

    samples = Samples(
        mcsamples.samples,
        names,
        weights=mcsamples.weights,
        chi_squared_statistic=chi_squared_statistic,
        derived_names=derived_names,
    )
    return samples, n_negative_chi2


def _mcsamples_chi2(chi2_column):
    """
    Return the `chi2` column and its number of finite negative entries. If there are
    any, return `None` for the column.
    """
    n_negative = _count_negative(chi2_column)
    if n_negative:
        return None, n_negative
    return chi2_column, 0


def _unnormalised_weights(samples):
    """Return the weights of a `Samples`, not normalised: ones if none are given."""
    if samples.log_weights is not None:
        log_weights = np.asarray(samples.log_weights, dtype=float)
        return np.exp(log_weights - log_weights.max())

    if samples.weights is not None:
        return np.asarray(samples.weights, dtype=float)

    return np.ones(len(samples.points))


def _finite_rows(points, chi_squared_statistic):
    """
    Return a mask of rows with finite `points` and, if given, `chi_squared_statistic`.
    """
    kept = np.isfinite(points).all(axis=1)
    if chi_squared_statistic is not None:
        kept &= np.isfinite(chi_squared_statistic)
    return kept


def _drop_non_finite_rows(weights, kept, cause, samples_argument_name):
    """
    Return the kept rows' `weights`, normalised, and a message on any dropped rows.
    Raise `ValueError` if no kept row has non-zero weight.
    """
    kept_weights = weights[kept]
    if not np.any(kept_weights > 0):
        raise ValueError(
            f"Every row of `{samples_argument_name}` with non-zero weight has "
            f"{cause}; no rows left after dropping them."
        )

    n_rows = len(weights)
    n_dropped = n_rows - np.count_nonzero(kept)
    dropped_message = None
    if n_dropped:
        dropped_message = (
            f"Dropped {n_dropped} of {n_rows} rows "
            f"({100 * n_dropped / n_rows:.3g}%) of `{samples_argument_name}`, "
            f"carrying {100 * weights[~kept].sum() / weights.sum():.3g}% of the "
            f"posterior weight, with {cause}."
        )

    return kept_weights / kept_weights.sum(), dropped_message


def _weighted_quantiles(x, weights, q):
    """Return quantiles `q` of `x`; `weights` must already sum to one."""
    order = np.argsort(x)
    x, weights = x[order], weights[order]
    return np.interp(q, np.cumsum(weights) - 0.5 * weights, x)
