"""Hold posterior samples."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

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
