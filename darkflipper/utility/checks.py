"""Check function arguments."""

import numpy as np


def _check_finite(value, label):
    """Raise `ValueError`, naming the `label`, if `value` holds NaN or inf."""
    n_non_finite = np.count_nonzero(~np.isfinite(value))
    if n_non_finite:
        raise ValueError(
            f"{label} must be finite; got {n_non_finite} NaN or inf values."
        )
