"""Helpers for reading cloerun output."""

from pathlib import Path

import numpy as np
import yaml

from .samples import Samples

_RESERVED_COLUMNS = ("logweight", "loglikelihood")


def samples_from_cloerun(path):
    """
    Load a finished cloerun run as `Samples`.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the run's `<name>.npz`; the run's `<name>.config.yaml` must be
        in the same folder.

    Returns
    -------
    Samples
        The run's parameters, log-weights, chi-squared statistic (see Notes) and
        derived names (the config's `derived_outputs`).

    Raises
    ------
    ValueError
        If the run's arrays, columns or config are malformed, or its samples are
        invalid.
    FileNotFoundError
        If `path` or `<name>.config.yaml` does not exist.
    yaml.YAMLError
        If `<name>.config.yaml` is not valid YAML.

    Notes
    -----
    The chi-squared statistic is `-2 * loglikelihood`, valid only for a Gaussian
    likelihood without analytic marginalisation or the Hartlap factor.

    Examples
    --------
    >>> samples = samples_from_cloerun("outputs/WL_full/WL_full.npz")
    """
    path = Path(path)

    with np.load(path) as run:
        missing = [key for key in ("samples", "columns") if key not in run.files]
        if missing:
            raise ValueError(
                f"`path` {str(path)!r} is missing the arrays {missing}; a cloerun .npz "
                f"holds 'samples' and 'columns'; got arrays {run.files}."
            )
        table, columns = run["samples"], run["columns"].tolist()

    shape = np.shape(table)
    if len(shape) != 2 or shape[1] != len(columns):
        raise ValueError(
            f"`path` {str(path)!r} must hold a 2D 'samples' array with one column per "
            f"entry of 'columns'; got 'samples' of shape {shape} and "
            f"{len(columns)} columns."
        )

    missing = [name for name in _RESERVED_COLUMNS if name not in columns]
    if missing:
        raise ValueError(
            f"`path` {str(path)!r} is missing the columns {missing}; a cloerun run has "
            f"'logweight' and 'loglikelihood' columns; got columns {columns}."
        )

    config_path = path.with_suffix(".config.yaml")
    with open(config_path) as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(
            f"{str(config_path)!r} must hold a mapping of config keys (e.g. "
            f"derived_outputs: [S8]); got {type(config).__name__}."
        )
    derived_names = config.get("derived_outputs", ())

    names = [name for name in columns if name not in _RESERVED_COLUMNS]
    return Samples(
        table[:, [columns.index(name) for name in names]],
        names,
        log_weights=table[:, columns.index("logweight")],
        chi_squared_statistic=-2 * table[:, columns.index("loglikelihood")],
        derived_names=derived_names,
    )
