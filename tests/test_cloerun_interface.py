"""Tests for `samples_from_cloerun` in `utility.cloerun_interface`."""

import re

import numpy as np
import pytest
import yaml

from darkflipper.utility.cloerun_interface import samples_from_cloerun

COLUMNS = ["logweight", "loglikelihood", "Omega_m", "sigma8", "S8"]


@pytest.fixture(scope="module")
def table():
    table = np.random.default_rng(0).normal(size=(10, 5))
    table[:, 1] = -np.abs(table[:, 1])
    return table


def write_run(folder, table, columns=COLUMNS, config=None, arrays=None):
    """Write a run in cloerun's layout to `folder` and return its `.npz` path."""
    path = folder / "run.npz"
    if arrays is None:
        arrays = {"samples": table, "columns": np.array(columns)}
    np.savez(path, **arrays)
    if config is None:
        config = {"derived_outputs": ["S8"]}
    path.with_suffix(".config.yaml").write_text(yaml.safe_dump(config))
    return path


def test_samples_from_cloerun_reads_run(tmp_path, table):
    samples = samples_from_cloerun(write_run(tmp_path, table))
    np.testing.assert_array_equal(samples.points, table[:, 2:])
    assert samples.names == ["Omega_m", "sigma8", "S8"]
    np.testing.assert_array_equal(samples.log_weights, table[:, 0])
    np.testing.assert_array_equal(samples.chi_squared_statistic, -2 * table[:, 1])
    assert samples.derived_names == ["S8"]


def test_samples_from_cloerun_picks_columns_by_name(tmp_path, table):
    expected = samples_from_cloerun(write_run(tmp_path, table))
    order = [2, 0, 3, 1, 4]
    samples = samples_from_cloerun(
        write_run(tmp_path, table[:, order], [COLUMNS[i] for i in order])
    )
    for field in ("points", "log_weights", "chi_squared_statistic"):
        np.testing.assert_array_equal(getattr(samples, field), getattr(expected, field))
    assert samples.names == expected.names
    assert samples.derived_names == expected.derived_names


def test_samples_from_cloerun_without_derived_outputs(tmp_path, table):
    samples = samples_from_cloerun(write_run(tmp_path, table, config={"sampler": {}}))
    assert samples.derived_names == ()


@pytest.mark.parametrize("key", ["samples", "columns"])
def test_samples_from_cloerun_rejects_missing_array(tmp_path, table, key):
    arrays = {"samples": table, "columns": np.array(COLUMNS)}
    del arrays[key]
    path = write_run(tmp_path, table, arrays=arrays)
    message = f"`path` {str(path)!r} is missing the arrays ['{key}']"
    with pytest.raises(ValueError, match=re.escape(message)):
        samples_from_cloerun(path)


@pytest.mark.parametrize("column", ["logweight", "loglikelihood"])
def test_samples_from_cloerun_rejects_missing_column(tmp_path, table, column):
    columns = [name if name != column else "x" for name in COLUMNS]
    path = write_run(tmp_path, table, columns)
    message = f"`path` {str(path)!r} is missing the columns ['{column}']"
    with pytest.raises(ValueError, match=re.escape(message)):
        samples_from_cloerun(path)


@pytest.mark.parametrize(
    ("samples", "columns"),
    [
        (np.zeros((10, 5)), COLUMNS[:4]),
        (np.zeros((10, 5)), COLUMNS + ["x"]),
        (np.zeros(5), COLUMNS),
    ],
)
def test_samples_from_cloerun_rejects_malformed_table(tmp_path, samples, columns):
    arrays = {"samples": samples, "columns": np.array(columns)}
    path = write_run(tmp_path, samples, arrays=arrays)
    message = f"`path` {str(path)!r} must hold a 2D 'samples' array"
    with pytest.raises(ValueError, match=re.escape(message)):
        samples_from_cloerun(path)


@pytest.mark.parametrize("config", ["", "- S8\n"])
def test_samples_from_cloerun_rejects_config_not_mapping(tmp_path, table, config):
    path = write_run(tmp_path, table)
    config_path = path.with_suffix(".config.yaml")
    config_path.write_text(config)
    message = f"{str(config_path)!r} must hold a mapping"
    with pytest.raises(ValueError, match=re.escape(message)):
        samples_from_cloerun(path)


def test_samples_from_cloerun_rejects_missing_config(tmp_path, table):
    path = write_run(tmp_path, table)
    config_path = path.with_suffix(".config.yaml")
    config_path.unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(str(config_path))):
        samples_from_cloerun(path)
