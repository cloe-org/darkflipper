"""Tests for `cholesky` and the helpers that take its factor in `utility.linalg`."""

import re

import numpy as np
import pytest
from scipy import stats

import darkflipper as dfp
from darkflipper.utility.linalg import (
    cholesky,
    cholesky_solve,
    log_determinant_from_cholesky,
    squared_mahalanobis_distance,
)

N = 5
LABEL = "The Fisher matrix J^T C^(-1) J"
REJECTED_COVS = [
    (np.ones((2, 3)), ValueError, "must be a square matrix; got shape (2, 3)."),
    (np.ones(3), ValueError, "must be a square matrix; got shape (3,)."),
    ([], ValueError, "must not be empty; got shape (0,)."),
    (np.ones((0, 3)), ValueError, "must not be empty; got shape (0, 3)."),
    (np.ones((0, 0)), ValueError, "must not be empty; got shape (0, 0)."),
    (
        [[1.0, 0.0], [0.0, np.nan]],
        ValueError,
        "must be finite; got 1 NaN or inf values.",
    ),
    # np.linalg.cholesky reads only the lower triangle, so it accepts this matrix.
    (
        [[1.0, -5.0], [0.1, 1.0]],
        ValueError,
        "must be symmetric to within 1e-10 of its largest absolute entry, 5; "
        "it differs from its transpose by up to 5.1.",
    ),
    (
        -np.eye(2),
        np.linalg.LinAlgError,
        "must be positive definite; 2 of its 2 diagonal entries are <= 0.",
    ),
    (
        [[1.0, 2.0], [2.0, 1.0]],
        np.linalg.LinAlgError,
        "must be positive definite; the smallest eigenvalue of its correlation "
        "matrix is -1, but must be above 6.66e-10.",
    ),
]


@pytest.fixture(scope="module")
def ill_conditioned_cov():
    """Correlation matrix with condition number 4e9."""
    eigenvalues = np.logspace(0, -np.log10(4e9), N)
    eigenvalues *= N / eigenvalues.sum()
    cov = stats.random_correlation.rvs(
        eigenvalues, random_state=np.random.default_rng(0)
    )
    return (cov + cov.T) / 2


@pytest.mark.parametrize(("cov", "error", "message"), REJECTED_COVS)
@pytest.mark.parametrize("label_kwargs", [{}, {"label": LABEL}])
def test_cholesky_message_starts_with_label(cov, error, message, label_kwargs):
    label = label_kwargs.get("label", "`cov`")
    with pytest.raises(error, match="^" + re.escape(f"{label} {message}")):
        cholesky(cov, **label_kwargs)


@pytest.mark.parametrize("seed", [2, 4])
def test_cholesky_rejects_rank_deficient_sample_covariance(seed):
    # For these seeds np.linalg.cholesky alone factors the singular covariance.
    x = np.random.default_rng(seed).normal(size=(1000, 3))
    points = np.column_stack([x, x[:, 0] + 0.7 * x[:, 1] - 0.3 * x[:, 2]])
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        cholesky(np.cov(points.T))


def test_cholesky_returns_lower_factor(ill_conditioned_cov):
    L = cholesky(ill_conditioned_cov)
    assert np.array_equal(L, np.tril(L))
    assert L @ L.T == pytest.approx(ill_conditioned_cov, rel=1e-12, abs=1e-14)


def test_cholesky_accepts_ill_conditioned_correlation(ill_conditioned_cov):
    eigenvalues = np.linalg.eigvalsh(ill_conditioned_cov)
    assert eigenvalues[-1] / eigenvalues[0] == pytest.approx(4e9, rel=1e-4)
    cholesky(ill_conditioned_cov)


def test_cholesky_accepts_parameter_of_size_1e_minus_9():
    correlation = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, -0.3], [0.2, -0.3, 1.0]])
    scale = np.array([0.3, 1.0, 2e-9])
    cov = correlation * np.outer(scale, scale)
    L = cholesky(cov)
    assert L @ L.T == pytest.approx(cov, rel=1e-12, abs=1e-30)


def test_cholesky_accepts_1x1():
    assert cholesky([[4.0]]) == pytest.approx(np.array([[2.0]]), rel=1e-15)


def test_squared_mahalanobis_distance_matches_solve(ill_conditioned_cov):
    x = np.random.default_rng(1).normal(size=N)
    expected = x @ np.linalg.solve(ill_conditioned_cov, x)
    result = squared_mahalanobis_distance(cholesky(ill_conditioned_cov), x)
    assert np.ndim(result) == 0
    assert result == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("shape", [(N,), (N, 3)])
def test_cholesky_solve_matches_solve(ill_conditioned_cov, shape):
    b = np.random.default_rng(2).normal(size=shape)
    expected = np.linalg.solve(ill_conditioned_cov, b)
    result = cholesky_solve(cholesky(ill_conditioned_cov), b)
    assert result == pytest.approx(expected, rel=1e-5)


def test_log_determinant_from_cholesky_matches_slogdet(ill_conditioned_cov):
    _, expected = np.linalg.slogdet(ill_conditioned_cov)
    result = log_determinant_from_cholesky(cholesky(ill_conditioned_cov))
    assert np.ndim(result) == 0
    assert result == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    "name",
    [
        "cholesky",
        "cholesky_solve",
        "log_determinant_from_cholesky",
        "squared_mahalanobis_distance",
    ],
)
def test_helpers_not_exported_at_top_level(name):
    assert not hasattr(dfp, name)
