"""Check a covariance matrix, and use its Cholesky factor for computation."""

import numpy as np
from scipy.linalg import cho_solve, solve_triangular

from .checks import _check_finite

_SYMMETRY_TOLERANCE = 1e-10
_EIGENVALUE_TOLERANCE = 1e6 * np.finfo(float).eps


def cholesky(cov, label="`cov`"):
    """
    Return the lower Cholesky factor of a covariance after checking it.

    Parameters
    ----------
    cov : array-like, shape (n, n)
        Covariance matrix.
    label : str, optional
        Name of the matrix used in error messages.

    Returns
    -------
    L : ndarray, shape (n, n)
        Lower-triangular factor, with `cov = L @ L.T`.

    Raises
    ------
    ValueError
        If `cov` is not a finite, symmetric, non-empty square matrix.
    np.linalg.LinAlgError
        If `cov` is not positive definite, or its correlation matrix has an
        eigenvalue very close to zero.

    Examples
    --------
    >>> L = cholesky(np.array([[4.0, 2.0], [2.0, 3.0]]))
    """
    cov = np.asarray(cov, dtype=float)

    if cov.size == 0:
        raise ValueError(f"{label} must not be empty; got shape {cov.shape}.")
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"{label} must be a square matrix; got shape {cov.shape}.")

    _check_finite(cov, label)

    asymmetry = np.max(np.abs(cov - cov.T))
    largest_entry = np.max(np.abs(cov))
    if asymmetry > _SYMMETRY_TOLERANCE * largest_entry:
        raise ValueError(
            f"{label} must be symmetric to within {_SYMMETRY_TOLERANCE:g} of its "
            f"largest absolute entry, {largest_entry:.3g}; it differs from its "
            f"transpose by up to {asymmetry:.3g}."
        )

    diagonal = np.diag(cov)
    n_not_positive = np.count_nonzero(diagonal <= 0)
    if n_not_positive:
        raise np.linalg.LinAlgError(
            f"{label} must be positive definite; {n_not_positive} of its "
            f"{cov.shape[0]} diagonal entries are <= 0."
        )

    scale = np.sqrt(diagonal)
    eigenvalues = np.linalg.eigvalsh(cov / np.outer(scale, scale))
    threshold = _EIGENVALUE_TOLERANCE * eigenvalues[-1]
    if eigenvalues[0] <= threshold:
        raise np.linalg.LinAlgError(
            f"{label} must be positive definite; the smallest eigenvalue of its "
            f"correlation matrix is {eigenvalues[0]:.3g}, but must be above "
            f"{threshold:.3g}."
        )

    return np.linalg.cholesky(cov)


def squared_mahalanobis_distance(L, x):
    """
    Return `x^T C^(-1) x` from the Cholesky factor `L` of `C`.

    Parameters
    ----------
    L : ndarray, shape (n, n)
        Lower Cholesky factor of `C`, as returned by `cholesky`.
    x : array-like, shape (n,)
        Vector.

    Returns
    -------
    float
        Squared Mahalanobis distance of `x`.
    """
    whitened = solve_triangular(L, x, lower=True)
    return whitened @ whitened


def cholesky_solve(L, b):
    """
    Return `C^(-1) b` from the Cholesky factor `L` of `C`.

    Parameters
    ----------
    L : ndarray, shape (n, n)
        Lower Cholesky factor of `C`, as returned by `cholesky`.
    b : array-like, shape (n,) or (n, k)
        Vector or matrix.

    Returns
    -------
    ndarray, shape of b
        Solution of `C @ result = b`.
    """
    return cho_solve((L, True), b)


def log_determinant_from_cholesky(L):
    """
    Return `ln det C` from the Cholesky factor `L` of `C`.

    Parameters
    ----------
    L : ndarray, shape (n, n)
        Lower Cholesky factor of `C`, as returned by `cholesky`.

    Returns
    -------
    float
        Natural logarithm of the determinant of `C`.
    """
    return 2 * np.sum(np.log(np.diag(L)))
