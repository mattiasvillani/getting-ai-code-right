# A first unit test in Python with pytest
# ------------------------------------------------------------
# Run:  pytest test_ols.py
# Needs: pip install -r requirements.txt

import numpy as np
import pytest


# --- the function under test (normally lives in its own module) ---------------
def ols(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)


# --- the tests ----------------------------------------------------------------
def test_exact_coefficients_without_noise():
    X = np.column_stack([np.ones(4), [1, 2, 4, 7]])
    y = X @ np.array([2, -1])
    np.testing.assert_allclose(ols(X, y), [2, -1])


def test_agrees_with_lstsq():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(50), rng.standard_normal(50)])
    y = rng.standard_normal(50)
    np.testing.assert_allclose(ols(X, y), np.linalg.lstsq(X, y)[0])


def test_singular_design_fails_loudly():
    X = np.column_stack([np.ones(5), np.arange(1, 6), 2 * np.arange(1, 6)])  # collinear
    with pytest.raises(np.linalg.LinAlgError):
        ols(X, np.ones(5))
