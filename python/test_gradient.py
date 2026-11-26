# Gradient check: hand-derived gradient vs finite differences (Python / pytest)
# ------------------------------------------------------------
# Model: Student-t regression  y_i = x_i'beta + sigma * eps_i,  eps_i ~ t_nu
# (nu fixed), parameterised as theta = (beta, log sigma) so theta is unconstrained.
#
# Seeded bug: the gradient with respect to sigma is returned instead of the
# gradient with respect to log sigma, i.e. the chain-rule factor
# d sigma / d(log sigma) = sigma is forgotten. Classic error whenever you
# reparametrise.
#
# Run:  pytest test_gradient.py
# Needs: pip install -r requirements.txt

import numpy as np
import numdifftools
import pytest
from scipy import stats
from scipy.special import gammaln


# --- log-likelihood (the function being differentiated) -----------------------
def loglik(theta, y, X, nu):
    beta, logsig = theta[:-1], theta[-1]
    r = (y - X @ beta) / np.exp(logsig)
    n = len(y)
    return n * (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - logsig) - (
        nu + 1
    ) / 2 * np.sum(np.log1p(r**2 / nu))


# --- hand-derived gradient ----------------------------------------------------
#   d/dbeta    = sum (nu+1) r_i x_i / ((nu + r_i^2) sigma)
#   d/dlogsig  = sum [ -1 + (nu+1) r_i^2 / (nu + r_i^2) ]
def grad_loglik(theta, y, X, nu, bug=False):
    beta, sigma = theta[:-1], np.exp(theta[-1])
    r = (y - X @ beta) / sigma
    g_beta = X.T @ ((nu + 1) * r / (nu + r**2)) / sigma
    g_logsig = np.sum(-1 + (nu + 1) * r**2 / (nu + r**2))
    if bug:
        g_logsig /= sigma  # derivative wrt sigma, not log sigma
    return np.append(g_beta, g_logsig)


# --- finite differences (numdifftools: adaptive step + Richardson extrapolation)
def fd_grad(f, theta):
    return numdifftools.Gradient(f)(theta)


def relerr(a, b):
    return np.linalg.norm(a - b) / max(1.0, np.linalg.norm(b))


TOL = 1e-6


@pytest.fixture(scope="module")
def setup():
    # --- simulated data ---------------------------------------------------------
    rng = np.random.default_rng(2026)
    n, p, nu = 200, 3, 5.0
    X = np.column_stack([np.ones(n), rng.standard_normal((n, p - 1))])
    y = X @ np.array([1.0, -0.5, 0.3]) + 1.7 * rng.standard_t(nu, n)
    theta = 0.5 * rng.standard_normal(p + 1)  # a GENERIC point: log sigma != 0
    f = lambda th: loglik(th, y, X, nu)
    return y, X, nu, theta, f


def test_loglik_matches_reference(setup):
    # 0. Is loglik itself right? Compare with an independent implementation.
    #    (Otherwise gradient and finite differences could agree on the wrong function.)
    y, X, nu, theta, _ = setup
    r = (y - X @ theta[:-1]) / np.exp(theta[-1])
    ref = np.sum(stats.t.logpdf(r, df=nu)) - len(y) * theta[-1]
    assert loglik(theta, y, X, nu) == pytest.approx(ref, rel=1e-12)


def test_correct_gradient_passes(setup):
    # 1. Correct gradient passes.
    y, X, nu, theta, f = setup
    assert relerr(grad_loglik(theta, y, X, nu), fd_grad(f, theta)) < TOL


def test_buggy_gradient_is_caught(setup):
    # 2. Buggy gradient is caught (meta-test: the check has power).
    y, X, nu, theta, f = setup
    assert relerr(grad_loglik(theta, y, X, nu, bug=True), fd_grad(f, theta)) > TOL


def test_blind_spot_at_log_sigma_zero(setup):
    # 3. A blind spot: at sigma = 1 (log sigma = 0) the missing factor sigma equals 1,
    #    so the bug is invisible. Never test only at "nice" parameter values.
    y, X, nu, theta, f = setup
    theta0 = np.append(theta[:-1], 0.0)
    assert relerr(grad_loglik(theta0, y, X, nu, bug=True), fd_grad(f, theta0)) < TOL
