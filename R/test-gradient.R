# Gradient check: hand-derived gradient vs finite differences (R / testthat)
# ------------------------------------------------------------
# Model: Student-t regression  y_i = x_i'beta + sigma * eps_i,  eps_i ~ t_nu
# (nu fixed), parameterised as theta = (beta, log sigma) so theta is unconstrained.
#
# Seeded bug: the gradient with respect to sigma is returned instead of the
# gradient with respect to log sigma, i.e. the chain-rule factor
# d sigma / d(log sigma) = sigma is forgotten. Classic error whenever you
# reparametrise.
#
# Run:  Rscript -e 'testthat::test_file("test-gradient.R")'
# Needs: install.packages(c("testthat", "numDeriv", "withr"))

library(testthat)
library(numDeriv)

# --- log-likelihood (the function being differentiated) -----------------------
loglik <- function(theta, y, X, nu) {
  p <- ncol(X)
  beta <- theta[1:p]; logsig <- theta[p + 1]
  r <- as.numeric(y - X %*% beta) / exp(logsig)
  n <- length(y)
  n * (lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 * log(nu * pi) - logsig) -
    (nu + 1) / 2 * sum(log1p(r^2 / nu))
}

# --- hand-derived gradient ----------------------------------------------------
#   d/dbeta    = sum (nu+1) r_i x_i / ((nu + r_i^2) sigma)
#   d/dlogsig  = sum [ -1 + (nu+1) r_i^2 / (nu + r_i^2) ]
grad_loglik <- function(theta, y, X, nu, bug = FALSE) {
  p <- ncol(X)
  beta <- theta[1:p]; sigma <- exp(theta[p + 1])
  r <- as.numeric(y - X %*% beta) / sigma
  g_beta <- as.numeric(t(X) %*% ((nu + 1) * r / (nu + r^2))) / sigma
  g_logsig <- sum(-1 + (nu + 1) * r^2 / (nu + r^2))
  if (bug) g_logsig <- g_logsig / sigma   # derivative wrt sigma, not log sigma
  c(g_beta, g_logsig)
}

# --- finite differences (numDeriv: Richardson extrapolation) ------------------
fd_grad <- function(f, theta) numDeriv::grad(f, theta)

relerr <- function(a, b) sqrt(sum((a - b)^2)) / max(1, sqrt(sum(b^2)))

# --- simulated data -----------------------------------------------------------
set.seed(2026)
n <- 200; p <- 3; nu <- 5
X <- cbind(1, matrix(rnorm(n * (p - 1)), n, p - 1))
y <- as.numeric(X %*% c(1, -0.5, 0.3)) + 1.7 * rt(n, df = nu)

tol <- 1e-6

test_that("Student-t regression gradient", {
  theta <- 0.5 * rnorm(p + 1)            # a GENERIC point: log sigma != 0

  # 0. Is loglik itself right? Compare with an independent implementation.
  #    (Otherwise gradient and finite differences could agree on the wrong function.)
  r   <- as.numeric(y - X %*% theta[1:p]) / exp(theta[p + 1])
  ref <- sum(dt(r, df = nu, log = TRUE)) - n * theta[p + 1]
  expect_equal(loglik(theta, y, X, nu), ref)

  f   <- function(th) loglik(th, y, X, nu)
  gfd <- fd_grad(f, theta)

  # 1. Correct gradient passes.
  expect_lt(relerr(grad_loglik(theta, y, X, nu), gfd), tol)

  # 2. Buggy gradient is caught (meta-test: the check has power).
  expect_gt(relerr(grad_loglik(theta, y, X, nu, bug = TRUE), gfd), tol)

  # 3. A blind spot: at sigma = 1 (log sigma = 0) the missing factor sigma equals 1,
  #    so the bug is invisible. Never test only at "nice" parameter values.
  theta0 <- c(theta[1:p], 0)
  expect_lt(relerr(grad_loglik(theta0, y, X, nu, bug = TRUE), fd_grad(f, theta0)), tol)
})
