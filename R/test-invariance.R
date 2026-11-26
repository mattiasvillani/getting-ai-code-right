# One-step invariance test for an MCMC kernel (R / testthat version)
# ------------------------------------------------------------
# Idea: if theta ~ pi exactly and K is a valid pi-invariant kernel, then
# theta' ~ K(theta, .) is again exactly distributed as pi. Draw N *independent* exact
# samples from pi, apply ONE kernel step to each, and test that the outputs
# still follow pi. No burn-in, no autocorrelation, no ESS: the outputs are iid,
# so an ordinary KS test applies.
#
# Kernel: random-walk Metropolis on the log scale for a positive target,
#   theta' = theta * exp(sigma * z),  z ~ N(0,1).
# This proposal is NOT symmetric in theta, so the acceptance ratio needs the
# proposal ratio q(theta | theta') / q(theta' | theta) = theta'/theta. The seeded bug is forgetting it.
#
# Run:  Rscript -e 'testthat::test_file("test-invariance.R")'
# Needs: install.packages(c("testthat", "withr"))

library(testthat)

# Vectorised: one MH step applied to every element of theta.
mh_step <- function(theta, logp, sigma, proposal_ratio = TRUE) {
  theta_p <- theta * exp(sigma * rnorm(length(theta)))
  log_alpha <- logp(theta_p) - logp(theta)
  if (proposal_ratio) log_alpha <- log_alpha + log(theta_p) - log(theta)  # <- the line the bug omits
  ifelse(log(runif(length(theta))) < log_alpha, theta_p, theta)
}

# Draw N iid exact samples from the target, apply one kernel step to each,
# return the KS p-value for "outputs ~ target".
invariance_pvalue <- function(rtarget, ptarget, kernel, N = 1e5) {
  theta0 <- rtarget(N)
  theta1 <- kernel(theta0)
  ks.test(theta1, ptarget)$p.value
}

shape   <- 3
sigma   <- 1.0
logp    <- function(theta) dgamma(theta, shape = shape, log = TRUE)
rtarget <- function(n) rgamma(n, shape = shape)
ptarget <- function(q) pgamma(q, shape = shape)
alpha_fail <- 1e-6   # chosen false-alarm rate per test

test_that("One-step invariance of log-scale random-walk Metropolis", {
  withr::local_seed(2026)

  # Correct kernel: should pass (fails with probability ~ alpha_fail)
  good <- function(theta) mh_step(theta, logp, sigma, proposal_ratio = TRUE)
  expect_gt(invariance_pvalue(rtarget, ptarget, good), alpha_fail)

  # Buggy kernel (proposal ratio forgotten): the test must catch it.
  # Meta-test showing the test has power; the buggy chain targets Gamma(2,1).
  bad <- function(theta) mh_step(theta, logp, sigma, proposal_ratio = FALSE)
  expect_lt(invariance_pvalue(rtarget, ptarget, bad), alpha_fail)
})
