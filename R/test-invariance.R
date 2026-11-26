# One-step invariance test for an MCMC kernel (R / testthat version)
# ------------------------------------------------------------
# Idea: if x ~ pi exactly and K is a valid pi-invariant kernel, then
# x' ~ K(x, .) is again exactly distributed as pi. Draw N *independent* exact
# samples from pi, apply ONE kernel step to each, and test that the outputs
# still follow pi. No burn-in, no autocorrelation, no ESS: the outputs are iid,
# so an ordinary KS test applies.
#
# Kernel: random-walk Metropolis on the log scale for a positive target,
#   x' = x * exp(sigma * z),  z ~ N(0,1).
# This proposal is NOT symmetric in x, so the acceptance ratio needs the
# proposal ratio q(x | x') / q(x' | x) = x'/x. The seeded bug is forgetting it.
#
# Run:  Rscript -e 'testthat::test_file("test-invariance.R")'
# Needs: install.packages(c("testthat", "withr"))

library(testthat)

# Vectorised: one MH step applied to every element of x.
mh_step <- function(x, logp, sigma, proposal_ratio = TRUE) {
  xp <- x * exp(sigma * rnorm(length(x)))
  log_alpha <- logp(xp) - logp(x)
  if (proposal_ratio) log_alpha <- log_alpha + log(xp) - log(x)  # <- the line the bug omits
  ifelse(log(runif(length(x))) < log_alpha, xp, x)
}

# Draw N iid exact samples from the target, apply one kernel step to each,
# return the KS p-value for "outputs ~ target".
invariance_pvalue <- function(rtarget, ptarget, kernel, N = 1e5) {
  x0 <- rtarget(N)
  x1 <- kernel(x0)
  ks.test(x1, ptarget)$p.value
}

shape   <- 3
sigma   <- 1.0
logp    <- function(x) dgamma(x, shape = shape, log = TRUE)
rtarget <- function(n) rgamma(n, shape = shape)
ptarget <- function(q) pgamma(q, shape = shape)
alpha_fail <- 1e-6   # chosen false-alarm rate per test

test_that("One-step invariance of log-scale random-walk Metropolis", {
  withr::local_seed(2026)

  # Correct kernel: should pass (fails with probability ~ alpha_fail)
  good <- function(x) mh_step(x, logp, sigma, proposal_ratio = TRUE)
  expect_gt(invariance_pvalue(rtarget, ptarget, good), alpha_fail)

  # Buggy kernel (proposal ratio forgotten): the test must catch it.
  # Meta-test showing the test has power; the buggy chain targets Gamma(2,1).
  bad <- function(x) mh_step(x, logp, sigma, proposal_ratio = FALSE)
  expect_lt(invariance_pvalue(rtarget, ptarget, bad), alpha_fail)
})
