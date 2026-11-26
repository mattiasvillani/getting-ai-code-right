# One-step invariance test for an MCMC kernel (Python / pytest)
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
# Run:  pytest test_invariance.py
# Needs: pip install -r requirements.txt

import numpy as np
from scipy import stats


def mh_step(rng, theta, logp, sigma, proposal_ratio=True):
    theta_p = theta * np.exp(sigma * rng.standard_normal())  # random walk on log theta
    log_alpha = logp(theta_p) - logp(theta)
    if proposal_ratio:
        log_alpha += np.log(theta_p) - np.log(theta)  # <- the line the bug omits
    return theta_p if np.log(rng.uniform()) < log_alpha else theta


def invariance_pvalue(rng, target, kernel, N=100_000):
    """Draw N iid exact samples from `target`, apply one `kernel(rng, theta)` step
    to each, and return the KS p-value for "outputs ~ target"."""
    theta0 = target.rvs(size=N, random_state=rng)
    theta1 = np.array([kernel(rng, theta) for theta in theta0])
    return stats.kstest(theta1, target.cdf).pvalue


TARGET = stats.gamma(a=3)
LOGP = TARGET.logpdf
SIGMA = 1.0
ALPHA_FAIL = 1e-6  # chosen false-alarm rate per test


def test_correct_kernel_passes():
    # Correct kernel: should pass (fails with probability ~ ALPHA_FAIL)
    rng = np.random.default_rng(2026)
    good = lambda rng, theta: mh_step(rng, theta, LOGP, SIGMA, proposal_ratio=True)
    assert invariance_pvalue(rng, TARGET, good) > ALPHA_FAIL


def test_missing_proposal_ratio_is_caught():
    # Buggy kernel (proposal ratio forgotten): the test must catch it.
    # Meta-test showing the test has power; the buggy chain targets Gamma(2,1).
    rng = np.random.default_rng(2026)
    bad = lambda rng, theta: mh_step(rng, theta, LOGP, SIGMA, proposal_ratio=False)
    assert invariance_pvalue(rng, TARGET, bad) < ALPHA_FAIL
