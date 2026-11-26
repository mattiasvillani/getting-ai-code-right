# One-step invariance test for an MCMC kernel
# ------------------------------------------------------------
# Idea: if x ~ π exactly and K is a valid π-invariant kernel, then x' ~ K(x, ·)
# is again exactly distributed as π. Draw N *independent* exact samples from π,
# apply ONE kernel step to each, and test that the outputs still follow π.
# No burn-in, no autocorrelation, no ESS: the outputs are iid, so an ordinary
# KS test applies.
#
# Kernel: random-walk Metropolis on the log scale for a positive target,
#   x' = x * exp(σ z),  z ~ N(0,1).
# This proposal is NOT symmetric in x, so the acceptance ratio needs the
# correction q(x|x')/q(x'|x) = x'/x. The seeded bug is forgetting it.
#
# Run:  julia --project=. invariance_test.jl
# Needs: ] add Distributions HypothesisTests

using Distributions, HypothesisTests, Random, Test

function mh_step(rng, x, logp, σ; proposal_ratio::Bool = true)
    xp = x * exp(σ * randn(rng))
    logα = logp(xp) - logp(x)
    if proposal_ratio logα += log(xp) - log(x) end   # <- the line the bug omits
    return log(rand(rng)) < logα ? xp : x
end

"""
    invariance_pvalue(rng, target, kernel; N)

Draw `N` iid exact samples from `target`, apply one `kernel(rng, x)` step to
each, and return the KS p-value for "outputs ~ target".
"""
function invariance_pvalue(rng, target, kernel; N = 100_000)
    x0 = rand(rng, target, N)
    x1 = [kernel(rng, x) for x in x0]
    return pvalue(ApproximateOneSampleKSTest(x1, target))
end

const TARGET = Gamma(3, 1)
const LOGP   = x -> logpdf(TARGET, x)
const σ      = 1.0
const α_FAIL = 1e-6   # chosen false-alarm rate per test (see discussion)

@testset "One-step invariance of log-scale random-walk Metropolis" begin
    rng = Xoshiro(2026)

    # Correct kernel: should pass (fails with probability ~ α_FAIL)
    good = (rng, x) -> mh_step(rng, x, LOGP, σ; proposal_ratio = true)
    @test invariance_pvalue(rng, TARGET, good) > α_FAIL

    # Buggy kernel (proposal ratio forgotten): the test must catch it.
    # This meta-test shows the test has power; it targets Gamma(2,1), not Gamma(3,1).
    bad = (rng, x) -> mh_step(rng, x, LOGP, σ; proposal_ratio = false)
    @test invariance_pvalue(rng, TARGET, bad) < α_FAIL
end
