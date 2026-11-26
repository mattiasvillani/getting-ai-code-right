# One-step invariance test for an MCMC kernel
# ------------------------------------------------------------
# Idea: if θ ~ π exactly and K is a valid π-invariant kernel, then θ' ~ K(θ, ·)
# is again exactly distributed as π. Draw N *independent* exact samples from π,
# apply ONE kernel step to each, and test that the outputs still follow π.
# No burn-in, no autocorrelation, no ESS: the outputs are iid, so an ordinary
# KS test applies.
#
# Kernel: random-walk Metropolis on the log scale for a positive target,
#   θ' = θ * exp(σ z),  z ~ N(0,1).
# This proposal is NOT symmetric in θ, so the acceptance ratio needs the
# correction q(θ|θ')/q(θ'|θ) = θ'/θ. The seeded bug is forgetting it.
#
# Run:  julia --project=. invariance_test.jl
# Needs: ] add Distributions HypothesisTests

using Distributions, HypothesisTests, Random, Test

function mh_step(rng, θ, logp, σ; proposal_ratio::Bool = true)
    θp = θ * exp(σ * randn(rng))
    logα = logp(θp) - logp(θ)
    if proposal_ratio logα += log(θp) - log(θ) end   # <- the line the bug omits
    return log(rand(rng)) < logα ? θp : θ
end

"""
    invariance_pvalue(rng, target, kernel; N)

Draw `N` iid exact samples from `target`, apply one `kernel(rng, θ)` step to
each, and return the KS p-value for "outputs ~ target".
"""
function invariance_pvalue(rng, target, kernel; N = 100_000)
    θ0 = rand(rng, target, N)
    θ1 = [kernel(rng, θ) for θ in θ0]
    return pvalue(ApproximateOneSampleKSTest(θ1, target))
end

const TARGET = Gamma(3, 1)
const LOGP   = θ -> logpdf(TARGET, θ)
const σ      = 1.0
const α_FAIL = 1e-6   # chosen false-alarm rate per test (see discussion)

@testset "One-step invariance of log-scale random-walk Metropolis" begin
    rng = Xoshiro(2026)

    # Correct kernel: should pass (fails with probability ~ α_FAIL)
    good = (rng, θ) -> mh_step(rng, θ, LOGP, σ; proposal_ratio = true)
    @test invariance_pvalue(rng, TARGET, good) > α_FAIL

    # Buggy kernel (proposal ratio forgotten): the test must catch it.
    # This meta-test shows the test has power; it targets Gamma(2,1), not Gamma(3,1).
    bad = (rng, θ) -> mh_step(rng, θ, LOGP, σ; proposal_ratio = false)
    @test invariance_pvalue(rng, TARGET, bad) < α_FAIL
end
