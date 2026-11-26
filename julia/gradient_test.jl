# Gradient check: hand-derived gradient vs finite differences
# ------------------------------------------------------------
# Model: Student-t regression  y_i = x_i'β + σ ε_i,  ε_i ~ t_ν  (ν fixed),
# parameterised as θ = (β, log σ) so that θ is unconstrained.
#
# Seeded bug: the gradient with respect to σ is returned instead of the
# gradient with respect to log σ, i.e. the chain-rule factor dσ/d(log σ) = σ
# is forgotten. Classic error whenever you reparametrise.
#
# Run:  julia --project=. gradient_test.jl
# Needs: ] add Distributions SpecialFunctions FiniteDifferences

using Distributions, SpecialFunctions, FiniteDifferences, LinearAlgebra, Random, Test

# --- log-likelihood (the function being differentiated) -----------------------
function loglik(θ, y, X, ν)
    β, logσ = θ[1:end-1], θ[end]
    r = (y .- X * β) ./ exp(logσ)
    n = length(y)
    return n * (loggamma((ν + 1) / 2) - loggamma(ν / 2) - 0.5 * log(ν * π) - logσ) -
           (ν + 1) / 2 * sum(log1p.(r .^ 2 ./ ν))
end

# --- hand-derived gradient ----------------------------------------------------
#   d/dβ     = Σ (ν+1) r_i x_i / ((ν + r_i²) σ)
#   d/dlogσ  = Σ [ -1 + (ν+1) r_i² / (ν + r_i²) ]
function grad_loglik(θ, y, X, ν; bug::Bool = false)
    β, σ = θ[1:end-1], exp(θ[end])
    r = (y .- X * β) ./ σ
    gβ = X' * ((ν + 1) .* r ./ (ν .+ r .^ 2)) ./ σ
    glogσ = sum(-1 .+ (ν + 1) .* r .^ 2 ./ (ν .+ r .^ 2))
    if bug glogσ /= σ end              # derivative wrt σ, not log σ
    return [gβ; glogσ]
end

# --- finite differences (FiniteDifferences.jl) --------------------------------
# central_fdm(5, 1): 5-point central stencil for a 1st derivative. The package
# picks the step size itself, balancing truncation against roundoff error.
# `grad` returns a tuple (one entry per argument), hence the [1].
fd_grad(f, θ) = grad(central_fdm(5, 1), f, θ)[1]

relerr(a, b) = norm(a - b) / max(1, norm(b))

# --- simulated data -----------------------------------------------------------
rng = Xoshiro(2026)
n, p, ν = 200, 3, 5.0
X = [ones(n) randn(rng, n, p - 1)]
y = X * [1.0, -0.5, 0.3] .+ 1.7 .* rand(rng, TDist(ν), n)

const TOL = 1e-6

@testset "Student-t regression gradient" begin
    θ = 0.5 .* randn(rng, p + 1)         # a GENERIC point: log σ ≠ 0

    # 0. Is loglik itself right? Compare with an independent implementation.
    #    (Otherwise gradient and finite differences could agree on the wrong function.)
    ref = sum(logpdf.(TDist(ν), (y .- X * θ[1:end-1]) ./ exp(θ[end]))) - n * θ[end]
    @test loglik(θ, y, X, ν) ≈ ref

    f = θ -> loglik(θ, y, X, ν)
    gfd = fd_grad(f, θ)

    # 1. Correct gradient passes.
    @test relerr(grad_loglik(θ, y, X, ν), gfd) < TOL

    # 2. Buggy gradient is caught (meta-test: the check has power).
    @test relerr(grad_loglik(θ, y, X, ν; bug = true), gfd) > TOL

    # 3. A blind spot: at σ = 1 (log σ = 0) the missing factor σ equals 1,
    #    so the bug is invisible. Never test only at "nice" parameter values.
    θ0 = [θ[1:end-1]; 0.0]
    @test relerr(grad_loglik(θ0, y, X, ν; bug = true), fd_grad(f, θ0)) < TOL
end
