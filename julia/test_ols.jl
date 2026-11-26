# A first unit test in Julia with the Test standard library
# ------------------------------------------------------------
# Run:  julia test_ols.jl     (Test and LinearAlgebra ship with Julia)

using Test, LinearAlgebra, Random

# --- the function under test (normally lives in its own file) -----------------
ols(X, y) = (X'X) \ (X'y)

# --- the tests ----------------------------------------------------------------
@testset "ols" begin
    @testset "recovers the exact coefficients when there is no noise" begin
        X = [ones(4) [1, 2, 4, 7]]
        y = X * [2, -1]
        @test ols(X, y) ≈ [2, -1]
    end

    @testset "agrees with a QR least-squares fit" begin
        rng = Xoshiro(1)
        X = [ones(50) randn(rng, 50)]
        y = randn(rng, 50)
        @test ols(X, y) ≈ qr(X) \ y
    end

    @testset "fails loudly on a singular design" begin
        X = [ones(5) 1:5 2 .* (1:5)]          # third column = 2 x second column
        @test_throws SingularException ols(X, randn(5))
    end
end
