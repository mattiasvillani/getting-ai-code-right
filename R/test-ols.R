# A first unit test in R with testthat
# ------------------------------------------------------------
# Run:  Rscript -e 'testthat::test_file("test-ols.R")'
# Needs: install.packages("testthat")

library(testthat)

# --- the function under test (normally lives in its own file, e.g. ols.R) -----
ols <- function(X, y) solve(crossprod(X), crossprod(X, y))

# --- the tests ----------------------------------------------------------------
test_that("ols recovers the exact coefficients when there is no noise", {
  X <- cbind(1, c(1, 2, 4, 7))
  y <- X %*% c(2, -1)
  expect_equal(as.numeric(ols(X, y)), c(2, -1))
})

test_that("ols agrees with lm()", {
  set.seed(1)
  X <- cbind(1, rnorm(50))
  y <- rnorm(50)
  expect_equal(as.numeric(ols(X, y)), unname(coef(lm(y ~ X - 1))))
})

test_that("ols fails loudly on a singular design", {
  X <- cbind(1, 1:5, 2 * (1:5))   # third column = 2 x second column
  expect_error(ols(X, rnorm(5)))
})
