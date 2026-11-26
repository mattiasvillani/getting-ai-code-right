# AI wrote it. It runs! Is it right?

*Testing and understanding AI-written code in statistical research.*
Slides and runnable examples for a talk at the Department of Statistics, Stockholm University, November 2026.

[![tests](https://github.com/mattiasvillani/getting-ai-code-right/actions/workflows/tests.yml/badge.svg)](https://github.com/mattiasvillani/getting-ai-code-right/actions/workflows/tests.yml)

**Slides:** <https://mattiasvillani.com/getting-ai-code-right/>

## Contents

| Path | What |
|---|---|
| `trust-ai-code.qmd` | the slides (Quarto revealjs); `styles.css` has the extra styling |
| `R/` | testthat examples: a first unit test (`test-ols.R`), gradient vs finite differences, one-step invariance test of an MCMC kernel |
| `julia/` | the same examples in Julia (`Test` standard library) |
| `python/` | the same examples in Python (pytest) |
| `.github/workflows/` | `tests.yml` runs all tests in all three languages on every push; `slides.yml` renders the slides and publishes them to GitHub Pages |

Each example plants a bug on purpose and shows that the test catches it, and that the correct code passes.

## Running the tests

```bash
# R
Rscript -e 'install.packages(c("testthat", "numDeriv", "withr"))'
Rscript -e 'testthat::test_dir("R")'

# Julia
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
for f in julia/*test*.jl; do julia --project=julia "$f"; done

# Python
pip install -r python/requirements.txt
pytest python
```

## Rendering the slides

```bash
quarto render trust-ai-code.qmd    # or: quarto preview trust-ai-code.qmd
```
