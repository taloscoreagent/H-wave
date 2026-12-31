# A noncausal regenerated solution in the optional 32 × 32 Onari check

On macOS arm64, the [optional convergence test](../../tests/test_bond_onari_milestone.py) failed on unmodified [cc11da7b](https://github.com/issp-center-dev/H-wave/commit/cc11da7b11d4a6aab5241a3453954ea9f10b5e57) from both source and an installed wheel. The three regenerated Green arrays were identical element by element across those runs and a wheel combining PRs #507–516. This concerns a separate single-band reduced FLEX fixture. It does not use the two-molecule benchmark inputs.

For V = 0 and 0.8 both arms reproduce their stored references within 3 × 10⁻¹³ relative. For V = 1.2, the iteration reaches its residual criterion after 97 iterations, but FLEX warns that the self-energy is noncausal. The fixture generator checks convergence and writes the file. The resulting bond eigenvalue is 0.3494920069 versus 0.3358209039 expected, a 4.07% difference. The scalar baseline also differs (0.1567040589 versus 0.1566314688).

For this scalar model the chemical potential and dispersion are real. Dyson's equation therefore gives Im Σ = ω − Im(1/G) on positive Matsubara frequencies. The [diagnostic](check.py) evaluates this directly on the saved, symmetrized Green functions. The maximum is +1.7442 at V = 1.2, consistent with the FLEX warning. See [all three rows](results.csv). A positive value violates the self-energy causality condition. The new numbers should **not** replace the test references. The cause of the different converged branch remains open.

## Repeat

Run at the repository root with the test dependencies installed. The first command block regenerates the inputs in a new directory. The optional test should fail on an affected environment. Run the diagnostic separately after that failure.

```sh
export PYTHONPATH="$PWD/src" HWAVE_RUN_SLOW_FIXTURES=1
export HWAVE_ONARI_L32_DIR="$(mktemp -d)"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_bond_onari_milestone.py -k grid_convergence_16_to_32
```

```sh
python benchmarks/onari_grid_check/check.py
```

Tested with Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1. Other platforms, solver versions or starting guesses may reach other stationary points.
