# Frequency cutoff check on the 32 × 32 Onari model

At V = 1.2, the uncorrected FLEX fixture at 256 frequencies [violates self-energy causality](README.md). Doubling the grid to 512 removes this violation in our run. It also gives a larger tracked triplet eigenvalue for the bond vertex than for the scalar vertex. The size of this difference still depends on the frequency cutoff and on how FLEX treats the high-frequency tail.

![Difference between bond and scalar eigenvalues across frequency cutoffs](cutoff32.png)

| Nmat | Difference, coeff_tail = 0 | Difference, coeff_tail = 1 |
| ---: | ---: | ---: |
| 256 | Excluded | 0.07661 |
| 384 | 0.14272 | 0.10216 |
| 512 | 0.15679 | 0.11754 |
| 768 | 0.16761 | 0.13535 |
| 1024 | 0.17222 | 0.14539 |

The original test bound of 0.15 is a regression criterion for a particular calculation. Using it as a general physical bound would give different answers even for solutions passing the self-energy sign check. None of these differences measures a critical temperature.

## What changes

The [30 rows](cutoff32.csv) come from five frequency grids, two values of `[mode.param] coeff_tail` and three interactions V = 0, 0.8 and 1.2. Each begins from zero self-energy with U = 4, T = 0.02, filling = 0.7, unit nearest-neighbor hopping and the original reduced FLEX settings. No Stoner cap or warm start was added. All runs met the residual tolerance and finished below the reported static RPA pole. One failed the self-energy sign check. That row remains in the CSV for diagnosis.

Both static calculations use the same symmetrized Green function from each run. They follow the [original milestone test](../../tests/test_bond_onari_milestone.py), including its f-like doublet tracking, external finite bubble and uncorrected pair sum. The sweep changes the FLEX tail treatment only. In particular, the static code uses `g2_tail=False` in the bond operator and `tail=False` in the scalar pair sum. The scalar and bond eigenvalues agree within 10⁻¹² at V = 0 for every frequency grid and tail choice.

For a single band with real dispersion and chemical potential, Im Σ = ω − Im(1/G). The script checks the maximum from the saved Green function against the solver's recorded maximum. The count in `violations` uses Im Σ > 10⁻⁸ at positive fermionic frequencies. A nonpositive maximum passes a necessary check and cannot by itself establish a physically correct solution.

## Repeat

From the root of the numerical-checks branch with the test dependencies installed, use the unmodified solver and test code from [cc11da7b](https://github.com/issp-center-dev/H-wave/commit/cc11da7b11d4a6aab5241a3453954ea9f10b5e57). Leave assertions enabled. Only the figure needs Matplotlib.

```sh
B=benchmarks/onari_grid_check
python -S "$B/verify32.py"
export PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
WORK=$(mktemp -d)
python "$B/onari_cutoff.py" "$WORK"
python "$B/onari_measure.py" "$WORK" "$WORK/fresh.csv"
python "$B/verify32.py" "$WORK/fresh.csv"
python "$B/figure32.py" "$WORK/cutoff32.png"
```

The first command after setting `B` checks the published data with the standard library. The figure script reads the published CSV. For a single control, add `--nmat 512 --coeff 0` to both the generation and measurement commands and omit the full-table comparison. Tested on macOS arm64 with Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. Solver trajectories can differ across machines, especially for the excluded row.
