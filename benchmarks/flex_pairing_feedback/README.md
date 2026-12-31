# Do the two static thresholds survive self-consistent feedback?

**At the same parameters, neither dynamic channel is close to one.** On each of three finite grids, we first tuned a bare static ladder to give λ = 1 in both channels. With a converged FLEX propagator the static singlet value is slightly larger than the triplet. In the frequency-dependent calculation the selected triplet value is larger. Both are below 0.09. This tests the sensitivity of a [two-molecule model benchmark](../two_molecule_pairing/README.md) to the approximation. It gives no transition temperature or prediction for a real material.

## Match the static thresholds before comparing methods

Use the [tutorial](../../docs/tutorial/Hubbard/SC) with U = 0.4, filling 0.75, `orbital_site = [0, 1]`, and its original hopping and cell. V₀ changes **only** the two directed R = 0 entries in `coulombinter.dat`. For each L × L × 1 grid, use 128 fermionic frequencies and solve for T and V₀ such that both static eigenvalues equal one. All energies are in model units. The solver uses the full precision inputs in [cases.csv](cases.csv). Rounded inputs near a charge pole may give visibly different results.

| L | T | V₀ | Bare static S / T | Static on FLEX G, S / T | Dynamic FLEX S / T |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.148519 | 0.365864 | 1.00000 / 1.00000 | 0.13490 / 0.13346 | 0.05525 / 0.08570 |
| 12 | 0.150244 | 0.369624 | 1.00000 / 1.00000 | 0.13550 / 0.13411 | 0.05551 / 0.08614 |
| 16 | 0.150469 | 0.370109 | 1.00000 / 1.00000 | 0.13557 / 0.13419 | 0.05554 / 0.08620 |

S and T in the paired columns denote singlet and triplet. The bare static results are [H-wave solves](data/static.csv) with unit susceptibility tail and corrected pair sums. The next column uses an [independent static solver](README_dressed.md) with unit tail on the saved FLEX propagator. The final column uses H-wave's native dynamic bond calculation. Each approximation uses a different pairing kernel. Compare ordering within a column and proximity to its own threshold. In particular, the external static calculation on a dressed propagator is a diagnostic and does not give a conserving FLEX solution.

The largest static charge indicator drops from about 0.987–0.989 to 0.725–0.727. A value of one marks the static charge pole. Its proximity helps explain the sensitivity of the bare ladder. The channel ordering also depends on dynamics. A [decomposition](README_dressed.md) shows how the two static eigenvalues on the dressed propagator can receive nearly equal charge contributions while a small spin term separates them.

## Why a single gap weight can mislead

![Odd-frequency share and squared norms at six frequency cutoffs](cutoff.png)

This second test holds T = 0.150507698714 and V₀ = 0.37022377432 fixed at the [large-grid static crossing](../two_molecule_pairing/README.md). The 8 × 8 grid isolates the effect of changing the frequency cutoff. Each point comes from a fresh normal-state and pairing solve.

| Nmat | Triplet λ | Odd weight, all frequencies | Odd weight, ±πT only | Absolute overlap with 512 on the central 16 frequencies |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.086280 | 22.37% | 82.22% | 0.999884 |
| 64 | 0.086213 | 13.02% | 82.64% | 0.999974 |
| 128 | 0.086206 | 7.10% | 82.84% | 0.999995 |
| 256 | 0.086209 | 3.72% | 82.93% | 0.999999 |
| 512 | 0.086212 | 1.90% | 82.98% | 1 |

For a symmetric frequency window, form the odd component as half the difference of the gap and its frequency reversal. Divide its squared norm by the total squared norm **in that window**. Normalize each vector on the common 16 frequencies before comparing their directions, and take the magnitude of the inner product to remove the arbitrary phase.

In units of the total squared norm of the lowest pair, the full odd contribution goes from 0.864 to 0.867 between 64 and 512 frequencies. The even contribution grows from 5.77 to 44.65. Thus the denominator drives the drop in the all-frequency fraction. A large low-frequency odd component alone does not establish an odd-frequency instability. H-wave selects the leading eigenvalue among modes with a majority of the relevant even-frequency sector on the full grid. Our comparison follows that rule throughout. Larger eigenvalues outside that selection can occur.

## Checks and limits

- [21 runs](cases.csv) include a frequency sweep, grids up to 20 × 20, three matched crossings, two nearby interaction values, and the tutorial Hamiltonian at T = 0.1 and 0.12. The 20 × 20 solve used 64 frequencies. The attempted 16 × 16 × 256 case exceeded the configured memory budget and was excluded. We used 12 × 12 × 256 and 16 × 16 × 128 as separate checks. These finite grids leave room for discretization error.
- [Dynamic results](data/dynamic.csv) include the final map's pole indicators, iteration counts, residuals and frequency weights. The general FLEX calculations use Hartree-Fock feedback, the local second-order convention, longitudinal bond channels and both pairing symmetries. All require converged SCF and eigenvalue solves, zero guard violations and no reported pole crossing. The dynamic calculation uses the last map's susceptibility and final Green function.
- For 8 × 8 × 64, full and half storage of the bosonic grid agree, as does an explicit spectral shift of 0.8, within 10⁻¹⁰ in both reported eigenvalues and the two odd fractions. At 8 × 8 × 128, tightening EPS from 7 to 9 and requesting 12 instead of 6 eigenvalues changes those quantities by less than 10⁻⁷. Momentum reversal with orbital exchange and frequency reversal reproduce all four sector weights.
- The external static path uses a finite susceptibility sum and corrected pair sum. The [independent finite-sum calculation](data/finite.csv) checks both eigenvalues and normalized gaps. The [unit-tail calculation](data/tail.csv) also checks archived response entries. Both use the same saved propagator. These checks do not independently reproduce the dynamic eigensolver or the self-consistency loop.

## Reproduce

For an offline consistency check, run `python -S verify.py` in this directory. For a fresh calculation, install the solver from this checkout (unchanged from [cc11da7b](https://github.com/issp-center-dev/H-wave/commit/cc11da7b11d4a6aab5241a3453954ea9f10b5e57)), plus Matplotlib. Keep Python assertions enabled. The original runs used macOS arm64, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, tomli 2.5.0, sparse-ir 2.1.8 and pylibsparseir 0.15.0.

```sh
cd benchmarks/flex_pairing_feedback
python -S verify.py
sh reproduce.sh /tmp/hwave-feedback-new
```

Choose a fresh output directory. The script takes the tabulated inputs, runs each FLEX calculation in a separate process, rebuilds all three static treatments for each pairing type, checks the saved files, and regenerates the CSVs and plot. The large intermediate files stay in that work directory.

To independently relocate a common threshold, use `python tune.py ../../docs/tutorial/Hubbard/SC 12 128` with 8, 12 or 16 as the first integer. The search uses [the static H-wave wrapper](../two_molecule_pairing/finite.py) and solves the two equations λₛ − 1 = 0 and 100(λₜ − λₛ) = 0. The factor 100 rescales the small difference for the root finder. The three tuned cases in the table repeat the two static solves from scratch.
