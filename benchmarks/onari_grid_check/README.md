# Why a converged Onari calculation can fail at high frequencies

The optional 32 × 32 H-wave check gave a different triplet eigenvalue when regenerated on macOS. **With the original zero-tail setting at 256 frequencies, the regenerated V = 1.2 solution is noncausal.** All reported static pole indicators are below one, yet the sampled charge denominator changes sign at nonzero Matsubara transfer. The same defect appears in two historical 16 × 16 inputs. The triplet enhancement survives on sign-checked grids, with a different size.

**Frequency-cutoff follow-up.** [Recomputing the normal state](README_cutoff.md) takes the 20 × 20 unit-tail estimate from 1.513 at 512 frequencies to 0.408 at 32,768. The increase with V survives on six grids at 4,096 frequencies. See the [dynamic denominator checks](README_nyquist.md) for an independent test of the normal states.

**Follow-up on 33 momentum grids.** A [larger study up to 192 × 192](README_refine.md) found that only one coarse grid crosses λ = 1 under one of three treatments of the high frequencies. The [spin and charge controls](README_split.md) isolate the sensitive part of the calculation. A [free-band reference](README_reference.md) supplies a third treatment of the omitted frequencies and checks the density of 1.4 electrons per site.

![Charge denominator and self-energy in three converged FLEX runs](response.png)

We use the original single-band square lattice in reduced FLEX with nearest-neighbour t = 1, on-site U = 4, temperature T = 0.02, filling parameter 0.7 and nearest-neighbour repulsion V. All energy scales are model units. The reduced FLEX treatment of the off-site interaction is approximate. These calculations diagnose a numerical benchmark. They do not establish a phase boundary or a transition temperature.

## What went wrong?

For this scalar dispersion, Dyson's equation gives Im Σ = ω − Im(1/G) pointwise at positive Matsubara frequencies. The maximum must be nonpositive up to rounding. Separately, the charge ladder has denominator

$$D(q,m) = 1 + [U + 4V(\cos q_x + \cos q_y)]\,\chi_0(q,i\nu_m).$$

The static check samples m = 0. Here are the minimum over q at m = 0, the value at q = 0 at the largest transfer (the Nyquist mode), and the maximum imaginary self-energy over k and positive frequencies. The table uses V = 1.2.

| L | Frequencies | FLEX settings | Static minimum | Nyquist at q = 0 | Max Im Σ |
|---:|---:|---|---:|---:|---:|
| 16 | 256 | Original | 0.3771 | −0.1969 | +2.9751 |
| 16 | 256 | Unit tail | 0.1807 | 1.2199 | −0.0173 |
| 16 | 512 | Initial pole cap | 0.3148 | 0.2216 | −0.0099 |
| 32 | 256 | Original | 0.3764 | −0.1995 | +1.7442 |
| 32 | 256 | Unit tail | 0.1765 | 1.2198 | −0.0181 |
| 32 | 512 | Initial pole cap | 0.3126 | 0.2191 | −0.0102 |

In the original 32 × 32 run, 547 entries of D are negative. The sign violation in Σ starts at positive-frequency index 113 of 0–127 and covers 10,340 momentum-frequency samples. The archived charge susceptibility satisfies Dχc = χ₀ within 1.4 × 10⁻¹⁴ absolute over the [21 runs](response.csv). A static pole check alone misses this behavior. H-wave's existing self-energy warning catches it.

The 512-frequency grid series uses `flex_stoner_cap = 0.98` during iterations past a static pole. Convergence requires the full interaction. At 32 × 32 the [uncapped 512-frequency control](README_32.md) also passes and gives the same two static eigenvalues within 10⁻⁹ at V = 1.2. Conversely, changing to `coeff_tail = 1` without doubling the grid removes the sign violation in both of the 256-frequency cases shown here. The sign check is necessary and cannot prove physicality.

### Analytic control on a free band

For one free pole at energy ξ, the infinite q = 0 bubble at any nonzero transfer vanishes. Writing the product as a difference of two Green functions divided by the transferred frequency makes the sum telescope. On a finite cyclic grid of M frequencies, the wrapped terms instead use transfer m − M. With d = min(m, M − m), the residual for 0 < m < M is

$$\chi_0^{\mathrm{cyc}}(0,m) = -\frac{1/m + 1/(M-m)}{\pi L^2}
\sum_{k}\sum_{j=M/2-d}^{M/2-1}\frac{\omega_j}{\omega_j^2+\xi_k^2},
\qquad \omega_j=(2j+1)\pi T.$$

Every summand is positive. The finite bubble is therefore negative even on a causal free input. At L = 32 this gives Nyquist D = −0.3580 for M = 256 and +0.1364 for M = 512, versus the infinite-sum value of one. The [formula and FFT](free_control.py) agree to better than 10⁻¹⁵ on [16 meshes and cutoffs](free_control.csv). This illustrates how the sign can reverse. A dressed Green function has no such single-pole identity, so the exercise does not uniquely identify the cause of any particular nonlinear trajectory.

## What survives the checks?

- [Four-grid independent calculation](README_physics.md). With 512 frequencies the tracked bond triplet eigenvalue rises as V goes from 0 to 1.2 on all four meshes. The increase is 0.183, 0.259, 0.242 and 0.228 for L = 16, 24, 32 and 48. The change in this increase is 32.5% from 16 to 32 and 5.8% from 32 to 48. The overshoot at L = 24 cautions against inferring a continuum limit.
- [Thirty-run frequency sweep](README_32.md). The difference between bond and scalar results depends strongly on both cutoff and treatment of the tail. The historical 0.15 criterion is specific to a numerical recipe. A charge-versus-spin attribution is also sensitive to how the static sums end.

## Reproduce the response and grid checks

Run in the **numerical-checks checkout**, which retains the solver and test helpers of [cc11da7b](https://github.com/issp-center-dev/H-wave/commit/cc11da7b11d4a6aab5241a3453954ea9f10b5e57). Install H-wave and its test dependencies, leave assertions enabled and use a new work directory. The full run writes several GB of temporary archives. Only the chart needs Matplotlib.

```sh
cd benchmarks/onari_grid_check
WORK=$(mktemp -d)
python free_control.py > "$WORK/free.csv"
python reproduce.py "$WORK" --matrix all
python physics.py --grids "$WORK" > "$WORK/physics.csv"
python physics.py --verify "$WORK/physics.csv"
python compare.py "$WORK"
python response_figure.py "$WORK" "$WORK/response.png"
```

The [operator comparison](compare.py) checks the 24 independent eigenvalues with static tails off against H-wave on the same 12 Green functions. It only overrides the input reader and frequency count. Compare `$WORK/all.csv` with [response.csv](response.csv). Use `--matrix grids` for just the 12 sign-checked runs, `--matrix legacy` for the nine controls, and `--inspect` to read existing archives. The original noncausal branch is platform dependent. The chart checks that the two featured diagnostics match the published runs before drawing numeric labels.

## Original failure report

On macOS arm64, the [optional convergence test](../../tests/test_bond_onari_milestone.py) failed on unmodified [cc11da7b](https://github.com/issp-center-dev/H-wave/commit/cc11da7b11d4a6aab5241a3453954ea9f10b5e57) from both source and an installed wheel. The three regenerated Green arrays were identical element by element across those runs and a wheel combining PRs #507–516. This concerns a separate single-band reduced FLEX fixture. It does not use the two-molecule benchmark inputs.

For V = 0 and 0.8 both arms reproduce their stored references within 3 × 10⁻¹³ relative. For V = 1.2, the iteration reaches its residual criterion after 97 iterations, but FLEX warns that the self-energy is noncausal. The fixture generator checks convergence and writes the file. The resulting bond eigenvalue is 0.3494920069 versus 0.3358209039 expected, a 4.07% difference. The scalar baseline also differs (0.1567040589 versus 0.1566314688).

For this scalar model the chemical potential and dispersion are real. Dyson's equation therefore gives Im Σ = ω − Im(1/G) on positive Matsubara frequencies. The [diagnostic](check.py) evaluates this directly on the saved, symmetrized Green functions. The maximum is +1.7442 at V = 1.2, consistent with the FLEX warning. See [all three rows](results.csv). A positive value violates the self-energy causality condition. The new numbers should **not** replace the test references. The comparison above tests the cutoff sensitivity of this branch.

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
