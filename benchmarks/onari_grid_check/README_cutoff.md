# The 20 × 20 crossing fails a frequency-cutoff test

One point in a [33-grid comparison](README_refine.md) gave a leading static triplet eigenvalue above one. **On that same momentum grid the value drops from 1.512620 at 512 frequencies to 0.650445 at 1,024 and 0.408336 at 32,768.** Each step starts the normal-state calculation afresh. With a different treatment of the tail in the normal state, the same final rule gives 0.411569 at 512 and 0.406107 at 32,768.

![Normal-state cutoff scan and sensitivity to eight settings](cutoff.png)

This is a numerical check on H-wave's single-band square-lattice benchmark. The underlying reduced FLEX calculation uses hopping t = 1, U = 4, V = 1.2, T = 0.02 and a filling parameter of 0.7 (1.4 electrons per site). A static five-bond ladder acts on the resulting Green function. It is a diagnostic of pairing tendencies. Its eigenvalues cannot establish a transition temperature or a thermodynamic phase.

## Two places where frequency range matters

The [main table](cutoff_scan.csv) has 54 independently solved normal states. The momentum widths are 18, 20, 22, 24, 32 and 48. Every width uses 512, 1,024, 2,048 and 4,096 frequencies, with three further doublings at width 20. Each point is solved twice with FLEX `coeff_tail` c = 0 and 1. This controls subtraction and restoration of the leading high-frequency term in the normal-state bubble.

Each state gives four static pairing results using the same G and chemical potential. The calculation uses [FFT matrix products](refine_fft.py) and the two largest algebraic eigenvalues in the odd-x, even-y sector.

| Final rule | Bond bubble | Pair weight |
|---|---|---|
| `finite` | Finite sum | Finite sum, as in the proposed regression |
| `pair` | Finite sum | Leading tail restored, the H-wave external-file default |
| `free` | Omitted frequencies from the [free dispersion](README_reference.md) | Same continuation |
| `unit` | Subtract and restore the unit tail | Leading tail restored |

The last two rules are controls on external data. They require separate calculations. H-wave disables a requested bond bubble tail on the public external-file path. **The 1.513 crossing came from a control.** The external default on that state gives 0.344984.

For each M larger than 512 the analysis also keeps just the central 512 frequencies of that solved state. It reuses the chemical potential and performs no refit. This produces 216 full-window and 168 restricted results. Here are the L = 20, c = 0 results, using all M in the final sum except in the last column.

| Normal M | Finite | External default | Free | Unit | Unit on central 512 |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.339703 | 0.344984 | 0.963084 | 1.512620 | 1.512620 |
| 1,024 | 0.378717 | 0.381581 | 0.605144 | 0.650445 | 0.826114 |
| 2,048 | 0.394596 | 0.396093 | 0.472252 | 0.479141 | 0.606296 |
| 4,096 | 0.401080 | 0.401847 | 0.426948 | 0.427848 | 0.523224 |
| 8,192 | 0.403820 | 0.404208 | 0.415323 | 0.415480 | 0.487496 |
| 16,384 | 0.405031 | 0.405226 | 0.410589 | 0.410625 | 0.471243 |
| 32,768 | 0.405588 | 0.405686 | 0.408327 | 0.408336 | 0.463638 |

With the unit rule and a fixed final window of 512, changing the normal state from M = 512 to 4,096 lowers λ from 1.512620 to 0.523224. Widening the final sum to 4,096 then lowers it to 0.427848. The maximum static spin indicator follows 0.98646 → 0.96850 → 0.96178. The first change accounts for most of the drop on this specific path. With the free continuation the corresponding eigenvalues are 0.963084 → 0.428286 → 0.426948. This decomposition depends on the chosen path.

On every width, the range of the eight full-window estimates shrinks at each doubling through 4,096. At L = 20 the range falls from 1.225126 to 0.041861, then to 0.004906 at 32,768. This range measures sensitivity to the tested choices. It is neither an error bound nor an extrapolation to infinite cutoff. Momentum resolution still matters. At M = 4,096, the c = 1 unit results vary from 0.336257 to 0.425370 across these six widths.

## Does the increase with V survive?

The [interaction scan](cutoff_trend.csv) repeats V = 0 and 0.8 at M = 4,096 with c = 1 and reuses the V = 1.2 states. All four static rules give an increase at both steps on every tested width. Here are the external-default results.

| Width | V = 0 | V = 0.8 | V = 1.2 |
|---:|---:|---:|---:|
| 18 | 0.060743 | 0.157021 | 0.325194 |
| 20 | 0.069771 | 0.193540 | 0.386752 |
| 22 | 0.121817 | 0.269411 | 0.405192 |
| 24 | 0.103155 | 0.248964 | 0.400181 |
| 32 | 0.083528 | 0.205027 | 0.363480 |
| 48 | 0.081504 | 0.200191 | 0.348401 |

At L = 22 and V = 0 the original Anderson mixing parameter of 0.2 failed to converge after 240 iterations. The interaction was scaled in 178 steps and the last spin indicator was 1.0273. This run is excluded. The table uses 0.35, which converged in 41 iterations. An independent start at 0.30 converged in 40 and reproduced all four leading eigenvalues to within 2 × 10⁻¹⁰. The transient pole cap is 0.98 throughout. All tabulated states require full coupling at convergence, relative self-energy residual below 10⁻¹⁰, a negative maximum imaginary self-energy at positive frequencies and positive sampled spin and charge denominators. These tests do not establish uniqueness.

## Independent checks

[The dense calculation](cross_operator.py) builds H-wave’s bond operator directly. [Twelve comparisons](cross_operator.csv) cover both normal tail settings at L = 20 and 22, the full 512 and 4,096 states and the central 512 of the latter. The first two odd doublets match the separate FFT method within 4 × 10⁻¹⁴ over 96 comparisons. The largest relative gap residual is below 6 × 10⁻¹⁵. All 24 checks of the leading values written by `sc.calc_eliashberg` agree to within 5 × 10⁻¹⁰ at file precision.

For an independent free continuation, let R and I be the real and imaginary parts of the positive-frequency free propagator, indexed by frequency and band energy. The infinite pair and particle-hole products are P = 2T(RᵀR + IᵀI) and X = 2T(IᵀI − RᵀR). Compute both from Fermi-function divided differences, subtract retained free products and factor the remaining two Gram matrices. Auxiliary conjugate row pairs supply the missing static products without using the [series expansion](free_series.py). They have no physical frequency assignment and cannot be used for dynamics.

I repeated the eight normal states behind those comparisons with NumPy 1.26.4 and SciPy 1.15.3. All iteration counts matched the NumPy 2.5.5 and SciPy 1.18.1 runs. The largest difference among the 96 dense eigenvalues was below 3 × 10⁻¹¹. The normal-state density is also checked by adding the finite difference between dressed and bare G to the exact free-band density.

See the [dynamic bubble check and derivation](README_nyquist.md) for the high-frequency behavior, including a comparison with H-wave at 124,395,520 momentum and frequency pairs.

## Reproduction

From `benchmarks/onari_grid_check` in this checkout on top of H-wave `cc11da7b`, use Python 3.12 with the H-wave test dependencies, SciPy and Matplotlib. Leave assertions enabled. The scripts use one thread per process. The state generator requires a fresh destination for each point and records logs in that directory. The example below runs serially. Omit the largest three cutoffs for a shorter exploratory run, skipping the figure's full-table validation in that case.

```sh
set -e
export PYTHONPATH="$PWD/../../src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
WORK="$(mktemp -d)"
for L in 18 20 22 24 32 48; do
    set -- 512 1024 2048 4096
    if [ "$L" = 20 ]; then set -- "$@" 8192 16384 32768; fi
    python cutoff_states.py "$WORK/states" "$L" "$@"
    python cutoff_scan.py "$WORK/states" "$L" "$@" > "$WORK/scan$L.csv"
done
awk 'FNR==1 && NR>1 {next} {print}' "$WORK"/scan*.csv > "$WORK/cutoff_scan.csv"
python cutoff_figure.py "$WORK/cutoff_scan.csv" "$WORK/cutoff.png"
python cross_operator.py "$WORK/states" --scan "$WORK/cutoff_scan.csv" --out "$WORK/cross_operator.csv"
python cutoff_dynamic.py --core "$WORK"/states/L*/state.npz > "$WORK/cutoff_dynamic.csv"
python cutoff_nyquist.py "$WORK/cutoff_dynamic.csv" > "$WORK/cutoff_nyquist.csv"

for L in 18 20 22 24 32 48; do
    mix=0.2
    if [ "$L" = 22 ]; then mix=0.35; fi
    python cutoff_states.py "$WORK/V0.0" "$L" 4096 --tail 1 --V 0.0 --mix "$mix"
    python cutoff_states.py "$WORK/V0.8" "$L" 4096 --tail 1 --V 0.8
done
python cutoff_trend.py "$WORK" 18 20 22 24 32 48 > "$WORK/cutoff_trend.csv"
```

The external-file warnings during the dense comparison are expected. To repeat the L = 22 mixing control, run the V = 0 command in a fresh directory with `--mix 0.30` or `--mix 0.20`. The latter may fail the convergence guard. There is no change to the production solver or test workload.
