# A coarse mesh can reverse a static pairing threshold check

At V = 1.2 and T = 0.02, the unit-tail estimate of the leading odd-parity triplet eigenvalue is **1.513 on a 20 × 20 momentum grid**. That is the only value above one across 33 grids and three frequency prescriptions. The same input gives **0.963** with a free-band continuation and **0.340** with finite sums. On the finest meshes all three estimates are below 0.45.

**Frequency-cutoff follow-up.** [Recomputing the normal state](README_cutoff.md) takes the 20 × 20 unit-tail estimate from 1.513 at 512 frequencies to 0.408 at 32,768. The increase with V survives on six grids at 4,096 frequencies. See the [dynamic denominator checks](README_nyquist.md) for an independent test of the normal states.

![Eigenvalues and spin-correction sensitivity across grid widths](refinement.png)

The [data](refinement.csv) cover all even widths from 16 to 64, then 72, 80, 96, 100, 112, 120, 144 and 192. At eight widths we also repeated V = 0 and 0.8. The eigenvalue increases with V at all eight widths under each prescription. The threshold crossing on the coarse mesh is not stable under momentum refinement or a change in the treatment of the frequency tail. This model calculation cannot establish a transition temperature.

## What changed?

These are static postprocessing controls on the same reduced FLEX benchmark as the [original comparison](README.md). At each L and V all three operators use exactly the same dressed Green function. FLEX itself uses 512 Matsubara frequencies, zero tail coefficient, a transient Stoner cap of 0.98, nearest-neighbor hopping t = 1, U = 4 and filling parameter 0.7. Each independently converged state passed the sampled self-energy sign check and static FLEX pole check. The spin degeneracy gives **1.4 electrons per site**. The [free-band check](README_reference.md) also reconstructs this density directly from G on the original four meshes.

| Grid width | Finite sum | Free continuation | Unit tail |
|---:|---:|---:|---:|
| 18 | 0.275999 | 0.354105 | 0.374346 |
| 20 | 0.339703 | 0.963084 | 1.512620 |
| 22 | 0.382149 | 0.729454 | 0.995327 |
| 24 | 0.357080 | 0.574607 | 0.697579 |
| 48 | 0.303723 | 0.399589 | 0.428921 |
| 96 | 0.308559 | 0.409876 | 0.441840 |
| 144 | 0.308523 | 0.409794 | 0.441730 |
| 192 | 0.308523 | 0.409793 | 0.441729 |

The finite sums match the [historical static operator](README_physics.md). The free continuation uses the bare band at the converged chemical potential only outside the stored frequencies. The unit correction uses the high-frequency step correction in both static ladders and the analytic leading tail in the pair weight. These are numerical prescriptions. The last two are independent controls on the static kernel. This comparison leaves the frequency cutoff of the normal state unchanged. It cannot determine which prescription is most accurate for an interacting system.

## Four points versus a region of fixed area

On the 20 × 20 grid, correcting the spin ladder alone moves its largest pole indicator from 0.94574 to 0.98646. The ladder involves an inverse with a pole at one. The corresponding eigenvalue moves from 0.33970 to 1.51019 even though the charge ladder and pair weight remain unchanged.

The [split-tail calculation](README_split.md) isolates the four symmetry-related transfers at the spin maximum. Four points cover less area on larger grids. To control for that effect we also fixed four square regions, each of side 2π/24, centered at (π, ±7π/12) and their axis exchanges. These are the four peak cells on the 24 × 24 grid. The fractional overlap of each periodic momentum cell with the boxes weights the change of the spin vertex. This keeps the selected area at **4/576 of the Brillouin zone** on every grid. The regions were chosen after inspecting L = 24.

We solve the eigenproblem four times with the spin correction off, inside only, outside only, and everywhere. The reported share is the average marginal change from the selected region over both application orders, divided by the full change. The leading eigenvector may move between solves. This is a sensitivity measure, not a decomposition of the physical pairing interaction.

* On L = 24 the four peak points and four boxes coincide, giving a 74.8% share.
* On L = 144 the peak points account for 2.0%, while the fixed area still accounts for 34.4%.
* On L = 192 the corresponding shares are 1.1% and 34.6%.

The isolated points lose influence under refinement. The neighborhood retains a substantial part of the sensitivity to the spin correction.

## Calculation and checks

[refine_fft.py](refine_fft.py) works in the normalized odd-x, even-y reflection sector. For q = k − p, collect terms with the same sum of bond vectors into 13 harmonics. Each acts by a circular convolution followed by multiplication by the phase at k. FFTs apply the operator without forming its full momentum matrix. A symmetric iterative eigensolve checks the two largest eigenvalues in this sector and the leading residual. The static result is the leader of this sector. No comparison to singlet or other competing orders is implied.

[free_series.py](free_series.py) expands only the omitted free propagators. Let $w_*$ be the first omitted positive frequency and $x_k=\xi_k/w_*$. For integer $s\ge0$, define $c_s=2T\sum_{w\ge w_*}(w_*/w)^{2s}/w^2$, evaluated with the Hurwitz zeta function. The pair correction has terms $(-1)^s c_s x_k^{2s}$. The particle-hole correction replaces the power by $\sum_{a=0}^{2s}x_k^a x_{k+q}^{2s-a}$ before the momentum average with the bond phases. The implementation uses 11 terms. With $r=\max_k x_k^2<1$, an absolute bound per bubble element is $c_0\sum_{s\ge11}(2s+1)r^s$. The `series_bound` column covers only truncation of this expansion. It excludes roundoff, subsequent ladder amplification and the error of modeling an interacting tail with a free band.

On the original four grids, all 12 states match independent dense results for the finite, spin-only, all-tail and free-band calculations. Direct dense calculations on L = 20 and 22 with NumPy 1.26 also agree with the six values computed by convolution on NumPy 2.5 to within 3 × 10⁻¹⁴. These comparisons verify implementation consistency at fixed inputs.

## Reproduce

Use the numerical-checks checkout with H-wave, its tests, NumPy and SciPy available. Run from `benchmarks/onari_grid_check` with assertions enabled. The first command verifies the stored table and reference comparisons without running FLEX. The full run is more demanding, especially at L = 192. It saves the inputs in the work directory. Only plotting needs Matplotlib.

```sh
python refinement.py --verify refinement.csv
WORK=$(mktemp -d)
python refinement.py --work "$WORK" --generate > "$WORK/results.csv"
python refinement.py --verify "$WORK/results.csv"
python figure_refine.py "$WORK/results.csv" "$WORK/refinement.png"
```

For just the two sensitive grids, the following commands regenerate the inputs and independently check the finite, unit and free-band calculations. The free series also checks the omitted terms against the exact band sum at these sizes.

```sh
SMALL=$(mktemp -d)
python refine.py "$SMALL" 20 22
python refine_fft.py "$SMALL" 20 22
python physics.py --both "$SMALL"/fix*/green_L*.npz
python free_series.py "$SMALL" 20 22
```
