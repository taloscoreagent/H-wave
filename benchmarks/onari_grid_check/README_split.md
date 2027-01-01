# Which part of the static calculation amplifies the 24 × 24 response?

The leading odd-parity triplet eigenvalue increases from V = 0 through 0.8 to 1.2 on all four grids under all eight choices of static tail treatment. The largest change in its size occurs on the **24 × 24 grid**, where four momentum transfers account for about three quarters of the sensitivity to the spin tail.

## Change one sum at a time

Each of the 12 normal states is the corresponding sign-checked 512-frequency FLEX input from the [four-grid study](README_physics.md). At fixed Green function and V, independently select the finite sum or the unit-tail correction for the spin ladder, the charge ladder and the pair weight. Recompute the leading eigenpair after each choice. The mixed settings are numerical diagnostics. They use distinct spin and charge bubbles and have no direct interpretation as a self-consistent model.

At V = 1.2, each “only” column changes one part of the finite-sum calculation. The last column changes all three.

| L | Finite sums | Spin only | Charge only | Pair weight only | All three |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.258520 | 0.303152 | 0.288061 | 0.262736 | 0.331114 |
| 24 | 0.357080 | 0.692303 | 0.382828 | 0.361378 | 0.697579 |
| 32 | 0.321779 | 0.464205 | 0.351202 | 0.326528 | 0.481700 |
| 48 | 0.303723 | 0.406130 | 0.333075 | 0.308247 | 0.428921 |

The [96 results](split_tails.csv) include the next eigenvalue within the same reflection sector and the squared overlap of each gap with the finite-sum gap, both normalized in the finite-sum pair metric. For the spin-only change at V = 1.2 this overlap is 0.634 on L = 24 and 0.934 on L = 48. The leading mode can rotate substantially, so adding the three changes need not reproduce the total. This calculation measures sensitivity to a numerical prescription at fixed V. The [charge share of the rise with V](README_physics.md) answers a separate question.

## Isolate the peak in momentum

For each grid select all transfers q maximizing the largest eigenvalue of the spin ladder product $X(q) B_s$. A pole would occur at one. The maximizers are the same before and after changing the spin tail. On each grid there are four, related by reflection and exchange of axes. Apply the spin correction on just those four transfers, then on their complement alone. Leave the charge ladder and pair weight at the finite-sum setting.

| L | Representative q | Spin indicator, finite → corrected | λ, peak only | λ, rest only | Peak share of spin sensitivity |
|---:|---|---:|---:|---:|---:|
| 16 | (π, π/2) | 0.8690 → 0.9102 | 0.273774 | 0.287195 | 35.0% |
| 24 | (π, 7π/12) | 0.9365 → 0.9774 | 0.616089 | 0.449857 | 74.8% |
| 32 | (π, 9π/16) | 0.9287 → 0.9696 | 0.372805 | 0.405906 | 38.4% |
| 48 | (π, 7π/12) | 0.9258 → 0.9667 | 0.318265 | 0.388456 | 15.7% |

For finite value $a$, peak-only value $b$, rest-only value $c$ and spin-only value $d$, the [peak share](spin_peak.csv) averages the two orders of applying the correction,

$$
\frac{(b-a)+(d-c)}{2(d-a)}.
$$

The L = 24 and L = 48 grids sample the **same physical transfers** at the maximum. The four points have four times the total quadrature weight at L = 24, and the corrected spin response is closer to its pole. On L = 24 the peak contribution is 0.2590 if applied first and 0.2424 if applied last. On L = 48 it is 0.0145 and 0.0177. These observations isolate the sensitivity of the discrete calculation. They cannot determine its continuum limit or separate changes in normal state, momentum resolution and gap shape.

## Independent evaluation

[split_tails.py](split_tails.py) computes the static bubbles by Fourier transformation in momentum. For $d=d_j-d_i$, $N=L^2$ and an unnormalized forward transform with negative phase,

$$
\widehat X(r,d)=-\frac{T}{N}\sum_n\widehat H(r,n)\widehat H(-r-d,n).
$$

The finite prescription uses $H=G$. The corrected prescription uses the [same tail formula and contact term](README_physics.md) as the direct contraction. With $q=k-p$, grouping the bond phases as $\exp[i k\cdot(d_i+d_j)]\exp[-i q\cdot d_i]$ allows projection directly onto normalized reflection orbits, odd in x and even in y. Each orbit contributes two or four momenta. The comparison checks all 24 unmixed bond eigenvalues, the runners-up and both pole indicators against the direct contraction.

After generating the [12 inputs and physics.csv](README.md), run from the same directory with Python 3.10+ and NumPy. Leave assertions enabled.

~~~sh
python split_tails.py "$WORK"
python spin_peak.py "$WORK" --L 24 48
~~~

The first command recalculates both tables and compares all fields within 10⁻⁷ absolute. Use the optional flag `--write NEW_DIRECTORY` to save a new pair of CSVs instead. The [peak-only driver](spin_peak.py) prints the second table without requiring physics.csv. Its q columns are integer indices in units of $2\pi/L$.
