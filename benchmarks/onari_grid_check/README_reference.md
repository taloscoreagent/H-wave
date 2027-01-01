# A free-band control for omitted Matsubara frequencies

The [tail comparison](README_split.md) separates the response of individual parts of the static operator. As a further check, keep the **same continuation in every term**. Use the stored FLEX Green function G for the 512 frequencies on the grid, and the bare reference $G_0(k,i\omega)=(i\omega-\xi_k)^{-1}$ outside it. Here $\xi_k=2(\cos k_x+\cos k_y)-\mu$, with the chemical potential from the converged run at each V and grid width L.

The [12 resulting eigenvalues](reference_tail.csv) lie between the corresponding finite-sum and unit-tail values. The triplet eigenvalue increases with V on all four meshes. The overshoot at L = 24 persists, and the result there is especially sensitive to the continuation.

| L | λ at V = 0 | λ at V = 0.8 | λ at V = 1.2 | Spin pole indicator at V = 1.2 |
|---:|---:|---:|---:|---:|
| 16 | 0.093957 | 0.184207 | 0.316552 | 0.9033 |
| 24 | 0.123796 | 0.320342 | 0.574607 | 0.9705 |
| 32 | 0.100530 | 0.258259 | 0.439190 | 0.9627 |
| 48 | 0.095647 | 0.240507 | 0.399589 | 0.9598 |

This control gives the exact infinite sums for a free band. It neglects the residual dressed self-energy beyond the stored grid. It leaves the FLEX iteration and its own frequency cutoff unchanged. Agreement on the trend across three prescriptions at one frequency cutoff cannot establish the infinite-frequency result.

## Reference subtraction

For each static particle-hole bubble and pair weight, evaluate the finite sum with G, subtract the same finite sum with $G_0$ and add the infinite free sum. In the notation of the [direct calculation](README_physics.md), the latter terms are

$$
X^0_{ij}(q) = \frac1{L^2}\sum_p e^{ip\cdot(d_j-d_i)}
\frac{f(\xi_p)-f(\xi_{p+q})}{\xi_{p+q}-\xi_p},
\qquad
w^0(k) = \frac{\tanh(\xi_k/2T)}{2\xi_k}.
$$

Here f is the Fermi function. Equal energies give $f(1-f)/T$ for the divided difference. The pair weight at zero energy is $1/(4T)$.

The same subtraction checks the density. With $M=512$, the total number of electrons per site including spin is

$$
n=\frac{2}{L^2}\sum_k\left[
f(\xi_k)+T\sum_{j=0}^{M-1}\operatorname{Re}(G-G_0)(k,i\omega_j)
\right].
$$

The H-wave setting `filling = 0.7` is a fraction of the available spin states. For this single spin-degenerate band the formula gives **1.4 electrons per site** on all 12 inputs, consistent with the [FLEX number calculation](../../src/hwave/solver/flex.py).

## Reproduce

Run [reference_tail.py](reference_tail.py) alongside [split_tails.py](split_tails.py) with Python 3.10+ and NumPy. Use the [generated grids](README.md) including each run.log. Leave assertions enabled.

~~~sh
python reference_tail.py "$WORK" --verify
~~~

The script checks the total density and compares all fields of the table within 10⁻⁷ absolute. Omit `--verify` to print a fresh CSV.
