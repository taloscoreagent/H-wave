# Independent static triplet calculation on four grids

The leading odd-parity eigenvalue increases with nearest-neighbour repulsion V on every grid tested. Both treatments of the high-frequency tails show this trend. The **size of the increase** and the **share assigned to charge fluctuations** depend on the grid and on how the sums end.

[physics.py](physics.py) takes the stored single-orbital Green functions and builds the momentum-space kernel with NumPy. It imports neither H-wave nor its test helpers and does not repeat the normal-state FLEX calculation. Its inputs for [physics.csv](physics.csv) use U = 4, T = 0.02, filling parameter 0.7, 512 fermionic frequencies, normal-state tail coefficient 0 and Stoner cap 0.98. Every input passed the sampled self-energy sign check. This necessary check cannot prove physicality.

## Numerical comparison

The first three columns of eigenvalues use the same finite sums as the static milestone test. The next column collapses the bond basis to its local density component with the same propagator. Each row is a separate L × L grid.

| L | Bond λ at V = 0 | V = 0.8 | V = 1.2 | Scalar λ at V = 1.2 | Bond increase from 0 to 1.2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.075711 | 0.142033 | 0.258520 | 0.156100 | 0.182809 |
| 24 | 0.097681 | 0.225201 | 0.357080 | 0.171540 | 0.259399 |
| 32 | 0.079645 | 0.186198 | 0.321779 | 0.164993 | 0.242134 |
| 48 | 0.075696 | 0.175713 | 0.303723 | 0.162038 | 0.228027 |

The increase changes by about 32.5% from 16 to 32, then 5.8% from 32 to 48, each relative to the smaller mesh. The overshoot at 24 illustrates why two grids alone cannot give a continuum error estimate. All 24 bond and scalar eigenvalues in the finite-sum calculation agree with a separate run of the H-wave milestone operators to within 1.5 × 10⁻¹⁵ absolute on the same files.

## How much of the change comes from charge fluctuations?

At each V, evaluate the three signed terms of the pairing kernel on **that V's normalized leading mode**. The reported charge share is the change in the charge Rayleigh term divided by the change in the full eigenvalue from V = 0 to 1.2. This decomposition does not describe the result of switching off an interaction and solving again.

| L | Finite sums, charge share | Unit tails, charge share | Unit tails, bond λ at V = 1.2 | Unit tails, spin pole indicator at V = 1.2 |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 91.5% | 78.3% | 0.331114 | 0.9102 |
| 24 | 53.6% | 6.7% | 0.697579 | 0.9774 |
| 32 | 63.9% | 33.0% | 0.481700 | 0.9696 |
| 48 | 68.8% | 45.8% | 0.428921 | 0.9667 |

Here “unit tails” changes **only the static pairing calculation** on the same G. This is a sensitivity check outside the milestone's default convention. It assumes a unit leading high-frequency coefficient and changes both particle-hole and particle-particle sums. The spin indicator approaches its pole at one, especially on the 24 × 24 grid. None of these calculations establishes a transition temperature or an ordered phase.

## Derivation and checks

Let N = L², M = Nmat, and take displacements $d_i$ in the order $0,+x,-x,+y,-y$. In the finite-sum calculation, $H=G$. Define

$$
X_{ij}(q) = -\frac{T}{N}\sum_{p,n} H(p+q,n)H(p,n)
 e^{i p\cdot(d_j-d_i)},\qquad w(k)=T\sum_n |G(k,n)|^2.
$$

The two signed ladder vertices are $B_s=\mathrm{diag}(U,V,V,V,V)$ and $B_c=B_s-2W(q)e_0 e_0^T$ with $W(q)=U+2V(\cos q_x+\cos q_y)$. For either vertex use $F=B(I-XB)^{-1}XB$. The pole indicators are the largest real eigenvalues of $XB$ across all q. For $q=k-p$ the triplet vertex on the odd subspace is

$$
\Gamma(k,p)=W(q)-\frac12\sum_{ij} e^{i(p\cdot d_i+k\cdot d_j)}
           [F_s(q)+F_c(q)]_{ij}.
$$

The scalar control keeps only $X_{00}$ with $B_s=U$, $B_c=U-2W(q)$. A momentum-independent additive constant acts as zero in the odd subspace.

We diagonalize $-\sqrt{w}\,\Gamma\sqrt{w}/N$ in the two reflection sectors, odd in x and even in y, and vice versa. These span the inversion-odd subspace on the square lattice. Each leading pair agrees under axis exchange. The largest splitting is below 8 × 10⁻¹⁵. The unsymmetrized residual norm divided by the gap norm is below 5 × 10⁻¹⁵ on the full grid. The next eigenvalue is reported within one reflection sector. Columns f2 and p2 are squared, pair-weighted overlaps of the leading x-odd gap with $\sin k_x(\cos k_x-\cos k_y)$ and $\sin k_x$, respectively. Both harmonics belong to the same representation of the square lattice. An f-like gap need not be a pure harmonic.

For the unit-tail control write $r_n=\pi(2n+1-M)$ with $n=0,\dots,M-1$ and $\beta=1/T$. Subtract $1/(i\omega_n)$ and restore its imaginary-time values, −1/2 at interior time nodes and zero at the endpoint midpoint. The discrete Fourier coefficients give

$$
H_n=G_n+i\beta\left(\frac1{r_n}-\frac{1}{2M}\cot\frac{r_n}{2M}\right).
$$

Add $\beta I/(4M)$ to X for the average of the two one-sided products at the jump. Add $\beta(1/4-\sum_n 1/r_n^2)$ to w for the omitted pair tail. The finite-sum and unit-tail runs have separate rows in the CSV.

## Reproduce

Run from this directory with Python and NumPy. Leave assertions enabled. The first command checks stored table identities without any new FLEX solves.

```sh
python physics.py --verify
```

With H-wave and the dependencies of the parent reproduction driver installed, choose a fresh work directory.

```sh
WORK=/tmp/onari-grids-new
python reproduce.py "$WORK" --matrix grids
python physics.py --grids "$WORK" > /tmp/onari-repeat.csv
python physics.py --verify /tmp/onari-repeat.csv
```

The last step checks all rows and compares key quantities to the stored results within 10⁻⁷ absolute. For individual fixture files, pass their paths to `physics.py` directly. Use `--both` for the tail comparison. The script intentionally reports the sign diagnostic even for legacy fixtures. Positive Im Σ at positive Matsubara frequencies rules out using that branch as a physical result, regardless of numerical convergence. On such a fixture an attempted tail comparison can also fail the pole check.
