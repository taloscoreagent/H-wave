# Two gap patterns at a common threshold

At [the crossing of two static pairing thresholds](../README.md), the **singlet projection changes sign four times** around the upper-band Fermi contour. The **triplet projection changes sign twice**. Both leading eigenvalues equal one within numerical precision on the 64 × 64 grid.

![Gaps projected onto the upper band, with the same contour shown for both channels](projected.png)

This calculation uses the tutorial's original two-molecule cell, U = 0.4, filling = 0.75, T ≈ 0.15051 and in-cell interaction V₀ ≈ 0.37022 in model units. It examines the linearized eigenmodes of a bare, static RPA ladder near a charge pole. The circles mark zeros of a **single-band projection**. The orbital pairing matrices have nonzero smallest singular values at those momenta. Determining nodes in the excitation spectrum requires a superconducting-state calculation. No material or ordered phase is identified here.

## How similar are the two modes?

On the 64 × 64 mesh, normalize each physical real-space gap by the square root of the sum of squared magnitudes over all cells and orbital indices. The resulting gap vectors are orthogonal, as required by exchange parity. After taking elementwise absolute values their overlap is 0.994674. The weights below depend on the chosen orbital and unit-cell convention.

| Quantity | Singlet | Triplet |
| --- | ---: | ---: |
| Weight with different molecular indices | 98.58% | 96.38% |
| Weight at displacements R = ±(1, 0), all molecular indices | 85.01% | 83.86% |
| Exchange parity | +1 | −1 |
| Inversion parity about the midpoint of the molecules | +1 | −1 |
| Next eigenvalue within the same sector | 0.892357 | 0.868972 |

Inversion sends R to −R and swaps the two molecular labels. The two channels have different next eigenvalues and split when the in-cell interaction changes. The coincident leading values do not imply that a symmetry makes the whole spectra identical.

## Projection and contour

Recover the physical gap Δ from the symmetrized eigenvector z using the original equation. If P is the pair metric and Γ the vertex, then z = √P Δ and Δ = −Γ √P z / λ on the prescribed parity sector. [The ladder calculation](../ladder.py) verifies the reconstruction. The phase is chosen so that Δ_AB(+x) is positive. The Fourier sum uses exp(+ik·R). An even mesh splits the Nyquist weight equally between the two signs of the displacement on each axis.

For x = kₓ and y = kᵧ, the tutorial's two diagonal hopping entries are 0.095 cos(x). With d = μ − 0.095 cos(x), the upper off-diagonal entry is

```text
h = A + B exp(iy)
A = −0.226 − 0.0438 exp(−ix)
B = −0.0824 − 0.115 exp(ix)
```

Here μ ≈ 0.272014 and d is strictly positive, so only the upper band crosses the chemical potential. The contour has |h| = d. For a given x, solutions exist where 4|AB|² − (d² − |A|² − |B|²)² ≥ 0. This polynomial in cos(x) has one simple root in [−1, 1]. The two branches join at x ≈ ±2.049113 and form one closed contour.

Real hopping gives H(−k) = H(k)*. In the spin-free orbital basis choose the time-reversed partner u₊(−k) = u₊(k)*. Then u₊(k)† Δ(k) u₊(−k)* = tr(P₊(k) Δ(k)), where P₊ is the upper-band projector. Rephasing u₊ and its partner by opposite phases leaves the projection invariant. The singlet projection is real. The plotted triplet projection is divided by i to display its real signed amplitude. Each channel still has an arbitrary overall sign.

## Zero locations and checks

Each row below also has a partner at (−kₓ, −kᵧ). Coordinates are in radians. The absolute slope uses distance along the contour in radians and the normalized gap above.

| Channel | kₓ | kᵧ | Absolute slope | Smallest singular value of Δ |
| --- | ---: | ---: | ---: | ---: |
| Singlet | 1.977847 | −0.787735 | 0.220973 | 0.413238 |
| Singlet | 0.409957 | −2.680586 | 0.800597 | 0.649371 |
| Triplet | 0.746877 | 1.702438 | 0.726467 | 0.780021 |

- The 48², 64² and 79² imaginary-time calculations agree on each coordinate to within 4 × 10⁻¹¹. The 32² calculation agrees within 1.2 × 10⁻⁷. Independent traces using 256 and 2,048 contour intervals bracket the same roots. Analytical tangential derivatives agree with centered differences to within 10⁻⁷.
- [The finite-frequency check](../finite.py) reads each saved H-wave gap, reconstructs its real-space coefficients and aligns the global phase. All ten cases give the same sign-change counts. On the 32² grid, the largest coordinate error versus the 79² imaginary-time reference falls from 3.49 × 10⁻⁴ at 256 frequencies to 2.19 × 10⁻⁵ at 1,024 frequencies. At the latter cutoff both normalized gap vectors are within 1.2 × 10⁻⁵ of the independent 32² solutions.
- To check for missed zeros, [contour.py](contour.py) subdivides the entire momentum square. It uses F = |h|² − d² and a second real function G equal to 2d times the signed projection on F = 0. The latter uses h/d in the off-diagonal entries of the projector, extended off the contour. Both F and G are finite Fourier sums. The sums of absolute Fourier coefficients weighted by powers of the displacement norm bound their derivatives. A box is discarded if a first-order Taylor estimate with a second-derivative bound excludes zero for either function, or if the box lies inside a disk where the joint Jacobian differs from its value at a known crossing by less than the smallest singular value there after scaling. This last condition ensures local injectivity throughout that disk. All boxes resolve by depth 11. This is a floating-point consistency check on the interpolated finite grids, without a rigorous interval or continuum error bound.

[Summary table](data/summary.csv) · [All crossing coordinates](data/roots.csv). Nmat = 0 denotes the independent imaginary-time calculation. The next eigenvalue is recorded only for this calculation. The deviation column gives the norm left after projecting the independent unit vector onto the complex line spanned by the H-wave unit vector.

## Reproduce

Use the environment from the [parent study](../README.md). From the root of the numerical-checks branch, choose a new output folder for each run.

```sh
SC="$PWD/docs/tutorial/Hubbard/SC"
cd benchmarks/two_molecule_pairing/structure
python gaps.py "$SC" quick
python gaps.py "$SC" full --hwave
python verify.py --rerun full
python figure.py "$SC" check.png
```

The first command uses only NumPy and SciPy. The full check also needs H-wave installed from this branch and uses temporary input copies. Matplotlib is needed only for the figure. Run with assertions enabled. The finite runs use the standard corrected susceptibility and pair sums, the same two input files and the same fixed T and V₀ as the independent calculation.
