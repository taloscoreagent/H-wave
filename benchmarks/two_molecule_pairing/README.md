# Competing pairing thresholds in the two-molecule Hubbard example

**The static bond calculation has a local crossing near V₀ = 0.37022 and T = 0.15051.** At this point the leading singlet and triplet eigenvalues both reach one. The thresholds are very close and depend on the Hamiltonian. The scripts here provide a numerical benchmark for [H-wave #512](https://github.com/issp-center-dev/H-wave/pull/512) and the [tutorial review](https://github.com/issp-center-dev/H-wave/issues/483).

![Thresholds and the difference between triplet and singlet temperatures](data/thresholds.png)

[Gap patterns at the common threshold](structure/README.md) compare the projected sign changes of the two leading modes. [Self-consistent follow-up](../flex_pairing_feedback/README.md) tests whether the static crossing persists when the electronic propagator and pairing interaction depend on frequency.

## Meaning and limitations

Use the [tutorial inputs at cc11da7b](https://github.com/issp-center-dev/H-wave/tree/cc11da7b11d4a6aab5241a3453954ea9f10b5e57/docs/tutorial/Hubbard/SC). Keep the bare dispersion, U = 0.4, filling = 0.75 and the two distinct molecular sites. V₀ denotes **only** the two directed R = 0 entries in `coulombinter.dat`, both 0.32 in the sample. Other interactions stay fixed. The unit cell is the one supplied in the tutorial. All temperatures and couplings use the model's energy units.

At each V₀, solve λ = 1 in each parity sector of the static, linearized normal-state equation. The higher of the two nearby roots gives the first of these thresholds on cooling along the branch studied. The lower root simply continues the normal-state calculation. Nothing here establishes a second transition, coexistence, a material's critical temperature or pressure dependence. The search is local and does not exclude other instabilities.

| V₀ | Singlet T | Triplet T | Higher threshold |
| ---: | ---: | ---: | --- |
| 0.320 | 0.11224190 | 0.11195996 | Singlet |
| 0.350 | 0.13672699 | 0.13669492 | Singlet |
| 0.370 | 0.15036276 | 0.15036256 | Singlet |
| 0.371 | 0.15100933 | 0.15101003 | Triplet |
| 0.390 | 0.16281331 | 0.16282535 | Triplet |
| 0.420 | 0.18005431 | 0.18007275 | Triplet |

These [48 × 48 mesh values](data/thresholds.csv) retain digits to show the small differences. A separate calculation at fixed T = 0.12 changes the ranking near V₀ = 0.1744 with both λ around 0.15. That comparison asks a different question.

**Sensitivity is important.** At the simultaneous root, the static charge indicator is 0.98907, close to a pole at one. The spin indicator is 0.55831. The [local slopes](data/sensitivity.csv) dT/dV₀ are about 0.64735 and 0.64828, so the two curves cross at a shallow angle. At fixed U, changing the filling from 0.748 to 0.752 shifts the [computed intersection](data/perturb.csv) from V₀ ≈ 0.3613 to 0.3791. At fixed filling, changing U from 0.395 to 0.405 moves it from about 0.3633 to 0.3773. The numerical precision below describes this specific model. A bare static RPA ladder omits dynamical pairing and self-consistent feedback.

## Independent calculation

[ladder.py](ladder.py) uses NumPy and SciPy, without importing H-wave. It expands the 12 directed intersite rows and the two on-site repulsions into 14 active particle-hole channels. The active channels are the directed pairs with nonzero density interaction in the real-space model. Translational symmetry reduces the ladder to 14 × 14 matrices at each momentum.

1. Diagonalize the transfer matrix and solve for the chemical potential at the requested filling. Form the positive imaginary-time propagator factor exp(−τE)/(1 + exp(−βE)) for energies relative to μ. A Gauss–Legendre integral of two factors at τ and β − τ gives the static particle-hole bubble. Two factors at τ give the pair metric. This avoids a Matsubara cutoff.
2. In the directed-pair basis let S be diagonal in the interaction strengths. The direct density coupling acts on the two on-site rows. The charge matrix C is twice that direct coupling minus S. For A = S or −C, solve for F(A) = (I − Aχ₀)⁻¹ Aχ₀A. The largest real eigenvalue of Aχ₀ is the pole indicator. A final root requires both indicators below one.
3. Scatter an incoming pair (k,l) to (i,j) through the directed bonds (i,k) and (l,j). Add (½ + η) F(S) − ½ F(−C) to the bare density interaction, with η = +1 for singlet and −1 for triplet. Use the positive square root of the pair metric on both sides of the negative vertex. Project onto the exchange parity, solve the real symmetric eigenproblem and check the residual and parity.
4. [study.py](study.py) solves both λ = 1 equations together and then brackets each channel separately at fixed V₀. [perturb.py](perturb.py) resolves the simultaneous root after small changes of U or filling.

[Rayleigh contributions](data/components.csv) at the simultaneous root on a 64 × 64 grid explain why the two results are so close.

| Channel | Bare | Spin fluctuations | Charge fluctuations | Sum |
| --- | ---: | ---: | ---: | ---: |
| Singlet | −0.006579 | +0.005141 | +1.001438 | 1.000000 |
| Triplet | −0.006544 | −0.002780 | +1.009324 | 1.000000 |

Each row uses the same normalized gap for its three contributions. They are expectation values on that gap. The next eigenvalues in the two sectors are about 0.8924 and 0.8690.

## Numerical checks

- [Grid and quadrature](data/crossing.csv) cover 24² to 96² momenta and 20 to 32 time nodes. From 48² through 96², both coordinates of the intersection agree within 10⁻¹⁰. Separate odd grids of 47², 63² and 79² also give both eigenvalues within 10⁻⁹ of one at the same point.
- [dense_check.py](dense_check.py) constructs the finite real-space Hamiltonian and the ladder without Fourier transforms. It evaluates frequency sums from band energies with the derivative limit at degeneracies. Across [20 small rectangular and square cases](data/dense.csv), the largest absolute discrepancy in μ, both pole indicators or either eigenvalue was below 1.4 × 10⁻¹³. These two implementations share model and ladder assumptions.
- [finite.py](finite.py) runs the unmodified H-wave solver with both tail corrections. Its [34 solves](data/finite.csv) use fresh temporary inputs. At the reported intersection on a 32² grid, the larger absolute discrepancy in λ relative to the independent solution at the same grid size falls from 6.07 × 10⁻⁴ at 256 frequencies to 9.48 × 10⁻⁶ at 2,048. Each doubling reduces it about fourfold. A tiny splitting at the nominal crossing in a finite-frequency run is therefore unsafe to interpret on its own.
- On 48² with 512 corrected frequencies, V₀ = 0.35 and T = 0.13671 give λS = 1.00146 and λT = 0.99900. V₀ = 0.39 and T = 0.16282 give λS = 0.99949 and λT = 1.00066. Both signs agree with the independent calculation.

### Direct H-wave roots

[finite_root.py](finite_root.py) also re-solves the two equations with H-wave itself at each cutoff. It starts from the independent root and uses the local Jacobian as a fixed preconditioner. Each update uses fresh H-wave eigenvalues, with a stopping tolerance of 2 × 10⁻⁹ on the larger absolute residual. The [iteration history](data/cutoffs.csv) records every step, including a 48² comparison at 512 and 1,024 frequencies.

| Frequencies, 32² mesh | T | V₀ |
| ---: | ---: | ---: |
| 256 | 0.15050382 | 0.37020736 |
| 512 | 0.15050673 | 0.37021967 |
| 1,024 | 0.15050746 | 0.37022275 |
| 2,048 | 0.15050764 | 0.37022352 |
| Independent time integral | 0.15050770 | 0.37022378 |

## Reproduction

The [saved tables](data) can be checked with `python verify.py` using only the standard library. For a full rerun, use a fresh environment at the root of this fork branch. The H-wave source and sample inputs match upstream commit `cc11da7b11d4a6aab5241a3453954ea9f10b5e57`. The benchmark scripts are separate from the package. Use normal Python with assertions enabled. The output directory `rerun` must be new.

```sh
python -m pip install . matplotlib
SC="$PWD/docs/tutorial/Hubbard/SC"
cd benchmarks/two_molecule_pairing
python verify.py --inputs "$SC"
python study.py "$SC" rerun
python dense_check.py "$SC" > rerun/dense.csv
python perturb.py "$SC" > rerun/perturb.csv
python finite.py "$SC" > rerun/finite.csv
python finite_root.py "$SC" > rerun/cutoffs.csv
python verify.py --inputs "$SC" --rerun rerun
python figure.py rerun
```

Only the two finite-frequency checks import H-wave. The figure requires Matplotlib. For a quick independent calculation with NumPy and SciPy, run just `python dense_check.py "$SC"` in this folder. The dense matrices are limited to 3–6 cells per axis. The larger calculations use CPU and single-threaded BLAS. Tested on macOS arm64 with Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. The [input checksums](inputs.sha256) identify the files used.
