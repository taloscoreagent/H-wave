# A negative spin-up charge response below an RPA pole

This check for [H-wave #513](https://github.com/issp-center-dev/H-wave/pull/513) uses a single-band Hubbard model and shows why a negative minimum by itself cannot establish an instability. Reversing a magnetic field changes the sign of the minimum **reported for the spin-up row**. The full charge response stays positive and unchanged at every momentum. This is a diagnostic of a model calculation. It makes no prediction about a material or a superconducting transition.

![Minimum charge responses and maximum RPA indicators across a Zeeman field scan](field.png)

## The dispersive lattice

The hopping terms are those of the [H-wave RPA sample](https://github.com/issp-center-dev/H-wave/tree/cc11da7b11d4a6aab5241a3453954ea9f10b5e57/sample/RPA). We retain only its on-site interaction U = 4 and add a Zeeman term with energies ±h. The dispersion is 2(cos kₓ + cos kᵧ) + cos(kₓ + kᵧ), the chemical potential is −2 and the temperature is 0.2, all in nearest-neighbor hopping units.

| 48 × 48 grid, 512 corrected frequencies | h = +0.8 | h = −0.8 |
| --- | ---: | ---: |
| H-wave minimum of the spin-up row sum | −0.011149603 | +0.180161731 |
| Independent band sum, same quantity | −0.011137187 | +0.180150791 |
| Minimum over q of the full H-wave charge response | +0.202126590 | +0.202126590 |
| Largest longitudinal indicator, direct band sum | 0.72478369 | 0.72478369 |
| Largest transverse indicator, direct band sum | 0.81036369 | 0.81036369 |

The two indicators reach a static random phase approximation (RPA) pole at one. Both stayed below one throughout the sampled fields. The calculation tests the static response in this approximation, without ruling out other phases or instabilities.

[H-wave output summaries](lattice.txt) cover both field directions on 12², 24², 36² and 48² meshes, including a separate 24² calculation with 1024 frequencies. [Independent static results](scan.csv) give 224 mesh and field combinations. On the 24² mesh, the smallest spin-up row sum changes sign between h = 0.26 and 0.28. The finer grids also show a sign change. The quoted interval is the sampling interval on 24² only.

## How the check works

Let a and b be the static bare bubbles for spin up and spin down at the same q. The Hubbard interaction couples opposite spins. Inverting the 2 × 2 density problem gives the response matrix

```text
D = 1 − U² a b
χ = [[a, −U a b], [−U a b, b]] / D
spin-up row sum = a (1 − U b) / D
full charge response = (a + b − 2 U a b) / D
```

For positive a and b, the matrix is positive definite when D is positive. Nevertheless, a spin-up row sum becomes negative once U b exceeds one. This row sum is H-wave’s documented `chi_c_total` convention for a spin-resolved RPA calculation. The full response to a charge field adds both rows. The minimum is taken after the rows are combined at each q.

The independent calculation uses the finite momentum mesh and analytic frequency sums. It averages (f(x) − f(y))/(y − x) over k for band energies x at k and y at k + q, relative to the chemical potential, using f(x)(1 − f(x))/T for degeneracies. The largest longitudinal indicator is max over q of U√(a b). The transverse indicator uses U times the spin-flip bubble. Reversing h swaps a and b and maps one spin-flip bubble to the other at −q. [field_scan.py](field_scan.py) exploits this symmetry for negative fields. [lattice.py](lattice.py) runs both directions separately and compares the full responses with absolute tolerance 10⁻¹².

## Single-site controls

[Ten one-site calculations](atom.txt) compare the reduced and general RPA schemes at U = 1, T = 0.2 and 512 frequencies. Here the analytic bubble is −f′(x) for each spin level.

- At μ = −0.5 and h = +0.5 the susceptibility matrix has eigenvalues 0.03321 and 1.30568. These are eigenvalues of the response itself, distinct from the pole indicators. The denominator D is 0.95844. Its spin-up row sums to −0.00867.
- At μ = −2.5 and h = 0 the uncorrected frequency cutoff gives a negative spin-up row sum. Turning on the high-frequency correction restores the positive sign. The analytic bubble is positive. No sign change in D occurs.
- At μ = h = 0 the spin bubble is 1.25 and D = −0.5625. This control lies beyond a genuine pole of the RPA formula. The warning should remain. A one-site RPA pole does not demonstrate a thermodynamic transition.

## Reproduce

The first two scripts use NumPy and SciPy only for the calculation, plus Matplotlib to draw the figure. The last two additionally require H-wave and write fresh inputs in temporary directories. Tested with [H-wave cc11da7b](https://github.com/issp-center-dev/H-wave/tree/cc11da7b11d4a6aab5241a3453954ea9f10b5e57), Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2 on macOS arm64. No network is needed with dependencies installed.

```sh
python field_scan.py > rerun.csv
python plot_field.py
python reproduce.py
python lattice.py
```

The plot reads the bundled `scan.csv` and `lattice.txt`. Raw H-wave diagnostic wording can differ by revision. All checks compare numbers directly and accept both the original and corrected wording. Running without Python's optimization flag keeps the numerical assertions active.
