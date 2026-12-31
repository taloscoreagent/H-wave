# Independent static check on the converged FLEX propagator

`check_dressed.py` uses NumPy and SciPy. It takes the saved normal-state
Green function as input. It independently constructs the static response
and solves the pairing problem. It does not repeat the normal-state
self-consistency loop or validate the frequency-dependent pairing solver.

## Reproduction

From this benchmark directory, after running `solve.py` for a case, set
`WORK` to the same work directory passed to that script. The first command
needs only the two Coulomb input files and `output/green.npz`. The second
also needs `output/chiq.npz`. The third requires the results of
`static_runs.py` for that case. Each accepts multiple run directories
and prints one CSV row per case. Leave Python assertions enabled.

```sh
python check_dressed.py "$WORK/freq64"
python check_dressed.py --chi-tail --check-archive "$WORK/freq64"
python check_dressed.py --compare static/dressed "$WORK/freq64"
```

## Two treatments of the particle-hole bubble

* The default takes the finite Matsubara sum of `-G G / beta`. This
  corresponds to the external `bond_green` run with `bond_coeff_tail=0`.
  With `--compare static/dressed`, the script checks both pole indicators
  against the six-decimal logs, both leading eigenvalues against
  `static/results.json`, and the instantaneous contributions and gap
  vectors against the rounded text files. The gap error is the norm of
  the component orthogonal to the normalized reference after normalizing
  both vectors. It is insensitive to a global complex phase.
* `--chi-tail` tests sensitivity to the treatment of high frequencies.
  For the normal-state choice `coeff_tail=1`, subtract the identity
  divided by `iw` from each Green function and evaluate the finite
  Fourier sum explicitly at imaginary times `j beta / Nmat`. Restore
  the analytic tail of `-1/2` for positive times. At zero, averaging
  over the two sides of the jump adds `beta / (4 Nmat)` to the diagonal
  of the bubble. With `--check-archive` the script compares each dressed
  static response with the active submatrix of the FLEX archive. The
  archive uses the last map's input while the saved Green function
  includes the final update, so small discrepancies are expected. The
  pairing eigenvalues in this mode are an additional static calculation.

Both modes keep all 14 interacting ordered site pairs. Fourier transforms
use explicit phase matrices. The spin and charge indicators are the
largest eigenvalues over momentum of the bare bubble times the spin
vertex or the negative charge vertex. Momenta are in reciprocal lattice
units. The calculation stops for indicators at or above one.

Both modes add the leading omitted `1/w²` term to the pair metric
`P` (`g2_tail=True`). Within each exchange parity, a Cholesky factor
of `P` reduces the eigenproblem to a dense symmetric matrix. The
residual is `norm(V P gap + lambda gap) / norm(gap)` in the full space.
`bare_S` and `bare_T` are instantaneous contributions to the respective
eigenvalues. A signed Rayleigh quotient for each fluctuation block gives
`fl_spin_S/T` and `fl_charge_S/T`. Their sum plus the instantaneous
term must reproduce each eigenvalue within `1e-11`. The dense
implementation targets the small square meshes
and two-orbital density interactions used here.

## Cutoff check at the central model point

For the 8 by 8 mesh at `T=0.150507698714` and `V0=0.37022377432`,
both treatments favor the static singlet. The table gives the signed
difference between the two leading eigenvalues. Each row uses the
normal state converged at that frequency count.

| Nmat | Finite bubble, triplet − singlet | Unit tail, triplet − singlet |
|---:|---:|---:|
| 64 | −0.00137025 | −0.00139199 |
| 128 | −0.00137519 | −0.00138588 |
| 256 | −0.00137743 | −0.00138273 |
| 512 | −0.00137850 | −0.00138114 |

At `Nmat=512`, the finite sum gives the following contributions to
the static eigenvalues. Charge fluctuations provide nearly equal
contributions to the two channels. The spin term accounts for most
of the difference, with the instantaneous term partially offsetting it.

| Contribution | Singlet | Triplet | Triplet − singlet |
|---|---:|---:|---:|
| Instantaneous | −0.00213296 | −0.00169637 | +0.00043659 |
| Spin | +0.00125587 | −0.00054665 | −0.00180252 |
| Charge | +0.13603122 | +0.13601866 | −0.00001256 |
| Total | +0.13515413 | +0.13377564 | −0.00137850 |

Each column uses the eigenvector of its own full static kernel. Removing
an interaction would generally change that eigenvector, so these
numbers describe contributions at the computed modes only.

This control tests whether the treatment of the bubble tail alone changes
the ordering in this static calculation. It does not determine a transition
temperature or establish the symmetry of a real material.
