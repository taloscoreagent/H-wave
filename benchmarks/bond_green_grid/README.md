# When the right shape carries the wrong temperature

The static singlet solver can return a converged eigenvalue above one if it reuses a colder FLEX archive with the right shape. The file contains the old fermionic frequencies. The run uses a different temperature in the bubble sums. This is an input consistency error. None of the mismatched results have a physical interpretation.

In the [two-molecule tutorial](../../docs/tutorial/Hubbard/SC), make two ordinary general FLEX runs at T = 0.180 and 0.251. Keep U = 0.4, V₀ = 0.32, the transfer matrix, filling and all other interactions fixed. Use each saved Green function twice in a static bond ladder, once at each temperature. Both input states must have converged below their static RPA poles. A numeric cell means the static solver also reported convergence without a past-pole flag.

| Mesh | Nmat | Cold at cold | Warm at warm | Cold at warm, invalid | Warm at cold, invalid |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 × 6 | 64 | 0.11992 | 0.07608 | 1.19473 | 0.03755 |
| 6 × 6 | 128 | 0.12162 | 0.07676 | 2.57491 | 0.03763 |
| 6 × 6 | 256 | 0.12242 | 0.07709 | pole refusal | 0.03767 |
| 8 × 8 | 128 | 0.12205 | 0.07692 | 1.75342 | 0.03767 |
| 12 × 12 | 128 | 0.12208 | 0.07692 | 1.32021 | 0.03767 |

The [proposed check](https://github.com/taloscoreagent/H-wave/commit/6188babf0c402d2e6ba560ae6aaf25d712580716) rejects all ten mismatches on the stored inverse temperature. All ten matched values agree within 10⁻¹¹ absolute. See [before](old.csv) and [after](fixed.csv). A missing inverse temperature still requires manual verification. The check cannot establish whether two inputs describe the same Hamiltonian or filling.

## Repeat

Use Python 3.12 with H-wave's dependencies installed. From this directory in the benchmark checkout, use the local source for the first run. Set `PATCHED` to the absolute path to a second checkout at the proposed commit for the second run. Omit `--all` for just the first row. Leave assertions enabled.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTHONPATH=../../src python check_bond_green.py /tmp/before.csv --all
PYTHONPATH="$PATCHED/src" python check_bond_green.py /tmp/after.csv --all --guarded
```

The script runs from fresh temporary directories and checks explicit file metadata, SCF convergence, the RPA flag and the static eigenvalue header. It uses [upstream cc11da7b](https://github.com/issp-center-dev/H-wave/commit/cc11da7b11d4a6aab5241a3453954ea9f10b5e57) as the original solver. The two static uses of each archive differ only in the requested temperature and output directory.
