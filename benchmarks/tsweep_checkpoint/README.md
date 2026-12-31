# Checkpoint recovery in a three-temperature FLEX sweep

The [script](check_resume.py) solves a one-orbital Hubbard problem with H-wave on a 3 × 3 × 1 grid at T = 4, 3 and 2, using 16 Matsubara frequencies. It runs general FLEX and dynamic singlet Arnoldi with six requested eigenvalues. Each run starts from the preceding temperature's self-energy and gap after the first temperature. The input is the real solver fixture from `tests/test_tsweep_e2e.py`. No solver output is mocked.

All three rungs converge below the static RPA pole. The fresh T = 3 eigenvalue is 0.000834955638. On a copy of the finished sweep, the script introduces **one deliberate defect at a time** at T = 3 and resumes. The 1.5 entry in this table is an intentionally altered summary value. It has no physical meaning.

| Checkpoint at T = 3 | [Upstream cc11da7b](before.csv) | [With the check](after.csv) |
| --- | --- | --- |
| Intact | No reruns | No reruns |
| Gap archive copied from T = 4 | Reused | Recomputed T = 3 and 2 |
| Summary reports 1.5 | Returned 1.5 as OK | Recomputed T = 3 and 2 |
| Truncated leading eigenvalue row | IndexError | Recomputed T = 3 and 2 |
| Truncated sigma file | BadZipFile | Recomputed T = 3 and 2 |
| NaN in final element of sigma | Reused | Recomputed T = 3 and 2 |
| Gap marked unconverged | Reused | Recomputed T = 3 and 2 |

The intact case returns the original summary's six-decimal value 0.000835. For each damaged case the corrected run preserves T = 4, regenerates the next two rungs, and returns the original T = 3 eigenvalue. Its output gap is marked converged at T = 3 and the self-energy is finite. The temperature check applies to the gap's **producing** rung. Warm starts between different temperatures remain intentional. These checks cannot identify all possible changes to input or output arrays.

## Repeat

Use two source checkouts with H-wave's test dependencies installed in the active Python environment. Set `OLD` to [the original checkout](https://github.com/issp-center-dev/H-wave/commit/cc11da7b11d4a6aab5241a3453954ea9f10b5e57) and `NEW` to the checkout with the checkpoint checks. Run from the directory containing this script with Python assertions enabled.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python check_resume.py "$OLD" /tmp/resume-before.csv
python check_resume.py "$NEW" /tmp/resume-after.csv --fixed
```

All calculations run in a temporary directory. The script records the temperatures actually passed to the FLEX solver. The `--fixed` mode also checks the restored outputs and asserts that only the affected suffix was recomputed. To use an installed wheel, add `--installed`. The checkout is still needed for the test fixture.
