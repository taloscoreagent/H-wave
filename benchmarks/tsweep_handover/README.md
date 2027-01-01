# Which FLEX files supplied a fresh pairing sweep?

An otherwise identical fresh calculation can report a different eigenvalue simply because an earlier sweep used the same directory. This example compares empty and previously populated directories. It never enables resume, edits a saved array or fabricates a checkpoint.

## Model and procedure

[check_handover.py](check_handover.py) uses the small Hubbard model from H-wave's own [end-to-end test](../../tests/test_tsweep_e2e.py). It runs general FLEX and singlet pairing at T = 4 then T = 3, using a 3 × 3 × 1 grid, Nmat = 16, U = 4, 30 maximum iterations, EPS = 6 and no gap seeding.

1. Generate a two-temperature sweep with the filling parameter set to 0.5.
2. Change the filling parameter to 0.23. Run once in a new directory and once in a separate copy of the original directory. Both runs use the same inputs and start at T = 4.
3. Repeat with new output names, omitted outputs and zero iterations. The matched control sets the corresponding Eliashberg input names too.

## Results on [cc11da7b](https://github.com/issp-center-dev/H-wave/commit/cc11da7b11d4a6aab5241a3453954ea9f10b5e57)

The [table](before.csv) records the last temperature reached. A solver error at T = 4 ends the sweep before T = 3. A ValueError before the sweep leaves the temperature field empty. These are the reported leading eigenvalues at T = 3.

| Pairing path and change | Empty directory | Reused directory |
|---|---:|---:|
| Dynamic FLEX, default names | 0.000244173 | 0.000244173 |
| Dynamic FLEX, matched new names | 0.000244173 | 0.000244173 |
| Dynamic FLEX, rename only the spin output | error | 0.000870890 |
| Dynamic FLEX, rename both susceptibility outputs | error | 0.000798941 |
| Dynamic FLEX, rename both susceptibilities and Green output | ValueError | 0.000834956 |
| Static FLEX, default names | 0.000266249 | 0.000266249 |
| Static FLEX, matched new names | 0.000266249 | 0.000266249 |
| Static FLEX, rename both susceptibility outputs | error | 0.001610160 |
| Static FLEX, omit the Green output | 0.000279995 | 0.000275985 |
| Static load, omit the bubble output | error | 0.001693290 |

All the finite entries in this table had status `ok`. When all three outputs changed names without matching inputs, the dynamic solver recovered the exact prior value at the old filling, despite the new FLEX run converging. The static FLEX solver can fall back to a bare Green function if the file is absent. This explains how two successful calculations with the Green output omitted can follow different paths. With zero steps, plain FLEX writes no new susceptibilities or Green function. The reused directory still produced finite values with status `not_converged`.

These deliberately inconsistent cases test file handling. Their eigenvalues have no physical interpretation.

## Reproduction

Use a checkout with its test dependencies. Run from this directory, passing the checkout to test and a new output file.

```sh
python check_handover.py ../.. /tmp/hwave-handover.csv
```

To compare another version, pass its checkout in place of `../..`. The optional `--installed` flag uses the installed package with the specified checkout's fixtures. Error diagnostics are expected for the deliberately mismatched inputs. The script checks that both matched and default names reproduce the same fresh result, and that those controls complete both temperatures. All solver output goes to temporary directories.

## After the change

The [same 37 runs](after.csv) with the [proposed change](https://github.com/taloscoreagent/H-wave/commit/1e3115f5e00f8f741526cc77a582ca99e81b5c0c) produce 14 successful results and 23 preflight refusals. Nine of the refusals used to report an apparently successful result with unintended files. Three others used to report an eigenvalue despite zero FLEX iterations. A static calculation with no Green output and no Green file can still use its bare fallback. An existing file at a default name now needs an explicit request when the rung does not produce it. An explicit request records the user's intent. It cannot certify how that file was generated.

## Two-orbital control

[iron.py](iron.py) repeats the test on the two-orbital iron tutorial model. Each trial starts with its **own** copy of a previously completed sweep. Only the filling parameter changes from 0.50 to 0.42 in the model. The FLEX calculation converged below the static pole for every row that reached the pairing solve. The table gives the singlet result at T = 0.20 after cooling from 0.25. Both runs use general FLEX, no gap seed and six requested eigenvalues.

| Grid, Nmat | Pairing | Fresh reference | Only χ files stale | χ and Green stale | Names matched |
|---|---|---:|---:|---:|---:|
| 4 × 4, 32 | Static | 0.007488 | 0.010606 | 0.026312 | 0.007488 |
| 4 × 4, 32 | Dynamic | 0.003684 | 0.003868 | 0.014333 | 0.003684 |
| 8 × 8, 64 | Static | 0.008232 | 0.013532 | 0.018699 | 0.008232 |
| 8 × 8, 64 | Dynamic | 0.005570 | 0.006571 | 0.010885 | 0.005570 |

In the [original runs](iron-before.csv), replacing both the spin and charge output names without changing the input names mixed old susceptibilities with a fresh propagator. Renaming the Green output too reproduced the *entire earlier curve*. The [patched runs](iron-after.csv) refuse all eight mismatches. Matching the names recovers both temperatures of every reference to within 10⁻⁹. These coarse meshes test file handling only.

Run the script with Python 3.11 or later in the checkout to test. Give it a new output filename.

```sh
PYTHONPATH=src python benchmarks/tsweep_handover/iron.py docs/en/source/flex/sample/iron_2orb /tmp/hwave-iron.csv
```

For the patched version, set `PYTHONPATH` to the patched checkout's absolute `src` directory and keep the script and model paths as above.
