"""Check saved results with the standard library, or compare a fresh run."""
import argparse
import csv
import hashlib
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPECTED = {
    "crossing": 7, "components": 12, "thresholds": 40, "dense": 20,
    "finite": 17, "perturb": 10, "sensitivity": 4, "cutoffs": 6,
}


def table(path, name):
    with (path / (name + ".csv")).open() as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for key, value in r.items():
            if key == "channel":
                assert value in ("singlet", "triplet")
            else:
                assert math.isfinite(float(value)), (name, key, value)
                r[key] = float(value)
    if name == "cutoffs":
        # Number of updates may vary with numerical rounding.
        last = {}
        for r in rows:
            key = r["L"], r["Nmat"]
            assert r["step"] == (last[key]["step"] + 1 if key in last else 0)
            last[key] = r
        rows = list(last.values())
        for r in rows:
            del r["step"]
    assert len(rows) == EXPECTED[name], (name, len(rows))
    return rows


def verify(path):
    data = {name: table(path, name) for name in EXPECTED}
    for r in data["crossing"] + data["perturb"]:
        assert max(r["spin"], r["charge"]) < 1
        assert max(abs(r[key]-1) for key in ("singlet", "triplet")) < 1e-8
    for r in data["crossing"]:
        assert abs(r["T"]-.1505077) < 1e-6 and abs(r["V0"]-.3702238) < 1e-6
    for r in data["components"]:
        assert abs(r["bare"]+r["spin"]+r["charge"]-r["eigenvalue"]) < 1e-9
        assert r["runner_up"] < .91
    for r in data["sensitivity"]:
        assert 0 < r["slope_T"] - r["slope_S"] < .001
    values = {}
    for r in data["thresholds"]:
        assert max(r["spin"], r["charge"]) < 1
        assert abs(r[r["channel"]]-1) < 1e-7
        values.setdefault((r["L"], r["V0"]), {})[r["channel"]] = r["T"]
    for (length, v), pair in values.items():
        assert (pair["triplet"]-pair["singlet"])*(v-.370224) > 0, (length, v)
    assert max(r["max_abs_error"] for r in data["dense"]) < 1e-9
    errors = {}
    for r in data["finite"]:
        if r["V0"] in (.32, .35):
            assert r["S_finite"] > 1 > r["T_finite"]
        elif r["V0"] in (.39, .42):
            assert r["T_finite"] > 1 > r["S_finite"]
        elif r["L"] == 32:
            errors[r["Nmat"]] = max(abs(r["delta_S"]), abs(r["delta_T"]))
        assert abs(r["S_ref"] + r["delta_S"] - r["S_finite"]) < 1e-12
        assert abs(r["T_ref"] + r["delta_T"] - r["T_finite"]) < 1e-12
    for n in (256, 512, 1024):
        assert 3.9 < errors[n] / errors[2*n] < 4.1
    difference = {}
    for r in data["cutoffs"]:
        assert max(abs(r["singlet"]-1), abs(r["triplet"]-1)) < 2e-9
        ref = next(q for q in data["crossing"] if q["L"] == r["L"])
        difference[r["L"], r["Nmat"]] = ref["V0"]-r["V0"]
        assert 0 < ref["T"]-r["T"] < 5e-6
    for n in (256, 512, 1024):
        assert 3.9 < difference[32, n]/difference[32, 2*n] < 4.1
    print(f"Verified {sum(EXPECTED.values())} cases from {path}.")
    return data


def compare(new, old):
    for name, rows in new.items():
        for left, right in zip(rows, old[name]):
            assert left.keys() == right.keys()
            for key, x in left.items():
                y = right[key]
                if key == "channel":
                    assert x == y
                else:
                    # Finite differences amplify round-off in the sensitivities.
                    tol = 2e-5 if name == "sensitivity" else 2e-7
                    assert math.isclose(x, y, abs_tol=tol, rel_tol=tol), (name, key, x, y)
    print("Rerun agrees with the saved tables.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the numerical checks are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="Check the original SC directory")
    parser.add_argument("--rerun", type=Path, help="Compare eight regenerated tables")
    args = parser.parse_args()
    if args.inputs:
        for line in (HERE / "inputs.sha256").read_text().splitlines():
            digest, name = line.split()
            assert hashlib.sha256((args.inputs / name).read_bytes()).hexdigest() == digest, name
        print("All six tutorial inputs match.")
    saved = verify(HERE / "data")
    if args.rerun:
        compare(verify(args.rerun), saved)
