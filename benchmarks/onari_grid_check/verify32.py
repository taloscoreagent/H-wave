"""Standard-library checks for the L=32 benchmark and optional fresh rerun."""
import argparse
import csv
from math import isfinite
from pathlib import Path


def load(path):
    table = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            r = {k: float(value) for k, value in row.items()}
            assert all(isfinite(x) for x in r.values())
            key = r["nmat"], r["coeff_tail"], r["V"]
            assert key not in table, key
            assert 0 < r["iterations"] <= 1500 and 0 <= r["residual"] < 1e-10
            assert abs(r["bond"] - r["scalar"] - r["difference"]) < 1e-11
            assert abs(r["bond"] - r["instantaneous"] - r["fluctuation"]) < 1e-10
            assert (r["max_im_sigma"] > 1e-8) == (r["violations"] > 0)
            if r["V"] == 0:
                assert abs(r["difference"]) < 1e-12
            if not r["violations"]:
                assert min(r["ratio_spin"], r["ratio_charge"]) > 1e-3
                assert r["multiplicity"] == 2 and r["f_over_p"] > 10
                assert r["instantaneous"] <= 1e-12
            table[key] = r
    return table


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Leave Python assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rerun", nargs="?", type=Path)
    args = p.parse_args()
    saved = load(Path(__file__).with_name("cutoff32.csv"))
    expected = {(n, c, v) for n in [256, 384, 512, 768, 1024]
                for c in (0, 1) for v in (0., .8, 1.2)}
    assert set(saved) == expected
    assert {k for k, row in saved.items() if row["violations"]} == {(256, 0, 1.2)}
    print("Verified 30 archived rows, including one noncausal solution.")
    if args.rerun:
        fresh = load(args.rerun)
        assert set(fresh) == expected
        for key, row in fresh.items():
            if saved[key]["violations"]:
                print(f"Excluded {key} from the physical comparison, "
                      f"new peak Im Sigma = {row['max_im_sigma']:.6g}.")
                continue
            assert not row["violations"], (key, "new causality violation")
            for name in ("bond", "scalar", "max_im_sigma"):
                assert abs(row[name] - saved[key][name]) < 1e-7, (key, name)
        print("All mutually admissible rows agree within 1e-7 absolute.")
