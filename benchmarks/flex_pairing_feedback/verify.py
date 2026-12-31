"""Standard library checks for the published tables or a fresh rerun."""
import argparse
import csv
from math import isclose, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def keys(table, r):
    if table == "static":
        return r["name"], r["method"], r["channel"]
    if table == "dynamic":
        return r["name"], r["channel"]
    return r["run"]


def load(root, name):
    rows = read(root/f"{name}.csv")
    result = {keys(name, r): r for r in rows}
    assert len(result) == len(rows)
    return result


def verify(root):
    cases = {r["name"]: r for r in read(HERE/"cases.csv")}
    s, d, a, b = (load(root, x) for x in ("static", "dynamic", "finite", "tail"))
    assert len(d) == len(cases)*2 and len(s) == len(cases)*6
    assert a.keys() == b.keys() == cases.keys()
    for name, c in cases.items():
        for t in (a[name], b[name]):
            for k in ("L", "Nmat", "T", "V0"):
                assert abs(float(c[k]) - float(t[k])) < 1e-12
            assert max(float(t["spin"]), float(t["charge"])) < 1
            assert abs(float(t["triplet"]) - float(t["singlet"]) - float(t["triplet_minus_singlet"])) < 1e-12
        for channel, x in (("singlet", "S"), ("triplet", "T")):
            r = d[name, channel]
            assert float(r["residual"]) < 10**(-int(c["eps"]))
            assert isfinite(float(r["eigenvalue"]))
            assert 0 <= float(r["odd_all"]) < .5
            odd, even = float(r["odd_norm2_scaled"]), float(r["even_norm2_scaled"])
            assert isclose(odd/(odd+even), float(r["odd_all"]), abs_tol=1e-12)
            assert all(0 <= float(r[k]) <= 1 for k in ("odd_1pair", "odd_2pair", "odd_8pair"))
            for method in ("bare", "corrected", "dressed"):
                z = s[name, method, channel]
                assert z["past_pole"] == "False" and isfinite(float(z["eigenvalue"]))
                assert max(float(z["spin"]), float(z["charge"])) < 1
                if method == "corrected" and name.startswith("tuned"):
                    assert abs(float(z["eigenvalue"]) - 1) < 1e-8
            for t in (a[name], b[name]):
                terms = sum(float(t[k+"_"+x]) for k in ("bare", "fl_spin", "fl_charge"))
                assert abs(terms - float(t[channel])) < 1e-10
                assert float(t["residual_"+x]) < 1e-9
            assert float(a[name]["gap_error_"+x]) < 1e-6
            assert max(float(b[name][k]) for k in ("archive_error_s", "archive_error_c")) < 1e-6
            assert abs(float(a[name][channel]) - float(s[name, "dressed", channel]["eigenvalue"])) < 1e-9
            for pole in ("spin", "charge"):
                assert abs(float(b[name][pole]) - float(r[pole])) <= 1e-6
        if name.startswith("tuned"):
            assert float(d[name, "singlet"]["eigenvalue"]) < float(d[name, "triplet"]["eigenvalue"]) < .1
            assert float(a[name]["triplet_minus_singlet"]) < 0 and float(b[name]["triplet_minus_singlet"]) < 0
    print(f"{len(cases)} normal states, {len(d)} dynamic gaps, {len(s)} static solves verified.")


def compare(root):
    for table, fields in [("dynamic", ("eigenvalue", "odd_all", "odd_1pair", "odd_8pair")),
                          ("static", ("eigenvalue",)), ("finite", ("singlet", "triplet")),
                          ("tail", ("singlet", "triplet"))]:
        old, new = load(HERE/"data", table), load(root, table)
        for key in old:
            for k in fields:
                assert isclose(float(old[key][k]), float(new[key][k]), abs_tol=1e-7), (key, k)
    print("Eigenvalues and selected fractions agree with the published tables within 1e-7.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rerun", nargs="?", type=Path)
    args = p.parse_args()
    verify(HERE/"data")
    if args.rerun:
        verify(args.rerun)
        compare(args.rerun)
