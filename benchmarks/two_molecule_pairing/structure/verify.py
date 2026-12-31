"""Check the saved tables using the standard library, optionally against a rerun."""
import argparse
import cmath
import csv
import math
from pathlib import Path


def read(folder, name):
    with (folder / (name + ".csv")).open() as stream:
        for row in csv.DictReader(stream):
            key = int(row.pop("L")), int(row.pop("Nmat")), row.pop("channel")
            values = {k: float(v) for k, v in row.items() if v != ""}
            assert all(map(math.isfinite, values.values()))
            yield key, values


def band(r):
    """Evaluate the upper energy and speed directly from the four hopping terms."""
    x, y = r["kx"], r["ky"]
    a = -.0438*cmath.exp(-1j*x)
    b = -.0824*cmath.exp(1j*y)
    c = -.115*cmath.exp(1j*(x+y))
    h = -.226+a+b+c
    vx = -.095*math.sin(x) + abs(h)*(1j*(c-a)/h).real
    vy = abs(h)*(1j*(b+c)/h).real
    assert abs(.095*math.cos(x)+abs(h)-.27201407554) < 1e-9
    assert abs(math.hypot(vx, vy)-r["speed"]) < 1e-9


def verify(folder, allow_quick=False):
    cases = {}
    for key, row in read(folder, "summary"):
        assert key not in cases
        cases[key] = [row]
    grids = {32: (0, 256, 512, 1024), 48: (0, 512, 1024), 64: (0,), 79: (0,)}
    quick = allow_quick and all(key[1] == 0 for key in cases)
    counts = {"singlet": 4, "triplet": 2}
    assert set(cases) == {(n, m, s) for n, cuts in grids.items() for m in cuts
                          for s in counts if not quick or m == 0}
    for key, row in read(folder, "roots"):
        band(row)
        assert row["abs_slope"] > .21 and row["min_gap_singular_value"] > .4
        cases[key].append(row)
    for (n, m, s), rows in cases.items():
        a, *points = rows
        assert len(points) == counts[s] == a["roots"]
        assert a["subdivision_depth"] <= 11 and a["min_radius"] > .01
        assert a["exchange_error"] < 1e-7 and abs(a["abs_overlap"]-.994674) < 1e-5
        assert .83 < a["pm_x_weight"] < .86 and .96 < a["AB_weight"] < .99
        assert abs(a["lambda"]-1) < (.001 if m else 1e-7)
        if m:
            assert "second" not in a and a["deviation"] < 2e-4*(256/m)**2
        else:
            assert .86 < a["second"] < .90 and a["deviation"] < 1e-10
        ref = cases[79, 0, s][1:]
        shift = max(abs(r[k]-t[k]) for r, t in zip(points, ref) for k in ("kx", "ky"))
        assert shift < (4e-4*(256/m)**2 if m else (1.2e-7 if n == 32 else 4e-11))
        half = len(points)//2
        for r, t in zip(points, points[half:]):
            for k, value in r.items():
                sign = -1 if k in ("kx", "ky") else 1
                assert abs(value-sign*t[k]) < 1e-9
    print(f"Verified {len(cases)} modes and {sum(len(v)-1 for v in cases.values())} crossings in {folder}.")
    return cases


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the numerical checks are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", type=Path, help="Also compare a quick or full rerun")
    args = parser.parse_args()
    saved = verify(Path(__file__).resolve().parent / "data")
    if args.rerun:
        for key, rows in verify(args.rerun, allow_quick=True).items():
            for old, new in zip(saved[key], rows):
                assert old.keys() == new.keys()
                for k in old:
                    assert abs(old[k]-new[k]) < 2e-7, (key, k)
        print("Rerun agrees with the saved tables.")
