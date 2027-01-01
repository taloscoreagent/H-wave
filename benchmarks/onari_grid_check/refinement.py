"""Run the 512-frequency static study or verify its published results."""
import argparse
import csv
from pathlib import Path
import re
import sys

import refine_fft
import free_series
import numpy as np
from split_tails import check

SOURCE = Path(__file__).resolve().parent
SWEEPS = (16, 24, 32, 48, 72, 96, 120, 144)
WIDTHS = (*range(16, 66, 2), 72, 80, 96, 100, 112, 120, 144, 192)
CASES = [(L, v) for L in WIDTHS for v in ((0., .8, 1.2) if L in SWEEPS else (1.2,))]
COLUMNS = refine_fft.FIELDS + ["mu", "density", "max_im_sigma", "scf_residual", "free",
                              "free_spin_pole", "free_runner_up", "free_residual", "series_bound"]


def combine(work, main, free):
    L, v = int(main["L"]), float(main["V"])
    assert (L, v) == (int(free["L"]), float(free["V"]))
    d = work/f"fix{L}-{v}-512-0-.98"
    status = dict(x.split(" = ", 1) for x in (d/"scf_status.dat").read_text().splitlines()
                  if " = " in x)
    assert status["converged"] == "true"
    log = (d/"run.log").read_text()
    n = float(re.findall(r"FLEX: NCond = ([-\d.eE+]+)", log)[-1])
    return dict(main, mu=free["mu"], density=n/L**2, max_im_sigma=status["sigma_max_im_eigenvalue"],
                scf_residual=status["residual"], free=free["eigenvalue"],
                free_spin_pole=free["spin_pole"], free_runner_up=free["runner_up"],
                free_residual=free["residual"], series_bound=free["series_bound"])


def read(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {(int(x["L"]), float(x["V"])): {k: float(t) for k, t in x.items() if t}
            for x in rows}


def verify(path):
    rows = read(path)
    assert list(rows) == CASES
    expected = read(SOURCE/"refinement.csv")
    bands = read(SOURCE/"reference_tail.csv")
    with (SOURCE/"split_tails.csv").open() as f:
        dense = {(int(x["L"]), float(x["V"]), x["spin_tail"]+x["charge_tail"]+x["pair_tail"]):
                 float(x["eigenvalue"]) for x in csv.DictReader(f)}
    for key, r in rows.items():
        assert set(expected[key]) == set(r) and np.isfinite(list(r.values())).all()
        check(list(r.values()), [expected[key][k] for k in r], 1.e-7)
        check(r["density"], 1.4, 1.e-8)
        assert r["max_im_sigma"] < 0 and 0 <= r["scf_residual"] < 1.e-10
        assert max(r["pole_on"], r["pole_off"], r["free_spin_pole"]) < 1.
        assert max(r["residual"], r["free_residual"]) < 1.e-9
        assert 0 < r["series_bound"] < 1.e-13
        if key in bands:
            check(r["free"], bands[key]["eigenvalue"], 1.e-8)
            for mode, col in (("000", "off"), ("100", "spin_on"), ("111", "all_on")):
                check(r[col], dense[key + (mode,)], 1.e-8)
        if key[1] == 1.2:
            for p in ("box", "peak"):
                a, b = r[p+"_only"], r[p+"_rest"]
                check(r[p+"_share"], .5*(a-r["off"]+r["spin_on"]-b)/(r["spin_on"]-r["off"]))
    for L in SWEEPS:
        for name in ("off", "free", "all_on"):
            assert rows[L, 0.][name] < rows[L, .8][name] < rows[L, 1.2][name]
    print(f"Checked {len(rows)} normal states and {len(WIDTHS)} momentum grids.")


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", type=Path, help="read an existing table instead of solving")
    p.add_argument("--work", type=Path, help="directory for the generated FLEX grids")
    p.add_argument("--generate", action="store_true", help="generate any missing grids")
    args = p.parse_args()
    if args.verify:
        return verify(args.verify)
    if not args.work:
        p.error("specify --work or --verify")
    writer = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
    writer.writeheader()
    for L, v in CASES:
        if args.generate and not (args.work/f"fix{L}-{v}-512-0-.98").exists():
            # Keep the FLEX timing output separate from the CSV.
            import subprocess
            subprocess.run([sys.executable, str(SOURCE/"refine.py"), str(args.work),
                            str(L), "--V", str(v)], stdout=sys.stderr, check=True)
        a = refine_fft.measure(args.work, L, v)
        b = free_series.measure(args.work, L, v)
        writer.writerow(combine(args.work, a, b))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
