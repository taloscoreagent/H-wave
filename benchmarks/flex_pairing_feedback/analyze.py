"""Validate run metadata, frequency parity, cutoff controls and independent ladders."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

import check_dressed


def sq(x):
    return np.vdot(x, x).real


def parity(gap, eta, stored):
    # P exchanges orbitals and reflects momentum. Q reverses Matsubara frequency.
    L, M = gap.shape[2], gap.shape[-1]
    minus = (-np.arange(L)) % L
    pg = gap.swapaxes(0, 1).take(minus, axis=2).take(minus, axis=3)
    assert np.sqrt(sq(gap - eta*pg[..., ::-1]) / sq(gap)) < 1e-10
    assert abs(sq(gap) - 1) < 1e-10
    for k in (-1, 1):
        for w in (-1, 1):
            sector = (gap + k*pg + w*(gap + k*pg)[..., ::-1]) / 4
            key = ("even" if k == 1 else "odd") + "_k_" + ("even" if w == 1 else "odd") + "_w"
            assert abs(stored[key] - sq(sector)) < 1e-11
    assert stored["even_k_even_w" if eta == 1 else "odd_k_even_w"] > .5

    odd = (gap - gap[..., ::-1]) / 2
    row = {"odd_all": sq(odd)}
    mid = M // 2
    for n in (1, 2, 8):
        window = slice(mid-n, mid+n)
        row[f"odd_{n}pair"] = sq(odd[..., window])/sq(gap[..., window])
    # One common scale (lowest pair norm squared) across all frequencies.
    base = sq(gap[..., mid-1:mid+1])
    row.update(odd_norm2_scaled=sq(odd)/base, even_norm2_scaled=sq(gap-odd)/base,
               edge_norm2_scaled=(sq(gap[..., 0]) + sq(gap[..., -1]))/base)
    return row


def dynamic(root, case):
    L, M, T = int(case["L"]), int(case["Nmat"]), float(case["T"])
    cfg = json.loads((root/"settings.json").read_text())
    p, e = cfg["mode"]["param"], cfg["eliashberg"]
    assert p["T"] == T and p["Nmat"] == M and p["CellShape"] == [L, L, 1]
    assert p["EPS"] == int(case["eps"]) and e["num_eigenvalues"] == int(case["nev"])
    assert p["longitudinal_bond_half_grid"] == bool(int(case["half_grid"]))
    assert str(e.get("spectral_shift", "auto")) == case["shift"]
    status = json.loads((root/"status.json").read_text())
    assert status["scf_converged"] and not status["rpa_past_pole"]
    poles = re.findall(r"RPA pole indicator \(final map\).*?: spin ([0-9.eE+-]+) .*?charge ([0-9.eE+-]+)",
                       (root/"normal.log").read_text())
    (spin, charge), = poles
    scf = dict(s.split(" = ", 1) for s in (root/"output/scf_status.dat").read_text().splitlines()
               if " = " in s)
    assert scf["converged"] == "true" and float(scf["residual"]) < 10**(-p["EPS"])
    with np.load(root/"output/green.npz") as green:
        assert green["flex_guard_violations"] == 0 and abs(green["hf_density_error"]) < 1e-8
        assert green["scf_iterations"] == status["scf_iterations"]
    for channel, eta in (("singlet", 1), ("triplet", -1)):
        with np.load(root/f"output/eliashberg_bond_{channel}.npz") as z:
            assert z["scf_converged"] and z["eigen_converged"]
            assert z["sector_selection"] == "channel" and z["pairing_type"] == channel
            assert z["T"] == T and z["matsubara_basis"] == "uniform"
            assert z["bond_parity_leakage"] < 1e-10
            gap = z["gap"]
            assert gap.shape == (2, 2, L, L, 1, M)
            np.testing.assert_allclose(z["iomega"], (2*np.arange(M)+1-M)*np.pi*T)
            stored = dict(zip(z["gap_sector_labels"], z["gap_sector_weights"]))
            row = dict(name=root.name, channel=channel, iterations=status["scf_iterations"],
                       residual=scf["residual"], spin=spin, charge=charge,
                       eigenvalue=float(z["eigenvalue"]), selection=str(z["eigenvalue_selection"]))
            assert np.isfinite(row["eigenvalue"])
            yield dict(row, **parity(gap, eta, stored))


def save(out, name, rows):
    with (out/f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def overlap(work, name, channel):
    # Compare directions modulo a complex phase on the 16 common frequencies.
    def vec(key):
        with np.load(work/key/f"output/eliashberg_bond_{channel}.npz") as z:
            gap = z["gap"]
            mid = gap.shape[-1]//2
            x = gap[..., mid-8:mid+8].ravel()
            return x / np.linalg.norm(x)
    return abs(np.vdot(vec(name), vec("freq512")))


def collect(work, out):
    with Path(__file__).with_name("cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    dyn, static, finite, tails = [], [], [], []
    for case in cases:
        root = work/case["name"]
        dyn.extend(dynamic(root, case))
        rows = json.loads((root/"static/results.json").read_text())
        assert len(rows) == 6 and all(r["name"] == root.name and not r["past_pole"] for r in rows)
        if root.name.startswith("tuned"):
            for r in rows:
                if r["method"] == "corrected":
                    assert abs(r["eigenvalue"] - 1) < 1e-8
        if case["L"] == "8" and case["T"] == "0.150507698714" and case["V0"] == "0.37022377432":
            for d in dyn[-2:]:
                d["overlap16"] = overlap(work, root.name, d["channel"])
                assert d["overlap16"] > .99
        else:
            for d in dyn[-2:]:
                d["overlap16"] = None
        static.extend(rows)
        a = check_dressed.solve(root, compare="static/dressed")
        b = check_dressed.solve(root, chi_tail=True, check_archive=True)
        assert abs(a["V0"] - float(case["V0"])) < 1e-13
        for x in ("spin", "charge"):
            assert abs(b[x] - float(dyn[-1][x])) <= 1e-6
        finite.append(a)
        tails.append(b)
        print(root.name, *(round(r["eigenvalue"], 9) for r in dyn[-2:]), flush=True)
    results = {(d["name"], d["channel"]): d for d in dyn}
    for name, ref, tol in [("shift", "freq64", 1e-10), ("full", "freq64", 1e-10),
                           ("tight", "freq128", 1e-7)]:
        for mode in ("singlet", "triplet"):
            for key in ("eigenvalue", "odd_all", "odd_1pair"):
                assert abs(results[name, mode][key] - results[ref, mode][key]) < tol
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("dynamic", dyn), ("static", static), ("finite", finite), ("tail", tails)]:
        save(out, name, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    collect(args.work.resolve(), args.out)
