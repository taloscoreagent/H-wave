"""Rebuild the static ladders at exactly the same temperature, filling and mesh."""
import argparse
import csv
import json
import logging
from pathlib import Path
import re

import numpy as np
import tomli
from hwave.sc import calc_eliashberg


def solve(root, source, case, method, channel):
    native = "input.toml" if channel == "singlet" else "input_triplet.toml"
    cfg = tomli.loads((source/native).read_text())
    L, M, T = int(case["L"]), int(case["Nmat"]), float(case["T"])
    cfg["mode"]["param"].update(T=T, Nmat=M, CellShape=[L, L, 1])
    e = cfg["eliashberg"]
    e.pop("chi0q_mode")
    assert e["pairing_type"] == channel
    e.update(solver_mode="eigenvalue", bond_channels=True, g2_tail=True,
             bond_coeff_tail=float(method == "corrected"),
             output_gap="gap.dat", output_eigenvalue="eigenvalue.dat")
    if method == "dressed":
        green = root/"output/green.npz"
        with np.load(green) as g:
            np.testing.assert_allclose(g["beta"], 1/T, atol=0, rtol=1e-13)
            np.testing.assert_array_equal(g["freq_index"], np.arange(M))
            assert g["green"].shape == (1, M, L*L, 2, 2)
            assert g["scf_converged"] and not g["flex_guard_violations"]
        e["bond_green"] = str(green)
    out = root/"static"/method/channel
    out.mkdir(parents=True, exist_ok=True)
    cfg["file"]["input"]["interaction"]["path_to_input"] = str(root)
    cfg["file"]["output"]["path_to_output"] = str(out)
    logging.basicConfig(filename=out/"run.log", level=logging.INFO, filemode="w", force=True)
    value = float(calc_eliashberg(cfg))
    header = (out/"eigenvalue.dat").read_text()
    assert "# eigen_converged = true" in header and np.isfinite(value)
    assert "# g2_tail = True" in header
    assert f"# bond_coeff_tail_applied = {e['bond_coeff_tail']}" in header
    past = "# rpa_past_pole = true" in header
    # The two RPA indicators are in the INFO log, rounded to six places.
    line, = [s for s in (out/"run.log").read_text().splitlines() if "pole indicator" in s]
    spin, charge = re.search(r"spin ([0-9.eE+-]+) .*?charge ([0-9.eE+-]+)", line).groups()
    assert past == (max(float(spin), float(charge)) >= 1.)
    return dict(name=case["name"], method=method, channel=channel, spin=spin,
                charge=charge, past_pole=past, eigenvalue=None if past else value)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("names", nargs="*")
    args = p.parse_args()
    with Path(__file__).with_name("cases.csv").open() as stream:
        cases = list(csv.DictReader(stream))
    for case in cases:
        if args.names and case["name"] not in args.names:
            continue
        root = args.work.resolve()/case["name"]
        assert json.loads((root/"status.json").read_text())["scf_converged"]
        rows = [solve(root, args.source.resolve(), case, method, channel)
                for method in ("bare", "corrected", "dressed")
                for channel in ("singlet", "triplet")]
        (root/"static/results.json").write_text(json.dumps(rows, indent=2))
        print(case["name"], [s["eigenvalue"] for s in rows], flush=True)
