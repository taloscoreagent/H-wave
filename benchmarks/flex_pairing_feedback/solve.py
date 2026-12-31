"""Run independent full FLEX and pairing calculations, one per row of cases.csv."""
import os
for variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from contextlib import chdir
import csv
import json
import logging
from pathlib import Path
import time

import tomli
from hwave.qlms import run


def load_case(name):
    with Path(__file__).with_name("cases.csv").open() as stream:
        return next(r for r in csv.DictReader(stream) if r["name"] == name)


def normal_state(source, dest, case):
    config = tomli.loads((source/"input.toml").read_text())
    config["mode"].update(mode="FLEX", calc_scheme="general")
    p = config["mode"]["param"]
    assert p["orbital_site"] == [0, 1] and p["filling"] == .75
    L = int(case["L"])
    p.update(CellShape=[L, L, 1], T=float(case["T"]), Nmat=int(case["Nmat"]),
             EPS=int(case["eps"]), IterationMax=80, Mix=.35, mixing_scheme="anderson",
             anderson_depth=8, flex_hartree_fock=True, coeff_tail=1.,
             longitudinal_bond_channels=True, longitudinal_bond_pairing="both",
             longitudinal_bond_half_grid=bool(int(case["half_grid"])),
             longitudinal_bond_memory_cap_gb=4.)
    e = dict(solver_mode="eigenvalue", frequency="dynamic", num_eigenvalues=int(case["nev"]),
             eigenvalue_method="arnoldi")
    if case["shift"] != "auto":
        e["spectral_shift"] = float(case["shift"])
    config["eliashberg"] = e
    config["file"]["output"] = dict(path_to_output="output", green="green",
                                    sigma="sigma", chiq="chiq", energy="energy.dat")
    dest.mkdir(parents=True)
    with chdir(dest):
        for name in ("geom.dat", "transfer.dat", "coulombintra.dat", "coulombinter.dat"):
            raw = (source/name).read_text()
            if name == "coulombinter.dat":
                assert raw.count("0.320000000000") == 2
                raw = raw.replace("0.320000000000", f"{float(case['V0']):.15f}")
            Path(name).write_text(raw)
        Path("settings.json").write_text(json.dumps(config, indent=2))
        logging.basicConfig(level=logging.INFO, filename="normal.log")
        start = time.perf_counter()
        result = run(input_dict=config)
        assert result["scf_converged"] and result["rpa_past_pole"] is False
        result["seconds"] = time.perf_counter()-start
        Path("status.json").write_text(json.dumps(result, indent=2))
        print(case["name"], result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="H-wave docs/tutorial/Hubbard/SC")
    parser.add_argument("work", type=Path)
    parser.add_argument("name", help="One name in cases.csv")
    args = parser.parse_args()
    normal_state(args.source.resolve(), args.work.resolve()/args.name, load_case(args.name))
