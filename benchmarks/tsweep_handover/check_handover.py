"""Check ordinary, non-resume FLEX sweeps against identical inputs in empty directories."""
import argparse
import copy
import csv
import logging
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"


def configure(base, case):
    cfg = copy.deepcopy(base)
    cfg["mode"]["param"]["filling"] = 0.23
    out = cfg["file"]["output"]
    eli = cfg["eliashberg"]
    if case in ("rename_chi_s", "rename_chi", "rename_all", "matched"):
        out["chiq_s"] = "fresh_s"
    if case in ("rename_chi", "rename_all", "matched"):
        out["chiq_c"] = "fresh_c"
    if case in ("rename_all", "matched"):
        out["green"] = "fresh_g"
    if case == "matched":
        eli.update(flex_chi_s="fresh_s.npz", flex_chi_c="fresh_c.npz", flex_green="fresh_g.npz")
    if case == "omit_green":
        del out["green"]
    if case == "omit_chi0q":
        del out["chi0q"]
    if case == "zero_steps":
        cfg["mode"]["param"]["IterationMax"] = 0
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path, help="H-wave source checkout including tests")
    p.add_argument("csv", type=Path)
    p.add_argument("--installed", action="store_true", help="use installed H-wave instead of src/")
    args = p.parse_args()
    sys.path.insert(0, str(args.checkout.resolve()))
    if not args.installed:
        sys.path.insert(0, str(args.checkout.resolve() / "src"))
    from tests.test_tsweep_e2e import _tsweep_base
    import hwave.tsweep as ts

    logging.disable(logging.WARNING)
    with args.csv.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["frequency", "mode", "case", "directory", "status", "T", "steps", "lambda"])
        for freq, mode in (("dynamic", "flex"), ("static", "flex"), ("static", "load")):
            with TemporaryDirectory() as work:
                root = Path(work)
                cfg = _tsweep_base(root, [4., 3.], run_eli=True)
                cfg["mode"]["calc_scheme"] = "general"
                cfg["mode"]["param"]["CellShape"] = [3, 3, 1]
                output = cfg["file"]["output"]
                if mode == "flex":
                    output.update(chiq_s="chiq_s", chiq_c="chiq_c", green="green")
                    cases = ["default", "matched", "rename_chi_s", "rename_chi",
                             "rename_all", "omit_green", "zero_steps"]
                else:
                    output.update(chi0q="chi0q")
                    cases = ["default", "omit_chi0q", "zero_steps"]
                cfg["eliashberg"] = dict(frequency=freq, chi0q_mode=mode, pairing_type="singlet",
                                          num_eigenvalues=6, eigenvalue_method="arnoldi")
                cfg["continuation"]["output_dir"] = "prior"
                prior = ts.run(cfg, base_dir=work)
                if len(prior) != 2 or any(r["status"] != "ok" for r in prior):
                    raise RuntimeError("Reference run failed")
                writer.writerow([freq, mode, "prior", "empty", "ok", 3.,
                                 prior[1]["flex_iter"], prior[1]["re"]])
                for case in cases:
                    for folder in ("empty", "reused"):
                        current = configure(cfg, case)
                        name = case + "_" + folder
                        current["continuation"]["output_dir"] = name
                        if folder == "reused":
                            shutil.copytree(root / "prior", root / name)
                        try:
                            rows = ts.run(current, base_dir=work, resume=False)
                        except ValueError as err:
                            print(freq, mode, case, folder, str(err), file=sys.stderr)
                            writer.writerow([freq, mode, case, folder, "ValueError", "", "", ""])
                            if case in ("default", "matched"):
                                raise
                            continue
                        r = rows[-1]
                        writer.writerow([freq, mode, case, folder, r["status"], r["T"],
                                         r["flex_iter"], r["re"] if math.isfinite(r["re"]) else ""])
                        if case in ("default", "matched"):
                            if len(rows) != 2 or any(row["status"] != "ok" for row in rows):
                                raise RuntimeError("Matched output did not converge")
                            if case == "default" and folder == "empty":
                                expected = r["re"]
                            if not math.isclose(r["re"], expected, abs_tol=1e-10, rel_tol=1e-7):
                                raise RuntimeError("Matched output changed the result")


if __name__ == "__main__":
    main()
