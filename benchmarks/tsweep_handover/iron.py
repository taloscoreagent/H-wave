"""Check that changing the output names cannot silently change a fresh curve."""
import argparse
import csv
import logging
from pathlib import Path
import shutil
import sys
import tempfile
import tomllib

from hwave import tsweep


def run(model, L, M, freq, writer):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for case in ("original", "reference", "stale_chi", "stale_all", "matched"):
            cfg = tomllib.loads((model / "input.toml").read_text())
            cfg["mode"]["calc_scheme"] = "general"
            cfg["mode"]["param"].update(CellShape=[L, L, 1], Nmat=M,
                                        filling=0.50 if case == "original" else 0.42)
            cfg["file"]["input"]["path_to_input"] = str(model)
            cfg["file"]["input"]["interaction"]["path_to_input"] = str(model)
            eli = cfg["eliashberg"] = dict(frequency=freq, chi0q_mode="flex", pairing_type="singlet",
                                           num_eigenvalues=6, eigenvalue_method="arnoldi")
            cfg["continuation"] = dict(temperatures=[0.25, 0.2], seed_gap=False, output_dir=case)
            out = cfg["file"]["output"]
            if case in ("stale_chi", "stale_all", "matched"):
                shutil.copytree(root / "original", root / case)
                out.update(chiq_s="s_new", chiq_c="c_new")
            if case in ("stale_all", "matched"):
                out.update(green="g_new")
            if case == "matched":
                eli.update(flex_chi_s="s_new.npz", flex_chi_c="c_new.npz", flex_green="g_new.npz")
            try:
                rows = tsweep.run(cfg, base_dir=directory)
            except ValueError as exc:
                if not case.startswith("stale") or "flex_chi_s" not in str(exc):
                    raise
                writer.writerow((L, M, freq, case, "preflight", "", "", "", ""))
                continue
            assert len(rows) == 2
            for row in rows:
                assert row["status"] == "ok" and row["rpa_past_pole"] == 0
                writer.writerow((L, M, freq, case, row["status"], row["T"], row["flex_iter"],
                                 row["rpa_past_pole"], row["re"]))
            if case == "reference":
                reference = [r["re"] for r in rows]
            if case == "matched":
                for r, value in zip(rows, reference, strict=True):
                    assert abs(r["re"] - value) < 1.e-9


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    logging.disable(logging.WARNING)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.out.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("L M frequency case result T steps pole eigenvalue".split())
        for L, M in ((4, 32), (8, 64)):
            for frequency in ("static", "dynamic"):
                run(args.model.resolve(), L, M, frequency, writer)
                stream.flush()
