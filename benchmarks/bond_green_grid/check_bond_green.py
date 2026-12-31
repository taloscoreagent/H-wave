"""Check two independent FLEX archives against both temperatures on the same mesh."""
import argparse
import csv
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tomli
from hwave.qlms import run
from hwave.sc import calc_eliashberg


def compare(source, root, L, M, guarded):
    def config(temp, out):
        cfg = tomli.loads((source/"input.toml").read_text())
        cfg["mode"]["param"].update(T=temp, CellShape=[L, L, 1], Nmat=M)
        cfg["file"]["input"]["interaction"]["path_to_input"] = str(source)
        cfg["file"]["output"]["path_to_output"] = str(out)
        return cfg

    cold, warm = .180, .251
    files = {}
    for temp in (cold, warm):
        path = root/str(temp)
        cfg = config(temp, path)
        del cfg["eliashberg"]
        cfg["mode"].update(mode="FLEX", calc_scheme="general")
        cfg["mode"]["param"].update(IterationMax=200, Mix=.2, EPS=7)
        cfg["file"]["output"].update(green="green", sigma="sigma")
        result = run(input_dict=cfg)
        assert result["scf_converged"] and not result["rpa_past_pole"]
        files[temp] = path/"green.npz"
        with np.load(files[temp]) as z:
            assert z["green"].shape == (1, M, L*L, 2, 2)
            np.testing.assert_allclose(z["beta"], 1/temp, atol=0, rtol=1e-13)
            np.testing.assert_array_equal(z["freq_index"], np.arange(M))

    for stored, requested in ((cold, cold), (warm, warm), (cold, warm), (warm, cold)):
        dest = root/f"{stored}-{requested}"
        cfg = config(requested, dest)
        params = cfg["eliashberg"]
        del params["chi0q_mode"]
        params.update(solver_mode="eigenvalue", bond_channels=True,
                      bond_green=str(files[stored]), bond_coeff_tail=0.)
        try:
            value = calc_eliashberg(cfg)
        except ValueError as err:
            if stored == requested:
                raise
            if guarded and "was produced at beta" in str(err):
                value = "grid rejected"
            elif not guarded and "instability region" in str(err):
                value = "pole refused"
            else:
                raise
        else:
            assert stored == requested or not guarded, "temperature mismatch accepted"
            header = (dest/"eigenvalue.dat").read_text()
            assert "# eigen_converged = true" in header and np.isfinite(value)
            assert "# rpa_past_pole = true" not in header
        yield L, M, stored, requested, value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--guarded", action="store_true", help="require both mismatched files to fail")
    p.add_argument("--all", action="store_true", help="repeat at four more resolutions")
    args = p.parse_args()
    source = Path(__file__).resolve().parents[2]/"docs/tutorial/Hubbard/SC"
    grids = [(6, 64)]
    if args.all:
        grids.extend([(6, 128), (6, 256), (8, 128), (12, 128)])
    logging.basicConfig(level=logging.WARNING)
    with args.csv.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["L", "Nmat", "file_T", "run_T", "result"])
        for L, M in grids:
            with TemporaryDirectory() as tmp:
                writer.writerows(compare(source, Path(tmp), L, M, args.guarded))


if __name__ == "__main__":
    main()
