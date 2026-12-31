"""Cross-check the imaginary-time calculation with unmodified hwave.sc."""
from ladder import calculate

import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import tomli
from hwave.sc import calc_eliashberg


def run(sc, L, T, v0, nmat, name, gaps=None):
    cfg = tomli.loads((sc / name).read_text())
    params = cfg["mode"]["param"]
    assert params["orbital_site"] == [0, 1] and params["filling"] == .75
    params.update(T=T, CellShape=[L, L, 1], Nmat=nmat)
    e = cfg["eliashberg"]
    del e["chi0q_mode"]
    e.update(solver_mode="eigenvalue", g2_tail=True,
             bond_channels=True, bond_coeff_tail=1.)
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for fn in ("geom.dat", "transfer.dat", "coulombintra.dat", "coulombinter.dat"):
            src = (sc / fn).read_text()
            if fn == "coulombinter.dat":
                assert src.count("0.320000000000") == 2
                src = src.replace("0.320000000000", f"{v0:.15f}")
            (tmp / fn).write_text(src)
        cfg["file"]["input"]["interaction"]["path_to_input"] = str(tmp)
        out = tmp / "output"
        cfg["file"]["output"]["path_to_output"] = str(out)
        value = calc_eliashberg(cfg)
        lines = (out / e["output_eigenvalue"]).read_text().splitlines()
        assert "# eigen_converged = true" in lines
        assert "# rpa_past_pole = true" not in lines
        row = next(s.split() for s in lines if s.startswith("# leading_eigenvalue = "))
        assert abs(float(row[3])-value) < 1e-7 and abs(float(row[4])) < 1e-8
        if gaps is not None:
            import numpy as np
            rows = np.loadtxt(out / e["output_gap"])
            assert rows.shape == (L*L, 11)
            k = np.rint(rows[:, :2]*L/(2*np.pi)).astype(int) % L
            assert len(np.unique(k, axis=0)) == L*L
            dk = np.empty((L, L, 2, 2), complex)
            dk[k[:, 0], k[:, 1]] = (rows[:, 3::2] + 1j*rows[:, 4::2]).reshape(-1, 2, 2)
            gaps[e["pairing_type"]] = np.fft.fft2(dk, axes=(0, 1)) / (L*L)
        return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("SC", type=Path)
    sc = parser.parse_args().SC.resolve()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("L T V0 Nmat S_ref T_ref S_finite T_finite delta_S delta_T triplet_minus_singlet".split())
    for case in Path(__file__).with_name("finite.in").read_text().splitlines():
        args = case.strip().split(",")
        L = int(args[0])
        T, v0 = map(float, args[1:3])
        sr, tr = calculate(sc, L, T, v0, 24)[3:5]
        for nmat in map(int, args[3:]):
            s, t = (run(sc, L, T, v0, nmat, name) for name in ("input.toml", "input_triplet.toml"))
            assert max(abs(s-sr), abs(t-tr)) < .001
            writer.writerow([L, T, v0, nmat, sr, tr, s, t, s-sr, t-tr, t-s])
            sys.stdout.flush()
