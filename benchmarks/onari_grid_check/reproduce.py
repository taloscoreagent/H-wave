"""Generate the Onari control grids and inspect each FLEX response archive."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import logging
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
from hwave.qlms import run
from tests.sc.onari_bond import generate_fixtures as gen


def cases(matrix):
    if matrix in ("grids", "all"):
        for L in (16, 24, 32, 48):
            for v in (0., .8, 1.2):
                yield L, v, 512, 0, ".98"
    if matrix in ("legacy", "all"):
        for L in (16, 32):
            for v in ((0., .8, 1., 1.2) if L == 16 else (0., .8, 1.2)):
                yield L, v, 256, 0, "0"
            yield L, 1.2, 256, 1, "0"


def produce(dest, L, v, M, tail, cap):
    dest.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, filename=dest/"run.log", force=True)
    gen._write_inputs(str(dest/"in"), v)
    cfg = gen._flex_input(str(dest/"in"), str(dest), L)
    p = cfg["mode"]["param"]
    p.update(Nmat=M, coeff_tail=float(tail), IterationMax=240)
    if float(cap):
        p["flex_stoner_cap"] = float(cap)
    cfg["file"]["output"].update(sigma="sigma", chiq="chiq", chi0q="chi0q")
    state = run(input_dict=cfg)
    assert state["scf_converged"] and not state["rpa_past_pole"]
    with np.load(dest/"green.npz") as z:
        g, delta = gen._symmetrize(z["green"], L)
    assert delta < 1e-8
    np.savez_compressed(dest/gen.fixture_name(L, v), green=g, L=L, V=v, U=gen.U,
                        T=gen.T, filling=gen.FILLING, nmat=M,
                        symmetrization_residual=delta, scf_converged=state["scf_converged"],
                        scf_iterations=state["scf_iterations"],
                        provenance=f"reduced FLEX, coeff_tail={tail}, cap={cap}")


def inspect(dest, L, v, M, tail, cap):
    status = dict(s.split(" = ", 1) for s in (dest/"scf_status.dat").read_text().splitlines()
                  if " = " in s)
    assert status["converged"] == "true" and float(status["residual"]) < 1e-10
    with np.load(dest/gen.fixture_name(L, v)) as z:
        assert z["T"] == gen.T and z["V"] == v and z["scf_converged"]
        g = z["green"][0, :, :, 0, 0]
    assert g.shape == (M, L*L)
    w = (2*np.arange(M//2)+1)*np.pi*gen.T
    peak = w[:, None] - (1/g[M//2:]).imag
    np.testing.assert_allclose(peak.max(), float(status["sigma_max_im_eigenvalue"]),
                               atol=1e-8, rtol=1e-8)
    with np.load(dest/"chi0q.npz") as z:
        np.testing.assert_array_equal(z["freq_index"], np.arange(M))
        k = z["wavevector_index"][:, :2]
        assert (k[0] == 0).all()
        chi = z["chi0q"][:, :, 0, 0]
    assert abs(chi.imag).max() < 1.e-8
    u = gen.U + 4*v*np.cos(2*np.pi*k/L).sum(axis=1)
    denom = 1. + chi*u
    with np.load(dest/"chiq_c.npz") as z:
        charge = z["chiq_c"][:, :, 0, 0]
    # Compare the actual charge array with the one-band reduction everywhere.
    error = np.max(abs(charge*denom-chi))
    assert error < 1e-8
    if not tail:
        # The uncorrected q=0 Nyquist bubble is also a direct cyclic sum.
        direct = -gen.T*(g*np.roll(g, M//2, axis=0)).sum()/L**2
        np.testing.assert_allclose(direct, chi[0, 0], atol=1e-8, rtol=1e-8)
    bad = peak > 1e-8
    if float(cap):
        assert not bad.any() and denom.real.min() > 0
    return dict(L=L, V=v, Nmat=M, coeff_tail=tail, cap=cap, iterations=status["iterations"],
                max_im_sigma=peak.max(), positive_samples=bad.sum(),
                first_bad_n=np.where(bad)[0].min() if bad.any() else None,
                static_min=denom[M//2].real.min(), nyquist_q0=denom[0, 0].real,
                overall_min=denom.real.min(), negative_entries=(denom.real < 0).sum(),
                charge_identity_error=error)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--matrix", choices=("grids", "legacy", "all"), default="grids")
    parser.add_argument("--inspect", action="store_true", help="use existing archives")
    args = parser.parse_args()
    rows = []
    for point in cases(args.matrix):
        dest = args.work.resolve()/"fix{}-{}-{}-{}-{}".format(*point)
        if not args.inspect:
            produce(dest, *point)
        row = inspect(dest, *point)
        rows.append(row)
        print(point, row["max_im_sigma"], row["nyquist_q0"], flush=True)
    with (args.work/f"{args.matrix}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
