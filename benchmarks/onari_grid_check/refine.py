"""Generate high-V Onari inputs for the static momentum-resolution check."""
import os
for var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import logging
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
from tests.sc.onari_bond import generate_fixtures as gen
from hwave.qlms import run


def generate(work, L, v=1.2):
    M = 512
    dest = work/f"fix{L}-{v}-512-0-.98"
    dest.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, filename=dest/"run.log", force=True)
    with tempfile.TemporaryDirectory() as tmp:
        inp = str(Path(tmp)/"in")
        gen._write_inputs(inp, v)
        cfg = gen._flex_input(inp, tmp, L)
        cfg["mode"]["param"].update(Nmat=M, coeff_tail=0., IterationMax=240, flex_stoner_cap=.98)
        state = run(input_dict=cfg)
        assert state["scf_converged"] and not state["rpa_past_pole"]
        status = dict(x.split(" = ",1) for x in (Path(tmp)/"scf_status.dat").read_text().splitlines() if " = " in x)
        assert float(status["residual"]) < 1.e-10
        with np.load(Path(tmp)/"green.npz") as f:
            g, delta = gen._symmetrize(f["green"], L)
        assert delta < 1.e-8
        w = (2*np.arange(M//2)+1)*np.pi*gen.T
        im = w[:,None]-np.imag(1/g[0,M//2:,:,0,0])
        np.testing.assert_allclose(im.max(), float(status["sigma_max_im_eigenvalue"]), atol=1.e-8)
        assert np.isfinite(im).all() and im.max() <= 1.e-8
        (dest/"scf_status.dat").write_text((Path(tmp)/"scf_status.dat").read_text())
        np.savez_compressed(dest/gen.fixture_name(L,v), green=g, L=L, V=v, U=gen.U, T=gen.T,
                            filling=gen.FILLING, nmat=M, symmetrization_residual=delta,
                            scf_converged=True, scf_iterations=state["scf_iterations"],
                            provenance="reduced FLEX, coeff_tail=0, cap=.98")
        print(L, v, state["scf_iterations"], delta, im.max(), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("work", type=Path)
    args.add_argument("sizes", type=int, nargs="+")
    args.add_argument("--V", type=float, default=1.2)
    a = args.parse_args()
    for size in a.sizes:
        generate(a.work, size, a.V)
