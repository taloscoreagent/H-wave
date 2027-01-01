"""Recompute reduced FLEX for the joint cutoff and width study."""
import argparse
import logging
import os
from pathlib import Path
import re
import tempfile

for var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from refine import gen, run


def point(work, L, M, tail):
    return work / f"L{L}-M{M}-c{tail}"


def generate(work, L, M, tail, V=1.2, mix=.2):
    if L < 4 or L % 2 or M < 512 or M % 2 or tail not in (0, 1):
        raise ValueError((L, M, tail))
    dest = point(work, L, M, tail)
    dest.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, filename=dest/"run.log", force=True)
    with tempfile.TemporaryDirectory() as tmp:
        inputs = str(Path(tmp)/"in")
        gen._write_inputs(inputs, V)
        cfg = gen._flex_input(inputs, tmp, L)
        cfg["mode"]["param"].update(Nmat=M, coeff_tail=float(tail), IterationMax=240,
                                  flex_stoner_cap=.98, Mix=mix)
        state = run(input_dict=cfg)
        assert state["scf_converged"] and not state["rpa_past_pole"]
        status = (Path(tmp)/"scf_status.dat").read_text()
        (dest/"scf_status.dat").write_text(status)
        values = dict(x.split(" = ", 1) for x in status.splitlines() if " = " in x)
        assert values["converged"] == "true" and float(values["residual"]) < 1.e-10
        with np.load(Path(tmp)/"green.npz") as raw:
            assert float(raw["beta"]) == 50. and raw["green"].shape == (1, M, L*L, 1, 1)
            green, delta = gen._symmetrize(raw["green"], L)
        assert delta < 1.e-8
        g = green.reshape(M, L, L)
        assert np.isfinite(g).all() and (g != 0).all()
        omega = (2*np.arange(M//2)+1)*np.pi*gen.T
        max_im = (omega[:, None, None]-np.imag(1/g[M//2:])).max()
        np.testing.assert_allclose(max_im, float(values["sigma_max_im_eigenvalue"]), atol=1.e-8)
        assert max_im < 0
        text = (dest/"run.log").read_text()
        n, mu = re.findall(r"FLEX: NCond = ([-\d.eE+]+), Sz = .*?, ChemicalPotential = ([-\d.eE+]+)", text)[-1]
        np.testing.assert_allclose(float(n)/L**2, 1.4, rtol=0, atol=1.e-8)
        np.savez_compressed(dest/"state.npz", g=g, mu=float(mu), density=float(n)/L**2,
                            max_im=max_im, residual=float(values["residual"]), iterations=state["scf_iterations"],
                            L=L, M=M, tail=tail, mix=mix, V=V, T=gen.T, U=gen.U, filling=gen.FILLING)
        print(L, M, tail, mu, state["scf_iterations"], max_im, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("width", type=int)
    parser.add_argument("cutoffs", nargs="+", type=int)
    parser.add_argument("--tail", nargs="+", type=int, choices=(0, 1), default=[0, 1])
    parser.add_argument("--V", type=float, choices=(0., .8, 1.2), default=1.2,
                        help="Use a different work directory per V")
    parser.add_argument("--mix", type=float, default=.2)
    a = parser.parse_args()
    for count in a.cutoffs:
        for coeff in a.tail:
            generate(a.work, a.width, count, coeff, a.V, a.mix)
