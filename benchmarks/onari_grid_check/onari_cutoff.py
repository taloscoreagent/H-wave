"""Repeat the single-band L=32 Onari benchmark with a Matsubara cutoff sweep.

Run from a clean H-wave checkout at cc11da7b with PYTHONPATH=src:. and
single-threaded BLAS, following README_32.md. No reference tables are changed.
"""
import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hwave.qlms import run
from tests import test_bond_onari_milestone as test


def produce(dest, nmat, coeff, v):
    generator = test._generator_module()
    dest.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        inputs = str(Path(tmp)/"in")
        generator._write_inputs(inputs, v)
        config = generator._flex_input(inputs, tmp, 32)
        config["mode"]["param"].update(Nmat=nmat, coeff_tail=float(coeff))
        status = run(input_dict=config)
        assert status["scf_converged"] and not status["rpa_past_pole"], status
        with np.load(Path(tmp)/"green.npz") as data:
            raw = data["green"]
            assert raw.shape == (1, nmat, 1024, 1, 1)
            assert np.all(np.isfinite(raw))
            assert abs(float(data["beta"]) - 50.) < 1e-10
        scf = dict(line.split(" = ", 1) for line in
                   (Path(tmp)/"scf_status.dat").read_text().splitlines() if " = " in line)
        g, delta = generator._symmetrize(raw, 32)
        np.savez_compressed(
            dest/generator.fixture_name(32, v), green=g, L=32, V=v, U=generator.U,
            T=generator.T, filling=generator.FILLING, nmat=nmat,
            symmetrization_residual=delta, scf_converged=True,
            scf_iterations=status["scf_iterations"], residual=float(scf["residual"]),
            sigma_max_im_eigenvalue=float(scf["sigma_max_im_eigenvalue"]),
            coeff_tail=coeff, provenance=f"FLEX reduced coeff_tail={coeff} Nmat={nmat}")


def path(work, nmat, coeff):
    return work/f"M{nmat}c{coeff}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--nmat", type=int, nargs="+", default=[256, 384, 512, 768, 1024])
    parser.add_argument("--coeff", type=int, nargs="+", default=[0, 1], choices=[0, 1])
    parser.add_argument("--v", type=float, nargs="+", default=test.V_GRID_32,
                        choices=test.V_GRID_32)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    for nmat in args.nmat:
        for coeff in args.coeff:
            for v in args.v:
                print(nmat, coeff, v, flush=True)
                produce(path(args.work, nmat, coeff), nmat, coeff, v)
