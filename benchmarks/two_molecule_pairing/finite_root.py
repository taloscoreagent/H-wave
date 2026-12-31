"""Resolve the intersection using H-wave with a finite frequency cutoff.

Use the independent solution and its local Jacobian as the starting point
and fixed preconditioner. Every quoted eigenvalue comes from a fresh
hwave.sc solve. All temperatures and energies are in model units.
"""
from finite import run

import argparse
import csv
from pathlib import Path
import sys

import numpy as np


def refine(sc, reference, derivative, nmat, writer):
    jac = np.array([[float(derivative[k]) for k in ("dS_dT", "dS_dV")],
                    [float(derivative[k]) for k in ("dTt_dT", "dTt_dV")]])
    point = np.array([float(reference[k]) for k in ("T", "V0")])
    length = int(reference["L"])
    assert int(derivative["L"]) == length
    for step in range(6):
        values = np.array([run(sc, length, *point, nmat, name)
                           for name in ("input.toml", "input_triplet.toml")])
        writer.writerow([length, nmat, step, *point, *values])
        sys.stdout.flush()
        if np.max(abs(values-1)) < 2e-9:
            return
        update = np.linalg.solve(jac, 1-values)
        if np.max(abs(update)) > 1e-3:
            raise ArithmeticError("Step outside the neighborhood of the root")
        point += update
    raise ArithmeticError("Root did not converge")


def read(name):
    with (Path(__file__).parent / "data" / name).open() as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("SC", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("L Nmat step T V0 singlet triplet".split())
    for length, cutoffs in ((32, (256, 512, 1024, 2048)), (48, (512, 1024))):
        ref = next(r for r in read("crossing.csv") if int(r["L"]) == length)
        deriv = next(r for r in read("sensitivity.csv")
                     if int(r["L"]) == length and float(r["step"]) == 1e-6)
        for count in cutoffs:
            refine(args.SC.resolve(), ref, deriv, count, writer)
