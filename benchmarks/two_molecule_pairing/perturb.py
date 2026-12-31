"""Test nearby Hamiltonians, varying only one parameter at a time."""
from study import intersection
from ladder import calculate

import argparse
import csv
from pathlib import Path
import sys

import numpy as np


def shifts(sc, mesh):
    z, _ = intersection(sc, mesh, 24, [.1505, .37022])
    center = np.array([*z, .4, .75])
    h = 1e-6

    def leaders(p):
        t, v, u, f = p
        return np.array(calculate(sc, mesh, t, v, 24, u, f)[3:5])

    # Differentiate both eigenvalues first to get a local predictor.
    jac = np.array([(leaders(center+d)-leaders(center-d))/(2*h)
                    for d in h*np.eye(4)]).T
    tangent = -np.linalg.solve(jac[:, :2], jac[:, 2:])
    for du, df in [(0, 0), (-.005, 0), (.005, 0), (0, -.002), (0, .002)]:
        u, f = center[2:] + [du, df]
        guess = z + tangent @ [du, df]
        # Resolve both equations at the changed U or filling.
        point, data = intersection(sc, mesh, 24, guess, u, f)
        yield [mesh, u, f, *point, *data[1:5]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("SC", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("L U filling T V0 spin charge singlet triplet".split())
    for length in (32, 48):
        for row in shifts(args.SC, length):
            writer.writerow(row)
            sys.stdout.flush()
