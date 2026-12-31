"""Locate local thresholds of the static two-molecule model (no H-wave import)."""
from ladder import calculate

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, root


def intersection(sc, mesh, order, start, onsite=.4, filling=.75):
    """Solve for the nearby intersection, scaling the small channel difference."""
    cache = {}

    def values(z):
        t, v = z
        if (t, v) not in cache:
            cache[t, v] = calculate(sc, mesh, t, v, order, onsite, filling)
        return cache[t, v]

    def objective(z):
        data = values(z)
        return [data[3]-1, 100*data[5]]

    result = root(objective, start, tol=1e-10)
    if np.linalg.norm(objective(result.x)) > 1e-8 or not np.isfinite(values(result.x)).all():
        raise ArithmeticError(result)
    return result.x, values(result.x)


def thresholds(sc, mesh, v, lo, hi):
    """Track each channel locally in temperature. No post-pole points accepted."""
    cache = {}

    def values(t):
        if t not in cache:
            cache[t] = calculate(sc, mesh, t, v, 24)
        return cache[t]

    rows = []
    for column in (3, 4):
        def distance(t):
            # A post-pole trial can bound the cold side, but a final root
            # must have a finite eigenvalue and pass the residual check.
            r = values(t)
            return r[column]-1 if np.isfinite(r[column]) else 1.

        assert distance(lo) > 0 and distance(hi) < 0
        t = brentq(distance, lo, hi, xtol=1e-10)
        assert abs(distance(t)) < 1e-7
        rows.append((t, *values(t)))
    return rows


def write(output, name, header, rows):
    with (output / name).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split())
        for row in rows:
            writer.writerow(row)
            stream.flush()


def converge(sc):
    start = [.152, .37255]
    for mesh, order in ((24, 20), (32, 20), (48, 20), (64, 20),
                        (64, 32), (80, 24), (96, 24)):
        start, data = intersection(sc, mesh, order, start)
        yield [mesh, order, *start, *data]


def scan(sc):
    # Narrow, local search intervals around the branch traced from V0=.32.
    # They do not establish absence of other roots outside those intervals.
    brackets = [
        (.32, .11, .12), (.33, .118, .127), (.34, .125, .135),
        (.35, .132, .14), (.36, .141, .147), (.365, .144, .15),
        (.37, .148, .153), (.371, .148, .153), (.375, .151, .156),
        (.38, .154, .16), (.39, .16, .17), (.40, .165, .175),
        (.41, .171, .18), (.42, .177, .186),
    ]
    for mesh in (32, 48):
        for v, cold, hot in brackets:
            if mesh == 48 and v not in (.32, .35, .37, .371, .39, .42):
                continue
            rows = thresholds(sc, mesh, v, cold, hot)
            for name, row in zip(("singlet", "triplet"), rows):
                yield [mesh, v, name, *row]


def diagnostics(sc, point):
    t, v = point
    for mesh in (32, 47, 48, 63, 64, 79):
        contributions = {}
        data = calculate(sc, mesh, t, v, 24, details=contributions)
        for j, (channel, terms) in enumerate(contributions.items()):
            yield [mesh, t, v, channel, data[3+j], *terms]


def sensitivity(sc, point):
    """Compare direct finite differences of both eigenvalues at fixed T,V0."""
    for mesh, h in ((32, 1e-5), (32, 1e-6), (48, 1e-6), (64, 1e-6)):
        def leaders(z):
            return np.array(calculate(sc, mesh, *z, order=24)[3:5])

        jac = np.array([(leaders(point+d)-leaders(point-d))/(2*h)
                        for d in h*np.eye(2)]).T
        slopes = -jac[:, 1]/jac[:, 0]
        yield [mesh, h, *jac.ravel(), *slopes, np.linalg.cond(jac)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("SC", type=Path)
    parser.add_argument("output", type=Path, help="New directory for CSV files")
    args = parser.parse_args()
    dest = args.output
    dest.mkdir()
    fields = "mu spin charge singlet triplet triplet_minus_singlet residual_S residual_T"
    roots = list(converge(args.SC))
    write(dest, "crossing.csv", "L order T V0 " + fields, roots)
    z = np.array(roots[-1][2:4])
    write(dest, "components.csv", "L T V0 channel eigenvalue runner_up bare spin charge",
          diagnostics(args.SC, z))
    write(dest, "sensitivity.csv", "L step dS_dT dS_dV dTt_dT dTt_dV slope_S slope_T condition",
          sensitivity(args.SC, z))
    write(dest, "thresholds.csv", "L V0 channel T " + fields, scan(args.SC))
