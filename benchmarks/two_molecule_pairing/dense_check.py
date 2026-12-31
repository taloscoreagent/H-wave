"""Compare the two-molecule ladder with a finite lattice in real space.

Run python dense_check.py path/to/H-wave/docs/tutorial/Hubbard/SC.
The reference uses analytic frequency sums and dense matrices throughout.
The 20 tests compare the two methods at identical finite sizes. They do
not assume a small grid has the same leading channel as a large one.
"""
import argparse
import csv
from pathlib import Path
import sys

from ladder import calculate
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


SHAPES = ((3, 5), (4, 4), (4, 5), (5, 5), (6, 6))
POINTS = ((0.12, 0.32), (0.15050769871410216, 0.37022377431997633),
          (0.15, 0.361), (0.12, 0.174432))


def divided_difference(x, y, temp):
    """(f(y) - f(x)) / (x - y), with the derivative limit near x = y."""
    f = expit(-(x + y) / (2 * temp))
    return np.divide(expit(-y/temp) - expit(-x/temp), x - y,
                     out=f * (1 - f) / temp, where=abs(x - y) > 1e-6 * temp)


def dense(sc, shape, temp, v0):
    """Return mu, spin and charge pole indicators, singlet and triplet leaders."""
    if len(shape) != 2 or not all(3 <= d <= 6 for d in shape):
        raise ValueError("Dense check requires two grid lengths between 3 and 6")
    n = np.prod(shape)
    cells = np.indices(shape).reshape(2, n)

    def index(r):
        return np.ravel_multi_index(r, shape, mode="wrap")

    def table(name):
        path = sc / name
        rows = np.loadtxt(path, skiprows=4)
        if set(path.read_text().splitlines()[3].split()) != {"1"} or rows[:, [2, 6]].any():
            raise ValueError(f"Expected real 2D data with unit weights in {name}")
        matrix = np.zeros((2*n, 2*n))
        for dx, dy, _, a, b, value, _ in rows:
            if name == "coulombinter.dat" and dx == dy == 0 and a != b:
                value = v0
            dest = index(cells + np.array([[int(dx)], [int(dy)]]))
            matrix[2*np.arange(n)+int(a)-1, 2*dest+int(b)-1] += value
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-14, rtol=0)
        return matrix

    energy, u = np.linalg.eigh(table("transfer.dat"))
    w = table("coulombintra.dat") + table("coulombinter.dat")
    np.testing.assert_allclose(np.diag(w), 0.4, atol=1e-14, rtol=0)
    mu = brentq(lambda m: expit((m - energy) / temp).mean() - 0.75,
                energy.min(), energy.max(), xtol=1e-15)
    e = energy - mu
    ph = divided_difference(e[:, None], e, temp)
    pp = divided_difference(e[:, None], -e, temp)

    # Keep every directed bond (i,j) of the finite periodic lattice.
    i, j = np.nonzero(w)
    z = (u[i, :, None] * u[j, None, :]).reshape(len(i), -1)
    chi = (z * ph.ravel()) @ z.T
    lower = np.linalg.cholesky(chi)

    def dress(a):
        # For chi = LL^T, the pole matrix L^T A L is symmetric.
        al = a @ lower
        pole_matrix = lower.T @ al
        pole = np.linalg.eigvalsh(pole_matrix)[-1]
        if pole >= 1:
            raise ValueError(f"Normal-state pole reached at {shape}, T={temp}, V0={v0}")
        return al @ np.linalg.solve(np.eye(len(i)) - pole_matrix, al.T), pole

    spin = np.diag(w[i, j])
    minus_charge = spin.copy()
    minus_charge[np.ix_(i == j, i == j)] -= 2*w
    s, spin_pole = dress(spin)
    c, charge_pole = dress(minus_charge)

    # A zero-total-momentum pair is labelled by (relative cell, orbital a, b).
    site = np.arange(2*n)
    r = cells[:, site // 2]
    distance = index(r[:, None, :] - r[:, :, None])
    labels = 4*distance + 2*(site[:, None] % 2) + site[None, :] % 2
    pairs = np.eye(4*n)[labels] / np.sqrt(n)
    bands = np.einsum("ia,ijr,jb->abr", u, pairs, u, optimize=True).reshape(-1, 4*n)
    metric = bands.T @ (pp.ravel()[:, None] * bands)
    reverse = (4*index(-cells)[:, None] + [0, 2, 1, 3]).ravel()

    def leader(eta):
        # Bonds (i,j) and (k,l) scatter the pair (j,k) into (i,l).
        # Average over translated copies before the parity projection.
        vertex = np.zeros((4*n, 4*n))
        np.add.at(vertex, (labels, labels), w/n)
        out = labels[i[:, None], j]
        inp = labels[j[:, None], i]
        np.add.at(vertex, (out, inp), ((0.5 + eta)*s - 0.5*c) / n)
        np.testing.assert_allclose(vertex, vertex.T, atol=1e-11, rtol=0)

        # One orthonormal vector per exchange orbit in the requested channel.
        ids = np.arange(4*n)
        keep = (ids < reverse) | ((ids == reverse) & (eta == 1))
        basis = np.eye(4*n)[:, keep]
        basis += eta * basis[reverse]
        basis /= np.linalg.norm(basis, axis=0)
        factor = np.linalg.cholesky(basis.T @ metric @ basis)
        q = basis @ factor
        return np.linalg.eigvalsh(-q.T @ vertex @ q)[-1]

    return np.array([mu, spin_pole, charge_pole, leader(1), leader(-1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sc", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("Nx Ny T V0 mu spin charge singlet triplet max_abs_error".split())
    errors = []
    for shape in SHAPES:
        for temp, v0 in POINTS:
            expected = dense(args.sc, shape, temp, v0)
            actual = calculate(args.sc, shape, temp, v0)[:5]
            np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0,
                                       err_msg=f"{shape}, T={temp}, V0={v0}")
            errors.append(np.max(np.abs(actual - expected)))
            writer.writerow([*shape, temp, v0, *expected, errors[-1]])
    print(f"Verified {len(errors)} cases. Maximum absolute error {max(errors):.3g}.",
          file=sys.stderr)


if __name__ == "__main__":
    main()
