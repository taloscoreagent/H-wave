"""Control using the exact free-band continuation beyond the stored frequencies."""
from pathlib import Path
from itertools import product
import argparse
import csv
import re
import sys
from split_tails import GRIDS, D, T, U, bubbles, check, ladder, load, project, solve
import numpy as np


def free_sums(k, energy):
    """Exact static sums for G0, including the equal-energy limit."""
    L = len(k)
    n = L*L
    xi = energy.ravel()
    occupation = 1/(1 + np.exp(xi/T))
    assert np.isfinite(occupation).all()
    weight = np.full(n, 1/(4*T))
    np.divide(np.tanh(xi/(2*T)), 2*xi, where=abs(xi) > 1e-12, out=weight)
    phase = np.exp(1j*k.reshape(n, 2) @ D.T)
    forms = (phase.conj()[:, :, None]*phase[:, None, :]).reshape(n, 25)
    X = np.empty((n, 25), complex)
    a, b = np.indices((L, L)).reshape(2, n)
    for start in range(0, n, 64):
        chunk = slice(start, start + 64)
        plus = ((a[chunk, None]+a) % L)*L + (b[chunk, None]+b) % L
        delta = xi[plus] - xi
        midpoint = .5*(xi[plus] + xi)
        tmp = np.exp(-np.abs(midpoint)/T)
        quot = tmp/(T*(1+tmp)**2)
        np.divide(occupation - occupation[plus], delta, out=quot,
                  where=abs(delta) > 1e-9)
        X[chunk] = quot @ forms/n
    return X.reshape(L, L, 5, 5), weight.reshape(L, L), 2*occupation.mean()


def control(work, L, v):
    G = load(work, L, v)
    M = G.shape[0]
    log = (work/f"fix{L}-{v}-512-0-.98"/"run.log").read_text()
    mu = float(re.findall(r"ChemicalPotential = ([-\d.eE+]+)", log)[-1])
    k = (2*np.pi/L) * np.moveaxis(np.indices((L, L)), 0, -1)
    xi = 2*np.cos(k).sum(axis=-1) - mu
    omega = T*np.pi*(2*np.arange(M)+1-M)
    G0 = 1/(1j*omega[:, None, None]-xi)
    exact, w0, free = free_sums(k, xi)
    density = free + 2*T*(G-G0).real.sum()/L**2
    check(density, 1.4, 1e-8)
    X, w = bubbles(G, False)
    X0, wt = bubbles(G0, False)
    # The FLEX grid is untouched. Only the omitted frequencies use G0.
    chi = X + exact - X0
    w = w + w0 - wt
    check(chi, chi.conj().swapaxes(-1, -2))
    assert w.min() > 0
    bare = U + 2*v*np.cos(k).sum(axis=-1)
    spin = np.diag([U, v, v, v, v])
    charge = np.broadcast_to(spin, (L, L, 5, 5)).copy()
    charge[..., 0, 0] -= 2*bare
    fs, ps = ladder(chi, spin)
    fc, pc = ladder(chi, charge)
    vertex = -.5*(fs+fc)
    vertex[..., 0, 0] += bare
    pair = np.sqrt(w[1:L//2, :L//2+1].ravel())
    lam, second, _ = solve(project(vertex, k), pair)
    return dict(L=L, V=v, mu=mu, density=density, spin_pole=ps.max(),
                charge_pole=pc.max(), eigenvalue=lam, runner_up=second)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--verify", action="store_true",
                        help="compare against reference_tail.csv instead of writing")
    args = parser.parse_args()
    rows = [control(args.work, L, v) for L, v in product(GRIDS, (0., .8, 1.2))]
    if args.verify:
        with Path(__file__).with_name("reference_tail.csv").open() as file:
            for expected, row in zip(csv.DictReader(file), rows, strict=True):
                assert set(expected) == set(row)
                check([float(expected[k]) for k in row], list(row.values()), 1e-7)
        print("Verified all 12 free-reference results.")
        return
    writer = None
    for row in rows:
        if writer is None:
            writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
