"""Compute the same free-band continuation as reference_tail.py on finer grids.

The expansion is only for the omitted free frequencies. It makes no assumption
about the Green function WITHIN the grid. See README_refine.md for the error bound.
"""
import argparse
import csv
from itertools import product
from pathlib import Path
import re
import sys

from split_tails import D, T, U, bubbles, check, ladder, load
from refine_fft import leading
import numpy as np
from scipy.special import zeta


def omitted(energy, M, terms=11):
    L = len(energy)
    start = (M+1)/2
    x = energy / (2*np.pi*T*start)
    rho = np.max(np.abs(x))
    assert rho < 1
    # c[s] = 2T sum_{n>=M/2} (w_min / w_n)^(2s) / w_n^2.
    p = 2*np.arange(1, terms+1)
    c = 2*T * start**(p-2.) * zeta(p, start) / (2*np.pi*T)**2
    r = rho**2
    bound = c[0]*r**terms*((2*terms+1)/(1-r) + 2*r/(1-r)**2)
    assert bound < 1.e-13
    # Contract the high-frequency series by relative bond displacement.
    # Momentum inversion makes the transform of each band power even.
    powers = np.array([np.fft.fft2(x**a).real for a in range(2*terms-1)])
    coeff = np.zeros((len(powers), len(powers)))
    pair = np.zeros_like(energy)
    for s, coef in enumerate(c):
        ii = np.arange(2*s+1)
        coeff[ii, 2*s-ii] = (-1)**s*coef
        pair += (-1)**s*coef*x**(2*s)
    left = (coeff @ powers.reshape(len(powers), -1)).reshape(powers.shape)
    chi = np.empty((L, L, 5, 5), complex)
    cache = {}
    for i, j in product(range(5), repeat=2):
        d = tuple(D[i] - D[j])
        if d not in cache:
            tmp = np.roll(powers, d, axis=(1, 2))
            cache[d] = np.fft.ifft2(np.einsum("aij,aij->ij", left, tmp))/L**2
        chi[..., i, j] = cache[d]
    return chi, pair, bound


def measure(work, L, v):
    G = load(work, L, v)
    log = (work/f"fix{L}-{v}-512-0-.98"/"run.log").read_text()
    mu = float(re.findall(r"ChemicalPotential = ([-\d.eE+]+)", log)[-1])
    k = (2*np.pi/L)*np.moveaxis(np.indices((L, L)), 0, -1)
    xi = 2*np.cos(k).sum(axis=-1)-mu
    X, w = bubbles(G, False)
    extra, missing, bound = omitted(xi, len(G))
    if L <= 48:
        from reference_tail import free_sums
        exact, w0, _ = free_sums(k, xi)
        omega = T*np.pi*(2*np.arange(len(G))+1-len(G))
        bare, wt = bubbles(1/(1j*omega[:, None, None]-xi), False)
        check(extra, exact-bare, 1.e-11)
        check(missing, w0-wt, 1.e-11)
    X += extra
    w += missing
    assert w.min() > 0
    check(X, X.conj().swapaxes(-1, -2))
    W = U + 2*v*np.cos(k).sum(axis=-1)
    s = np.diag([U, v, v, v, v])
    c = np.broadcast_to(s, (L, L, 5, 5)).copy()
    c[..., 0, 0] -= 2*W
    fs, ps = ladder(X, s)
    fc, pc = ladder(X, c)
    vertex = -.5*(fs+fc)
    vertex[..., 0, 0] += W
    lam, second, err = leading(vertex, k, w)
    return dict(L=L, V=v, mu=mu, spin_pole=ps.max(), charge_pole=pc.max(),
                eigenvalue=lam, runner_up=second, residual=err, series_bound=bound)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("sizes", type=int, nargs="+")
    parser.add_argument("--V", type=float, nargs="+", default=[1.2])
    args = parser.parse_args()
    writer = None
    for L, v in product(args.sizes, args.V):
        row = measure(args.work, L, v)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()
