"""Static triplet operator via momentum convolution, with fine-grid controls."""
import argparse
import csv
from itertools import product
from pathlib import Path
import sys

from split_tails import D, U, bubbles, check, ladder, load
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh


def leading(vertex, k, weight):
    """Two largest eigenvalues in the odd-x even-y block, without a dense matrix."""
    L = len(k)
    x, y = np.mgrid[1:L//2, :L//2+1].reshape(2, -1)
    root = np.sqrt(weight)
    scale = np.where((y == 0) | (y == L//2), 2., 4.)**-.5
    # Gamma(k,p) = sum_a exp(i k.a) F_a(k-p), with a = d_i + d_j.
    grouped = {}
    for i, j in product(range(5), repeat=2):
        key = tuple(D[i]+D[j])
        grouped[key] = grouped.get(key, 0) + np.exp(-1j*(k @ D[i]))*vertex[..., i, j]
    layers = np.fft.fft2(np.stack(list(grouped.values())))
    phase = np.exp(1j*(np.array(list(grouped)) @ k[x, y].T))

    def apply(z):
        # Expand normalized orbit vectors. On y=0,pi duplicate assignments coincide.
        vec = np.zeros((L, L))
        for sx, sy in product((1, -1), repeat=2):
            vec[sx*x, sy*y] = sx*scale*z
        conv = np.fft.ifft2(layers*np.fft.fft2(root*vec))
        out = -np.sum(phase*conv[:, x, y], axis=0)*root[x, y]/(scale*L**2)
        if np.max(np.abs(out.imag)) > 1.e-10:
            raise ValueError("Imaginary component in the real sector")
        return out.real

    rng = np.random.default_rng(103)
    a, b = rng.standard_normal((2, len(x)))
    check(a @ apply(b), b @ apply(a), 1.e-9)
    op = LinearOperator((len(x), len(x)), matvec=apply, dtype=float)
    values, vectors = eigsh(op, k=2, which="LA", v0=a, tol=1.e-12)
    residual = np.linalg.norm(apply(vectors[:, -1]) - values[-1]*vectors[:, -1])
    assert residual < 1.e-9 and values[-1]-values[-2] > 1.e-6
    return values[-1], values[-2], residual


def windows(L):
    """Area fraction of each periodic q cell inside four fixed boxes."""
    q = np.arange(L)
    def box(center):
        # Distance in mesh units. Half-width pi/24 means L/48 mesh intervals.
        r = np.abs((q - center*L/24 + L/2) % L - L/2)
        return np.clip(np.minimum(1., r+L/48+.5) - np.maximum(0., r-L/48+.5), 0., 1.)
    a, b = box(12), box(7) + box(-7)
    area = np.outer(a,b) + np.outer(b,a)
    check(area.mean(), 4/24**2)
    assert area.max() < 1 + 1.e-12
    return area


def measure(work, L, v):
    g = load(work, L, v)
    k = (2*np.pi/L)*np.moveaxis(np.indices((L, L)), 0, -1)
    w = U + 2*v*np.cos(k).sum(axis=-1)
    s = np.diag([U, v, v, v, v])
    c = np.broadcast_to(s, (L, L, 5, 5)).copy()
    c[..., 0, 0] -= 2*w
    direct = np.zeros_like(c)
    direct[..., 0, 0] = w
    spin, charge, pairs, poles = [], [], [], []
    for unit in (False, True):
        chi, weight = bubbles(g, unit)
        fs, ps = ladder(chi, s)
        fc, _ = ladder(chi, c)
        spin.append(fs)
        charge.append(fc)
        pairs.append(weight)
        poles.append(ps)

    initial = direct - .5*(spin[0]+charge[0])
    change = -.5*(spin[1]-spin[0])
    errors = []

    def solve(mat, unit=False):
        first, second, residual = leading(mat, k, pairs[unit])
        errors.append(residual)
        return first, second

    off, second = solve(initial)
    on, _ = solve(initial+change)
    corrected, _ = solve(direct - .5*(spin[1]+charge[1]), True)
    row = dict(L=L, V=v, off=off, runner_up=second, all_on=corrected, spin_on=on,
               pole_off=poles[0].max(), pole_on=poles[1].max())
    if v == 1.2:
        peak = abs(poles[0]-poles[0].max()) < 1.e-9
        qx, qy = sorted((min(a, L-a) for a in np.argwhere(peak)[0]), reverse=True)
        row.update(qx=qx, qy=qy, multiplicity=int(peak.sum()))
        for name, mask in (("peak", peak), ("box", windows(L))):
            inside = change*mask[..., None, None]
            here = solve(initial+inside)[0]
            rest = solve(initial+change-inside)[0]
            row[name+"_only"] = here
            row[name+"_rest"] = rest
            row[name+"_share"] = .5*((here-off)+(on-rest))/(on-off)
    return dict(row, residual=max(errors))


FIELDS = ("L V off runner_up all_on spin_on pole_off pole_on qx qy multiplicity "
          "peak_only peak_rest peak_share box_only box_rest box_share residual").split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("sizes", type=int, nargs="+")
    parser.add_argument("--V", type=float, nargs="+", default=[1.2])
    args = parser.parse_args()
    out = csv.DictWriter(sys.stdout, FIELDS, lineterminator="\n")
    out.writeheader()
    for L, v in product(args.sizes, args.V):
        out.writerow(measure(args.work, L, v))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
