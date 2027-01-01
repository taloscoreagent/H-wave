"""Vary the number of frequencies in FLEX separately from the static sums."""
import argparse
import csv
from pathlib import Path
import sys

from split_tails import T, U, bubbles, check, ladder
from refine_fft import leading
from free_series import omitted
import numpy as np

V = 1.2


def read_state(path, v=V):
    with np.load(path, allow_pickle=False) as f:
        g = f["g"]
        meta = {k: f[k].item() for k in f.files if k != "g"}
    m, L, other = g.shape
    assert meta["L"] == L == other and L % 2 == 0
    assert meta["M"] == m and m >= 512 and m % 2 == 0
    assert (meta["T"], meta["U"], meta["V"], meta["filling"]) == (T, U, v, .7)
    assert meta["tail"] in (0, 1) and meta["residual"] < 1.e-10
    assert meta["max_im"] < 0 and abs(meta["density"]-1.4) < 1.e-8
    assert np.isfinite(g).all() and (g != 0).all()
    check(g, g[::-1].conj())
    check(g, g.swapaxes(1, 2))
    check(g, g[:, :, (-np.arange(L)) % L])
    # Reconstruct both spins with the exact bare density and the
    # finite correction from the dressed Green function.
    e = 2*np.cos(2*np.pi*np.arange(L)/L)
    xi = e[:, None] + e[None, :] - meta["mu"]
    omega = T*np.pi*(2*np.arange(m)+1-m)
    g0 = 1/(1j*omega[:, None, None]-xi)
    density = 2*(1/(1+np.exp(xi/T))).mean() + 2*T*(g-g0).real.sum()/L**2
    check(density, 1.4, 1.e-8)
    return meta, g


def measure(info, g):
    L = info["L"]
    k = (2*np.pi/L)*np.moveaxis(np.indices((L, L)), 0, -1)
    band = 2*np.cos(k).sum(axis=-1)
    V = info["V"]
    bare = U + V*band
    spin = np.diag([U, V, V, V, V])
    charge = np.broadcast_to(spin, (L, L, 5, 5)).copy()
    charge[..., 0, 0] -= 2*bare
    finite, pair = bubbles(g, False)
    unit, corrected = bubbles(g, True)
    extra, missing, bound = omitted(band - info["mu"], len(g))
    # Three bubble prescriptions, four operators. Only the pair weight
    # changes between 'finite' and 'pair'.
    for chi, weights in (
        (finite, (("finite", pair), ("pair", corrected))),
        (finite + extra, (("free", pair + missing),)),
        (unit, (("unit", corrected),)),
    ):
        check(chi, chi.conj().swapaxes(-1, -2))
        fs, ps = ladder(chi, spin)
        fc, pc = ladder(chi, charge)
        vertex = -.5*(fs+fc)
        vertex[..., 0, 0] += bare
        for rule, w in weights:
            assert w.min() > 0
            lam, second, err = leading(vertex, k, w)
            yield dict(L=L, normal_tail=info["tail"], normal_M=info["M"], window=len(g),
                       rule=rule, leading=lam, second=second, spin=ps.max(), charge=pc.max(),
                       mu=info["mu"], density=info["density"], iterations=info["iterations"],
                       flex_residual=info["residual"], sigma_max_im=info["max_im"],
                       eigen_residual=err, series_bound=bound if rule == "free" else "")


def scan(root, width, count, coeff):
    meta, g = read_state(root/f"L{width}-M{count}-c{coeff}"/"state.npz")
    assert (meta["L"], meta["M"], meta["tail"]) == (width, count, coeff)
    yield from measure(meta, g)
    if count > 512:
        # The Matsubara order runs from -M/2 to M/2-1. Reuse the central
        # points, without updating the chemical potential or solving again.
        yield from measure(meta, g[count//2-256:count//2+256])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("width", type=int)
    parser.add_argument("cutoffs", type=int, nargs="+")
    args = parser.parse_args()
    writer = None
    for m in args.cutoffs:
        for coeff in (0, 1):
            for row in scan(args.work, args.width, m, coeff):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()
