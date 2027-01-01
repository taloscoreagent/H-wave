"""Separate the static spin, charge and pair-sum tail response at fixed FLEX G.

Only NumPy is needed. For every setting re-solve the odd-x, even-y block
of the single-band static triplet operator. Mixed settings serve as numerical
controls only. They do not define self-consistent physical models.
"""
import argparse
import csv
from itertools import product
import os
from pathlib import Path

for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

D = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
GRIDS = (16, 24, 32, 48)
T = 0.02
U = 4.0


def check(x, y, atol=1e-10):
    np.testing.assert_allclose(x, y, rtol=0., atol=atol, equal_nan=False)


def bubbles(g, unit):
    """Compute X(q,d_j - d_i) via the Fourier transform in momentum."""
    M, L, _ = g.shape
    r = np.pi * (2 * np.arange(M) + 1 - M)
    w = T * np.sum(abs(g)**2, axis=0)
    if unit:
        w += (.25 - np.sum(r**-2))/T
        g = g + (1j/T) * (1/r - .5/M/np.tan(.5*r/M))[:, None, None]
    assert w.min() > 0
    # Xhat(r,d) = -(T/N) sum_n Ghat(r,n) Ghat(-r-d,n).
    # This input is inversion-symmetric. Use Ghat(-r-d) = Ghat(r+d).
    gh = np.fft.fft2(g)
    neg = (-np.arange(L)) % L
    check(gh, gh[:, neg[:, None], neg], 1.e-8)
    chi = np.zeros((L, L, 5, 5), complex)
    for i, j in product(range(5), repeat=2):
        h = np.roll(gh, D[i]-D[j], axis=(1, 2))
        chi[..., i, j] = -T/L**2 * np.fft.ifft2(np.einsum("nij,nij->ij", gh, h))
    if unit:
        chi += np.eye(5)/(4*T*M)
    check(chi, chi.conj().swapaxes(-1, -2))
    return chi, w


def ladder(chi, b):
    xb = chi @ b
    eig = np.linalg.eigvals(xb)
    check(eig.imag, 0, 1e-8)
    stoner = eig.real.max(axis=-1)
    assert stoner.max() < 1
    # B [(I-XB)^-1 - I] = B (I-XB)^-1 X B
    return b @ (np.linalg.inv(np.eye(5) - xb) - np.eye(5)), stoner


def project(vertex, k):
    """Unweighted -Gamma/N in a normalized x-odd, y-even orbit basis."""
    L = k.shape[0]
    # exp(i(p.d_i + k.d_j)) = exp(i k.(d_i + d_j)) exp(-i q.d_i)
    # for q = k - p. Collect equivalent k harmonics before the projection.
    layers = {}
    for i, j in product(range(5), repeat=2):
        key = tuple(D[i]+D[j])
        layers[key] = layers.get(key, 0) + np.exp(-1j*(k @ D[i])) * vertex[..., i, j]
    x, y = np.mgrid[1:L//2, :L//2+1].reshape(2, -1)
    orbit = np.where((y == 0) | (y == L//2), 2., 4.)
    scale = np.sqrt(orbit)/L
    block = np.zeros((len(x), len(x)), complex)
    for key, array in layers.items():
        factor = np.exp(1j*(k[x, y] @ key))[:, None]
        for sx, sy in product((1, -1), repeat=2):
            qx = x[:, None] - sx*x
            qy = y[:, None] - sy*y
            block -= .25*sx*factor*array[qx % L, qy % L]
    check(block.imag, 0)
    check(block.real, block.real.T)
    return block.real*scale[:, None]*scale


def load(work, L, v):
    if not __debug__ or L < 4 or L % 2:
        raise ValueError("Use an even square grid and leave assertions enabled.")
    path = work/f"fix{L}-{v}-512-0-.98"/f"green_L{L}_V{v:.2f}.npz"
    with np.load(path, allow_pickle=False) as f:
        assert f["scf_converged"] and f["L"] == L and f["V"] == v
        assert f["nmat"] == 512 and f["U"] == U and f["T"] == T and f["filling"] == .7
        g = f["green"].reshape(512, L, L)
    w = np.pi*T*(2*np.arange(256)+1)
    assert np.isfinite(g).all() and (g != 0).all()
    assert (w[:, None, None] - (1/g[256:]).imag).max() < 0
    neg = (-np.arange(L)) % L
    check(g, g[:, :, neg])
    check(g, g.swapaxes(1, 2))
    check(g, g[::-1].conj())
    return g


def solve(h, pair):
    block = h*pair[:, None]*pair
    check(block, block.T)
    eig, vec = np.linalg.eigh(block)
    check(block @ vec[:, -1], eig[-1]*vec[:, -1])
    assert eig[-1] - eig[-2] > 1e-6
    return eig[-1], eig[-2], vec[:, -1]/pair


def model(g, v, *, peak_only_mode=False):
    _, L, _ = g.shape
    k = (2*np.pi/L) * np.moveaxis(np.indices((L, L)), 0, -1)
    bare = U + 2*v*np.cos(k).sum(axis=-1)
    s = np.diag([U, v, v, v, v])
    c = np.broadcast_to(s, (L, L, 5, 5)).copy()
    c[..., 0, 0] -= 2*bare
    direct = np.zeros_like(c)
    direct[..., 0, 0] = bare
    direct = project(direct, k)
    spins, charges, pairs, ps, pc, spin_vertex = [], [], [], [], [], []
    for unit in (False, True):
        chi, w = bubbles(g, unit)
        fs, spin_poles = ladder(chi, s)
        fc, charge_poles = ladder(chi, c)
        spin_vertex.append(fs)
        spins.append(-.5*project(fs, k))
        charges.append(-.5*project(fc, k))
        pairs.append(np.sqrt(w[1:L//2, :L//2+1].ravel()))
        ps.append(spin_poles)
        pc.append(charge_poles.max())

    rows, values = [], {}
    settings = ((0, 0, 0), (1, 0, 0)) if peak_only_mode else product((0, 1), repeat=3)
    for spin, charge, pair in settings:
        h = direct + spins[spin] + charges[charge]
        lam, second, gap = solve(h, pairs[pair])
        values[spin, charge, pair] = lam
        # Project all gaps in the same, uncorrected pair metric.
        gap0 = gap*pairs[0]
        gap0 /= np.linalg.norm(gap0)
        if not rows:
            finite_gap = gap0
        rows.append(dict(L=L, V=v, spin_tail=spin, charge_tail=charge, pair_tail=pair,
                         spin_pole=ps[spin].max(), charge_pole=pc[charge],
                         eigenvalue=lam, runner_up=second, overlap2=(gap0 @ finite_gap)**2))
    if v != 1.2:
        return rows, None

    # Select transfers by the largest spin-ladder pole indicator alone.
    # Require one complete square-symmetry orbit, invariant under correction.
    hit = np.abs(ps[0] - ps[0].max()) < 1e-9
    np.testing.assert_array_equal(hit, np.abs(ps[1] - ps[1].max()) < 1e-9)
    qx, qy = sorted((min(a, L-a) for a in np.argwhere(hit)[0]), reverse=True)
    star = {((sx*x) % L, (sy*y) % L)
            for sx, sy in product((1, -1), repeat=2)
            for x, y in ((qx, qy), (qy, qx))}
    assert {tuple(q) for q in np.argwhere(hit)} == star
    peak = -.5*project((spin_vertex[1] - spin_vertex[0])*hit[..., None, None], k)
    fixed = direct + charges[0]
    peak_only = solve(fixed + spins[0] + peak, pairs[0])[0]
    rest_only = solve(fixed + spins[1] - peak, pairs[0])[0]
    off, on = values[0, 0, 0], values[1, 0, 0]
    share = .5*((peak_only - off) + (on - rest_only))/(on - off)
    return rows, dict(L=L, qx=qx, qy=qy, multiplicity=hit.sum(), pole_off=ps[0].max(),
                      pole_on=ps[1].max(), off=off, peak_only=peak_only, rest_only=rest_only,
                      spin_on=on, peak_share=share)


def peak_control(work, L):
    """Return the V=1.2 spin peak test for a chosen even grid."""
    return model(load(Path(work), L, 1.2), 1.2, peak_only_mode=True)[1]


def run(work):
    with (work/"physics.csv").open() as stream:
        refs = {(int(x["L"]), float(x["V"]), int(x["static_tails"] == "unit")): x
                for x in csv.DictReader(stream) if x["arm"] == "bond"}
    rows, peaks = [], []
    for L, v in product(GRIDS, (0., .8, 1.2)):
        batch, peak = model(load(work, L, v), v)
        for row in batch:
            if row["spin_tail"] == row["charge_tail"] == row["pair_tail"]:
                ref = refs[L, v, row["pair_tail"]]
                for key in ("spin_pole", "charge_pole", "eigenvalue", "runner_up"):
                    check(row[key], float(ref[key]), 1.e-7)
        rows.extend(batch)
        if peak:
            peaks.append(peak)
    return rows, peaks


def validate(rows, peaks):
    assert len(rows) == 96 and len(peaks) == 4
    for L, st, ct, pt in product(GRIDS, (0, 1), (0, 1), (0, 1)):
        eig = [r["eigenvalue"] for r in rows
               if (r["L"], r["spin_tail"], r["charge_tail"], r["pair_tail"]) == (L, st, ct, pt)]
        assert len(eig) == 3 and eig[0] < eig[1] < eig[2]
    for p in peaks:
        assert p["multiplicity"] == 4 and p["off"] < p["peak_only"] < p["spin_on"]
        assert p["off"] < p["rest_only"] < p["spin_on"]


def main():
    if not __debug__:
        raise ValueError("Enable assertions for these checks.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="directory with the 12 grids and physics.csv")
    p.add_argument("--write", type=Path, help="save both tables here instead of comparing")
    args = p.parse_args()
    rows, peaks = run(args.work)
    validate(rows, peaks)
    for name, table in (("split_tails.csv", rows), ("spin_peak.csv", peaks)):
        if args.write:
            args.write.mkdir(parents=True, exist_ok=True)
            with (args.write/name).open("x", newline="") as stream:
                writer = csv.DictWriter(stream, list(table[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)
        else:
            with Path(__file__).with_name(name).open() as stream:
                for ref, row in zip(csv.DictReader(stream), table, strict=True):
                    assert set(ref) == set(row)
                    check([float(ref[key]) for key in row], list(row.values()), 1.e-7)
            print(f"Verified {len(table)} rows of {name}.")


if __name__ == "__main__":
    main()
