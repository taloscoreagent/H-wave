"""Direct momentum sums for the square-lattice static triplet benchmark.

Inputs are the small, symmetry-projected FLEX fixtures. This calculation
imports neither the H-wave package nor its test helpers.
"""
import argparse
import csv
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np


def check(got, want, tol=1e-10):
    np.testing.assert_allclose(got, want, rtol=0, atol=tol)


def ladder(chi, vertex):
    """Return the fluctuation block and the static pole indicator."""
    prod = chi @ vertex
    eigen = np.linalg.eigvals(prod)
    check(eigen.imag, 0, 1e-8)
    pole = eigen.real.max()
    assert pole < 1, f"Static ladder reaches a pole: {pole}"
    dressed = np.linalg.solve(np.eye(5) - prod, chi)
    return vertex @ dressed @ vertex, pole


def sector(kernel, cell, k, weight, index, axis):
    """Exactly restrict the weighted matrix to one reflection sector."""
    L = int(np.sqrt(len(k)))
    x, y = cell[:, axis], cell[:, 1-axis]
    # Axis x is odd and y even. Exclude fixed points of the odd reflection.
    a = np.flatnonzero((x > 0) & (x < L//2) & (y <= L//2))
    b = index(cell[a] * (np.array([1, -1]) if axis == 0 else np.array([-1, 1])))
    c = index(-cell[b])
    d = index(-cell[a])
    # Orbits have two members on even-axis boundaries, four elsewhere.
    scale = np.where(a == b, 2., 4.)**-.5
    root = np.sqrt(weight)
    parts = []
    for full in kernel:
        v = full[a]
        unweighted = v[:, a] - v[:, c] + (a != b) * (v[:, b] - v[:, d])
        norm = root[a, None]*root[None, a] * scale[None, :]/scale[:, None]
        block = -unweighted * norm / len(k)
        check(block, block.T)
        parts.append(block)
    values, vectors = np.linalg.eigh(sum(parts))
    lam, z = values[-1], vectors[:, -1]
    assert lam > 0 and lam - values[-2] > 1e-6
    phi = np.zeros(len(k))
    phi[a] = phi[b] = z*scale
    phi[c] = phi[d] = -z*scale
    check(np.linalg.norm(phi), 1)
    # Verify the unsymmetrized equation on every k, including the axes.
    gap = phi/root
    vx = weight*gap
    apply = [-v @ vx / len(k) for v in kernel]
    err = np.linalg.norm(sum(apply) - lam*gap)/np.linalg.norm(gap)
    assert err < 1e-9
    contributions = np.array([z @ block @ z for block in parts])
    check(contributions, [vx @ y for y in apply])
    check(lam, sum(contributions))
    p = np.sin(k[:, axis])
    f = p*(np.cos(k[:, axis]) - np.cos(k[:, 1-axis]))

    def overlap(h):
        return (vx @ h)**2/(weight @ h**2)

    return dict(eigenvalue=lam, runner_up=values[-2], pp=contributions[0],
                spin=contributions[1], charge=contributions[2], f2=overlap(f),
                p2=overlap(p), residual=err), gap


def compute(path, corrected=False):
    """Both ladders on one G. Only the postprocessing changes with corrected."""
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    with np.load(path, allow_pickle=False) as z:
        L, M = int(z["L"]), int(z["nmat"])
        T, U, V = float(z["T"]), float(z["U"]), float(z["V"])
        assert z["scf_converged"] and L in (16, 20, 22, 24, 32, 48) and M > 0 and M % 2 == 0
        assert T == .02 and U == 4 and z["filling"] == .7 and 0 <= V <= 1.2
        n = L*L
        g = z["green"]
        assert g.shape == (1, M, n, 1, 1)
        G = g[0, :, :, 0, 0]

    def index(points):
        return (points[..., 0] % L)*L + points[..., 1] % L

    cell = np.indices((L, L)).reshape(2, n).T
    k = 2*np.pi/L * cell
    check(G[::-1, index(-cell)], G.conj())
    check(G[:, index(cell[:, ::-1])], G)
    check(G[:, index(cell*[1, -1])], G)
    r = np.pi*(2*np.arange(M)+1-M)
    im = T*r[M//2:, None] - np.imag(1/G[M//2:])
    meta = dict(L=L, V=V, Nmat=M, max_im_sigma=im.max(),
                positive_samples=np.count_nonzero(im > 1e-8),
                static_tails="unit" if corrected else "off")
    weight = T*np.sum(abs(G)**2, axis=0)
    if corrected:
        # Pair tail plus the coefficient of the sampled -1/2 step on the
        # interior time nodes, with midpoint value zero at the jump.
        weight += (.25 - (1/r**2).sum())/T
        G = G + (1j/T)*(1/r - .5/M/np.tan(r/(2*M)))[:, None]
    assert np.all(weight > 0)

    # Direct static particle-hole contraction over every k and frequency.
    # No conjugation in G(k,w) G(k+q,w).
    d = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])
    form = np.exp(1j*k @ d.T)
    product = -(T/n)*(G.T @ G)
    check(product.imag, 0)
    plus = index(cell[:, None] + cell)
    phases = form.conj()[:, :, None]*form[:, None, :]
    chi = (product.real[np.arange(n), plus] @ phases.reshape(n, 25)).reshape(n, 5, 5)
    if corrected:
        # Average the products on the two sides of the equal-time jump.
        chi += np.eye(5)/(4*T*M)
    check(chi, chi.conj().swapaxes(1, 2))

    W = U + 2*V*np.cos(k).sum(axis=1)
    S = np.diag([U, V, V, V, V])
    negC = np.broadcast_to(S, chi.shape).copy()
    negC[:, 0, 0] -= 2*W
    fs, spin_pole = ladder(chi, S)
    fc, charge_pole = ladder(chi, negC)
    scalar = chi[:, 0, 0].real
    C0 = 2*W - U
    assert np.all(1 - U*scalar > 0) and np.all(1 + C0*scalar > 0)
    bs = U**2*scalar/(1 - U*scalar)
    bc = C0**2*scalar/(1 + C0*scalar)

    del plus, product, phases, G, g
    q = index(cell[:, None] - cell)

    def scatter(f):
        out = np.zeros((n, n), complex)
        for i in range(5):
            for j in range(5):
                out += form[None, :, i]*form[:, None, j]*f[q, i, j]
        check(out.imag, 0)
        check(out.real, out.real.T)
        return out.real

    def analyze(arm, spin, charge, ps, pc):
        # A constant shift of W has no action on the odd subspace.
        kernel = [W[q], -.5*spin, -.5*charge]
        x, gx = sector(kernel, cell, k, weight, index, 0)
        y, gy = sector(kernel, cell, k, weight, index, 1)
        check(list(x.values()), list(y.values()), 1e-9)
        check(abs(gx @ (weight*gy[index(cell[:, ::-1])])), 1)
        check(gx @ (weight*gy), 0)
        assert x["pp"] < 1e-10
        return dict(**meta, arm=arm, spin_pole=ps, charge_pole=pc, **x,
                    splitting=abs(x["eigenvalue"] - y["eigenvalue"]))

    bond = analyze("bond", scatter(fs), scatter(fc), spin_pole, charge_pole)
    base = analyze("scalar", bs[q], bc[q], (U*scalar).max(), (-C0*scalar).max())
    if V == 0:
        check(bond["eigenvalue"], base["eigenvalue"])
    return bond, base


def verify(path):
    grids = (16, 24, 32, 48)
    expected = {(L, V, arm, tail) for L in grids for V in (0., .8, 1.2)
                for arm in ("bond", "scalar") for tail in ("off", "unit")}

    def load(file):
        with file.open() as stream:
            rows = list(csv.DictReader(stream))
        table = {}
        for row in rows:
            assert row["series"] == "cap" and int(row["Nmat"]) == 512
            key = int(row["L"]), float(row["V"]), row["arm"], row["static_tails"]
            assert key not in table
            stats = {k: float(v) for k, v in row.items()
                     if k not in ("series", "arm", "static_tails")}
            assert all(np.isfinite(list(stats.values())))
            assert stats["max_im_sigma"] < 0 and stats["positive_samples"] == 0
            assert max(stats["spin_pole"], stats["charge_pole"]) < 1
            assert max(stats["residual"], stats["splitting"]) < 1e-9
            assert 0 <= stats["p2"] < stats["f2"] <= 1
            assert stats["eigenvalue"] > stats["runner_up"]
            assert stats["pp"] <= 1e-10
            check(stats["eigenvalue"], stats["pp"] + stats["spin"] + stats["charge"])
            table[key] = stats
        assert set(table) == expected
        for L in grids:
            for tail in ("off", "unit"):
                a, b, c = (table[L, V, "bond", tail] for V in (0., .8, 1.2))
                check(a["eigenvalue"], table[L, 0., "scalar", tail]["eigenvalue"])
                assert a["eigenvalue"] < b["eigenvalue"] < c["eigenvalue"]
                for V in (.8, 1.2):
                    assert table[L, V, "bond", tail]["eigenvalue"] > table[L, V, "scalar", tail]["eigenvalue"]
        return table

    published = load(Path(__file__).with_name("physics.csv"))
    print(f"Verified {len(published)} stored rows.")
    if path is not None:
        fresh = load(path)
        for key, new in fresh.items():
            for field in ("eigenvalue", "spin", "charge", "pp", "runner_up",
                          "f2", "p2", "spin_pole", "charge_pole", "max_im_sigma"):
                check(new[field], published[key][field], 1e-7)
        print("The rerun agrees with the stored values within 1e-7.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*")
    parser.add_argument("--both", action="store_true", help="also evaluate unit static tails")
    parser.add_argument("--label", default="input", help="label for the source of the inputs")
    parser.add_argument("--grids", type=Path, help="read the twelve cap-series inputs in WORK")
    parser.add_argument("--verify", nargs="?", const="", metavar="CSV",
                        help="check the published tables and optionally compare a rerun")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions before running these checks")
    if sum((args.verify is not None, args.grids is not None, bool(args.files))) != 1:
        parser.error("Choose exactly one of --grids WORK, --verify [CSV], or input files")
    if args.verify is not None:
        verify(Path(args.verify) if args.verify else None)
        return
    if args.grids is not None:
        args.files = [args.grids/f"fix{L}-{v}-512-0-.98"/f"green_L{L}_V{v:.2f}.npz"
                      for L in (16, 24, 32, 48) for v in (0., .8, 1.2)]
        args.label, args.both = "cap", True
    writer = None
    for path in args.files:
        for corrected in ([False, True] if args.both else [False]):
            for row in compute(path, corrected):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, ["series", *row], lineterminator="\n")
                    writer.writeheader()
                writer.writerow(dict(series=args.label, **row))


if __name__ == "__main__":
    main()
