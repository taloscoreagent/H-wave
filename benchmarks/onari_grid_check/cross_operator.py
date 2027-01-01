"""Check small Onari grids against H-wave's static bond kernel.

Run on cutoff_states.py outputs from an H-wave checkout. The "unit"
and "free" carriers are static numerical controls for the internal kernel.
"""
import argparse
import csv
import os
from pathlib import Path
import sys
import tempfile

for var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.special import expit

root = Path(__file__).resolve().parents[2]
if (root / "src/hwave").is_dir():
    sys.path[:0] = [str(root / "src"), str(root)]

import hwave.sc as sc
from hwave.solver.eliashberg import bond
from tests import test_bond_onari_milestone as m
from tests.sc.onari_bond import generate_fixtures


def quadrature(L, M, mu):
    """Factor the missing free Matsubara products on the dispersion shells.

    For G0(iw)=R+iI at positive frequency, pair and particle-hole products
    summed over both signs are P=2T(R'R+I'I), X=2T(I'I-R'R). Subtract
    the retained free modes from exact infinite sums, then factor each
    real Gram matrix. Each row represents one auxiliary conjugate pair.
    """
    q = np.arange(L)
    c = np.cos(2*np.pi*np.minimum(q, L-q)/L)
    xi = 2*(c[:, None]+c[None, :])-mu
    e, index = np.unique(xi.ravel(), return_inverse=True)

    def difference(x, y):
        # (f(y)-f(x))/(x-y), including the removable singularity.
        d = x-y
        f = expit(-m.BETA*(x+y)/2)
        return np.divide(expit(-m.BETA*y)-expit(-m.BETA*x), d,
                         out=m.BETA*f*(1-f), where=np.abs(d) > 1.e-9)

    P = difference(e[:, None], -e[None, :])
    X = difference(e[:, None], e[None, :])
    omega = (2*np.arange(M//2)+1)*np.pi*m.T
    g0 = 1/(1j*omega[:, None]-e)

    def factor(total, part):
        omitted = total - 2*m.T*(part.T @ part)
        val, vec = np.linalg.eigh((omitted+omitted.T)/2)
        keep = val > 1.e-14
        rows = np.sqrt(val[keep, None]/(2*m.T))*vec[:, keep].T
        np.testing.assert_allclose(2*m.T*(rows.T @ rows), omitted,
                                   rtol=0, atol=1.e-12)
        return rows

    r = factor((P-X)/2, g0.real)
    i = factor((P+X)/2, g0.imag)
    return np.vstack([r, 1j*i])[:, index]


def core(L, V, carrier, pair_tail):
    topo, _, split = bond._resolve_bond_topology(
        m._interactions(V, True), {"rvec": np.eye(3)}, 1, None)
    (A, n), _, attr = bond._build_bond_operator(
        topo, split, carrier, 1, *m._kgrid(L), m.BETA, "triplet",
        bond_max_shells=None, bond_memory_cap_gb=0.0, g2_tail=pair_tail)
    vals, gaps = m._odd_spectrum(A, n, attr["weight"], L, n_ev=4)
    np.testing.assert_allclose(vals[::2], vals[1::2], atol=1.e-10, rtol=0)
    residual = max(np.linalg.norm(A.matvec(g)-v*g)/np.linalg.norm(g)
                   for v, g in zip(vals, gaps))
    if not np.isfinite(residual) or residual > 1.e-10:
        raise ArithmeticError(f"Large residual {residual}")
    return vals[0], vals[2], residual


def external_entry(path, L, V, M, pair_default):
    """Independent public entry point for the two external file policies."""
    with tempfile.TemporaryDirectory() as tmp:
        indir = str(Path(tmp) / "input")
        outdir = str(Path(tmp) / "output")
        generate_fixtures._write_inputs(indir, V)
        eli = dict(chi0q_mode="calc", bond_channels=True, bond_green=str(path),
                   pairing_type="triplet", init_gap="f_x", solver_mode="eigenvalue",
                   num_eigenvalues=6)
        if not pair_default:
            eli["g2_tail"] = False
            eli["bond_coeff_tail"] = 1.0
        params = dict(T=m.T, CellShape=[L, L, 1], SubShape=[1, 1, 1],
                      Nmat=M, filling=m.FILLING)
        files = dict(path_to_input=indir, Geometry="geom.dat",
                     Transfer="transfer.dat", CoulombIntra="coulombintra.dat",
                     CoulombInter="coulombinter.dat")
        sc.calc_eliashberg({
            "mode": {"param": params},
            "file": {"input": {"interaction": files},
                     "output": {"path_to_output": outdir}},
            "eliashberg": eli,
        })
        file = Path(outdir) / "eigenvalue.dat"
        lines = file.read_text().splitlines()
        hdr = {}
        for line in lines:
            if line.startswith("#") and "=" in line:
                key, _, val = line.lstrip("# ").partition("=")
                hdr[key.strip()] = val.strip()
        if (float(hdr["bond_coeff_tail_applied"]) != 0.
                or float(hdr["bond_coeff_tail_requested"]) != 1.
                or hdr["g2_tail"] != str(pair_default)):
            raise ValueError("Unexpected external Green function tail policy")
        first = float(np.loadtxt(file, ndmin=2, usecols=0)[0, 0])
        np.testing.assert_allclose(first, float(hdr["lambda_rayleigh"]),
                                   rtol=0, atol=1.e-8)
        return first


def evaluate(path, L, V, M, mu):
    external = bond._build_bond_green(np.empty((L, L, 1, 1)), None, None,
                                      m.BETA, M, 1., str(path))
    if external.coeff_tail_applied != 0. or external.green0_tail is not None:
        raise ValueError("External G bubble policy changed")
    green = external.deflated_kw
    np.testing.assert_equal(green.shape, (1, M, L*L, 1, 1))
    # Reuse H-wave's splitter only, without running the spin-orbital solver.
    deflated, tail = bond._so_borrowed_bubble_inputs(green, m.BETA, 1.)
    unit = external._replace(deflated_kw=deflated, green0_tail=tail,
                             coeff_tail_applied=1., source="unit_control")
    # Static product quadrature only. Never interpret these rows as physical
    # frequencies or pass them to a dynamical solver.
    extra = quadrature(L, M, mu)[None, :, :, None, None]
    aux = np.concatenate((extra[:, ::-1].conj(), green, extra), axis=1)
    free = bond._BondGreen(bond._green_canonical_to_sc(aux, (L, L, 1)),
                            aux, None, 0., 0., "free_control")
    row = dict(window=M, extra_pairs=extra.shape[1])
    residuals = []
    for tag, c, pair in [("finite", external, False), ("pair", external, True),
                         ("unit", unit, True), ("free", free, False)]:
        val, second, res = core(L, V, c, pair)
        row[tag] = val
        row[tag+"_second"] = second
        residuals.append(res)
    row["max_residual"] = max(residuals)
    for tag in ("finite", "pair"):
        val = external_entry(path, L, V, M, tag == "pair")
        row[tag+"_entry"] = val
        np.testing.assert_allclose(val, row[tag], atol=1.e-8, rtol=0)
    return row


def compare(work, L, tail, low, high):
    for M in (low, high):
        path = work / f"L{L}-M{M}-c{tail}" / "state.npz"
        with np.load(path) as z:
            for name, val in dict(L=L, M=M, tail=tail, V=1.2, U=m.U,
                                  T=m.T, filling=m.FILLING).items():
                if z[name] != val:
                    raise ValueError(f"{path}: unexpected {name}")
            g, mu = z["g"], float(z["mu"])
            np.testing.assert_equal(g.shape, (M, L, L))
            if not (0 <= z["residual"] < 1.e-10 and z["max_im"] < 0
                    and np.isfinite(mu) and np.isfinite(g).all()):
                raise ValueError(f"{path}: invalid normal state")
        # The restricted state keeps the high-cutoff mu and all central
        # samples unchanged. There is no refit or new normal-state solve.
        for count in ([low] if M == low else [low, high]):
            lo = (M-count)//2
            with tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp) / "green.npz"
                np.savez(file, green=g[lo:lo+count].reshape(1, count, L*L, 1, 1))
                vals = evaluate(file, L, 1.2, count, mu)
            yield dict(L=L, normal_tail=tail, normal_M=M, **vals)


def check_scan(rows, tables):
    """Compare both odd doublets against independently computed FFT spectra."""
    def key(r):
        return tuple(int(r[k]) for k in ("L", "normal_tail", "normal_M", "window"))

    ref = {}
    for table in tables:
        with table.open() as f:
            for r in csv.DictReader(f):
                ref[key(r), r["rule"]] = [float(r["leading"]), float(r["second"])]
    for r in rows:
        for rule in ("finite", "pair", "unit", "free"):
            np.testing.assert_allclose(
                [r[rule], r[rule+"_second"]], ref[key(r), rule],
                rtol=0, atol=1.e-10, equal_nan=False, err_msg=f"{key(r)} {rule}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="cutoff_states.py output directory")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--widths", type=int, nargs="+", default=[20, 22])
    p.add_argument("--low", type=int, default=512)
    p.add_argument("--high", type=int, default=4096)
    p.add_argument("--scan", nargs="+", type=Path, help="cutoff_scan.py CSV files")
    a = p.parse_args()
    if not (0 < a.low < a.high) or any(x % 2 for x in [a.low, a.high, *a.widths]):
        p.error("Use even grids and even cutoffs with 0 < low < high")
    rows = [row for L in a.widths for c in (0, 1)
            for row in compare(a.work, L, c, a.low, a.high)]
    if a.scan:
        check_scan(rows, a.scan)
    with a.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
