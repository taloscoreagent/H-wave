"""Check static pairing on the dressed Green function of the two-molecule model.

Use NumPy and SciPy only. Each run directory supplies coulombintra.dat,
coulombinter.dat and output/green.npz. The default checks the external
bond_green convention with g2_tail on and the particle-hole tail off.
With --chi-tail use imaginary-time quadrature and the unit tail of the
FLEX normal-state calculation. This is still a static pairing calculation.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from scipy.linalg import eigh


def bubble(g, beta, d, a, b, cell, pos, chi_tail):
    """Bond bubble from G(R,iw), for ordered bonds (0,a_i) -> (d_i,b_i)."""
    n, nw = g.shape[:2]
    if chi_tail:
        # Subtract 1/iw, sum explicitly on tau_j = j beta/M and restore
        # the analytic -1/2 there. Keep the midpoint at the jump tau=0.
        r = 2 * np.arange(nw) + 1 - nw
        g[0] -= np.eye(2) * beta / (1j * np.pi * r)[:, None, None]
        fourier = np.exp(-1j * np.pi / nw * np.outer(np.arange(nw), r))
        fwd = np.einsum("tw,rwab->rtab", fourier, g, optimize=True) / beta
        fwd[0, 1:] -= 0.5 * np.eye(2)
        rev = fwd[:, (-np.arange(nw)) % nw].copy()
        rev[:, 1:] *= -1  # fermionic antiperiodicity
        weight = beta / nw
    else:
        fwd = rev = g
        weight = 1 / beta

    chi = np.empty((n, len(d), len(d)), complex)
    for i in range(len(d)):
        for j in range(len(d)):
            back = pos(d[i] - d[j] - cell)
            x = fwd[:, :, a[i], a[j]] * rev[back, :, b[j], b[i]]
            chi[:, i, j] = -weight * x.sum(axis=1)
    if chi_tail:
        # At tau=0, averaging (x-1/2)(y+1/2) and (x+1/2)(y-1/2)
        # gives xy-1/4 for coincident pairs. Single jumps cancel.
        chi[0] += weight / 4 * np.eye(len(d))
    return chi


def check_static(path, name, result, cell, leader, bare, gap):
    """Compare against independent H-wave output, allowing a global phase."""
    rows = json.loads((path.parent / "results.json").read_text())
    row, = [r for r in rows if r["method"] == "dressed" and r["channel"] == name]
    assert row["name"] == result["run"] and not row["past_pole"]
    for field in ("spin", "charge"):
        assert abs(float(row[field]) - result[field]) <= 5.01e-7
    value_error = abs(leader - row["eigenvalue"])
    assert value_error < 1e-10

    path = path / name
    lines = (path / "eigenvalue.dat").read_text().splitlines()
    header = dict(line[2:].split(" = ", 1) for line in lines
                  if line.startswith("# ") and " = " in line)
    assert header["g2_tail"] == "True"
    assert float(header["bond_coeff_tail_applied"]) == 0
    real, imag = map(float, header["leading_eigenvalue"].split())
    assert abs(leader - complex(real, imag)) < 1e-8
    assert abs(bare - float(header["lambda_pp"])) < 1e-8
    assert abs(leader - bare - float(header["lambda_fl"])) < 1e-8
    data = np.loadtxt(path / "gap.dat")
    L = result["L"]
    np.testing.assert_allclose(np.exp(1j * data[:, :2]),
                               np.exp(2j * np.pi / L * cell), atol=1e-8, rtol=0)
    ref = data[:, 3::2] + 1j * data[:, 4::2]
    ref /= np.linalg.norm(ref)
    gap /= np.linalg.norm(gap)
    gap_error = np.linalg.norm(gap - ref * np.vdot(ref, gap))
    assert gap_error < 1e-7
    return value_error, gap_error


def solve(root, *, chi_tail=False, check_archive=False, compare=None):
    """Return leading eigenvalues, pole indicators and diagnostics for one run."""
    if not __debug__:
        raise RuntimeError("Enable Python assertions to run these checks")
    if check_archive and not chi_tail:
        raise ValueError("The FLEX archive comparison requires --chi-tail")
    if compare and chi_tail:
        raise ValueError("The external static comparison uses the finite bubble")
    root = Path(root)
    with np.load(root / "output/green.npz") as archive:
        assert str(archive["momentum_convention"]) == "e_plus_ikR"
        assert bool(archive["scf_converged"])
        beta = float(archive["beta"])
        green, = archive["green"]
        nw, n, na, nb = green.shape
        L = math.isqrt(n)
        assert 3 <= L <= 20 and L * L == n and na == nb == 2
        assert beta > 0 and nw > 0 and nw % 2 == 0
        cell = np.indices((L, L)).reshape(2, n).T
        np.testing.assert_array_equal(archive["freq_index"], np.arange(nw))
        np.testing.assert_array_equal(archive["wavevector_index"] % (L, L, 1),
                                      np.c_[cell, np.zeros(n, dtype=int)])
    result = dict(run=root.name, L=L, Nmat=nw, T=1/beta, chi_tail=chi_tail)

    def pos(r):
        return np.ravel_multi_index(np.moveaxis(r, -1, 0), (L, L), mode="wrap")

    neg = pos(-cell)
    np.testing.assert_allclose(green[::-1, neg], green.conj(), atol=1e-10, rtol=0)
    phase = np.exp(2j * np.pi / L * (cell @ cell.T))

    def transform(x, matrix):
        return (matrix @ x.reshape(n, -1)).reshape(x.shape)

    # Retain only the 14 rows on which the density interactions act.
    tables = []
    for kind in ("intra", "inter"):
        file = root / f"coulomb{kind}.dat"
        assert set(file.read_text().splitlines()[3].split()) == {"1"}
        tables.append(np.loadtxt(file, skiprows=4))
    rows = np.vstack(tables)
    assert rows.shape == (14, 7) and np.all(rows[:, [2, 6]] == 0)
    np.testing.assert_array_equal(rows[:, :5], rows[:, :5].astype(int))
    d = rows[:, :2].astype(int)
    a, b = rows[:, 3:5].astype(int).T - 1
    assert set(a) == set(b) == {0, 1}
    w = rows[:, 5]
    assert list(zip(a[:2], b[:2])) == [(0, 0), (1, 1)] and not d[:2].any()
    direct = np.zeros((n, 2, 2))
    np.add.at(direct, (pos(d), a, b), w)
    assert np.count_nonzero(direct) == len(w)
    result["V0"] = direct[0, 0, 1]
    np.testing.assert_allclose(direct, direct[neg].transpose(0, 2, 1), atol=1e-14)
    g = transform(green.swapaxes(0, 1), phase.conj() / n)
    chi = transform(bubble(g, beta, d, a, b, cell, pos, chi_tail), phase)
    np.testing.assert_allclose(chi, chi.conj().swapaxes(-1, -2), atol=1e-11, rtol=0)

    def ladder(v, label):
        product = chi @ v
        levels = np.linalg.eigvals(product)
        pole = levels.real.max()
        assert abs(levels.imag).max() < 1e-8 and pole < 1
        q = cell[levels.real.max(axis=1).argmax()] / L
        result[label + "_qx"], result[label + "_qy"] = q
        dressed = np.linalg.solve(np.eye(len(w)) - product, chi)
        if check_archive:
            # The archive labels rows by the displacement opposite to d.
            with np.load(root / "output/chiq.npz") as f:
                assert bool(f["scf_converged"])
                assert int(f["nmat"]) == nw
                shifts = list(map(tuple, f["longitudinal_bond_delta_r"][:, :2]))
                idx = 4 * np.array([shifts.index(tuple(-r)) for r in d]) + 2*a + b
                full = f["longitudinal_bond_chi_" + label]
                error = abs(full[:, idx][:, :, idx] - dressed).max()
                result["archive_error_" + label] = error
                # Last-map input and saved Green differ by the SCF residual.
                assert error < 1e-6
        fluct = transform(v @ dressed @ v, phase.conj() / n)
        assert abs(fluct.imag).max() < 1e-10
        return fluct.real, pole

    spin = np.diag(w)
    neg_charge = np.broadcast_to(spin, chi.shape).astype(complex)
    neg_charge[:, :2, :2] -= 2 * transform(direct, phase)
    fs, result["spin"] = ladder(spin, "s")
    fc, result["charge"] = ladder(neg_charge, "c")

    # Pair metric P with the leading 1/w^2 complement outside the grid.
    pp = np.einsum("wkac,wkbd->kabcd", green, green[::-1, neg]).reshape(n, 4, 4) / beta
    r = 2 * np.arange(nw) + 1 - nw
    pp += beta * (0.25 - (1/r**2).sum()/np.pi**2) * np.eye(4)
    pair = transform(pp, phase.conj() / n)
    assert abs(pair.imag).max() < 1e-10
    metric = pair.real[pos(cell[:, None] - cell)].transpose(0, 2, 1, 3).reshape(4*n, 4*n)
    np.testing.assert_allclose(metric, metric.T, atol=1e-11, rtol=0)
    reverse = (4*neg[:, None] + [0, 2, 1, 3]).ravel()

    # Scatter the two response blocks into the pair vertex. Outgoing pair
    # (0,a_i),(R+d_j,b_j), incoming pair (d_i,b_i),(R,a_j).
    spin_block = np.zeros_like(metric)
    charge_block = np.zeros_like(metric)
    for i in range(len(w)):
        for j in range(len(w)):
            out = 4*pos(cell + d[j]) + 2*a[i] + b[j]
            inp = 4*pos(cell - d[i]) + 2*b[i] + a[j]
            spin_block[out, inp] += fs[:, i, j]
            charge_block[out, inp] -= 0.5*fc[:, i, j]
    for block in (spin_block, charge_block):
        np.testing.assert_allclose(block, block.T, atol=1e-11, rtol=0)

    for eta, name, tag in [(1, "singlet", "S"), (-1, "triplet", "T")]:
        vertex = np.diag(direct.ravel()) + (0.5 + eta)*spin_block + charge_block
        # Solve -V P gap = lambda gap in an orthonormal parity basis Q.
        # With Q^T P Q = F F^T, use the symmetric matrix -(Q F)^T V (Q F).
        ids = np.arange(4*n)
        keep = (ids < reverse) | ((ids == reverse) & (eta == 1))
        basis = np.eye(4*n)[:, keep]
        basis += eta * basis[reverse]
        basis /= np.linalg.norm(basis, axis=0)
        factor = np.linalg.cholesky(basis.T @ metric @ basis)
        B = basis @ factor
        values, vectors = eigh(-B.T @ vertex @ B)
        leader, z = values[-1], vectors[:, -1]
        gap = basis @ np.linalg.solve(factor.T, z)
        err = np.linalg.norm(vertex @ metric @ gap + leader*gap) / np.linalg.norm(gap)
        assert err < 1e-9
        # Signed Rayleigh contributions, evaluated on this channel's mode.
        y = B @ z
        bare = -np.dot(direct.ravel(), y**2)
        fl_spin = -(0.5 + eta) * (y @ spin_block @ y)
        fl_charge = -(y @ charge_block @ y)
        assert abs(leader - bare - fl_spin - fl_charge) < 1e-11
        result[name] = leader
        result["bare_" + tag] = bare
        result["fl_spin_" + tag] = fl_spin
        result["fl_charge_" + tag] = fl_charge
        result["residual_" + tag] = err
        if compare:
            err_v, err_g = check_static(root / compare, name, result, cell, leader, bare,
                                        phase @ gap.reshape(n, 4))
            result["value_error_" + tag] = err_v
            result["gap_error_" + tag] = err_g
    result["triplet_minus_singlet"] = result["triplet"] - result["singlet"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--chi-tail", action="store_true")
    parser.add_argument("--check-archive", action="store_true",
                        help="compare ladders to output/chiq.npz with --chi-tail")
    parser.add_argument("--compare", help="path to static/dressed within each run")
    args = vars(parser.parse_args())
    runs = args.pop("runs")
    rows = [solve(root, **args) for root in runs]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
