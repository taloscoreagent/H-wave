"""Verify the gap projections at the common threshold, optionally with H-wave."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ladder import calculate, table
import numpy as np
from scipy.optimize import brentq

from contour import Projection, contour, hopping, isolate

TEMP, V0 = .15050769871410216, .37022377431997633


def trace(sc, projection, size):
    """Trace projected gap with an explicitly sewn time-reversed band partner."""
    angles = np.arange(size+1)*2*np.pi/size
    mu = projection.mu
    points = contour(mu, angles)
    f, _, gap = projection.evaluate(points)
    x, y = points.T
    d = mu-.095*np.cos(x)
    np.testing.assert_allclose(f[:, 0], 0, rtol=0, atol=1e-11)
    r, ab, v = table(sc / "transfer.dat")
    h = np.zeros((len(points), 2, 2), complex)
    for shift, (a, b), value in zip(r, ab, v):
        h[:, a, b] += value*np.exp(1j*(points @ shift))
    a, b = hopping(x)
    np.testing.assert_allclose(h, h.conj().swapaxes(1, 2), atol=1e-12, rtol=0)
    np.testing.assert_allclose(h[:, 0, 1], a+b*np.exp(1j*y), atol=1e-12, rtol=0)
    energies, bands = np.linalg.eigh(h)
    np.testing.assert_allclose(energies[:, 1], mu, atol=1e-11, rtol=0)
    assert np.max(energies[:, 0]) < mu
    # In the spin-free real hopping convention H(-k) = H(k)*.
    # Use u(-k)=u(k)*, so u(k)† Δ(k) u(-k)* is phase independent.
    u = bands[:, :, 1]
    for phase in (1, np.exp(1j*3.71*angles[:, None])):
        v = phase*u
        partner = v.conj()
        np.testing.assert_allclose(np.einsum("kab,kb->ka", h.conj(), partner),
                                   mu*partner, atol=1e-11, rtol=0)
        amplitude = np.einsum("ka,kab,kb->k", v.conj(), gap, partner.conj())
        np.testing.assert_allclose(amplitude/projection.factor, f[:, 1]/(2*d),
                                   atol=1e-10, rtol=0)
    assert np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) < .1
    np.testing.assert_allclose(points[0], points[-1], atol=1e-11, rtol=0)
    return angles, points, f[:, 1]/(2*d)


def zeros(sc, p):
    """Return crossing positions, tangential slopes and orbital singular values."""
    def value(t):
        return p.evaluate(contour(p.mu, np.array([t])))[0][0, 1]

    def find(size):
        angles, _, gap = trace(sc, p, size)
        brackets, = np.where(gap[1:]*gap[:-1] < 0)
        ts = [brentq(value, angles[j], angles[j+1], xtol=1e-13) for j in brackets]
        return contour(p.mu, np.array(ts))

    roots = find(2048)
    np.testing.assert_allclose(roots, find(256), atol=1e-10, rtol=0)
    depth, radius = isolate(p, roots)
    _, jac, delta = p.evaluate(roots)
    # On F=G=0, the gradients of the band and projected gap are
    # grad F / (2d) and grad G / (2d), respectively.
    grad = jac / (2*(p.mu-.095*np.cos(roots[:, 0, None, None])))
    velocity = np.linalg.norm(grad[:, 0], axis=-1)
    slope = abs(np.linalg.det(grad)) / velocity
    smin = np.linalg.svd(delta, compute_uv=False)[:, 1]
    assert velocity.min() > 1e-4 and slope.min() > 1e-4
    # Check independent numerical directional derivative along the contour.
    tangent = grad[:, 0, ::-1]*[-1, 1] / velocity[:, None]
    def extension(z):
        return p.evaluate(z)[0][:, 1] / (2*(p.mu-.095*np.cos(z[:, 0])))
    t = 1e-6
    fd = (extension(roots+t*tangent) - extension(roots-t*tangent))/(2*t)
    np.testing.assert_allclose(abs(fd), slope, atol=1e-7, rtol=0)
    return np.column_stack((roots, velocity, slope, smin)), depth, radius


def normalize(x):
    phase = x[1, 0, 0, 1]
    return x / np.linalg.norm(x) * (phase.conjugate()/abs(phase))


def summary(gaps):
    s, t = (normalize(gaps[name]) for name in ("singlet", "triplet"))
    assert abs(np.vdot(s,t)) < 1e-7
    return np.vdot(abs(s),abs(t))


def check(sc, length, cutoffs, writers):
    summary_csv, root_csv = writers
    details, gaps = {}, {}
    data = calculate(sc, length, TEMP, V0, order=24, details=details, gaps=gaps)
    mu = data[0]
    independent = {}
    for cutoff in [0, *cutoffs]:
        if cutoff:
            from finite import run
            fields = {}
            values = [run(sc, length, TEMP, V0, cutoff, f, fields)
                      for f in ("input.toml", "input_triplet.toml")]
        else:
            fields, values = gaps, data[3:5]
        overlap = summary(fields)
        for name, eta, energy in zip(("singlet", "triplet"), (1, -1), values):
            r = normalize(fields[name])
            ix = (-np.arange(length)) % length
            exch = r[ix][:, ix].swapaxes(2, 3)
            error = np.linalg.norm(r-eta*exch)
            p = Projection(r, mu, eta)
            roots, depth, radius = zeros(sc, p)
            assert len(roots) == (4 if eta == 1 else 2)
            reference = normalize(gaps[name])
            diff = np.linalg.norm(reference-r*np.vdot(r, reference))
            if cutoff:
                assert diff < 2e-4*(256/cutoff)**2
                max_shift = np.max(abs(roots[:, :2]-independent[name]))
                assert max_shift < 4e-4*(256/cutoff)**2
            else:
                independent[name] = roots[:, :2]
                assert energy-details[name][0] > .10
            runner = "" if cutoff else details[name][0]
            frac = np.sum(abs(r[:, :, 0, 1])**2 + abs(r[:, :, 1, 0])**2)
            weight = np.sum(abs(r[[1, -1], 0])**2)
            summary_csv.writerow([length, cutoff, name, energy, runner, overlap, error,
                                  weight, frac, diff, len(roots), depth, radius])
            for row in roots:
                root_csv.writerow([length, cutoff, name, *row])
            print(length, cutoff, name, len(roots), "crossings", "depth", depth, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("SC", type=Path)
    parser.add_argument("output", type=Path, help="New folder for tables")
    parser.add_argument("--hwave", action="store_true", help="Also check the saved H-wave gaps")
    args = parser.parse_args()
    args.output.mkdir()
    with (args.output/"summary.csv").open("w", newline="") as stream, \
            (args.output/"roots.csv").open("w", newline="") as other:
        sw, rw = [csv.writer(f, lineterminator="\n") for f in (stream, other)]
        sw.writerow("L Nmat channel lambda second abs_overlap exchange_error pm_x_weight "
                    "AB_weight deviation roots subdivision_depth min_radius".split())
        rw.writerow("L Nmat channel kx ky speed abs_slope min_gap_singular_value".split())
        for size in (32, 48, 64, 79):
            mats = {32: (256, 512, 1024), 48: (512, 1024)}
            check(args.SC.resolve(), size, mats.get(size, ()) if args.hwave else (), (sw, rw))
