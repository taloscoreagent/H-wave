"""Direct static Lindhard sums on finite momentum grids.

Requires NumPy and SciPy. Run python field_scan.py > scan.csv.
The energies follow sample/RPA with h sigma_z and only U = 4.
"""
import csv
import sys

import numpy as np
from scipy.special import expit


def bubble(L, energy_left, energy_right, T):
    """Direct finite-mesh Lindhard sum with the derivative at degeneracies."""
    xx, yy = np.ogrid[:L, :L]
    result = np.empty((L, L))
    fx = expit(-energy_left / T)
    fy = expit(-energy_right / T)
    for i in range(L):
        ix = (i + xx) % L
        iy = (np.arange(L)[:, None, None] + yy) % L
        d = energy_right[ix, iy] - energy_left
        close = np.abs(d) < 1e-10
        quotient = (fx - fy[ix, iy]) / np.where(close, 1, d)
        result[i] = np.where(close, fx * (1 - fx) / T, quotient).mean(axis=(1, 2))
    return result


def analytic(L, h, T, mu):
    k = np.arange(L) * 2 * np.pi / L
    x, y = np.meshgrid(k, k, indexing="ij")
    energy = 2 * (np.cos(x) + np.cos(y)) + np.cos(x + y) - mu
    up, down = energy + h, energy - h
    return bubble(L, up, up, T), bubble(L, down, down, T), bubble(L, up, down, T)


def cases():
    U, T, mu = 4., 0.2, -2.
    for L, step in ((12, 5), (24, 2), (36, 5), (48, 5)):
        for i in range(0, 101, step):
            h = i / 100
            a, b, p = analytic(L, h, T, mu)
            d = 1 - U**2 * a * b
            long_max = float(np.max(U * np.sqrt(a * b)))
            trans_max = float(np.max(U * p))
            assert long_max < 1 and trans_max < 1
            assert np.min(a) > 0 and np.min(b) > 0
            up = a * (1 - U * b) / d
            down = b * (1 - U * a) / d
            full = (a + b - 2 * U * a * b) / d
            np.testing.assert_allclose(full, up+down, rtol=1e-12, atol=1e-12)
            assert full.min() > 0 and down.min() > 0
            if h == 0.8:
                assert up.min() < 0
            yield [L, h, up.min(), full.min(), long_max, trans_max]
            # Under spin reversal the two rows exchange. The transverse
            # spin-flip bubble changes q to -q, preserving its maximum.
            if h > 0:
                yield [L, -h, down.min(), full.min(), long_max, trans_max]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["L", "h", "min_up_row", "min_full_charge",
                     "max_longitudinal", "max_transverse"])
    writer.writerows(sorted(cases()))
