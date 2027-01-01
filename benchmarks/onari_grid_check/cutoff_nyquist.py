"""Pure-pole control and dressed charge denominators at q=0 and m=M/2."""
import argparse
import csv
import sys
from pathlib import Path

from cutoff_dynamic import cyclic, T, U, V
import numpy as np


def pure(M):
    """Check the cyclic sums on G=1/(i omega), with no dispersion."""
    r = np.pi * (2*np.arange(M) + 1 - M)
    g = (1/(1j*T*r))[:, None, None]
    odd_sum = np.sum(1/(2*np.arange(M//2) + 1))
    nyquist = -4*odd_sum/(np.pi**2*T*M)
    np.testing.assert_allclose(cyclic(g, 0)[M//2, 0, 0], nyquist, atol=1.e-12, rtol=0)
    unit = cyclic(g, 1)[:, 0, 0]
    np.testing.assert_allclose(unit[0], .25/T, atol=1.e-12, rtol=0)
    np.testing.assert_allclose(unit[1:], 0, atol=1.e-12, rtol=0)
    return 1. + (U+8*V)*nyquist


def series(path, L):
    with path.open() as f:
        table = {(int(r["normal_M"]), int(r["normal_tail"])): float(r["charge_nyquist_q0"])
                 for r in csv.DictReader(f) if int(r["L"]) == L}
    if not table:
        raise ValueError(f"No grid for L={L}")
    previous = None
    for M in sorted({m for m, _ in table}):
        off, unit = table[M, 0], table[M, 1]
        y = M*(1-off)
        slope = "" if previous is None else (y-previous[1])/np.log(M/previous[0])
        yield dict(L=L, M=M, pure_D0=pure(M), dressed_D0=off, dressed_D1=unit,
                   off_log_slope=slope, pure_asymptotic_slope=2*(U+8*V)/(np.pi**2*T),
                   unit_scaled=M**2*(unit-1))
        previous = M, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="cutoff_dynamic.csv")
    parser.add_argument("--width", type=int, default=20)
    args = parser.parse_args()
    rows = list(series(args.table, args.width))
    out = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
