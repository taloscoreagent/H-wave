"""Free square-lattice check of the cyclic Matsubara bubble at q = 0.

Give a single pole energy xi to each momentum k. For any nonzero bosonic
transfer m, the infinite sum of G_n G_(n+m) vanishes. Take the difference
G_n - G_(n+m), divide by i 2 pi T m and telescope. The same identity on a
periodic array uses m-M in place of m on the wrapped terms. Summing leaves
only the difference of the two endpoints. With d = min(m, M-m),

  chi(m) = -(1/m + 1/(M-m)) / (pi L^2)
           * sum_{k, j=M/2-d .. M/2-1} w_j / (w_j^2 + xi_k^2)

where w_j = (2j+1) pi T > 0. This expression is strictly negative. It
describes a finite periodic transform for a free propagator. A dressed
propagator need not satisfy this identity or have zero dynamic bubble.

The check below compares the formula to a direct FFT at all nonzero
transfers. It separately evaluates the unit-tail control. The bare
dispersion sets t=1 and the mean occupation per spin is 0.7. The charge
factor is U + 8V at zero momentum, U=4, V=1.2. No FLEX solve is needed.
"""
import csv
import sys

import numpy as np


def run(L, M):
    T = .02
    k = 2*np.pi*np.arange(L)/L
    e = -2*(np.cos(k[:, None]) + np.cos(k)).ravel()
    lo, hi = -4., 4.
    for _ in range(65):
        mu = .5*(lo+hi)
        filling = (1/(1+np.exp((e-mu)/T))).mean()
        if filling < .7:
            lo = mu
        else:
            hi = mu
    np.testing.assert_allclose(filling, .7, atol=1e-12, rtol=0)
    r = np.pi*(2*np.arange(M)+1-M)
    w = r[:, None]*T
    g = 1/(1j*w + mu - e)

    def cyclic(a):
        b = np.fft.fft(a, axis=0)
        return -T*np.fft.ifft((b*b[(-np.arange(M)) % M]).mean(axis=1))

    m = np.arange(1, M)
    d = np.minimum(m, M-m)
    p = w[M//2:][::-1]
    sums = (p/(p**2 + (e-mu)**2)).mean(axis=1).cumsum()
    exact = -(1/m + 1/(M-m))*sums[d-1]/np.pi
    assert np.all(exact < 0)
    direct = cyclic(g)
    error = abs(direct[1:]-exact).max()
    assert error < 1e-12
    h = g + (1j/T)*(1/r - .5/M/np.tan(r/(2*M)))[:, None]
    repaired = cyclic(h) + .25/(M*T)
    a, b = direct[M//2].real, repaired[M//2].real
    return L, M, mu, a, 1+13.6*a, b, 1+13.6*b, error


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("L", "Nmat", "mu", "nyquist", "denominator",
                     "nyquist_unit", "denominator_unit", "max_error"))
    for size in (16, 24, 32, 48):
        for count in (256, 384, 512, 1024):
            writer.writerow(run(size, count))
