"""Inspect both reduced FLEX denominators over all transfers of each saved state."""
import argparse
import csv
from pathlib import Path
import sys

from cutoff_scan import T, U, V, read_state
import numpy as np


def cyclic(g, c):
    """Scalar bubble in FFT order, with the zero bosonic transfer first."""
    M, L, _ = g.shape
    # r = beta * omega. Removing c/(i omega) and restoring the -beta*c/2
    # time-domain tail only at j=1,...,M-1 gives this effective spectrum.
    # At j=0 it keeps the midpoint, so the branch product needs a separate
    # correction: (mid-jump/2)(mid+jump/2) = mid**2 - (beta*c/2)**2.
    r = np.pi*(2*np.arange(M) + 1 - M)
    shift = (1j*c/T)*(1/r - .5/M/np.tan(.5*r/M))
    f = np.fft.fftn(g + shift[:, None, None])
    # Cyclic correlation WITHOUT conjugation. Momentum inversion is a
    # symmetry of this benchmark, so only the frequency axis is reversed.
    chi = np.fft.ifftn(f*f[(-np.arange(M)) % M])
    chi *= -T/L**2
    chi += c**2/(4*T*M)
    assert abs(chi.imag).max() < 1.e-10
    return chi.real.copy()


def compare_core(g, c, chi):
    """Compare every entry with H-wave's time-domain kernel on the same G."""
    from hwave.solver.bubble import dense_bubble
    M, L, _ = g.shape
    omega = np.pi*T*(2*np.arange(M) + 1 - M)
    full = g - (c/(1j*omega))[:, None, None]
    green = full.reshape(1, M, L*L, 1, 1)
    ref = dense_bubble(green, np.full_like(green, .5*c/T), 1/T,
                       spatial_shape=(L, L, 1), scheme="reduced", workers=1)
    err = abs(np.fft.fftshift(chi, axes=0) - ref.reshape(g.shape)).max()
    assert err < 1.e-9
    return err


def nyquist_terms(g, c, observed):
    """Separate the pole and the linear and quadratic remainder contributions."""
    M, L, _ = g.shape
    p = 2*np.arange(M//2) + 1
    a = g[M//2:].real
    d = g[M//2:].imag + 1/(np.pi*T*p[:, None, None])
    quadratic = -2*T*(a*a[::-1] + d*d[::-1]).sum()/L**2
    avg = d.mean(axis=(1, 2))
    if c:
        pole = 0.
        mixed = (2./M)*np.dot(np.tan(np.pi*p/(2*M)), avg)
    else:
        pole = -4*np.sum(1./p)/(np.pi**2*T*M)
        mixed = (4/np.pi)*np.dot(1./(M-p), avg)
    error = abs(observed - (pole + mixed + quadratic))
    assert error < 1.e-12
    return dict(pole=pole, mixed=mixed, quadratic=quadratic,
                identity_error=error, max_abs_p2a=(abs(a)*p[:, None, None]**2).max(),
                max_abs_p3d=(abs(d)*p[:, None, None]**3).max())


def inspect(path, core, v=V):
    info, g = read_state(path, v)
    M, L, _ = g.shape
    c = info["tail"]
    chi = cyclic(g, c)
    row = dict(L=L, normal_M=M, normal_tail=c, samples=chi.size,
               core_max_error=compare_core(g, c, chi) if core else "")
    h = np.cos(2*np.pi*np.arange(L)/L)
    charge = U + 4*v*(h[:, None] + h)
    for channel, interaction in (("spin", -U), ("charge", charge)):
        denom = 1. + interaction*chi
        row[channel+"_static_min"] = denom[0].min()
        row[channel+"_nonzero_min"] = denom[1:].min()
        row[channel+"_nyquist_q0"] = denom[M//2, 0, 0]
        row[channel+"_nonpositive"] = (denom <= 0).sum()
    row.update(nyquist_terms(g, c, chi[M//2, 0, 0]))
    return row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("states", type=Path, nargs="+", help="state.npz paths")
    parser.add_argument("--core", action="store_true", help="also run H-wave dense_bubble")
    args = parser.parse_args()
    rows = [inspect(path, args.core) for path in args.states]
    rows.sort(key=lambda row: (row["L"], row["normal_M"], row["normal_tail"]))
    out = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
