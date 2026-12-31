"""Static singlet / triplet ladders for the H-wave two-molecule example.

NumPy and SciPy only. All 14 directed bonds including both on-site terms
are retained. Real space is used for the bare interaction, the imaginary
time integral, and the pair vertex. Translation symmetry makes every
particle-hole ladder a 14 by 14 matrix at each momentum.
"""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import expit


def table(path):
    rows = np.loadtxt(path, skiprows=4)
    assert np.all(rows[:, [2, 6]] == 0)
    assert set(path.read_text().splitlines()[3].split()) == {"1"}
    return rows[:, :2].astype(int), rows[:, 3:5].astype(int)-1, rows[:, 5]


def calculate(sc, L, T, v0=.32, order=20, onsite=.4, filling=.75, details=None, gaps=None):
    """Return mu, spin/charge indicators, S, T, T-S and eigenpair residuals.

    With either pole indicator >= 1 the last five entries are NaN.
    Only the supplied real hopping and distinct-site density model is supported.
    The optional details dict receives Rayleigh contributions for each mode.
    A gaps dict receives the real-space, unweighted physical gap matrices
    for both parity sectors, before any choice of sign or normalization.
    """
    if T <= 0 or onsite <= 0 or v0 < 0 or not 0 < filling < 1:
        raise ValueError("Invalid model parameters")
    mesh = (L, L) if np.isscalar(L) else tuple(L)
    n = np.prod(mesh)
    cell = np.indices(mesh).reshape(2, -1).T

    def pos(r):
        return np.ravel_multi_index(np.moveaxis(r, -1, 0), mesh, mode="wrap")

    def fourier(x):
        z = np.fft.ifft2(x.reshape(*mesh, -1), axes=(0, 1))
        return n*z.reshape(x.shape)

    def space(x):
        z = np.fft.fft2(x.reshape(*mesh, -1), axes=(0, 1)).reshape(x.shape)/n
        assert abs(z.imag).max() < 1e-9
        return z.real

    r, ab, v = table(sc / "transfer.dat")
    h = np.zeros((n, 2, 2))
    np.add.at(h, (pos(r), *ab.T), v)
    hk = fourier(h)
    np.testing.assert_allclose(hk, hk.conj().swapaxes(-1, -2), atol=1e-13)
    e, u = np.linalg.eigh(hk)
    mu = brentq(lambda x: expit((x-e)/T).mean()-filling, e.min()-20*T, e.max()+20*T)
    e -= mu
    proj = np.einsum("kai,kbi->kiab", u, u.conj())
    dr, pair, w = (np.concatenate(p) for p in zip(table(sc / "coulombintra.dat"),
                                                 table(sc / "coulombinter.dat")))
    a, b = pair.T
    density = np.nonzero(np.all(dr == 0, axis=1) & (a == b))[0]
    assert list(density) == [0, 1] and list(a[density]) == [0, 1]
    np.testing.assert_allclose(w[density], .4, rtol=0, atol=1e-14)
    np.testing.assert_allclose(w[np.all(dr == 0, axis=1) & (a != b)], .32, rtol=0, atol=1e-14)
    w[density] = onsite
    w[np.all(dr == 0, axis=1) & (a != b)] = v0
    direct = np.zeros_like(h)
    np.add.at(direct, (pos(dr), a, b), w)
    assert len(w) == 14 and min(mesh) >= 3
    np.testing.assert_allclose(direct, direct[pos(-cell)].transpose(0, 2, 1), atol=1e-13)

    # Evaluate the particle-hole and pair sums by imaginary-time integration.
    # X_ij,kl = integral G+(i,k) G-(j,l), G+/- = exp(-/+tau E) f(-/+E).
    # The pair bubble has G+ on both legs. Hopping is real in real space.
    nodes, weights = leggauss(order)
    tau = (nodes+1)/(2*T)
    weights = weights/(2*T)
    coeff = np.exp(-tau[:, None, None]*e - np.logaddexp(0., -e/T))
    forward = space(np.einsum("tki,kiab->ktab", coeff, proj))
    # G-(tau) = G+(beta-tau) on this symmetric quadrature.
    reverse = forward[:, ::-1]
    chi = np.empty((n, len(w), len(w)))
    for i in range(len(w)):
        for j in range(len(w)):
            x = reverse[pos(cell+dr[j]-dr[i]), :, b[i], b[j]]
            chi[:, i, j] = np.einsum(
                'kt,kt,t->k', x, forward[:, :, a[i], a[j]], weights)
    chi = fourier(chi)
    np.testing.assert_allclose(chi, chi.conj().swapaxes(-1, -2), atol=1e-11)
    f = expit(-e/T)
    np.testing.assert_allclose(chi[0, :2, :2].sum(), (f*(1-f)).sum()/(n*T), atol=1e-10)

    # On the directed bonds the exchange term is diagonal. The direct
    # charge interaction couples just the two on-site density rows.
    # For A = spin or -charge, sum A chi A + A chi A chi A + ...
    # via the resolvent of the static RPA equation.
    def ladder(A):
        product = A @ chi
        roots = np.linalg.eigvals(product)
        assert abs(roots.imag).max() < 1e-8
        pole = roots.real.max()
        if pole >= 1:
            return None, pole
        dressed = np.linalg.solve(np.eye(len(w))-product, product @ A)
        return space(dressed), pole

    spin = np.diag(w)
    negcharge = np.broadcast_to(spin, chi.shape).astype(complex)
    negcharge[:, :2, :2] -= 2*fourier(direct)
    s, ps = ladder(spin)
    c, pc = ladder(negcharge)
    if max(ps, pc) >= 1:
        return mu, ps, pc, *([np.nan]*5)

    # The real-space hopping matrix is real, so P_j(-k) = P_j(k)*.
    # Build the positive square root of the pair metric in band coordinates.
    p = np.einsum("t,tki,tkj->kij", weights, coeff, coeff)
    sqrtp = np.einsum("kij,kiac,kjbd->kabcd", np.sqrt(p), proj, proj.conj(),
                      optimize=True).reshape(n, 4, 4)

    def root(x):
        return space(sqrtp @ fourier(x.reshape(n, 4, 1))).ravel()

    # For (i,j) <- (k,l), dress the two directed bonds (i,k), (l,j).
    indices = pos(cell[:,None,:]-dr)
    out = 4*np.arange(n)[:,None,None]+2*a[:,None]+b
    inp = 4*pos(cell[:,None,None,:]-dr[:,None]-dr)+2*b[:,None]+a
    si = (indices[:,None,:], np.arange(len(w))[:,None], np.arange(len(w)))
    neg = pos(-cell)

    def channel(eta):
        fluct = (.5+eta)*s[si]-.5*c[si]
        gam = coo_matrix((fluct.ravel(), (out.ravel(), inp.ravel())),
                         shape=(4*n,4*n)).tocsr()
        bare = direct.ravel()
        assert abs(gam-gam.T).max() < 1e-11

        def project(x):
            return (x + eta*x.reshape(n,2,2)[neg].transpose(0,2,1).ravel())/2

        def apply(x):
            y = root(project(x))
            return -project(root(gam @ y + bare*y))

        op = LinearOperator((4*n,4*n), matvec=apply, dtype=float)
        vals, vecs = eigsh(op, k=2, which="LA", tol=1e-11,
                           v0=np.random.default_rng(11).normal(size=4*n))
        z = vecs[:, -1]
        residual = np.linalg.norm(apply(z)-vals[-1]*z)
        # The opposite parity contributes null vectors to the projected
        # matrix. Check that we found a physical positive eigenvalue.
        assert residual < 1e-8 and vals[-1] > 0
        assert np.linalg.norm(project(z)-z) < 1e-9
        if gaps is not None:
            # z = sqrt(P) Delta. Recover Delta with the original equation
            # to avoid taking the inverse square root of the pair metric.
            y = root(z)
            delta = -project(gam @ y + bare*y) / vals[-1]
            assert np.linalg.norm(root(delta)-z) < 1e-8
            gaps["singlet" if eta == 1 else "triplet"] = delta.reshape(*mesh, 2, 2)
        if details is not None:
            y = root(project(z))

            def expectation(block):
                return -np.sum(y[out] * block * y[inp])

            terms = [-y @ (bare*y), expectation((.5+eta)*s[si]), expectation(-.5*c[si])]
            assert abs(sum(terms)-vals[-1]) < 1e-10
            details["singlet" if eta == 1 else "triplet"] = [vals[-2], *terms]
        return vals[-1], residual

    sing, rs = channel(1)
    trip, rt = channel(-1)
    return mu, ps, pc, sing, trip, trip-sing, rs, rt
