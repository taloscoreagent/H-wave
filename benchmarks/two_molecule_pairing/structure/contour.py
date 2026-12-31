"""Upper-band projection of the physical gap in the original tutorial cell."""
import numpy as np
from numpy.polynomial import Polynomial


def hopping(x):
    """The orbital Hamiltonian has equal diagonals and off-diagonal A + B exp(iy)."""
    return -.226 - .0438*np.exp(-1j*x), -.0824 - .115*np.exp(1j*x)


def contour(mu, t):
    """Parameterize the single Fermi contour counterclockwise, t in [0, 2π]."""
    # Write c = cos(x). Feasibility of y requires the polynomial Q(c) >= 0.
    aa = Polynomial([.226**2 + .0438**2, 2*.226*.0438])
    bb = Polynomial([.0824**2 + .115**2, 2*.0824*.115])
    d = Polynomial([mu, -.095])
    q = 4*aa*bb - (d**2-aa-bb)**2
    roots = [z.real for z in q.roots() if abs(z.imag) < 1e-9 and -1 < z.real < 1]
    assert mu > .095 and len(roots) == 1 and q(-1) < 0 < q(1)
    c0 = roots[0]
    assert abs(q.deriv()(c0)) > 1e-5 and d(c0)**2 > aa(c0)+bb(c0)
    x = np.arccos(c0)*np.cos(t)
    a, b = hopping(x)
    c = np.cos(x)
    cosine = (d(c)**2-aa(c)-bb(c))/(2*abs(a*b))
    y = np.sign(np.sin(t))*np.arccos(np.clip(cosine, -1, 1)) - np.angle(a.conj()*b)
    # At the joined tips arccos is ill-conditioned. The two branches coincide.
    y = np.where(abs(np.sin(t)) < 1e-12, -np.angle(a.conj()*b), y)
    return np.stack([x, (y+np.pi) % (2*np.pi)-np.pi], axis=-1)


def center(gap):
    """Normalize with Δ_AB(+x) positive. Split the Nyquist coefficient equally."""
    r = gap / np.linalg.norm(gap)
    phase = r[1, 0, 0, 1]
    assert abs(phase) > .5
    r = r * (phase.conjugate()/abs(phase))
    assert np.linalg.norm(r.imag) < 1e-7
    r = np.fft.fftshift(r.real, axes=(0, 1))
    if len(r) % 2 == 0:
        for axis in (0, 1):
            first = r.take([0], axis=axis)*.5
            r = np.concatenate([first, r.take(range(1, r.shape[axis]), axis=axis), first], axis)
    return r


def moments(r):
    """Upper bounds for the value, gradient and Hessian norm of a Fourier sum."""
    radius = np.linalg.norm(np.indices(r.shape[:2]) - len(r)//2, axis=0)
    return np.stack([(abs(r)*radius[:, :, None]**j).sum(axis=(0, 1)) for j in range(3)])


def second(a, b):
    return a[2]*b[0] + 2*a[1]*b[1] + a[0]*b[2]


class Projection:
    """F = |h|² - d² and G = 2d tr(P₊ Δ), with P₊ evaluated on the contour."""
    def __init__(self, gap, mu, eta):
        self.mu = mu
        self.factor = 1 if eta == 1 else 1j
        r = center(gap)
        # Preserve exact exchange and inversion under interpolation. Account
        # for the finite precision of H-wave's saved complex gap entries.
        exchange = r[::-1, ::-1].swapaxes(2, 3)
        inversion = r[::-1, ::-1, ::-1, ::-1]
        assert np.linalg.norm(r-eta*exchange) < 2e-7
        assert np.linalg.norm(r-eta*inversion) < 2e-7
        r = (r + eta*exchange)/2
        r = (r + eta*r[::-1, ::-1, ::-1, ::-1])/2
        self.r = r.reshape(len(r), len(r), 4)
        self.index = np.arange(len(r)) - len(r)//2
        a = np.array([.226+.0438+.0824+.115, .0438+.0824+np.sqrt(2)*.115,
                      .0438+.0824+2*.115])
        b = np.array([mu+.095, .095, .095])
        m = moments(self.r)
        self.bound = np.array([second(a, a)+second(b, b),
                               second(b, m[:, 0]+m[:, 3])+second(a, m[:, 1]+m[:, 2])])

    def evaluate(self, points):
        """Values, their gradients, and orbital gap matrices. Shape of points is (N,2)."""
        x, y = points.T
        a, b = hopping(x)
        h = a+b*np.exp(1j*y)
        d = self.mu-.095*np.cos(x)
        hx = 1j*(.0438*np.exp(-1j*x)-.115*np.exp(1j*(x+y)))
        hy = 1j*b*np.exp(1j*y)
        dx = .095*np.sin(x)
        kx = np.exp(1j*np.outer(x, self.index))
        ky = np.exp(1j*np.outer(y, self.index))
        ix = 1j*self.index
        def contract(u, v):
            return np.einsum("ia,ib,abc->ic", u, v, self.r, optimize=True)

        def combine(g, diag, off):
            return diag*(g[:, 0]+g[:, 3]) + off*g[:, 2] + off.conj()*g[:, 1]

        delta = contract(kx, ky)
        F = abs(h)**2 - d**2
        G = combine(delta, d, h)/self.factor
        assert abs(G.imag).max() < 1e-8
        df = np.column_stack([2*(hx*h.conj()).real-2*d*dx, 2*(hy*h.conj()).real])
        gx = combine(contract(kx*ix, ky), d, h) + combine(delta, dx, hx)
        gy = combine(contract(kx, ky*ix), d, h) + combine(delta, 0, hy)
        dg = (np.column_stack([gx, gy])/self.factor).real
        return np.column_stack([F, G.real]), np.stack((df, dg), axis=1), delta.reshape(-1, 2, 2)


def isolate(project, roots):
    """Floating-point exclusion of additional zeroes on the whole momentum torus.

    For each small box exclude at least one scalar zero by Taylor's theorem,
    or check the box lies in a locally injective disk around a known zero.
    """
    at_root, jac, _ = project.evaluate(roots)
    assert abs(at_root).max() < 1e-9
    # Scale each row by its Hessian bound. Inside the indicated disk
    # the change of the scaled Jacobian has norm < its least singular value.
    sigma_min = np.linalg.svd(jac/project.bound[:, None], compute_uv=False)[:, 1]
    unique_radius = .9*sigma_min/np.sqrt(2)
    assert unique_radius.min() > 1e-6
    centers = np.zeros((1, 2))
    offsets = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    for depth in range(1, 21):
        half = np.pi/2**depth
        centers = (centers[:, None]+offsets*half).reshape(-1, 2)
        rad = np.sqrt(2)*half
        vals, grads, _ = project.evaluate(centers)
        bound = rad*np.linalg.norm(grads, axis=2) + .5*rad**2*project.bound
        centers = centers[np.all(abs(vals) <= bound+1e-10, axis=1)]
        dist = np.linalg.norm(centers[:, None] - roots, axis=-1)
        centers = centers[~np.any(dist+rad < unique_radius, axis=1)]
        if not len(centers):
            return depth, unique_radius.min()
    raise ArithmeticError("Unresolved boxes in the projected zero check")
