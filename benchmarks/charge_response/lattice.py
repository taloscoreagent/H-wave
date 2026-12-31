"""Check the symmetry-broken sign reversal on a dispersive Hubbard band.

Requires H-wave installed or its src directory on PYTHONPATH. No tests or
fixture files are needed. Run python lattice.py, before or after the change.
Uses the dispersion of sample/RPA and only its U = 4.0 interaction.
"""
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from field_scan import analytic
from hwave.qlms import run
from hwave.results import chi_peak, density_block, read_chi0q, read_chiq, read_spin_charge, scan


def calculate(L, h, nmat):
    mode, mu, tail, channel = "reduced", -2.0, 1.0, "c"
    Path("geom.dat").write_text("1 0 0\n0 1 0\n0 0 1\n1\n0 0 0\n")
    for op, x in (("CoulombIntra", 4), ("Extern", 1)):
        Path(op.lower() + ".dat").write_text(f"{op}\n1\n1\n1\n0 0 0 1 1 {x} 0.0\n")
    Path("transfer.dat").write_text(
        "Transfer\n1\n6\n1 1 1 1 1 1\n"
        "-1 -1 0 1 1 0.5 0.0\n-1 0 0 1 1 1.0 0.0\n0 -1 0 1 1 1.0 0.0\n"
        "0 1 0 1 1 1.0 0.0\n1 0 0 1 1 1.0 0.0\n1 1 0 1 1 0.5 0.0\n")
    toml = Path("input.toml").resolve()
    toml.write_text(f"""[log]
print_level = 0
[mode]
mode = "RPA"
calc_scheme = "{mode}"
[mode.param]
CellShape = [{L}, {L}, 1]
SubShape = [1, 1, 1]
Nmat = {nmat}
matsubara_frequency = "center"
T = 0.2
mu = {mu}
coeff_extern = {h}
coeff_tail = {tail}
[file.input]
path_to_input = "./"
[file.input.interaction]
path_to_input = "./"
Geometry = "geom.dat"
Transfer = "transfer.dat"
CoulombIntra = "coulombintra.dat"
Extern = "extern.dat"
[file.output]
path_to_output = "output"
chi0q = "chi0q"
chiq = "chiq"
""")
    run(input_file=toml)

    bare = read_chi0q(toml)
    sus = read_chiq(toml)

    def density(obj, s, t):
        return density_block(obj, s, t)[0, :, 0, 0].reshape(L, L)

    a, b = (density(bare, s, s).real for s in (0, 1))
    U = 4
    d = 1 - U**2 * a * b
    assert np.all(d > 0) and np.all(a > 0) and np.all(b > 0)
    np.testing.assert_allclose(density(sus, 0, 0), a/d, atol=1e-12, rtol=0)
    np.testing.assert_allclose(density(sus, 1, 1), b/d, atol=1e-12, rtol=0)
    for s, t in ((0, 1), (1, 0)):
        np.testing.assert_allclose(density(sus, s, t), -U*a*b/d, atol=1e-12, rtol=0)
    sc = read_spin_charge(toml)
    peak = chi_peak(sc, channel=channel)
    row = a*(1-U*b)/d
    total = (a+b-2*U*a*b)/d
    np.testing.assert_allclose(peak.meta["min_static_real"], row.min(), atol=1e-12)
    assert (row.min() < 0) == (h > 0)
    assert ("note" in peak.meta) == (h > 0)
    table = scan([toml], observables=["chi_c_min_static"])
    assert table.row(0)["chi_c_min_static"] == peak.meta["min_static_real"]
    assert any(w.kind == "instability" for w in table.problems) == (h > 0)
    assert total.min() > 0
    ae, be, p = analytic(L, h, 0.2, mu)
    de = 1 - U**2 * ae * be
    exact_row = ae*(1-U*be)/de
    err = max(abs(a-ae).max(), abs(b-be).max())
    assert err < 3e-5
    assert (exact_row.min() < 0) == (h > 0)
    assert U*np.sqrt((ae*be).max()) < 1 and U*p.max() < 1
    print(f"L={L} Nmat={nmat} h={h:+.1f} max_long={U*np.sqrt((ae*be).max()):.8f} "
          f"max_trans={U*p.max():.8f} min_chi_c={row.min():+.9f} "
          f"exact_min_chi_c={exact_row.min():+.9f} min_chi_nn={total.min():+.9f} "
          f"max_bubble_error={err:.4g}", flush=True)
    return total


if __name__ == "__main__":
    logging.disable(logging.WARNING)
    original = Path.cwd()
    for L, nmat in ((12, 512), (24, 512), (24, 1024), (36, 512), (48, 512)):
        stored = []
        for field in (0.8, -0.8):
            with TemporaryDirectory() as tmp:
                os.chdir(tmp)
                try:
                    stored.append(calculate(L, field, nmat))
                finally:
                    os.chdir(original)
        np.testing.assert_allclose(*stored, atol=1e-12, rtol=0)
