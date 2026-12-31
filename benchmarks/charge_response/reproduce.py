"""Reproduce the two false positives and a genuine RPA pole crossing.

Requires H-wave installed or its src directory on PYTHONPATH. No tests or
fixture files are needed. Run python reproduce.py, before or after the change.
The table uses U = 1, T = 0.2, mu = chemical potential, h = Zeeman splitting
coefficient, spin energies h, -h, Nmat = 512, and zero hopping.
"""
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hwave.qlms import run
from hwave.results import chi_peak, density_block, read_chi0q, read_chiq, read_spin_charge, scan


def calculate(mode, h, mu, tail, channel):
    Path("geom.dat").write_text("1 0 0\n0 1 0\n0 0 1\n1\n0 0 0\n")
    for op, x in (("Transfer", 0), ("CoulombIntra", 1), ("Extern", 1)):
        Path(op.lower() + ".dat").write_text(f"{op}\n1\n1\n1\n0 0 0 1 1 {x} 0.0\n")
    toml = Path("input.toml").resolve()
    toml.write_text(f"""[log]
print_level = 0
[mode]
mode = "RPA"
calc_scheme = "{mode}"
[mode.param]
CellShape = [1, 1, 1]
SubShape = [1, 1, 1]
Nmat = 512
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
    matrix = np.array([[density_block(sus, s, t)[0, 0, 0, 0]
                        for t in (0, 1)] for s in (0, 1)])
    a, b = (density_block(bare, s, s)[0, 0, 0, 0].real for s in (0, 1))
    # From (I + chi0 V)^(-1) chi0 with chi0 = diag(a,b) and V = U sigma_x.
    determinant = 1 - a * b
    reference = np.array([[a, -a * b], [-a * b, b]]) / determinant
    np.testing.assert_allclose(matrix, reference, atol=1e-12, rtol=0)

    # Infinite-frequency one-site bubble = -f'(energy - mu).
    exact = 1 / (4 * 0.2 * np.cosh((np.array([h, -h]) - mu) / (2 * 0.2))**2)
    if tail:
        np.testing.assert_allclose([a, b], exact, atol=3e-5, rtol=0)
    else:
        # Direct sum independent of the H-wave time representation.
        iw = 1j * (2 * np.arange(512) + 1 - 512) * np.pi * 0.2
        truncated = -0.2 * np.sum((iw[:, None] + mu - np.array([h, -h]))**-2, axis=0)
        np.testing.assert_allclose([a, b], truncated, atol=1e-12, rtol=0)

    sc = read_spin_charge(toml)
    peak = chi_peak(sc, channel=channel)
    name = "chi_" + channel + "_min_static"
    table = scan([toml], observables=[name])
    assert table.row(0)[name] == peak.value
    weights = np.array([1, 1 if channel == "c" else -1])
    np.testing.assert_allclose(peak.value, reference[0] @ weights, atol=1e-12, rtol=0)
    exact_det = 1 - np.prod(exact)
    assert (determinant > 0) == (exact_det > 0)
    ev = np.linalg.eigvalsh(matrix)
    if h:
        assert determinant > 0 and ev[0] > 0 and (peak.value < 0) == (h > 0)
    elif mu:
        assert determinant > 0 and (peak.value < 0) == (tail == 0)
    else:
        assert determinant < 0 and peak.value < 0 and ev[0] < 0
    print(f"{mode:7s} h={h:+.1f} mu={mu:+.1f} tail={tail:.0f} "
          f"det={determinant:+.8f} exact_det={exact_det:+.8f} "
          f"eig=({ev[0]:+.8f}, {ev[1]:+.8f}) "
          f"chi_{channel}={peak.value:+.9f} sum_both={weights @ reference @ weights:+.9f}")
    print("  chi_peak", peak.meta.get("note"))
    print("  scan", [p.message for p in table.problems if p.kind == "instability"])


if __name__ == "__main__":
    logging.disable(logging.WARNING)
    original = Path.cwd()
    for scheme in ("reduced", "general"):
        for model in ((0.5, -0.5, 1., "c"), (-0.5, -0.5, 1., "c"),
                      (0., -2.5, 0., "c"), (0., -2.5, 1., "c"),
                      (0., 0., 1., "s")):
            with TemporaryDirectory() as tmp:
                os.chdir(tmp)
                try:
                    calculate(scheme, *model)
                finally:
                    os.chdir(original)
