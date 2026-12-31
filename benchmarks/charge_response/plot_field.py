"""Redraw the figure from the independent band sums and H-wave outputs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
data = np.loadtxt(here / "scan.csv", skiprows=1, delimiter=",")
h, row, full, long, trans = data[data[:, 0] == 24, 1:].T
sample = [dict(s.split("=") for s in line.split())
          for line in (here / "lattice.txt").read_text().splitlines()]
sample = sorted((float(r["h"]), float(r["min_chi_c"]), float(r["min_chi_nn"]))
                for r in sample if r["L"] == "24" and r["Nmat"] == "1024")
assert len(sample) == 2
assert min(row) < 0 < min(full) and max(max(long), max(trans)) < 1
ink, muted, rust, blue = "#173348", "#456278", "#B44921", "#006888"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.2,
                     "text.color": ink, "axes.labelcolor": muted,
                     "xtick.color": muted, "ytick.color": muted})
fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 6.1))
fig.subplots_adjust(left=.077, right=.968, top=.728, bottom=.225, wspace=.23)
fig.text(.044, .912, "One spin row changes sign while the full charge response stays positive",
         size=17.3, weight="bold")
fig.text(.045, .853, "Single-band Hubbard model     /     U = 4     /     μ = −2     /     T = 0.2     /     24 × 24 momenta     /     energy in hopping units",
         size=11, color=muted)
for ax in (a, b):
    ax.set_xlim(-1.015, 1.015)
    ax.spines[:].set_visible(False)
    ax.set_facecolor("#F4F7FA")
    ax.set_xticks([-1, -.5, 0, .5, 1])
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="y", lw=.65, color="#DFE8ED")
    ax.set_xlabel("Zeeman field coefficient h", labelpad=9)
    ax.axvline(0, lw=.9, color="#AABBC6", ls="--")
a.set_ylim(-.031, .249)
a.set_yticks([0, .05, .10, .15, .20])
a.set_title("Minimum over the momentum grid", loc="left", size=12.5, weight="bold", pad=11)
a.set_ylabel("Static response", labelpad=7)
a.axhline(0, color=ink, lw=1.1)
a.plot(h, row, color=rust, lw=2.4)
a.plot(h, full, color=blue, lw=2.4)
x, r, f = zip(*sample)
for vals in (r, f):
    a.scatter(x, vals, edgecolor=ink, facecolor="white", lw=1.5, s=48, zorder=4)
a.text(.02, .218, "Full charge response", color=blue, weight="bold")
a.text(-.925, .086, "Spin-up row", color=rust, weight="bold")
a.annotate("Negative row sum", xy=(.58, -.013), xytext=(.21, .058),
           arrowprops={"arrowstyle": "->", "color": ink, "shrinkB": 4})
b.set_title("Largest RPA indicators", loc="left", size=12.5, weight="bold", pad=11)
b.set_ylim(.565, 1.078)
b.set_yticks([.6, .7, .8, .9, 1.])
b.set_ylabel("Dimensionless", labelpad=7)
b.axhline(1., color=ink, lw=1.1)
b.text(-.965, 1.019, "Pole threshold", weight="bold", color=ink)
b.plot(h, trans, lw=2.4, color=blue)
b.plot(h, long, lw=2.4, color=rust, ls="--")
b.text(-.94, .874, "Transverse", weight="bold", color=blue)
b.text(.03, .65, "Longitudinal", weight="bold", color=rust)
fig.text(.045, .075, "Lines connect the independent band sums. Open circles mark H-wave runs with 1,024 frequencies at h = ±0.8.",
         size=10.3, color=muted)
fig.text(.045, .036, "Both indicators remain below one at every sampled field. The change in sign does not establish a pole.",
         size=10.3, color=muted)
fig.savefig(here / "field.png", dpi=135, facecolor="white")
