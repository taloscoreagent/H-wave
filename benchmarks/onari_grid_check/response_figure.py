"""Plot the response denominator and self-energy on the same normal states."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("work", type=Path, help="output of reproduce.py WORK --matrix all")
p.add_argument("png", type=Path)
args = p.parse_args()
with Path(__file__).with_name("response.csv").open() as f:
    table = {(int(r["Nmat"]), int(r["coeff_tail"])): r for r in csv.DictReader(f)
             if r["L"] == "32" and r["V"] == "1.2"}

ink, sub = "#162E42", "#41596B"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "axes.labelcolor": sub,
                     "xtick.color": sub, "ytick.color": sub, "font.size": 10})
fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 6.25))
fig.subplots_adjust(left=.075, right=.95, top=.68, bottom=.22, wspace=.25)
fig.text(.044, .918, "A high-frequency failure hidden by a converged residual",
         fontsize=18.4, weight="bold")
fig.text(.045, .853, "Single-band FLEX   /   32 × 32 momenta   /   U = 4   /   V = 1.2   /   T = 0.02   /   filling parameter 0.7",
         color=sub, fontsize=11.5)
curves = [
    (256, 0, "0", "#BF451D", "-", "256 frequencies"),
    (512, 0, ".98", "#1266A1", "--", "512 frequencies, initial pole cap"),
    (256, 1, "0", "#007965", "-.", "256 frequencies, unit tail"),
]
handles = []
for M, tail, cap, color, ls, label in curves:
    d = args.work/f"fix32-1.2-{M}-{tail}-{cap}"
    with np.load(d/"chi0q.npz") as z:
        assert not z["wavevector_index"][0].any()
        chi = z["chi0q"][M//2::-1, 0, 0, 0].real
    with np.load(d/"green.npz") as z:
        assert abs(float(z["beta"])-50) < 1.e-10
        g = z["green"][0, M//2:, :, 0, 0]
    x = np.arange(M//2+1)*2/M
    y = (2*np.arange(M//2)+1)/M
    D = 1 + 13.6*chi
    peak = (y*np.pi*M*.02) - (1/g).imag.min(axis=1)
    row = table[M, tail]
    np.testing.assert_allclose([D[-1], peak.max()],
                               [float(row["nyquist_q0"]), float(row["max_im_sigma"])],
                               rtol=0, atol=1e-7)
    for ax, xx, yy in [(a,x,D), (b,y,peak)]:
        ax.plot(xx, yy, lw=2.1, ls=ls, color=color, zorder=3)
    handles.append(Line2D([], [], color=color, ls=ls, lw=2.5, label=label))
    if M == 256 and not tail:
        a.scatter(1., D[-1], s=46, facecolor=color, edgecolor="white", zorder=4)
        b.scatter(y[peak.argmax()], peak.max(), s=46, facecolor=color, edgecolor="white", zorder=4)
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.035,.82), frameon=False,
           ncol=3, fontsize=10.5, handlelength=3.2, columnspacing=2.6)
for ax, title, axis in [(a, "Charge denominator at q = 0", "Bosonic frequency"),
                        (b, "Largest Im Σ over all momenta", "Fermionic frequency")]:
    ax.set_title(title, color=ink, fontsize=12.3, weight="bold", loc="left", pad=12)
    ax.set_xlim(-.01, 1.023)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dce5ea", lw=.9)
    ax.tick_params(length=0, pad=5)
    ax.axhline(0, color=ink, lw=1.1)
    ax.set_xlabel(axis + " / (π T Nmat)", labelpad=9)
a.set_ylim(-.52, 3.14)
a.set_yticks([0,1,2,3])
a.axhspan(-.52, 0, color="#FDF0E9")
b.set_ylim(-.88, 2.04)
b.set_yticks([-.5,0,.5,1,1.5,2])
b.axhspan(0, 2.04, color="#FDF0E9")
a.text(.62, -.34, "−0.200 at cutoff", color=curves[0][3], weight="bold")
b.text(.60, 1.72, "+1.744 peak", color=curves[0][3], weight="bold")
b.text(.04, .20, "Noncausal region", color="#93401E", fontsize=10)
fig.text(.045, .080, "All three runs pass the static pole check. The uncorrected 256-frequency run has 10,340 positive Im Σ samples.",
         fontsize=10.4, color=sub)
fig.text(.045, .038, "The horizontal scale uses each run’s own cutoff. All temperatures and frequencies are in the model’s energy units.",
         fontsize=10.4, color=sub)
fig.savefig(args.png, dpi=130)
