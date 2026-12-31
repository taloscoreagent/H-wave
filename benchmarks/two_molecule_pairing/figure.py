"""Plot the two local thresholds and their small difference."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D
import numpy as np

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data"


def rows(name):
    with (folder / name).open() as stream:
        return list(csv.DictReader(stream))


def points(size):
    pairs = {}
    for r in rows("thresholds.csv"):
        if int(r["L"]) == size:
            pairs.setdefault(float(r["V0"]), {})[r["channel"]] = float(r["T"])
    return np.array([(v, d["singlet"], d["triplet"]) for v, d in sorted(pairs.items())]).T


x, s, t = points(32)
x2, s2, t2 = points(48)
cross = rows("crossing.csv")[-1]
vx, tx = float(cross["V0"]), float(cross["T"])
ink, muted = "#132F44", "#465F75"
red, blue = "#B34324", "#006995"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "axes.labelcolor": muted,
                     "xtick.color": muted, "ytick.color": muted, "font.size": 10.5})
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 6.25))
fig.subplots_adjust(left=.083, right=.965, bottom=.213, top=.737, wspace=.245)
fig.text(.044, .917, "Two pairing channels reach the same threshold", weight="bold", size=19)
fig.text(.045, .857, "Static two-molecule Hubbard model    /    U = 0.4    /    ¾ filling    /    temperatures and interactions in model units",
         size=11.4, color=muted)
for ax in (a, b):
    ax.spines[:].set_visible(False)
    ax.set_facecolor("#F4F7F9")
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="y", color="#DBE3E9", lw=.72)
    ax.set_xlabel("In-cell interaction V₀", labelpad=9)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
a.set_title("Temperature where λ reaches 1", size=12, loc="left", weight="bold", pad=14)
a.set_ylabel("Threshold temperature", labelpad=8)
a.set_xlim(.315, .425)
a.set_ylim(.105, .187)
a.set_xticks(np.arange(.32, .43, .02))
a.set_yticks(np.arange(.11, .19, .01))
a.plot(x, s, color=red, linewidth=2.6, marker="o", ms=8, label="Singlet")
a.plot(x, t, color=blue, linewidth=1.2, marker="D", ms=4, markeredgecolor="white",
       markeredgewidth=.65, label="Triplet")
a.scatter([vx], [tx], s=160, facecolors="none", edgecolors=ink, linewidths=1.5, zorder=5)
a.annotate(f"Both reach 1 at\nV₀ ≈ {vx:.5f}\nT ≈ {tx:.5f}", xy=(vx, tx),
           xytext=(.382, .127), fontsize=10.4, weight="bold",
           arrowprops=dict(arrowstyle="->", color=ink, shrinkB=8))
a.legend(loc="upper left", frameon=False, fontsize=9.5, borderpad=.75)
b.set_title("Which channel reaches 1 first on cooling?", size=12, loc="left", weight="bold", pad=14)
b.set_ylabel("10⁶ × (T triplet − T singlet)", labelpad=7)
b.set_xlim(.346, .424)
b.set_xticks([.35, .37, .39, .41])
b.set_ylim(-37, 26)
b.axhline(0, color=muted, linewidth=1)
b.axvline(vx, color=muted, linestyle=(0,(3,3)), lw=.9)
sel = x >= .35
y = 1e6*(t-s)
b.plot(x[sel], y[sel], color=ink, lw=1.5)
b.scatter(x[sel], y[sel], c=np.where(y[sel]>0, blue, red), edgecolor="white", lw=.75, zorder=4)
sel = x2 >= .35
b.scatter(x2[sel], 1e6*(t2-s2)[sel], facecolors="none", edgecolors=ink, s=85, lw=1., zorder=5)
b.text(.349, 18, "Triplet first", weight="bold", color=blue)
b.text(.376, -10, "Singlet first", weight="bold", color=red)
b.legend(handles=[Line2D([], [], color=ink, marker="o", linewidth=1, markersize=4, label="32 × 32 grid"),
                  Line2D([], [], color=ink, marker="o", linestyle="", markerfacecolor="none", label="48 × 48 grid")],
         loc="lower right", frameon=False, fontsize=9.2, borderpad=.7)
fig.text(.044, .063, "The curves overlap at left on the 32 × 32 grid. The right panel magnifies their difference over a smaller interval. Lines join samples.",
         size=9.8, color=muted)
fig.text(.044, .030, "These are linearized normal-state equations near a charge pole. They do not establish two transitions in a material.",
         size=9.8, color=muted)
fig.savefig(folder/"thresholds.png", dpi=135, facecolor="white")
