"""Plot the independent upper-band projections. Run with path to the SC inputs."""
from gaps import calculate, Projection, TEMP, V0, trace, zeros
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("SC", type=Path)
parser.add_argument("output", type=Path, nargs="?", default=Path("projected.png"))
args = parser.parse_args()

fields = {}
data = calculate(args.SC, 64, TEMP, V0, 24, gaps=fields)
mu = data[0]
ink, muted = "#102F45", "#40596C"
red, blue = "#B54324", "#006E98"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "axes.labelcolor": muted,
                     "xtick.color": muted, "ytick.color": muted, "font.size": 10})
fig = plt.figure(figsize=(10.9, 9.1), facecolor="white")
grid = fig.add_gridspec(2, 2, height_ratios=[3.25, 1], left=.084, right=.95,
                        top=.806, bottom=.165, wspace=.23, hspace=.42)
fig.text(.06, .945, "At equal pairing strengths, the gap patterns differ", fontsize=18,
         weight="bold")
fig.text(.061, .905, "Two-molecule static model   /   64 × 64 grid   /   T = 0.15051   /   V₀ = 0.37022   /   upper-band Fermi contour",
         color=muted, fontsize=11.1)
fig.legend(handles=[
    Line2D([], [], lw=4, color=blue, label="Positive projection"),
    Line2D([], [], lw=4, color=red, label="Negative projection"),
    Line2D([], [], linestyle="", marker="o", markersize=7, markeredgecolor=ink,
           markerfacecolor="white", markeredgewidth=1.5, label="Zero of the projection"),
    Line2D([], [], linestyle="", marker="s", markersize=6, color=ink, label="Start of contour trace")],
    loc="upper center", bbox_to_anchor=(.5,.895), ncol=4, frameon=False, fontsize=10.3)
for i, (channel, sign) in enumerate((("singlet", 1), ("triplet", -1))):
    proj = Projection(fields[channel], mu, sign)
    _, points, values = trace(args.SC, proj, 2048)
    roots = zeros(args.SC, proj)[0][:, :2]
    path = np.linalg.norm(np.diff(points, axis=0), axis=1)
    path = np.r_[0., np.cumsum(path)]
    path /= path[-1]
    rr = np.argmin(np.linalg.norm(points[:, None]-roots, axis=2), axis=0)
    a, b = (fig.add_subplot(grid[row, i]) for row in range(2))
    for ax in (a, b):
        ax.set_facecolor("#F5F8FA")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.grid(color="#DBE4EA", lw=.85)
        ax.set_axisbelow(True)
    a.set_title(f"{channel.title()}    /    {len(roots)} sign changes", loc="left",
                size=12.1, weight="bold", pad=11)
    a.set_aspect("equal")
    a.set_xlim(-1.05, 1.05)
    a.set_ylim(-1.05, 1.05)
    a.set_xticks([-1,-.5,0,.5,1])
    a.set_yticks([-1,-.5,0,.5,1])
    a.set_xlabel("kₓ / π", labelpad=5)
    a.set_ylabel("kᵧ / π", labelpad=5)
    a.text(.045, .05, "Γ", color=muted, size=10.5, weight="bold")
    top = points/np.pi
    segments = np.stack([top[:-1], top[1:]], axis=1)
    colors = np.where(values[:-1] > 0, blue, red)
    a.add_collection(LineCollection(segments, colors=colors, linewidths=4.2,
                                    capstyle="round", zorder=3))
    a.scatter(*top[0], marker="s", s=38, color=ink, zorder=5)
    a.scatter(*(roots/np.pi).T, s=67, color="white", edgecolor=ink, lw=1.65, zorder=6)
    b.set_xlim(0,1)
    b.set_ylim(-1.05,1.05)
    b.set_xticks([0,.25,.5,.75,1])
    b.set_yticks([-1,0,1])
    b.set_xlabel("Fraction of contour length", labelpad=6)
    if not i:
        b.set_ylabel("Projection", labelpad=7)
    b.axhline(0,color=muted, lw=.9)
    bottom = np.column_stack((path, values))
    b.add_collection(LineCollection(np.stack([bottom[:-1], bottom[1:]], axis=1),
                                    colors=colors, linewidths=2.3, capstyle="round", zorder=3))
    b.scatter(path[rr], np.zeros(len(roots)), s=30, color="white", edgecolor=ink, lw=1.3, zorder=5)
fig.text(.06, .065, "Traces run counterclockwise from the rightmost point. Each gap has unit real-space norm and a fixed overall phase.",
         color=muted, fontsize=10.1)
fig.text(.06, .038, "The circles locate zeros of the upper-band projection. The full orbital gap matrices remain invertible at those points.",
         color=muted, fontsize=10.1)
fig.savefig(args.output, dpi=145)
