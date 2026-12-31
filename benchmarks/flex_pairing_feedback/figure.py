"""Render the cutoff experiment from dynamic.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("data", type=Path)
p.add_argument("figure", type=Path)
args = p.parse_args()
x = [16, 32, 64, 128, 256, 512]
names = ["short", "mesh8", "freq64", "freq128", "freq256", "freq512"]
with (args.data/"dynamic.csv").open() as f:
    series = {r["name"]: r for r in csv.DictReader(f) if r["channel"] == "triplet"}


def values(key):
    return [float(series[k][key]) for k in names]


ink, dim, teal, orange = "#142f46", "#435e71", "#007c7b", "#b34324"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "axes.labelcolor": dim,
                     "xtick.color": dim, "ytick.color": dim, "font.size": 10})
fig, (a, b) = plt.subplots(1, 2, figsize=(11.1, 5.55), facecolor="white")
fig.subplots_adjust(top=.71, left=.086, right=.93, bottom=.24, wspace=.35)
fig.text(.047, .905, "The lowest frequency pair retains a large odd component",
         fontsize=18, weight="bold")
fig.text(.048, .835, "Dynamic triplet gap   /   two-molecule model   /   8 × 8 grid   /   T = 0.15051   /   V₀ = 0.37022",
         color=dim, fontsize=11.3)
for ax, title in [(a, "Odd share of the squared gap norm"),
                  (b, "Full-grid squared norms, rescaled")]:
    ax.set_title(title, loc="left", color=ink, fontsize=12.2, weight="bold", pad=14)
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, labels=x)
    ax.set_xlim(13, 810)
    ax.grid(axis="y", color="#dfe8ed", lw=.85)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel("Fermionic frequencies (Nmat)", labelpad=10)
a.set_ylim(0, 1)
a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
b.set_yscale("log", base=2)
b.set_ylim(.55, 64)
b.set_yticks([1, 2, 4, 8, 16, 32, 64], labels=[1, 2, 4, 8, 16, 32, 64])
for ax, key, color, marker, label, y in [
        (a, "odd_1pair", teal, "o", "Lowest pair", .87),
        (a, "odd_all", orange, "s", "All frequencies", .40),
        (b, "even_norm2_scaled", ink, "s", "Even part", .62),
        (b, "odd_norm2_scaled", teal, "o", "Odd part", .16)]:
    v = values(key)
    ax.plot(x, v, color=color, linewidth=2.3, marker=marker, ms=6, markeredgecolor="white")
    ax.text(.1, y, label, color=color, weight="bold", transform=ax.transAxes)
    ax.text(557, v[-1], f"{v[-1]:.1%}" if ax is a else f"{v[-1]:.2f}",
            va="center", fontsize=10.2, weight="bold", color=color)
fig.text(.048, .085, "Each rescaled norm uses the total squared norm at ±πT as its unit. The two fractions on the left use their own windows.",
         fontsize=10.3, color=dim)
fig.text(.048, .043, "From 64 to 512 frequencies the selected triplet eigenvalue stays between 0.08620 and 0.08622.", fontsize=10.3, color=dim)
fig.savefig(args.figure, dpi=150)
