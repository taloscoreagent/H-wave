"""Plot the endpoint contrast in the two cutoff sweeps."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from verify32 import load

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("out", type=Path)
args = p.parse_args()
rows = load(Path(__file__).with_name("cutoff32.csv"))
ink, dim = "#102f45", "#426077"
fig, ax = plt.subplots(figsize=(8.7, 5.1))
fig.subplots_adjust(left=.105, bottom=.26, right=.92, top=.75)
fig.text(.065, .91, "The bond advantage depends on the frequency cutoff",
         color=ink, weight="bold", fontsize=15.2)
fig.text(.066, .844, "Tracked triplet eigenvalue, bond minus scalar    /    32 × 32 grid    /    U = 4    /    V = 1.2    /    T = 0.02",
         color=dim, fontsize=10)
ax.set_axisbelow(True)
ax.set_ylim(.055, .185)
ax.set_xlim(230, 1125)
ax.set_yticks([.06, .09, .12, .15, .18])
ax.set_xticks([256, 384, 512, 768, 1024])
ax.grid(axis="y", color="#dde5e9", linewidth=.8)
ax.axhline(.15, linestyle="--", linewidth=1, color=dim)
ax.text(254, .1545, "Original test bound", fontsize=9, color=dim)
for coeff, color, marker, label in [(0, "#006c93", "o", "FLEX coeff_tail = 0"),
                                    (1, "#ab461d", "s", "FLEX coeff_tail = 1")]:
    points = sorted((m, r["difference"]) for (m, c, v), r in rows.items()
                    if c == coeff and v == 1.2 and not r["violations"])
    x, y = zip(*points)
    ax.plot(x, y, marker=marker, linewidth=2.2, ms=7, markeredgecolor="white",
            color=color, label=label)
    ax.text(x[-1]+18, y[-1]-.002, f"{y[-1]:.4f}", fontsize=9.8, color=color, weight="bold")
ax.legend(frameon=False, loc="lower right", labelcolor=ink, fontsize=10)
ax.spines[:].set_visible(False)
ax.tick_params(colors=dim, length=0, pad=6)
ax.set_xlabel("Number of fermionic frequencies", color=dim, labelpad=10)
fig.text(.064, .065, "The uncorrected 256-frequency run violated self-energy causality and is omitted.",
         color=dim, fontsize=10)
fig.savefig(args.out, dpi=140)
