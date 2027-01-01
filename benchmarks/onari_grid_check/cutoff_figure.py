"""Validate the grid of native and restricted results, then plot the comparison."""
import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

WIDTHS = (18, 20, 22, 24, 32, 48)
COUNTS = (512, 1024, 2048, 4096, 8192, 16384, 32768)
RULES = ("finite", "pair", "free", "unit")


def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 384
    data = {tuple(int(r[k]) for k in ("L", "normal_tail", "normal_M", "window")) +
            (r["rule"],): float(r["leading"]) for r in rows}
    for L, c, rule in product(WIDTHS, (0, 1), RULES):
        for M in (COUNTS if L == 20 else COUNTS[:4]):
            for w in {512, M}:
                assert np.isfinite(data[L, c, M, w, rule])
    with Path(__file__).with_name("refinement.csv").open() as f:
        prev = {int(r["L"]): r for r in csv.DictReader(f) if float(r["V"]) == 1.2}
    for L in WIDTHS:
        for rule, key in (("finite", "off"), ("free", "free"), ("unit", "all_on")):
            np.testing.assert_allclose(data[L, 0, 512, 512, rule], float(prev[L][key]),
                                       atol=1.e-9, rtol=0)
    return data


def draw(data, output):
    ink = "#163345"
    blue, red, teal, yellow = "#22649a", "#b64024", "#087866", "#a66b08"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "axes.labelsize": 10,
                         "xtick.color": ink, "ytick.color": ink, "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bac6cc", "axes.titleweight": "bold"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 5.05), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(left=.07, right=.979, top=.76, bottom=.17, wspace=.24)
    fig.text(.03, .92, "The apparent crossing disappears with a wider frequency range",
             fontsize=16, weight="bold")
    fig.text(.03, .85, "Static triplet pairing   /   reduced FLEX inputs   /   U = 4, V = 1.2, T = 0.02, density = 1.4",
             color="#4a6674", fontsize=10.5)
    for ax, counts in ((a, COUNTS), (b, COUNTS[:4])):
        ax.set_xscale("log", base=2)
        ax.set_xticks(counts, [f"{m:,}" for m in counts])
        ax.set_xlabel("Frequencies in the normal state", labelpad=8)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4ebef")
        ax.set_xlim(counts[0]/1.2, 1.2*counts[-1])

    a.set_title("20 × 20 grid", loc="left", pad=11)
    a.set_ylabel("Leading eigenvalue λ")
    a.set_ylim(.24, 1.65)
    a.set_yticks([.4, .6, .8, 1., 1.2, 1.4, 1.6])
    a.axhline(1, lw=1, ls="--", color=ink)
    a.text(31800, 1.035, "λ = 1", ha="right")
    for c, rule, fixed, label, color, marker in [
            (0, "unit", False, "c = 0, unit correction", red, "o"),
            (0, "unit", True, "c = 0, unit on central 512", yellow, "^"),
            (1, "unit", False, "c = 1, unit correction", teal, "s"),
            (0, "pair", False, "c = 0, external default", blue, "D")]:
        vals = [data[20, c, m, 512 if fixed else m, rule] for m in COUNTS]
        a.plot(COUNTS, vals, label=label, color=color, marker=marker, lw=1.9,
               ls="--" if fixed else "-", ms=4.8, markerfacecolor="white" if fixed else color)
    a.legend(loc="upper right", frameon=False, fontsize=9, handlelength=2.5)
    b.set_title("Spread across eight settings", loc="left", pad=11)
    b.set_ylabel("Largest λ − smallest λ")
    b.set_yscale("log")
    b.set_ylim(.009, 1.65)
    ticks = [.01, .02, .05, .1, .2, .5, 1]
    b.set_yticks(ticks, [str(t) for t in ticks])
    b.minorticks_off()
    for L, color, marker in zip(WIDTHS, ["#657b84", red, yellow, "#8765a1", blue, teal], "vo^sDx"):
        spread = [np.ptp([data[L, c, m, m, r] for c, r in product((0, 1), RULES)])
                  for m in COUNTS[:4]]
        b.plot(COUNTS[:4], spread, label=f"L = {L}", marker=marker, color=color, lw=1.6, ms=5)
    b.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=False, columnspacing=.9, handlelength=1.7)
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("figure", type=Path)
    args = p.parse_args()
    draw(read(args.table), args.figure)
