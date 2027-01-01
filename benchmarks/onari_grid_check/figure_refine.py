"""Plot the static response at V=1.2 and the two momentum controls."""
import sys
from pathlib import Path
from refinement import read
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

data = read(Path(sys.argv[1]))
rows = [z for (L, V), z in data.items() if V == 1.2]
x = np.array([z["L"] for z in rows])
navy, rust, blue, teal, grey = "#192F45", "#B84327", "#2364AA", "#007F72", "#526879"
plt.rcParams.update({"text.color":navy, "xtick.color":grey, "ytick.color":grey,
                     "axes.labelcolor":grey, "font.size":10, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.spines.left":False,
                     "axes.edgecolor":"#C7D3DF", "axes.axisbelow":True})
fig, (a, b) = plt.subplots(2, 1, figsize=(10.8, 7.1), sharex=True, height_ratios=[1.1, 1])
fig.subplots_adjust(left=.09, right=.97, top=.825, bottom=.145, hspace=.43)
fig.text(.09,.937,"Only the 20 × 20 grid crosses λ = 1 with the unit tail",
         fontsize=15, weight="bold")
fig.text(.09,.891,"Static triplet sector   /   V = 1.2   /   U = 4   /   T = 0.02   /   filling = 0.7   /   512 frequencies", color=grey)
for ax in (a,b):
    ax.grid(axis="y", color="#DEE7EC", lw=.8)
    ax.tick_params(length=0, pad=6)
    ax.set_xscale("log", base=2)
    ax.set_xlim(15.5, 201)
    ax.set_xticks([16,20,24,32,40,48,64,80,96,120,144,192],
                  labels=[16,20,24,32,40,48,64,80,96,120,144,192])
    ax.minorticks_off()

def curve(ax, key, label, color, marker):
    ax.plot(x, [r[key] for r in rows], color=color, marker=marker, ms=4.7, lw=1.75,
            label=label, mec="white", mew=.5)

a.set_title("Leading eigenvalue", loc="left", fontweight="bold", fontsize=12, pad=10)
a.set_ylim(.17,1.67)
a.set_yticks([.25,.5,.75,1,1.25,1.5])
a.axhline(1, lw=1, color=grey, ls="--")
curve(a, "all_on","Unit tail",rust,"o")
curve(a, "free","Free band beyond cutoff",teal,"s")
curve(a, "off","Finite sum",blue,"^")
a.legend(loc="upper right",frameon=False,ncol=3,fontsize=9.5)
a.annotate("1.513 on 20 × 20", xy=(20,1.51262), xytext=(23.6,1.37), color=rust,
           arrowprops=dict(arrowstyle="-",color=rust), fontsize=10)
b.set_title("Share of the change from the spin correction", loc="left",fontweight="bold",fontsize=12,pad=10)
curve(b,"box_share","Four fixed regions",teal,"s")
curve(b,"peak_share","Peak points alone",rust,"o")
b.legend(loc="upper right",frameon=False,ncol=2,fontsize=9.5)
b.yaxis.set_major_formatter(PercentFormatter(1,0))
b.set_ylim(-.02,1.04)
b.set_xlabel("Grid width L (log scale)",labelpad=9)
fig.text(.09,.029,"At each L the three calculations share the same FLEX input. The static frequency treatment changes. These are numerical checks.",color=grey, fontsize=9)
fig.savefig(sys.argv[2],dpi=148)
