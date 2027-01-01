"""Three interaction strengths at M=4096, normal-state tail coefficient one."""
import argparse
import csv
from pathlib import Path
import sys

from cutoff_dynamic import inspect
from cutoff_scan import measure, read_state


def compare(root, L):
    for v, subdir in [(0., "V0.0"), (.8, "V0.8"), (1.2, "states")]:
        path = root/subdir/f"L{L}-M4096-c1"/"state.npz"
        meta, g = read_state(path, v)
        assert (meta["L"], meta["M"], meta["tail"]) == (L, 4096, 1)
        diag = inspect(path, True, v)
        assert diag["spin_nonpositive"] == diag["charge_nonpositive"] == 0
        for row in measure(meta, g):
            yield dict(V=v, mix=meta.get("mix", .2), **row, **{k: value for k, value in diag.items() if k not in row})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="contains V0.0, V0.8 and states")
    parser.add_argument("widths", type=int, nargs="+")
    args = parser.parse_args()
    writer = None
    for width in args.widths:
        for row in compare(args.work, width):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
