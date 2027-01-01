"""Re-run just the spin peak test on the reference grids or selected even grids."""
import argparse
import csv
from pathlib import Path
import sys

from split_tails import GRIDS, peak_control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="directory containing the V=1.2 fixtures")
    parser.add_argument("--L", type=int, nargs="+", default=GRIDS,
                        help="even mesh widths, default 16 24 32 48")
    args = parser.parse_args()
    writer = None
    for L in args.L:
        row = peak_control(args.work, L)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
