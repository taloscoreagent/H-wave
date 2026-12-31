"""Compare H-wave's original milestone operators with the independent NumPy results."""
import argparse
import csv
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from tests import test_bond_onari_milestone as milestone


def compare(work):
    with (work / "physics.csv").open(newline="") as stream:
        reference = {
            (int(row["L"]), float(row["V"]), row["arm"]): float(row["eigenvalue"])
            for row in csv.DictReader(stream) if row["static_tails"] == "off"
        }

    def load_green(L, V):
        path = work / f"fix{L}-{V}-512-0-.98" / f"green_L{L}_V{V:.2f}.npz"
        with np.load(path) as data:
            green = data["green"][0].reshape(512, L, L, 1, 1, 1)
            return green.transpose(4, 5, 1, 2, 3, 0).copy()

    errors = []
    # Supply the larger inputs without touching the operators or branch selection.
    with patch.object(milestone, "NMAT", 512), patch.object(milestone, "_load_green", load_green):
        for L in (16, 24, 32, 48):
            for arm, name in (("bond", "bond"), ("base", "scalar")):
                _, rows = milestone._sweep(L, milestone.V_GRID_32, arm)
                for V, row in zip(milestone.V_GRID_32, rows, strict=True):
                    expected = reference.pop((L, V, name))
                    actual = row["lambda"]
                    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0, equal_nan=False)
                    errors.append(abs(actual - expected))
    if reference or len(errors) != 24:
        raise ValueError("Expected 24 eigenvalues from four grids, three V and two arms.")
    print(f"Checked {len(errors)} eigenvalues, max absolute error {max(errors):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="directory with generated grids and physics.csv")
    compare(parser.parse_args().work)
