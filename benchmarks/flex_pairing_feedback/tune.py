"""Locate a common static threshold on the same finite grid as the FLEX solve."""
import argparse
import logging
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import root

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"two_molecule_pairing"))
from finite import run


def tune(sc, L, M):
    def equations(x):
        T, v = x
        s, t = (run(sc, L, T, v, M, f) for f in ("input.toml", "input_triplet.toml"))
        print(f"{T:.15f},{v:.15f},{s:.12f},{t:.12f}", flush=True)
        return (s-1., 100*(t-s))

    result = root(equations, [.150507698714, .37022377432],
                  options={"eps": 1.e-14, "xtol": 1.e-10})
    assert np.max(np.abs(result.fun)) < 1e-8, result
    print(f"Grid {L} x {L} x {M}, T = {result.x[0]:.15f}, V0 = {result.x[1]:.15f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("L", type=int)
    p.add_argument("M", type=int)
    args = p.parse_args()
    logging.basicConfig(level=logging.ERROR)
    tune(args.source.resolve(), args.L, args.M)
