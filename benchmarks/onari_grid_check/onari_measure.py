"""Measure the static triplet eigenvalues on each complete FLEX sweep."""
import argparse
import csv
from pathlib import Path

import numpy as np
from onari_cutoff import path, test


def inspect(work, nmat, coeff):
    cache = path(work, nmat, coeff)
    test.NMAT = nmat
    test.L32_CACHE_DIR = str(cache)
    # Caches in the test module are keyed by geometry and interaction only.
    for saved in (test._GREEN_CACHE, test._POINT_CACHE, test._SWEEP_CACHE):
        saved.clear()
    points, modes = test._sweep(32, test.V_GRID_32, "bond")
    _, scalar = test._sweep(32, test.V_GRID_32, "base")
    for v, point, mode, base in zip(test.V_GRID_32, points, modes, scalar):
        with np.load(test._fixture_path(32, v)) as data:
            assert data["coeff_tail"] == coeff
            assert data["scf_converged"] and float(data["residual"]) < 1e-10
            g = data["green"][0, nmat//2:, :, 0, 0]
            omega = (2*np.arange(nmat//2)[:, None]+1)*np.pi*test.T
            im_sigma = omega - (1/g).imag
            peak = im_sigma.max()
            np.testing.assert_allclose(peak, data["sigma_max_im_eigenvalue"], atol=1e-8)
            attrs = test._attribution(point, mode)
            np.testing.assert_allclose(attrs['lambda_pp'] + attrs['lambda_fl'],
                                       mode['lambda'], atol=1e-10, rtol=0)
            h = mode["harmonics"]
            f, p = h["f_x"]+h["f_y"], h["p_x"]+h["p_y"]
            if v == 0:
                np.testing.assert_allclose(mode["lambda"], base["lambda"], atol=1e-12, rtol=0)
            yield dict(nmat=nmat, coeff_tail=coeff, V=v, iterations=int(data["scf_iterations"]),
                       residual=float(data["residual"]), max_im_sigma=peak,
                       violations=int(np.sum(im_sigma > 1e-8)), bond=mode["lambda"],
                       scalar=base["lambda"], difference=mode["lambda"]-base["lambda"],
                       multiplicity=mode["dim"], f_over_p=f/p,
                       ratio_spin=point["conditioning"]["spin"]["ratio"],
                       ratio_charge=point["conditioning"]["charge"]["ratio"],
                       instantaneous=attrs["lambda_pp"], fluctuation=attrs["lambda_fl"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("--nmat", type=int, nargs="+", default=[256, 384, 512, 768, 1024])
    p.add_argument("--coeff", type=int, nargs="+", default=[0, 1], choices=[0, 1])
    args = p.parse_args()
    with args.csv.open("w", newline="") as out:
        writer = None
        for m in args.nmat:
            for c in args.coeff:
                for row in inspect(args.work, m, c):
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=row.keys(), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    print(m, c, row["V"], row["bond"], row["scalar"], row["max_im_sigma"], flush=True)
                out.flush()
