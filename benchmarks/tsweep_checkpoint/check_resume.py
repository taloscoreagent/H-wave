"""Exercise H-wave's public tsweep API on actual, then deliberately damaged files."""
import argparse
import csv
import logging
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path, help="H-wave checkout (including its tests)")
    p.add_argument("csv", type=Path)
    p.add_argument("--fixed", action="store_true", help="expect correct prefix recovery")
    p.add_argument("--installed", action="store_true", help="use the installed H-wave wheel")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for this comparison")
    sys.path.insert(0, str(args.checkout.resolve()))
    if not args.installed:
        sys.path.insert(0, str(args.checkout.resolve()/"src"))
    import hwave.qlms as qlms
    import hwave.tsweep as ts
    from tests.test_tsweep_e2e import _tsweep_base

    logging.disable(logging.WARNING)
    with TemporaryDirectory() as work, args.csv.open("w", newline="") as out:
        d = Path(work)
        cfg = _tsweep_base(d, [4., 3., 2.], run_eli=True)
        cfg["mode"]["calc_scheme"] = "general"
        cfg["mode"]["param"]["CellShape"] = [3, 3, 1]
        cfg["file"]["output"].update(chiq_s="chiq_s", chiq_c="chiq_c", green="green")
        cfg["eliashberg"] = dict(frequency="dynamic", chi0q_mode="flex", pairing_type="singlet",
                                 num_eigenvalues=6, eigenvalue_method="arnoldi")
        cfg["continuation"]["seed_gap"] = True
        original = ts.run(cfg, base_dir=work)
        assert all(r["status"] == "ok" and r["rpa_past_pole"] == 0 for r in original)
        reference = original[1]["re"]
        sweep = d/"sweep"
        first = sweep/"000_T4"/"output"
        middle = sweep/"001_T3"/"output"
        saved = d/"pristine"
        sweep.rename(saved)
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["case", "rerun_temperatures", "middle_reference", "middle_returned", "status"])
        for case in ("pristine", "gap_from_T4", "altered_summary", "short_eigenvalue",
                     "short_sigma", "nonfinite_sigma", "unconverged_gap"):
            shutil.copytree(saved, sweep)
            if case == "gap_from_T4":
                shutil.copyfile(first/"gap_dynamic.npz", middle/"gap_dynamic.npz")
            if case == "altered_summary":
                rows = [dict(r) for r in original]
                rows[1]["re"] = 1.5
                ts.write_summary(sweep/"lambda_vs_T.dat", rows)
            if case == "short_eigenvalue":
                (middle/"eigenvalue.dat").write_text("0 0.4")
            if case == "short_sigma":
                f = middle/"sigma.npz"
                f.write_bytes(f.read_bytes()[:200])
            if case in ("nonfinite_sigma", "unconverged_gap"):
                f = middle/("sigma.npz" if case == "nonfinite_sigma" else "gap_dynamic.npz")
                with np.load(f) as z:
                    fields = dict(z)
                if case == "nonfinite_sigma":
                    fields["sigma"].flat[-1] = np.nan
                else:
                    fields["eigen_converged"] = False
                np.savez(f, **fields)

            with patch.object(qlms, "run", wraps=qlms.run) as traced:
                try:
                    result = ts.run(cfg, base_dir=work, resume=True)
                    status, value = result[1]["status"], result[1]["re"]
                except Exception as exc:
                    if args.fixed:
                        raise
                    status, value = type(exc).__name__, None
            temps = [c.kwargs["input_dict"]["mode"]["param"]["T"] for c in traced.call_args_list]
            w.writerow([case, " ".join(map(str, temps)), reference, value, status])
            if args.fixed or case == "pristine":
                assert temps == ([] if case == "pristine" else [3., 2.])
                assert all(r["status"] == "ok" for r in result)
                for r, original_row in zip(result, original):
                    np.testing.assert_allclose(r["re"], original_row["re"], atol=5e-7, rtol=0)
                with np.load(middle/"gap_dynamic.npz") as z:
                    assert z["T"] == 3. and z["eigen_converged"]
                with np.load(middle/"sigma.npz") as z:
                    assert np.isfinite(z["sigma"]).all()
            shutil.rmtree(sweep)


if __name__ == "__main__":
    main()
