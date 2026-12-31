"""Read the optional regenerated single-orbital L=32 fixtures and compare both arms."""
from pathlib import Path
import os
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests import test_bond_onari_milestone as check

root = Path(os.environ["HWAVE_ONARI_L32_DIR"])
print("V,iterations,max_im_sigma,bond_reference,bond,base_reference,base")
arms = {key: check._sweep(32, check.V_GRID_32, key)[1] for key in ("bond", "base")}
for i, v in enumerate(check.V_GRID_32):
    with np.load(root/f"green_L32_V{v:.2f}.npz") as z:
        assert z["scf_converged"] and z["V"] == v and z["L"] == 32
        g = z["green"]
        assert g.shape == (1, 256, 1024, 1, 1)
        w = (2*np.arange(128)[:, None]+1)*np.pi*z["T"]
        peak = np.max(w - (1/g[0, 128:, :, 0, 0]).imag)
        print(v, int(z["scf_iterations"]), peak,
              check.LAMBDA_BOND_32[v], arms["bond"][i]["lambda"],
              check.LAMBDA_BASE_32[v], arms["base"][i]["lambda"], sep=",")
