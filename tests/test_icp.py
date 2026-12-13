"""Synthetic tests for surfpatch.icp (3-DOF and 4-DOF point-to-plane ICP registration)."""
from __future__ import annotations

import math
import os
import tempfile
import unittest

import numpy as np

from surfpatch import icp
from surfpatch.linework import write_pnezd


def _corner_room(seed=5):
    """3 orthogonal planes (floor + N-wall + E-wall) locking all 3 axes N, E, Z strongly."""
    rng = np.random.default_rng(seed)
    flr = np.column_stack([rng.uniform(1000, 1010, 400), rng.uniform(2000, 2010, 400), np.full(400, 100.0)])
    w_n = np.column_stack([np.full(400, 1000.0), rng.uniform(2000, 2010, 400), rng.uniform(100.0, 105.0, 400)])
    w_e = np.column_stack([rng.uniform(1000, 1010, 400), np.full(400, 2000.0), rng.uniform(100.0, 105.0, 400)])
    return np.vstack([flr, w_n, w_e])


class TestICP(unittest.TestCase):
    def test_3dof_and_4dof_icp_recovery(self):
        ref = _corner_room(seed=5)
        # Moving cloud shifted by (-0.08 N, +0.06 E, -0.04 Z) -> ICP should recover (+0.08, -0.06, +0.04)
        mov3 = _corner_room(seed=9) + np.array([-0.08, 0.06, -0.04])
        r3 = icp.icp_register(ref, mov3, dof=3, voxel_m=0.0, max_dist=0.5)
        self.assertAlmostEqual(r3["dn_m"], 0.08, delta=0.003)
        self.assertAlmostEqual(r3["de_m"], -0.06, delta=0.003)
        self.assertAlmostEqual(r3["dz_m"], 0.04, delta=0.003)
        self.assertLess(r3["rms_after_mm"], 2.0)

        # 4-DOF: rotate moving cloud by -1.5 deg around Z and shift
        c = ref.mean(axis=0)
        R_err = icp._rot_matrix_xyz(0.0, 0.0, math.radians(-1.5))
        mov4 = (_corner_room(seed=11) - c) @ R_err.T + c + np.array([-0.05, 0.04, -0.03])
        r4 = icp.icp_register(ref, mov4, dof=4, voxel_m=0.0, max_dist=0.5)
        self.assertAlmostEqual(r4["yaw_deg"], 1.5, delta=0.08)
        self.assertLess(r4["rms_after_mm"], 2.5)

        with tempfile.TemporaryDirectory() as tmp:
            rcsv = os.path.join(tmp, "ref.csv")
            mcsv = os.path.join(tmp, "mov.csv")
            write_pnezd(rcsv, [(f"R{i}", p[0], p[1], p[2], "R") for i, p in enumerate(ref, 1)])
            write_pnezd(mcsv, [(f"M{i}", p[0], p[1], p[2], "M") for i, p in enumerate(mov3, 1)])
            out = os.path.join(tmp, "out")
            res = icp.run_icp(rcsv, mcsv, out_dir=out, dof=3, voxel_m=0.0, apply_out=True, name="room")
            self.assertTrue(os.path.exists(res["pdf"]))
            self.assertTrue(os.path.exists(res["json"]))
            self.assertTrue(os.path.exists(res["registered"]))


if __name__ == "__main__":
    unittest.main()
