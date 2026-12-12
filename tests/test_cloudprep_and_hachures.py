"""Synthetic tests for surfpatch.cloudprep and surfpatch.drafting.generate_hachures."""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from surfpatch import cloudprep, drafting
from surfpatch.linework import Line, write_lines_dxf


class TestCloudPrepAndHachures(unittest.TestCase):
    def test_thin_and_sor_filter(self):
        rng = np.random.default_rng(3)
        # Dense flat patch + 5 gross flying noise points
        n = rng.uniform(1000.0, 1005.0, 400)
        e = rng.uniform(2000.0, 2005.0, 400)
        z = np.full(400, 100.0)
        P = np.column_stack([n, e, z])
        P[:5, 2] += 15.0  # flying noise

        P_clean, mask = cloudprep.sor_filter(P, k=10, std_ratio=2.5)
        self.assertFalse(mask[:5].any())
        self.assertGreater(len(P_clean), 385)

        P_thin, kept = cloudprep.thin_cloud(P_clean, voxel_m=1.0)
        # 5x5 m area at 1 m voxels -> at most 36 points
        self.assertLessEqual(len(P_thin), 36)
        self.assertGreaterEqual(len(P_thin), 20)

    def test_extract_ground_removes_equipment_box(self):
        # 20x20 m flat ground at z=100 + a 3x3 m truck/box at z=103 in the center
        ns = np.arange(1000.0, 1020.0, 0.5)
        es = np.arange(2000.0, 2020.0, 0.5)
        EE, NN = np.meshgrid(es, ns)
        ZZ = np.full_like(NN, 100.0)
        box = (NN >= 1008.0) & (NN <= 1011.0) & (EE >= 2008.0) & (EE <= 2011.0)
        ZZ[box] = 103.0
        P = np.column_stack([NN.ravel(), EE.ravel(), ZZ.ravel()])

        P_gnd, mask = cloudprep.extract_ground(P, cell=1.0, window_cells=5, max_dz=0.3)
        self.assertLess(float(P_gnd[:, 2].max()), 100.5)
        self.assertGreater(len(P_gnd), 1500)

    def test_segment_walls_floors_and_cli(self):
        rng = np.random.default_rng(12)
        # Horizontal floor at z=100 + vertical wall at N=1000, z in [100, 105]
        flr = np.column_stack([rng.uniform(1001.0, 1006.0, 250), rng.uniform(2000.0, 2005.0, 250), np.full(250, 100.0)])
        wal = np.column_stack([np.full(250, 1000.0), rng.uniform(2000.0, 2005.0, 250), rng.uniform(100.5, 105.0, 250)])
        P = np.vstack([flr, wal])
        seg = cloudprep.segment_walls_floors(P, k=12)
        self.assertGreater(seg["floor_count"], 230)
        self.assertGreater(seg["wall_count"], 230)

        with tempfile.TemporaryDirectory() as tmp:
            dxf = os.path.join(tmp, "scan.dxf")
            write_lines_dxf(dxf, [], points=[(f"P{i}", float(p[0]), float(p[1]), float(p[2]), "S") for i, p in enumerate(P)])
            out = os.path.join(tmp, "out")
            res = cloudprep.run_cloudprep(dxf, out_dir=out, thin_m=0.2, do_sor=True, do_walls_floors=True, build_tin=True, name="room")
            self.assertTrue(os.path.exists(res["cloud"]))
            self.assertTrue(os.path.exists(res["floors"]))
            self.assertTrue(os.path.exists(res["walls"]))
            self.assertTrue(os.path.exists(res["tin"]))

    def test_hachures_between_top_and_toe(self):
        top = Line("TOP", np.array([[1010.0, 2000.0, 105.0], [1010.0, 2020.0, 105.0]]), layer="TOP")
        toe = Line("TOE", np.array([[1000.0, 2000.0, 100.0], [1000.0, 2020.0, 100.0]]), layer="TOE")
        ticks = drafting.generate_hachures(top, toe, step=2.0, short_ratio=0.5, long_ratio=0.95)
        self.assertEqual(len(ticks), 10)
        # Alternating long (9.5 m) and short (5.0 m) ticks
        self.assertAlmostEqual(ticks[0].length2d(), 9.5, places=3)
        self.assertAlmostEqual(ticks[1].length2d(), 5.0, places=3)

        with tempfile.TemporaryDirectory() as tmp:
            t1 = os.path.join(tmp, "top.dxf")
            t2 = os.path.join(tmp, "toe.dxf")
            write_lines_dxf(t1, [top])
            write_lines_dxf(t2, [toe])
            out = os.path.join(tmp, "out")
            rh = drafting.run_hachures(t1, t2, out_dir=out, step=2.0, name="slope")
            self.assertEqual(rh["count"], 10)
            self.assertTrue(os.path.exists(rh["dxf"]))
            self.assertTrue(os.path.exists(rh["xml"]))


if __name__ == "__main__":
    unittest.main()
