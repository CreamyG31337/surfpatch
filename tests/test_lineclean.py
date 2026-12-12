"""Synthetic tests for surfpatch.lineclean (smart_join, weed, check/break crossings, bestfit line/arc)."""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from surfpatch import lineclean
from surfpatch.linework import Line, write_lines_dxf


class TestLineClean(unittest.TestCase):
    def test_smart_join_reverses_and_closes(self):
        # 4 segments of a 10x10 square with one reversed and small 0.02 m gaps
        l1 = Line("S1", np.array([[1000.0, 2000.0, 50.0], [1000.0, 2010.0, 50.0]]), layer="CURB")
        # Reversed segment 2
        l2 = Line("S2", np.array([[1010.0, 2010.0, 50.0], [1000.01, 2010.01, 50.0]]), layer="CURB")
        l3 = Line("S3", np.array([[1010.0, 2010.0, 50.0], [1010.0, 2000.0, 50.0]]), layer="CURB")
        l4 = Line("S4", np.array([[1010.0, 2000.0, 50.0], [1000.01, 2000.0, 50.0]]), layer="CURB")
        joined = lineclean.smart_join([l1, l2, l3, l4], tol=0.05)
        self.assertEqual(len(joined), 1)
        self.assertTrue(joined[0].closed)
        self.assertEqual(len(joined[0].pts), 4)

    def test_weed_preserves_grade_break(self):
        # Straight in plan from E=2000 to E=2020, 21 vertices, flat except a 0.20 m VPI peak at E=2010
        es = np.linspace(2000.0, 2020.0, 21)
        ns = np.full_like(es, 1000.0)
        zs = 100.0 + 0.20 * (1.0 - np.abs(es - 2010.0) / 10.0)
        ln = Line("GRADE", np.column_stack([ns, es, zs]), layer="BL")
        w = lineclean.weed_line(ln, tol_xy=0.01, tol_z=0.005)
        # Should reduce 21 vertices -> exactly 3 (start, VPI peak at E=2010, end)
        self.assertEqual(len(w.pts), 3)
        self.assertAlmostEqual(w.pts[1, 1], 2010.0, places=4)
        self.assertAlmostEqual(w.pts[1, 2], 100.20, places=4)

    def test_check_and_break_crossings(self):
        a = Line("A", np.array([[1000.0, 2000.0, 100.0], [1010.0, 2010.0, 100.0]]), layer="BL")
        b = Line("B", np.array([[1000.0, 2010.0, 100.5], [1010.0, 2000.0, 100.5]]), layer="BL")
        hits = lineclean.check_crossings([a, b])
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0]["n"], 1005.0, places=4)
        self.assertAlmostEqual(hits[0]["e"], 2005.0, places=4)
        self.assertAlmostEqual(hits[0]["dz"], -0.5, places=4)

        broken = lineclean.break_crossings([a, b])
        self.assertEqual(len(broken), 4)
        # After breaking, zero interior crossings remain
        self.assertEqual(len(lineclean.check_crossings(broken)), 0)

    def test_bestfit_line_and_arc(self):
        # Line heading due East (az = 90 deg) with small +/- 2 mm noise
        es = np.linspace(2000.0, 2020.0, 11)
        ns = 1000.0 + np.array([0.002, -0.002, 0.001, -0.001, 0.0, 0.002, -0.002, 0.001, -0.001, 0.0, 0.001])
        zs = 50.0 + 0.02 * (es - 2000.0)  # +2% grade
        pts = np.column_stack([ns, es, zs])
        rl = lineclean.bestfit_line(pts)
        self.assertAlmostEqual(rl["azimuth_deg"], 90.0, delta=0.1)
        self.assertAlmostEqual(rl["length_m"], 20.0, delta=0.01)
        self.assertAlmostEqual(rl["grade_pct"], 2.0, delta=0.05)
        self.assertLess(rl["rms_m"], 0.003)

        # Arc of radius 15 m centered at (N=1000, E=2000), azimuth 0..90 deg
        angs = np.radians(np.linspace(0.0, 90.0, 19))
        arc_pts = np.column_stack([
            1000.0 + 15.0 * np.cos(angs),
            2000.0 + 15.0 * np.sin(angs),
            np.full(len(angs), 80.0),
        ])
        ra = lineclean.bestfit_arc(arc_pts)
        self.assertAlmostEqual(ra["center_n"], 1000.0, delta=1e-4)
        self.assertAlmostEqual(ra["center_e"], 2000.0, delta=1e-4)
        self.assertAlmostEqual(ra["radius_m"], 15.0, delta=1e-4)
        self.assertAlmostEqual(ra["delta_deg"], 90.0, delta=0.1)
        self.assertLess(ra["rms_m"], 1e-6)

    def test_cli_runners(self):
        with tempfile.TemporaryDirectory() as tmp:
            dxf_in = os.path.join(tmp, "raw.dxf")
            a = Line("A", np.array([[1000.0, 2000.0, 100.0], [1005.0, 2005.0, 100.0]]), layer="BL")
            b = Line("B", np.array([[1005.01, 2005.0, 100.0], [1010.0, 2010.0, 100.0]]), layer="BL")
            c = Line("C", np.array([[1000.0, 2010.0, 100.3], [1010.0, 2000.0, 100.3]]), layer="BL")
            write_lines_dxf(dxf_in, [a, b, c])

            out = os.path.join(tmp, "out")
            rc = lineclean.run_lineclean(dxf_in, out_dir=out, join_tol=0.05, weed_xy=0.01, do_check_crossings=True)
            self.assertEqual(rc["lines_out"], 2)
            self.assertEqual(rc["crossings"], 1)
            self.assertTrue(os.path.exists(rc["dxf"]))
            self.assertTrue(os.path.exists(rc["crossings_csv"]))

            pts_dxf = os.path.join(tmp, "shots.dxf")
            angs = np.radians(np.linspace(10.0, 80.0, 10))
            pts = [(f"P{i}", 1000.0 + 10.0 * np.cos(a), 2000.0 + 10.0 * np.sin(a), 50.0, "SHOTS") for i, a in enumerate(angs, 1)]
            write_lines_dxf(pts_dxf, [], points=pts)
            rb = lineclean.run_bestfit(pts_dxf, mode="arc", out_dir=out, name="curb")
            self.assertAlmostEqual(rb["radius_m"], 10.0, delta=0.01)
            self.assertTrue(os.path.exists(rb["pdf"]))
            self.assertTrue(os.path.exists(rb["csv"]))


if __name__ == "__main__":
    unittest.main()
