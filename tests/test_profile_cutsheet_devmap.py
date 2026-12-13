"""Synthetic tests for surfpatch.profile, surfpatch.cutsheet, and surfpatch.devmap."""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from rxlkit.landxml import Surface, write_surfaces
from surfpatch import cutsheet, devmap, profile
from surfpatch.linework import Line, write_lines_dxf, write_pnezd


def _sloped_tin(z_fn, n0=1000.0, n1=1020.0, e0=1990.0, e1=2010.0, step=5.0):
    ns = np.arange(n0, n1 + 0.1, step)
    es = np.arange(e0, e1 + 0.1, step)
    pts = [(n, e, float(z_fn(n, e))) for n in ns for e in es]
    nx, ny = len(es), len(ns)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.append((a, a + 1, a + nx + 1))
            faces.append((a, a + nx + 1, a + nx))
    return np.asarray(pts, float), np.asarray(faces, int)


class TestProfileCutsheetDevmap(unittest.TestCase):
    def test_profile_cutsheet_devmap_end_to_end(self):
        # Design TIN: flat z = 100.0; As-built TIN: z = 100.0 + 0.02 * (N - 1000) -> rises +0.40 m over 20 m
        P1, F1 = _sloped_tin(lambda n, e: 100.0)
        P2, F2 = _sloped_tin(lambda n, e: 100.0 + 0.02 * (n - 1000.0))

        with tempfile.TemporaryDirectory() as tmp:
            xml_des = os.path.join(tmp, "des.xml")
            xml_ab = os.path.join(tmp, "ab.xml")
            aln_dxf = os.path.join(tmp, "cl.dxf")
            shots_csv = os.path.join(tmp, "hubs.csv")
            write_surfaces(xml_des, [Surface("DES", P1, F1)])
            write_surfaces(xml_ab, [Surface("AB", P2, F2)])
            write_lines_dxf(aln_dxf, [Line("CL", np.array([[1000.0, 2000.0, 100.0], [1020.0, 2000.0, 100.0]]), layer="CL")])
            write_pnezd(shots_csv, [
                ("H1", 1002.0, 2000.0, 100.002, "HUB"),  # GRADE (+2 mm -> PASS)
                ("H2", 1010.0, 2000.0, 100.150, "HUB"),  # C 0.150 -> FAIL
                ("H3", 1018.0, 2000.0, 99.920, "HUB"),   # F 0.080 -> FAIL
            ])

            out = os.path.join(tmp, "out")
            rp = profile.run_profile(aln_dxf, [xml_des, xml_ab], out_dir=out, step=2.0, name="road")
            self.assertEqual(rp["station_count"], 11)
            self.assertAlmostEqual(rp["min_dz_m"], 0.0, places=4)
            self.assertAlmostEqual(rp["max_dz_m"], 0.40, places=4)
            self.assertTrue(os.path.exists(rp["pdf"]))
            self.assertTrue(os.path.exists(rp["csv"]))
            self.assertTrue(os.path.exists(rp["dxf"]))

            rc = cutsheet.run_cutsheet(shots_csv, xml_des, out_dir=out, tol_m=0.02, name="hubs")
            self.assertEqual(rc["pass_count"], 1)
            self.assertEqual(rc["fail_count"], 2)
            self.assertTrue(os.path.exists(rc["xlsx"]))
            self.assertTrue(os.path.exists(rc["pdf"]))
            self.assertEqual(cutsheet.format_lath(0.002), "GRADE")
            self.assertEqual(cutsheet.format_lath(0.150), "C 0.150")
            self.assertEqual(cutsheet.format_lath(-0.080), "F 0.080")

            rd = devmap.run_devmap(shots_csv, xml_des, out_dir=out, mode="vertical", tol_mm=20.0, name="qc")
            self.assertEqual(rd["valid_points"], 3)
            self.assertEqual(rd["high_count"], 1)
            self.assertEqual(rd["low_count"], 1)
            self.assertTrue(os.path.exists(rd["pdf"]))
            self.assertTrue(os.path.exists(rd["csv"]))
            self.assertTrue(os.path.exists(rd["dxf"]))


if __name__ == "__main__":
    unittest.main()
