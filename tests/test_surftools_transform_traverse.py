"""Synthetic tests for surfpatch.surftools (boundary, combine), transform (Helmert), and traverse (Bowditch)."""
from __future__ import annotations

import csv
import os
import tempfile
import unittest

import numpy as np

from rxlkit.landxml import Surface, write_surfaces
from surfpatch import surftools, transform, traverse
from surfpatch.linework import write_pnezd


def _rect_tin(n0=1000.0, n1=1010.0, e0=2000.0, e1=2010.0, z=100.0, step=5.0):
    ns = np.arange(n0, n1 + 0.1, step)
    es = np.arange(e0, e1 + 0.1, step)
    pts = [(n, e, float(z)) for n in ns for e in es]
    nx, ny = len(es), len(ns)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.append((a, a + 1, a + nx + 1))
            faces.append((a, a + nx + 1, a + nx))
    return np.asarray(pts, float), np.asarray(faces, int)


class TestSurftoolsTransformTraverse(unittest.TestCase):
    def test_tin_boundary_and_combine(self):
        P1, F1 = _rect_tin(1000.0, 1010.0, 2000.0, 2010.0, z=100.0, step=5.0)
        loops = surftools.extract_tin_boundaries(P1, F1)
        self.assertEqual(len(loops), 1)
        self.assertAlmostEqual(loops[0].info["area_m2"], 100.0, places=4)
        self.assertAlmostEqual(loops[0].length2d(), 40.0, places=4)

        # Combine min mode: flat 100 m + flat 99 m overlapping -> min should be 99 m
        P2, F2 = _rect_tin(1000.0, 1010.0, 2000.0, 2010.0, z=99.0, step=5.0)
        Pc, Fc = surftools.combine_surfaces([(P1, F1), (P2, F2)], mode="min", grid_step=2.0)
        self.assertTrue(np.allclose(Pc[:, 2], 99.0, atol=1e-4))
        self.assertGreater(len(Fc), 20)

        with tempfile.TemporaryDirectory() as tmp:
            x1 = os.path.join(tmp, "s1.xml")
            x2 = os.path.join(tmp, "s2.xml")
            write_surfaces(x1, [Surface("S1", P1, F1)])
            write_surfaces(x2, [Surface("S2", P2, F2)])
            out = os.path.join(tmp, "out")
            rb = surftools.run_boundary(x1, out_dir=out, name="pad")
            self.assertEqual(rb["outer"], 1)
            self.assertTrue(os.path.exists(rb["dxf"]))

            rc = surftools.run_combine([x1, x2], out_dir=out, mode="max", grid_step=2.0, name="hi")
            self.assertTrue(os.path.exists(rc["xml"]))

    def test_helmert_2d_exact_recovery_and_cli(self):
        # 4 control points rotated +5.0 deg CW, scaled 1.0002 (+200 ppm), shifted (+10 N, -5 E, +0.25 Z)
        src = np.array([
            [1000.0, 2000.0, 50.0],
            [1000.0, 2100.0, 51.0],
            [1100.0, 2100.0, 52.0],
            [1100.0, 2000.0, 53.0],
        ], float)
        orig = (float(src[:, 0].mean()), float(src[:, 1].mean()))
        tgt = transform.apply_helmert_2d(src, dn=10.0, de=-5.0, dz=0.25, rot_deg=5.0, scale=1.0002, origin_ne=orig)

        cal = transform.solve_helmert_2d(src, tgt, allow_scale=True)
        self.assertAlmostEqual(cal["dn"], 10.0, places=5)
        self.assertAlmostEqual(cal["de"], -5.0, places=5)
        self.assertAlmostEqual(cal["dz"], 0.25, places=5)
        self.assertAlmostEqual(cal["rot_deg"], 5.0, places=5)
        self.assertAlmostEqual(cal["scale_ppm"], 200.0, delta=0.05)
        self.assertLess(cal["rms_h_mm"], 0.01)

        with tempfile.TemporaryDirectory() as tmp:
            scsv = os.path.join(tmp, "src.csv")
            tcsv = os.path.join(tmp, "tgt.csv")
            write_pnezd(scsv, [(f"CP{i}", p[0], p[1], p[2], "CP") for i, p in enumerate(src, 1)])
            write_pnezd(tcsv, [(f"CP{i}", p[0], p[1], p[2], "CP") for i, p in enumerate(tgt, 1)])
            out = os.path.join(tmp, "out")
            res = transform.run_transform(scsv, out_dir=out, control_src=scsv, control_tgt=tcsv, name="cal")
            self.assertTrue(os.path.exists(res["output"]))
            self.assertTrue(os.path.exists(res["residuals_csv"]))
            self.assertLess(res["calibration"]["rms_h_mm"], 0.01)

    def test_bowditch_traverse_closure_and_cli(self):
        # 100 m square loop with +0.020 m E misclosure on last leg -> total 400.02 m -> precision ~ 1 : 20,000
        legs = [
            {"to": "T1", "az_deg": 0.0, "hd": 100.0, "dz": 0.5},
            {"to": "T2", "az_deg": 90.0, "hd": 100.02, "dz": 0.0},
            {"to": "T3", "az_deg": 180.0, "hd": 100.0, "dz": -0.5},
            {"to": "START", "az_deg": 270.0, "hd": 100.0, "dz": 0.0},
        ]
        res = traverse.adjust_traverse(legs, start=(1000.0, 2000.0, 100.0))
        self.assertAlmostEqual(res["misclosure_e_m"], 0.02, places=5)
        self.assertAlmostEqual(res["misclosure_n_m"], 0.0, places=5)
        self.assertAlmostEqual(res["precision_denom"], 400.02 / 0.02, delta=1.0)
        # Adjusted closing point returns exactly to (1000, 2000, 100)
        end_pt = res["points"][-1]
        self.assertAlmostEqual(end_pt["n"], 1000.0, places=6)
        self.assertAlmostEqual(end_pt["e"], 2000.0, places=6)
        self.assertAlmostEqual(end_pt["z"], 100.0, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            lcsv = os.path.join(tmp, "legs.csv")
            with open(lcsv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["to", "azimuth", "hd", "dz"])
                for lg in legs:
                    w.writerow([lg["to"], lg["az_deg"], lg["hd"], lg["dz"]])
            out = os.path.join(tmp, "out")
            rt = traverse.run_traverse(lcsv, start=(1000.0, 2000.0, 100.0), out_dir=out, name="loop1")
            self.assertTrue(os.path.exists(rt["pdf"]))
            self.assertTrue(os.path.exists(rt["csv"]))
            self.assertTrue(os.path.exists(rt["json"]))


if __name__ == "__main__":
    unittest.main()
