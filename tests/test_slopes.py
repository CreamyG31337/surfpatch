"""Synthetic tests for surfpatch.slopes (face_slopes, analyze_slopes, run_slopes)."""
from __future__ import annotations

import math
import os
import tempfile
import unittest

import numpy as np

from rxlkit.landxml import Surface, write_surfaces
from surfpatch import slopes


def _plane_tin(z_fn, nx=6, ny=6, step=4.0):
    pts = []
    for j in range(ny):
        for i in range(nx):
            n = 1000.0 + j * step
            e = 2000.0 + i * step
            pts.append((n, e, float(z_fn(n, e))))
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.append((a, a + 1, a + nx + 1))
            faces.append((a, a + nx + 1, a + nx))
    return np.asarray(pts, float), np.asarray(faces, int)


class TestSlopes(unittest.TestCase):
    def test_exact_2to1_slope_and_area(self):
        # 2H:1V (50% = 26.565 deg) over 20x20 m plan area -> plan area = 400 m2, 3D area = 400 * sqrt(1 + 0.25) = 447.2136 m2
        P, F = _plane_tin(lambda n, e: 100.0 + 0.5 * (n - 1000.0))
        res_deg = slopes.analyze_slopes(P, F, unit="deg", breaks=[10.0, 20.0, 30.0])
        self.assertAlmostEqual(res_deg["plan_area_m2"], 400.0, places=3)
        self.assertAlmostEqual(res_deg["surface_area_m2"], 400.0 * math.sqrt(1.25), places=3)
        self.assertAlmostEqual(res_deg["mean_slope"], math.degrees(math.atan(0.5)), places=4)
        # All 400 m2 should fall in 20 - 30 deg band
        b20_30 = [b for b in res_deg["bands"] if b["lo"] == 20.0][0]
        self.assertAlmostEqual(b20_30["plan_area_m2"], 400.0, places=3)

        res_pct = slopes.analyze_slopes(P, F, unit="pct", breaks=[10.0, 40.0, 60.0])
        self.assertAlmostEqual(res_pct["mean_slope"], 50.0, places=4)

    def test_run_slopes_cli(self):
        P, F = _plane_tin(lambda n, e: 100.0 + 0.02 * (n - 1000.0) ** 2)
        with tempfile.TemporaryDirectory() as tmp:
            xml = os.path.join(tmp, "surf.xml")
            write_surfaces(xml, [Surface("S1", P, F)])
            out = os.path.join(tmp, "out")
            r = slopes.run_slopes(xml, out_dir=out, unit="deg", name="ramp")
            self.assertTrue(os.path.exists(r["pdf"]))
            self.assertTrue(os.path.exists(r["csv"]))
            self.assertTrue(os.path.exists(r["json"]))
            self.assertAlmostEqual(r["plan_area_m2"], 400.0, places=2)


if __name__ == "__main__":
    unittest.main()
