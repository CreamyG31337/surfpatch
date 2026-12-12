"""Synthetic tests for surfpatch.stockpile (vol-datum) and surfpatch.unroll (tunnel/shaft unroll)."""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from rxlkit.landxml import Surface, write_surfaces
from surfpatch import stockpile, unroll
from surfpatch.linework import write_lines_dxf


def _pyramid_tin(base_z=100.0, peak_z=103.0, span=10.0):
    """Square pyramid 10x10 m centered at (1005, 2005): exact volume = (1/3) * 100 * 3 = 100.0 m3."""
    P = np.array([
        [1000.0, 2000.0, base_z],
        [1000.0, 2000.0 + span, base_z],
        [1000.0 + span, 2000.0 + span, base_z],
        [1000.0 + span, 2000.0, base_z],
        [1000.0 + 0.5 * span, 2000.0 + 0.5 * span, peak_z],
    ], float)
    F = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], int)
    return P, F


class TestStockpileAndUnroll(unittest.TestCase):
    def test_exact_pyramid_volume_flat_and_straddling_datum(self):
        P, F = _pyramid_tin(base_z=100.0, peak_z=103.0, span=10.0)
        # Flat datum at base (100.0) -> exact 100.0 m3 above, 0 below
        r0 = stockpile.volume_from_datum(P, F, datum=100.0)
        self.assertAlmostEqual(r0["volume_above_m3"], 100.0, places=5)
        self.assertAlmostEqual(r0["volume_below_m3"], 0.0, places=5)

        # Straddling datum at z = 101.5 (halfway up): top half is a 5x5x1.5 pyramid -> V_above = (1/3)*25*1.5 = 12.5 m3
        # Net signed volume = 100 - 100*1.5 = -50.0 m3 -> V_below = 12.5 - (-50.0) = 62.5 m3!
        r1 = stockpile.volume_from_datum(P, F, datum=101.5)
        self.assertAlmostEqual(r1["volume_above_m3"], 12.5, places=5)
        self.assertAlmostEqual(r1["volume_below_m3"], 62.5, places=5)
        self.assertAlmostEqual(r1["net_volume_m3"], -50.0, places=5)

        # Sloped base plane: tilt the entire pyramid by +0.1*(N-1000); base plane fit recovers exact 100.0 m3!
        P_tilt = P.copy()
        P_tilt[:, 2] += 0.1 * (P_tilt[:, 0] - 1000.0)
        r2 = stockpile.volume_from_datum(P_tilt, F, use_base_plane=True)
        self.assertAlmostEqual(r2["volume_above_m3"], 100.0, places=4)
        self.assertAlmostEqual(r2["volume_below_m3"], 0.0, places=4)

    def test_unroll_vertical_shaft_and_cli_runners(self):
        rng = np.random.default_rng(19)
        # Vertical shaft R = 1.50 m, height 10 m, with a +20 mm overbreak patch on East side
        th = rng.uniform(0.0, 2 * np.pi, 600)
        z = rng.uniform(90.0, 100.0, 600)
        r = 1.50 + np.where((th > 1.0) & (th < 2.0), 0.020, 0.0) + rng.normal(0.0, 0.001, 600)
        P = np.column_stack([1010.0 + r * np.cos(th), 2020.0 + r * np.sin(th), z])

        ru = unroll.unroll_cylinder_cloud(P, design_radius=1.50, axis_hint="vertical", tol_mm=10.0)
        self.assertAlmostEqual(ru["design_radius_m"], 1.50, places=4)
        self.assertGreater(ru["max_dev_mm"], 15.0)
        self.assertGreater(ru["pct_overbreak"], 10.0)
        self.assertLess(ru["pct_underbreak"], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            P_pyr, F_pyr = _pyramid_tin()
            xml = os.path.join(tmp, "pile.xml")
            write_surfaces(xml, [Surface("PILE", P_pyr, F_pyr)])
            out = os.path.join(tmp, "out")
            rv = stockpile.run_vol_datum(xml, out_dir=out, use_base_plane=True, name="pile")
            self.assertAlmostEqual(rv["volume_above_m3"], 100.0, places=3)
            self.assertTrue(os.path.exists(rv["pdf"]))
            self.assertTrue(os.path.exists(rv["json"]))

            dxf_c = os.path.join(tmp, "shaft.dxf")
            write_lines_dxf(dxf_c, [], points=[(f"S{i}", float(p[0]), float(p[1]), float(p[2]), "SCAN") for i, p in enumerate(P[:300])])
            rc = unroll.run_unroll(dxf_c, out_dir=out, design_radius=1.50, axis_hint="vertical", tol_mm=10.0, name="shaft")
            self.assertTrue(os.path.exists(rc["pdf"]))
            self.assertTrue(os.path.exists(rc["csv"]))
            self.assertTrue(os.path.exists(rc["json"]))


if __name__ == "__main__":
    unittest.main()
