"""Analytical & synthetic tests for surfpatch.flatness (Levelness, Virtual Straightedge, ASTM E1155 FF/FL)."""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from surfpatch import flatness
from surfpatch.linework import write_lines_dxf


def _make_slab(n_span=10.0, e_span=10.0, step=0.05, z_fn=None):
    ns = np.arange(1000.0, 1000.0 + n_span + 1e-6, step)
    es = np.arange(2000.0, 2000.0 + e_span + 1e-6, step)
    EE, NN = np.meshgrid(es, ns)
    ZZ = z_fn(NN, EE) if z_fn else np.full_like(NN, 100.0)
    return ns, es, ZZ


class TestFlatness(unittest.TestCase):
    def test_dead_flat_slab(self):
        ns, es, Z = _make_slab(10.0, 10.0, 0.05)
        lev = flatness.compute_levelness(Z, cell=0.05, datum=100.0, tol_mm=6.0)
        self.assertAlmostEqual(lev["rms_mm"], 0.0, places=6)
        self.assertAlmostEqual(lev["pct_in_tol"], 100.0, places=4)
        self.assertTrue(lev["pass"])

        se = flatness.compute_straightedge(ns, es, Z, cell=0.05, ruler_m=3.0, tol_mm=3.0)
        self.assertAlmostEqual(se["max_gap_mm"], 0.0, places=6)
        self.assertAlmostEqual(se["pct_pass"], 100.0, places=4)
        self.assertTrue(se["pass"])

        astm = flatness.compute_astm_e1155(ns, es, Z, line_spacing_m=2.0)
        self.assertGreater(astm["line_count"], 4)
        self.assertGreaterEqual(astm["composite_ff"], 999.0)
        self.assertGreaterEqual(astm["composite_fl"], 999.0)

    def test_tilted_plane_exact_fl_and_zero_straightedge(self):
        # Uniform 0.2% slope eastward (2 mm/m): perfectly FLAT (zero straightedge gap, FF=999.9),
        # but non-level along EW lines: 10 ft = 3.048 m drop = 6.096 mm = 0.24 in -> FL_EW = 12.5 / 0.24 = 52.083
        ns, es, Z = _make_slab(10.0, 10.0, 0.05, z_fn=lambda N, E: 100.0 + 0.002 * (E - 2000.0))
        se = flatness.compute_straightedge(ns, es, Z, cell=0.05, ruler_m=3.0, tol_mm=3.0)
        self.assertAlmostEqual(se["max_gap_mm"], 0.0, places=5)

        astm = flatness.compute_astm_e1155(ns, es, Z, line_spacing_m=2.0, metric=False)
        ew_lines = [ln for ln in astm["lines"] if ln["orientation"] == "EW"]
        ns_lines = [ln for ln in astm["lines"] if ln["orientation"] == "NS"]
        self.assertTrue(len(ew_lines) > 0 and len(ns_lines) > 0)
        # Along EW, every 10 ft step rises by 0.24 in -> z_sd = 0, |z_bar| = 0.24 -> FL = 12.5 / 0.24 = 52.0833
        for ln in ew_lines:
            self.assertAlmostEqual(ln["fl"], 12.5 / 0.24, delta=0.15)
            self.assertGreaterEqual(ln["ff"], 999.0)
        # Along NS, slab is flat & level -> FL = 999.9
        for ln in ns_lines:
            self.assertGreaterEqual(ln["fl"], 999.0)

    def test_parabolic_dish_exact_straightedge_and_ff(self):
        # Concave upward parabola along E: z = 100 + a * (E - 2005)^2, a = 0.002 m^-1
        # Under a 3.0 m straightedge (half-span h = 1.5 m), exact sag at center is a * h^2 = 0.002 * 2.25 = 4.50 mm!
        # For ASTM E1155 (step d = 0.3048 m), exact curvature q_i = 2 * a * d^2 = 0.000371612 m = 0.0146304 in
        # -> exact FF_EW = 4.57 / 0.0146304 = 312.36
        a = 0.002
        ns, es, Z = _make_slab(10.0, 10.0, 0.05, z_fn=lambda N, E: 100.0 + a * (E - 2005.0) ** 2)
        se = flatness.compute_straightedge(ns, es, Z, cell=0.05, ruler_m=3.0, tol_mm=3.0)
        self.assertAlmostEqual(se["max_gap_mm"], 4.50, delta=0.05)
        self.assertFalse(se["pass"])

        astm = flatness.compute_astm_e1155(ns, es, Z, line_spacing_m=2.0, metric=False)
        ew_lines = [ln for ln in astm["lines"] if ln["orientation"] == "EW"]
        expected_q_in = (2.0 * a * (0.3048 ** 2)) / 0.0254
        expected_ff = 4.57 / expected_q_in
        for ln in ew_lines:
            self.assertAlmostEqual(ln["ff"], expected_ff, delta=2.0)

    def test_run_flatness_end_to_end(self):
        # 8m x 8m wavy slab at 0.10 m spacing -> PDF (2 pages), JSON, CSV, DXF
        ns, es, Z = _make_slab(8.0, 8.0, 0.10, z_fn=lambda N, E: 100.0 + 0.006 * np.sin(2 * np.pi * (E - 2000.0) / 4.0))
        EE, NN = np.meshgrid(es, ns)
        pts = [(f"P{i}", float(n), float(e), float(z), "SLAB")
               for i, (n, e, z) in enumerate(zip(NN.ravel(), EE.ravel(), Z.ravel()), 1)]
        with tempfile.TemporaryDirectory() as tmp:
            dxf_in = os.path.join(tmp, "slab.dxf")
            write_lines_dxf(dxf_in, [], points=pts)
            out = os.path.join(tmp, "out")
            res = flatness.run_flatness(
                dxf_in, out_dir=out, datum=100.0, cell=0.10,
                level_tol_mm=5.0, ruler_m=3.0, flat_tol_mm=3.0,
                target_ff=35.0, target_fl=25.0, name="elec_room",
            )
            self.assertTrue(os.path.exists(res["pdf"]))
            self.assertTrue(os.path.exists(res["json"]))
            self.assertTrue(os.path.exists(res["csv"]))
            self.assertTrue(os.path.exists(res["dxf"]))
            self.assertGreater(res["straightedge"]["max_gap_mm"], 8.0)
            self.assertGreater(res["astm"]["line_count"], 4)


if __name__ == "__main__":
    unittest.main()
