"""Synthetic tests for surfpatch.cloudgeom (fit_plane, fit_cylinder, slice_cloud, run_fit)."""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from surfpatch import cloudgeom
from surfpatch.linework import write_lines_dxf


class TestCloudGeom(unittest.TestCase):
    def test_fit_plane_slab_and_wall_with_outliers(self):
        rng = np.random.default_rng(42)
        # Flat slab at z = 100.0 with 2 mm noise + 5 gross outliers
        n = rng.uniform(1000.0, 1020.0, 400)
        e = rng.uniform(2000.0, 2020.0, 400)
        z = 100.0 + rng.normal(0.0, 0.002, 400)
        z[:5] += 0.25  # outliers
        P = np.column_stack([n, e, z])

        res = cloudgeom.fit_plane(P, sigma_clip=3.0)
        self.assertLess(res["tilt_deg"], 0.1)
        self.assertLess(res["rms_m"], 0.003)
        self.assertLessEqual(res["inlier_count"], 396)

        # Vertical wall facing North at N=1005 with 1 deg tilt
        e_w = rng.uniform(2000.0, 2010.0, 300)
        z_w = rng.uniform(90.0, 100.0, 300)
        n_w = 1005.0 + np.tan(np.radians(1.0)) * (z_w - 95.0) + rng.normal(0.0, 0.001, 300)
        Pw = np.column_stack([n_w, e_w, z_w])
        rw = cloudgeom.fit_plane(Pw)
        self.assertAlmostEqual(rw["plumb_dev_deg"], 1.0, delta=0.05)

    def test_fit_cylinder_vertical_column_and_horizontal_pipe(self):
        rng = np.random.default_rng(7)
        # Vertical column centered at (N=1010, E=2020), radius 0.60 m, height 8 m
        th = rng.uniform(0.0, 2 * np.pi, 500)
        z = rng.uniform(100.0, 108.0, 500)
        r = 0.60 + rng.normal(0.0, 0.0015, 500)
        P = np.column_stack([1010.0 + r * np.cos(th), 2020.0 + r * np.sin(th), z])

        rc = cloudgeom.fit_cylinder(P, axis_hint="vertical")
        self.assertAlmostEqual(rc["radius_m"], 0.60, delta=0.002)
        self.assertAlmostEqual(rc["diameter_m"], 1.20, delta=0.004)
        self.assertAlmostEqual(rc["length_m"], 8.0, delta=0.1)
        self.assertLess(rc["tilt_from_vertical_deg"], 0.1)
        self.assertLess(rc["rms_m"], 0.0025)
        self.assertAlmostEqual(rc["center_start"][0], 1010.0, delta=0.005)
        self.assertAlmostEqual(rc["center_start"][1], 2020.0, delta=0.005)

        # Horizontal pipe heading due East with 2% upward grade, radius 0.45 m
        t = rng.uniform(0.0, 12.0, 500)
        th2 = rng.uniform(0.0, 2 * np.pi, 500)
        r2 = 0.45 + rng.normal(0.0, 0.001, 500)
        # Axis along (dN=0, dE=1, dZ=0.02)
        ax = np.array([0.0, 1.0, 0.02])
        ax /= np.linalg.norm(ax)
        u, v = cloudgeom._orthonormal_basis(ax)
        c0 = np.array([1000.0, 2000.0, 50.0])
        P2 = c0[None, :] + t[:, None] * ax[None, :] + (r2 * np.cos(th2))[:, None] * u[None, :] + (r2 * np.sin(th2))[:, None] * v[None, :]
        rp = cloudgeom.fit_cylinder(P2)
        self.assertAlmostEqual(rp["radius_m"], 0.45, delta=0.002)
        self.assertAlmostEqual(rp["slope_pct"], 2.0, delta=0.1)
        self.assertAlmostEqual(rp["azimuth_deg"], 90.0, delta=0.2)

    def test_slice_cloud_open_and_closed_and_cli_runner(self):
        rng = np.random.default_rng(11)
        # Circular shaft centered at (1000, 2000), R=2.0 m, z in [95, 105]
        th = rng.uniform(0.0, 2 * np.pi, 1200)
        z = rng.uniform(95.0, 105.0, 1200)
        r = 2.0 + rng.normal(0.0, 0.002, 1200)
        P = np.column_stack([1000.0 + r * np.cos(th), 2000.0 + r * np.sin(th), z])

        ln = cloudgeom.slice_cloud_at_elevation(P, z=100.0, half_thickness=0.25, bin_step=0.25, closed=True)
        self.assertTrue(ln.closed)
        self.assertGreater(len(ln.pts), 20)
        # Circumference of R=2 m circle is ~12.57 m
        self.assertAlmostEqual(ln.length2d(), 2 * np.pi * 2.0, delta=0.5)

        with tempfile.TemporaryDirectory() as tmp:
            dxf_in = os.path.join(tmp, "cyl.dxf")
            pts_dxf = [(f"P{i}", float(p[0]), float(p[1]), float(p[2]), "SCAN") for i, p in enumerate(P[:250])]
            write_lines_dxf(dxf_in, [], points=pts_dxf)
            out = os.path.join(tmp, "out")

            r_cyl = cloudgeom.run_fit(dxf_in, mode="cylinder", out_dir=out, axis_hint="vertical", name="shaft")
            self.assertAlmostEqual(r_cyl["radius_m"], 2.0, delta=0.01)
            self.assertTrue(os.path.exists(r_cyl["pdf"]))
            self.assertTrue(os.path.exists(r_cyl["dxf"]))

            r_sl = cloudgeom.run_fit(dxf_in, mode="slice", out_dir=out, slice_z=100.0, half_thickness=1.0, closed=True, name="ring")
            self.assertTrue(os.path.exists(r_sl["dxf"]))
            self.assertTrue(os.path.exists(r_sl["pdf"]))

            # Flat slab test via CLI runner
            Ps = np.column_stack([
                rng.uniform(1000.0, 1010.0, 120),
                rng.uniform(2000.0, 2010.0, 120),
                100.0 + rng.normal(0.0, 0.002, 120),
            ])
            slab_dxf = os.path.join(tmp, "slab.dxf")
            write_lines_dxf(slab_dxf, [], points=[(f"S{i}", float(p[0]), float(p[1]), float(p[2]), "SLAB") for i, p in enumerate(Ps)])
            r_pl = cloudgeom.run_fit(slab_dxf, mode="plane", out_dir=out, name="slab")
            self.assertLess(r_pl["tilt_deg"], 0.2)
            self.assertTrue(os.path.exists(r_pl["pdf"]))
            self.assertTrue(os.path.exists(r_pl["json"]))


if __name__ == "__main__":
    unittest.main()
