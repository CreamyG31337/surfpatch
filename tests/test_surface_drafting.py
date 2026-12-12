"""Synthetic tests for surfpatch.drafting (contours, surf-intersect, offset-slope, surf-to-grid)."""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from rxlkit.landxml import Surface, write_surfaces
from surfpatch import drafting
from surfpatch.linework import Line, write_lines_dxf


def _grid_tin(n0=1000.0, e0=2000.0, nx=11, ny=11, step=2.0, z_fn=None):
    """Build a synthetic regular TIN on [n0, n0+(ny-1)*step] x [e0, e0+(nx-1)*step]."""
    pts = []
    for j in range(ny):
        for i in range(nx):
            n = n0 + j * step
            e = e0 + i * step
            z = float(z_fn(n, e)) if z_fn else 100.0
            pts.append((n, e, z))
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            faces.append((a, b, d))
            faces.append((a, d, c))
    return np.asarray(pts, float), np.asarray(faces, int)


class TestDrafting(unittest.TestCase):
    def test_extract_contours_sloped_plane(self):
        # Plane rising 1 m per 10 m northward: z = 100 + 0.1 * (n - 1000) -> z in [100, 102]
        P, F = _grid_tin(nx=11, ny=11, step=2.0, z_fn=lambda n, e: 100.0 + 0.1 * (n - 1000.0))
        lines = drafting.extract_contours(P, F, interval=0.5, major_every=2, min_len=1.0)
        elevs = sorted({round(ln.info["elevation"], 3) for ln in lines})
        # Levels 100.5, 101.0, 101.5 should each span ~20 m east-west
        self.assertIn(100.5, elevs)
        self.assertIn(101.0, elevs)
        self.assertIn(101.5, elevs)
        for ln in lines:
            if abs(ln.info["elevation"] - 101.0) < 1e-6:
                self.assertTrue(ln.info["major"])
                self.assertEqual(ln.layer, "CONTOUR_MAJOR")
                self.assertAlmostEqual(ln.length2d(), 20.0, delta=0.2)

    def test_extract_contours_closed_mound(self):
        # Cone peaked at (1010, 2010), z = 105 - 0.5 * r
        P, F = _grid_tin(
            nx=21, ny=21, step=1.0,
            z_fn=lambda n, e: 105.0 - 0.5 * np.hypot(n - 1010.0, e - 2010.0),
        )
        lines = drafting.extract_contours(P, F, interval=1.0, major_every=5, min_len=1.0)
        z103 = [ln for ln in lines if abs(ln.info["elevation"] - 103.0) < 1e-6]
        self.assertEqual(len(z103), 1)
        self.assertTrue(z103[0].closed)
        # Radius at z=103 is 4 m -> circumference ~ 25.1 m
        self.assertAlmostEqual(z103[0].length2d(), 2 * np.pi * 4.0, delta=1.0)

    def test_surface_intersection_two_planes(self):
        # Plane A: flat z = 101.0; Plane B: sloped z = 100 + 0.1 * (n - 1000) -> intersect at n = 1010, z = 101
        P1, F1 = _grid_tin(nx=6, ny=6, step=4.0, z_fn=lambda n, e: 101.0)
        P2, F2 = _grid_tin(nx=6, ny=6, step=4.0, z_fn=lambda n, e: 100.0 + 0.1 * (n - 1000.0))
        lines = drafting.surface_intersection(P1, F1, P2, F2, min_len=1.0)
        self.assertEqual(len(lines), 1)
        pts = lines[0].pts
        self.assertTrue(np.allclose(pts[:, 0], 1010.0, atol=1e-4))
        self.assertTrue(np.allclose(pts[:, 2], 101.0, atol=1e-4))
        self.assertAlmostEqual(lines[0].length2d(), 20.0, delta=0.05)

    def test_offset_slope_open_and_closed(self):
        # Open L-shaped line heading East then North, offset right by 2 m at 2:1 up (+1 m)
        open_ln = Line(
            name="TOE",
            pts=np.array([[1000.0, 2000.0, 50.0], [1000.0, 2010.0, 50.0], [1010.0, 2010.0, 50.0]]),
            layer="TOE",
            closed=False,
        )
        off = drafting.offset_slope_line(open_ln, dist=2.0, side="right", slope="2:1", direction="up")
        self.assertEqual(len(off.pts), 3)
        # Start (1000, 2000) offset right of East = South -> (998, 2000, 51)
        self.assertTrue(np.allclose(off.pts[0], [998.0, 2000.0, 51.0], atol=1e-6))
        # Corner miter -> (998, 2012, 51)
        self.assertTrue(np.allclose(off.pts[1], [998.0, 2012.0, 51.0], atol=1e-6))
        # End -> (1010, 2012, 51)
        self.assertTrue(np.allclose(off.pts[2], [1010.0, 2012.0, 51.0], atol=1e-6))

        # Closed 10x10 square CCW, offset outward by 1 m at -2% grade
        sq = Line(
            name="PAD",
            pts=np.array([
                [1000.0, 2000.0, 100.0],
                [1000.0, 2010.0, 100.0],
                [1010.0, 2010.0, 100.0],
                [1010.0, 2000.0, 100.0],
            ]),
            layer="PAD",
            closed=True,
        )
        sq_out = drafting.offset_slope_line(sq, dist=1.0, side="out", slope="-2%")
        self.assertTrue(sq_out.closed)
        self.assertAlmostEqual(sq_out.pts[:, 0].min(), 999.0, places=5)
        self.assertAlmostEqual(sq_out.pts[:, 0].max(), 1011.0, places=5)
        self.assertAlmostEqual(sq_out.pts[:, 1].min(), 1999.0, places=5)
        self.assertAlmostEqual(sq_out.pts[:, 1].max(), 2011.0, places=5)
        self.assertTrue(np.allclose(sq_out.pts[:, 2], 99.98, atol=1e-6))

    def test_surface_to_grid_regular_and_cli_runners(self):
        P1, F1 = _grid_tin(nx=6, ny=6, step=4.0, z_fn=lambda n, e: 100.0 + 0.05 * (n - 1000.0))
        P2, F2 = _grid_tin(nx=6, ny=6, step=4.0, z_fn=lambda n, e: 100.5)
        rows = drafting.surface_to_grid(P1, F1, spacing=5.0, prefix="PT")
        # 20x20 area from 1000..1020 x 2000..2020 at 5 m spacing -> 5x5 = 25 points
        self.assertEqual(len(rows), 25)
        self.assertEqual(rows[0]["id"], "PT1")
        self.assertAlmostEqual(rows[0]["z"], 100.0, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            xml1 = os.path.join(tmp, "s1.xml")
            xml2 = os.path.join(tmp, "s2.xml")
            dxf_in = os.path.join(tmp, "edge.dxf")
            write_surfaces(xml1, [Surface("S1", P1, F1)])
            write_surfaces(xml2, [Surface("S2", P2, F2)])
            write_lines_dxf(dxf_in, [
                Line("E1", np.array([[1000.0, 2000.0, 100.0], [1000.0, 2010.0, 100.0]]), layer="EDGE")
            ])

            out = os.path.join(tmp, "out")
            r_c = drafting.run_contours(xml1, interval=0.25, out_dir=out, name="test")
            self.assertTrue(os.path.exists(r_c["pdf"]))
            self.assertTrue(os.path.exists(r_c["dxf"]))
            self.assertTrue(os.path.exists(r_c["xml"]))

            r_i = drafting.run_surf_intersect(xml1, xml2, out_dir=out, name="daylight")
            self.assertEqual(r_i["count"], 1)
            self.assertTrue(os.path.exists(r_i["csv"]))

            r_o = drafting.run_offset_slope(dxf_in, dist=2.0, out_dir=out, side="left", slope="1:1", name="bench")
            self.assertEqual(r_o["count"], 1)
            self.assertTrue(os.path.exists(r_o["dxf"]))

            r_g = drafting.run_surf_to_grid(xml1, out_dir=out, spacing=5.0, name="stake")
            self.assertEqual(r_g["count"], 25)
            self.assertTrue(os.path.exists(r_g["csv"]))
            self.assertTrue(os.path.exists(r_g["dxf"]))


if __name__ == "__main__":
    unittest.main()
