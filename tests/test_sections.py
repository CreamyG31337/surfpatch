"""Synthetic tests for surfpatch.sections (cross-sections along a path + AEA cut/fill comparison)."""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from rxlkit.landxml import Surface, write_surfaces
from surfpatch import sections
from surfpatch.linework import Line, write_lines_dxf


def _flat_tin(z_val, n0=1000.0, n1=1020.0, e0=1990.0, e1=2010.0, step=4.0):
    ns = np.arange(n0, n1 + 0.1, step)
    es = np.arange(e0, e1 + 0.1, step)
    pts = [(n, e, float(z_val(n, e)) if callable(z_val) else float(z_val)) for n in ns for e in es]
    nx = len(es)
    ny = len(ns)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.append((a, a + 1, a + nx + 1))
            faces.append((a, a + nx + 1, a + nx))
    return np.asarray(pts, float), np.asarray(faces, int)


class TestSections(unittest.TestCase):
    def test_exact_aea_volume_and_areas(self):
        # Alignment heading due North along E=2000 from N=1000 to N=1020 (20 m long)
        # Surface A at z = 100.0, Surface B at z = 101.0 (1.0 m uniform fill over 20 m width -> 20 m2/station -> 400 m3 total)
        P1, F1 = _flat_tin(100.0)
        P2, F2 = _flat_tin(101.0)
        with tempfile.TemporaryDirectory() as tmp:
            aln_dxf = os.path.join(tmp, "cl.dxf")
            write_lines_dxf(aln_dxf, [Line("CL", np.array([[1000.0, 2000.0, 100.0], [1020.0, 2000.0, 100.0]]), layer="CL")])
            xml_a = os.path.join(tmp, "base.xml")
            xml_b = os.path.join(tmp, "lift.xml")
            write_surfaces(xml_a, [Surface("BASE", P1, F1)])
            write_surfaces(xml_b, [Surface("LIFT", P2, F2)])

            out = os.path.join(tmp, "out")
            res = sections.run_sections(
                aln_dxf, xml_a, out_dir=out, surface_b=xml_b,
                sta_step=5.0, half_width=10.0, off_step=1.0, name="pad",
            )
            self.assertEqual(res["station_count"], 5)
            self.assertAlmostEqual(res["cum_fill_m3"], 400.0, delta=0.5)
            self.assertAlmostEqual(res["cum_cut_m3"], 0.0, delta=0.01)
            self.assertTrue(os.path.exists(res["pdf"]))
            self.assertTrue(os.path.exists(res["csv"]))
            self.assertTrue(os.path.exists(res["dxf"]))


if __name__ == "__main__":
    unittest.main()
