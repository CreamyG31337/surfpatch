"""Synthetic tests for extended surfpatch.cogo commands (offset-slope, reverse, explode, break, densify, weed, hachures)."""
from __future__ import annotations

import unittest

from surfpatch.cogo import Cogo, length


class TestCogoExtra(unittest.TestCase):
    def test_all_seven_new_commands(self):
        script = """
        point A 1000 2000 100.0
        point B 1000 2010 100.0
        point C 1000 2020 100.0
        pline TOP A B C
        offset-slope TOE TOP 4.0 right slope 2:1 down
        hachures H TOP TOE step 4.0 short 0.5
        densify DENSE TOP every 2.0
        weed SIMPLE DENSE tol 0.01 z 0.005
        break P1 P2 TOP dist 6.0
        explode SEG TOP
        reverse P1
        """
        c = Cogo()
        c.run_text(script)

        # offset-slope: 4.0 m right at 2:1 down -> dZ = -2.0 m -> Z = 98.0
        self.assertIn("TOE", c.ents)
        self.assertAlmostEqual(c.ents["TOE"]["z"][0], 98.0, places=4)

        # hachures: 20 m line at 4 m step -> 5 ticks H1..H5
        self.assertIn("H1", c.ents)
        self.assertIn("H5", c.ents)

        # densify: 20 m at 2 m step -> 11 vertices; weed reduces collinear straight line back to 2 vertices
        self.assertEqual(len(c.ents["DENSE"]["geom"].vertices), 11)
        self.assertEqual(len(c.ents["SIMPLE"]["geom"].vertices), 2)

        # break at 6 m -> P1 (6 m) and P2 (14 m)
        self.assertAlmostEqual(length(c.ents["P1"]["geom"]) / 1000.0, 6.0, places=3)
        self.assertAlmostEqual(length(c.ents["P2"]["geom"]) / 1000.0, 14.0, places=3)

        # explode TOP (2 segments) -> SEG1, SEG2
        self.assertIn("SEG1", c.ents)
        self.assertIn("SEG2", c.ents)

        # reverse P1 -> start is now at E=2006, end at E=2000
        g_rev = c.ents["P1"]["geom"]
        n0, e0 = c.S(g_rev.a)
        n1, e1 = c.S(g_rev.b)
        self.assertAlmostEqual(e0, 2006.0, places=3)
        self.assertAlmostEqual(e1, 2000.0, places=3)


if __name__ == "__main__":
    unittest.main()
