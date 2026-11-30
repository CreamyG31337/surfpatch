"""seccheck on a synthetic section sheet (made-up local coordinates, N 1000 / E 2000)."""
import numpy as np
import pymupdf
import pytest

from rxlkit.landxml import Surface, write_surfaces
from rxlkit.tin import plan_areas
from surfpatch import seccheck

SCALE = 200
PT = 72.0 / (SCALE * 0.0254)          # pt per m at 1:200
X0, Y90 = 340.0, 470.0                # page position of offset 0 / elevation 90
ORANGE = (1.0, 0.5, 0.0)
# drawn line: left shelf, wall, 6 m invert, wall, right shelf drawn in two pieces with a 1 m gap
DRAWN = [(-15.0, 110.0), (-8.0, 110.0), (-3.0, 100.0), (3.0, 100.0), (4.0, 108.0), (8.0, 108.5)]
DRAWN_2 = [(9.0, 108.6), (14.0, 109.0)]


def _xy(o, z):
    return X0 + o * PT, Y90 - (z - 90.0) * PT


class StraightAlignment:
    """Station runs north from N 1000 / E 2000; + offset is east."""

    def point(self, s, off):
        return 1000.0 + np.asarray(s, float), 2000.0 + np.asarray(off, float)

    def station_offset(self, n, e):
        return np.asarray(n, float) - 1000.0, np.asarray(e, float) - 2000.0


def _sheet(path):
    doc = pymupdf.open()
    page = doc.new_page(width=700, height=520)
    sh = page.new_shape()
    for o in range(-20, 21, 10):                       # vertical grid + offset labels
        x, _ = _xy(o, 0)
        sh.draw_line((x, Y90 - 30 * PT), (x, Y90))
        page.insert_text((x - 4, Y90 + 14), str(abs(o)), fontsize=7)
    for z in range(90, 121, 10):                       # horizontal grid + elevation labels
        _, y = _xy(0, z)
        sh.draw_line(_xy(-20, z), _xy(20, z))
        page.insert_text((X0 - 20 * PT - 22, y + 2), str(z), fontsize=7)
    sh.finish(color=(0.6, 0.6, 0.6), width=0.5, closePath=False)
    for line in (DRAWN, DRAWN_2):
        for a, b in zip(line[:-1], line[1:]):
            sh.draw_line(_xy(*a), _xy(*b))
    sh.draw_line(_xy(17.0, 95.0), _xy(17.2, 95.0))     # stray tick
    sh.finish(color=ORANGE, width=1.68, closePath=False)
    sh.commit()
    doc.save(path)


def _design(path, profile, dz=0.0):
    """Extrude a section profile along stations 0..20 into a TIN."""
    P = np.asarray(profile, float)
    stas = np.arange(0.0, 20.01, 1.0)
    pts = [(1000.0 + s, 2000.0 + o, z + dz) for s in stas for o, z in P]
    n = len(P)
    F = []
    for i in range(len(stas) - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            F += [[a, b, d], [a, d, c]]
    pts, F = np.array(pts), np.array(F)
    if np.median(plan_areas(pts, F)) < 0:
        F = F[:, [0, 2, 1]]
    write_surfaces(path, [Surface(name="design", points=pts, faces=F)])


@pytest.fixture
def cfg(tmp_path):
    _sheet(tmp_path / "sections.pdf")
    return dict(design=str(tmp_path / "design.xml"), scale=SCALE, tolerance=0.05,
                sheets=[{"pdf": str(tmp_path / "sections.pdf"), "page": 0,
                         "panels": [{"name": "A", "station": 10.0, "clip": [0.0, 0.0, 1.0, 1.0]}]}])


def test_reads_scale_chain_gap_and_stray(cfg):
    sec = seccheck.read_sections(cfg)[0]
    assert sec["problems"] == []
    assert sec["info"]["pt_per_m_x"] == pytest.approx(PT, rel=1e-3)
    assert sec["info"]["pt_per_m_y"] == pytest.approx(PT, rel=1e-3)
    L = np.asarray(sec["line"])
    assert L[0] == pytest.approx([-15.0, 110.0], abs=0.01)
    assert L[-1] == pytest.approx([14.0, 109.0], abs=0.01)
    assert len(sec["bridges"]) == 1 and sec["bridges"][0]["gap"] == pytest.approx(1.0, abs=0.02)
    assert len(sec["strays"]) == 1


def test_pass_when_design_matches(cfg, tmp_path):
    # design runs 1 m past both drawn ends (as a real design does to daylight)
    _design(cfg["design"], [(-16.0, 110.0)] + DRAWN + DRAWN_2 + [(15.0, 109.08)])
    s = seccheck.run(cfg, tmp_path / "out", alignment=StraightAlignment(), plots=False)
    assert s["passed"], seccheck.format_summary(s)
    assert s["sections"][0]["sides"]["left"]["max"] < 0.02


def test_fail_when_one_side_left_out(cfg, tmp_path):
    _design(cfg["design"], DRAWN[2:] + DRAWN_2)        # west shelf and wall top missing
    s = seccheck.run(cfg, tmp_path / "out", alignment=StraightAlignment(), plots=False)
    left = s["sections"][0]["sides"]["left"]
    assert not s["passed"]
    assert left["uncovered_points"] > 0 and left["uncovered_range"][0] == pytest.approx(-15.0, abs=0.05)
    assert "FAIL" in seccheck.format_summary(s)


def test_fail_when_design_off(cfg, tmp_path):
    _design(cfg["design"], DRAWN + DRAWN_2, dz=0.3)
    s = seccheck.run(cfg, tmp_path / "out", alignment=StraightAlignment(), plots=True)
    right = s["sections"][0]["sides"]["right"]
    assert not s["passed"] and right["max"] == pytest.approx(0.3, abs=0.05)
    assert right["worst_is"] == "design above drawn line"
    assert (tmp_path / "out" / "seccheck.pdf").exists()


def test_wrong_scale_is_a_problem(cfg):
    cfg["scale"] = 250
    sec = seccheck.read_sections(cfg)[0]
    assert any("expected" in p for p in sec["problems"])
