"""tie / drape / inverse / cogo on synthetic data with hand-worked answers (local coordinates N 1000 / E 2000)."""
import math

import numpy as np
import pytest

from rxlkit.landxml import Surface, read_surface, write_surfaces
from surfpatch import drape, inverse, tie
from surfpatch.linework import Line, parse_bearing, read_lines, write_lines_dxf
from surfpatch.tinbuild import tin_from_grid


def _ground(path, fn, e=(1950, 2151), n=(950, 1061), step=1.0):
    E, N = np.meshgrid(np.arange(*e, step), np.arange(*n, step))
    P, F = tin_from_grid(np.c_[N.ravel(), E.ravel(), fn(E, N).ravel()], max_edge=1.5 * step)
    write_surfaces(path, [Surface("EG", P, F)])
    return P, F


def _edge(path, pts, closed=False, name="Edge 1"):
    write_lines_dxf(path, [Line(name, np.asarray(pts, float), "EDGE", closed)])


# ---------------------------------------------------------------- tie

def test_tie_straight_cut_matches_hand_answer(tmp_path):
    # ground rises 10 % away from a flat edge at 95.0: 95 + d/2 = 100 + 0.1 d  ->  d = 12.5, height 6.25
    _ground(tmp_path / "g.xml", lambda E, N: 100 + 0.1 * (N - 1000))
    _edge(tmp_path / "e.dxf", [[1000, 2000, 95.0], [1000, 2100, 95.0]])
    sm, paths, res = tie.run({"_base": str(tmp_path), "edge": "e.dxf", "ground": "g.xml", "side": "left",
                              "cut": "2:1", "fill": "1.5:1", "report_step": 25}, str(tmp_path / "out"))
    assert sm["tied"] == sm["stations"] == 5
    for r in res["stations"]:
        assert r["kind"] == "cut"
        assert r["offset"] == pytest.approx(12.5, abs=0.01)
        assert r["height"] == pytest.approx(6.25, abs=0.005)
    # prism: 0.5 * 5.0 * 12.5 per metre over 100 m
    assert sm["cut_m3"] == pytest.approx(3125.0, rel=0.002)
    assert sm["fill_m3"] == pytest.approx(0.0, abs=0.5)
    assert res["tin_ok"]
    s = read_surface(paths["tin"])
    assert len(s.faces) > 100
    names = {ln.name for ln in read_lines(paths["dxf"])}
    assert "Edge 1" in names and any("catch" in n for n in names)
    assert sm["catch_length"] == pytest.approx(100.0, abs=0.05)


def test_tie_fill_right_side(tmp_path):
    # edge at 101 running east; to its right (south) the ground falls 10 %: 101 - d/2 = 100 - 0.1 d -> d = 2.5
    _ground(tmp_path / "g.xml", lambda E, N: 100 + 0.1 * (N - 1000))
    _edge(tmp_path / "e.dxf", [[1000, 2000, 101.0], [1000, 2100, 101.0]])
    sm, _, res = tie.run({"_base": str(tmp_path), "edge": "e.dxf", "ground": "g.xml", "side": "right",
                          "cut": "2:1", "fill": "2:1", "report_step": 50}, str(tmp_path / "out"))
    for r in res["stations"]:
        assert r["kind"] == "fill"
        assert r["offset"] == pytest.approx(2.5, abs=0.01)
        assert r["height"] == pytest.approx(-1.25, abs=0.005)
    assert sm["fill_m3"] == pytest.approx(0.5 * 1.0 * 2.5 * 100, rel=0.01)   # 125 m3: triangle 1 m deep at the edge


def test_tie_benches(tmp_path):
    # cut 1:1, 1 m bench every 2 m; ground 100 + 0.2 d, edge 95: the third face catches at d = 10, height 7
    _ground(tmp_path / "g.xml", lambda E, N: 100 + 0.2 * (N - 1000))
    _edge(tmp_path / "e.dxf", [[1000, 2000, 95.0], [1000, 2060, 95.0]])
    sm, _, res = tie.run({"_base": str(tmp_path), "edge": "e.dxf", "ground": "g.xml", "side": "left",
                          "cut": "1:1", "fill": None, "cut_bench": {"height": 2, "width": 1},
                          "report_step": 20}, str(tmp_path / "out"))
    for r in res["stations"]:
        assert r["offset"] == pytest.approx(10.0, abs=0.02)
        assert r["height"] == pytest.approx(7.0, abs=0.01)
    assert len(res["benches"]) >= 4            # crest + back of 3 benches (the last back can be past the catch)
    crest = [x for lbl, x in res["benches"] if "bench 1 crest" in lbl][0]
    assert np.allclose(crest[:, 0], 1002.0, atol=0.01) and np.allclose(crest[:, 2], 97.0, atol=0.01)


def test_tie_closed_pad_corners_and_limit(tmp_path):
    import shapely
    _ground(tmp_path / "g.xml", lambda E, N: 100 + 4 * np.sin((E - 1900) / 25.0) + 0.06 * (N - 1000),
            e=(1900, 2201), n=(900, 1151))
    L = [[1000, 2000], [1000, 2080], [1040, 2080], [1040, 2040], [1070, 2040], [1070, 2000]]   # an L: inside corner
    _edge(tmp_path / "pad.dxf", np.c_[L, np.full(len(L), 101.0)], closed=True, name="Pad")
    import ezdxf
    d = ezdxf.new()
    d.modelspace().add_lwpolyline([[1950, 940], [2084, 940], [2084, 1130], [1950, 1130]], close=True)
    d.saveas(tmp_path / "lim.dxf")
    sm, paths, res = tie.run({"_base": str(tmp_path), "edge": "pad.dxf", "ground": "g.xml", "cut": "1.5:1",
                              "fill": "2:1", "limit": "lim.dxf"}, str(tmp_path / "out"))
    assert res["side"] == "out"
    assert sm["cut_m3"] > 100 and sm["fill_m3"] > 100
    for _, xyz in res["catch"]:
        assert shapely.LineString(xyz[:, [1, 0]]).is_simple          # no fold at the inside corner
    assert res["tin_ok"]
    assert abs(res["grid_cut_m3"] - sm["cut_m3"]) < 0.05 * sm["cut_m3"]   # grid and exact TIN volumes agree
    stopped = [r for r in res["stations"] if r["status"].startswith("stops at the limit")]
    assert stopped and all(r["kind"] == "cut" for r in stopped)
    assert any("plan limit" in f for f in sm["flags"])
    # the slope never crosses the limit
    lim = shapely.Polygon([[1950, 940], [2084, 940], [2084, 1130], [1950, 1130]]).buffer(0.3)
    assert all(lim.contains(shapely.Point(e, n)) for n, e, _ in res["tin"][0])


def test_tie_input_errors(tmp_path):
    _ground(tmp_path / "g.xml", lambda E, N: 100 + 0 * E)
    write_lines_dxf(tmp_path / "two.dxf", [Line("A", np.array([[1000, 2000, 1.0], [1000, 2010, 1.0]]), "X"),
                                           Line("B", np.array([[1010, 2000, 1.0], [1010, 2010, 1.0]]), "X")])
    with pytest.raises(ValueError, match="exactly one edge"):
        tie.solve({"_base": str(tmp_path), "edge": "two.dxf", "ground": "g.xml", "side": "left"})
    with pytest.raises(ValueError, match="side"):
        tie.solve({"_base": str(tmp_path), "edge": "two.dxf", "edge_name": "A", "ground": "g.xml"})
    assert tie.parse_slope("2:1") == 2 and tie.parse_slope("0.5H:1V") == 0.5 and tie.parse_slope("50%") == 2
    assert tie.parse_slope(None) is None


# ---------------------------------------------------------------- drape

def test_drape_exact_lies_on_surface_and_splits(tmp_path):
    import ezdxf
    P, F = _ground(tmp_path / "g.xml", lambda E, N: 100 + 3 * np.sin((E - 1950) / 17.0) + 0.05 * (N - 1000))
    d = ezdxf.new()
    m = d.modelspace()
    m.add_lwpolyline([(2000, 1000), (2073.3, 1031.7), (2120, 1050), (2190, 1050)], dxfattribs={"layer": "DITCH"})
    m.add_arc((2050, 1000), 20, 0, 180, dxfattribs={"layer": "CURB"})
    d.saveas(tmp_path / "l.dxf")
    sm, paths, res = drape.run({"_base": str(tmp_path), "input": "l.dxf", "surface": "g.xml"},
                               str(tmp_path / "out"))
    dr = drape.Draper(res["P"], res["F"])          # the surface as read from the file (4-decimal elevations)
    for x in res["lines"]:
        p = x["line"].pts
        mid = (p[:-1] + p[1:]) / 2
        assert np.nanmax(np.abs(dr.sample(mid[:, 1], mid[:, 0]) - mid[:, 2])) < 1e-6   # on the surface between too
    ditch = [x["line"] for x in res["lines"] if x["line"].layer == "DITCH"][0]
    assert ditch.pts[-1, 1] == pytest.approx(2150.0, abs=1e-6)                         # stops at the surface edge
    assert any("off the surface" in w for _, w in sm["split"])
    # vertices mode keeps only the line's own vertices (+ the step)
    _, _, r2 = drape.run({"_base": str(tmp_path), "input": "l.dxf", "surface": "g.xml", "mode": "vertices",
                          "layers": ["DITCH"]}, str(tmp_path / "out2"))
    assert len(r2["lines"][0]["line"].pts) == 3


def test_drape_points_check(tmp_path):
    _ground(tmp_path / "g.xml", lambda E, N: 100 + 0.02 * (E - 2000))
    rows = [(i, 1000 + i, 2000 + 3 * i, 100 + 0.06 * i + 0.04) for i in range(1, 11)] + [(99, 1000, 2500, 1.0)]
    (tmp_path / "s.csv").write_text("".join(f"{p},{n},{e},{z},CHK\n" for p, n, e, z in rows))
    sm, paths, _ = drape.run({"_base": str(tmp_path), "input": "s.csv", "surface": "g.xml"}, str(tmp_path / "o"))
    assert sm["off"] == 1
    assert sm["dz"]["n"] == 10 and sm["dz"]["mean"] == pytest.approx(0.04, abs=1e-6)
    assert "check" in paths


# ---------------------------------------------------------------- inverse

def test_inverse_traverse_radial_and_bearings(tmp_path):
    (tmp_path / "p.csv").write_text("CP1,1000,2000,100,C\nA,1000,2030,101.5,P\nB,1040,2030,101,P\n"
                                    "C,1040,2000,100.25,P\n")
    res = inverse.compute({"_base": str(tmp_path), "input": "p.csv", "closed": True})
    assert res["area"] == pytest.approx(1200.0) and res["perimeter"] == pytest.approx(140.0)
    assert res["legs"][0]["sd"] == pytest.approx(math.hypot(30, 1.5))
    res = inverse.compute({"_base": str(tmp_path), "input": "p.csv", "radial": "CP1"})
    b = [l for l in res["legs"] if l["to"][0] == "B"][0]
    assert inverse.fmt_az(b["az"]) == "36°52'12\"" and b["hd"] == pytest.approx(50.0)
    assert parse_bearing("N36-52-12E") == pytest.approx(36.87, abs=1e-3)
    assert parse_bearing("S 10°30'00\" W") == pytest.approx(190.5)
    assert parse_bearing("270-00-00") == 270.0


def test_inverse_dxf_curve_table(tmp_path):
    import ezdxf
    d = ezdxf.new()
    b = math.tan(math.radians(90) / 4)
    d.modelspace().add_lwpolyline([(2000, 1000, 0), (2020, 1000, b), (2030, 1010, 0), (2030, 1025, 0)],
                                  format="xyb", dxfattribs={"layer": "CL"})
    d.saveas(tmp_path / "cl.dxf")
    res, paths = inverse.run({"_base": str(tmp_path), "input": "cl.dxf"}, str(tmp_path / "o"))
    rows = res["lines"][0]["rows"]
    assert [r["kind"] for r in rows] == ["line", "arc", "line"]
    arc = rows[1]
    assert arc["radius"] == pytest.approx(10.0) and arc["delta"] == pytest.approx(90.0)
    assert arc["length"] == pytest.approx(5 * math.pi) and arc["turn"] == "left"
    assert arc["az_in"] == pytest.approx(90.0) and arc["az_out"] == pytest.approx(0.0)


# ---------------------------------------------------------------- cogo

SCRIPT = """
layer CONTROL
point CP1 1000 2000 100.000
point CP2 1000 2100 101.000
layer PAD
point A from CP1 brg 45-00-00 dist 14.1421356 dz 0.5
point B from A brg 90 dist 30 grade 2%
point C from B angle 90 back A dist 20
line AB A B
line BC B C
fillet F1 AB BC 5
point D int AB BC
point E brgbrg CP1 0 CP2 300
point H brgdist CP1 30 CP2 90 far
point P1 along AB 10 offset 2
pline PAD A B C closed
area PAD
offset PADO PAD 2 right
curve C1 after BC radius 10 delta 90 right
line L1 CP1 CP2
points ST every L1 25
rotate AB3 AB about A angle 90
mirror AB4 AB axis L1
"""


def test_cogo_script(tmp_path):
    pytest.importorskip("liftdraft")
    from surfpatch import cogo
    (tmp_path / "t.cogo").write_text(SCRIPT)
    c, paths = cogo.run(str(tmp_path / "t.cogo"), str(tmp_path / "o"))
    P = c.points
    assert P["A"][:3] == pytest.approx([1010, 2010, 100.5], abs=1e-6)
    assert P["B"][:3] == pytest.approx([1010, 2040, 101.1], abs=1e-6)
    assert P["C"][:2] == pytest.approx([1030, 2040], abs=1e-6)
    assert P["D"][:2] == pytest.approx([1010, 2040], abs=1e-6)
    assert P["E"][:2] == pytest.approx([1000 + 100 / math.tan(math.radians(60)), 2000], abs=1e-6)
    assert math.hypot(P["H"][0] - 1000, P["H"][1] - 2100) == pytest.approx(90, abs=1e-6)
    assert P["P1"][:2] == pytest.approx([1008, 2020], abs=1e-6)        # + offset is right of travel (east -> south)
    assert len([n for n in P if n.startswith("ST")]) == 5
    assert P["ST3"][2] == pytest.approx(100.5)
    f1 = c.ents["F1"]["geom"]
    assert f1.radius == pytest.approx(5000) and f1.sweep_deg == pytest.approx(90)
    assert c.ents["PADO"]["geom"].closed and c.ents["PADO"]["geom"].area_mm2() / 1e6 > 300 + 2 * 86
    assert "area 300.0000" in "\n".join(c.reports)
    # outputs read back: arcs exact, names kept
    res = inverse.compute({"_base": str(tmp_path / "o"), "input": "t.dxf"})
    f1row = [r for ln in res["lines"] if ln["name"] == "F1" for r in ln["rows"]][0]
    assert f1row["radius"] == pytest.approx(5.0) and f1row["turn"] == "left"
    c1row = [r for ln in res["lines"] if ln["name"] == "C1" for r in ln["rows"]][0]
    assert c1row["radius"] == pytest.approx(10.0) and c1row["turn"] == "right"
    assert {"A", "CP1"} <= {p[0] for p in inverse.read_points(paths["dxf"])}
    assert {ln.name for ln in read_lines(paths["xml"])} >= {"AB", "F1", "PAD"}


def test_cogo_errors_name_the_line(tmp_path):
    pytest.importorskip("liftdraft")
    from surfpatch import cogo
    with pytest.raises(cogo.CogoError, match=r"line 4 .*collinear"):
        cogo.Cogo(str(tmp_path)).run_text("point A 1000 2000\npoint B 1000 2010\npoint C 1000 2020\n"
                                          "arc X 3pt A B C\n")
    with pytest.raises(cogo.CogoError, match="no point named"):
        cogo.Cogo(str(tmp_path)).run_text("line L A B\n")
    with pytest.raises(cogo.CogoError, match="does not reach"):
        cogo.Cogo(str(tmp_path)).run_text("point A 1000 2000\npoint B 1000 2100\npoint H brgdist A 30 B 60\n")
