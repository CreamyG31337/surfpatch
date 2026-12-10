"""Tests for surfpatch.blastcheck on a synthetic channel (N 1000 / E 2000, made-up values).

Channel: straight alignment due north, invert 6 m wide (3 m each side), 1H:8V walls 8 m high, centreline grade
100.00 falling 2 % per metre of station. Expected clearances come from the closed form for a 1H:8V wall:
wall at height z above grade sits u_w = 3 + (z - grade) / 8 out from the centreline, and the square distance
from a point at u is (u_w - u) * 8 / sqrt(65), + inside.
"""
import csv
import json
import math

import numpy as np
import pymupdf
import pytest
from openpyxl import load_workbook

from rxlkit.builder import build_rxl
from surfpatch import blastcheck, cli

N0, E0 = 1000.0, 2000.0
COS = 8.0 / math.sqrt(65.0)
BATTER = math.degrees(math.atan(8.0))          # 82.875 deg: parallel to a 1H:8V wall


def grade(sta):
    return 100.0 - 0.02 * sta


def u_wall(sta, z):
    return 3.0 + (z - grade(sta)) / 8.0


def _rxl(tmp_path):
    p = tmp_path / "CHANNEL.rxl"
    p.write_text(build_rxl({
        "name": "CHANNEL",
        "horizontal": {"pis": [{"north": N0, "east": E0}, {"north": N0 + 60.0, "east": E0}]},
        "vertical": {"vpis": [{"station": 0.0, "elevation": 100.0}, {"station": 60.0, "elevation": 98.8}]},
        "templates": {
            "records": {"CH": [{"code": "INV", "h": 3.0, "v": 0.0}, {"code": "TOP", "h": 1.0, "v": 8.0}]},
            "positions": [{"station": 0.0, "left": "CH", "right": "CH"},
                          {"station": 60.0, "left": "CH", "right": "CH"}],
        },
    }), encoding="utf-8")
    return p


# (id, station, side, u inside the wall at collar El 104 (m), depth, dip, flags)
SPEC = [("W1", 20.00, "L", 0.30, None, 90.0, ""),     # vertical pre-shear, 300 mm in at the collar
        ("W2", 20.75, "L", 0.30, None, 90.0, ""),
        ("W3", 21.50, "L", 0.30, None, 90.0, ""),
        ("W4", 22.40, "L", 0.30, None, 90.0, ""),     # 0.90 m gap: spacing fail
        ("E1", 20.00, "R", 0.50, 4.40, BATTER, ""),   # battered parallel to the wall, 500 mm in all the way
        ("E2", 21.00, "R", 0.50, 4.40, BATTER, "INV"),  # same, but leaning out: crosses the wall
        ("P1", 21.00, "R", 2.40, None, 90.0, ""),     # production, sub-drill 400 mm
        ("BAD", 22.00, "R", 2.40, 4.0, 90.0, ""),     # collar 5 m low: data flag
        ("TYPO", 23.00, "R", 2.40, 4.0, 8.5, ""),     # dip typo: data flag
        ]
SUB = {"W1": 0.30, "W2": 0.30, "W3": 0.30, "W4": 0.30, "P1": 0.40}   # sub-drill wanted below grade at the collar


def _holes_csv(tmp_path):
    rows = []
    for hid, sta, side, inside, depth, dip, flags in SPEC:
        z = 104.0 if hid != "BAD" else 99.0
        u = u_wall(sta, 104.0) - inside
        off = -u if side == "L" else u
        n, e = N0 + sta, E0 + off
        if depth is None:
            depth = z - (grade(sta) - SUB[hid])
        rows.append([hid, f"{n:.4f}", f"{e:.4f}", f"{z:.4f}", f"{depth:.4f} {dip:.4f} {flags}".strip()])
    p = tmp_path / "holes.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "N", "E", "Z", "CODE"])             # header row is skipped
        w.writerows(rows)
    return p


def _cfg(tmp_path):
    _rxl(tmp_path)
    _holes_csv(tmp_path)
    cfg = {
        "name": "TEST blast", "title": "Test Blast - Drill Hole Check", "alignment": "CHANNEL.rxl",
        "csv": ["holes.csv"], "columns": ["P", "N", "E", "Z", "code"],
        "subdrill": {"max": 0.300},
        "roles": [
            {"name": "Pre-shear", "ids": ["W*"], "wall_tolerance": {"inside": 0.300, "outside": 0.300},
             "wall_check_at": ["collar"], "spacing": {"max": 0.750}},
            {"name": "Buffer", "dip_below": 89.0, "wall_tolerance": {"inside": None, "outside": 0.0},
             "wall_check_at": ["hole"]},
            {"name": "Production"},
        ],
        "offset_sides": ["West", "East"],
        "notes": ["Synthetic test."], "signature": {"checked_by": "XYZ", "date": "today"},
        "logo": None, "project": "Test project",
    }
    p = tmp_path / "blastcheck.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


def test_section_and_clearance_closed_form():
    from rxlkit.roadxml import Corridor
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        cor = Corridor.load(str(_rxl(Path(d))))
    floor, walls = blastcheck.section(cor, 10.0, "R")
    assert floor[:, 0].tolist() == pytest.approx([0.0, 3.0])
    assert len(walls) == 1
    g = grade(10.0)
    assert blastcheck.grade_at(floor, 1.0) == pytest.approx(g)
    assert blastcheck.grade_at(floor, 7.0) == pytest.approx(g)        # level past the floor
    for z, u in ((g + 4.0, 3.2), (g + 9.0, 4.0), (g - 1.0, 3.0), (g + 4.0, 4.0)):  # incl. above top, below grade
        assert blastcheck.wall_clearance(walls, u, z) == pytest.approx((u_wall(10.0, z) - u) * COS, abs=1e-9)
    assert blastcheck.wall_clearance([], 1.0, 1.0) is None


def test_compute_checks(tmp_path):
    res = blastcheck.compute(blastcheck.load_config(_cfg(tmp_path)))
    H = {h["id"]: h for h in res["holes"]}
    assert len(H) == len(SPEC)
    # vertical pre-shear: 300 mm in at the collar (300 horizontal * cos), out at grade by the batter it misses
    w1 = H["W1"]
    assert w1["role"] == "Pre-shear" and w1["side"] == "L"
    assert w1["w_collar"] == pytest.approx(0.30 * COS, abs=1e-4)
    u = u_wall(20.0, 104.0) - 0.30
    assert w1["w_grade"] == pytest.approx((3.0 - u) * COS, abs=1e-4)
    assert w1["subdrill"] == pytest.approx(0.30, abs=1e-4)
    assert w1["gradept"][2] == pytest.approx(grade(20.0), abs=1e-3)
    # battered parallel: constant clearance; leaning out instead: outside at grade -> FAIL on the "hole" check
    e1, e2 = H["E1"], H["E2"]
    assert e1["role"] == e2["role"] == "Buffer"
    assert e1["w_min"] == pytest.approx(0.5 * COS, abs=2e-3) and e1["w_max"] == pytest.approx(0.5 * COS, abs=2e-3)
    assert e1["toe"][1] < e1["e"]                       # leaned toward the centreline (west, on the east wall)
    assert e1["status"] == "PASS"
    assert e2["toe"][1] > e2["e"] and e2["w_min"] < 0 and e2["status"] == "FAIL"
    # production: sub-drill 400 > 300
    assert H["P1"]["subdrill"] == pytest.approx(0.40, abs=1e-4)
    assert H["P1"]["status"] == "FAIL" and "sub-drill 400 mm" in H["P1"]["issues"][0]
    # data flags
    assert H["BAD"]["status"] == "CHECK" and "neighbours" in H["BAD"]["issues"][0]
    assert H["TYPO"]["status"] == "CHECK" and H["TYPO"]["dip_used"] == 90.0
    # spacing along the west pre-shear line: 0.75, 0.75, 0.90 (fail)
    sp = [s for s in res["spacing"] if s["side"] == "L"]
    assert [round(s["collar"], 3) for s in sp] == [0.75, 0.75, 0.9]
    assert [s["status"] for s in sp] == ["PASS", "PASS", "FAIL"]
    assert H["W3"]["status"] == H["W4"]["status"] == "FAIL"
    assert H["W1"]["status"] == "PASS"
    sm = blastcheck.summary(res)
    assert (sm["holes"], sm["passed"], sm["failed"], sm["check"]) == (9, 3, 4, 2)


def test_azimuth_column_and_no_wall_band_default(tmp_path):
    _rxl(tmp_path)
    p = tmp_path / "az.csv"
    sta, z = 30.0, 104.0
    u = u_wall(sta, z) - 0.20
    # due west from the east wall = toward the centreline; same as the default lean
    p.write_text(f"A1,{N0 + sta},{E0 + u},{z},4.0,{BATTER},270\n", encoding="utf-8")
    cfg = {"alignment": "CHANNEL.rxl", "csv": "az.csv", "columns": ["P", "N", "E", "Z", "depth", "dip", "azimuth"],
           "_base": str(tmp_path)}
    res = blastcheck.compute(cfg)
    h = res["holes"][0]
    assert h["role"] == "Wall line"                     # default roles: within 0.6 m of the wall
    assert h["toe"][1] == pytest.approx(E0 + u - 4.0 * math.cos(math.radians(BATTER)), abs=1e-6)
    assert h["w_collar"] == pytest.approx(0.20 * COS, abs=1e-4)
    assert h["w_toe"] == pytest.approx(0.20 * COS, abs=2e-3)


def test_cli_outputs(tmp_path, capsys):
    cfg = _cfg(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as ex:
        cli.main(["blastcheck", str(cfg), "--out", str(out)])
    assert ex.value.code == 2                           # some holes fail
    text = capsys.readouterr().out
    assert "9 holes: 3 PASS, 4 FAIL, 2 CHECK" in text
    pdf = pymupdf.open(str(out / "TEST blast.pdf"))
    assert pdf.page_count == 2
    p1 = pdf[0].get_text()
    assert "Test Blast - Drill Hole Check" in p1 and "Section" in p1
    assert "W4" in pdf[1].get_text() and "Spacing along each wall line" in pdf[1].get_text()
    wb = load_workbook(out / "TEST blast.xlsx")
    assert wb.sheetnames == ["Holes", "Spacing", "Data flags"]
    import ezdxf
    doc = ezdxf.readfile(str(out / "TEST blast 3D holes.dxf"))
    lines = doc.modelspace().query("LINE")
    assert len(lines) == 9                              # every hole with a depth (flagged ones too)
    z = sorted(round(v, 3) for ln in lines for v in (ln.dxf.start.z, ln.dxf.end.z))
    assert z[-1] == 104.0
