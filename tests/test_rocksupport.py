"""Tests for surfpatch.rocksupport on a synthetic channel (N 1000 / E 2000, made-up values).

Channel: straight alignment due north, invert 6 m wide, 1H:8V walls 8 m high, centreline grade 100.00 falling 2 %.
Dowels on a 2 m x 2 m pattern in 5 m bays named like "W 20 D3" (left wall bays named by their start station, right
wall by their end station), numbered top row first, north to south. Drains on 3 m x 3 m on the left wall.
Planted problems: a re-shot dowel in a later file, a dowel missing from the sequence, a 6 m stretch with no dowels,
a column named into the wrong bay, a dowel named W on the east wall, a blank code, a typo code, a bent bar.
"""
import csv
import json
import math

import numpy as np
import pymupdf
from openpyxl import load_workbook

from rxlkit.builder import build_rxl
from surfpatch import cli, rocksupport

N0, E0 = 1000.0, 2000.0


def grade(sta):
    return 100.0 - 0.02 * sta


def u_wall(sta, z):
    return 3.0 + (z - grade(sta)) / 8.0


def make_site(d):
    """Write CHANNEL.rxl, two dowel files, a drain file and a completion record into folder `d`. Returns cfg dict."""
    (d / "CHANNEL.rxl").write_text(build_rxl({
        "name": "CHANNEL",
        "horizontal": {"pis": [{"north": N0, "east": E0}, {"north": N0 + 80.0, "east": E0}]},
        "vertical": {"vpis": [{"station": 0.0, "elevation": 100.0}, {"station": 80.0, "elevation": 98.4}]},
        "templates": {
            "records": {"CH": [{"code": "INV", "h": 3.0, "v": 0.0}, {"code": "TOP", "h": 1.0, "v": 8.0}]},
            "positions": [{"station": 0.0, "left": "CH", "right": "CH"},
                          {"station": 80.0, "left": "CH", "right": "CH"}],
        },
    }), encoding="utf-8")

    def pt(sta, side, h, cover=0.10):
        z = grade(sta) + h
        u = u_wall(sta, z) - cover                      # shot on the bar end, just in front of the wall
        return N0 + sta, E0 + (-u if side == "L" else u), z

    old, new, drains = [], [], []
    for side, letter, named_by in (("L", "W", "start"), ("R", "E", "end")):
        for bay in range(20, 60, 5) if side == "L" else range(25, 65, 5):
            a = bay if named_by == "start" else bay - 5
            k = 0
            for h in (7.0, 5.0, 3.0, 1.0):                 # top row first
                for sta in (a + 4.0, a + 2.0, a + 0.0 + 0.001):   # north to south
                    if side == "L" and 40.0 <= sta < 46.0:
                        continue                          # no dowels here: coverage gap
                    k += 1
                    name = f"{letter} {bay} D{k}"
                    if name == "W 25 D4":
                        continue                          # missing number
                    s = sta
                    if letter == "E" and bay == 40 and sta < a + 0.01:
                        s = 34.6                          # this column sits in the bay before: wrong-bay name
                    code = "DOWEL"
                    if name == "W 30 D2":
                        code = "DOWEL BENT"
                    if name == "W 20 D1":
                        code = ""                         # blank code: kind from the name
                    if name == "E 30 D5":
                        code = "DOWEL\\"                 # stray backslash
                    if name == "E 50 D1":
                        name = "W 65 D1"                  # wrong wall letter
                    n, e, z = pt(s, side, h)
                    (old if bay < 40 else new).append([name, n, e, z, code])
    # re-shot: W 30 D1 shot again in the later file, 0.15 m away
    n, e, z = pt(34.0, "L", 7.0)
    new.append(["W 30 D1", n + 0.10, e - 0.05, z + 0.10, "DOWEL"])
    count = {}
    for h in (6.0, 3.0):                                  # drains on a true 3 m x 3 m grid, numbered per bay
        for sta in (38.5, 35.5, 32.5, 29.5, 26.5, 23.5, 20.5):
            bay = int((sta - 20.0) // 5.0) * 5 + 20
            count[bay] = k = count.get(bay, 0) + 1
            n, e, z = pt(sta, "L", h)
            drains.append([f"W {bay} DR{k}", n, e, z, "DRIAN" if (bay, k) == (25, 2) else "DRAIN"])

    for fname, rows in (("251101 dowel asb.csv", old), ("251202 dowel asb.csv", new), ("251202 drain asb.csv", drains)):
        with open(d / fname, "w", newline="") as fh:
            w = csv.writer(fh)
            for r in rows:
                w.writerow([r[0], f"{r[1]:.3f}", f"{r[2]:.3f}", f"{r[3]:.3f}", r[4]])
    with open(d / "record.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Completion record"])
        w.writerow(["Dowel ID", "Pad", "Stick-out (mm)"])
        for k in range(1, 13):
            if k in (11, 12):
                continue                                 # two dowels left off the record
            w.writerow([f"W30 D{k}", "Y", "150"])
        w.writerow(["W30 D13", "NR", "140"])             # on the record, never shot
    return {
        "name": "TEST rock support", "title": "Test Channel - Rock Support As-builts",
        "alignment": "CHANNEL.rxl", "alignment_label": "CHANNEL CL",
        "csv": ["*dowel asb.csv", "*drain asb.csv"],
        "code_aliases": {"DRIAN": "DRAIN"},
        "side_letters": {"L": "W", "R": "E"},
        "bay": {"length": 5.0, "named_by": {"L": "start", "R": "end"}, "tolerance": 0.25},
        "record": {"csv": "record.csv", "name_column": "Dowel ID", "kind": "Dowel"},
        "offset_sides": ["West", "East"],
        "signature": {"checked_by": "", "date": "today"}, "logo": None, "project": "TEST",
    }


def _run(tmp_path):
    cfg = make_site(tmp_path)
    (tmp_path / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
    return rocksupport.run(str(tmp_path / "cfg.json"), str(tmp_path / "out"))


def test_names_codes_and_duplicates(tmp_path):
    sm, paths, res = _run(tmp_path)
    by = {p["name"]: p for p in res["points"]}
    # re-shot: the later shot is kept, the earlier one listed as removed
    assert [r["name"] for r in res["removed"]] == ["W 30 D1"]
    assert by["W 30 D1"]["source"] == "251202 dowel asb.csv"
    assert abs(res["removed"][0]["dist"] - math.sqrt(0.1 ** 2 + 0.05 ** 2 + 0.1 ** 2)) < 2e-3
    # codes cleaned, kinds from code or name
    assert by["E 30 D5"]["code"] == "DOWEL"
    assert by["W 25 DR2"]["code"] == "DRAIN" and by["W 25 DR2"]["kind"] == "Drain"
    assert by["W 20 D1"]["kind"] == "Dowel" and by["W 20 D1"]["status"] == "OK"
    assert by["W 30 D2"]["highlight"]
    # wall side from the offset, station on the alignment
    assert by["W 20 D1"]["side"] == "L" and abs(by["W 20 D1"]["sta"] - 24.0) < 1e-3
    assert by["E 30 D1"]["side"] == "R"
    # flags: wrong letter, wrong bay (the whole column), nothing else
    flagged = sorted(p["name"] for p in res["points"] if p["status"] == "CHECK")
    assert flagged == sorted(["E 40 D3", "E 40 D6", "E 40 D9", "E 40 D12", "W 65 D1"])
    assert "on the East wall" in by["W 65 D1"]["flags"][0]
    # missing numbers
    bay = {(b["letter"], b["bay"], b["kind"]): b for b in res["bays"]}
    assert bay[("W", 25, "Dowel")]["missing"] == [4]
    assert len(bay[("W", 20, "Dowel")]["rows"]) == 4
    assert sm["kept"] == len(res["points"]) and sm["removed"] == 1


def test_spacing_and_coverage(tmp_path):
    sm, paths, res = _run(tmp_path)
    st = {(s["side"], s["kind"]): s for s in res["stats"]}
    w = st[("L", "Dowel")]
    # 2 m along the row in plan (the wall batter adds nothing along a straight wall)
    assert abs(w["along"][0] - 2.0) < 0.01
    # 2 m of elevation up a 1H:8V wall = 2 * sqrt(65) / 8 along the face
    assert abs(w["up"][0] - 2.0 * math.sqrt(65) / 8) < 0.01
    assert abs(st[("L", "Drain")]["along"][0] - 3.0) < 0.01
    # the left wall has a ~6 m stretch with no dowels: only that stretch is shaded
    cov = res["coverage"][("L", 0)]
    gap_sta = cov["S"][cov["gap"].any(axis=0)]
    assert gap_sta.min() > 38.5 and gap_sta.max() < 47.5
    assert w["gap_area"] > 10.0
    assert res["coverage"][("R", 0)]["gap_area"] == 0.0
    # drains are not checked for coverage
    assert ("L", 1) not in res["coverage"]


def test_record_compare(tmp_path):
    sm, paths, res = _run(tmp_path)
    rc = res["record"]
    assert rc["records"] == 11
    assert [m["name"] for m in rc["not_shot"]] == ["W30 D13"]
    assert sorted(p["name"] for p in rc["not_on_record"]) == ["W 30 D11", "W 30 D12"]


def test_outputs_and_cli(tmp_path):
    cfg = make_site(tmp_path)
    (tmp_path / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
    rc = cli.main(["rocksupport", str(tmp_path / "cfg.json"), "--out", str(tmp_path / "o")])
    assert rc in (0, None)
    out = tmp_path / "o"
    doc = pymupdf.open(out / "TEST rock support.pdf")
    # summary + 2 sheets per wall (40 m windows over 20-60 / 20-60) + record page
    assert doc.page_count >= 4
    assert round(doc[0].rect.width) == 17 * 72 and round(doc[0].rect.height) == 11 * 72
    assert "No hole near" in doc[0].get_text() or "NO HOLE NEAR" in doc[0].get_text()
    wb = load_workbook(out / "TEST rock support.xlsx")
    assert {"Master", "By wall", "By bay", "To check", "Re-shots removed", "Record"} <= set(wb.sheetnames)
    rows = list(csv.reader(open(out / "TEST rock support master.csv")))
    assert all(len(r) == 5 for r in rows)
    names = [r[0] for r in rows]
    assert names.count("W 30 D1") == 1
