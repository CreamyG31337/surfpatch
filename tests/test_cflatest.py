"""cflatest on the made-up straight channel of test_cfmap: newest scan wins where scans overlap."""
import csv
import json
import os

import numpy as np

from surfpatch import cflatest
from test_cfchange import write_scan
from test_cfmap import rxl_text, wall_point


def test_newest_scan_wins(tmp_path):
    (tmp_path / "test.rxl").write_text(rxl_text())
    scans = tmp_path / "scans"
    scans.mkdir()
    grid = lambda s0, s1: [(s, z) for s in np.arange(s0, s1 + 0.01, 0.8) for z in np.arange(205, 213.1, 0.8)]
    write_scan(scans / "260101-wall scan.csv", [wall_point(s, z, "R", 0.4) for s, z in grid(20, 40)])
    write_scan(scans / "260105-wall scan.csv", [wall_point(s, z, "R", 0.1) for s, z in grid(30, 50)])
    write_scan(scans / "260103-dowel asb.csv", [wall_point(25, 210, "R", 0.0)] * 3)    # not a scan: pattern skips
    os.utime(scans / "260101-wall scan.csv", (1, 1))
    cfg = {"alignment": "test.rxl", "engine": "section", "wall_names": {"R": "EAST"},
           "history": {"folder": "scans", "pattern": "*scan*.csv"}, "latest": {"name": "walls latest"}}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    r = cflatest.run(tmp_path / "cfg.json", tmp_path / "out")

    assert [d for d, _ in r["scans"]] == ["260105", "260101"]
    use = {row[1]: row for row in r["table"]}
    assert use["260105"][3] == use["260105"][4]              # newest scan: every point used
    assert use["260101"][4] < use["260101"][3] * 0.6         # older scan: only the part the new one doesn't cover
    assert r["span"] == "260101-260105" and r["merged"].name == "walls latest 260101-260105.csv"
    rows = list(csv.DictReader(open(r["audit"])))
    used = [x for x in rows if x["status"] == "USED"]
    assert all(float(x["station"]) < 30 for x in used if x["scan_date"] == "260101")
    assert {x["governing_scan"] for x in rows if x["status"].startswith("NOT USED: NEWER")} == {"260105"}
    if r["sheet"]:
        import pymupdf
        with pymupdf.open(r["sheet"]) as doc:
            assert "SOURCE SCAN FILES" in doc[0].get_text() and len(doc) >= 2

    # a 2nd scan on the same day makes a new composite ("b"), it does not overwrite the first one
    write_scan(scans / "260105-wall scan 2.csv", [wall_point(s, z, "R", 0.1) for s, z in grid(44, 52)])
    r2 = cflatest.run(tmp_path / "cfg.json", tmp_path / "out")
    assert r2["span"] == "260101-260105b" and r["merged"].exists()


def test_cflatest_with_zone(tmp_path):
    (tmp_path / "test.rxl").write_text(rxl_text())
    scans = tmp_path / "scans"
    scans.mkdir()
    grid = [(s, z) for s in np.arange(20, 50.1, 0.8) for z in np.arange(205, 213.1, 0.8)]
    write_scan(scans / "260101-wall scan.csv", [wall_point(s, z, "R", 0.15) for s, z in grid])
    cfg = {
        "alignment": "test.rxl", "engine": "section", "wall_names": {"R": "EAST"},
        "history": {"folder": "scans", "pattern": "*scan*.csv"},
        "latest": {"name": "walls latest"},
        "zones": [{"name": "STRUCTURE", "start": 30.0, "end": 40.0, "proud": 0.0,
                   "bands": {"breaks": [-0.3, -0.1, 0.0, 0.1, 0.3],
                             "colors": ["#990000", "#ff0000", "#ff6600", "#ffffff", "#00ac00", "#0000ff"]}}],
    }
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    r = cflatest.run(tmp_path / "cfg.json", tmp_path / "out")
    assert [w["zone"] for w in r["walls"]] == [None, "STRUCTURE", None]
    if r["sheet"]:
        import pymupdf
        with pymupdf.open(r["sheet"]) as doc:
            assert len(doc) == 4 and "separate tolerance zone" in doc[0].get_text()
