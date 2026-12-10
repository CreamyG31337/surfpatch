"""Tests for surfpatch.stocheck on a synthetic local-grid trench (N 1000 / E 2000)."""
import csv
import json

import numpy as np
import pymupdf
import pytest
from openpyxl import load_workbook

from rxlkit.builder import build_rxl
from rxlkit.roadxml import Corridor
from surfpatch import cli, stocheck

N0, E0 = 1000.0, 2000.0
BELOW = -0.720                    # design = profile - 0.720


def _corridor(tmp_path):
    rxl = tmp_path / "TRENCH CL.rxl"
    rxl.write_text(build_rxl({
        "name": "TRENCH",
        "horizontal": {"pis": [{"north": N0, "east": E0}, {"north": N0 + 30.0, "east": E0},
                               {"north": N0 + 30.0, "east": E0 + 25.0}]},
        "vertical": {"vpis": [{"station": 0.0, "elevation": 100.0}, {"station": 55.0, "elevation": 100.55}]},
    }), encoding="utf-8")
    return rxl


def _shots(tmp_path, rxl):
    """(id, sta, off, dz vs design, code) -> PNEZD file; returns the expectation table."""
    aln = Corridor.load(str(rxl)).alignment
    spec = [
        ("T-001", 2.0, -0.4, +0.020, "BOB"),
        ("T-002", 6.0, +0.4, -0.010, "BOB"),
        ("T-003", 12.0, 0.0, +0.004, "SE"),
        ("T-004", 18.0, -0.4, +0.120, "BOB"),      # near limit, pass
        ("T-005", 24.0, +0.4, -0.180, "BOB"),      # low, fail
        ("T-006", 40.0, 0.0, +0.030, "SE"),        # past the bend
        ("T-007", 46.0, -0.4, +1.600, "TOB"),      # code not checked
        ("T-008", 48.0, +0.4, +0.400, "BOB"),      # above exclude_above
        ("T-009", 50.0, 0.0, +0.010, "BOB"),       # excluded by id
        ("T-010", 30.0, 0.0, +0.010, "BOB"),       # placed beyond the start below
    ]
    rows = []
    for pid, sta, off, dz, code in spec:
        n, e = aln.point(sta, off)
        if pid == "T-010":
            n, e = N0 - 3.0, E0 + 0.2              # 3 m before the start
            z = 100.0 + BELOW + dz
        else:
            z = 100.0 + 0.01 * sta + BELOW + dz
        rows.append([pid, f"{n:.4f}", f"{e:.4f}", f"{z:.4f}", code])
    path = tmp_path / "26-101 TRENCH.csv"
    with open(path, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    return path


def _cfg(tmp_path):
    rxl = _corridor(tmp_path)
    _shots(tmp_path, rxl)
    cfg = {
        "name": "TRENCH check",
        "title": "Trench Bottom - Station, Offset & dEl Check",
        "subtitle": "Synthetic test",
        "alignment": "TRENCH CL.rxl",
        "csv": ["*.csv"],
        "design": {"profile_offset": BELOW, "label": "Design = profile - 0.720 m"},
        "tolerance": {"plus": 0.150, "minus": 0.150, "label": "+/-150 mm"},
        "codes": ["BOB", "SE"],
        "code_labels": {"BOB": "Trench Bottom", "SE": "CL Spot"},
        "exclude_ids": {"T-009": "Pull-box corner"},
        "exclude_above": 0.150,
        "marks": [{"station": 30.0, "label": "BEND"}],
        "notes": ["Synthetic tolerance note."],
        "signature": {"checked_by": "XYZ", "date": "today"},
        "logo": None, "project": "Test project",
    }
    p = tmp_path / "stocheck.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


def test_compute_stations_design_and_filters(tmp_path):
    res = stocheck.compute(stocheck.load_config(_cfg(tmp_path)))
    inc = {r["id"]: r for r in res["included"]}
    exc = {r["id"]: r["reason"] for r in res["excluded"]}
    assert sorted(inc) == ["T-001", "T-002", "T-003", "T-004", "T-005", "T-006"]
    for pid, sta, off, dz in (("T-001", 2.0, -0.4, 0.020), ("T-005", 24.0, 0.4, -0.180), ("T-006", 40.0, 0.0, 0.030)):
        assert inc[pid]["sta"] == pytest.approx(sta, abs=1e-3)
        assert inc[pid]["off"] == pytest.approx(off, abs=1e-3)
        assert inc[pid]["dz"] == pytest.approx(dz, abs=1e-3)
    assert inc["T-004"]["status"] == "PASS" and inc["T-004"]["colour"] == stocheck.NEAR_C
    assert inc["T-005"]["status"] == "FAIL (-180 mm)" and inc["T-005"]["colour"] == stocheck.LOW_C
    assert inc["T-003"]["label"] == "CL Spot"
    assert exc["T-007"].startswith("Code TOB")
    assert exc["T-008"].startswith("More than 150 mm above")
    assert exc["T-009"] == "Pull-box corner"
    assert exc["T-010"].startswith("Beyond alignment start")
    assert [r["id"] for r in res["included"]] == sorted(inc, key=lambda i: inc[i]["sta"])
    sm = stocheck.summary(res)
    assert (sm["checked"], sm["passed"], sm["low"], sm["high"]) == (6, 5, 1, 0)


def test_asymmetric_tolerance_and_number():
    assert stocheck.tolerance({"tolerance": 0.025}) == (0.025, 0.025, "+/-25 mm")
    minus, plus, label = stocheck.tolerance({"tolerance": {"plus": 0.0, "minus": 0.05}})
    assert (minus, plus, label) == (0.05, 0.0, "+0 / -50 mm")
    assert stocheck.status_text(0.001, 0.05, 0.0) == "FAIL (+1 mm)"
    assert stocheck.status_text(-0.05, 0.05, 0.0) == "PASS"


def test_short_ids():
    assert stocheck.short_ids(["26-101-TR-002", "26-101-TR-013"]) == ["002", "013"]
    assert stocheck.short_ids(["A1", "A2"]) == ["A1", "A2"]       # no separator: keep whole ids
    assert stocheck.short_ids(["X-1", "Y-1"]) == ["X-1", "Y-1"]


def test_surface_design(tmp_path):
    """design.surface: flat TIN at 99.0, offset -0.1 -> design 98.9 everywhere on it."""
    from rxlkit.landxml import Surface, write_surfaces
    P = np.array([[N0 - 5, E0 - 5, 99.0], [N0 - 5, E0 + 5, 99.0], [N0 + 35, E0 + 5, 99.0], [N0 + 35, E0 - 5, 99.0]])
    write_surfaces(str(tmp_path / "flat.xml"), [Surface("FLAT", P, np.array([[0, 1, 2], [0, 2, 3]]))])
    p = _cfg(tmp_path)
    cfg = stocheck.load_config(p)
    cfg["design"] = {"surface": "flat.xml", "offset": -0.1}
    cfg["exclude_above"] = None
    res = stocheck.compute(cfg)
    inc = {r["id"]: r for r in res["included"]}
    assert inc["T-001"]["des"] == pytest.approx(98.9)
    exc = {r["id"]: r["reason"] for r in res["excluded"]}
    assert exc["T-006"].startswith("No design elevation")     # past the bend, off the TIN


def test_cli_end_to_end(tmp_path, capsys):
    p = _cfg(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:                      # T-005 fails -> exit 2
        cli.main(["stocheck", str(p), "--out", str(out)])
    assert e.value.code == 2
    text = capsys.readouterr().out
    assert "6 shots checked, 4 excluded" in text and "5/6 PASS (0 high, 1 low)" in text

    with pymupdf.open(out / "TRENCH check.pdf") as doc:
        assert len(doc) == 1
        assert doc[0].rect.width == pytest.approx(17 * 72) and doc[0].rect.height == pytest.approx(11 * 72)
        words = doc[0].get_text()
        for s in ("Trench Bottom - Station, Offset & dEl Check", "T-005", "FAIL (-180 mm)", "Checked by:", "XYZ",
                  "Page 1 of 1", "Synthetic tolerance note."):
            assert s in words, s

    wb = load_workbook(out / "TRENCH check.xlsx")
    assert wb.sheetnames == ["Checked shots", "Excluded shots"]
    ws = wb["Excluded shots"]
    reasons = [c.value for c in ws[ws.max_row]]               # last data row
    assert any(isinstance(v, str) and v for v in reasons)

    rows = list(csv.reader(open(out / "TRENCH check Points.csv")))
    assert [r[0] for r in rows] == ["T-001", "T-002", "T-003", "T-004", "T-005", "T-006"]
    assert rows[2][4] == "SE"                                  # original code kept for TBC


def test_long_table_paginates(tmp_path):
    rxl = _corridor(tmp_path)
    aln = Corridor.load(str(rxl)).alignment
    rows = []
    for i in range(90):
        sta = 0.5 + i * 0.6
        n, e = aln.point(sta, 0.3 * (-1) ** i)
        rows.append([f"P-{i:03d}", f"{n:.4f}", f"{e:.4f}", f"{100 + 0.01 * sta - 0.72 + 0.01 * np.sin(i):.4f}", "BOB"])
    with open(tmp_path / "many.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    cfg = {"_base": str(tmp_path), "alignment": "TRENCH CL.rxl", "csv": "many.csv",
           "design": {"profile_offset": -0.72}, "tolerance": 0.05, "signature": False, "logo": None}
    sm, paths = stocheck.run(cfg, tmp_path / "out")
    assert sm["checked"] == 90 and sm["passed"] == 90
    with pymupdf.open(paths["pdf"]) as doc:
        assert len(doc) == 2
        assert "P-089" in doc[1].get_text()


def _landxml(tmp_path, profile_end=55.0):
    """The same L-shaped centreline as a LandXML alignment, with a ground profile, a decoy and the design one."""
    z_end = 100.0 + 0.01 * profile_end
    xml = tmp_path / "TRENCH CL.xml"
    xml.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<LandXML xmlns="http://www.landxml.org/schema/LandXML-1.2" version="1.2">
  <Alignments>
    <Alignment name="TRENCH" staStart="0.0">
      <CoordGeom>
        <Line length="30.0"><Start>{N0} {E0}</Start><End>{N0 + 30} {E0}</End></Line>
        <Line length="25.0"><Start>{N0 + 30} {E0}</Start><End>{N0 + 30} {E0 + 25}</End></Line>
      </CoordGeom>
      <Profile>
        <ProfSurf name="EG"><PntList2D>0 105 55 106</PntList2D></ProfSurf>
        <ProfAlign name="TOP OF SLAB"><PVI>0 101.0</PVI><PVI>55 101.55</PVI></ProfAlign>
        <ProfAlign name="CL FG"><PVI>0 100.0</PVI><PVI>{profile_end} {z_end}</PVI></ProfAlign>
      </Profile>
    </Alignment>
  </Alignments>
</LandXML>
""", encoding="utf-8")
    return xml


def test_landxml_alignment_and_profile(tmp_path):
    import rxlkit.landxml
    if not hasattr(rxlkit.landxml, "read_profiles"):
        pytest.skip("rxlkit without LandXML profiles")
    cfg = stocheck.load_config(_cfg(tmp_path))
    ref = {r["id"]: r for r in stocheck.compute(cfg)["included"]}
    _landxml(tmp_path)
    cfg["alignment"] = "TRENCH CL.xml"
    cfg["profile_name"] = "CL FG"
    res = stocheck.compute(cfg)
    inc = {r["id"]: r for r in res["included"]}
    assert sorted(inc) == sorted(ref)
    for pid in ref:
        for k in ("sta", "off", "dz"):
            assert inc[pid][k] == pytest.approx(ref[pid][k], abs=1e-6)
    # without profile_name the first design profile is used (here 1 m higher)
    del cfg["profile_name"]
    first = {r["id"]: r for r in stocheck.compute(cfg)["included"]}
    assert first["T-001"]["dz"] == pytest.approx(ref["T-001"]["dz"] - 1.0, abs=1e-6)
    cfg["profile_name"] = "NOPE"
    with pytest.raises(ValueError, match="NOPE"):
        stocheck.compute(cfg)
    # a profile that stops short: shots past its end are excluded as having no design, not crashed on
    _landxml(tmp_path, profile_end=35.0)
    cfg["profile_name"] = "CL FG"
    res = stocheck.compute(cfg)
    exc = {r["id"]: r["reason"] for r in res["excluded"]}
    assert "T-006" in exc and "T-006" not in {r["id"] for r in res["included"]}
    assert "T-001" in {r["id"] for r in res["included"]}
