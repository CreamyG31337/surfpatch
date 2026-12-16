"""Synthetic tests for surfpatch.conformance (point & 3D string conformance, DXF callouts, PDF/XLSX/CLI)."""
import json

import ezdxf
import numpy as np
import pytest

from surfpatch.conformance import check_point_conformance, check_string_conformance, run_conformance
from surfpatch.linework import Line, write_lines_dxf, write_pnezd


def test_point_conformance_match_modes_and_asymmetric_tol():
    des = [
        {"id": "B1", "n": 1000.0, "e": 2000.0, "z": 100.0, "code": "BOLT"},
        {"id": "B2", "n": 1005.0, "e": 2000.0, "z": 100.0, "code": "BOLT"},
        {"id": "B3", "n": 1010.0, "e": 2000.0, "z": 100.0, "code": "BOLT"},
    ]
    ab = [
        # B1: +4 mm N, +3 mm E (dH=5 mm <= 10), +10 mm Z (within +13/-6) -> PASS
        {"id": "B1_ASB", "n": 1000.004, "e": 2000.003, "z": 100.010, "code": "BOLT"},
        # B2: 0 mm H, -8 mm Z (fails -6 mm lower tolerance!) -> FAIL V_LOW
        {"id": "B2_AB", "n": 1005.000, "e": 2000.000, "z": 99.992, "code": "BOLT"},
        # B3: +15 mm E (fails 10 mm H tol) -> FAIL H_TOL
        {"id": "B3", "n": 1010.000, "e": 2000.015, "z": 100.000, "code": "BOLT"},
        # Unmatched far shot
        {"id": "X9", "n": 1050.000, "e": 2050.000, "z": 100.000, "code": "BOLT"},
    ]

    # id-closest matches B1_ASB->B1, B2_AB->B2, B3->B3
    res = check_point_conformance(ab, des, match_mode="id-closest", tol_h=0.010, tol_up=0.013, tol_down=0.006)
    assert res["matched"] == 3
    assert res["unmatched_count"] == 1
    assert res["pass_count"] == 1
    assert res["fail_count"] == 2
    by_id = {r["ab_id"]: r for r in res["rows"]}
    assert by_id["B1_ASB"]["status"] == "PASS"
    assert by_id["B1_ASB"]["dh_mm"] == pytest.approx(5.0, abs=0.1)
    assert by_id["B2_AB"]["reason"] == "V_LOW"
    assert by_id["B3"]["reason"] == "H_TOL"

    # id-exact only matches B3
    res_ex = check_point_conformance(ab, des, match_mode="id-exact", tol_h=0.020, tol_v=0.010)
    assert res_ex["matched"] == 1
    assert res_ex["pass_count"] == 1


def test_string_conformance_and_v_offset():
    # Straight design string heading North from (1000, 2000, 100.0) to (1020, 2000, 100.2) (+1% grade)
    des_line = Line(name="CURB_CL", pts=np.array([[1000.0, 2000.0, 100.0], [1020.0, 2000.0, 100.2]]), layer="DESIGN")
    # Comparing top-of-curb shots (+0.15 m above flowline) with v_offset=+0.15
    ab = [
        # Sta 5 m, offset +0.008 m (right), Z = 100.05 + 0.15 + 0.003 = 100.203 -> PASS
        {"id": "C1", "n": 1005.0, "e": 2000.008, "z": 100.203, "code": "TOC"},
        # Sta 15 m, offset -0.025 m (left, exceeds tol_left 0.015) -> FAIL H_LEFT
        {"id": "C2", "n": 1015.0, "e": 1999.975, "z": 100.300, "code": "TOC"},
    ]
    res = check_string_conformance(ab, [des_line], tol_left=0.015, tol_right=0.015, tol_v=0.010, v_offset=0.15)
    assert res["matched"] == 2
    assert res["pass_count"] == 1
    assert res["fail_count"] == 1
    by_id = {r["ab_id"]: r for r in res["rows"]}
    assert by_id["C1"]["station"] == pytest.approx(5.0, abs=1e-4)
    assert by_id["C1"]["offset"] == pytest.approx(0.008, abs=1e-4)
    assert by_id["C1"]["dz_mm"] == pytest.approx(3.0, abs=0.1)
    assert by_id["C2"]["reason"] == "H_LEFT"


def test_run_conformance_end_to_end_points_and_string_cli(tmp_path):
    # Points mode end-to-end
    des_csv = tmp_path / "design.csv"
    ab_csv = tmp_path / "asbuilt.csv"
    write_pnezd(str(des_csv), [
        ("A1", 1000.0, 2000.0, 100.0, "ANCHOR"),
        ("A2", 1005.0, 2000.0, 100.0, "ANCHOR"),
        ("A3", 1005.0, 2005.0, 100.0, "ANCHOR"),
        ("A4", 1000.0, 2005.0, 100.0, "ANCHOR"),
    ])
    write_pnezd(str(ab_csv), [
        ("A1_AB", 1000.003, 2000.002, 100.002, "ANCHOR"),
        ("A2_AB", 1005.004, 1999.998, 99.997, "ANCHOR"),
        ("A3_AB", 1005.018, 2005.005, 100.001, "ANCHOR"),  # FAIL H
        ("A4_AB", 1000.001, 2005.000, 99.988, "ANCHOR"),  # FAIL V
    ])

    out_dir = tmp_path / "out_pts"
    res, paths = run_conformance(str(ab_csv), str(des_csv), str(out_dir), match_mode="id-closest", tol_h=0.010, tol_v=0.006, name="anchors")
    for k in ("pdf", "xlsx", "dxf", "json"):
        assert paths[k]
    assert res["pass_count"] == 2
    assert res["fail_count"] == 2

    # Check DXF visualization layers
    doc = ezdxf.readfile(paths["dxf"])
    layers = {e.dxf.layer for e in doc.modelspace()}
    assert {"CONF_DESIGN", "CONF_PASS", "CONF_FAIL", "CONF_VECTORS", "CONF_CALLOUTS"}.issubset(layers)
    data = json.loads(open(paths["json"], encoding="utf-8").read())
    assert data["fail_count"] == 2

    # String mode via CLI (auto-detected from DXF design line)
    des_dxf = tmp_path / "curb.dxf"
    write_lines_dxf(str(des_dxf), [Line(name="WALL_TOP", pts=np.array([[1000.0, 2000.0, 100.0], [1010.0, 2000.0, 100.0]]), layer="WALL")])
    from surfpatch.cli import main
    cli_out = tmp_path / "out_str"
    main([
        "conformance", str(ab_csv), str(des_dxf),
        "--search-h", "1.0", "--tol-h", "0.015", "--tol-v", "0.010",
        "--no-fail-exit", "--out", str(cli_out), "--name", "wall_chk",
    ])
    assert (cli_out / "wall_chk_conformance.pdf").exists()
