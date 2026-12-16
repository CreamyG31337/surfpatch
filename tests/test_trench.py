"""Synthetic tests for surfpatch.trench (cover QA, hydraulic grade, depth-zone volumes, TIN, CLI)."""
import json
import math

import numpy as np
import pytest

from rxlkit.landxml import Surface, read_surfaces, write_surfaces
from rxlkit.tin import quality, quality_ok
from surfpatch.compare import Sampler
from surfpatch.linework import Line, write_lines_dxf
from surfpatch.pipes import Pipe
from surfpatch.trench import (
    TrenchTemplate,
    build_trench_tin,
    check_pipe_cover_grade,
    compute_trench_takeoff,
    run_trench,
)


def _flat_ground(z=105.0, n0=990.0, n1=1060.0, e0=1990.0, e1=2060.0):
    """Simple flat TIN covering N 990..1060, E 1990..2060 at elevation z."""
    P = np.array([
        [n0, e0, z],
        [n0, e1, z],
        [n1, e1, z],
        [n1, e0, z],
    ], dtype=float)
    F = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    return Surface("GROUND", P, F)


def _sloped_ground(n0=990.0, n1=1060.0, e0=1990.0, e1=2060.0, z_south=102.0, z_north=106.0):
    """Planar ground rising linearly with North from z_south to z_north."""
    P = np.array([
        [n0, e0, z_south],
        [n0, e1, z_south],
        [n1, e1, z_north],
        [n1, e0, z_north],
    ], dtype=float)
    F = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    return Surface("SLOPED_GROUND", P, F)


def test_cover_and_grade_pass_and_fail():
    gnd = _flat_ground(z=102.0)
    sampler = Sampler(gnd.points, gnd.faces)

    # 20 m pipe: seg 1 falls -1.0% (101.0 -> 100.9), seg 2 rises +0.5% (100.9 -> 100.95)
    # OD = 0.20 m -> crown = center + 0.10. At start crown = 101.1 -> cover = 0.90 m (PASS >= 0.75)
    # At end crown = 101.05 -> cover = 0.95 m.
    pipe = Pipe("U1", np.array([
        [1000.0, 2000.0, 101.00],
        [1010.0, 2000.0, 100.90],
        [1020.0, 2000.0, 100.95],
    ]), diameter=0.20)

    # Flow='down', min_grade=0.2%: seg 1 (-1.0%) PASS, seg 2 (+0.5% adverse) FAIL
    res = check_pipe_cover_grade(pipe, sampler, min_cover=0.75, min_grade_pct=0.2, flow_direction="down", step=1.0)
    assert res["n_cover_fail"] == 0
    assert res["n_grade_fail"] == 1
    assert res["grade_fails"][0]["seg"] == 2
    assert res["grade_fails"][0]["reason"] == "ADVERSE"
    assert res["status"] == "FAIL"
    assert res["min_cover_m"] == pytest.approx(0.90, abs=1e-6)

    # Raise min_cover to 0.95 m -> stations near start (cover 0.90) must fail
    res2 = check_pipe_cover_grade(pipe, sampler, min_cover=0.95, min_grade_pct=0.1, flow_direction="either", step=1.0)
    assert res2["n_grade_fail"] == 0
    assert res2["n_cover_fail"] > 0
    assert res2["cover_fails"][0]["status"] == "FAIL_LOW"


def test_elevation_ref_crown_and_invert():
    gnd = _flat_ground(z=102.0)
    sampler = Sampler(gnd.points, gnd.faces)
    cl = np.array([[1000.0, 2000.0, 101.0], [1010.0, 2000.0, 101.0]])
    p = Pipe("DUCT1", cl, diameter=0.20)

    # When Z is crown (top of duct), cover = 102.0 - 101.0 = 1.00 m
    rc = check_pipe_cover_grade(p, sampler, min_cover=0.75, elevation_ref="crown", step=2.0)
    assert rc["min_cover_m"] == pytest.approx(1.00, abs=1e-6)

    # When Z is invert, crown = 101.20 -> cover = 0.80 m
    ri = check_pipe_cover_grade(p, sampler, min_cover=0.75, elevation_ref="invert", step=2.0)
    assert ri["min_cover_m"] == pytest.approx(0.80, abs=1e-6)


def test_trench_takeoff_exact_trapezoid_and_layers():
    # Flat ground Z = 102.0, flat pipe invert Z = 100.15, bedding = 0.15 -> trench bottom Z = 100.00 -> depth D = 2.00 m
    # W = 1.0 m, side_slope = 0.5 H:1V, length L = 10.0 m
    # Area = W*D + S*D^2 = 1.0*2.0 + 0.5*4.0 = 4.0 m2 -> Volume = 40.0 m3 (100% in 1.5 - 3 m bracket)
    gnd = _flat_ground(z=102.0)
    sampler = Sampler(gnd.points, gnd.faces)
    pipe = Pipe("GRAV1", np.array([[1000.0, 2000.0, 100.15], [1010.0, 2000.0, 100.15]]), diameter=0.20)
    tpl = TrenchTemplate(
        bottom_width=1.0,
        bedding_below_invert=0.15,
        side_slope=0.5,
        depth_zones=(1.5, 3.0),
        backfill_layers=(
            {"name": "Bedding", "thickness": 0.15},
            {"name": "Pipe Zone", "thickness": 0.45},
        ),
    )
    tk = compute_trench_takeoff(pipe, sampler, template=tpl, elevation_ref="invert", step=1.0)
    assert tk["excavation_m3"] == pytest.approx(40.0, abs=1e-6)
    expected_disp = math.pi * (0.10 ** 2) * 10.0
    assert tk["pipe_displacement_m3"] == pytest.approx(expected_disp, abs=1e-6)
    assert tk["net_backfill_m3"] == pytest.approx(40.0 - expected_disp, abs=1e-6)

    # Depth brackets: 100% in "1.5 - 3 m"
    zones = {z["zone"]: z["volume_m3"] for z in tk["depth_zones"]}
    assert zones["0 - 1.5 m"] == pytest.approx(0.0, abs=1e-6)
    assert zones["1.5 - 3 m"] == pytest.approx(40.0, abs=1e-6)
    assert zones[">= 3 m"] == pytest.approx(0.0, abs=1e-6)

    # Backfill layers must sum to total excavation
    bf_sum = sum(b["gross_volume_m3"] for b in tk["backfill_layers"])
    assert bf_sum == pytest.approx(40.0, abs=1e-6)
    # Bedding slice (0 to 0.15): (1.0*0.15 + 0.5*0.15^2) * 10 = 1.6125 m3
    bed = next(b for b in tk["backfill_layers"] if b["layer"] == "Bedding")
    assert bed["gross_volume_m3"] == pytest.approx(1.6125, abs=1e-6)

    # Build trench TIN and confirm it passes rxlkit.tin.quality_ok
    surf, bls = build_trench_tin(tk)
    q = quality(surf.points, surf.faces)
    assert quality_ok(q), f"trench TIN failed quality: {q}"
    assert len(bls) == 4


def test_run_trench_end_to_end_and_cli(tmp_path):
    gnd_path = tmp_path / "ground.xml"
    write_surfaces(str(gnd_path), [_sloped_ground()], application="test")

    dxf_path = tmp_path / "pipes.dxf"
    write_lines_dxf(str(dxf_path), [
        Line(name="DUCT_A", pts=np.array([[1000.0, 2005.0, 101.8], [1040.0, 2005.0, 101.4]]), layer="UTILITIES", closed=False),
        Line(name="DUCT_B", pts=np.array([[1000.0, 2010.0, 101.6], [1040.0, 2010.0, 101.2]]), layer="UTILITIES", closed=False),
    ])

    out_dir = tmp_path / "out"
    sm, paths = run_trench(
        str(dxf_path),
        str(gnd_path),
        str(out_dir),
        od=0.15,
        elevation_ref="center",
        min_cover=0.75,
        min_grade_pct=0.5,
        flow_direction="down",
        bottom_width=1.0,
        bedding=0.15,
        side_slope="0.5:1",
        depth_zones=(1.5, 3.0),
        step=2.0,
        name="synth_run",
    )

    for k in ("pdf", "xlsx", "xml", "dxf", "json"):
        assert (tmp_path / "out" / f"synth_run_trench.{k}").exists()
        assert paths[k].endswith(f"synth_run_trench.{k}")

    assert sm["n_pipes"] == 2
    assert sm["total_length_m"] == pytest.approx(80.0, abs=1e-4)
    assert sm["total_excavation_m3"] > 0
    assert sm["total_cover_fails"] > 0  # south end of DUCT_A has shallow cover (~0.70 m < 0.75 m)
    assert sm["total_grade_fails"] == 0  # both pipes fall at -1.0% >= 0.5%
    assert sm["status"] == "FAIL"
    assert len(sm["clearances"]) == 1
    assert sm["clearances"][0]["center_dist"] == pytest.approx(5.0, abs=1e-2)

    # Verify LandXML surfaces reload cleanly and pass quality_ok
    surfs = read_surfaces(paths["xml"])
    assert len(surfs) == 2
    for s in surfs:
        assert quality_ok(quality(s.points, s.faces))

    # Verify JSON is valid
    data = json.loads(open(paths["json"], encoding="utf-8").read())
    assert data["n_pipes"] == 2

    # Verify CLI invocation with --no-fail-exit
    from surfpatch.cli import main
    cli_out = tmp_path / "cli_out"
    main([
        "trench", str(dxf_path), str(gnd_path),
        "--od", "0.15", "--min-cover", "0.75", "--min-grade", "0.5", "--flow", "down",
        "--width", "1.0", "--bedding", "0.15", "--side-slope", "0.5:1",
        "--no-fail-exit", "--out", str(cli_out), "--name", "cli_test",
    ])
    assert (cli_out / "cli_test_trench.pdf").exists()
