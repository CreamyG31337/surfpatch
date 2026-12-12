"""Synthetic end-to-end test for surfpatch multilift (11x17 stacked multi-lift volume report)."""
import json

import numpy as np
import pytest

from rxlkit.builder import build_rxl
from rxlkit.landxml import Surface, write_surfaces
from surfpatch import io, multilift, tinbuild
from surfpatch.cli import main


def _flat_surface(path, name, z, e0=2000.0, e1=2020.0, n0=1000.0, n1=1020.0):
    pts = np.array([
        [n0, e0, z], [n0, e1, z], [n1, e1, z], [n1, e0, z],
        [0.5 * (n0 + n1), 0.5 * (e0 + e1), z],
    ], float)
    P, F = tinbuild.tin_from_points(pts)
    write_surfaces(str(path), [Surface(name, P, F, "synthetic")], application="surfpatch")


def test_multilift_exact_volumes_pad_exclusion_and_pdf(tmp_path):
    # 20 x 20 m area = 400 m2; exclude central 4 x 4 m pad = 16 m2 -> 384 m2 net area
    base_xml = tmp_path / "base.xml"
    l1_xml = tmp_path / "lift1.xml"
    l2_xml = tmp_path / "lift2.xml"
    _flat_surface(base_xml, "BASE", 100.0)
    _flat_surface(l1_xml, "LIFT1", 100.5)   # +0.5 m -> 192.0 m3
    _flat_surface(l2_xml, "LIFT2", 101.25)  # +0.75 m -> 288.0 m3 (total 480.0 m3)

    pad_dxf = tmp_path / "pad.dxf"
    io.write_dxf_polylines(str(pad_dxf), [[(2008, 1008), (2012, 1008), (2012, 1012), (2008, 1012)]], closed=True)

    rxl_path = tmp_path / "ref.rxl"
    rxl_path.write_text(build_rxl({
        "name": "REF",
        "horizontal": {"start_station": 0.0, "pis": [{"north": 1000.0, "east": 2010.0}, {"north": 1020.0, "east": 2010.0}]},
        "vertical": {"vpis": [{"station": 0.0, "elevation": 100.0}, {"station": 20.0, "elevation": 100.0}]},
        "templates": {"records": {}, "positions": []},
    }), encoding="utf-8")

    cfg = {
        "title": "Synthetic Multi-Lift Test",
        "company": "Test Survey",
        "project": "Synthetic Site",
        "crs": "Local Grid",
        "alignment": str(rxl_path),
        "base": str(base_xml),
        "exclude": str(pad_dxf),
        "sections": [
            {"label": "A-A", "station": 5.0, "half_width": 10.0},
            {"label": "B-B", "station": 15.0, "half_width": 10.0},
        ],
        "longitudinal": {"label": "CL", "offset": 0.0, "s0": 0.0, "s1": 20.0},
        "lifts": [
            {"name": "Lift 1", "date": "2026-01-01", "surface": str(l1_xml)},
            {"name": "Lift 2", "date": "2026-01-02", "surface": str(l2_xml)},
        ],
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    out_dir = tmp_path / "out"

    # Run via API and verify exact prism volumes
    res = multilift.run(cfg_path, out_dir, name="test_ml")
    assert res["lifts"][0]["fill"] == pytest.approx(192.0, abs=0.05)
    assert res["lifts"][1]["fill"] == pytest.approx(288.0, abs=0.05)
    assert res["total_fill"] == pytest.approx(480.0, abs=0.05)
    assert res["pages"] == 4  # Summary + Plan + 1 Transverse page (2 sections) + 1 Longitudinal page
    assert (out_dir / "test_ml.pdf").stat().st_size > 5000
    assert (out_dir / "test_ml_schedule.csv").exists()

    # Verify CLI runs cleanly too
    main(["multilift", str(cfg_path), "--out", str(tmp_path / "cli_out"), "--name", "cli_ml"])
    assert (tmp_path / "cli_out" / "cli_ml.pdf").exists()
