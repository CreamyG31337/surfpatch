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

    assert res["footprint_area"] == pytest.approx(384.0, abs=0.05)

    # Verify CLI runs cleanly too
    main(["multilift", str(cfg_path), "--out", str(tmp_path / "cli_out"), "--name", "cli_ml"])
    assert (tmp_path / "cli_out" / "cli_ml.pdf").exists()


def _box(e0, n0, e1, n1):
    return [(e0, n0), (e1, n0), (e1, n1), (e0, n1)]


def test_multilift_boundaries_events_design_and_long_list(tmp_path):
    """Lift 1 = south half, Lift 2 = west half (both minus a 4 x 4 m pad), a concrete event left out of totals."""
    base_xml, l1_xml, l2_xml, conc_xml = (tmp_path / f"{n}.xml" for n in ("base", "l1", "l2", "conc"))
    _flat_surface(base_xml, "BASE", 100.0)
    _flat_surface(l1_xml, "L1", 100.5)
    _flat_surface(l2_xml, "L2", 101.25)
    _flat_surface(conc_xml, "CONC", 100.3, e0=2014.0, e1=2018.0, n0=1002.0, n1=1006.0)
    dxf = {}
    for name, ring in {"pad": _box(2008, 1008, 2012, 1012), "south": _box(2000, 1000, 2020, 1010),
                       "west": _box(2000, 1000, 2010, 1020), "conc": _box(2014, 1002, 2018, 1006)}.items():
        dxf[name] = tmp_path / f"{name}.dxf"
        io.write_dxf_polylines(str(dxf[name]), [ring], closed=True)
    rxl_path = tmp_path / "ref.rxl"
    rxl_path.write_text(build_rxl({
        "name": "REF",
        "horizontal": {"start_station": 0.0, "pis": [{"north": 1000.0, "east": 2010.0}, {"north": 1020.0, "east": 2010.0}]},
        "vertical": {"vpis": [{"station": 0.0, "elevation": 100.0}, {"station": 20.0, "elevation": 100.0}]},
        "templates": {"records": {}, "positions": []},
    }), encoding="utf-8")
    cfg = {
        "title": "Synthetic events test", "company": "Test Survey", "project": "Synthetic Site", "crs": "Local Grid",
        "alignment": str(rxl_path), "base": str(base_xml), "exclude": str(dxf["pad"]),
        "sections": [{"label": "A", "station": 5.0}, {"label": "B", "station": 15.0}],
        "longitudinal": [{"label": "W", "offset": -5.0, "s0": 0.0, "s1": 20.0},
                         {"label": "CL", "offset": 0.0, "s0": 0.0, "s1": 20.0},
                         {"label": "E", "offset": 5.0, "s0": 0.0, "s1": 20.0}],
        "design": [{"label": "Duct bank", "polygon": _box(2004, 1000, 2006, 1020), "bottom": 99.5, "top": 100.0}],
        "lifts": [
            {"name": "L1", "surface": str(l1_xml), "boundary": str(dxf["south"])},
            {"name": "L2", "surface": str(l2_xml), "bottom": str(l1_xml), "boundary": str(dxf["west"])},
            {"name": "Concrete", "surface": str(conc_xml), "bottom": str(base_xml), "boundary": str(dxf["conc"]),
             "count": False},
        ],
    }
    res = multilift.run(cfg, tmp_path / "out", name="ev")
    L1, L2, C = res["lifts"]
    assert L1["fill"] == pytest.approx(0.5 * 192.0, abs=0.05)    # south half 200 m2 - 8 m2 of pad
    assert L2["fill"] == pytest.approx(0.75 * 192.0, abs=0.05)   # west half 200 m2 - 8 m2 of pad
    assert C["fill"] == pytest.approx(0.3 * 16.0, abs=0.05) and not C["counted"]
    assert res["total_fill"] == pytest.approx(96.0 + 144.0, abs=0.05)  # the concrete is not in the total
    assert L2["cumul_fill"] == pytest.approx(240.0, abs=0.05) and C["cumul_fill"] == pytest.approx(240.0, abs=0.05)
    # footprint = union of the measured areas (south + west halves = 300, minus the 12 m2 of pad inside that union),
    # not the whole top TINs (384)
    assert res["footprint_area"] == pytest.approx(300 - 12, abs=0.05)
    assert res["pages"] == 2 + 1 + 2   # summary, plan, one page of 2 sections, two pages for 3 long profiles
    rows = (tmp_path / "out" / "ev_schedule.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].endswith("InTotals") and rows[3].endswith(",no")


def test_design_box_exact_ends():
    """The design box spans exactly where the section crosses the footprint, not to the nearest sample."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    x = np.linspace(-10.0, 10.0, 7)   # coarse: samples 3.33 m apart
    E, N = 2010.0 + x, np.full_like(x, 1005.0)
    design = [{"label": "DB", "bottom": 99.5, "top": 100.0, "color": "k",
               "polys": [multilift.Polygon(_box(2004.2, 1000, 2006.1, 1020))]}]
    multilift._draw_design_section(ax, design, x, E, N)
    (rect,) = ax.patches
    assert rect.get_x() == pytest.approx(-5.8) and rect.get_width() == pytest.approx(1.9)
    assert rect.get_y() == pytest.approx(99.5) and rect.get_height() == pytest.approx(0.5)
    plt.close(fig)


def test_stack_lifts_trench_dug_then_poured():
    """Gravel 100 -> 101, trench dug to 99.6 at the middle sample, concrete poured to 100.4 there."""
    base = np.array([100.0, 100.0, 100.0])
    gravel = np.array([101.0, 101.0, 101.0])
    conc = np.array([np.nan, 100.4, np.nan])
    floor = np.array([np.nan, 99.6, np.nan])
    (g_lo, g_hi), (c_lo, c_hi) = tinbuild.stack_lifts(base, [gravel, conc], z_bottoms=[None, floor])
    # the trench went through all the gravel and 0.4 m into the base: gravel gone in the middle, kept either side
    assert np.isnan(g_lo[1]) and np.isnan(g_hi[1])
    assert g_hi[0] == 101.0 and g_hi[2] == 101.0
    assert c_lo[1] == pytest.approx(99.6) and c_hi[1] == pytest.approx(100.4)
    # without bottoms the concrete stays hidden under the gravel (the old behaviour)
    (_, _), (c_lo0, _) = tinbuild.stack_lifts(base, [gravel, conc])
    assert np.all(np.isnan(c_lo0))
    # a shallow dig only trims the band top
    (g_lo, g_hi), _ = tinbuild.stack_lifts(base, [gravel, conc], z_bottoms=[None, np.array([np.nan, 100.7, np.nan])])
    assert g_lo[1] == 100.0 and g_hi[1] == pytest.approx(100.7)
