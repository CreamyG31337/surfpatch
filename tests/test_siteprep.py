"""Synthetic tests for surfpatch.siteprep (explode, relayer, dedupe, clip, elevate contours/spots, drape, QA, CLI)."""
import json

import ezdxf
import numpy as np
import pytest

from rxlkit.landxml import Surface, write_surfaces
from surfpatch.linework import read_lines
from surfpatch.siteprep import (
    audit_elevations,
    clip_to_boundary,
    dedupe_lines,
    elevate_contours_from_labels,
    explode_and_read_dxf,
    extract_spot_points,
    relayer_and_filter,
    run_siteprep,
)


def _make_messy_dxf(path):
    """Build a synthetic messy DXF with a block, empty layer, duplicate line, 0-Z contour + label, spot text, and spike."""
    doc = ezdxf.new("R2013", setup=True)
    doc.layers.add("EMPTY_JUNK")
    doc.layers.add("C-TOPO-MAJ")
    doc.layers.add("C-SPOT-TXT")
    doc.layers.add("C-UTIL-WTR")
    doc.layers.add("TITLEBLOCK")

    msp = doc.modelspace()

    # Block with a 3D line inside (in CAD X=East, Y=North, Z=Elev)
    blk = doc.blocks.new("UTIL_BLK")
    blk.add_line((2000.0, 1000.0, 100.0), (2020.0, 1000.0, 100.0), dxfattribs={"layer": "C-UTIL-WTR"})
    msp.add_blockref("UTIL_BLK", (0.0, 0.0))

    # Duplicate of the exact same line (reversed)
    msp.add_line((2020.0, 1000.0, 100.0), (2000.0, 1000.0, 100.0), dxfattribs={"layer": "C-UTIL-WTR"})

    # 0-Z contour polyline + nearby TEXT elevation label "105.50"
    msp.add_lwpolyline([(2000.0, 1010.0), (2015.0, 1010.0), (2030.0, 1010.0)],
                       dxfattribs={"layer": "C-TOPO-MAJ", "elevation": 0.0})
    msp.add_text("105.50", dxfattribs={"layer": "C-TOPO-MAJ", "insert": (2015.0, 1010.4, 0.0)})

    # Spot elevation MTEXT
    msp.add_mtext(r"{\fArial;EL 106.25}", dxfattribs={"layer": "C-SPOT-TXT", "insert": (2010.0, 1015.0, 0.0)})

    # Line with an elevation spike (+20 m at middle vertex)
    msp.add_polyline3d([(2000.0, 1020.0, 102.0), (2010.0, 1020.0, 122.0), (2020.0, 1020.0, 102.0)],
                       dxfattribs={"layer": "C-UTIL-WTR"})

    # Unwanted titleblock line
    msp.add_line((1950.0, 950.0, 0.0), (2100.0, 950.0, 0.0), dxfattribs={"layer": "TITLEBLOCK"})

    doc.saveas(str(path))
    return path


def _make_boundary_dxf(path, e0=1998.0, e1=2025.0, n0=998.0, n1=1025.0):
    doc = ezdxf.new("R2013", setup=True)
    msp = doc.modelspace()
    msp.add_lwpolyline([(e0, n0), (e1, n0), (e1, n1), (e0, n1)], close=True, dxfattribs={"layer": "BOUNDARY"})
    doc.saveas(str(path))
    return path


def test_explode_relayer_dedupe_elevate_and_spots(tmp_path):
    src = _make_messy_dxf(tmp_path / "messy.dxf")
    raw = explode_and_read_dxf(str(src))
    assert raw["blocks_exploded"] == 1
    assert raw["empty_layers_dropped"] >= 1
    assert len(raw["lines"]) == 5  # block line + dup + contour + spike line + titleblock
    assert len(raw["labels"]) == 2  # 105.50 and EL 106.25

    lines, pts, finfo = relayer_and_filter(
        raw["lines"], raw["points"],
        drop_layers=[r"^TITLEBLOCK$"],
        layer_map={r"^C-TOPO.*": "OG_CONTOURS", r"^C-UTIL.*": "UTILITIES"},
    )
    assert finfo["entities_filtered_out"] == 1
    assert finfo["entities_relayered"] == 4

    lines, dups = dedupe_lines(lines, tol=0.005)
    assert dups == 1
    assert len(lines) == 3

    lines, einfo = elevate_contours_from_labels(lines, raw["labels"], label_tol=1.5, contour_layers=[r"CONTOURS"])
    assert einfo["contours_elevated"] == 1
    cont = next(ln for ln in lines if ln.layer == "OG_CONTOURS")
    assert np.allclose(cont.pts[:, 2], 105.50)

    spots = extract_spot_points(raw["labels"], spot_layers=[r"SPOT"])
    assert len(spots) == 1
    assert spots[0][3] == pytest.approx(106.25)

    qa = audit_elevations(lines, spike_dz=5.0)
    assert qa["z_zero_count"] == 0
    assert qa["spike_count"] == 1
    assert qa["spike_flags"][0]["z"] == pytest.approx(122.0)


def test_run_siteprep_end_to_end_with_clip_and_cli(tmp_path):
    src = _make_messy_dxf(tmp_path / "messy.dxf")
    bnd = _make_boundary_dxf(tmp_path / "clip.dxf")

    out_dir = tmp_path / "out"
    sm, paths = run_siteprep(
        str(src),
        str(out_dir),
        boundary_path=str(bnd),
        drop_layers=[r"^TITLEBLOCK$"],
        layer_map={r"^C-TOPO.*": "OG_CONTOURS", r"^C-UTIL.*": "UTILITIES"},
        elevate_contours=True,
        contour_layers=[r"CONTOURS"],
        spot_points=True,
        spot_layers=[r"SPOT"],
        spike_dz=5.0,
        name="prep_test",
    )

    for k in ("dxf", "spots_csv", "pdf", "json"):
        assert (tmp_path / "out" / f"prep_test_{'clean.dxf' if k == 'dxf' else 'spots.csv' if k == 'spots_csv' else 'siteprep.' + k}").exists()
        assert paths[k]

    # Contour ran E 2000..2030 and boundary clips at E 2025 -> max east in clean DXF must be <= 2025.001
    clean_lines = read_lines(paths["dxf"])
    max_e = max(float(np.max(ln.pts[:, 1])) for ln in clean_lines)
    assert max_e == pytest.approx(2025.0, abs=1e-3)

    assert sm["stats"]["blocks_exploded"] == 1
    assert sm["stats"]["duplicates_removed"] == 1
    assert sm["stats"]["contours_elevated"] == 1
    assert sm["stats"]["spots_created"] == 1
    assert sm["qa"]["spike_count"] == 1

    # Also test depth-of-cover draping mode via CLI
    gnd_path = tmp_path / "og.xml"
    P = np.array([[990., 1990., 110.], [990., 2050., 110.], [1050., 2050., 110.], [1050., 1990., 110.]])
    F = np.array([[0, 1, 2], [0, 2, 3]])
    write_surfaces(str(gnd_path), [Surface("OG", P, F)], application="test")

    from surfpatch.cli import main
    cli_out = tmp_path / "cli_out"
    main([
        "siteprep", str(src),
        "--drop-layers", "^TITLEBLOCK$",
        "--map-layer", "^C-UTIL.*=PRESSURE_UTIL",
        "--drape-ground", str(gnd_path),
        "--drape-offset", "-1.2",
        "--out", str(cli_out),
        "--name", "draped_util",
    ])
    draped = read_lines(str(cli_out / "draped_util_clean.dxf"))
    assert len(draped) >= 1
    # Flat ground 110.0 - 1.2 m cover -> every draped vertex must sit at 108.8 m
    for ln in draped:
        assert np.allclose(ln.pts[:, 2], 108.8, atol=1e-4)
    data = json.loads(open(cli_out / "draped_util_siteprep.json", encoding="utf-8").read())
    assert data["qa"]["z_zero_count"] == 0
