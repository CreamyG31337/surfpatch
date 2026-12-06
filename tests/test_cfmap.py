"""cfmap and the CloudCompare wrapper on a made-up straight channel at site-scale coordinates."""
import csv
import json

import numpy as np
import pytest

from surfpatch import cc, cfmap

N0, E0, Z0 = 5541000.0, 314900.0, 200.0
HALF, SLOPE, TOP = 5.0, 8.0, 235.0           # invert half width, wall V:H, wall top


def rxl_text():
    v = TOP - Z0
    seg = lambda code, h, dv: (f"<DistanceAndVerticalDistance><Code>{code}</Code><HorizontalDistance>{h}"
                               f"</HorizontalDistance><VerticalDistance>{dv}</VerticalDistance>"
                               f"</DistanceAndVerticalDistance>")
    tpl = f"<TemplateRecord><Name>T</Name>{seg('INVERT', HALF, 0)}{seg('WALL', v / SLOPE, v)}</TemplateRecord>"
    side = "<Type>UserDefined</Type><Name>T</Name>"
    apply = "".join(f"<ApplyTemplates><Station>{s}</Station><LeftSide>{side}</LeftSide>"
                    f"<RightSide>{side}</RightSide></ApplyTemplates>" for s in (0, 100))
    vp = "".join(f"<VerticalPoint><KeyinMethod>VPI</KeyinMethod><IntersectionPoint><Station>{s}</Station>"
                 f"<Elevation>{Z0}</Elevation></IntersectionPoint></VerticalPoint>" for s in (0, 100))
    return (f'<?xml version="1.0"?><TrimbleRoad version="6.4"><Name>TEST</Name>'
            f'<HorizontalAlignment><StartStation>0</StartStation><Straight><StartStation>0</StartStation>'
            f'<StartAzimuth>0</StartAzimuth><StartCoordinate><North>{N0}</North><East>{E0}</East></StartCoordinate>'
            f'<Length>100</Length><EndCoordinate><North>{N0 + 100}</North><East>{E0}</East></EndCoordinate>'
            f'</Straight></HorizontalAlignment><VerticalAlignment>{vp}</VerticalAlignment>{tpl}'
            f'<TemplatePositioning>{apply}</TemplatePositioning></TrimbleRoad>')


def wall_point(sta, z, side, delta):
    """(E, N, Z) of a point `delta` m off the design wall, + toward the centreline."""
    sgn = -1 if side == "L" else 1
    off = sgn * (HALF + (z - Z0) / SLOPE)
    t = np.array([sgn / SLOPE, 1.0]); t /= np.linalg.norm(t)        # up the wall in (offset, z)
    n = np.array([t[1], -t[0]])
    if np.sign(n[0]) == sgn:                                          # point it at the centreline
        n = -n
    o, zz = np.array([off, z]) + delta * n
    return E0 + o, N0 + sta, zz


@pytest.fixture
def site(tmp_path):
    rxl = tmp_path / "test.rxl"
    rxl.write_text(rxl_text())
    rng = np.random.default_rng(1)
    rows, truth = [], {}
    k = 1
    for sta in np.arange(20, 41, 1.5):
        for z in np.arange(205, 216, 1.0):
            for side in "LR":
                dlt = round(float(rng.uniform(-0.4, 0.6)), 3)
                e, n, zz = wall_point(sta, z, side, dlt)
                rows.append((k, n, e, zz, "SCAN"))
                truth[str(k)] = dlt
                k += 1
    rows.append((k, N0 + 30, E0, Z0, "FLOOR"))                         # on the invert: dropped
    rows.append((k + 1, N0 + 30, E0 + 2.0, 210.0, "FAR"))              # 4+ m off the wall: dropped
    scan = tmp_path / "261113-TEST.csv"
    with open(scan, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    cfg = {"alignment": str(rxl), "wall_names": {"L": "WEST", "R": "EAST"},
           "grid": {"major_el": [212], "minor_el": [208]}, "sheet": {"project": "TEST"}}
    return cfg, scan, truth


def read_dist(path):
    return {r["P"]: r for r in csv.DictReader(open(path))}


def test_read_tcf_drops_saved_min_max_and_duplicates(tmp_path):
    vals = [(-0.71, (255, 0, 0)), (-0.3, (255, 165, 0)), (-0.1, (255, 255, 0)), (-0.1, (255, 255, 0)),
            (0.1, (0, 172, 0)), (0.3, (0, 0, 255)), (0.71, (128, 0, 128))]
    body = "".join(f"<value><elevation>{e}</elevation><Red>{r}</Red><Green>{g}</Green><Blue>{b}</Blue></value>"
                   for e, (r, g, b) in vals)
    p = tmp_path / "c.tcf"
    p.write_text(f"<ColorMapping><version>3</version><smooth>false</smooth><elevations>{body}</elevations></ColorMapping>")
    breaks, colours = cfmap.read_tcf(p)
    assert breaks == [-0.3, -0.1, 0.1, 0.3]
    assert len(colours) == 5 and colours[0] == (1, 0, 0) and colours[-1] == (0, 0, 1)   # purple top unused
    breaks, colours = cfmap.read_tcf(p, keep_top=True)                                   # TBC's purple kept
    assert breaks == [-0.3, -0.1, 0.1, 0.3, 0.71] and colours[-1] == (128 / 255, 0, 128 / 255)


def test_section_engine(site, tmp_path):
    cfg, scan, truth = site
    cfg = dict(cfg, engine="section")
    r = cfmap.run(cfg, [scan], tmp_path / "out", build_sheet=False)
    assert r["engine"] == "section" and [w["wall"] for w in r["walls"]] == ["WEST", "EAST"]
    d = read_dist(tmp_path / "out" / "261113-TEST distances.csv")
    got = {k: float(v["dist"]) for k, v in d.items() if v["used"] == "1"}
    assert set(got) == set(truth)                                       # floor and far points dropped
    assert max(abs(got[k] - truth[k]) for k in truth) < 2e-3
    job = json.loads((tmp_path / "out" / "261113-TEST C-F MAP - sheet.json").read_text())
    assert job["pages"][0]["wall_name"] == "WEST (LEFT) WALL" and job["drawing_no"] == "261113-CF"
    bar = job["pages"][0]["legend"][0]
    assert bar["kind"] == "colorbar" and len(bar["breaks"]) == len(bar["bands"]) - 1
    assert any("DAYLIGHT" in e.get("label", "") for e in job["pages"][0]["legend"])     # both C and F present
    assert (tmp_path / "out" / "261113-TEST C-F MAP - views.pdf").stat().st_size > 1000


def test_label_grid(site, tmp_path):
    cfg, scan, _ = site
    r = cfmap.run(dict(cfg, engine="section", label_grid=0.6), [scan], tmp_path / "g", build_sheet=False)
    job = json.loads((tmp_path / "g" / "261113-TEST C-F MAP - sheet.json").read_text())
    assert any("0.6 m GRID NODE" in e.get("label", "") for e in job["pages"][0]["legend"])


def test_fade_overlap(site, tmp_path):
    cfg, scan, _ = site
    # Single-sheet wall: no overlap strips -> no matchline legend entry
    cfmap.run(dict(cfg, engine="section", sheet_length=40), [scan], tmp_path / "single", build_sheet=False)
    job1 = json.loads((tmp_path / "single" / "261113-TEST C-F MAP - sheet.json").read_text())
    assert not any("MATCHLINE" in e.get("label", "") for e in job1["pages"][0]["legend"])
    # Multi-sheet wall (20 m of scan split at 10 m): both sheets have overlap -> matchline legend entry
    cfmap.run(dict(cfg, engine="section", sheet_length=10), [scan], tmp_path / "multi", build_sheet=False)
    job2 = json.loads((tmp_path / "multi" / "261113-TEST C-F MAP - sheet.json").read_text())
    assert len(job2["pages"]) == 4
    assert all(any("MATCHLINE" in e.get("label", "") for e in p["legend"]) for p in job2["pages"])
    # Opt-out via fade_overlap=False
    cfmap.run(dict(cfg, engine="section", sheet_length=10, fade_overlap=False), [scan], tmp_path / "off",
              build_sheet=False)
    job3 = json.loads((tmp_path / "off" / "261113-TEST C-F MAP - sheet.json").read_text())
    assert all(not any("MATCHLINE" in e.get("label", "") for e in p["legend"]) for p in job3["pages"])


def test_dividers(site, tmp_path):
    cfg, scan, _ = site
    # Side-filtered divider with station string + out-of-range divider
    divs = [
        {"station": "0+030", "before": "NEW SCAN", "after": "PRIOR SCAN", "side": "L"},
        {"station": 80.0, "before": "A", "after": "B"},
    ]
    cfmap.run(dict(cfg, engine="section", sheet_length=40, dividers=divs), [scan], tmp_path / "d1", build_sheet=False)
    job1 = json.loads((tmp_path / "d1" / "261113-TEST C-F MAP - sheet.json").read_text())
    west_leg = [e.get("label", "") for e in job1["pages"][0]["legend"]]
    east_leg = [e.get("label", "") for e in job1["pages"][1]["legend"]]
    assert any("SCAN BOUNDARY (STA 0+030.00): NEW SCAN / PRIOR SCAN" == l for l in west_leg)
    assert not any("0+080" in l for l in west_leg)
    assert not any("SCAN BOUNDARY" in l for l in east_leg)

    # Multi-sheet split: divider at 25.0 appears only on the 20..30 sheet for each wall, not 30..40
    divs2 = [{"station": 25.0, "left": "SCAN A", "right": "SCAN B"}]
    cfmap.run(dict(cfg, engine="section", sheet_length=10, dividers=divs2), [scan], tmp_path / "d2", build_sheet=False)
    job2 = json.loads((tmp_path / "d2" / "261113-TEST C-F MAP - sheet.json").read_text())
    has_div = [any("SCAN BOUNDARY" in e.get("label", "") for e in p["legend"]) for p in job2["pages"]]
    assert has_div == [True, False, True, False]


def test_regions(site, tmp_path):
    cfg, scan, _ = site
    box = lambda a, b: [[[a, 205], [b, 205], [b, 216], [a, 216]]]           # one polygon = [exterior, holes...]
    regs = [{"side": "L", "label": "261129", "polygons": [box(20, 30)]},
            {"side": "L", "label": "261203", "polygons": [box(30, 41)]},
            {"side": "L", "label": "FAR", "polygons": [box(80, 90)]}]
    cfmap.run(dict(cfg, engine="section", sheet_length=10, regions=regs, region_legend="SCAN AREAS"), [scan],
              tmp_path / "r", build_sheet=False)
    job = json.loads((tmp_path / "r" / "261113-TEST C-F MAP - sheet.json").read_text())
    has = [any(e.get("label") == "SCAN AREAS" for e in p["legend"]) for p in job["pages"]]
    assert has == [True, True, False, False]                  # west wall only, both sheets; region at 80 m unused

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    leg = cfmap._draw_regions(ax, dict(regions=regs), "L", 20, 30)
    assert [t.get_text() for t in ax.texts] == ["261129"]     # 261203 only touches the window edge
    # shared edge at x=30 is merged once -> 3 non-overlapping segments (left U, right U, shared seam)
    assert len(leg) == 1 and len(ax.lines) == 3
    plt.close(fig)


def test_above_top_hatched_not_mapped(site, tmp_path):
    cfg, scan, _ = site
    rows = list(csv.reader(open(scan)))
    for k, sta in enumerate((24.0, 25.0, 26.0)):                       # 1-3 m above the 235 wall top, left wall
        e, n, z = wall_point(sta, TOP + 1 + k, "L", 0.0)
        rows.append((f"UP{k}", n, e, z, "SCAN"))
    up = tmp_path / "261114-UP.csv"
    with open(up, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    r0 = cfmap.run(dict(cfg, engine="section"), [up], tmp_path / "off", build_sheet=False)
    assert r0["above_top"] == 0                                         # default: off, everything mapped
    r = cfmap.run(dict(cfg, engine="section", above_top_margin=0.2), [up], tmp_path / "on", build_sheet=False)
    assert r["above_top"] == 3 and r["used"] == r0["used"] - 3
    d = read_dist(tmp_path / "on" / "261114-UP distances.csv")
    assert all(d[f"UP{k}"]["used"] == "0" and d[f"UP{k}"]["note"] == "ABOVE DESIGN WALL TOP" for k in range(3))
    job = json.loads((tmp_path / "on" / "261114-UP C-F MAP - sheet.json").read_text())
    assert [any(e.get("kind") == "hatch" for e in p["legend"]) for p in job["pages"]] == [True, False]

    class D:                                                            # flat wall top at 235
        wall_line = staticmethod(lambda x, side: (0, 200, 0, TOP))
    (xs, top, upz), = cfmap.above_top_areas(D, "L", np.array([24.0, 25.0, 26.0]), np.array([236.0, 237.0, 238.0]),
                                             3.0)
    assert xs[0] == 23.75 and xs[-1] == 26.25 and np.all(top == TOP) and upz.max() == 238.0
    assert len(cfmap.above_top_areas(D, "L", np.array([10.0, 20.0]), np.array([236.0, 236.0]), 3.0)) == 2


def test_windows_split_long_walls_on_round_stations():
    s = np.linspace(-63.4, 110.2, 500)
    w = cfmap.windows(s, 40, 10)
    assert w[0] == (-63.4, -30.0) and w[1] == (-30.0, 10.0) and w[-1][1] == 110.2
    assert all(b - a <= 40 + 1e-9 for a, b in w[:-1])
    assert cfmap.windows(np.array([80.6, 91.7]), 40, 10) == [(80.6, 91.7)]
    # a short tail is merged into the previous window
    assert cfmap.windows(np.linspace(0, 82, 50), 40, 10) == [(0.0, 40.0), (40.0, 82.0)]


def test_mesh_faces_point_up_into_the_channel(site):
    cfg, _, _ = site
    V, F = cfmap.Design(cfmap.load_config(cfg)).mesh()
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(B - A, C - A)
    assert (n[:, 2] > 0).all()
    cen = (A + B + C) / 3                                  # horizontal part points at the CL (E0)
    assert (np.sign(n[:, 0]) == np.sign(E0 - cen[:, 0])).all()


def test_thin_and_label_mask():
    s = np.array([0.01, 0.02, 0.5, 1.2]); z = np.array([0.01, 0.03, 0.02, 0.0]); d = np.array([1., 3., 5., 7.])
    ts, tz, td = cfmap.thin(s, z, d, 1.0)
    assert sorted(td) == [3.0, 7.0]
    m = cfmap.label_mask(s, z, 1.0)
    assert m.sum() == 2 and m[2] and m[3]                                # nearest to each cell centre


needs_cc = pytest.mark.skipif(cc.find_exe() is None, reason="CloudCompare not installed")


@needs_cc
def test_cc_c2m_signed_plane(tmp_path):
    # vertical plane x = 314900 facing +x, at UTM scale
    V = np.array([[E0, N0, 0], [E0, N0 + 10, 0], [E0, N0, 10], [E0, N0 + 10, 10]], float)
    F = np.array([[0, 1, 2], [1, 3, 2]])                                 # normal +x
    P = np.array([[E0 + 0.25, N0 + 2, 3], [E0 - 0.4, N0 + 5, 5], [E0 + 1.234, N0 + 8, 7]])
    d = cc.c2m(P, V, F)
    assert np.allclose(d, [0.25, -0.4, 1.234], atol=1e-3)


@needs_cc
def test_cloudcompare_engine_matches_truth(site, tmp_path):
    cfg, scan, truth = site
    r = cfmap.run(dict(cfg, engine="cloudcompare"), [scan], tmp_path / "out", build_sheet=False)
    assert r["engine"] == "cloudcompare" and r["check_max_diff"] < 2e-3
    d = read_dist(tmp_path / "out" / "261113-TEST distances.csv")
    assert max(abs(float(d[k]["dist"]) - truth[k]) for k in truth) < 2e-3


def test_zones_split_windows_and_apply_own_bands(site, tmp_path):
    cfg, scan, _ = site
    zero_bands = {
        "breaks": [-0.3, -0.1, 0.0, 0.1, 0.2, 0.3],
        "colors": ["#990000", "#ff0000", "#ff6600", "#ffffff", "#00ac00", "#1c8dff", "#0000ff"],
    }
    zones = [{"name": "STRUCTURE", "start": "0+025", "end": 35.0, "bands": zero_bands,
              "proud": 0.0, "note": "STRUCTURE ZONE: 0 UNDERBREAK ALLOWED."}]
    r = cfmap.run(dict(cfg, engine="section", sheet_length=40, zones=zones), [scan], tmp_path / "z", build_sheet=False)
    # 3 sheets per wall: 20..25 (default), 25..35 (STRUCTURE), 35..40 (default)
    assert len(r["walls"]) == 6
    assert [w["zone"] for w in r["walls"]] == [None, "STRUCTURE", None, None, "STRUCTURE", None]
    job = json.loads((tmp_path / "z" / "261113-TEST C-F MAP - sheet.json").read_text())
    # Middle page (STRUCTURE) uses 0.000 break and carries the zone note & title tag
    p_out, p_str = job["pages"][0], job["pages"][1]
    assert "0.000" in p_str["legend"][0]["breaks"]
    assert "0.000" not in p_out["legend"][0]["breaks"]
    assert "STRUCTURE" in p_str["title"] and "STRUCTURE" not in p_out["title"]
    assert any("0 UNDERBREAK" in n for n in p_str.get("notes", []))
    assert "notes" not in p_out

    # Overlapping zones on the same side must fail fast
    with pytest.raises(ValueError, match="overlapping"):
        cfmap.load_config(dict(cfg, zones=[{"name": "A", "start": 10, "end": 30},
                                           {"name": "B", "start": 25, "end": 40}]))

    # noise_buffer > 0 shifts the 0.0 break to -noise_buffer, raises proud=0 to noise_buffer, and adds a sheet note
    z_buf = [{"name": "STRUCTURE", "start": 25.0, "end": 35.0, "bands": zero_bands,
              "proud": 0.0, "noise_buffer": 0.03}]
    loaded = cfmap.load_config(dict(cfg, zones=z_buf))
    assert loaded["zones"][0]["proud"] == 0.03
    assert cfmap.resolve_bands(loaded, loaded["zones"][0])[0] == [-0.3, -0.1, -0.03, 0.1, 0.2, 0.3]
    cfmap.run(dict(cfg, engine="section", sheet_length=40, zones=z_buf), [scan], tmp_path / "zb", build_sheet=False)
    job_b = json.loads((tmp_path / "zb" / "261113-TEST C-F MAP - sheet.json").read_text())
    p_str_b = job_b["pages"][1]
    assert "0.030 C" in p_str_b["legend"][0]["breaks"] and "0.000" not in p_str_b["legend"][0]["breaks"]
    assert any("SCAN NOISE BUFFER: 0.030 m (30 mm)" in n for n in p_str_b.get("notes", []))
    # noise_buffer >= next cut break or negative must fail fast
    with pytest.raises(ValueError):
        cfmap.load_config(dict(cfg, zones=[{"name": "BAD", "start": 25, "end": 35, "bands": zero_bands, "noise_buffer": 0.15}]))
    with pytest.raises(ValueError):
        cfmap.load_config(dict(cfg, zones=[{"name": "NEG", "start": 25, "end": 35, "noise_buffer": -0.01}]))
