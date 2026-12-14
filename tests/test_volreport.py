"""Tests for surfpatch.volreport, ortho_crop, deductions, and end-to-end 3-page PDF generation."""
import json

import numpy as np
import pymupdf
import pytest
from PIL import Image

from rxlkit.builder import build_rxl
from rxlkit.roadxml import Corridor
from surfpatch import cli, io, volreport


def _write_r12_3d_dxf(path, named_rings):
    """Write minimal R12 DXF with closed 3D polylines [(layer, (k, 3) n/e/z), ...]."""
    out = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009",
           "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
    for layer, pts in named_rings:
        out += ["0", "POLYLINE", "8", layer, "66", "1", "10", "0", "20", "0", "30", "0", "70", "9"]
        for n, e, z in pts:
            out += ["0", "VERTEX", "8", layer, "10", f"{e:.4f}", "20", f"{n:.4f}", "30", f"{z:.4f}", "70", "32"]
        out += ["0", "SEQEND", "8", layer]
    out += ["0", "ENDSEC", "0", "EOF"]
    path.write_text("\r\n".join(out) + "\r\n", encoding="ascii")


def _make_ortho(path, e0, n_top, w, h, px=0.1):
    """Create a small JPEG orthophoto + .jgw world file."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(40, 200, w, dtype=np.uint8)[None, :]
    arr[:, :, 1] = np.linspace(60, 180, h, dtype=np.uint8)[:, None]
    arr[:, :, 2] = 100
    Image.fromarray(arr).save(path, format="JPEG", quality=92)
    jgw = path.with_suffix(".jgw")
    jgw.write_text(f"{px}\n0.0\n0.0\n{-px}\n{e0 + px / 2}\n{n_top - px / 2}\n", encoding="ascii")


def test_ortho_crop_extent_half_pixel(tmp_path):
    # Ortho covering E: 1950..2050, N: 950..1050 at 0.5 m/px (200x200)
    jpg = tmp_path / "ortho.jpg"
    _make_ortho(jpg, e0=1950.0, n_top=1050.0, w=200, h=200, px=0.5)
    # Full-extent check: outer edges match world file +/- half-pixel exactly for both downsample=1 and 2
    img_full, ext_full = io.ortho_crop(jpg, (1950.0, 950.0, 2050.0, 1050.0), downsample=2)
    assert ext_full == pytest.approx((1950.0, 2050.0, 950.0, 1050.0), abs=1e-9)

    req = (1980.2, 980.3, 2020.4, 1020.7)
    for ds in (1, 2):
        cache = tmp_path / f"crop_{ds}.jpg"
        img, ext = io.ortho_crop(jpg, req, cache=cache, downsample=ds)
        eff_px = (ext[1] - ext[0]) / img.size[0]
        eff_py = (ext[3] - ext[2]) / img.size[1]
        assert eff_px == pytest.approx(0.5 * (200 / (200 // ds)), rel=1e-9)
        # Requested bbox lies inside cropped extent, padded by < 1 effective pixel on each edge
        assert 0.0 <= req[0] - ext[0] < eff_px + 1e-9
        assert 0.0 <= ext[1] - req[2] < eff_px + 1e-9
        assert 0.0 <= req[1] - ext[2] < eff_py + 1e-9
        assert 0.0 <= ext[3] - req[3] < eff_py + 1e-9
        # Second call hits the cache and returns identical extent
        img2, ext2 = io.ortho_crop(jpg, req, cache=cache, downsample=ds)
        assert ext2 == ext
        assert img2.size == img.size


def test_plan_grid_clipped_to_concave_boundary():
    # one big pair of triangles under an L-shaped boundary: nothing may be coloured in the L's notch, and a 0.5 m step
    # in the bottom must stay a step (not be smeared across the triangle)
    N0, E0 = 1000.0, 2000.0
    Pt = np.array([[N0, E0, 11.0], [N0, E0 + 10, 11.0], [N0 + 10, E0 + 10, 11.0], [N0 + 10, E0, 11.0]])
    Ft = np.array([[0, 1, 2], [0, 2, 3]])
    xs = [0, 4.99, 5.01, 10]
    Pb = np.array([[N0 + y, E0 + x, 10.0 if x < 5 else 10.5] for y in (0, 10) for x in xs])
    Fb = np.array([[i, i + 1, i + 5] for i in range(3)] + [[i, i + 5, i + 4] for i in range(3)])
    L = np.array([[E0 + 1, N0 + 1], [E0 + 9, N0 + 1], [E0 + 9, N0 + 4], [E0 + 4, N0 + 4], [E0 + 4, N0 + 9], [E0 + 1, N0 + 9]])
    g, (e0, n0, e1, n1) = volreport.plan_grid(Pb, Fb, Pt, Ft, L, cells=80)
    ny, nx = g.shape
    E, N = np.meshgrid(e0 + (np.arange(nx) + 0.5) * (e1 - e0) / nx, n0 + (np.arange(ny) + 0.5) * (n1 - n0) / ny)
    notch = (E > E0 + 4.2) & (N > N0 + 4.2)
    assert np.isnan(g[notch]).all()
    inside = (E > E0 + 1.2) & (E < E0 + 8.8) & (N > N0 + 1.2) & (N < N0 + 3.8)
    left, right = inside & (E < E0 + 4.8), inside & (E > E0 + 5.2)
    assert np.allclose(g[left], 1.0) and np.allclose(g[right], 0.5)


def test_deduction_slope_length_on_sloped_profile(tmp_path):
    N0, E0 = 1000.0, 2000.0
    rxl = tmp_path / "sloped.rxl"
    # 3-4-5 slope: 30 m rise over 40 m run -> slope length = 50 m
    rxl.write_text(build_rxl({
        "name": "SLOPED",
        "horizontal": {"pis": [{"north": N0, "east": E0}, {"north": N0 + 40.0, "east": E0}]},
        "vertical": {"vpis": [{"station": 0.0, "elevation": 100.0}, {"station": 40.0, "elevation": 130.0}]},
    }), encoding="utf-8")
    cor = Corridor.load(rxl)
    ded = {
        "label": "PIPE",
        "area_m2": 0.01,
        "count": 6,
        "stations": [0.0, 40.0],
        "format": "LESS PIPE ({count} x {area_m2} x {slope:.1f} m) = {volume:.2f} m3",
    }
    vol, slope, text = volreport.deduction_volume(ded, cor)
    assert slope == pytest.approx(50.0, rel=1e-9)
    assert vol == pytest.approx(3.0, rel=1e-9)
    assert text == "LESS PIPE (6 x 0.01 x 50.0 m) = 3.00 m3"


def test_base_profile_equal_to_bottom_does_not_cut_corners(tmp_path):
    """A base that equals the bottom except for sub-mm rounding must draw on the bottom, not bridge the V."""
    N0, E0 = 1000.0, 2000.0
    rxl = tmp_path / "straight.rxl"
    rxl.write_text(build_rxl({
        "name": "STRAIGHT",
        "horizontal": {"pis": [{"north": N0, "east": E0}, {"north": N0 + 10.0, "east": E0}]},
        "vertical": {"vpis": [{"station": 0.0, "elevation": 10.0}, {"station": 10.0, "elevation": 10.0}]},
    }), encoding="utf-8")
    cor = Corridor.load(rxl)

    def v_surface(dz_mid):
        # V across the line: z = 10 + |offset|, low point on the line; offset + is east (right, looking north)
        P, F = [], []
        for n in (N0, N0 + 10.0):
            for o in (-2.0, 0.0, 2.0):
                P.append((n, E0 + o, 10.0 + abs(o) + (dz_mid if o == 0.0 else 0.0)))
        F = [(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4)]
        return np.array(P), np.array(F)

    offs = np.linspace(-2.0, 2.0, 401)
    Pb, Fb = v_surface(0.0)
    zb = volreport._sample_section(volreport.compare.Sampler(Pb, Fb), 5.0, offs, cor)
    base = v_surface(0.0003)
    z = volreport.base_profile([{"report": "R"}], 5.0, offs, zb, cor, lambda name: base)
    assert np.nanmax(np.abs(z - zb)) < 0.001            # old behaviour bridged the V: 2 m too high at the low point
    # a base really above the bottom (> tol) is still dropped and bridged to the bottom's ends
    z2 = volreport.base_profile([{"report": "R"}], 5.0, offs, zb, cor, lambda name: v_surface(0.5))
    assert z2[200] == pytest.approx(zb[0], abs=1e-9)    # straight line between the two (equal) ends


def _build_synthetic_job(tmp_path, logo_value):
    N0, E0 = 1000.0, 2000.0
    rxl = tmp_path / "trench.rxl"
    rxl.write_text(build_rxl({
        "name": "SYNTH-TRENCH",
        "horizontal": {"pis": [{"north": N0, "east": E0}, {"north": N0 + 60.0, "east": E0}]},
        "vertical": {"vpis": [{"station": 0.0, "elevation": 100.5}, {"station": 60.0, "elevation": 103.5}]},
    }), encoding="utf-8")

    # Depression report: stations 10..30, flat bottom z=100, rim z=102 -> exact volume 164/3? Here 20m long:
    # Outer rim: N 1010..1030 (20 m), E 1998..2002 (4 m), z=102; inner: N 1011..1029 (18 m), E 1999..2001 (2 m), z=100
    # A_bot = 36, A_mid = 19*3 = 57, A_top = 80 -> V = (2/6)*(36 + 4*57 + 80) = 344 / 3 = 114.6666...
    rim = np.array([
        [N0 + 10.0, E0 - 2.0, 102.0],
        [N0 + 10.0, E0 + 2.0, 102.0],
        [N0 + 30.0, E0 + 2.0, 102.0],
        [N0 + 30.0, E0 - 2.0, 102.0],
    ])
    bot = np.array([
        [N0 + 11.0, E0 - 1.0, 100.0],
        [N0 + 11.0, E0 + 1.0, 100.0],
        [N0 + 29.0, E0 + 1.0, 100.0],
        [N0 + 29.0, E0 - 1.0, 100.0],
    ])
    top_pts = np.array([
        [N0 + 15.0, E0 - 1.0, 102.0],
        [N0 + 15.0, E0 + 0.0, 102.0],
        [N0 + 15.0, E0 + 1.0, 102.0],
        [N0 + 20.0, E0 - 1.0, 102.0],
        [N0 + 20.0, E0 + 0.0, 102.0],
        [N0 + 20.0, E0 + 1.0, 102.0],
        [N0 + 25.0, E0 - 1.0, 102.0],
        [N0 + 25.0, E0 + 0.0, 102.0],
        [N0 + 25.0, E0 + 1.0, 102.0],
    ])
    rep1_name = "26-299 TRENCH LIFT1"
    io.write_pnezd(tmp_path / f"{rep1_name}.csv", np.vstack([bot, rim]), code="DEPR")
    io.write_pnezd(tmp_path / f"{rep1_name} TOP.csv", top_pts, code="TOP")
    _write_r12_3d_dxf(tmp_path / f"{rep1_name} BOUNDARY.dxf",
                      [("299 DEPR TOP", rim), ("299 DEPR BOTTOM", bot)])

    # Field CSVs for source table and surf2surf report (lift 2 from z=102 to z=102.5)
    fdir = tmp_path / "field" / "10-OCT" / "CREW"
    fdir.mkdir(parents=True)
    io.write_pnezd(fdir / "26-290-AB-TRENCH.csv", bot, code="BOT")
    ns, es = np.meshgrid(np.linspace(N0 + 8.0, N0 + 32.0, 7), np.linspace(E0 - 2.5, E0 + 2.5, 5))
    l1_pts = np.c_[ns.ravel(), es.ravel(), np.full(ns.size, 102.0)]
    l2_pts = np.c_[ns.ravel(), es.ravel(), np.full(ns.size, 102.5)]
    io.write_pnezd(fdir / "26-299-AB-TRENCH.csv", l1_pts, code="LIFT1")
    io.write_pnezd(fdir / "26-301-AB-TRENCH.csv", l2_pts, code="LIFT2")

    # Small orthophoto covering alignment
    ortho_path = tmp_path / "site_ortho.jpg"
    _make_ortho(ortho_path, e0=E0 - 60.0, n_top=N0 + 120.0, w=240, h=360, px=0.5)

    job = {
        "alignment": "trench.rxl",
        "year": 2026,
        "out_dir": "out",
        "project": "9999 - SYNTHETIC TRENCH PROJECT",
        "title": "Volume Report",
        "subtitle": "9999 Test - Trench",
        "crs_note": "LOCAL GRID",
        "logo": logo_value,
        "base_label": "trench bottom",
        "ortho": {
            "image": "site_ortho.jpg",
            "cache": "ortho_cache.jpg",
            "date": "Oct 30 2026",
            "downsample": 1,
        },
        "field": {
            "glob": "field/*/CREW/{yy}-{doy:03d}-*{filter}*.csv",
            "filename_date": r"(?P<yy>\d\d)-(?P<doy>\d{3})-",
            "exclude": ["ORIG"],
            "filter": "TRENCH",
            "max_offset": 5.0,
        },
        "design": [
            {"from": 0, "to": 60, "shape": "box", "w": 0.8, "h": 0.5, "top": 0.0, "label": "encasement (design)"},
            {"from": 0, "to": 60, "shape": "circles", "d": 0.1, "x": [-0.2, 0.0, 0.2], "z": [-0.15, -0.35],
             "label": "ducts (design)"},
        ],
        "reports": [
            {
                "name": rep1_name,
                "kind": "depression",
                "bottom_csv": f"{rep1_name}.csv",
                "boundary_dxf": f"{rep1_name} BOUNDARY.dxf",
                "top_csv": f"{rep1_name} TOP.csv",
                "bottom_desc": "Trench bottom",
                "top_desc": "26-299 LIFT1",
                "sources": {"bottom": [[290, "BOT"]], "top": [[299, "LIFT1"]]},
                "base": "self",
                "deduction": {
                    "label": "DUCT VOL",
                    "area_m2": 0.01,
                    "count": 6,
                    "stations": [10.0, 30.0],
                },
            },
            {
                "name": "26-301 LIFT2",
                "kind": "surf2surf",
                "bottom_specs": [[299, "LIFT1"]],
                "top_specs": [[301, "LIFT2"]],
                "stations": [10.0, 30.0],
                "bottom_desc": "26-299 LIFT1",
                "top_desc": "26-301 LIFT2",
                "sources": {"bottom": [[299, "LIFT1"]], "top": [[301, "LIFT2"]]},
                "base": [{"report": rep1_name}],
            },
        ],
    }
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    return job_path


def test_end_to_end_pdf_without_logo(tmp_path):
    job_path = _build_synthetic_job(tmp_path, logo_value="${NONEXISTENT_VOLREPORT_LOGO}")
    out_dir = tmp_path / "pdfs"
    results = volreport.run(job_path, out_dir=out_dir)
    assert len(results) == 2

    # Report 1: exact depression volume 344 / 3 m3, area 80 m2
    r1 = results[0]
    assert r1["fill"] == pytest.approx(344.0 / 3.0, rel=1e-9)
    assert r1["area_compared"] == pytest.approx(80.0, rel=1e-9)
    # Deduction: 6 * 0.01 * hypot(20, 1.0)
    expected_ded = 6 * 0.01 * np.hypot(20.0, 1.0)
    assert r1["deduction"] == pytest.approx(expected_ded, rel=1e-9)
    assert r1["net"] == pytest.approx(r1["fill"] - expected_ded, rel=1e-9)

    # Report 2: surf2surf parallel planes 20 m x 5 m = 100 m2, dz = 0.5 -> 50 m3
    r2 = results[1]
    assert r2["area_compared"] == pytest.approx(100.0, rel=1e-9)
    assert r2["fill"] == pytest.approx(50.0, rel=1e-9)

    for res in results:
        doc = pymupdf.open(res["pdf"])
        try:
            assert len(doc) == 3
            p1_text = doc[0].get_text()
            assert "NET FILL =" in p1_text
            assert "9999 - SYNTHETIC TRENCH PROJECT" in p1_text
            assert "Generated " in p1_text
            assert "Page 1 of 3" in p1_text
            # 26-299 in top/bottom description converted to Oct 26
            assert "Oct 26 LIFT1" in p1_text
            assert "Page 2 of 3" in doc[1].get_text()
            assert "Page 3 of 3" in doc[2].get_text()
        finally:
            doc.close()


def test_end_to_end_with_svg_logo_and_cli(tmp_path, capsys):
    svg = tmp_path / "logo.svg"
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="150" height="30">'
                   '<rect width="150" height="30" fill="#123456"/></svg>', encoding="utf-8")
    job_path = _build_synthetic_job(tmp_path, logo_value="logo.svg")
    out_dir = tmp_path / "cli_out"
    cli.main(["volreport", str(job_path), "26-301 LIFT2", "--out", str(out_dir)])
    out_text = capsys.readouterr().out
    assert "26-301 LIFT2: fill 50.0" in out_text
    pdf_path = out_dir / "26-301 LIFT2 Volume Report.pdf"
    assert pdf_path.is_file()
    doc = pymupdf.open(str(pdf_path))
    try:
        assert len(doc) == 3
        # Vector logo was placed as a Form XObject on page 1
        assert len(doc[0].get_xobjects()) >= 1
    finally:
        doc.close()


def test_svg_logo_css_colours_kept(tmp_path):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="150" height="30"><defs><style>'
           '.a{fill:#00376a;}.b{fill:#fdbd00;}</style></defs>'
           '<rect class="a" width="100" height="30"/><rect class="b" x="100" width="50" height="30"/></svg>')
    assert 'style="fill:#00376a"' in volreport.svg_inline_css(svg)
    (tmp_path / "logo.svg").write_text(svg, encoding="utf-8")
    pdf = tmp_path / "p.pdf"
    doc = pymupdf.open(); doc.new_page(width=612, height=792); doc.save(str(pdf)); doc.close()
    volreport.add_header_footer(str(pdf), logo_path=str(tmp_path / "logo.svg"))
    pix = pymupdf.open(str(pdf))[0].get_pixmap(dpi=72, clip=pymupdf.Rect(612 - 186, 24, 612 - 36, 54))
    cols = {tuple(pix.pixel(x, pix.height // 2)) for x in range(0, pix.width, 5)}
    assert (0, 55, 106) in cols and (253, 189, 0) in cols      # navy and yellow, not black


def test_section_station_override(tmp_path):
    job = volreport.load_job(_build_synthetic_job(tmp_path, logo_value=""))
    auto = volreport.run(job, names=["26-301 LIFT2"], out_dir=tmp_path / "a")[0]["section_station"]
    rep = next(r for r in job["reports"] if r["name"] == "26-301 LIFT2")
    rep["section_station"] = 12.5
    res = volreport.run(job, names=["26-301 LIFT2"], out_dir=tmp_path / "b")[0]
    assert res["section_station"] == 12.5 != auto
    assert "Section A-A at 0+012.5" in pymupdf.open(res["pdf"])[2].get_text()

    rep["section_station"] = [12.5, 25.0]              # list: one section page each, A-A then B-B
    res = volreport.run(job, names=["26-301 LIFT2"], out_dir=tmp_path / "c")[0]
    assert res["section_stations"] == [12.5, 25.0] and res["section_station"] == 12.5
    doc = pymupdf.open(res["pdf"])
    assert len(doc) == 4
    assert "Section A-A at 0+012.5" in doc[2].get_text() and "Section B-B at 0+025.0" in doc[3].get_text()
    assert "Page 4 of 4" in doc[3].get_text()


def test_hide_zero_cut(tmp_path):
    job = volreport.load_job(_build_synthetic_job(tmp_path, logo_value=""))
    rep = next(r for r in job["reports"] if r["name"] == "26-301 LIFT2")
    res = volreport.run(job, names=["26-301 LIFT2"], out_dir=tmp_path / "a")[0]
    assert "\nCut\n" in "\n" + pymupdf.open(res["pdf"])[0].get_text()   # shown by default
    rep["hide_zero_cut"] = True
    res = volreport.run(job, names=["26-301 LIFT2"], out_dir=tmp_path / "b")[0]
    shown = "\nCut\n" in "\n" + pymupdf.open(res["pdf"])[0].get_text()
    assert shown == (round(res["cut"], 1) != 0.0)


def test_page_size_11x17(tmp_path):
    job = volreport.load_job(_build_synthetic_job(tmp_path, logo_value=""))
    job["page_size"] = "11x17"
    res = volreport.run(job, names=["26-301 LIFT2"], out_dir=tmp_path / "o")[0]
    doc = pymupdf.open(res["pdf"])
    assert all((round(p.rect.width), round(p.rect.height)) == (1224, 792) for p in doc)
    assert "NET FILL" in doc[0].get_text()
    job["page_size"] = "A0"
    with pytest.raises(ValueError, match="page_size"):
        volreport.run(job, names=["26-301 LIFT2"], out_dir=tmp_path / "p")


def test_existing_pdfs_kept_unless_overwrite(tmp_path):
    job_path = _build_synthetic_job(tmp_path, logo_value="")
    out_dir = tmp_path / "sent"
    volreport.run(job_path, names=["26-301 LIFT2"], out_dir=out_dir)
    pdf = out_dir / "26-301 LIFT2 Volume Report.pdf"
    before = pdf.read_bytes()
    with pytest.raises(FileExistsError, match="26-301 LIFT2"):
        volreport.run(job_path, out_dir=out_dir)        # checked before anything is built
    assert pdf.read_bytes() == before
    assert sorted(p.name for p in out_dir.iterdir()) == [pdf.name]
    pdf.write_bytes(b"old report")
    volreport.run(job_path, names=["26-301 LIFT2"], out_dir=out_dir, overwrite=True)
    assert pdf.read_bytes().startswith(b"%PDF")


def test_cut_mode_excavation_with_footprint(tmp_path, capsys):
    """Excavation report: original ground 102.0 over an excavated surface 101.0, 20 m x 5 m -> 100 m3 cut;
    a 2 m x 10 m design footprint inside it holds exactly 20 m3."""
    job = volreport.load_job(_build_synthetic_job(tmp_path, logo_value=""))
    N0, E0 = 1000.0, 2000.0
    ns, es = np.meshgrid(np.linspace(N0 + 10.0, N0 + 30.0, 9), np.linspace(E0 - 2.5, E0 + 2.5, 6))
    io.write_pnezd(tmp_path / "og.csv", np.c_[ns.ravel(), es.ravel(), np.full(ns.size, 102.0)], code="OG")
    io.write_pnezd(tmp_path / "exc.csv", np.c_[ns.ravel(), es.ravel(), np.full(ns.size, 101.0)], code="BOB")
    io.write_dxf_polylines(str(tmp_path / "vault.dxf"),
                           [np.array([[E0 - 1, N0 + 15], [E0 + 1, N0 + 15], [E0 + 1, N0 + 25], [E0 - 1, N0 + 25]])],
                           layer="VAULT", closed=True)
    job["reports"].append({
        "name": "26-334 TRENCH EXCAVATION", "kind": "surf2surf", "mode": "cut",
        "bottom_csv": "exc.csv", "top_csv": "og.csv",
        "bottom_desc": "26-334 trench topo", "top_desc": "Original ground",
        "footprint_dxf": "vault.dxf", "footprint_label": "vault footprint",
    })
    res = volreport.run(job, names=["26-334 TRENCH EXCAVATION"], out_dir=tmp_path / "o")[0]
    assert res["mode"] == "cut"
    assert res["cut"] == pytest.approx(100.0, rel=1e-9) and res["fill"] == pytest.approx(0.0, abs=1e-9)
    assert res["net"] == pytest.approx(100.0, rel=1e-9)
    assert res["max_cut"] == pytest.approx(1.0, rel=1e-9)
    assert res["inside_footprint"] == pytest.approx(20.0, rel=1e-9)
    assert res["inside_footprint_area"] == pytest.approx(20.0, rel=1e-9)
    assert res["outside_footprint"] == pytest.approx(80.0, rel=1e-9)
    doc = pymupdf.open(res["pdf"])
    p1 = doc[0].get_text()
    assert "NET CUT = 100.0" in p1 and "NET FILL" not in p1
    assert "Excavated surface" in p1 and "Original ground" in p1 and "Inside footprint" in p1 and "(vault footprint)" in p1
    assert "Cut depth (m)" in doc[1].get_text()

    cli.main(["volreport", str(tmp_path / "job.json"), "26-301 LIFT2", "--out", str(tmp_path / "c")])
    assert "max fill 0.50  net fill 50.0" in capsys.readouterr().out      # fill reports unchanged

    job["reports"][-1]["mode"] = "excavate"
    with pytest.raises(ValueError, match="mode must be"):
        volreport.run(job, names=["26-334 TRENCH EXCAVATION"], out_dir=tmp_path / "x")


def test_required_path_with_unset_env_var_is_clear(tmp_path):
    job = volreport.load_job(_build_synthetic_job(tmp_path, logo_value=""))
    job["alignment"] = "${NONEXISTENT_VOLREPORT_RXL}/cl.rxl"
    with pytest.raises(ValueError, match="'alignment'.*not set"):
        volreport.run(job, out_dir=tmp_path / "x")


def test_volreport_defaults_project_and_logo_from_site_toml(tmp_path):
    hub = tmp_path / "hub"
    sub = hub / "job"
    sub.mkdir(parents=True)
    logo = hub / "logo.svg"
    logo.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="120" height="30">'
                    '<rect width="120" height="30" fill="#00376a"/></svg>', encoding="utf-8")
    (hub / "site.toml").write_text('project = "2000 Synthetic Site"\nlogo = "logo.svg"\n', encoding="utf-8")
    job_path = _build_synthetic_job(sub, logo_value="")
    job = volreport.load_job(job_path)
    job["project"] = ""
    res = volreport.run(job, names=["26-301 LIFT2"], out_dir=sub / "out")[0]
    doc = pymupdf.open(res["pdf"])
    assert "2000 Synthetic Site" in doc[0].get_text()
