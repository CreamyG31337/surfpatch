"""Generate realistic synthetic documentation screenshots for surfpatch.

Produces:
  - docs/cfmap_example.png      Cut/fill map sheet of a blasted rock channel wall
  - docs/volreport_example.png  3-page TIN-to-TIN utility trench volume report

Uses strictly synthetic local coordinates (N ~ 1000, E ~ 2000, Z ~ 100-170)
and a made-up project ("2100 - RIVER VALLEY UPGRADE").

Usage::

    python examples/make_screenshots.py
"""
from __future__ import annotations

import csv
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFilter

from rxlkit.builder import build_rxl
from rxlkit.roadxml import Corridor
from surfpatch import cfmap, volreport

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fbm_2d(xx: np.ndarray, yy: np.ndarray, seed: int = 7, octaves: int = 4) -> np.ndarray:
    """Smooth multi-scale pseudo-Perlin surface from summed random sinusoids."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(xx, dtype=float)
    amp = 1.0
    freq = 1.0
    for _ in range(octaves):
        for _ in range(3):
            ang = rng.uniform(0, 2 * math.pi)
            ph = rng.uniform(0, 2 * math.pi)
            kx = freq * math.cos(ang)
            ky = freq * math.sin(ang)
            out += amp * np.sin(kx * xx + ky * yy + ph)
        amp *= 0.52
        freq *= 1.95
    out -= out.mean()
    s = out.std()
    return out / s if s > 1e-9 else out


def _write_r12_3d_dxf(path: Path, named_rings: list[tuple[str, np.ndarray]]) -> None:
    out = [
        "0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009",
        "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES",
    ]
    for layer, pts in named_rings:
        out += ["0", "POLYLINE", "8", layer, "66", "1", "10", "0", "20", "0", "30", "0", "70", "9"]
        for n, e, z in pts:
            out += ["0", "VERTEX", "8", layer, "10", f"{e:.4f}", "20", f"{n:.4f}", "30", f"{z:.4f}", "70", "32"]
        out += ["0", "SEQEND", "8", layer]
    out += ["0", "ENDSEC", "0", "EOF"]
    path.write_text("\r\n".join(out) + "\r\n", encoding="ascii")


def _make_synthetic_logo_svg(path: Path) -> Path:
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 52" width="260" height="52">
  <rect x="2" y="6" width="40" height="40" rx="6" fill="#1b365d"/>
  <polygon points="10,36 22,14 34,36" fill="none" stroke="#f0a830" stroke-width="3.2" stroke-linejoin="round"/>
  <circle cx="22" cy="28" r="3" fill="#ffffff"/>
  <text x="52" y="25" font-family="Helvetica, Arial, sans-serif" font-size="16" font-weight="bold" fill="#1b365d">NORTHSTAR</text>
  <text x="52" y="42" font-family="Helvetica, Arial, sans-serif" font-size="10.5" letter-spacing="1.8" fill="#5c6f84">CIVIL SURVEYING</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")
    return path


def _pdf_page_to_pil(pdf_path: Path, page_idx: int = 0, dpi: int = 160) -> Image.Image:
    doc = pymupdf.open(str(pdf_path))
    pg = doc[page_idx]
    pix = pg.get_pixmap(dpi=dpi, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    doc.close()
    return img


# ---------------------------------------------------------------------------
# 1. Cut/Fill Map Sheet (cfmap)
# ---------------------------------------------------------------------------

def make_cfmap_screenshot(tmp: Path, logo_svg: Path) -> Path:
    work = tmp / "cfmap"
    work.mkdir(parents=True, exist_ok=True)

    N0, E0, Z0 = 1000.0, 2000.0, 140.0
    HALF, SLOPE, TOP = 6.0, 8.0, 162.0  # 8V:1H rock-cut wall, 22 m tall

    v = TOP - Z0
    seg = lambda code, h, dv: (
        f"<DistanceAndVerticalDistance><Code>{code}</Code>"
        f"<HorizontalDistance>{h}</HorizontalDistance>"
        f"<VerticalDistance>{dv}</VerticalDistance></DistanceAndVerticalDistance>"
    )
    tpl = f"<TemplateRecord><Name>CHAN</Name>{seg('INVERT', HALF, 0)}{seg('WALL', v / SLOPE, v)}</TemplateRecord>"
    side = "<Type>UserDefined</Type><Name>CHAN</Name>"
    apply = "".join(
        f"<ApplyTemplates><Station>{s}</Station><LeftSide>{side}</LeftSide><RightSide>{side}</RightSide></ApplyTemplates>"
        for s in (0, 60)
    )
    vp = "".join(
        f"<VerticalPoint><KeyinMethod>VPI</KeyinMethod>"
        f"<IntersectionPoint><Station>{s}</Station><Elevation>{z}</Elevation></IntersectionPoint></VerticalPoint>"
        for s, z in ((0, Z0), (60, Z0 + 1.8))
    )
    rxl_xml = (
        f'<?xml version="1.0"?><TrimbleRoad version="6.4"><Name>SPILLWAY-CHAN</Name>'
        f'<HorizontalAlignment><StartStation>0</StartStation>'
        f'<Straight><StartStation>0</StartStation><StartAzimuth>0</StartAzimuth>'
        f'<StartCoordinate><North>{N0}</North><East>{E0}</East></StartCoordinate>'
        f'<Length>60</Length><EndCoordinate><North>{N0 + 60}</North><East>{E0}</East></EndCoordinate>'
        f'</Straight></HorizontalAlignment><VerticalAlignment>{vp}</VerticalAlignment>{tpl}'
        f'<TemplatePositioning>{apply}</TemplatePositioning></TrimbleRoad>'
    )
    rxl_path = work / "spillway_channel.rxl"
    rxl_path.write_text(rxl_xml, encoding="utf-8")

    # Generate realistic blasted rock wall scan points on the Left (West) wall
    rng = np.random.default_rng(42)
    stas = np.arange(5.0, 44.5, 0.35)
    zs = np.arange(140.6, 160.2, 0.35)
    SS, ZZ = np.meshgrid(stas, zs)
    s_flat = SS.ravel() + rng.normal(0.0, 0.08, SS.size)
    z_flat = ZZ.ravel() + rng.normal(0.0, 0.08, ZZ.size)

    # Undulating natural rock crest at top + slight bench cut at toe
    crest_z = 157.8 + 1.4 * np.sin((s_flat - 8.0) / 7.5) + 0.6 * np.cos(s_flat / 3.1)
    toe_z = Z0 + 0.03 * s_flat + 0.45
    # Small realistic scan shadow pocket near STA 28..31, El 150..152.5 (equipment occlusion)
    shadow = ((s_flat - 29.5) / 1.8) ** 2 + ((z_flat - 151.0) / 1.4) ** 2 < 1.0
    keep = (z_flat >= toe_z) & (z_flat <= crest_z) & (~shadow)
    s_pts = s_flat[keep]
    z_pts = z_flat[keep]

    # Realistic blasted-rock cut/overbreak relief:
    # +delta = tight rock inside design (Cut, red/orange/yellow)
    # -delta = overbreak behind design (Fill, green/blue)
    relief = (
        0.16 * _fbm_2d(s_pts * 0.16, z_pts * 0.22, seed=19, octaves=4)
        + 0.18 * np.exp(-(((s_pts - 15.5) / 4.2) ** 2 + ((z_pts - 147.0) / 3.2) ** 2))   # tight toe bulge (cut)
        + 0.22 * np.exp(-(((s_pts - 34.0) / 3.6) ** 2 + ((z_pts - 153.5) / 2.8) ** 2))   # upper rock rib (cut)
        - 0.21 * np.exp(-(((s_pts - 23.0) / 4.8) ** 2 + ((z_pts - 149.5) / 3.8) ** 2))   # blast overbreak pocket (fill)
        - 0.14 * np.exp(-(((s_pts - 10.0) / 3.5) ** 2 + ((z_pts - 154.0) / 3.0) ** 2))   # upper overbreak
        + rng.normal(0.0, 0.025, s_pts.size)
    )

    # Convert (sta, z, delta) to world (N, E, Z) on Left wall
    z_inv = Z0 + 0.03 * s_pts
    off = -(HALF + (z_pts - z_inv) / SLOPE)
    t_vec = np.array([-1.0 / SLOPE, 1.0])
    t_vec /= np.linalg.norm(t_vec)
    n_vec = np.array([t_vec[1], -t_vec[0]])  # points toward +offset (centreline)
    if n_vec[0] < 0:
        n_vec = -n_vec
    e_pts = E0 + off + relief * n_vec[0]
    n_pts = N0 + s_pts
    zz_pts = z_pts + relief * n_vec[1]

    scan_csv = work / "26-294_WEST_WALL_SCAN.csv"
    with scan_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for i in range(len(s_pts)):
            w.writerow([i + 1, f"{n_pts[i]:.3f}", f"{e_pts[i]:.3f}", f"{zz_pts[i]:.3f}", "WALL_SCAN"])

    cfg = {
        "alignment": str(rxl_path),
        "wall_names": {"L": "WEST", "R": "EAST"},
        "grid": {"major_sta": 10, "minor_sta": 5, "major_el": 5, "minor_el": 1},
        "max_edge": 1.6,
        "toe_margin": 0.3,
        "max_dist": 2.0,
        "thin_cell": 0.30,
        "label_cell": 3.4,
        "label_size": 6.5,
        "sheet_length": 40.0,
        "engine": "section",
        "dividers": [
            {
                "station": 24.0,
                "side": "L",
                "before": "OCT 18 SCAN",
                "after": "OCT 21 SCAN",
                "color": "#0b4f9c",
            }
        ],
        "sheet": {
            "project": "2100 - RIVER VALLEY SPILLWAY UPGRADE",
            "title": "SPILLWAY CHANNEL - {wall} WALL CUT/FILL MAP\nROCK EXCAVATION PROGRESS (STA 0+005 TO 0+045)",
            "drawing_no": "SV-CF-014",
            "revision": "1",
            "date": "2026-10-21",
            "drawn_by": "JS",
            "checked_by": "KM",
            "datum": "LOCAL PROJECT GRID  |  VERTICAL: LOCAL DATUM (m)",
            "logo": str(logo_svg),
            "layout": "bottom",
            "notes": [
                "DESIGN SURFACE: SPILLWAY-CHAN.RXL (8V:1H ROCK WALL, 6.0 m HALF-INVERT).",
                "SYNTHETIC EXAMPLE DATA - MADE-UP LOCAL COORDINATES.",
            ],
        },
    }
    cfg_path = work / "cfmap_demo.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    out_dir = work / "out"
    res = cfmap.run(cfg_path, [scan_csv], out_dir, name="26-294 WEST WALL")
    tb_pdf = Path(res["sheet"])
    img = _pdf_page_to_pil(tb_pdf, page_idx=0, dpi=165)
    out_png = DOCS / "cfmap_example.png"
    img.save(out_png, format="PNG", optimize=True)
    return out_png


# ---------------------------------------------------------------------------
# 2. 3-Page Volume Report (volreport)
# ---------------------------------------------------------------------------

def _make_realistic_ortho(path: Path, cor: Corridor, e0: float, n_top: float, w: int, h: int, px: float) -> None:
    """Synthesize a realistic aerial construction-site orthophoto (gravel, trench, pad, vegetation)."""
    es = e0 + (np.arange(w) + 0.5) * px
    ns = n_top - (np.arange(h) + 0.5) * px
    EE, NN = np.meshgrid(es, ns)

    # Fine & medium ground texture
    n_coarse = _fbm_2d(EE * 0.08, NN * 0.08, seed=101, octaves=4)
    n_fine = _fbm_2d(EE * 0.65, NN * 0.65, seed=202, octaves=3)
    rng = np.random.default_rng(303)
    grain = rng.normal(0.0, 4.5, (h, w))

    # Base: compacted gravel/earth construction laydown yard (warm grey-tan)
    r = 162.0 + 14.0 * n_coarse + 7.0 * n_fine + grain
    g = 156.0 + 13.0 * n_coarse + 6.5 * n_fine + grain
    b = 144.0 + 11.0 * n_coarse + 5.5 * n_fine + grain

    # Vegetated/earth bank to the east (E > 2014) and west (E < 1986)
    veg_e = np.clip((EE - 2011.0) / 5.0, 0.0, 1.0)
    veg_w = np.clip((1988.0 - EE) / 5.5, 0.0, 1.0)
    veg = np.maximum(veg_e, veg_w)
    r = r * (1 - 0.35 * veg) + (92.0 + 16.0 * n_coarse) * (0.35 * veg)
    g = g * (1 - 0.35 * veg) + (116.0 + 18.0 * n_coarse) * (0.35 * veg)
    b = b * (1 - 0.35 * veg) + (78.0 + 10.0 * n_coarse) * (0.35 * veg)

    # Haul road parallel to trench (E ~ 2006..2011)
    road_dist = np.abs(EE - (2007.5 + 1.8 * np.sin((NN - 1000.0) / 28.0)))
    road_mask = np.clip(1.0 - (road_dist / 3.2) ** 2, 0.0, 1.0)
    r += 16.0 * road_mask
    g += 15.0 * road_mask
    b += 13.0 * road_mask
    # Faint wheel tracks
    tracks = np.exp(-((road_dist - 0.9) / 0.35) ** 2)
    r -= 12.0 * tracks
    g -= 11.0 * tracks
    b -= 10.0 * tracks

    # Concrete equipment pad near N 1046..1056, E 1989..1997
    pad = (NN >= 1046.0) & (NN <= 1056.0) & (EE >= 1989.0) & (EE <= 1997.0)
    r[pad] = 194.0 + 4.0 * n_fine[pad] + grain[pad] * 0.5
    g[pad] = 194.0 + 4.0 * n_fine[pad] + grain[pad] * 0.5
    b[pad] = 190.0 + 4.0 * n_fine[pad] + grain[pad] * 0.5

    # Excavated utility trench along the alignment (dark brown-grey earth + sunlit/shaded walls)
    s_grid = np.linspace(0.0, 75.0, 300)
    cl = np.array([cor.alignment.point(float(s), 0.0) for s in s_grid])  # (N, E)
    # Approximate distance to alignment using nearest sampled point
    # (downsampled to keep fast, then upsampled smoothly)
    step = 4
    ee_s = EE[::step, ::step]
    nn_s = NN[::step, ::step]
    dn = nn_s[:, :, None] - cl[None, None, :, 0]
    de = ee_s[:, :, None] - cl[None, None, :, 1]
    d2 = dn * dn + de * de
    idx = np.argmin(d2, axis=2)
    dist_s = np.sqrt(np.take_along_axis(d2, idx[:, :, None], axis=2)[:, :, 0])
    # Signed east-west side for sun shadow
    sign_s = np.sign(ee_s - cl[idx, 1])
    dist_img = Image.fromarray((np.clip(dist_s / 10.0, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    dist = np.asarray(dist_img, dtype=float) / 255.0 * 10.0
    sign_img = Image.fromarray(((sign_s * 0.5 + 0.5) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    side = np.asarray(sign_img, dtype=float) / 255.0 * 2.0 - 1.0

    trench = np.clip(1.0 - (dist / 2.6) ** 3, 0.0, 1.0)
    shade = -22.0 * trench + 10.0 * trench * side  # sun from east -> west wall brighter, east wall shaded
    r = r * (1 - 0.45 * trench) + (112.0 + shade + 8.0 * n_fine) * (0.45 * trench)
    g = g * (1 - 0.45 * trench) + (104.0 + shade + 7.0 * n_fine) * (0.45 * trench)
    b = b * (1 - 0.45 * trench) + (94.0 + shade + 6.0 * n_fine) * (0.45 * trench)

    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB").filter(ImageFilter.GaussianBlur(radius=0.4))
    img.save(path, format="JPEG", quality=92)
    jgw = path.with_suffix(".jgw")
    jgw.write_text(f"{px}\n0.0\n0.0\n{-px}\n{e0 + px / 2}\n{n_top - px / 2}\n", encoding="ascii")


def make_volreport_screenshot(tmp: Path, logo_svg: Path) -> Path:
    work = tmp / "volreport"
    work.mkdir(parents=True, exist_ok=True)
    N0, E0 = 1000.0, 2000.0

    # Curved utility trench alignment (STA 0+000 to 0+072, gentle horizontal bend, 3.5% grade)
    rxl_path = work / "ductbank_cl.rxl"
    rxl_path.write_text(
        build_rxl({
            "name": "DUCTBANK-CL",
            "horizontal": {
                "pis": [
                    {"north": N0, "east": E0},
                    {"north": N0 + 38.0, "east": E0 + 2.0, "radius": 45.0},
                    {"north": N0 + 74.0, "east": E0 + 12.0},
                ]
            },
            "vertical": {
                "vpis": [
                    {"station": 0.0, "elevation": 112.0},
                    {"station": 75.0, "elevation": 114.625},
                ]
            },
        }),
        encoding="utf-8",
    )
    cor = Corridor.load(rxl_path)

    # Real public-domain USGS NAIP aerial ortho covering the site (dam, water, powerhouse, trees)
    ortho_src = Path(__file__).with_name("demo_ortho_usgs_naip.jpg")
    ortho_path = work / "site_ortho_oct2026.jpg"
    import shutil
    shutil.copy2(ortho_src, ortho_path)
    # Map 1200x900 NAIP image at 0.14 m/px (168 m x 126 m) so the duct bank runs along the
    # shoreline/powerhouse/tree corridor near the center of the image (E 1918..2086, N 980..1106)
    px = 0.14
    e0_o, n_top_o = 1918.0, 1106.0
    ortho_path.with_suffix(".jgw").write_text(
        f"{px}\n0.0\n0.0\n{-px}\n{e0_o + px / 2}\n{n_top_o - px / 2}\n",
        encoding="ascii",
    )

    rng = np.random.default_rng(77)

    # Build realistic trench excavation + Lift 1 (bedding/concrete)
    # Stations 12..44 (32 m placement); bottom toe sits 1 m inside rim ends
    stas_rim = np.linspace(12.0, 44.0, 17)
    stas_bot = np.linspace(13.0, 43.0, 15)
    rim_l, rim_r, bot_l, bot_r = [], [], [], []
    for s in stas_rim:
        z_cl = cor.profile.elevation(float(s))
        w_rim = 1.45 + 0.10 * math.sin(s * 0.25)
        dz_rim = 0.03 * math.sin(s * 0.18)
        nl, el = cor.alignment.point(float(s), -w_rim)
        nr, er = cor.alignment.point(float(s), +w_rim)
        rim_l.append((nl, el, z_cl + 0.04 + dz_rim))
        rim_r.append((nr, er, z_cl + 0.05 - dz_rim))
    for s in stas_bot:
        z_cl = cor.profile.elevation(float(s))
        w_bot = 0.95 + 0.06 * math.cos(s * 0.31)
        dz_bot = 0.04 * math.cos(s * 0.27)
        bl_n, bl_e = cor.alignment.point(float(s), -w_bot)
        br_n, br_e = cor.alignment.point(float(s), +w_bot)
        bot_l.append((bl_n, bl_e, z_cl - 0.62 + dz_bot))
        bot_r.append((br_n, br_e, z_cl - 0.60 - dz_bot))

    rim_poly = np.array(rim_l + list(reversed(rim_r)))
    bot_poly = np.array(bot_l + list(reversed(bot_r)))
    _write_r12_3d_dxf(work / "26-299_DUCT_LIFT1_BNDY.dxf", [("RIM", rim_poly), ("BOT", bot_poly)])

    # Bottom CSV (trench floor + rim points)
    bot_rows = []
    pid = 1000
    for s in np.linspace(13.0, 43.0, 13):
        z_cl = cor.profile.elevation(float(s))
        for off in (-0.85, -0.35, 0.0, 0.35, 0.85):
            n, e = cor.alignment.point(float(s), off)
            z = z_cl - 0.61 + 0.04 * math.sin(s * 0.3 + off) + rng.normal(0, 0.015)
            bot_rows.append((pid, n, e, z, "TRENCH_BOT"))
            pid += 1
    with (work / "26-299_DUCT_LIFT1_BOT.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for row in bot_rows:
            w.writerow([row[0], f"{row[1]:.3f}", f"{row[2]:.3f}", f"{row[3]:.3f}", row[4]])

    # Lift 1 top CSV (concrete encasement pour)
    top1_rows = []
    pid = 2000
    for s in np.linspace(13.0, 43.0, 11):
        z_cl = cor.profile.elevation(float(s))
        for off in (-1.35, -0.70, 0.0, 0.70, 1.35):
            n, e = cor.alignment.point(float(s), off)
            z = z_cl + 0.02 + 0.03 * math.cos(s * 0.22) + rng.normal(0, 0.012)
            top1_rows.append((pid, n, e, z, "CONC_LIFT1"))
            pid += 1
    with (work / "26-299_DUCT_LIFT1_TOP.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for row in top1_rows:
            w.writerow([row[0], f"{row[1]:.3f}", f"{row[2]:.3f}", f"{row[3]:.3f}", row[4]])

    # Also drop field CSVs in field/2026/CREW/ so the Field Data table on Page 1 is populated
    field_dir = work / "field" / "2026" / "CREW"
    field_dir.mkdir(parents=True, exist_ok=True)
    with (field_dir / "26-295-DUCT_TRENCH_BOT.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for row in bot_rows:
            w.writerow([row[0], f"{row[1]:.3f}", f"{row[2]:.3f}", f"{row[3]:.3f}", "BOT"])
    with (field_dir / "26-299-DUCT_CONC_LIFT1.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for row in top1_rows:
            w.writerow([row[0], f"{row[1]:.3f}", f"{row[2]:.3f}", f"{row[3]:.3f}", "LIFT1"])

    # Lift 2 (structural backfill above concrete encasement) -> shows earlier placement below!
    top2_rows = []
    pid = 3000
    for s in np.linspace(13.0, 43.0, 11):
        z_cl = cor.profile.elevation(float(s))
        for off in (-1.65, -0.95, 0.0, 0.95, 1.65):
            n, e = cor.alignment.point(float(s), off)
            z = z_cl + 0.49 + 0.03 * math.sin(s * 0.19) + rng.normal(0, 0.015)
            top2_rows.append((pid, n, e, z, "LIFT2"))
            pid += 1
    with (field_dir / "26-302-DUCT_BACKFILL_LIFT2.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for row in top2_rows:
            w.writerow([row[0], f"{row[1]:.3f}", f"{row[2]:.3f}", f"{row[3]:.3f}", "LIFT2"])

    job = {
        "alignment": str(rxl_path),
        "year": 2026,
        "out_dir": "reports",
        "project": "2100 - RIVER VALLEY UPGRADE",
        "title": "Volume Report",
        "subtitle": "Electrical Duct Bank — Concrete Encasement",
        "crs_note": "LOCAL PROJECT GRID (SYNTHETIC EXAMPLE)",
        "logo": str(logo_svg),
        "base_label": "trench bottom",
        "ortho": {
            "image": str(ortho_path),
            "cache": "ortho_crop.jpg",
            "date": "Oct 24 2026",
            "downsample": 1,
        },
        "footer_note": "Stations on alignment {alignment}.  Volumes TIN to TIN (isopach).  Orthophoto {ortho_date}.",
        "field": {
            "glob": "field/*/CREW/{yy}-{doy:03d}-*{filter}*.csv",
            "filename_date": "(?P<yy>\\d\\d)-(?P<doy>\\d{3})-",
            "exclude": ["ORIG", "ASBUILT"],
            "filter": "DUCT",
            "max_offset": 5.0,
        },
        "design": [
            {"from": 0, "to": 75, "shape": "box", "w": 0.92, "h": 0.62, "top": 0.02, "label": "concrete encasement (design)"},
            {"from": 0, "to": 75, "shape": "circles", "d": 0.1143, "x": [-0.22, 0.0, 0.22], "z": [-0.18, -0.38], "label": "6 x 100 mm PVC ducts"},
        ],
        "reports": [
            {
                "name": "26-299 DUCT BANK LIFT1",
                "kind": "depression",
                "bottom_csv": str(work / "26-299_DUCT_LIFT1_BOT.csv"),
                "boundary_dxf": str(work / "26-299_DUCT_LIFT1_BNDY.dxf"),
                "top_csv": str(work / "26-299_DUCT_LIFT1_TOP.csv"),
                "bottom_desc": "26-295 Trench bottom",
                "top_desc": "26-299 Concrete encasement Lift 1",
                "sources": {"bottom": [[295, "BOT"]], "top": [[299, "LIFT1"]]},
                "base": "self",
                "section_station": 28.0,
                "deduction": {
                    "label": "PVC DUCT VOL",
                    "area_m2": 0.01026,
                    "count": 6,
                    "stations": [12.0, 44.0],
                },
            }
        ],
    }
    job_path = work / "volreport_demo.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    import getpass
    orig_user = getpass.getuser
    getpass.getuser = lambda: "surveyor"
    try:
        res = volreport.run(job_path, overwrite=True)
    finally:
        getpass.getuser = orig_user
    pdf_path = Path(res[0]["pdf"])

    # Clean temp-dir prefix from footer text in the PDF before rasterizing (avoid leaking local paths)
    doc_clean = pymupdf.open(str(pdf_path))
    for pg in doc_clean:
        for rect in pg.search_for(str(work)):
            # Redact the temp path line and replace with a clean synthetic path
            line_rect = pymupdf.Rect(rect.x0 - 2, rect.y0 - 1, pg.rect.width * 0.72, rect.y1 + 1)
            pg.draw_rect(line_rect, color=(1, 1, 1), fill=(1, 1, 1))
            pg.insert_text(
                pymupdf.Point(rect.x0, rect.y1 - 1.5),
                r"S:\2100-RIVER-VALLEY\Volumes\26-299 DUCT BANK LIFT1 Volume Report.pdf",
                fontsize=6.5, fontname="helv", color=(0.45, 0.45, 0.45),
            )
    clean_pdf = work / "clean_report.pdf"
    doc_clean.save(clean_pdf)
    doc_clean.close()

    # Stitch all 3 pages side-by-side on a clean presentation canvas
    pages = [_pdf_page_to_pil(clean_pdf, i, dpi=135) for i in range(3)]
    pad = 24
    pw, ph = pages[0].size
    canvas_w = pad * 4 + pw * 3
    canvas_h = pad * 2 + ph
    canvas = Image.new("RGB", (canvas_w, canvas_h), (235, 238, 242))
    draw = ImageDraw.Draw(canvas)
    for i, p in enumerate(pages):
        x = pad + i * (pw + pad)
        y = pad
        # subtle shadow + crisp border
        draw.rectangle([x + 4, y + 4, x + pw + 4, y + ph + 4], fill=(205, 210, 218))
        canvas.paste(p, (x, y))
        draw.rectangle([x, y, x + pw, y + ph], outline=(170, 178, 190), width=1)

    out_png = DOCS / "volreport_example.png"
    canvas.save(out_png, format="PNG", optimize=True)
    return out_png


def main() -> int:
    DOCS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        logo = _make_synthetic_logo_svg(tmp / "logo.svg")
        p1 = make_cfmap_screenshot(tmp, logo)
        print(f"wrote {p1}")
        p2 = make_volreport_screenshot(tmp, logo)
        print(f"wrote {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
