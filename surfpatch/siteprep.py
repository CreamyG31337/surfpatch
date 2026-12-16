"""CAD site-prep & controller-ready DXF cleaner (replaces TBC Prepare Site/Corridor Data &
SCS/GCS/Pressure Utility CAD Prep, Topics 9239, 9863, 22301, 9254, 9419).

    python -m surfpatch siteprep INPUT.dxf|dwg --out DIR \\
        [--boundary CLIP.dxf] [--drop-layers REGEX...] [--keep-layers REGEX...] \\
        [--elevate-contours] [--label-tol 2.0] [--spot-points] \\
        [--drape-ground OG.xml --drape-offset -1.2] \\
        [--join-tol 0.05] [--weed-xy 0.02] [--break-crossings] \\
        [--spike-dz 5.0] [--config siteprep.json]

All internal coordinates use (North, East, Z) in metres.

Outputs:
    <stem>_clean.dxf       lightweight R2013 DXF (blocks exploded, empty layers dropped, clipped, cleaned)
    <stem>_spots.csv       PNEZD CSV of extracted 3D spot elevation points (when present)
    <stem>_siteprep.pdf    11x17 landscape QA plan + hygiene & flag summary table
    <stem>_siteprep.json   machine-readable before/after audit and QA flag list
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
from typing import Sequence

import numpy as np

from .drape import Draper
from .io import read_boundary
from .lineclean import break_crossings, check_crossings, smart_join, weed_lines
from .linework import Line, read_ground, write_lines_dxf, write_pnezd
from .maputil import coord_grid, north_arrow, scale_bar

_MTEXT_CTRL_RE = re.compile(r"\\[A-Za-z][^;]*;|\\[Pp~]|[\{\}]")
_NUM_ELEV_RE = re.compile(r"(?:EL\.?\s*=?\s*)?([+-]?\d+(?:\.\d+)?)\b", re.IGNORECASE)


def _parse_numeric_label(raw: str) -> float | None:
    """Extract a numeric elevation from a CAD TEXT/MTEXT string, or None if not an elevation label."""
    if not raw:
        return None
    cleaned = _MTEXT_CTRL_RE.sub(" ", str(raw)).strip()
    m = _NUM_ELEV_RE.fullmatch(cleaned)
    if not m:
        return None
    try:
        v = float(m.group(1))
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def dwg_to_dxf(dwg_path: str, out_dxf: str, accoreconsole: str | None = None) -> str:
    """Convert a DWG file to DXF using headless AutoCAD Core Console (``accoreconsole.exe``)."""
    exe = accoreconsole or os.environ.get("AUTOCAD_CONSOLE")
    if not exe:
        for yr in ("2028", "2027", "2026", "2025", "2024"):
            cand = rf"C:\Program Files\Autodesk\AutoCAD {yr}\accoreconsole.exe"
            if os.path.exists(cand):
                exe = cand
                break
    if not exe or not os.path.exists(exe):
        raise FileNotFoundError(
            "accoreconsole.exe not found; install AutoCAD or convert DWG to DXF before running siteprep"
        )
    os.makedirs(os.path.dirname(os.path.abspath(out_dxf)), exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".scr", delete=False, encoding="ascii") as scr:
        scr_path = scr.name
        scr.write(f'_DXFOUT "{os.path.abspath(out_dxf)}" 16\n_QUIT Y\n')
    try:
        res = subprocess.run([exe, "/i", os.path.abspath(dwg_path), "/s", scr_path, "/l", "en-US"],
                             capture_output=True, text=True, timeout=180)
        if not os.path.exists(out_dxf):
            raise RuntimeError(f"accoreconsole failed (code {res.returncode}): {res.stderr or res.stdout}")
    finally:
        if os.path.exists(scr_path):
            os.remove(scr_path)
    return out_dxf


def _entity_trimble_name(ent) -> str:
    try:
        if ent.has_xdata("TrimbleName"):
            for code, val in ent.get_xdata("TrimbleName"):
                if code == 1000 and str(val).strip():
                    return str(val).strip()
    except Exception:
        pass
    return ""


def _sample_arc_nez(cx, cy, r, a0_deg, a1_deg, z, chord=0.10):
    span = (a1_deg - a0_deg) % 360.0
    if span <= 1e-6:
        span = 360.0
    n = max(4, int(math.ceil(math.radians(span) * max(r, 1e-3) / max(chord, 0.01))) + 1)
    angs = np.radians(np.linspace(a0_deg, a0_deg + span, n))
    e = cx + r * np.cos(angs)
    n_c = cy + r * np.sin(angs)
    return np.column_stack([n_c, e, np.full(n, float(z))])


def _extract_entity(ent, lines_out, points_out, labels_out, idx_counter, chord=0.10, depth=0):
    """Recursively extract LINE/POLYLINE/ARC/CIRCLE/SPLINE/POINT/TEXT/MTEXT, exploding INSERT blocks."""
    et = ent.dxftype()
    if et == "INSERT":
        if depth > 8:
            return 0
        exploded = 1
        try:
            for ve in ent.virtual_entities():
                exploded += _extract_entity(ve, lines_out, points_out, labels_out, idx_counter, chord=chord, depth=depth + 1)
        except Exception:
            pass
        return exploded

    layer = str(ent.dxf.layer) if ent.dxf.hasattr("layer") else "0"
    tname = _entity_trimble_name(ent)

    if et == "LINE":
        s, e = ent.dxf.start, ent.dxf.end
        pts = np.array([[s.y, s.x, s.z], [e.y, e.x, e.z]], dtype=float)
        idx_counter[0] += 1
        lines_out.append(Line(name=tname or f"{layer}_{idx_counter[0]}", pts=pts, layer=layer, closed=False))
    elif et == "LWPOLYLINE":
        elev = float(ent.dxf.elevation) if ent.dxf.hasattr("elevation") else 0.0
        raw = list(ent.get_points("xy"))
        if len(raw) >= 2:
            pts = np.array([[y, x, elev] for x, y in raw], dtype=float)
            idx_counter[0] += 1
            lines_out.append(Line(name=tname or f"{layer}_{idx_counter[0]}", pts=pts, layer=layer, closed=bool(ent.closed)))
    elif et == "POLYLINE":
        if ent.is_poly_face_mesh or ent.is_polygon_mesh:
            return 0
        verts = [v.dxf.location for v in ent.vertices]
        if len(verts) >= 2:
            pts = np.array([[v.y, v.x, v.z] for v in verts], dtype=float)
            idx_counter[0] += 1
            lines_out.append(Line(name=tname or f"{layer}_{idx_counter[0]}", pts=pts, layer=layer, closed=bool(ent.is_closed)))
    elif et == "ARC":
        c = ent.dxf.center
        pts = _sample_arc_nez(c.x, c.y, float(ent.dxf.radius), float(ent.dxf.start_angle), float(ent.dxf.end_angle), c.z, chord=chord)
        idx_counter[0] += 1
        lines_out.append(Line(name=tname or f"{layer}_{idx_counter[0]}", pts=pts, layer=layer, closed=False))
    elif et == "CIRCLE":
        c = ent.dxf.center
        pts = _sample_arc_nez(c.x, c.y, float(ent.dxf.radius), 0.0, 360.0, c.z, chord=chord)
        idx_counter[0] += 1
        lines_out.append(Line(name=tname or f"{layer}_{idx_counter[0]}", pts=pts, layer=layer, closed=True))
    elif et == "SPLINE":
        try:
            pts_xyz = list(ent.flattening(chord))
            if len(pts_xyz) >= 2:
                pts = np.array([[p.y, p.x, p.z] for p in pts_xyz], dtype=float)
                idx_counter[0] += 1
                lines_out.append(Line(name=tname or f"{layer}_{idx_counter[0]}", pts=pts, layer=layer, closed=bool(ent.closed)))
        except Exception:
            pass
    elif et == "POINT":
        p = ent.dxf.location
        idx_counter[1] += 1
        points_out.append((tname or f"PT{idx_counter[1]}", float(p.y), float(p.x), float(p.z), layer))
    elif et in ("TEXT", "MTEXT"):
        raw = ent.dxf.text if et == "TEXT" else ent.plain_text()
        ins = ent.dxf.insert
        val = _parse_numeric_label(raw)
        if val is not None:
            labels_out.append({"text": str(raw).strip(), "value": val, "n": float(ins.y), "e": float(ins.x), "z": float(ins.z), "layer": layer})
    return 0


def explode_and_read_dxf(path: str, chord: float = 0.10) -> dict:
    """Read a DXF, recursively exploding all INSERT blocks, and extract lines, points, and numeric text labels."""
    import ezdxf

    doc = ezdxf.readfile(path)
    total_layers = len(doc.layers)
    lines: list[Line] = []
    points: list[tuple[str, float, float, float, str]] = []
    labels: list[dict] = []
    idx_counter = [0, 0]
    blocks_exploded = 0

    for ent in doc.modelspace():
        blocks_exploded += _extract_entity(ent, lines, points, labels, idx_counter, chord=chord)

    used_layers = {ln.layer for ln in lines} | {p[4] for p in points} | {lb["layer"] for lb in labels}
    return {
        "lines": lines,
        "points": points,
        "labels": labels,
        "total_layers_in": total_layers,
        "used_layers_in": len(used_layers),
        "empty_layers_dropped": max(total_layers - len(used_layers), 0),
        "blocks_exploded": blocks_exploded,
    }


def relayer_and_filter(
    lines: list[Line],
    points: list[tuple[str, float, float, float, str]],
    *,
    drop_layers: Sequence[str] | None = None,
    keep_layers: Sequence[str] | None = None,
    layer_map: dict[str, str] | None = None,
) -> tuple[list[Line], list[tuple[str, float, float, float, str]], dict]:
    """Filter entities by regex allowlist/denylist and rename layers via regex rules."""
    drop_res = [re.compile(p, re.IGNORECASE) for p in (drop_layers or ())]
    keep_res = [re.compile(p, re.IGNORECASE) for p in (keep_layers or ())]
    map_res = [(re.compile(k, re.IGNORECASE), v) for k, v in (layer_map or {}).items()]

    def _ok(lay: str) -> bool:
        if keep_res and not any(r.search(lay) for r in keep_res):
            return False
        if drop_res and any(r.search(lay) for r in drop_res):
            return False
        return True

    def _map(lay: str) -> tuple[str, bool]:
        for r, tgt in map_res:
            if r.search(lay):
                return tgt, (tgt != lay)
        return lay, False

    out_lines: list[Line] = []
    out_pts: list[tuple[str, float, float, float, str]] = []
    dropped = relayered = 0

    for ln in lines:
        if not _ok(ln.layer):
            dropped += 1
            continue
        new_lay, chg = _map(ln.layer)
        if chg:
            relayered += 1
        out_lines.append(Line(name=ln.name, pts=ln.pts, layer=new_lay, closed=ln.closed, source=ln.source, info=dict(ln.info)))

    for nm, n, e, z, lay in points:
        if not _ok(lay):
            dropped += 1
            continue
        new_lay, chg = _map(lay)
        if chg:
            relayered += 1
        out_pts.append((nm, n, e, z, new_lay))

    return out_lines, out_pts, {"entities_filtered_out": dropped, "entities_relayered": relayered}


def dedupe_lines(lines: list[Line], tol: float = 0.005) -> tuple[list[Line], int]:
    """Remove exact or near-duplicate overlapping polylines (same layer, forward or reversed)."""
    dec = max(0, int(round(-math.log10(max(tol, 1e-6)))))
    seen = set()
    kept: list[Line] = []
    removed = 0
    for ln in lines:
        pts = np.asarray(ln.pts, dtype=float)
        key_fwd = (ln.layer, tuple(tuple(np.round(p, dec)) for p in pts))
        key_rev = (ln.layer, tuple(tuple(np.round(p, dec)) for p in pts[::-1]))
        if key_fwd in seen or key_rev in seen:
            removed += 1
            continue
        seen.add(key_fwd)
        kept.append(ln)
    return kept, removed


def clip_to_boundary(
    lines: list[Line],
    points: list[tuple[str, float, float, float, str]],
    boundary_en: np.ndarray,
) -> tuple[list[Line], list[tuple[str, float, float, float, str]], int]:
    """Clip 3D polylines and filter points to a closed boundary polygon ``(k, 2)`` in (East, North)."""
    from shapely.geometry import LineString, Point, Polygon

    poly = Polygon(np.asarray(boundary_en, dtype=float))
    if not poly.is_valid:
        poly = poly.buffer(0)

    out_lines: list[Line] = []
    clipped_out = 0
    for ln in lines:
        pts = np.asarray(ln.pts, dtype=float)
        if len(pts) < 2:
            clipped_out += 1
            continue
        coords = [(float(p[1]), float(p[0]), float(p[2]) if math.isfinite(p[2]) else 0.0) for p in pts]
        if ln.closed and coords[0][:2] != coords[-1][:2]:
            coords.append(coords[0])
        ls = LineString(coords)
        inter = ls.intersection(poly)
        if inter.is_empty:
            clipped_out += 1
            continue
        geoms = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
        part = 0
        for g in geoms:
            if g.geom_type == "LineString" and len(g.coords) >= 2:
                arr = np.array([[c[1], c[0], c[2] if len(c) > 2 else 0.0] for c in g.coords], dtype=float)
                part += 1
                nm = ln.name if part == 1 else f"{ln.name}_{part}"
                is_closed = bool(ln.closed and np.hypot(arr[0, 0] - arr[-1, 0], arr[0, 1] - arr[-1, 1]) < 1e-4)
                out_lines.append(Line(name=nm, pts=arr, layer=ln.layer, closed=is_closed))

    out_pts = []
    for rec in points:
        if poly.covers(Point(rec[2], rec[1])):
            out_pts.append(rec)
        else:
            clipped_out += 1

    return out_lines, out_pts, clipped_out


def elevate_contours_from_labels(
    lines: list[Line],
    labels: list[dict],
    *,
    label_tol: float = 2.0,
    contour_layers: Sequence[str] | None = None,
    only_zero_z: bool = True,
) -> tuple[list[Line], dict]:
    """Assign elevation Z from nearby CAD numeric text labels to contour polylines (TBC Elevate Contours by Label)."""
    from shapely.geometry import LineString, Point

    lay_res = [re.compile(p, re.IGNORECASE) for p in (contour_layers or ())]
    elevated = 0
    ambiguous = []
    out_lines: list[Line] = []

    lbl_pts = [(lb, Point(lb["e"], lb["n"])) for lb in labels]
    for ln in lines:
        if lay_res and not any(r.search(ln.layer) for r in lay_res):
            out_lines.append(ln)
            continue
        pts = np.asarray(ln.pts, dtype=float).copy()
        if only_zero_z and np.any(np.isfinite(pts[:, 2]) & (np.abs(pts[:, 2]) > 1e-6)):
            out_lines.append(ln)
            continue
        ls = LineString([(float(p[1]), float(p[0])) for p in pts])
        hits = []
        for lb, pt in lbl_pts:
            d = float(ls.distance(pt))
            if d <= label_tol:
                hits.append((d, lb["value"], lb["text"]))
        if not hits:
            out_lines.append(ln)
            continue
        hits.sort(key=lambda x: x[0])
        distinct_vals = sorted({round(h[1], 4) for h in hits})
        if len(distinct_vals) > 1:
            ambiguous.append({"line": ln.name, "layer": ln.layer, "values": distinct_vals})
        pts[:, 2] = hits[0][1]
        elevated += 1
        out_lines.append(Line(name=ln.name, pts=pts, layer=ln.layer, closed=ln.closed))

    return out_lines, {"contours_elevated": elevated, "ambiguous_contours": ambiguous}


def extract_spot_points(
    labels: list[dict],
    *,
    spot_layers: Sequence[str] | None = None,
    prefix: str = "SPOT",
) -> list[tuple[str, float, float, float, str]]:
    """Convert numeric CAD text labels into 3D spot elevation points (TBC Create Points from Spot Elevations)."""
    lay_res = [re.compile(p, re.IGNORECASE) for p in (spot_layers or ())]
    out = []
    k = 0
    for lb in labels:
        if lay_res and not any(r.search(lb["layer"]) for r in lay_res):
            continue
        k += 1
        out.append((f"{prefix}{k}", lb["n"], lb["e"], lb["value"], lb["layer"]))
    return out


def audit_elevations(lines: list[Line], spike_dz: float = 5.0) -> dict:
    """Flag Z=0/NaN vertices, sudden elevation spikes, and 2D crossing breaklines with Z conflicts."""
    z_zero = []
    spikes = []
    for ln in lines:
        pts = np.asarray(ln.pts, dtype=float)
        z = pts[:, 2]
        for i in range(len(pts)):
            if not math.isfinite(z[i]) or abs(float(z[i])) < 1e-6:
                z_zero.append({"line": ln.name, "layer": ln.layer, "vertex": i, "n": float(pts[i, 0]), "e": float(pts[i, 1]), "z": float(z[i])})
        for i in range(1, len(pts) - 1):
            if math.isfinite(z[i - 1]) and math.isfinite(z[i]) and math.isfinite(z[i + 1]):
                avg = 0.5 * (float(z[i - 1]) + float(z[i + 1]))
                if abs(float(z[i]) - avg) > spike_dz and abs(float(z[i]) - float(z[i - 1])) > spike_dz and abs(float(z[i]) - float(z[i + 1])) > spike_dz:
                    spikes.append({
                        "line": ln.name, "layer": ln.layer, "vertex": i,
                        "n": float(pts[i, 0]), "e": float(pts[i, 1]),
                        "z": float(z[i]), "neighbor_avg": avg, "dz": float(z[i]) - avg,
                    })

    crossings = check_crossings(lines) if len(lines) >= 2 else []
    z_conflicts = [c for c in crossings if abs(float(c.get("dz", 0.0))) > 0.005]
    return {
        "z_zero_count": len(z_zero),
        "spike_count": len(spikes),
        "crossing_count": len(crossings),
        "crossing_z_conflict_count": len(z_conflicts),
        "z_zero_flags": z_zero[:200],
        "spike_flags": spikes[:200],
        "crossing_flags": crossings[:200],
    }


def _write_siteprep_pdf(
    path: str,
    lines: list[Line],
    points: list[tuple[str, float, float, float, str]],
    boundary_en: np.ndarray | None,
    qa: dict,
    stats: dict,
    title: str,
) -> str:
    """Write 11x17 landscape CAD site-prep QA plan + before/after hygiene summary."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    palette = ["#1971c2", "#2b8a3e", "#e8590c", "#7048e8", "#0c8599", "#a61e4d", "#495057", "#d9480f"]
    layer_colors = {}

    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(17, 11))
        fig.suptitle(title, fontsize=15, fontweight="bold", y=0.97)
        n_flags = qa["z_zero_count"] + qa["spike_count"] + qa["crossing_z_conflict_count"]
        sub = (
            f"Lines: {stats['lines_in']} -> {stats['lines_out']}  |  Points: {stats['points_in']} -> {stats['points_out']}  |  "
            f"Blocks Exploded: {stats['blocks_exploded']}  |  Empty Layers Dropped: {stats['empty_layers_dropped']}  |  "
            f"QA Flags (Z=0 / Spike / Crossing): {qa['z_zero_count']} / {qa['spike_count']} / {qa['crossing_z_conflict_count']}"
        )
        fig.text(0.5, 0.935, sub, ha="center", fontsize=10,
                 color="#1b7a2f" if n_flags == 0 else "#c92a2a", fontweight="bold")

        ax = fig.add_axes([0.05, 0.08, 0.62, 0.81])
        seen_leg = set()
        for ln in lines:
            col = layer_colors.setdefault(ln.layer, palette[len(layer_colors) % len(palette)])
            pts = np.asarray(ln.pts, dtype=float)
            lbl = ln.layer if ln.layer not in seen_leg and len(seen_leg) < 10 else None
            if lbl:
                seen_leg.add(ln.layer)
            ax.plot(pts[:, 1], pts[:, 0], color=col, lw=1.3, label=lbl)

        if points:
            pe = [p[2] for p in points]
            pn = [p[1] for p in points]
            ax.scatter(pe, pn, s=16, color="#212529", marker="+", zorder=4, label=f"Points ({len(points)})")

        if boundary_en is not None and len(boundary_en) >= 3:
            b = np.vstack([boundary_en, boundary_en[0]])
            ax.plot(b[:, 0], b[:, 1], color="#e03131", lw=1.8, ls="--", label="Clip Boundary")

        if qa["z_zero_flags"]:
            ax.scatter([f["e"] for f in qa["z_zero_flags"]], [f["n"] for f in qa["z_zero_flags"]],
                       color="#f08c00", s=26, marker="o", zorder=6, label=f"Z=0 ({qa['z_zero_count']})")
        if qa["spike_flags"]:
            ax.scatter([f["e"] for f in qa["spike_flags"]], [f["n"] for f in qa["spike_flags"]],
                       color="#c92a2a", s=45, marker="^", zorder=7, label=f"Spike ({qa['spike_count']})")
        if qa["crossing_flags"]:
            ax.scatter([f["e"] for f in qa["crossing_flags"]], [f["n"] for f in qa["crossing_flags"]],
                       color="#ae3ec9", s=45, marker="x", zorder=7, label=f"Crossing ({qa['crossing_count']})")

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title("Cleaned Linework & Elevation QA Flags", fontsize=11, fontweight="bold")
        coord_grid(ax)
        north_arrow(ax, corner="upper right")
        scale_bar(ax, corner="lower left")
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

        # Right panel: Hygiene Summary Table
        ax_t = fig.add_axes([0.70, 0.36, 0.27, 0.53])
        ax_t.axis("off")
        ax_t.set_title("Site-Prep Hygiene & QA Summary", fontsize=11, fontweight="bold", loc="left")
        rows = [
            ["Input Lines", str(stats["lines_in"])],
            ["Output Lines", str(stats["lines_out"])],
            ["Input Points", str(stats["points_in"])],
            ["Output Points", str(stats["points_out"])],
            ["Blocks Exploded", str(stats["blocks_exploded"])],
            ["Empty Layers Dropped", str(stats["empty_layers_dropped"])],
            ["Filtered / Relayered", f"{stats['entities_filtered_out']} / {stats['entities_relayered']}"],
            ["Duplicates Removed", str(stats["duplicates_removed"])],
            ["Clipped Outside", str(stats["clipped_out"])],
            ["Contours Elevated", str(stats["contours_elevated"])],
            ["Spot Points Created", str(stats["spots_created"])],
            ["Draped Lines", str(stats["lines_draped"])],
            ["Z = 0 Vertices", str(qa["z_zero_count"])],
            ["Elevation Spikes", str(qa["spike_count"])],
            ["Crossings (Z-conflict)", f"{qa['crossing_count']} ({qa['crossing_z_conflict_count']})"],
        ]
        tbl = ax_t.table(cellText=rows, colLabels=["Metric", "Value"], loc="upper center", cellLoc="left")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1.0, 1.45)

        # Layer breakdown table (bottom right)
        ax_l = fig.add_axes([0.70, 0.08, 0.27, 0.25])
        ax_l.axis("off")
        ax_l.set_title("Output Layers (Top 8)", fontsize=11, fontweight="bold", loc="left")
        lcounts = {}
        for ln in lines:
            lcounts[ln.layer] = lcounts.get(ln.layer, 0) + 1
        top_l = sorted(lcounts.items(), key=lambda x: -x[1])[:8] or [("(none)", 0)]
        tbl_l = ax_l.table(cellText=[[k, str(v)] for k, v in top_l], colLabels=["Layer", "Lines"],
                           loc="upper center", cellLoc="left")
        tbl_l.auto_set_font_size(False)
        tbl_l.set_fontsize(8.5)
        tbl_l.scale(1.0, 1.3)

        pdf.savefig(fig)
        plt.close(fig)
    return path


def run_siteprep(
    input_path: str,
    out_dir: str,
    *,
    boundary_path: str | None = None,
    drop_layers: Sequence[str] | None = None,
    keep_layers: Sequence[str] | None = None,
    layer_map: dict[str, str] | None = None,
    dedupe_tol: float = 0.005,
    elevate_contours: bool = False,
    contour_layers: Sequence[str] | None = None,
    label_tol: float = 2.0,
    spot_points: bool = False,
    spot_layers: Sequence[str] | None = None,
    drape_ground: str | None = None,
    drape_offset: float = 0.0,
    drape_surface_name: str | None = None,
    join_tol: float | None = None,
    weed_xy: float | None = None,
    weed_z: float | None = None,
    do_break_crossings: bool = False,
    spike_dz: float = 5.0,
    name: str | None = None,
    title: str | None = None,
) -> tuple[dict, dict[str, str]]:
    """Run full CAD site-prep & controller-ready cleaning pipeline -> DXF, optional spots CSV, PDF, JSON."""
    os.makedirs(out_dir, exist_ok=True)
    stem = name or os.path.splitext(os.path.basename(input_path))[0]

    src_dxf = input_path
    tmp_dxf = None
    if os.path.splitext(input_path)[1].lower() == ".dwg":
        tmp_dxf = os.path.join(out_dir, f"{stem}_converted_tmp.dxf")
        src_dxf = dwg_to_dxf(input_path, tmp_dxf)

    try:
        raw = explode_and_read_dxf(src_dxf)
    finally:
        if tmp_dxf and os.path.exists(tmp_dxf):
            os.remove(tmp_dxf)

    lines = raw["lines"]
    points = raw["points"]
    labels = raw["labels"]
    lines_in, points_in = len(lines), len(points)

    lines, points, filt_info = relayer_and_filter(
        lines, points, drop_layers=drop_layers, keep_layers=keep_layers, layer_map=layer_map
    )

    lines, dups_removed = dedupe_lines(lines, tol=dedupe_tol) if dedupe_tol and dedupe_tol > 0 else (lines, 0)

    contours_elevated = 0
    ambiguous_contours = []
    if elevate_contours and labels:
        lines, elev_info = elevate_contours_from_labels(lines, labels, label_tol=label_tol, contour_layers=contour_layers)
        contours_elevated = elev_info["contours_elevated"]
        ambiguous_contours = elev_info["ambiguous_contours"]

    spots_created = 0
    if spot_points and labels:
        new_spots = extract_spot_points(labels, spot_layers=spot_layers)
        spots_created = len(new_spots)
        points.extend(new_spots)

    boundary_en = None
    clipped_out = 0
    if boundary_path:
        boundary_en = read_boundary(boundary_path)
        lines, points, clipped_out = clip_to_boundary(lines, points, boundary_en)

    lines_draped = 0
    if drape_ground:
        Pg, Fg = read_ground(drape_ground, name=drape_surface_name)
        draper = Draper(Pg, Fg)
        draped_lines: list[Line] = []
        for ln in lines:
            pieces, _ = draper.drape(ln.pts, mode="exact", offset=drape_offset, closed=ln.closed)
            for k, pc in enumerate(pieces):
                if len(pc) >= 2:
                    nm = ln.name if k == 0 else f"{ln.name}_{k + 1}"
                    draped_lines.append(Line(name=nm, pts=pc, layer=ln.layer, closed=False))
                    lines_draped += 1
        lines = draped_lines

    if join_tol and join_tol > 0:
        lines = smart_join(lines, tol=float(join_tol))
    if (weed_xy and weed_xy > 0) or (weed_z and weed_z > 0):
        lines = weed_lines(lines, tol_xy=float(weed_xy or 0.0), tol_z=float(weed_z or 0.0))
    if do_break_crossings and len(lines) >= 2:
        lines = break_crossings(lines)

    qa = audit_elevations(lines, spike_dz=spike_dz)

    dxf_out = os.path.join(out_dir, f"{stem}_clean.dxf")
    write_lines_dxf(dxf_out, lines, points=points)

    paths = {"dxf": dxf_out}
    if points:
        csv_out = os.path.join(out_dir, f"{stem}_spots.csv")
        write_pnezd(csv_out, points)
        paths["spots_csv"] = csv_out

    stats = {
        "lines_in": lines_in,
        "lines_out": len(lines),
        "points_in": points_in,
        "points_out": len(points),
        "blocks_exploded": raw["blocks_exploded"],
        "total_layers_in": raw["total_layers_in"],
        "empty_layers_dropped": raw["empty_layers_dropped"],
        "entities_filtered_out": filt_info["entities_filtered_out"],
        "entities_relayered": filt_info["entities_relayered"],
        "duplicates_removed": dups_removed,
        "clipped_out": clipped_out,
        "contours_elevated": contours_elevated,
        "ambiguous_contours": ambiguous_contours,
        "spots_created": spots_created,
        "lines_draped": lines_draped,
    }

    pdf_out = os.path.join(out_dir, f"{stem}_siteprep.pdf")
    _write_siteprep_pdf(pdf_out, lines, points, boundary_en, qa, stats,
                        title=title or f"CAD Site-Prep & QA Report — {stem}")
    paths["pdf"] = pdf_out

    summary = {"stats": stats, "qa": qa}
    json_out = os.path.join(out_dir, f"{stem}_siteprep.json")
    with open(json_out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    paths["json"] = json_out

    return summary, paths
