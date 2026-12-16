"""Utility cover-depth QA, hydraulic grade checks, and trench excavation/backfill takeoff
(replaces TBC Create Gravity/Pressure Utility & Trench Models, Topics 22071 & 22301).

    python -m surfpatch trench PIPES.dxf|xml GROUND.xml --out DIR \\
        [--od 0.15] [--elevation-ref center|crown|invert] \\
        [--min-cover 0.76] [--min-grade 0.1] [--flow down|up|either] \\
        [--width 1.0] [--bedding 0.15] [--side-slope 1:1] \\
        [--depth-zones 1.5,3.0] [--config trench.json]

All internal coordinates use (North, East, Z) in metres.

Outputs:
    <stem>_trench.pdf    2-page 11x17 landscape report (plan + profile + typical section + tables)
    <stem>_trench.xlsx   print-ready Excel workbook (Summary, Cover_Stations, Grade_Segments, Depth_Zones, Backfill)
    <stem>_trench.xml    validated LandXML 1.2 3D trench excavation TIN surface
    <stem>_trench.dxf    3D DXF with pipe centrelines and trench toe/top breaklines
    <stem>_trench.json   machine-readable QA and volume summary
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from rxlkit.landxml import Surface, read_plan_features, write_surfaces
from rxlkit.stations import fmt_sta
from rxlkit.tin import quality, quality_ok

from .compare import Sampler
from .linework import Line, read_ground, read_lines, write_lines_dxf
from .maputil import coord_grid, north_arrow, scale_bar
from .pipes import Pipe, min_pipe_clearance
from .tie import parse_slope

DEFAULT_DEPTH_ZONES = (1.5, 3.0)
DEFAULT_BACKFILL_LAYERS = (
    {"name": "Bedding", "thickness": 0.15},
    {"name": "Pipe Zone", "thickness": 0.45},
)


@dataclass
class TrenchTemplate:
    """Cross-section template for a utility trench."""
    bottom_width: float = 1.0
    bedding_below_invert: float = 0.15
    side_slope: float = 0.0  # H per 1 V (0.0 = vertical / shored box)
    depth_zones: tuple[float, ...] = DEFAULT_DEPTH_ZONES
    backfill_layers: tuple[dict, ...] = DEFAULT_BACKFILL_LAYERS


def _densify_polyline(pts: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Densify a 3D polyline ``(n, 3)`` in (N, E, Z) to horizontal spacing <= ``step`` m,
    preserving every original vertex. Returns ``(pts_dense, chainages)``."""
    arr = np.asarray(pts, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 2:
        raise ValueError("pipe polyline must have shape (n >= 2, 3) in (N, E, Z)")
    step = max(float(step), 0.05)

    out_pts = [arr[0]]
    out_s = [0.0]
    cum_s = 0.0
    for i in range(len(arr) - 1):
        a, b = arr[i], arr[i + 1]
        dh = math.hypot(float(b[0] - a[0]), float(b[1] - a[1]))
        if dh <= 1e-9:
            continue
        n_sub = max(1, int(math.ceil(dh / step)))
        for k in range(1, n_sub + 1):
            t = k / n_sub
            out_pts.append(a + t * (b - a))
            out_s.append(cum_s + t * dh)
        cum_s += dh
    if len(out_pts) < 2:
        raise ValueError("pipe polyline has zero horizontal length")
    return np.asarray(out_pts, dtype=float), np.asarray(out_s, dtype=float)


def _z_from_ref(z_ref: np.ndarray, od: float, elevation_ref: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(z_center, z_crown, z_invert)`` from input Z array and reference datum."""
    ref = elevation_ref.lower().strip()
    r = float(od) / 2.0
    if ref == "center":
        return z_ref, z_ref + r, z_ref - r
    if ref == "crown":
        return z_ref - r, z_ref, z_ref - float(od)
    if ref == "invert":
        return z_ref + r, z_ref + float(od), z_ref
    raise ValueError(f"elevation_ref must be 'center', 'crown', or 'invert', got {elevation_ref!r}")


def read_pipes_from_file(
    path: str,
    *,
    default_od: float = 0.15,
    layers: Sequence[str] | None = None,
) -> list[Pipe]:
    """Read 3D utility pipes from a DXF or LandXML (<PlanFeatures>) file."""
    ext = os.path.splitext(path)[1].lower()
    pipes: list[Pipe] = []
    if ext == ".xml":
        feats = read_plan_features(path)
        lay_set = {x.lower() for x in layers} if layers else None
        for idx, f in enumerate(feats):
            if lay_set and (f.layer or "").lower() not in lay_set:
                continue
            pts = np.asarray(f.points, dtype=float)
            if len(pts) < 2 or not np.all(np.isfinite(pts[:, 2])):
                continue
            pipes.append(Pipe(name=f.name or f"P{idx + 1}", centerline=pts, diameter=float(default_od), layer=f.layer or "PIPE"))
    else:
        lines = read_lines(path, layers=layers)
        for idx, ln in enumerate(lines):
            pts = np.asarray(ln.pts, dtype=float)
            if len(pts) < 2 or not np.all(np.isfinite(pts[:, 2])):
                continue
            pipes.append(Pipe(name=ln.name or f"P{idx + 1}", centerline=pts, diameter=float(default_od), layer=ln.layer or "PIPE"))
    if not pipes:
        raise ValueError(f"no 3D pipe polylines found in {path!r}")
    return pipes


def check_pipe_cover_grade(
    pipe: Pipe,
    ground_sampler,
    *,
    min_cover: float = 0.75,
    max_cover: float | None = None,
    min_grade_pct: float | None = None,
    flow_direction: str = "either",
    elevation_ref: str = "center",
    step: float = 0.5,
) -> dict:
    """Check cover depth (ground - crown) and per-segment hydraulic grade along one ``Pipe``.

    - ``ground_sampler``: callable ``f(east, north) -> z`` (e.g. ``surfpatch.compare.Sampler``).
    - ``flow_direction``: ``'either'`` (|grade| >= min_grade_pct), ``'down'`` (grade <= -min_grade_pct),
      or ``'up'`` (grade >= +min_grade_pct).
    """
    flow = flow_direction.lower().strip()
    if flow not in ("either", "down", "up"):
        raise ValueError(f"flow_direction must be 'either', 'down', or 'up', got {flow_direction!r}")

    pts_d, sta_d = _densify_polyline(pipe.centerline, step=step)
    z_ctr, z_crown, z_inv = _z_from_ref(pts_d[:, 2], pipe.diameter, elevation_ref)
    z_gnd = np.asarray(ground_sampler(pts_d[:, 1], pts_d[:, 0]), dtype=float)
    cover = z_gnd - z_crown

    station_rows = []
    cover_fails = []
    for i in range(len(pts_d)):
        zg = float(z_gnd[i])
        cv = float(cover[i])
        if not math.isfinite(zg):
            st = "OFF_SURF"
        elif cv < min_cover - 1e-6:
            st = "FAIL_LOW"
        elif max_cover is not None and cv > max_cover + 1e-6:
            st = "FAIL_HIGH"
        else:
            st = "PASS"
        row = {
            "pipe": pipe.name,
            "station": float(sta_d[i]),
            "sta_text": fmt_sta(float(sta_d[i])),
            "n": float(pts_d[i, 0]),
            "e": float(pts_d[i, 1]),
            "z_ground": zg,
            "z_crown": float(z_crown[i]),
            "z_center": float(z_ctr[i]),
            "z_invert": float(z_inv[i]),
            "cover": cv,
            "status": st,
        }
        station_rows.append(row)
        if st.startswith("FAIL"):
            cover_fails.append(row)

    # Per-segment grade check on original vertices
    raw = np.asarray(pipe.centerline, dtype=float)
    _, _, raw_inv = _z_from_ref(raw[:, 2], pipe.diameter, elevation_ref)
    seg_rows = []
    grade_fails = []
    cum = 0.0
    for i in range(len(raw) - 1):
        a, b = raw[i], raw[i + 1]
        dh = math.hypot(float(b[0] - a[0]), float(b[1] - a[1]))
        if dh <= 1e-9:
            continue
        dz = float(raw_inv[i + 1] - raw_inv[i])
        grade_pct = 100.0 * dz / dh
        st = "PASS"
        reason = ""
        if min_grade_pct is not None:
            mg = float(min_grade_pct)
            if flow == "down" and grade_pct > -mg + 1e-6:
                st = "FAIL"
                reason = "ADVERSE" if grade_pct > 1e-6 else "FLAT"
            elif flow == "up" and grade_pct < mg - 1e-6:
                st = "FAIL"
                reason = "ADVERSE" if grade_pct < -1e-6 else "FLAT"
            elif flow == "either" and abs(grade_pct) < mg - 1e-6:
                st = "FAIL"
                reason = "FLAT"
        srow = {
            "pipe": pipe.name,
            "seg": i + 1,
            "sta_from": cum,
            "sta_to": cum + dh,
            "length": dh,
            "inv_from": float(raw_inv[i]),
            "inv_to": float(raw_inv[i + 1]),
            "dz": dz,
            "grade_pct": grade_pct,
            "status": st,
            "reason": reason,
        }
        seg_rows.append(srow)
        if st == "FAIL":
            grade_fails.append(srow)
        cum += dh

    valid_cov = cover[np.isfinite(cover)]
    overall_pass = (len(cover_fails) == 0) and (len(grade_fails) == 0) and (len(valid_cov) > 0)
    return {
        "pipe": pipe.name,
        "od": float(pipe.diameter),
        "length_m": float(sta_d[-1]),
        "min_cover_req": float(min_cover),
        "max_cover_req": float(max_cover) if max_cover is not None else None,
        "min_grade_req": float(min_grade_pct) if min_grade_pct is not None else None,
        "flow_direction": flow,
        "min_cover_m": float(np.min(valid_cov)) if len(valid_cov) else float("nan"),
        "max_cover_m": float(np.max(valid_cov)) if len(valid_cov) else float("nan"),
        "mean_cover_m": float(np.mean(valid_cov)) if len(valid_cov) else float("nan"),
        "n_stations": len(station_rows),
        "n_off_surf": int(np.sum(~np.isfinite(cover))),
        "n_cover_fail": len(cover_fails),
        "n_grade_fail": len(grade_fails),
        "status": "PASS" if overall_pass else "FAIL",
        "stations": station_rows,
        "segments": seg_rows,
        "cover_fails": cover_fails,
        "grade_fails": grade_fails,
        "_pts_dense": pts_d,
        "_sta_dense": sta_d,
        "_z_ground": z_gnd,
        "_z_crown": z_crown,
        "_z_invert": z_inv,
    }


def _trap_slice_area(width: float, slope: float, y0: float, y1: float) -> float:
    """Cross-sectional area of a trapezoidal trench between heights y0 and y1 above trench bottom."""
    if y1 <= y0:
        return 0.0
    return width * (y1 - y0) + slope * (y1 * y1 - y0 * y0)


def compute_trench_takeoff(
    pipe: Pipe,
    ground_sampler,
    template: TrenchTemplate | None = None,
    *,
    elevation_ref: str = "center",
    step: float = 0.5,
) -> dict:
    """Compute trench excavation volumes by depth bracket, backfill layer volumes, pipe displacement,
    and trench cross-section geometry along ``pipe``."""
    tpl = template or TrenchTemplate()
    W = float(tpl.bottom_width)
    B = float(tpl.bedding_below_invert)
    S = float(tpl.side_slope)
    if W <= 0:
        raise ValueError(f"bottom_width must be positive, got {W}")
    if S < 0:
        raise ValueError(f"side_slope must be >= 0, got {S}")

    pts_d, sta_d = _densify_polyline(pipe.centerline, step=step)
    _, z_crown, z_inv = _z_from_ref(pts_d[:, 2], pipe.diameter, elevation_ref)
    z_gnd = np.asarray(ground_sampler(pts_d[:, 1], pts_d[:, 0]), dtype=float)
    z_bot = z_inv - B
    depth = np.where(np.isfinite(z_gnd), np.maximum(z_gnd - z_bot, 0.0), np.nan)

    # Depth-zone brackets: [0, b0), [b0, b1), ..., [b_{k-1}, inf)
    breaks = sorted(float(x) for x in tpl.depth_zones if float(x) > 0)
    edges = [0.0] + breaks + [float("inf")]
    zone_labels = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        zone_labels.append(f">= {lo:g} m" if math.isinf(hi) else f"{lo:g} - {hi:g} m")

    zone_vol = [0.0] * len(zone_labels)
    zone_len = [0.0] * len(zone_labels)

    # Backfill layers from bottom upward + remaining upper backfill
    bf_specs = [dict(layer) for layer in (tpl.backfill_layers or ())]
    bf_names = [str(x["name"]) for x in bf_specs] + ["Upper Backfill"]
    bf_vol = {nm: 0.0 for nm in bf_names}

    total_exc = 0.0
    valid_len = 0.0
    pipe_area = math.pi * (0.5 * float(pipe.diameter)) ** 2

    for i in range(len(sta_d) - 1):
        d0, d1 = float(depth[i]), float(depth[i + 1])
        if not (math.isfinite(d0) and math.isfinite(d1)):
            continue
        ds = float(sta_d[i + 1] - sta_d[i])
        if ds <= 1e-9:
            continue
        valid_len += ds
        a0 = _trap_slice_area(W, S, 0.0, d0)
        a1 = _trap_slice_area(W, S, 0.0, d1)
        vol = 0.5 * (a0 + a1) * ds
        total_exc += vol

        d_mid = 0.5 * (d0 + d1)
        for k in range(len(edges) - 1):
            if edges[k] <= d_mid < edges[k + 1]:
                zone_vol[k] += vol
                zone_len[k] += ds
                break

        # Layer-by-layer backfill integration
        y_prev0 = y_prev1 = 0.0
        for spec in bf_specs:
            nm = str(spec["name"])
            th = max(float(spec["thickness"]), 0.0)
            y_next0 = min(d0, y_prev0 + th)
            y_next1 = min(d1, y_prev1 + th)
            la0 = _trap_slice_area(W, S, y_prev0, y_next0)
            la1 = _trap_slice_area(W, S, y_prev1, y_next1)
            bf_vol[nm] += 0.5 * (la0 + la1) * ds
            y_prev0, y_prev1 = y_next0, y_next1
        # Remaining height up to ground
        ua0 = _trap_slice_area(W, S, y_prev0, d0)
        ua1 = _trap_slice_area(W, S, y_prev1, d1)
        bf_vol["Upper Backfill"] += 0.5 * (ua0 + ua1) * ds

    pipe_disp = pipe_area * valid_len
    net_backfill = max(total_exc - pipe_disp, 0.0)

    depth_zone_rows = [
        {
            "zone": zone_labels[k],
            "length_m": zone_len[k],
            "volume_m3": zone_vol[k],
            "pct_volume": (100.0 * zone_vol[k] / total_exc) if total_exc > 1e-9 else 0.0,
        }
        for k in range(len(zone_labels))
    ]
    backfill_rows = [
        {
            "layer": nm,
            "gross_volume_m3": bf_vol[nm],
            "pct_excavation": (100.0 * bf_vol[nm] / total_exc) if total_exc > 1e-9 else 0.0,
        }
        for nm in bf_names
    ]

    valid_d = depth[np.isfinite(depth)]
    return {
        "pipe": pipe.name,
        "od": float(pipe.diameter),
        "bottom_width_m": W,
        "bedding_m": B,
        "side_slope_h_per_v": S,
        "length_m": valid_len,
        "min_depth_m": float(np.min(valid_d)) if len(valid_d) else float("nan"),
        "max_depth_m": float(np.max(valid_d)) if len(valid_d) else float("nan"),
        "mean_depth_m": float(np.mean(valid_d)) if len(valid_d) else float("nan"),
        "excavation_m3": total_exc,
        "pipe_displacement_m3": pipe_disp,
        "net_backfill_m3": net_backfill,
        "depth_zones": depth_zone_rows,
        "backfill_layers": backfill_rows,
        "_pts_dense": pts_d,
        "_sta_dense": sta_d,
        "_z_ground": z_gnd,
        "_z_bot": z_bot,
        "_depth": depth,
    }


def _horiz_right_normals(pts_ne: np.ndarray) -> np.ndarray:
    """Unit horizontal right-normals ``(n, 2)`` in (dN, dE) along a polyline (N, E)."""
    n = len(pts_ne)
    seg = np.diff(pts_ne, axis=0)
    lens = np.hypot(seg[:, 0], seg[:, 1])
    u = seg / np.maximum(lens[:, None], 1e-12)
    tang = np.empty((n, 2), dtype=float)
    tang[0] = u[0]
    tang[-1] = u[-1]
    for i in range(1, n - 1):
        t = u[i - 1] + u[i]
        nt = math.hypot(float(t[0]), float(t[1]))
        tang[i] = t / nt if nt > 1e-12 else u[i]
    # Right normal of (tN, tE) is (-tE, +tN)
    return np.column_stack([-tang[:, 1], tang[:, 0]])


def build_trench_tin(takeoff: dict, name: str | None = None) -> tuple[Surface, list[Line]]:
    """Build a valid LandXML TIN surface and 3D toe/top breaklines for one trench takeoff.

    Uses a 1 mm horizontal batter when ``side_slope == 0`` so every wall triangle has positive
    plan area and passes ``rxlkit.tin.quality_ok``.
    """
    pts_d = takeoff["_pts_dense"]
    z_gnd = takeoff["_z_ground"]
    z_bot = takeoff["_z_bot"]
    depth = takeoff["_depth"]

    valid = np.isfinite(z_gnd) & np.isfinite(depth)
    if np.sum(valid) < 2:
        raise ValueError(f"trench {takeoff['pipe']!r}: fewer than 2 valid stations on ground surface")

    pts_v = pts_d[valid]
    zg_v = z_gnd[valid]
    zb_v = z_bot[valid]
    dep_v = np.maximum(depth[valid], 0.01)

    rn = _horiz_right_normals(pts_v[:, :2])
    hw = 0.5 * float(takeoff["bottom_width_m"])
    slope_eff = float(takeoff["side_slope_h_per_v"])
    # Ensure top edge sits at least 1 mm outside toe so triangles never fold/collapse in plan
    top_off = hw + np.maximum(slope_eff * dep_v, 0.001)

    top_l = np.column_stack([pts_v[:, :2] - top_off[:, None] * rn, zg_v])
    toe_l = np.column_stack([pts_v[:, :2] - hw * rn, zb_v])
    toe_r = np.column_stack([pts_v[:, :2] + hw * rn, zb_v])
    top_r = np.column_stack([pts_v[:, :2] + top_off[:, None] * rn, zg_v])

    n_sta = len(pts_v)
    # Vertex layout: 4 vertices per station (top_l, toe_l, toe_r, top_r)
    P = np.empty((n_sta * 4, 3), dtype=float)
    P[0::4] = top_l
    P[1::4] = toe_l
    P[2::4] = toe_r
    P[3::4] = top_r

    faces = []
    for i in range(n_sta - 1):
        a = 4 * i
        b = 4 * (i + 1)
        for c in range(3):  # left wall (0-1), floor (1-2), right wall (2-3)
            faces.append((a + c, a + c + 1, b + c + 1))
            faces.append((a + c, b + c + 1, b + c))
    F = np.asarray(faces, dtype=int)

    sname = name or f"{takeoff['pipe']}_TRENCH"
    surf = Surface(sname, P, F, f"Trench excavation surface for {takeoff['pipe']}")
    breaklines = [
        Line(name=f"{takeoff['pipe']}_TOP_L", pts=top_l, layer="TRENCH_TOP", closed=False),
        Line(name=f"{takeoff['pipe']}_TOE_L", pts=toe_l, layer="TRENCH_TOE", closed=False),
        Line(name=f"{takeoff['pipe']}_TOE_R", pts=toe_r, layer="TRENCH_TOE", closed=False),
        Line(name=f"{takeoff['pipe']}_TOP_R", pts=top_r, layer="TRENCH_TOP", closed=False),
    ]
    return surf, breaklines


def _write_trench_excel(path: str, checks: list[dict], takeoffs: list[dict], clearances: list[dict]) -> str:
    """Write print-ready Excel workbook using ``sheetwrap.xlsx.write_xlsx`` (or openpyxl fallback)."""
    sum_rows = []
    for chk, tk in zip(checks, takeoffs):
        sum_rows.append([
            chk["pipe"],
            chk["od"],
            chk["length_m"],
            chk["min_cover_m"],
            chk["max_cover_m"],
            chk["n_cover_fail"],
            chk["n_grade_fail"],
            chk["status"],
            tk["max_depth_m"],
            tk["excavation_m3"],
            tk["pipe_displacement_m3"],
            tk["net_backfill_m3"],
        ])

    cov_rows = []
    for chk in checks:
        for r in chk["stations"]:
            cov_rows.append([
                r["pipe"], r["station"], r["n"], r["e"],
                r["z_ground"], r["z_crown"], r["z_invert"], r["cover"], r["status"],
            ])

    grd_rows = []
    for chk in checks:
        for s in chk["segments"]:
            grd_rows.append([
                s["pipe"], s["seg"], s["sta_from"], s["sta_to"], s["length"],
                s["inv_from"], s["inv_to"], s["dz"], s["grade_pct"], s["status"], s["reason"],
            ])

    dz_rows = []
    for tk in takeoffs:
        for z in tk["depth_zones"]:
            dz_rows.append([tk["pipe"], z["zone"], z["length_m"], z["volume_m3"], z["pct_volume"]])

    bf_rows = []
    for tk in takeoffs:
        for b in tk["backfill_layers"]:
            bf_rows.append([tk["pipe"], b["layer"], b["gross_volume_m3"], b["pct_excavation"]])

    try:
        from sheetwrap.xlsx import Col, write_xlsx

        sheets = {
            "Summary": {
                "title": "Utility Cover, Grade & Trench Takeoff Summary",
                "columns": [
                    Col("Pipe", "text"), Col("OD (m)", "num3"), Col("Length (m)", "num2"),
                    Col("Min Cover (m)", "num3"), Col("Max Cover (m)", "num3"),
                    Col("Cover Fails", "int"), Col("Grade Fails", "int"), Col("QA Status", "status"),
                    Col("Max Depth (m)", "num3"), Col("Excavation (m3)", "volume"),
                    Col("Pipe Vol (m3)", "volume"), Col("Net Backfill (m3)", "volume"),
                ],
                "rows": sum_rows,
            },
            "Cover_Stations": {
                "title": "Station-by-Station Cover Depth Check",
                "columns": [
                    Col("Pipe", "text"), Col("Station", "station"), Col("North", "num3"),
                    Col("East", "num3"), Col("Ground EL", "num3"), Col("Crown EL", "num3"),
                    Col("Invert EL", "num3"), Col("Cover (m)", "num3"), Col("Status", "status"),
                ],
                "rows": cov_rows,
            },
            "Grade_Segments": {
                "title": "Pipe Segment Hydraulic Grade Check",
                "columns": [
                    Col("Pipe", "text"), Col("Seg", "int"), Col("From Sta", "station"),
                    Col("To Sta", "station"), Col("Length (m)", "num2"), Col("Inv From", "num3"),
                    Col("Inv To", "num3"), Col("dZ (m)", "signed"), Col("Grade (%)", "signed"),
                    Col("Status", "status"), Col("Note", "text"),
                ],
                "rows": grd_rows,
            },
            "Depth_Zones": {
                "title": "Trench Excavation by Depth Bracket",
                "columns": [
                    Col("Pipe", "text"), Col("Depth Bracket", "text"), Col("Length (m)", "num2"),
                    Col("Volume (m3)", "volume"), Col("% Volume", "num1"),
                ],
                "rows": dz_rows,
            },
            "Backfill_Layers": {
                "title": "Trench Backfill Layers (Gross)",
                "columns": [
                    Col("Pipe", "text"), Col("Layer", "text"),
                    Col("Gross Vol (m3)", "volume"), Col("% Excavation", "num1"),
                ],
                "rows": bf_rows,
            },
        }
        if clearances:
            sheets["Clearances"] = {
                "title": "Pairwise 3D Pipe Clearances",
                "columns": [
                    Col("Pipe A", "text"), Col("Pipe B", "text"),
                    Col("C-C Dist (m)", "num3"), Col("Clear Gap (m)", "signed"),
                ],
                "rows": [[c["pair"][0], c["pair"][1], c["center_dist"], c["clear_gap"]] for c in clearances],
            }
        write_xlsx(path, sheets)
    except Exception:
        import openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Summary"
        ws.append(["Pipe", "OD (m)", "Length (m)", "Min Cover (m)", "Max Cover (m)",
                   "Cover Fails", "Grade Fails", "QA Status", "Max Depth (m)",
                   "Excavation (m3)", "Pipe Vol (m3)", "Net Backfill (m3)"])
        for r in sum_rows:
            ws.append(r)
        for title, hdr, rows in (
            ("Cover_Stations", ["Pipe", "Station", "North", "East", "Ground EL", "Crown EL", "Invert EL", "Cover (m)", "Status"], cov_rows),
            ("Grade_Segments", ["Pipe", "Seg", "From Sta", "To Sta", "Length (m)", "Inv From", "Inv To", "dZ (m)", "Grade (%)", "Status", "Note"], grd_rows),
            ("Depth_Zones", ["Pipe", "Depth Bracket", "Length (m)", "Volume (m3)", "% Volume"], dz_rows),
            ("Backfill_Layers", ["Pipe", "Layer", "Gross Vol (m3)", "% Excavation"], bf_rows),
        ):
            w = wb.create_sheet(title)
            w.append(hdr)
            for r in rows:
                w.append(r)
        wb.save(path)
    return path


def _write_trench_pdf(
    path: str,
    checks: list[dict],
    takeoffs: list[dict],
    template: TrenchTemplate,
    breaklines: list[Line],
    title: str = "Utility Cover, Grade & Trench Takeoff Report",
) -> str:
    """Write a 2-page 11x17 landscape engineering PDF (Page 1: Plan + Profile, Page 2: Section + Tables)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Circle, Polygon

    tot_exc = sum(t["excavation_m3"] for t in takeoffs)
    tot_disp = sum(t["pipe_displacement_m3"] for t in takeoffs)
    tot_net = sum(t["net_backfill_m3"] for t in takeoffs)
    tot_len = sum(t["length_m"] for t in takeoffs)
    tot_cov_fail = sum(c["n_cover_fail"] for c in checks)
    tot_grd_fail = sum(c["n_grade_fail"] for c in checks)
    overall = "PASS" if (tot_cov_fail == 0 and tot_grd_fail == 0) else "FAIL"

    with PdfPages(path) as pdf:
        # ---- PAGE 1: Plan View + Longitudinal Profile ----
        fig = plt.figure(figsize=(17, 11))
        fig.suptitle(title, fontsize=15, fontweight="bold", y=0.97)
        sub = (
            f"Pipes: {len(checks)}  |  Total Length: {tot_len:.1f} m  |  "
            f"Excavation: {tot_exc:.1f} m3  |  Net Backfill: {tot_net:.1f} m3  |  "
            f"Cover Fails: {tot_cov_fail}  |  Grade Fails: {tot_grd_fail}  |  Overall: {overall}"
        )
        fig.text(0.5, 0.935, sub, ha="center", fontsize=10,
                 color="#1b7a2f" if overall == "PASS" else "#c92a2a", fontweight="bold")

        ax_plan = fig.add_axes([0.06, 0.48, 0.88, 0.42])
        for bl in breaklines:
            col = "#868e96" if bl.layer == "TRENCH_TOP" else "#495057"
            ls = "--" if bl.layer == "TRENCH_TOP" else "-"
            ax_plan.plot(bl.pts[:, 1], bl.pts[:, 0], color=col, ls=ls, lw=0.9, alpha=0.8)

        for chk in checks:
            pts = chk["_pts_dense"]
            ax_plan.plot(pts[:, 1], pts[:, 0], color="#1971c2", lw=2.0, label=f"{chk['pipe']} (OD {chk['od']*1000:.0f} mm)")
            if chk["cover_fails"]:
                fe = [r["e"] for r in chk["cover_fails"]]
                fn = [r["n"] for r in chk["cover_fails"]]
                ax_plan.scatter(fe, fn, color="#c92a2a", s=28, zorder=5, label=f"{chk['pipe']} cover fail")
            mid = pts[len(pts) // 2]
            ax_plan.annotate(chk["pipe"], (mid[1], mid[0]), xytext=(4, 4),
                             textcoords="offset points", fontsize=8, fontweight="bold", color="#1864ab")

        ax_plan.set_aspect("equal", adjustable="datalim")
        ax_plan.set_title("Plan View — Pipe Centrelines, Trench Footprint & Cover Failures", fontsize=11, fontweight="bold")
        coord_grid(ax_plan)
        north_arrow(ax_plan, corner="upper right")
        scale_bar(ax_plan, corner="lower left")
        ax_plan.legend(loc="upper left", fontsize=8, framealpha=0.9)

        # Profile of primary (first or worst-failing) pipe
        worst_idx = max(range(len(checks)), key=lambda i: (checks[i]["n_cover_fail"], checks[i]["length_m"]))
        pchk = checks[worst_idx]
        ptk = takeoffs[worst_idx]
        sta = pchk["_sta_dense"]
        zg = pchk["_z_ground"]
        zc = pchk["_z_crown"]
        zi = pchk["_z_invert"]
        zb = ptk["_z_bot"]
        req = pchk["min_cover_req"]

        ax_prof = fig.add_axes([0.06, 0.08, 0.88, 0.33])
        ax_prof.plot(sta, zg, color="#2b8a3e", lw=2.0, label="Ground / FG Surface")
        ax_prof.plot(sta, zg - req, color="#e8590c", lw=1.2, ls="--", label=f"Min Cover Envelope (-{req:.2f} m)")
        ax_prof.fill_between(sta, zg - req, zg, color="#ffd8a8", alpha=0.25)
        ax_prof.plot(sta, zc, color="#1971c2", lw=2.0, label="Pipe Crown")
        ax_prof.plot(sta, zi, color="#1864ab", lw=1.2, ls=":", label="Pipe Invert")
        ax_prof.plot(sta, zb, color="#5c4033", lw=1.6, ls="-.", label="Trench Bottom")
        if pchk["cover_fails"]:
            fs = [r["station"] for r in pchk["cover_fails"]]
            fz = [r["z_crown"] for r in pchk["cover_fails"]]
            ax_prof.scatter(fs, fz, color="#c92a2a", s=34, zorder=6, label="Cover FAIL")

        ax_prof.set_title(
            f"Longitudinal Profile — {pchk['pipe']}  (Min Cover: {pchk['min_cover_m']:.3f} m vs Req {req:.3f} m  |  "
            f"Max Trench Depth: {ptk['max_depth_m']:.2f} m)",
            fontsize=11, fontweight="bold",
        )
        ax_prof.set_xlabel("Chainage (m)")
        ax_prof.set_ylabel("Elevation (m)")
        ax_prof.grid(True, alpha=0.35)
        ax_prof.legend(loc="best", fontsize=8, ncol=3, framealpha=0.9)
        pdf.savefig(fig)
        plt.close(fig)

        # ---- PAGE 2: Typical Trench Section + Volume & QA Tables ----
        fig = plt.figure(figsize=(17, 11))
        fig.suptitle(f"{title} — Typical Trench Section & Quantities", fontsize=15, fontweight="bold", y=0.97)

        # Typical section (left half)
        ax_sec = fig.add_axes([0.05, 0.38, 0.42, 0.50])
        W = template.bottom_width
        B = template.bedding_below_invert
        S = template.side_slope
        od = checks[0]["od"]
        D_typ = max(ptk["mean_depth_m"] if math.isfinite(ptk["mean_depth_m"]) else 2.0, B + od + 0.8)
        top_hw = 0.5 * W + S * D_typ

        # Draw backfill bands
        colors = ["#ffe066", "#a5d8ff", "#d8f5a2", "#e9ecef"]
        y_cur = 0.0
        for idx, spec in enumerate(template.backfill_layers):
            y_nxt = min(D_typ, y_cur + float(spec["thickness"]))
            if y_nxt > y_cur:
                xl0, xr0 = -(0.5 * W + S * y_cur), (0.5 * W + S * y_cur)
                xl1, xr1 = -(0.5 * W + S * y_nxt), (0.5 * W + S * y_nxt)
                poly = Polygon([[xl0, y_cur], [xr0, y_cur], [xr1, y_nxt], [xl1, y_nxt]],
                               closed=True, facecolor=colors[idx % len(colors)], edgecolor="#868e96", alpha=0.65)
                ax_sec.add_patch(poly)
                ax_sec.text(xr1 + 0.05, 0.5 * (y_cur + y_nxt), f"{spec['name']} ({y_nxt - y_cur:.2f} m)",
                            va="center", fontsize=8, color="#343a40")
                y_cur = y_nxt
        if D_typ > y_cur:
            xl0, xr0 = -(0.5 * W + S * y_cur), (0.5 * W + S * y_cur)
            xl1, xr1 = -top_hw, top_hw
            poly = Polygon([[xl0, y_cur], [xr0, y_cur], [xr1, D_typ], [xl1, D_typ]],
                           closed=True, facecolor="#e9ecef", edgecolor="#868e96", alpha=0.55)
            ax_sec.add_patch(poly)
            ax_sec.text(xr1 + 0.05, 0.5 * (y_cur + D_typ), "Upper Backfill", va="center", fontsize=8, color="#343a40")

        # Trench outline + ground line
        ax_sec.plot([-top_hw - 0.6, -top_hw, -0.5 * W, 0.5 * W, top_hw, top_hw + 0.6],
                    [D_typ, D_typ, 0.0, 0.0, D_typ, D_typ], color="#212529", lw=2.2)
        # Pipe circle
        ax_sec.add_patch(Circle((0.0, B + 0.5 * od), 0.5 * od, facecolor="#1971c2", edgecolor="#0b2e59", lw=1.5, zorder=5))
        ax_sec.annotate(f"W = {W:.2f} m", xy=(0.0, 0.0), xytext=(0.0, -0.18), ha="center", fontsize=9, fontweight="bold")
        ax_sec.annotate(f"Pipe OD {od*1000:.0f} mm", xy=(0.0, B + 0.5 * od),
                        xytext=(-top_hw - 0.55, B + 0.5 * od), fontsize=8, fontweight="bold",
                        arrowprops={"arrowstyle": "->", "color": "#1971c2"})
        slope_txt = "Vertical (shored)" if S == 0 else f"{S:g}H:1V"
        ax_sec.set_title(f"Typical Trench Section ({slope_txt}, Mean Depth {D_typ:.2f} m)", fontsize=11, fontweight="bold")
        ax_sec.set_xlabel("Offset from CL (m)")
        ax_sec.set_ylabel("Height Above Trench Bottom (m)")
        ax_sec.set_aspect("equal", adjustable="datalim")
        ax_sec.set_xlim(-top_hw - 0.8, top_hw + 1.4)
        ax_sec.set_ylim(-0.35, D_typ + 0.35)
        ax_sec.grid(True, alpha=0.3)

        # Depth-zone volume table (top right)
        ax_dz = fig.add_axes([0.52, 0.60, 0.44, 0.28])
        ax_dz.axis("off")
        ax_dz.set_title("Excavation Volume by Depth Bracket (All Pipes)", fontsize=11, fontweight="bold", loc="left")
        agg_z = {}
        for tk in takeoffs:
            for z in tk["depth_zones"]:
                rec = agg_z.setdefault(z["zone"], [0.0, 0.0])
                rec[0] += z["length_m"]
                rec[1] += z["volume_m3"]
        dz_cells = [[zn, f"{v[0]:.1f}", f"{v[1]:.1f}", f"{(100.0 * v[1] / tot_exc if tot_exc else 0):.1f}%"]
                    for zn, v in agg_z.items()]
        dz_cells.append(["TOTAL", f"{tot_len:.1f}", f"{tot_exc:.1f}", "100.0%"])
        tbl_dz = ax_dz.table(cellText=dz_cells, colLabels=["Depth Bracket", "Length (m)", "Volume (m3)", "% Vol"],
                             loc="upper center", cellLoc="right")
        tbl_dz.auto_set_font_size(False)
        tbl_dz.set_fontsize(9)
        tbl_dz.scale(1.0, 1.45)

        # Backfill summary table (mid right)
        ax_bf = fig.add_axes([0.52, 0.32, 0.44, 0.25])
        ax_bf.axis("off")
        ax_bf.set_title("Backfill Layers & Pipe Displacement", fontsize=11, fontweight="bold", loc="left")
        agg_b = {}
        for tk in takeoffs:
            for b in tk["backfill_layers"]:
                agg_b[b["layer"]] = agg_b.get(b["layer"], 0.0) + b["gross_volume_m3"]
        bf_cells = [[nm, f"{v:.1f}", f"{(100.0 * v / tot_exc if tot_exc else 0):.1f}%"] for nm, v in agg_b.items()]
        bf_cells.append(["Less Pipe Displacement", f"-{tot_disp:.1f}", ""])
        bf_cells.append(["NET BACKFILL", f"{tot_net:.1f}", ""])
        tbl_bf = ax_bf.table(cellText=bf_cells, colLabels=["Layer", "Volume (m3)", "% Exc"],
                             loc="upper center", cellLoc="right")
        tbl_bf.auto_set_font_size(False)
        tbl_bf.set_fontsize(9)
        tbl_bf.scale(1.0, 1.4)

        # Per-pipe QA summary table (bottom full width)
        ax_qa = fig.add_axes([0.05, 0.05, 0.91, 0.24])
        ax_qa.axis("off")
        ax_qa.set_title("Per-Pipe Cover & Hydraulic Grade QA Summary", fontsize=11, fontweight="bold", loc="left")
        qa_cells = []
        for chk, tk in zip(checks, takeoffs):
            qa_cells.append([
                chk["pipe"], f"{chk['od']*1000:.0f}", f"{chk['length_m']:.1f}",
                f"{chk['min_cover_m']:.3f}", f"{chk['max_cover_m']:.3f}",
                str(chk["n_cover_fail"]), str(chk["n_grade_fail"]),
                f"{tk['excavation_m3']:.1f}", f"{tk['net_backfill_m3']:.1f}", chk["status"],
            ])
        tbl_qa = ax_qa.table(
            cellText=qa_cells[:10],
            colLabels=["Pipe", "OD mm", "Len m", "Min Cov", "Max Cov", "Cov Fail", "Grd Fail", "Exc m3", "Net BF m3", "Status"],
            loc="upper center", cellLoc="right",
        )
        tbl_qa.auto_set_font_size(False)
        tbl_qa.set_fontsize(8.5)
        tbl_qa.scale(1.0, 1.35)

        pdf.savefig(fig)
        plt.close(fig)
    return path


def run_trench(
    pipes_path: str,
    ground_path: str,
    out_dir: str,
    *,
    od: float = 0.15,
    elevation_ref: str = "center",
    min_cover: float = 0.75,
    max_cover: float | None = None,
    min_grade_pct: float | None = None,
    flow_direction: str = "either",
    bottom_width: float = 1.0,
    bedding: float = 0.15,
    side_slope: str | float = 0.0,
    depth_zones: Sequence[float] = DEFAULT_DEPTH_ZONES,
    backfill_layers: Sequence[dict] | None = None,
    step: float = 0.5,
    layers: Sequence[str] | None = None,
    surface_name: str | None = None,
    name: str | None = None,
    title: str | None = None,
) -> tuple[dict, dict[str, str]]:
    """Run utility cover, hydraulic grade, and trench takeoff -> PDF, XLSX, LandXML TIN, DXF, JSON."""
    os.makedirs(out_dir, exist_ok=True)
    stem = name or os.path.splitext(os.path.basename(pipes_path))[0]

    pipes = read_pipes_from_file(pipes_path, default_od=od, layers=layers)
    Pg, Fg = read_ground(ground_path, name=surface_name)
    sampler = Sampler(Pg, Fg)

    s_val = 0.0 if side_slope in (None, "", 0, "0") else float(parse_slope(side_slope))
    tpl = TrenchTemplate(
        bottom_width=float(bottom_width),
        bedding_below_invert=float(bedding),
        side_slope=s_val,
        depth_zones=tuple(float(x) for x in depth_zones),
        backfill_layers=tuple(backfill_layers) if backfill_layers is not None else DEFAULT_BACKFILL_LAYERS,
    )

    checks = [
        check_pipe_cover_grade(
            p, sampler, min_cover=min_cover, max_cover=max_cover,
            min_grade_pct=min_grade_pct, flow_direction=flow_direction,
            elevation_ref=elevation_ref, step=step,
        )
        for p in pipes
    ]
    takeoffs = [
        compute_trench_takeoff(p, sampler, template=tpl, elevation_ref=elevation_ref, step=step)
        for p in pipes
    ]
    clearances = min_pipe_clearance(pipes) if len(pipes) >= 2 else []

    trench_surfs = []
    all_breaklines = []
    for p, tk in zip(pipes, takeoffs):
        surf, bls = build_trench_tin(tk)
        q = quality(surf.points, surf.faces)
        if not quality_ok(q):
            raise ValueError(f"trench TIN for {p.name!r} failed quality checks: {q}")
        trench_surfs.append(surf)
        all_breaklines.extend(bls)
        all_breaklines.append(Line(name=p.name, pts=p.centerline, layer=p.layer or "PIPE_CL", closed=False))

    xml_path = os.path.join(out_dir, f"{stem}_trench.xml")
    write_surfaces(xml_path, trench_surfs, application="surfpatch", app_desc="Utility trench TIN")

    dxf_path = os.path.join(out_dir, f"{stem}_trench.dxf")
    write_lines_dxf(dxf_path, all_breaklines)

    xlsx_path = os.path.join(out_dir, f"{stem}_trench.xlsx")
    _write_trench_excel(xlsx_path, checks, takeoffs, clearances)

    pdf_path = os.path.join(out_dir, f"{stem}_trench.pdf")
    _write_trench_pdf(pdf_path, checks, takeoffs, tpl, all_breaklines,
                      title=title or f"Utility Cover, Grade & Trench Takeoff — {stem}")

    summary = {
        "n_pipes": len(pipes),
        "total_length_m": sum(t["length_m"] for t in takeoffs),
        "total_excavation_m3": sum(t["excavation_m3"] for t in takeoffs),
        "total_pipe_displacement_m3": sum(t["pipe_displacement_m3"] for t in takeoffs),
        "total_net_backfill_m3": sum(t["net_backfill_m3"] for t in takeoffs),
        "total_cover_fails": sum(c["n_cover_fail"] for c in checks),
        "total_grade_fails": sum(c["n_grade_fail"] for c in checks),
        "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL",
        "pipes": [
            {k: v for k, v in c.items() if not k.startswith("_") and k not in ("stations", "segments")}
            for c in checks
        ],
        "takeoffs": [
            {k: v for k, v in t.items() if not k.startswith("_")}
            for t in takeoffs
        ],
        "clearances": clearances,
    }
    json_path = os.path.join(out_dir, f"{stem}_trench.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    paths = {"pdf": pdf_path, "xlsx": xlsx_path, "xml": xml_path, "dxf": dxf_path, "json": json_path}
    return summary, paths
