"""Slope analysis map & area-by-slope-range report (replaces Cyclone 3DR SlopeAnalysis & RPS rps-305).

    python -m surfpatch slopes SURFACE --out DIR [--unit deg|pct] [--breaks 5,15,30,45] [--boundary DXF]

Computes exact per-triangle slope (degrees, percent grade, and H:V ratio), aspect azimuth, and both
2D plan area and 3D surface area grouped into slope bands.

Outputs:
    <stem>_slopes.pdf    11x17 landscape color-coded slope map + area-by-slope-range summary table
    <stem>_slopes.csv    band breakdown (plan area m2, 3D surface area m2, % of total, triangle count)
    <stem>_slopes.json   overall stats (min/mean/P95/max slope, area totals, band table)
"""
from __future__ import annotations

import csv
import json
import math
import os

import numpy as np

from .linework import read_ground, read_lines

DEFAULT_DEG_BREAKS = [2.0, 5.0, 15.0, 30.0, 45.0]
DEFAULT_PCT_BREAKS = [2.0, 5.0, 10.0, 25.0, 50.0]
BAND_COLORS = ["#2b8a3e", "#74b816", "#f59f00", "#e8590c", "#c92a2a", "#7048e8", "#495057"]


def face_slopes(P: np.ndarray, F: np.ndarray) -> dict:
    """Compute exact per-face slope (deg, pct), aspect (deg CW from N), plan area, and 3D area."""
    P = np.asarray(P, float)
    F = np.asarray(F, int)
    if len(F) == 0:
        raise ValueError("TIN has no faces")

    v0 = P[F[:, 0]]
    v1 = P[F[:, 1]]
    v2 = P[F[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    # Cross product in (N, E, Z) coordinates -> normal (nn, ne, nz)
    nrm = np.cross(e1, e2)
    n_len = np.linalg.norm(nrm, axis=1)
    area_3d = 0.5 * n_len

    # Orient normals upward (nz >= 0)
    flip = nrm[:, 2] < 0
    nrm[flip] = -nrm[flip]

    area_2d = 0.5 * np.abs(nrm[:, 2])
    horiz = np.hypot(nrm[:, 0], nrm[:, 1])
    nz = np.maximum(nrm[:, 2], 0.0)

    # Slope angle from horizontal: atan2(horiz, nz)
    slope_rad = np.arctan2(horiz, nz)
    slope_deg = np.degrees(slope_rad)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope_pct = np.where(nz > 1e-9, (horiz / nz) * 100.0, np.inf)

    # Downslope aspect azimuth (clockwise from North): horizontal component of upward normal points downslope!
    aspect_deg = np.degrees(np.arctan2(nrm[:, 1], nrm[:, 0])) % 360.0
    centroids = (v0 + v1 + v2) / 3.0

    return {
        "slope_deg": slope_deg,
        "slope_pct": slope_pct,
        "aspect_deg": aspect_deg,
        "area_2d": area_2d,
        "area_3d": area_3d,
        "centroids": centroids,
    }


def analyze_slopes(
    P: np.ndarray,
    F: np.ndarray,
    breaks: list[float] | None = None,
    unit: str = "deg",
    boundary_pts: np.ndarray | None = None,
) -> dict:
    """Compute slope statistics and area-by-slope-range table on a TIN (P, F)."""
    u = unit.lower()
    if u not in ("deg", "pct"):
        raise ValueError(f"unit must be 'deg' or 'pct', got {unit!r}")

    fs = face_slopes(P, F)
    keep = fs["area_3d"] > 1e-12
    if boundary_pts is not None and len(boundary_pts) >= 3:
        from matplotlib.path import Path as MplPath
        poly = np.asarray(boundary_pts, float)[:, [1, 0]]
        cent_en = fs["centroids"][:, [1, 0]]
        keep &= MplPath(poly).contains_points(cent_en)

    if not keep.any():
        raise ValueError("no valid triangles inside boundary")

    vals = fs["slope_deg"][keep] if u == "deg" else fs["slope_pct"][keep]
    a2 = fs["area_2d"][keep]
    a3 = fs["area_3d"][keep]
    tot_2d = float(a2.sum())
    tot_3d = float(a3.sum())

    if breaks is None:
        b = list(DEFAULT_DEG_BREAKS if u == "deg" else DEFAULT_PCT_BREAKS)
    else:
        b = sorted(float(x) for x in breaks)

    edges = [0.0] + b + [float("inf")]
    bands = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            m = vals >= lo
            label = f">= {lo:g}{' deg' if u == 'deg' else '%'}"
        else:
            m = (vals >= lo) & (vals < hi)
            label = f"{lo:g} - {hi:g}{' deg' if u == 'deg' else '%'}"
        b2 = float(a2[m].sum())
        b3 = float(a3[m].sum())
        bands.append({
            "label": label,
            "lo": lo,
            "hi": None if math.isinf(hi) else hi,
            "color": BAND_COLORS[i % len(BAND_COLORS)],
            "faces": int(m.sum()),
            "plan_area_m2": b2,
            "surface_area_m2": b3,
            "pct_plan": 100.0 * b2 / tot_2d if tot_2d > 0 else 0.0,
            "pct_surface": 100.0 * b3 / tot_3d if tot_3d > 0 else 0.0,
        })

    # Area-weighted mean slope (finite values only)
    fin = np.isfinite(vals)
    w_mean = float(np.sum(vals[fin] * a3[fin]) / np.sum(a3[fin])) if fin.any() else float("nan")
    p95 = float(np.percentile(vals[fin], 95)) if fin.any() else float("nan")
    vmax = float(np.max(vals[fin])) if fin.any() else float("nan")
    vmin = float(np.min(vals[fin])) if fin.any() else float("nan")

    return {
        "unit": u,
        "breaks": b,
        "face_count": int(keep.sum()),
        "plan_area_m2": tot_2d,
        "surface_area_m2": tot_3d,
        "min_slope": vmin,
        "mean_slope": w_mean,
        "p95_slope": p95,
        "max_slope": vmax,
        "bands": bands,
        "_keep": keep,
        "_vals": fs["slope_deg"] if u == "deg" else fs["slope_pct"],
    }


def run_slopes(
    surface_path: str,
    out_dir: str,
    unit: str = "deg",
    breaks: list[float] | None = None,
    boundary_path: str | None = None,
    surface_name: str | None = None,
    name: str | None = None,
    title: str | None = None,
) -> dict:
    """CLI runner for `surfpatch slopes` -> 11x17 PDF, CSV, JSON."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.tri import Triangulation
    from . import maputil

    P, F = read_ground(surface_path, name=surface_name)
    b_pts = None
    if boundary_path:
        bl = read_lines(boundary_path)
        if not bl:
            raise ValueError(f"no boundary polygon in {boundary_path}")
        b_pts = bl[0].ring()

    res = analyze_slopes(P, F, breaks=breaks, unit=unit, boundary_pts=b_pts)
    stem = name or os.path.splitext(os.path.basename(surface_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, f"{stem}_slopes.pdf")
    csv_path = os.path.join(out_dir, f"{stem}_slopes.csv")
    json_path = os.path.join(out_dir, f"{stem}_slopes.json")

    summary = {k: v for k, v in res.items() if not k.startswith("_")}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["band", "faces", "plan_area_m2", "pct_plan", "surface_area_m2", "pct_surface"])
        for b in res["bands"]:
            w.writerow([
                b["label"], b["faces"],
                f"{b['plan_area_m2']:.2f}", f"{b['pct_plan']:.2f}",
                f"{b['surface_area_m2']:.2f}", f"{b['pct_surface']:.2f}",
            ])
        w.writerow([
            "TOTAL", res["face_count"],
            f"{res['plan_area_m2']:.2f}", "100.00",
            f"{res['surface_area_m2']:.2f}", "100.00",
        ])

    # 11x17 landscape slope map + band area table
    keep = res["_keep"]
    vals_keep = np.nan_to_num(res["_vals"][keep], posinf=1e6)
    F_keep = F[keep]
    tri = Triangulation(P[:, 1], P[:, 0], F_keep)

    colors = [b["color"] for b in res["bands"]]
    cmap = ListedColormap(colors)
    bounds = [0.0] + res["breaks"] + [max(float(np.max(vals_keep)) + 1.0, res["breaks"][-1] + 10.0)]
    norm = BoundaryNorm(bounds, cmap.N)

    fig, (ax_map, ax_tbl) = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.subplots_adjust(left=0.05, right=0.96, top=0.87, bottom=0.08, wspace=0.14)

    tpc = ax_map.tripcolor(tri, facecolors=vals_keep, cmap=cmap, norm=norm, edgecolors="none")
    ax_map.set_aspect("equal", adjustable="datalim")
    maputil.coord_grid(ax_map)
    maputil.scale_bar(ax_map)
    maputil.north_arrow(ax_map)
    u_lbl = "deg" if unit == "deg" else "%"
    ax_map.set_title(f"Slope Map ({u_lbl}) — {res['face_count']:,} triangles", fontsize=11, fontweight="bold")

    ax_tbl.axis("off")
    rows = [
        [b["label"], f"{b['plan_area_m2']:,.1f}", f"{b['pct_plan']:.1f}%", f"{b['surface_area_m2']:,.1f}"]
        for b in res["bands"]
    ]
    rows.append(["TOTAL", f"{res['plan_area_m2']:,.1f}", "100.0%", f"{res['surface_area_m2']:,.1f}"])
    tbl = ax_tbl.table(
        cellText=rows,
        colLabels=["Slope Band", "Plan (m2)", "% Plan", "3D Surf (m2)"],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.65)
    # Color swatch on the first column
    for bi, b in enumerate(res["bands"], start=1):
        cell_obj = tbl[(bi, 0)]
        cell_obj.set_facecolor(b["color"])
        cell_obj.get_text().set_color("white")
        cell_obj.get_text().set_fontweight("bold")

    sub = (
        f"Plan Area {res['plan_area_m2']:,.1f} m2 | 3D Surface Area {res['surface_area_m2']:,.1f} m2 | "
        f"Mean {res['mean_slope']:.1f} {u_lbl} | P95 {res['p95_slope']:.1f} {u_lbl} | Max {res['max_slope']:.1f} {u_lbl}"
    )
    fig.suptitle(title or f"Slope Analysis — {stem}", fontsize=14, fontweight="bold", y=0.96)
    fig.text(0.5, 0.91, sub, ha="center", fontsize=10, color="#333333")
    fig.savefig(pdf_path, dpi=150)
    plt.close(fig)

    return {**summary, "pdf": pdf_path, "csv": csv_path, "json": json_path}
