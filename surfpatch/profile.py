"""Longitudinal profile sheet along an alignment or polyline (TBC / Civil 3D Profile View equivalent).

    python -m surfpatch profile ALIGNMENT SURFACE_A [SURFACE_B ...] --out DIR [--step 1.0] [--offset 0.0]

Supports `.rxl`, LandXML `<Alignment>`, or DXF/LandXML polylines, and compares 1 or more LandXML TINs,
DXF meshes, or point clouds. Computes grades (%), high/low points, and cut/fill depth vs. the first surface.

Outputs:
    <stem>_profile.pdf   11x17 landscape profile sheet (station grid, cut/fill shading, grade/depth KPIs)
    <stem>_profile.csv   station, sta_text, N, E, elevations, grade %, cut/fill depth
    <stem>_profile.dxf   3D profile polylines on per-surface layers
"""
from __future__ import annotations

import csv
import math
import os

import numpy as np

from rxlkit.stations import fmt_sta
from .linework import Line, write_lines_dxf
from .sections import _SectionSource, _xy_at, load_path


def extract_profile(
    aln,
    sources: list[_SectionSource],
    step: float = 1.0,
    offset: float = 0.0,
    sta_range: tuple[float, float] | None = None,
) -> dict:
    """Sample one or more `_SectionSource` objects along `aln` at constant `offset` every `step` m."""
    if sta_range is not None:
        s0, s1 = float(sta_range[0]), float(sta_range[1])
    else:
        s0 = float(getattr(aln, "start_station", getattr(aln, "s", [0.0])[0]))
        s1 = float(getattr(aln, "end_station", getattr(aln, "s", [0.0])[-1]))

    n_pts = max(2, int(math.floor((s1 - s0) / step + 1e-9)) + 1)
    stations = np.array([round(s0 + i * step, 6) for i in range(n_pts)], float)
    xy = [_xy_at(aln, float(s), float(offset)) for s in stations]
    ns = np.array([p[0] for p in xy], float)
    es = np.array([p[1] for p in xy], float)

    profiles = []
    for src in sources:
        zs = src.sample(ns, es, stations)
        ok = np.isfinite(zs)
        grade_pct = np.full(len(stations), np.nan)
        if len(stations) >= 2:
            ds = np.diff(stations)
            dz = np.diff(zs)
            g = np.where(ds > 1e-9, (dz / ds) * 100.0, np.nan)
            grade_pct[:-1] = g
            grade_pct[-1] = g[-1]
        profiles.append({
            "label": src.label,
            "z": zs,
            "grade_pct": grade_pct,
            "z_min": float(np.nanmin(zs)) if ok.any() else float("nan"),
            "z_max": float(np.nanmax(zs)) if ok.any() else float("nan"),
            "valid": int(ok.sum()),
        })

    return {"stations": stations, "ns": ns, "es": es, "offset": offset, "profiles": profiles}


def run_profile(
    alignment_path: str,
    surface_paths: list[str],
    out_dir: str,
    step: float = 1.0,
    offset: float = 0.0,
    sta_range: tuple[float, float] | None = None,
    labels: list[str] | None = None,
    half_thick: float = 0.25,
    name: str | None = None,
    title: str | None = None,
) -> dict:
    """CLI runner for `surfpatch profile` -> 11x17 PDF, CSV, 3D DXF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    aln = load_path(alignment_path)
    srcs = []
    for i, sp in enumerate(surface_paths):
        lbl = labels[i] if (labels and i < len(labels)) else os.path.splitext(os.path.basename(sp))[0]
        srcs.append(_SectionSource(sp, lbl, half_thick=half_thick))

    res = extract_profile(aln, srcs, step=step, offset=offset, sta_range=sta_range)
    stations, ns, es = res["stations"], res["ns"], res["es"]
    profs = res["profiles"]

    stem = name or f"{profs[0]['label']}_profile"
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, f"{stem}_profile.pdf")
    csv_path = os.path.join(out_dir, f"{stem}_profile.csv")
    dxf_path = os.path.join(out_dir, f"{stem}_profile.dxf")

    # CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        hdr = ["station", "sta_text", "n", "e"] + [f"z_{p['label']}" for p in profs] + ["grade_0_pct"]
        if len(profs) >= 2:
            hdr.append("dz_1_minus_0")
        w.writerow(hdr)
        for i in range(len(stations)):
            row = [f"{stations[i]:.3f}", fmt_sta(float(stations[i])), f"{ns[i]:.4f}", f"{es[i]:.4f}"]
            for p in profs:
                zv = p["z"][i]
                row.append("" if not np.isfinite(zv) else f"{zv:.4f}")
            gv = profs[0]["grade_pct"][i]
            row.append("" if not np.isfinite(gv) else f"{gv:+.2f}")
            if len(profs) >= 2:
                dv = profs[1]["z"][i] - profs[0]["z"][i]
                row.append("" if not np.isfinite(dv) else f"{dv:+.4f}")
            w.writerow(row)

    # 3D DXF
    dxf_lines = []
    for p in profs:
        ok = np.isfinite(p["z"])
        if ok.sum() >= 2:
            dxf_lines.append(Line(
                name=f"PROF_{p['label']}",
                pts=np.column_stack([ns[ok], es[ok], p["z"][ok]]),
                layer=f"PROF_{p['label']}",
            ))
    write_lines_dxf(dxf_path, dxf_lines)

    # 11x17 landscape profile sheet
    fig, ax = plt.subplots(figsize=(17, 11))
    fig.subplots_adjust(left=0.06, right=0.96, top=0.86, bottom=0.10)
    palette = ["#1f5aa6", "#d9480f", "#2b8a3e", "#7048e8", "#e8590c"]
    for idx, p in enumerate(profs):
        ax.plot(stations, p["z"], color=palette[idx % len(palette)], linewidth=2.0 if idx == 0 else 1.6,
                linestyle="-" if idx == 0 else "--", label=f"{p['label']} ({p['z_min']:.2f}..{p['z_max']:.2f} m)")

    banner_parts = [f"Stations {fmt_sta(float(stations[0]))} to {fmt_sta(float(stations[-1]))}", f"Offset {offset:+.2f} m"]
    if len(profs) >= 2:
        za, zb = profs[0]["z"], profs[1]["z"]
        ok = np.isfinite(za) & np.isfinite(zb)
        if ok.any():
            ax.fill_between(stations, za, zb, where=ok & (zb >= za), color="#2b8a3e", alpha=0.22, interpolate=True, label="Fill (+)")
            ax.fill_between(stations, za, zb, where=ok & (zb < za), color="#c92a2a", alpha=0.22, interpolate=True, label="Cut (-)")
            dv = zb[ok] - za[ok]
            banner_parts.append(f"dZ ({profs[1]['label']} - {profs[0]['label']}): min {float(np.min(dv)):+.3f} m, max {float(np.max(dv)):+.3f} m")

    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt_sta(x)))
    ax.set_xlabel("Station")
    ax.set_ylabel("Elevation (m)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=9.5)

    fig.suptitle(title or f"Longitudinal Profile — {stem}", fontsize=14, fontweight="bold", y=0.96)
    fig.text(0.5, 0.91, " | ".join(banner_parts), ha="center", fontsize=10, color="#333333",
             bbox={"facecolor": "#f1f3f5", "edgecolor": "#ced4da", "pad": 5})
    fig.savefig(pdf_path, dpi=150)
    plt.close(fig)

    summary = {"station_count": len(stations), "offset_m": offset, "pdf": pdf_path, "csv": csv_path, "dxf": dxf_path}
    if len(profs) >= 2:
        ok = np.isfinite(profs[0]["z"]) & np.isfinite(profs[1]["z"])
        if ok.any():
            dv = profs[1]["z"][ok] - profs[0]["z"][ok]
            summary["min_dz_m"] = float(np.min(dv))
            summary["max_dz_m"] = float(np.max(dv))
    return summary
