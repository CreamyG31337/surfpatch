"""2.5D / 3D point-to-surface deviation inspection map (Cyclone 3DR / TBC Surface Inspection equivalent).

    python -m surfpatch devmap INPUT SURFACE --out DIR [--mode vertical|3d] [--tol-mm 25]

Compares surveyed shots CSV, DXF POINTs, or a LAS/LAZ point cloud against any LandXML TIN or DXF mesh:
- `vertical` (default): `dz = z_pt - z_tin` (+ = proud / high, - = low / over-excavated)
- `3d`: exact 3D Euclidean distance to the nearest triangle (unsigned magnitude with sign from vertical offset)

Outputs:
    <stem>_devmap.pdf     11x17 landscape deviation heatmap + histogram + KPI banner
    <stem>_outliers.csv   all points exceeding +/- tol_mm
    <stem>_outliers.dxf   3D POINTs split into DEV_HIGH / DEV_LOW layers
    <stem>_devmap.json    summary metrics (count, valid, min/max/mean/RMS/P95, % in spec)
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

from .cloudgeom import read_cloud_nez
from .compare import Sampler
from .linework import read_ground, write_lines_dxf


def compute_devmap(
    pts: np.ndarray,
    P_tin: np.ndarray,
    F_tin: np.ndarray,
    mode: str = "vertical",
    tol_mm: float = 25.0,
) -> dict:
    """Compute signed deviation (mm) of `(n, 3)` `(N, E, Z)` points against TIN `(P_tin, F_tin)`."""
    P = np.asarray(pts, float)
    P_tin = np.asarray(P_tin, float)
    F_tin = np.asarray(F_tin, int)

    m = mode.lower()
    if m == "vertical":
        sampler = Sampler(P_tin, F_tin)
        z_s = sampler(P[:, 1], P[:, 0])
        dev_m = P[:, 2] - z_s
    elif m == "3d":
        from rxlkit.tin import distance as tin_distance
        sampler = Sampler(P_tin, F_tin)
        z_s = sampler(P[:, 1], P[:, 0])
        dev_m = np.full(len(P), np.nan, dtype=float)
        for i, pt in enumerate(P):
            d3 = float(tin_distance(P_tin, F_tin, pt))
            sgn = -1.0 if (np.isfinite(z_s[i]) and pt[2] < z_s[i]) else 1.0
            dev_m[i] = sgn * d3
    else:
        raise ValueError(f"mode must be 'vertical' or '3d', got {mode!r}")

    dev_mm = dev_m * 1000.0
    valid = np.isfinite(dev_mm)
    if not valid.any():
        raise ValueError("no input points fell on the reference surface")

    v = dev_mm[valid]
    in_tol = valid & (np.abs(dev_mm) <= tol_mm)
    high = valid & (dev_mm > tol_mm)
    low = valid & (dev_mm < -tol_mm)

    return {
        "mode": m,
        "tol_mm": float(tol_mm),
        "total_points": int(len(P)),
        "valid_points": int(valid.sum()),
        "min_mm": float(np.min(v)),
        "max_mm": float(np.max(v)),
        "mean_mm": float(np.mean(v)),
        "rms_mm": float(np.sqrt(np.mean(v ** 2))),
        "p95_abs_mm": float(np.percentile(np.abs(v), 95)),
        "pct_in_tol": float(100.0 * in_tol.sum() / valid.sum()),
        "high_count": int(high.sum()),
        "low_count": int(low.sum()),
        "_dev_mm": dev_mm,
        "_valid": valid,
        "_high": high,
        "_low": low,
    }


def run_devmap(
    input_path: str,
    surface_path: str,
    out_dir: str,
    mode: str = "vertical",
    tol_mm: float = 25.0,
    surface_name: str | None = None,
    name: str | None = None,
    title: str | None = None,
) -> dict:
    """CLI runner for `surfpatch devmap` -> 11x17 PDF, outliers CSV, outliers DXF, JSON."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import maputil

    pts = read_cloud_nez(input_path)
    P_tin, F_tin = read_ground(surface_path, name=surface_name)
    res = compute_devmap(pts, P_tin, F_tin, mode=mode, tol_mm=tol_mm)

    stem = name or os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, f"{stem}_devmap.pdf")
    csv_path = os.path.join(out_dir, f"{stem}_outliers.csv")
    dxf_path = os.path.join(out_dir, f"{stem}_outliers.dxf")
    json_path = os.path.join(out_dir, f"{stem}_devmap.json")

    summary = {k: v for k, v in res.items() if not k.startswith("_")}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    dev_mm = res["_dev_mm"]
    out_mask = res["_high"] | res["_low"]
    dxf_pts = []
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "n", "e", "z", "dev_mm", "flag"])
        for i in np.nonzero(out_mask)[0]:
            flag = "HIGH" if res["_high"][i] else "LOW"
            p = pts[i]
            w.writerow([int(i + 1), f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}", f"{dev_mm[i]:+.1f}", flag])
            dxf_pts.append((f"OUT_{i+1}_{dev_mm[i]:+.0f}mm", float(p[0]), float(p[1]), float(p[2]), f"DEV_{flag}"))
    write_lines_dxf(dxf_path, [], points=dxf_pts[:5000])

    # 11x17 landscape heatmap + histogram
    valid = res["_valid"]
    pv = pts[valid]
    dv = dev_mm[valid]
    vmax = max(tol_mm * 1.5, float(np.percentile(np.abs(dv), 98)), 5.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.6, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.96, top=0.86, bottom=0.09, wspace=0.20)

    sc = ax1.scatter(pv[:, 1], pv[:, 0], c=dv, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=10, alpha=0.85)
    ax1.set_aspect("equal", adjustable="datalim")
    maputil.coord_grid(ax1)
    maputil.scale_bar(ax1)
    maputil.north_arrow(ax1)
    cb = fig.colorbar(sc, ax=ax1, fraction=0.04, pad=0.02)
    cb.set_label(f"Signed {mode.title()} Deviation (mm)")
    ax1.set_title("Surface Deviation Plan (+ High / - Low)", fontsize=11, fontweight="bold")

    ax2.hist(dv, bins=40, color="#1f5aa6", alpha=0.82, edgecolor="white")
    ax2.axvline(0.0, color="#222222", linewidth=1.0)
    ax2.axvline(tol_mm, color="#c92a2a", linewidth=1.1, linestyle="--", label=f"+/- {tol_mm:g} mm tol")
    ax2.axvline(-tol_mm, color="#c92a2a", linewidth=1.1, linestyle="--")
    ax2.set_xlabel("Signed Deviation (mm)")
    ax2.set_ylabel("Point Count")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=9)
    ax2.set_title("Deviation Distribution", fontsize=11, fontweight="bold")

    banner = (
        f"Valid {res['valid_points']:,}/{res['total_points']:,} | Mean {res['mean_mm']:+.1f} mm | "
        f"RMS {res['rms_mm']:.1f} mm | P95 {res['p95_abs_mm']:.1f} mm | "
        f"In Tol {res['pct_in_tol']:.1f}% (+/-{tol_mm:g} mm) | High {res['high_count']:,} | Low {res['low_count']:,}"
    )
    fig.suptitle(title or f"Surface Inspection Map — {stem}", fontsize=14, fontweight="bold", y=0.96)
    fig.text(0.5, 0.91, banner, ha="center", fontsize=9.8, color="#333333",
             bbox={"facecolor": "#f1f3f5", "edgecolor": "#ced4da", "pad": 5})
    fig.savefig(pdf_path, dpi=150)
    plt.close(fig)

    return {**summary, "pdf": pdf_path, "csv": csv_path, "dxf": dxf_path, "json": json_path}
