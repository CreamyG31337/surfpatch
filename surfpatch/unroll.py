"""Tubular / shaft / tunnel / penstock point cloud unrolling & radial deviation inspection.

Replaces Cyclone 3DR `SSurveying.UnrollCloud` / `FlattenCylindricCloud`:

    python -m surfpatch unroll CLOUD --out DIR [--radius R] [--axis vertical|horizontal] [--tol-mm 25]

Fits a 3D cylinder (via `cloudgeom.fit_cylinder`) and unrolls every point into:
- `station_m`: distance along the cylinder axis from the start end
- `angle_deg`: circumference angle [0, 360) deg (clockwise from North for vertical shafts, or from top/crown for horizontal pipes/tunnels)
- `arc_m`: unrolled circumferential arc length `R_ref * radians(angle_deg)`
- `radial_dev_mm`: `(r_i - R_ref) * 1000` (+ = overbreak / outside design radius, - = underbreak / proud inside)

Outputs:
    <stem>_unroll.pdf    11x17 landscape unrolled radial deviation map + histogram + KPI banner
    <stem>_unroll.csv    unrolled point table (station, angle, arc, radius, radial_dev_mm, n, e, z)
    <stem>_unroll.json   summary stats (axis, fitted/design radius, RMS, P95, overbreak/underbreak %)
"""
from __future__ import annotations

import csv
import json
import math
import os

import numpy as np

from .cloudgeom import _orthonormal_basis, fit_cylinder, read_cloud_nez


def unroll_cylinder_cloud(
    pts: np.ndarray,
    design_radius: float | None = None,
    axis_hint: str | np.ndarray | None = None,
    tol_mm: float = 25.0,
) -> dict:
    """Fit a cylinder to `(n, 3)` `(N, E, Z)` points and unroll into `(station, angle, arc, radial_dev_mm)`."""
    P = np.asarray(pts, float)
    P = P[np.all(np.isfinite(P), axis=1)]
    cyl = fit_cylinder(P, axis_hint=axis_hint)

    axis = np.array(cyl["axis"], float)
    c0 = np.array(cyl["center_start"], float)
    R_fit = float(cyl["radius_m"])
    R_ref = float(design_radius) if design_radius is not None else R_fit

    # Choose zero-angle reference vector `u_ref` perpendicular to `axis`:
    # - Vertical shaft (|axis_z| > 0.7): u_ref = North projected perp to axis, v_ref = East (CW from N)
    # - Horizontal tunnel/pipe: u_ref = Up (+Z) projected perp to axis (0 deg = crown/top)
    if abs(axis[2]) > 0.7:
        ref_dir = np.array([1.0, 0.0, 0.0])  # North
    else:
        ref_dir = np.array([0.0, 0.0, 1.0])  # Up (crown)
    u_ref = ref_dir - np.dot(ref_dir, axis) * axis
    if np.linalg.norm(u_ref) < 1e-6:
        u_ref, v_ref = _orthonormal_basis(axis)
    else:
        u_ref /= np.linalg.norm(u_ref)
        v_ref = np.cross(axis, u_ref)
        # For vertical shaft pointing +Z, cross(Z, N) = +E in (N, E, Z)?
        # In (N, E, Z): N=(1,0,0), E=(0,1,0), Z=(0,0,1) -> cross(Z, N) = (0, 1, 0) = +E!
        # Wait: standard right-hand cross of (0,0,1) x (1,0,0) = (0,1,0) = East! So atan2(v, u) is CW from North!
        v_ref /= np.linalg.norm(v_ref)

    d = P - c0[None, :]
    station = d @ axis
    cu = d @ u_ref
    cv = d @ v_ref
    r_i = np.hypot(cu, cv)
    angle_deg = np.degrees(np.arctan2(cv, cu)) % 360.0
    arc_m = R_ref * np.radians(angle_deg)
    dev_mm = (r_i - R_ref) * 1000.0

    in_tol = np.abs(dev_mm) <= tol_mm
    over = dev_mm > tol_mm
    under = dev_mm < -tol_mm

    return {
        "count": int(len(P)),
        "fitted_radius_m": R_fit,
        "design_radius_m": R_ref,
        "length_m": float(cyl["length_m"]),
        "tilt_from_vertical_deg": float(cyl["tilt_from_vertical_deg"]),
        "center_start": cyl["center_start"],
        "center_end": cyl["center_end"],
        "axis": cyl["axis"],
        "tol_mm": float(tol_mm),
        "rms_mm": float(np.sqrt(np.mean(dev_mm ** 2))),
        "p95_abs_mm": float(np.percentile(np.abs(dev_mm), 95)),
        "min_dev_mm": float(np.min(dev_mm)),
        "max_dev_mm": float(np.max(dev_mm)),
        "pct_in_tol": float(100.0 * in_tol.sum() / len(P)),
        "pct_overbreak": float(100.0 * over.sum() / len(P)),
        "pct_underbreak": float(100.0 * under.sum() / len(P)),
        "_pts": P,
        "_station": station,
        "_angle_deg": angle_deg,
        "_arc_m": arc_m,
        "_r": r_i,
        "_dev_mm": dev_mm,
    }


def run_unroll(
    input_path: str,
    out_dir: str,
    design_radius: float | None = None,
    axis_hint: str | None = None,
    tol_mm: float = 25.0,
    name: str | None = None,
    title: str | None = None,
) -> dict:
    """CLI runner for `surfpatch unroll` -> 11x17 PDF, CSV, JSON."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = read_cloud_nez(input_path)
    res = unroll_cylinder_cloud(P, design_radius=design_radius, axis_hint=axis_hint, tol_mm=tol_mm)
    stem = name or os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, f"{stem}_unroll.pdf")
    csv_path = os.path.join(out_dir, f"{stem}_unroll.csv")
    json_path = os.path.join(out_dir, f"{stem}_unroll.json")

    summary = {k: v for k, v in res.items() if not k.startswith("_")}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["station_m", "angle_deg", "arc_m", "radius_m", "radial_dev_mm", "n", "e", "z"])
        for s, a, ar, r, dv, p in zip(
            res["_station"], res["_angle_deg"], res["_arc_m"], res["_r"], res["_dev_mm"], res["_pts"]
        ):
            w.writerow([f"{s:.4f}", f"{a:.2f}", f"{ar:.4f}", f"{r:.4f}", f"{dv:+.2f}", f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}"])

    # 11x17 landscape unrolled radial deviation map + histogram
    dev = res["_dev_mm"]
    vmax = max(tol_mm * 1.5, float(np.percentile(np.abs(dev), 98)), 5.0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.75, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.96, top=0.86, bottom=0.09, wspace=0.20)

    sc = ax1.scatter(res["_arc_m"], res["_station"], c=dev, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=6, alpha=0.85)
    ax1.set_xlabel(f"Unrolled Circumference Arc (m) — 0..360 deg (C = {2*math.pi*res['design_radius_m']:.2f} m)")
    ax1.set_ylabel("Distance Along Axis / Station (m)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.set_title("Unrolled Radial Deviation Map (+ Overbreak / - Underbreak)", fontsize=11, fontweight="bold")
    cb = fig.colorbar(sc, ax=ax1, fraction=0.035, pad=0.02)
    cb.set_label("Radial Deviation (mm)")

    ax2.hist(dev, bins=40, color="#1f5aa6", alpha=0.82, edgecolor="white")
    ax2.axvline(0.0, color="#222222", linewidth=1.0)
    ax2.axvline(tol_mm, color="#c92a2a", linewidth=1.1, linestyle="--", label=f"+/- {tol_mm:g} mm tol")
    ax2.axvline(-tol_mm, color="#c92a2a", linewidth=1.1, linestyle="--")
    ax2.set_xlabel("Radial Deviation (mm)")
    ax2.set_ylabel("Point Count")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=9)
    ax2.set_title("Radial Deviation Distribution", fontsize=11, fontweight="bold")

    banner = (
        f"Points {res['count']:,} | Ref R {res['design_radius_m']:.4f} m (Fit {res['fitted_radius_m']:.4f} m) | "
        f"Len {res['length_m']:.2f} m | RMS {res['rms_mm']:.1f} mm | P95 {res['p95_abs_mm']:.1f} mm | "
        f"In Tol {res['pct_in_tol']:.1f}% | Over {res['pct_overbreak']:.1f}% | Under {res['pct_underbreak']:.1f}%"
    )
    fig.suptitle(title or f"Cylindrical / Tunnel Unroll QC — {stem}", fontsize=14, fontweight="bold", y=0.96)
    fig.text(0.5, 0.91, banner, ha="center", fontsize=9.8, color="#333333",
             bbox={"facecolor": "#f1f3f5", "edgecolor": "#ced4da", "pad": 5})
    fig.savefig(pdf_path, dpi=150)
    plt.close(fig)

    return {**summary, "pdf": pdf_path, "csv": csv_path, "json": json_path}
