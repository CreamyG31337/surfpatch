"""2D/3D Compass (Bowditch) traverse adjustment & closure report (TBC Adjust Traverse equivalent).

    python -m surfpatch traverse LEGS.csv --start N,E,Z [--close N,E,Z] --out DIR [--name STEM]

Input CSV columns (header required, case-insensitive):
    to, azimuth (or bearing), hd (horizontal distance m), dz (optional vertical diff m)

Computes raw traverse coordinates, linear misclosure (dN, dE, dZ, horizontal misclosure, precision ratio
1 : X,XXX), applies Compass (Bowditch) adjustment proportional to cumulative leg length, and writes:
    <stem>_traverse.pdf      11x17 landscape traverse plan + misclosure KPI + adjusted coordinate table
    <stem>_adjusted.csv      adjusted PNEZD coordinates
    <stem>_traverse.json     closure summary and per-leg adjustment table
"""
from __future__ import annotations

import csv
import json
import math
import os

import numpy as np

from .linework import fmt_az, parse_bearing, write_pnezd


def adjust_traverse(
    legs: list[dict],
    start: tuple[float, float, float],
    close_target: tuple[float, float, float] | None = None,
    start_id: str = "START",
) -> dict:
    """Run Compass (Bowditch) adjustment on a list of traverse legs `[{'to', 'az_deg', 'hd', 'dz'}, ...]`.

    If `close_target` is None, assumes a closed loop returning to `start`.
    """
    if len(legs) < 2:
        raise ValueError("traverse requires at least 2 legs")

    target = start if close_target is None else close_target
    n_cur, e_cur, z_cur = float(start[0]), float(start[1]), float(start[2])

    raw_pts = [(start_id, n_cur, e_cur, z_cur)]
    cum_len = [0.0]
    tot_len = 0.0
    parsed_legs = []

    for lg in legs:
        az = float(lg["az_deg"]) if "az_deg" in lg else parse_bearing(lg.get("azimuth", lg.get("bearing", 0.0)))
        hd = float(lg["hd"])
        dz = float(lg.get("dz", 0.0) or 0.0)
        rad = math.radians(az)
        dn = hd * math.cos(rad)
        de = hd * math.sin(rad)
        n_cur += dn
        e_cur += de
        z_cur += dz
        tot_len += hd
        raw_pts.append((str(lg["to"]), n_cur, e_cur, z_cur))
        cum_len.append(tot_len)
        parsed_legs.append({"to": str(lg["to"]), "az_deg": az, "hd": hd, "dn": dn, "de": de, "dz": dz})

    if tot_len <= 1e-9:
        raise ValueError("total traverse length is zero")

    # Misclosure = observed_end - known_target (correction = -misclosure)
    err_n = n_cur - float(target[0])
    err_e = e_cur - float(target[1])
    err_z = z_cur - float(target[2])
    err_h = math.hypot(err_n, err_e)
    precision_denom = (tot_len / err_h) if err_h > 1e-12 else float("inf")

    # Bowditch adjustment proportional to cumulative distance
    adj_pts = []
    for (pid, rn, re, rz), cl in zip(raw_pts, cum_len):
        frac = cl / tot_len
        cn = -err_n * frac
        ce = -err_e * frac
        cz = -err_z * frac
        adj_pts.append({
            "id": pid,
            "raw_n": rn, "raw_e": re, "raw_z": rz,
            "corr_n_mm": cn * 1000.0, "corr_e_mm": ce * 1000.0, "corr_z_mm": cz * 1000.0,
            "n": rn + cn, "e": re + ce, "z": rz + cz,
            "cum_len_m": cl,
        })

    return {
        "leg_count": len(parsed_legs),
        "total_length_m": tot_len,
        "misclosure_n_m": err_n,
        "misclosure_e_m": err_e,
        "misclosure_h_m": err_h,
        "misclosure_z_m": err_z,
        "precision_ratio": f"1 : {precision_denom:,.0f}" if math.isfinite(precision_denom) else "EXACT",
        "precision_denom": precision_denom if math.isfinite(precision_denom) else None,
        "legs": parsed_legs,
        "points": adj_pts,
    }


def read_traverse_csv(path: str) -> list[dict]:
    """Read traverse legs from a CSV with columns `to, azimuth|bearing, hd[, dz]`."""
    legs = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            norm = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in row.items() if k}
            if not norm.get("to"):
                continue
            az_raw = norm.get("azimuth") or norm.get("bearing") or norm.get("az")
            legs.append({
                "to": norm["to"],
                "az_deg": parse_bearing(az_raw),
                "hd": float(norm["hd"]),
                "dz": float(norm.get("dz") or 0.0),
            })
    return legs


def run_traverse(
    legs_csv: str,
    start: tuple[float, float, float],
    out_dir: str,
    close_target: tuple[float, float, float] | None = None,
    start_id: str = "START",
    name: str | None = None,
    title: str | None = None,
) -> dict:
    """CLI runner for `surfpatch traverse` -> 11x17 PDF, adjusted PNEZD CSV, JSON."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import maputil

    legs = read_traverse_csv(legs_csv)
    res = adjust_traverse(legs, start=start, close_target=close_target, start_id=start_id)

    stem = name or os.path.splitext(os.path.basename(legs_csv))[0]
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{stem}_adjusted.csv")
    json_path = os.path.join(out_dir, f"{stem}_traverse.json")
    pdf_path = os.path.join(out_dir, f"{stem}_traverse.pdf")

    write_pnezd(csv_path, [(p["id"], p["n"], p["e"], p["z"], "TRAV_ADJ") for p in res["points"]])
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    # 11x17 landscape traverse plan + adjusted coordinate table
    pts = res["points"]
    rn = [p["raw_n"] for p in pts]
    re = [p["raw_e"] for p in pts]
    an = [p["n"] for p in pts]
    ae = [p["e"] for p in pts]

    fig, (ax_map, ax_tbl) = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(left=0.05, right=0.96, top=0.86, bottom=0.08, wspace=0.14)

    ax_map.plot(re, rn, color="#adb5bd", linewidth=1.2, linestyle="--", label="Raw traverse")
    ax_map.plot(ae, an, color="#1f5aa6", linewidth=2.0, marker="o", markersize=5, label="Adjusted (Bowditch)")
    for p in pts:
        ax_map.annotate(p["id"], (p["e"], p["n"]), xytext=(5, 5), textcoords="offset points", fontsize=8.5, fontweight="bold")
    ax_map.set_aspect("equal", adjustable="datalim")
    maputil.coord_grid(ax_map)
    maputil.scale_bar(ax_map)
    maputil.north_arrow(ax_map)
    ax_map.legend(loc="lower left", fontsize=9)
    ax_map.set_title(f"Traverse Plan ({res['leg_count']} legs, {res['total_length_m']:.2f} m)", fontsize=11, fontweight="bold")

    ax_tbl.axis("off")
    rows = [
        [p["id"], f"{p['n']:.4f}", f"{p['e']:.4f}", f"{p['z']:.4f}", f"{p['corr_n_mm']:+.1f}", f"{p['corr_e_mm']:+.1f}"]
        for p in pts[:28]
    ]
    tbl = ax_tbl.table(
        cellText=rows,
        colLabels=["Point", "Adj N (m)", "Adj E (m)", "Adj Z (m)", "cN (mm)", "cE (mm)"],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 1.35)

    banner = (
        f"Total Length {res['total_length_m']:.3f} m | Linear Misclosure {res['misclosure_h_m']*1000:.1f} mm "
        f"(dN {res['misclosure_n_m']*1000:+.1f}, dE {res['misclosure_e_m']*1000:+.1f}, dZ {res['misclosure_z_m']*1000:+.1f} mm) | "
        f"Precision {res['precision_ratio']}"
    )
    fig.suptitle(title or f"Bowditch Traverse Adjustment — {stem}", fontsize=14, fontweight="bold", y=0.96)
    fig.text(0.5, 0.91, banner, ha="center", fontsize=10, color="#333333",
             bbox={"facecolor": "#f1f3f5", "edgecolor": "#ced4da", "pad": 5})
    fig.savefig(pdf_path, dpi=150)
    plt.close(fig)

    return {**res, "csv": csv_path, "json": json_path, "pdf": pdf_path}
