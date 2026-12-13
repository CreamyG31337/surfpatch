"""Field cut sheet / grade stakeout generator (replaces RPS rps-273 Corridor Cut Sheet & TBC Stakeout Report).

    python -m surfpatch cutsheet SHOTS.csv SURFACE [--alignment FILE] [--tol 0.02] --out DIR

Compares surveyed hub/stake shots against a LandXML TIN or `.rxl` corridor design, reporting:
- Point ID, Station, Offset (when alignment provided), Hub Elev, Design Elev, dZ (Hub - Design),
- Field-lath callout: `C 0.420` (hub is above design -> cut down), `F 0.185` (hub is below design -> fill up),
  or `GRADE` (within 5 mm), and PASS/FAIL status against `--tol`.

Outputs:
    <stem>_cutsheet.xlsx   print-ready Excel workbook (via sheetwrap.xlsx if installed, else openpyxl)
    <stem>_cutsheet.csv    field cut-sheet CSV
    <stem>_cutsheet.pdf    11x17 landscape plan + cut-sheet table
"""
from __future__ import annotations

import csv
import math
import os

import numpy as np

from rxlkit.stations import fmt_sta
from .compare import Sampler
from .io import read_shots
from .linework import read_ground


def format_lath(dz: float, grade_tol: float = 0.005) -> str:
    """Hub - Design: + = Cut down to design (`C 0.420`), - = Fill up to design (`F 0.185`), near 0 = `GRADE`."""
    if not math.isfinite(dz):
        return "OFF SURF"
    if abs(dz) <= grade_tol:
        return "GRADE"
    return f"C {dz:.3f}" if dz > 0 else f"F {-dz:.3f}"


def compute_cutsheet(
    shots_path: str,
    surface_path: str,
    alignment_path: str | None = None,
    surface_name: str | None = None,
    tol_m: float = 0.02,
) -> dict:
    """Compute field cut sheet rows comparing shots against a TIN or `.rxl` corridor surface."""
    sh = read_shots(shots_path)
    names, P = list(sh.name), np.asarray(sh.points, float)

    if surface_path.lower().endswith(".rxl"):
        from rxlkit.roadxml import Corridor
        from rxlkit.surfaces import channel_surface
        cor = Corridor.load(surface_path)
        s = channel_surface(cor)
        sampler = Sampler(s.points, s.faces)
        aln = cor.alignment if alignment_path is None else None
    else:
        Ps, Fs = read_ground(surface_path, name=surface_name)
        sampler = Sampler(Ps, Fs)
        aln = None

    if alignment_path:
        from .sections import load_path
        aln = load_path(alignment_path)

    z_des = sampler(P[:, 1], P[:, 0])
    rows = []
    n_pass = n_fail = n_off = 0

    for nm, pt, zd in zip(names, P, z_des):
        n_v, e_v, z_hub = float(pt[0]), float(pt[1]), float(pt[2])
        sta = off = float("nan")
        sta_str = ""
        if aln is not None and hasattr(aln, "station_offset"):
            sta, off = aln.station_offset(n_v, e_v)
            sta_str = fmt_sta(sta)
        if np.isfinite(zd):
            dz = z_hub - float(zd)  # + = hub above design -> CUT
            status = "PASS" if abs(dz) <= tol_m else "FAIL"
            if status == "PASS":
                n_pass += 1
            else:
                n_fail += 1
        else:
            dz = float("nan")
            status = "OFF_SURF"
            n_off += 1

        rows.append({
            "id": str(nm),
            "station": sta,
            "sta_text": sta_str,
            "offset": off,
            "n": n_v,
            "e": e_v,
            "z_hub": z_hub,
            "z_design": float(zd) if np.isfinite(zd) else float("nan"),
            "dz": dz,
            "lath": format_lath(dz),
            "status": status,
        })

    if aln is not None:
        rows.sort(key=lambda r: (math.isnan(r["station"]), r["station"] if not math.isnan(r["station"]) else 0.0, r["offset"] if not math.isnan(r["offset"]) else 0.0))

    return {
        "count": len(rows),
        "pass_count": n_pass,
        "fail_count": n_fail,
        "off_surface": n_off,
        "tol_m": tol_m,
        "has_alignment": aln is not None,
        "rows": rows,
    }


def run_cutsheet(
    shots_path: str,
    surface_path: str,
    out_dir: str,
    alignment_path: str | None = None,
    surface_name: str | None = None,
    tol_m: float = 0.02,
    name: str | None = None,
    title: str | None = None,
) -> dict:
    """CLI runner for `surfpatch cutsheet` -> XLSX, CSV, and 11x17 PDF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import maputil

    res = compute_cutsheet(shots_path, surface_path, alignment_path=alignment_path, surface_name=surface_name, tol_m=tol_m)
    rows = res["rows"]
    stem = name or os.path.splitext(os.path.basename(shots_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{stem}_cutsheet.csv")
    xlsx_path = os.path.join(out_dir, f"{stem}_cutsheet.xlsx")
    pdf_path = os.path.join(out_dir, f"{stem}_cutsheet.pdf")

    # CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["point", "sta_text", "offset_m", "n", "e", "hub_z", "design_z", "dz_m", "lath", "status"])
        for r in rows:
            w.writerow([
                r["id"], r["sta_text"],
                "" if math.isnan(r["offset"]) else f"{r['offset']:+.3f}",
                f"{r['n']:.4f}", f"{r['e']:.4f}", f"{r['z_hub']:.4f}",
                "" if math.isnan(r["z_design"]) else f"{r['z_design']:.4f}",
                "" if math.isnan(r["dz"]) else f"{r['dz']:+.4f}",
                r["lath"], r["status"],
            ])

    # Excel (sheetwrap.xlsx if installed, else simple openpyxl)
    try:
        from sheetwrap.xlsx import write_xlsx
        cols = ["Point", "Station", "Offset (m)", "Hub Z", "Design Z", "dZ (m)", "Cut/Fill", "Status"]
        xrows = [
            [
                r["id"],
                None if math.isnan(r["station"]) else r["station"],
                None if math.isnan(r["offset"]) else round(r["offset"], 3),
                round(r["z_hub"], 4),
                None if math.isnan(r["z_design"]) else round(r["z_design"], 4),
                None if math.isnan(r["dz"]) else round(r["dz"], 4),
                r["lath"],
                r["status"],
            ]
            for r in rows
        ]
        write_xlsx(xlsx_path, [{"name": "Cut Sheet", "headers": cols, "rows": xrows, "station_cols": [1], "status_cols": [7]}], title=title or f"Cut Sheet — {stem}")
    except Exception:
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Cut Sheet"
        ws.append(["Point", "Station", "Offset (m)", "Hub Z", "Design Z", "dZ (m)", "Cut/Fill", "Status"])
        for r in rows:
            ws.append([
                r["id"], r["sta_text"],
                None if math.isnan(r["offset"]) else round(r["offset"], 3),
                round(r["z_hub"], 4),
                None if math.isnan(r["z_design"]) else round(r["z_design"], 4),
                None if math.isnan(r["dz"]) else round(r["dz"], 4),
                r["lath"], r["status"],
            ])
        wb.save(xlsx_path)

    # 11x17 landscape plan + cut-sheet table
    fig, (ax_map, ax_tbl) = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.subplots_adjust(left=0.05, right=0.96, top=0.86, bottom=0.08, wspace=0.14)

    for r in rows:
        col = "#2b8a3e" if r["status"] == "PASS" else ("#c92a2a" if r["status"] == "FAIL" else "#868e96")
        ax_map.scatter(r["e"], r["n"], color=col, s=36, zorder=4)
        ax_map.annotate(f"{r['id']} ({r['lath']})", (r["e"], r["n"]), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    ax_map.set_aspect("equal", adjustable="datalim")
    maputil.coord_grid(ax_map)
    maputil.scale_bar(ax_map)
    maputil.north_arrow(ax_map)
    ax_map.set_title("Stakeout Plan (Green = Pass, Red = Out of Tol)", fontsize=10.5, fontweight="bold")

    ax_tbl.axis("off")
    show = rows[:28]
    trows = [
        [r["id"], r["sta_text"] or "-", "-" if math.isnan(r["offset"]) else f"{r['offset']:+.2f}",
         f"{r['z_hub']:.3f}", "-" if math.isnan(r["z_design"]) else f"{r['z_design']:.3f}", r["lath"], r["status"]]
        for r in show
    ]
    tbl = ax_tbl.table(cellText=trows, colLabels=["Pt", "Sta", "Off", "Hub Z", "Des Z", "Lath", "Status"], loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    tbl.scale(1.0, 1.3)

    banner = f"Points {res['count']} | PASS {res['pass_count']} | FAIL {res['fail_count']} | Off-Surface {res['off_surface']} | Tol +/-{tol_m*1000:.0f} mm"
    fig.suptitle(title or f"Grade Cut Sheet — {stem}", fontsize=14, fontweight="bold", y=0.96)
    fig.text(0.5, 0.91, banner, ha="center", fontsize=10, color="#333333",
             bbox={"facecolor": "#f1f3f5", "edgecolor": "#ced4da", "pad": 5})
    fig.savefig(pdf_path, dpi=150)
    plt.close(fig)

    return {**{k: v for k, v in res.items() if k != "rows"}, "csv": csv_path, "xlsx": xlsx_path, "pdf": pdf_path}
