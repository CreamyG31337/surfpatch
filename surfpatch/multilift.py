"""Multi-lift stacked placement volume report (11x17 landscape PDF + schedule CSV).

Computes exact TIN-to-TIN volumes per lift (with optional exclusion polygon via ``tinbuild.keyhole_ring``)
and renders:
  - Page 1: KPI summary strip + lift-by-lift volume schedule table
  - Page 2: Cumulative fill-depth plan view with section lines, north arrow, coord grid, and scale bar
  - Page 3+: Stacked multi-lift cross-sections (alternating fill bands via ``tinbuild.stack_lifts``)
             and optional longitudinal profile
"""
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import shapely
from shapely.geometry import Polygon

from rxlkit.roadxml import Corridor
from rxlkit.landxml import read_surface
from rxlkit.stations import fmt_sta

from . import compare, io, maputil, tinbuild
from .isopach import isopach as tin_isopach

_PALETTE = [
    "#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#76B7B2",
    "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC",
]


def _resolve(base_dir, p):
    if not p:
        return None
    pp = Path(p)
    return str(pp if pp.is_absolute() else (Path(base_dir) / pp).resolve())


def _site_defaults(cfg):
    out = {"company": cfg.get("company", ""), "project": cfg.get("project", ""), "crs": cfg.get("crs", "")}
    if all(out.values()):
        return out
    try:
        import tomllib
        here = Path(__file__).resolve()
        for parent in [here.parent, *here.parents]:
            st = parent / "site.toml"
            if st.exists():
                data = tomllib.loads(st.read_text(encoding="utf-8-sig"))
                s = data.get("site", data)
                out["company"] = out["company"] or s.get("company", "")
                out["project"] = out["project"] or s.get("project", "")
                out["crs"] = out["crs"] or s.get("crs", "")
                break
    except Exception:
        pass
    return out


def _header(fig, title, subtitle, page_num, total_pages, site):
    fig.text(0.03, 0.965, title, fontsize=13, fontweight="bold", va="top")
    meta = " | ".join(x for x in (site["company"], site["project"], site["crs"], subtitle) if x)
    if meta:
        fig.text(0.03, 0.938, meta, fontsize=8.5, color="#444444", va="top")
    fig.text(0.97, 0.965, f"Page {page_num} of {total_pages}", fontsize=8.5, color="#555555", ha="right", va="top")
    fig.add_artist(plt.Line2D([0.03, 0.97], [0.918, 0.918], transform=fig.transFigure, color="#CCCCCC", lw=0.8))


def _section_points(aln, sta, half_width, n=120):
    offs = np.linspace(-half_width, half_width, n)
    pts = [aln.point(sta, float(o)) for o in offs]
    N = np.array([p[0] for p in pts], float)
    E = np.array([p[1] for p in pts], float)
    return offs, E, N


def _long_points(aln, s0, s1, offset=0.0, n=160):
    stas = np.linspace(s0, s1, n)
    pts = [aln.point(float(s), float(offset)) for s in stas]
    N = np.array([p[0] for p in pts], float)
    E = np.array([p[1] for p in pts], float)
    return stas, E, N


def run(config, out_dir, name=None):
    """Build a multi-lift stacked volume report PDF + schedule CSV from a JSON config path or dict."""
    if isinstance(config, (str, os.PathLike)):
        cfg_path = Path(config).resolve()
        cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        base_dir = cfg_path.parent
    else:
        cfg = dict(config)
        base_dir = Path(cfg.get("_base_dir", ".")).resolve()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = name or cfg.get("name") or "multilift_report"
    site = _site_defaults(cfg)

    base_surf = read_surface(_resolve(base_dir, cfg["base"]))
    base_sampler = compare.Sampler(base_surf.points, base_surf.faces)
    base_fp = tinbuild.tin_footprint(base_surf.points, base_surf.faces)

    outer_bnd = None
    if cfg.get("boundary"):
        outer_bnd = Polygon(io.read_boundary(_resolve(base_dir, cfg["boundary"])))
    excl_poly = None
    if cfg.get("exclude"):
        excl_poly = Polygon(io.read_boundary(_resolve(base_dir, cfg["exclude"])))

    aln = None
    if cfg.get("alignment"):
        aln = Corridor.load(_resolve(base_dir, cfg["alignment"])).alignment

    lifts_in = cfg.get("lifts", [])
    if not lifts_in:
        raise ValueError("config must contain at least one entry in 'lifts'")

    prev_surf = base_surf
    prev_fp = base_fp
    rows = []
    lift_samplers = []
    lift_fps = []
    cumul = 0.0

    for i, lc in enumerate(lifts_in):
        top_surf = read_surface(_resolve(base_dir, lc["surface"]))
        top_fp = tinbuild.tin_footprint(top_surf.points, top_surf.faces)
        bot_surf = read_surface(_resolve(base_dir, lc["bottom"])) if lc.get("bottom") else prev_surf
        bot_fp = tinbuild.tin_footprint(bot_surf.points, bot_surf.faces) if lc.get("bottom") else prev_fp

        if lc.get("boundary"):
            poly = Polygon(io.read_boundary(_resolve(base_dir, lc["boundary"])))
        else:
            poly = bot_fp.intersection(top_fp)
            if outer_bnd is not None:
                poly = poly.intersection(outer_bnd)
        if excl_poly is not None:
            poly = poly.difference(excl_poly)

        ring = tinbuild.keyhole_ring(poly)
        iso = tin_isopach((bot_surf.points, bot_surf.faces), (top_surf.points, top_surf.faces), polygon=ring)
        fill = float(iso.fill)
        cut = float(iso.cut)
        cumul += fill
        rows.append({
            "name": lc.get("name", f"Lift {i + 1}"),
            "date": lc.get("date", ""),
            "fill": fill,
            "cut": cut,
            "net": fill - cut,
            "area": float(iso.area_compared),
            "max_fill": float(iso.max_fill),
            "cumul_fill": cumul,
            "color": lc.get("color") or _PALETTE[i % len(_PALETTE)],
        })
        lift_samplers.append(compare.Sampler(top_surf.points, top_surf.faces))
        lift_fps.append(top_fp)
        prev_surf = top_surf
        prev_fp = top_fp

    # Build section list
    sections = list(cfg.get("sections", []))
    long_cfg = cfg.get("longitudinal")
    sec_pages = (len(sections) + 1) // 2 + (1 if long_cfg else 0)
    total_pages = 2 + sec_pages
    title = cfg.get("title", "Multi-Lift Stacked Volume Report")

    # Write CSV schedule
    csv_path = out_dir / f"{stem}_schedule.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Lift", "Date", "Fill_m3", "Cut_m3", "Net_m3", "Area_m2", "MaxFill_m", "CumulFill_m3"])
        for r in rows:
            w.writerow([r["name"], r["date"], f"{r['fill']:.2f}", f"{r['cut']:.2f}", f"{r['net']:.2f}",
                        f"{r['area']:.1f}", f"{r['max_fill']:.3f}", f"{r['cumul_fill']:.2f}"])

    pdf_path = out_dir / f"{stem}.pdf"
    total_fill = sum(r["fill"] for r in rows)
    total_cut = sum(r["cut"] for r in rows)
    union_fp = shapely.ops.unary_union(lift_fps) if lift_fps else base_fp
    if excl_poly is not None:
        union_fp = union_fp.difference(excl_poly)

    with PdfPages(str(pdf_path)) as pdf:
        # ---- Page 1: Summary & Schedule ----
        fig = plt.figure(figsize=(17, 11))
        _header(fig, title, "Summary & Lift Schedule", 1, total_pages, site)

        kpis = [
            ("LIFTS", f"{len(rows)}"),
            ("TOTAL FILL", f"{total_fill:,.1f} m³"),
            ("TOTAL CUT", f"{total_cut:,.1f} m³"),
            ("NET FILL", f"{total_fill - total_cut:,.1f} m³"),
            ("TOTAL FOOTPRINT", f"{union_fp.area:,.1f} m²"),
        ]
        for k, (lbl, val) in enumerate(kpis):
            ax_k = fig.add_axes([0.03 + k * 0.19, 0.80, 0.175, 0.09])
            ax_k.set_facecolor("#F4F6F8")
            for sp in ax_k.spines.values():
                sp.set_color("#D0D7DE")
            ax_k.set_xticks([]); ax_k.set_yticks([])
            ax_k.text(0.08, 0.68, lbl, fontsize=8, color="#555555", fontweight="bold")
            ax_k.text(0.08, 0.22, val, fontsize=15, color="#111111", fontweight="bold")

        ax_t = fig.add_axes([0.03, 0.14, 0.94, 0.62])
        ax_t.axis("off")
        cols = ["Lift", "Date", "Fill (m³)", "Cut (m³)", "Net (m³)", "Area (m²)", "Max Fill (m)", "Cumul. Fill (m³)"]
        tdata = [
            [r["name"], r["date"], f"{r['fill']:,.1f}", f"{r['cut']:,.1f}", f"{r['net']:,.1f}",
             f"{r['area']:,.1f}", f"{r['max_fill']:.2f}", f"{r['cumul_fill']:,.1f}"]
            for r in rows
        ]
        tdata.append([
            "TOTAL", "", f"{total_fill:,.1f}", f"{total_cut:,.1f}", f"{total_fill - total_cut:,.1f}",
            f"{union_fp.area:,.1f}", f"{max(r['max_fill'] for r in rows):.2f}", f"{total_fill:,.1f}",
        ])
        tbl = ax_t.table(cellText=tdata, colLabels=cols, loc="upper center", cellLoc="right")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9.5)
        tbl.scale(1.0, 1.55)
        for (row_i, col_i), cell in tbl.get_celld().items():
            cell.set_edgecolor("#CCCCCC")
            if row_i == 0:
                cell.set_facecolor("#243447")
                cell.set_text_props(color="white", fontweight="bold", ha="center")
            elif row_i == len(tdata):
                cell.set_facecolor("#E8EEF5")
                cell.set_text_props(fontweight="bold")
            else:
                cell.set_facecolor("#FFFFFF" if row_i % 2 else "#F9FAFB")
            if col_i in (0, 1) and row_i > 0:
                cell.set_text_props(ha="left")
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 2: Cumulative Fill Plan ----
        fig = plt.figure(figsize=(17, 11))
        _header(fig, title, "Cumulative Fill Thickness Plan", 2, total_pages, site)
        ax = fig.add_axes([0.06, 0.08, 0.84, 0.81])

        emin, nmin, emax, nmax = union_fp.bounds
        pad = max(2.0, 0.12 * max(emax - emin, nmax - nmin))
        e0, e1, n0, n1 = emin - pad, emax + pad, nmin - pad, nmax + pad

        if cfg.get("ortho"):
            try:
                im, ext = io.ortho_crop(_resolve(base_dir, cfg["ortho"]), (e0, n0, e1, n1))
                ax.imshow(im, extent=ext, zorder=0)
            except Exception:
                pass

        step = float(cfg.get("plan_grid", 0.25))
        gx = np.arange(emin, emax + step, step)
        gy = np.arange(nmin, nmax + step, step)
        EE, NN = np.meshgrid(gx, gy)
        zb = base_sampler(EE.ravel(), NN.ravel()).reshape(EE.shape)
        ztop = zb.copy()
        for smp in lift_samplers:
            zl = smp(EE.ravel(), NN.ravel()).reshape(EE.shape)
            m = np.isfinite(zl) & (~np.isfinite(ztop) | (zl > ztop))
            ztop = np.where(m, zl, ztop)
        dz = np.where(np.isfinite(zb) & np.isfinite(ztop) & (ztop > zb), ztop - zb, np.nan)
        if excl_poly is not None:
            in_ex = shapely.contains_xy(excl_poly, EE.ravel(), NN.ravel()).reshape(EE.shape)
            dz = np.where(in_ex, np.nan, dz)

        vmax = float(cfg.get("plan_vmax") or (np.nanpercentile(dz, 98) if np.any(np.isfinite(dz)) else 1.0))
        vmax = max(vmax, 0.1)
        im_dz = ax.pcolormesh(EE, NN, dz, cmap="YlOrRd", vmin=0.0, vmax=vmax, alpha=0.80, shading="auto", zorder=2)
        cax = fig.add_axes([0.915, 0.16, 0.018, 0.65])
        cb = fig.colorbar(im_dz, cax=cax)
        cb.set_label("Cumulative fill thickness (m)", fontsize=9)

        if excl_poly is not None:
            ex_xy = np.asarray(excl_poly.exterior.coords)
            ax.fill(ex_xy[:, 0], ex_xy[:, 1], facecolor="#D9D9D9", edgecolor="#333333", hatch="///", lw=1.2, zorder=4)

        if aln is not None:
            for sc in sections:
                _, sE, sN = _section_points(aln, float(sc["station"]), float(sc.get("half_width", 10.0)), n=2)
                ax.plot(sE, sN, color="#003366", lw=1.5, ls="--", zorder=5)
                ax.text(sE[0], sN[0], sc["label"], fontsize=8.5, fontweight="bold", color="#003366",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#003366", alpha=0.85), zorder=6)

        ax.set_xlim(e0, e1); ax.set_ylim(n0, n1)
        ax.set_aspect("equal")
        maputil.coord_grid(ax)
        maputil.north_arrow(ax)
        maputil.scale_bar(ax)
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 3+: Stacked Transverse Cross-Sections ----
        pnum = 3
        if aln is not None and sections:
            for idx in range(0, len(sections), 2):
                fig = plt.figure(figsize=(17, 11))
                batch = sections[idx:idx + 2]
                lbls = ", ".join(f"{s['label']} ({fmt_sta(float(s['station']))})" for s in batch)
                _header(fig, title, f"Stacked Cross-Sections — {lbls}", pnum, total_pages, site)
                for k, sc in enumerate(batch):
                    ax_s = fig.add_axes([0.07, 0.52 - k * 0.43, 0.88, 0.35])
                    offs, sE, sN = _section_points(aln, float(sc["station"]), float(sc.get("half_width", 10.0)))
                    zb_s = base_sampler(sE, sN)
                    zl_list = [smp(sE, sN) for smp in lift_samplers]
                    bands = tinbuild.stack_lifts(zb_s, zl_list)
                    ax_s.plot(offs, zb_s, color="#222222", lw=1.4, label="Base", zorder=5)
                    for r, (lo, hi) in zip(rows, bands):
                        if np.any(np.isfinite(lo)):
                            ax_s.fill_between(offs, lo, hi, color=r["color"], alpha=0.72, label=r["name"], zorder=3)
                            ax_s.plot(offs, hi, color=r["color"], lw=0.7, zorder=4)
                    ax_s.set_title(f"Section {sc['label']}  —  Sta {fmt_sta(float(sc['station']))}", fontsize=10, fontweight="bold")
                    ax_s.set_xlabel("Offset from CL (m)", fontsize=8.5)
                    ax_s.set_ylabel("Elevation (m)", fontsize=8.5)
                    ax_s.grid(True, alpha=0.3)
                    if k == 0:
                        ax_s.legend(loc="upper right", fontsize=7.5, ncol=min(5, len(rows) + 1), framealpha=0.9)
                pdf.savefig(fig)
                plt.close(fig)
                pnum += 1

        # ---- Optional Longitudinal Profile ----
        if aln is not None and long_cfg:
            fig = plt.figure(figsize=(17, 11))
            off_l = float(long_cfg.get("offset", 0.0))
            _header(fig, title, f"Longitudinal Profile {long_cfg.get('label', 'CL')} (offset {off_l:+.2f} m)",
                    pnum, total_pages, site)
            ax_l = fig.add_axes([0.07, 0.12, 0.88, 0.74])
            stas, lE, lN = _long_points(aln, float(long_cfg["s0"]), float(long_cfg["s1"]), offset=off_l)
            zb_l = base_sampler(lE, lN)
            bands = tinbuild.stack_lifts(zb_l, [smp(lE, lN) for smp in lift_samplers])
            ax_l.plot(stas, zb_l, color="#222222", lw=1.5, label="Base", zorder=5)
            for r, (lo, hi) in zip(rows, bands):
                if np.any(np.isfinite(lo)):
                    ax_l.fill_between(stas, lo, hi, color=r["color"], alpha=0.72, label=r["name"], zorder=3)
                    ax_l.plot(stas, hi, color=r["color"], lw=0.8, zorder=4)
            ax_l.set_xlabel("Station (m)", fontsize=9)
            ax_l.set_ylabel("Elevation (m)", fontsize=9)
            ax_l.grid(True, alpha=0.3)
            ax_l.legend(loc="upper right", fontsize=8, ncol=min(5, len(rows) + 1), framealpha=0.9)
            pdf.savefig(fig)
            plt.close(fig)

    return {
        "pdf": str(pdf_path),
        "csv": str(csv_path),
        "total_fill": total_fill,
        "total_cut": total_cut,
        "net": total_fill - total_cut,
        "lifts": rows,
        "pages": total_pages,
    }
