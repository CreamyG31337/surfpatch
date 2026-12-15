"""Multi-lift stacked placement volume report (11x17 landscape PDF + schedule CSV).

Computes exact TIN-to-TIN volumes per lift (with optional exclusion polygon via ``tinbuild.keyhole_ring``)
and renders:
  - Page 1: KPI summary strip + lift-by-lift volume schedule table
  - Page 2: Cumulative fill-depth plan view with section lines, north arrow, coord grid, and scale bar
  - Page 3+: Stacked multi-lift cross-sections (alternating fill bands via ``tinbuild.stack_lifts``)
             and optional longitudinal profiles

Config keys beyond base / lifts / sections:
  - lift ``"count": false``: an event drawn in date order (e.g. a concrete pour between gravel lifts, hatched)
    whose volume is listed but left out of every total.
  - lift ``"boundary"``: the measured area. Sections, the plan and the footprint total show each lift only
    inside the area its volume was measured in (``"clip_to_boundary": false`` turns that off).
  - ``"longitudinal"``: one dict or a list of them (label, offset, s0, s1), two profiles per page.
  - ``"design"``: list of {"label", "bottom", "top", "dxf" or "polygon" [[e, n], ...], "color"}: design
    elements (duct bank, mud slab, footing) outlined on the plan and drawn as boxes where a section crosses
    them, so the reader sees what the volume relates to.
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
from shapely.geometry import LineString, Point, Polygon

from rxlkit.roadxml import Corridor
from rxlkit.landxml import Surface, read_surface
from rxlkit.stations import fmt_sta

from . import compare, io, maputil, tinbuild
from .isopach import isopach as tin_isopach

_PALETTE = [
    "#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#76B7B2",
    "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC",
]


_EVENT_COLOR = "#9CA3AF"  # grey for events left out of the totals (concrete pours)


def _load_design(cfg, base_dir):
    """Design elements: [{"label", "bottom", "top", "color", "polys": [shapely Polygon]}]."""
    out = []
    for k, d in enumerate(cfg.get("design", []) or []):
        if d.get("polygon"):
            polys = [Polygon(np.asarray(d["polygon"], float))]
        else:
            polys = [Polygon(p) for p in io.read_polygons(_resolve(base_dir, d["dxf"]))]
        polys = [p if p.is_valid else p.buffer(0) for p in polys]
        out.append({"label": d.get("label", f"Design {k + 1}"), "bottom": float(d["bottom"]),
                    "top": float(d["top"]), "color": d.get("color", "#1F2937"), "polys": polys})
    return out


def _draw_design_section(ax, design, x, E, N):
    """Boxes where the section line (x along it, E/N plan points) is inside a design element."""
    line = LineString(np.column_stack([E, N]))
    cum = np.r_[0.0, np.cumsum(np.hypot(np.diff(E), np.diff(N)))]  # distance along the line -> x
    for d in design:
        for p in d["polys"]:
            hit = line.intersection(p)
            parts = [g for g in getattr(hit, "geoms", [hit]) if g.geom_type == "LineString" and g.length > 0]
            for g in parts:
                s = [line.project(Point(c)) for c in (g.coords[0], g.coords[-1])]
                x0, x1 = sorted(np.interp(s, cum, x))
                ax.add_patch(plt.Rectangle((x0, d["bottom"]), x1 - x0, d["top"] - d["bottom"], fill=False,
                                           ec=d["color"], lw=1.4, ls="--", zorder=7))
                ax.text(0.5 * (x0 + x1), d["top"], d["label"], fontsize=7, color=d["color"], ha="center",
                        va="bottom", zorder=8)


def _load_surface(base_dir, spec):
    """A LandXML path, or a list of them in priority order merged into one TIN (first wins where they overlap,
    `tinbuild.composite_tin`): e.g. a lift bottom = yesterday's top, then the pad top, then the original ground."""
    if isinstance(spec, (list, tuple)):
        surfs = [read_surface(_resolve(base_dir, p)) for p in spec]
        P, F = surfs[-1].points, surfs[-1].faces
        for s in reversed(surfs[:-1]):
            P, F = tinbuild.composite_tin((s.points, s.faces), (P, F))
        return Surface("composite", P, F, " + ".join(Path(str(p)).stem for p in spec))
    return read_surface(_resolve(base_dir, spec))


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

    base_surf = _load_surface(base_dir, cfg["base"])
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
    lift_polys = []
    lift_bot_samplers = []
    cumul = 0.0

    for i, lc in enumerate(lifts_in):
        top_surf = _load_surface(base_dir, lc["surface"])
        top_fp = tinbuild.tin_footprint(top_surf.points, top_surf.faces)
        bot_surf = _load_surface(base_dir, lc["bottom"]) if lc.get("bottom") else prev_surf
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
        counted = bool(lc.get("count", True))
        if counted:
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
            "counted": counted,
            "color": lc.get("color") or (_EVENT_COLOR if not counted else _PALETTE[i % len(_PALETTE)]),
        })
        lift_samplers.append(compare.Sampler(top_surf.points, top_surf.faces))
        lift_fps.append(top_fp)
        lift_polys.append(poly)
        lift_bot_samplers.append(compare.Sampler(bot_surf.points, bot_surf.faces) if lc.get("bottom") else None)
        prev_surf = top_surf
        prev_fp = top_fp

    # Build section list
    sections = list(cfg.get("sections", []))
    longs = cfg.get("longitudinal") or []
    if isinstance(longs, dict):
        longs = [longs]
    if aln is None:
        sections, longs = [], []
    sec_pages = (len(sections) + 1) // 2 + (len(longs) + 1) // 2
    total_pages = 2 + sec_pages
    design = _load_design(cfg, base_dir)
    clip = bool(cfg.get("clip_to_boundary", True))

    def lift_z(i, E, N):
        """Lift i's top elevations at E/N, NaN outside the area its volume was measured in."""
        z = np.asarray(lift_samplers[i](E, N), float)
        if clip:
            z = np.where(shapely.contains_xy(lift_polys[i], E, N), z, np.nan)
        return z
    title = cfg.get("title", "Multi-Lift Stacked Volume Report")

    # Write CSV schedule
    csv_path = out_dir / f"{stem}_schedule.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Lift", "Date", "Fill_m3", "Cut_m3", "Net_m3", "Area_m2", "MaxFill_m", "CumulFill_m3",
                    "InTotals"])
        for r in rows:
            w.writerow([r["name"], r["date"], f"{r['fill']:.2f}", f"{r['cut']:.2f}", f"{r['net']:.2f}",
                        f"{r['area']:.1f}", f"{r['max_fill']:.3f}", f"{r['cumul_fill']:.2f}",
                        "yes" if r["counted"] else "no"])

    pdf_path = out_dir / f"{stem}.pdf"
    counted = [r for r in rows if r["counted"]]
    total_fill = sum(r["fill"] for r in counted)
    total_cut = sum(r["cut"] for r in counted)
    # footprint = union of the areas actually measured (not the whole top TINs), counted lifts only
    meas = [p for p, r in zip(lift_polys, rows) if r["counted"] and not p.is_empty]
    union_fp = shapely.ops.unary_union(meas) if meas else base_fp
    if excl_poly is not None:
        union_fp = union_fp.difference(excl_poly)
    plan_fp = shapely.ops.unary_union([p for p in lift_polys if not p.is_empty] or [base_fp])

    with PdfPages(str(pdf_path)) as pdf:
        # ---- Page 1: Summary & Schedule ----
        fig = plt.figure(figsize=(17, 11))
        _header(fig, title, "Summary & Lift Schedule", 1, total_pages, site)

        kpis = [
            ("LIFTS", f"{len(counted)}"),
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
            [r["name"] if r["counted"] else f"{r['name']} (not in totals)", r["date"], f"{r['fill']:,.1f}",
             f"{r['cut']:,.1f}", f"{r['net']:,.1f}", f"{r['area']:,.1f}", f"{r['max_fill']:.2f}",
             f"{r['cumul_fill']:,.1f}" if r["counted"] else "-"]
            for r in rows
        ]
        tdata.append([
            "TOTAL", "", f"{total_fill:,.1f}", f"{total_cut:,.1f}", f"{total_fill - total_cut:,.1f}",
            f"{union_fp.area:,.1f}", f"{max((r['max_fill'] for r in counted), default=0.0):.2f}",
            f"{total_fill:,.1f}",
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
            elif not rows[row_i - 1]["counted"]:
                cell.set_facecolor("#EEF0F2")
                cell.set_text_props(color="#555555", fontstyle="italic")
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

        emin, nmin, emax, nmax = plan_fp.bounds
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
        for i, r in enumerate(rows):
            if not r["counted"]:
                continue
            zl = lift_z(i, EE.ravel(), NN.ravel()).reshape(EE.shape)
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

        for d in design:
            for k, p in enumerate(d["polys"]):
                xy = np.asarray(p.exterior.coords)
                ax.plot(xy[:, 0], xy[:, 1], color=d["color"], lw=1.3, ls="--", zorder=5,
                        label=d["label"] if k == 0 else None)
        if design:
            ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

        # section labels go where each line enters the map frame (lines often run past the plan extent)
        inset = 0.03 * max(e1 - e0, n1 - n0)
        frame = shapely.box(e0 + inset, n0 + inset, e1 - inset, n1 - inset)

        def label_line(E, N, text, color, start=True):
            seen = LineString(np.column_stack([E, N])).intersection(frame)
            parts = [g for g in getattr(seen, "geoms", [seen]) if g.geom_type == "LineString" and g.length > 0]
            if not parts:
                return
            pt = parts[0].coords[0] if start else parts[-1].coords[-1]
            ax.text(pt[0], pt[1], text, fontsize=8.5, fontweight="bold", color=color, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color, alpha=0.85), zorder=6)

        if aln is not None:
            for sc in sections:
                _, sE, sN = _section_points(aln, float(sc["station"]), float(sc.get("half_width", 10.0)), n=2)
                ax.plot(sE, sN, color="#003366", lw=1.5, ls="--", zorder=5)
                label_line(sE, sN, sc["label"], "#003366")
            for lc in longs:
                _, lE, lN = _long_points(aln, float(lc["s0"]), float(lc["s1"]), offset=float(lc.get("offset", 0.0)))
                ax.plot(lE, lN, color="#7C2D12", lw=1.2, ls="-.", zorder=5)
                label_line(lE, lN, lc.get("label", "CL"), "#7C2D12", start=False)

        ax.set_xlim(e0, e1); ax.set_ylim(n0, n1)
        ax.set_aspect("equal")
        maputil.coord_grid(ax)
        maputil.north_arrow(ax)
        maputil.scale_bar(ax)
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 3+: stacked sections (transverse, then longitudinal), two per page ----
        def draw_stack(ax_s, x, E, N, legend):
            zb_s = base_sampler(E, N)
            bots = [None if s is None else np.asarray(s(E, N), float) for s in lift_bot_samplers]
            bands = tinbuild.stack_lifts(zb_s, [lift_z(i, E, N) for i in range(len(rows))], z_bottoms=bots)
            # where a lift was placed below the base surface (a trench), the base line follows the material's bottom
            z_line = np.asarray(zb_s, float).copy()
            for lo, _ in bands:
                z_line = np.where(np.isfinite(lo) & ~(lo >= z_line), lo, z_line)
            ax_s.plot(x, z_line, color="#222222", lw=1.4, label="Base", zorder=5)
            for r, (lo, hi) in zip(rows, bands):
                if not np.any(np.isfinite(lo)):
                    continue
                lbl = r["name"] if r["counted"] else f"{r['name']} (not in totals)"
                if r["counted"]:
                    ax_s.fill_between(x, lo, hi, color=r["color"], alpha=0.72, label=lbl, zorder=3)
                else:
                    ax_s.fill_between(x, lo, hi, facecolor=r["color"], edgecolor="#4B5563", hatch="xx",
                                      lw=0, alpha=0.85, label=lbl, zorder=3)
                ax_s.plot(x, hi, color=r["color"], lw=0.7, zorder=4)
            _draw_design_section(ax_s, design, x, E, N)
            ax_s.grid(True, alpha=0.3)
            if legend:
                ax_s.legend(loc="upper right", fontsize=7.5, ncol=min(5, len(rows) + 1), framealpha=0.9)

        pnum = 3
        for idx in range(0, len(sections), 2):
            fig = plt.figure(figsize=(17, 11))
            batch = sections[idx:idx + 2]
            lbls = ", ".join(f"{s['label']} ({fmt_sta(float(s['station']))})" for s in batch)
            _header(fig, title, f"Stacked Cross-Sections — {lbls}", pnum, total_pages, site)
            for k, sc in enumerate(batch):
                ax_s = fig.add_axes([0.07, 0.52 - k * 0.43, 0.88, 0.35])
                offs, sE, sN = _section_points(aln, float(sc["station"]), float(sc.get("half_width", 10.0)))
                draw_stack(ax_s, offs, sE, sN, legend=(k == 0))
                ax_s.set_title(f"Section {sc['label']}  —  Sta {fmt_sta(float(sc['station']))}", fontsize=10,
                               fontweight="bold")
                ax_s.set_xlabel("Offset from CL (m)", fontsize=8.5)
                ax_s.set_ylabel("Elevation (m)", fontsize=8.5)
            pdf.savefig(fig)
            plt.close(fig)
            pnum += 1

        for idx in range(0, len(longs), 2):
            fig = plt.figure(figsize=(17, 11))
            batch = longs[idx:idx + 2]
            lbls = ", ".join(f"{lc.get('label', 'CL')} ({float(lc.get('offset', 0.0)):+.2f} m)" for lc in batch)
            _header(fig, title, f"Longitudinal Profiles — {lbls}", pnum, total_pages, site)
            for k, lc in enumerate(batch):
                off_l = float(lc.get("offset", 0.0))
                ax_l = fig.add_axes([0.07, 0.52 - k * 0.43, 0.88, 0.35])
                stas, lE, lN = _long_points(aln, float(lc["s0"]), float(lc["s1"]), offset=off_l)
                draw_stack(ax_l, stas, lE, lN, legend=(k == 0))
                ax_l.set_title(f"Profile {lc.get('label', 'CL')}  —  offset {off_l:+.2f} m", fontsize=10,
                               fontweight="bold")
                ax_l.set_xlabel("Station (m)", fontsize=8.5)
                ax_l.set_ylabel("Elevation (m)", fontsize=8.5)
            pdf.savefig(fig)
            plt.close(fig)
            pnum += 1

    return {
        "pdf": str(pdf_path),
        "csv": str(csv_path),
        "total_fill": total_fill,
        "total_cut": total_cut,
        "net": total_fill - total_cut,
        "footprint_area": float(union_fp.area),
        "lifts": rows,
        "pages": total_pages,
    }
