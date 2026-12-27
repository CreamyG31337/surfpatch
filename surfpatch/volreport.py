"""Generic TIN-to-TIN volume report PDFs (summary + locator, fill-depth plan over orthophoto, cross-section).

Driven by a JSON job file; see README.md for the schema and `python -m surfpatch volreport` for the CLI.
Relative paths in the job file resolve against the job file's directory; environment variables (`${VAR}`) are
expanded in file paths (missing optional paths such as `logo` are skipped quietly).
"""
import datetime
import getpass
import json
import os
import tomllib
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

from rxlkit.landxml import read_surface
from rxlkit.roadxml import Corridor
from rxlkit.stations import fmt_sta as _fmt_sta

from . import compare, fielddata, io, isopach, maputil, tinbuild


def fmt_sta(s, dec=1):
    """Format station as '0+191.0' (dec=1) or '0+050' (dec=0); see rxlkit.stations.fmt_sta."""
    return _fmt_sta(s, dec)


def _resolve_path(val, base_dir, required=None):
    """Expand env vars and resolve relative to `base_dir`. Returns None if empty or an env var is undefined,
    unless `required` (the job-file key, for the message) is given: then that is a ValueError."""
    if not val:
        if required:
            raise ValueError(f"job file: '{required}' is missing")
        return None
    s = os.path.expandvars(str(val))
    if "$" in s or "%" in s:
        if required:
            raise ValueError(f"job file: '{required}' = {val!r} uses an environment variable that is not set")
        return None
    p = Path(s)
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    return str(p)


def load_site(start=None):
    """Walk up from `start` (then cwd and package dir) to find `site.toml`.

    Returns `(data_dict, site_dir)` or `({}, None)` when no `site.toml` is found.
    """
    roots = []
    if start is not None:
        roots.append(Path(start).resolve())
    roots.append(Path.cwd().resolve())
    roots.append(Path(__file__).resolve().parent)
    seen = set()
    for root in roots:
        cur = root if root.is_dir() else root.parent
        for d in (cur, *cur.parents):
            if d in seen:
                continue
            seen.add(d)
            candidate = d / "site.toml"
            if candidate.is_file():
                return tomllib.loads(candidate.read_text(encoding="utf-8-sig")), d
    return {}, None


def load_job(path_or_dict):
    """Load a volume report job JSON (or copy a dict), attaching `_base` for relative path resolution."""
    if isinstance(path_or_dict, dict):
        job = dict(path_or_dict)
        job.setdefault("_base", os.getcwd())
        return job
    p = Path(path_or_dict).resolve()
    job = json.loads(p.read_text(encoding="utf-8"))
    job["_base"] = str(p.parent)
    return job


def deduction_volume(ded, corridor):
    """Compute `(volume_m3, slope_length_m, stamp_text)` for a deduction config dict."""
    s0, s1 = [float(x) for x in ded["stations"]]
    L = s1 - s0
    dz = float(corridor.profile.elevation(s1) - corridor.profile.elevation(s0)) if corridor.profile else 0.0
    slope = float(np.hypot(L, dz))
    count = ded.get("count", 1)
    area = float(ded["area_m2"])
    vol = float(count) * area * slope
    label = ded.get("label", "DEDUCTION")
    fmt = ded.get("format")
    if fmt:
        stamp = fmt.format(label=label, count=count, area_m2=area, slope=slope,
                           length=L, dz=dz, volume=vol, dv=vol)
    elif count == 1:
        stamp = f"LESS {label} ({area:g} m\u00b2 \u00d7 {slope:.2f} m SLOPE LENGTH) = {vol:.2f} m\u00b3"
    else:
        stamp = f"LESS {label} ({count} \u00d7 {area:g} m\u00b2 \u00d7 {slope:.2f} m SLOPE LENGTH) = {vol:.2f} m\u00b3"
    return vol, slope, stamp


def _load_depression_files(csv_path, dxf_path, top_csv=None, rim_suffix="DEPR TOP", snap=0.002, order="PNEZD"):
    Pd = io.read_shots(csv_path, order=order).points
    polys = io.read_polylines_3d(dxf_path)
    if not polys:
        raise ValueError(f"{dxf_path}: no 3D polylines found")
    rim = None
    suf = rim_suffix.upper()
    for layer, pts in polys:
        if layer.upper().endswith(suf):
            rim = pts
            break
    if rim is None:
        rim = max((pts for _, pts in polys), key=lambda a: io.polygon_area(a[:, [1, 0]]))
    rings = [rim] + [pts for _, pts in polys if pts is not rim]
    Pt_raw = io.read_shots(top_csv, order=order).points if top_csv else None
    (Pb, Fb), (Pt, Ft) = tinbuild.depression(Pd, rings, rim, P_top=Pt_raw, snap=snap)
    return Pb, Fb, Pt, Ft, rim[:, [1, 0]]


def _build_report_surfaces(rep, job, corridor, field):
    """Build `(Pb, Fb, Pt, Ft, boundary_en)` for one report entry."""
    base_dir = job["_base"]
    kind = rep.get("kind", "depression")
    order = (job.get("field") or {}).get("order", "PNEZD")
    snap = float(rep.get("snap", 0.002))

    if kind == "depression":
        stem = rep.get("stem", rep["name"])
        bcsv = _resolve_path(rep.get("bottom_csv", f"{stem}.csv"), base_dir)
        bdxf = _resolve_path(rep.get("boundary_dxf", f"{stem} BOUNDARY.dxf"), base_dir)
        tcsv_cfg = rep.get("top_csv")
        tcsv = _resolve_path(tcsv_cfg, base_dir) if tcsv_cfg else None
        return _load_depression_files(bcsv, bdxf, top_csv=tcsv,
                                      rim_suffix=rep.get("rim_suffix", "DEPR TOP"), snap=snap, order=order)

    if kind == "surf2surf":
        max_off = float(rep.get("max_offset", (job.get("field") or {}).get("max_offset", 5.0)))
        pad = float(rep.get("station_pad", 3.0))
        sta = rep.get("stations")

        def _one(prefix):
            xml_key = f"{prefix}_xml"
            csv_key = f"{prefix}_csv"
            spec_key = f"{prefix}_specs"
            if rep.get(xml_key):
                s = read_surface(_resolve_path(rep[xml_key], base_dir), rep.get(f"{prefix}_surface"))
                return s.points, s.faces
            if rep.get(csv_key):
                P = io.read_shots(_resolve_path(rep[csv_key], base_dir), order=order).points
            elif rep.get(spec_key):
                if field is None:
                    raise ValueError(f"{rep['name']}: '{spec_key}' requires a 'field' section in the job file")
                P = field.shots(rep[spec_key])
            else:
                raise ValueError(f"{rep['name']}: surf2surf report needs {spec_key}, {csv_key}, or {xml_key}")
            if sta is not None:
                s0, s1 = float(sta[0]), float(sta[1])
                s, o = corridor.alignment.station_offset(P[:, 0], P[:, 1])
                P = P[(np.abs(o) < max_off) & (s > s0 - pad) & (s < s1 + pad)]
            if len(P) < 3:
                raise ValueError(f"{rep['name']}: fewer than 3 {prefix} points")
            return P, Delaunay(P[:, [1, 0]]).simplices

        Pb, Fb = _one("bottom")
        Pt, Ft = _one("top")
        if rep.get("boundary_dxf"):
            bnd = io.read_boundary(_resolve_path(rep["boundary_dxf"], base_dir))
        else:
            band = tinbuild.station_band(corridor.alignment, float(sta[0]), float(sta[1]), max_off) if sta else None
            bnd = tinbuild.overlap_boundary([(Pb, Fb), (Pt, Ft)], band=band)
        return Pb, Fb, Pt, Ft, bnd

    raise ValueError(f"{rep['name']}: unknown report kind {kind!r} (expected 'depression' or 'surf2surf')")


def _sample_section(sampler, s, offs, corridor):
    n, e = corridor.alignment.point(s, offs)
    return sampler(e, n)


def section_station(Pb, Fb, Pt, Ft, boundary, s0, s1, corridor, half_width=4.5, shots=None):
    """Pick a shot line nearest mid-report where the top is above the bottom almost everywhere (the other way
    round is <= 5%). Shot lines come from `shots` (n, e, z), default the top surface's points."""
    S = Pt if shots is None else shots
    s, o = corridor.alignment.station_offset(S[:, 0], S[:, 1])
    cand = sorted({round(float(x), 1) for x in s[(np.abs(o) < 1.0) & (s > s0 + 1) & (s < s1 - 1)]})
    mid = (s0 + s1) / 2.0
    if not cand:
        return round(mid, 1)
    offs = np.linspace(-half_width, half_width, 901)
    sb = compare.Sampler(Pb, Fb)
    st_s = compare.Sampler(Pt, Ft)
    good = []
    for st in cand:
        n, e = corridor.alignment.point(st, offs)
        d = st_s(e, n) - sb(e, n)
        d = d[compare.inside(boundary, e, n) & np.isfinite(d)]
        if len(d) and -d[d < 0].sum() <= 0.05 * d[d > 0].sum():
            good.append(st)
    pick = good or cand
    return min(pick, key=lambda st: abs(st - mid))


def base_profile(base_spec, s, offs, zb, corridor, resolve_report, field=None, base_dir=None, search_stations=8.0,
                 tol=0.001):
    """Base-line elevations along the section at `s`, joined to the ends of `zb` (NaN outside `zb`).

    Base points more than `tol` above the bottom are dropped and bridged with straight lines; within `tol` they
    are kept, so a base that equals the bottom (e.g. a composite bottom built from it) draws on top of it instead
    of cutting corners where rounding left it a fraction of a millimetre higher."""
    if not base_spec or base_spec == "self":
        return zb.copy()
    z = np.full_like(zb, np.nan)
    for src in base_spec:
        if "report" in src:
            P, F = resolve_report(src["report"])[:2]
        elif "depression" in src:
            dep = src["depression"]
            if isinstance(dep, str):
                bcsv = _resolve_path(f"{dep}.csv", base_dir)
                bdxf = _resolve_path(f"{dep} BOUNDARY.dxf", base_dir)
                rim_suf = "DEPR TOP"
            else:
                bcsv = _resolve_path(dep["bottom_csv"], base_dir)
                bdxf = _resolve_path(dep["boundary_dxf"], base_dir)
                rim_suf = dep.get("rim_suffix", "DEPR TOP")
            P, F = _load_depression_files(bcsv, bdxf, top_csv=None, rim_suffix=rim_suf)[:2]
        elif "field" in src:
            if field is None:
                continue
            P = field.shots([tuple(src["field"])])
            if len(P):
                P = P[np.abs(corridor.alignment.station_offset(P[:, 0], P[:, 1])[0] - s) < search_stations]
            if len(P) < 3:
                continue
            F = Delaunay(P[:, [1, 0]]).simplices
        elif "xml" in src:
            surf = read_surface(_resolve_path(src["xml"], base_dir), src.get("surface"))
            P, F = surf.points, surf.faces
        else:
            raise ValueError(f"unsupported base source: {src!r}")
        zz = _sample_section(compare.Sampler(P, F), s, offs, corridor)
        z = np.where(np.isfinite(z), z, zz)

    have = np.isfinite(zb)
    if not have.any():
        return z
    z[have & (z > zb + tol)] = np.nan
    z = np.where(have & (z > zb), zb, z)
    i0, i1 = np.flatnonzero(have)[[0, -1]]
    z[:i0] = np.nan
    z[i1 + 1:] = np.nan
    ok = np.flatnonzero(np.isfinite(z))
    if not len(ok):
        return z
    xs = np.r_[offs[i0], offs[ok], offs[i1]]
    zs = np.r_[zb[i0], z[ok], zb[i1]]
    span = slice(i0, i1 + 1)
    z[span] = np.interp(offs[span], xs, zs)
    return z


def _make_ortho_loader(job, corridor):
    ortho_cfg = job.get("ortho")
    if not ortho_cfg or not (ortho_cfg.get("image") or ortho_cfg.get("cache")):
        return lambda: (None, None)
    base_dir = job["_base"]
    img_path = _resolve_path(ortho_cfg.get("image"), base_dir)
    cache_path = _resolve_path(ortho_cfg.get("cache"), base_dir)
    downsample = int(ortho_cfg.get("downsample", 2))
    margin = float(ortho_cfg.get("margin", 40.0))
    loaded = [None]

    def _get():
        if loaded[0] is not None:
            return loaded[0]
        pts = np.array([corridor.alignment.point(s, o)
                        for s in np.linspace(corridor.alignment.start, corridor.alignment.end, 60)
                        for o in (-margin, margin)])
        bbox_en = (float(pts[:, 1].min()), float(pts[:, 0].min()),
                   float(pts[:, 1].max()), float(pts[:, 0].max()))
        loaded[0] = io.ortho_crop(img_path, bbox_en, cache=cache_path, downsample=downsample)
        return loaded[0]

    return _get


def _draw_locator(fig, rect, boundary, corridor, ortho_loader, step=50.0):
    img, ext = ortho_loader()
    ax = fig.add_axes(rect)
    fg = "white" if img is not None else "0.15"
    if img is not None:
        ax.imshow(img, extent=ext, interpolation="bilinear")
    else:
        ax.set_facecolor("#f2f2f2")
    ss = np.linspace(corridor.alignment.start, corridor.alignment.end, 300)
    cl = np.array([corridor.alignment.point(s, 0.0) for s in ss])
    ax.plot(cl[:, 1], cl[:, 0], "-", color=fg, lw=1.5)
    ax.fill(boundary[:, 0], boundary[:, 1], fc="red", ec="red", alpha=0.6, lw=1.5)
    s_first = np.ceil(corridor.alignment.start / step) * step
    for s in np.arange(s_first, corridor.alignment.end, step):
        n, e = corridor.alignment.point(s, 0.0)
        ax.plot(e, n, "o", color=fg, ms=3)
        ax.annotate(fmt_sta(s, 0), (e, n), xytext=(6, -10), textcoords="offset points",
                    fontsize=7, color=fg, weight="bold")
    ax.set_xlim(cl[:, 1].min() - 25, cl[:, 1].max() + 35)
    ax.set_ylim(cl[:, 0].min() - 15, cl[:, 0].max() + 15)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    maputil.north_arrow(ax, size_in=0.55, corner="upper right", label="", background_alpha=0.0)


PAGE_SIZES = {"letter": (8.5, 11.0), "11x17": (17.0, 11.0)}   # job "page_size": letter portrait | 11x17 landscape


def page_figsize(page_size="letter"):
    """Figure size (in) for a job's "page_size"."""
    try:
        return PAGE_SIZES[str(page_size).lower()]
    except KeyError:
        raise ValueError(f"page_size must be one of {sorted(PAGE_SIZES)}, not {page_size!r}") from None


MODES = {
    # mode: words used on the pages. "fill": top = placement over bottom. "cut": bottom = excavated surface,
    # top = original ground, so the volume between them is the excavation.
    "fill": {"net": "NET FILL", "depth": "Fill depth (m)", "max": "Max fill depth", "cmap": "jet",
             "this": ("orange", "this report (fill)"), "other": "cut (top below earlier surface)",
             "top_row": "Top surface", "bottom_row": "Bottom surface", "surveyed": "Placement surveyed",
             "top_role": "Top (placement)", "bottom_role": "Bottom", "top_line": "top", "bottom_line": "bottom"},
    "cut": {"net": "NET CUT", "depth": "Cut depth (m)", "max": "Max cut depth", "cmap": "YlOrRd",
            "this": ("#ef4444", "this report (excavation)"), "other": "fill (excavated surface above original)",
            "top_row": "Original ground", "bottom_row": "Excavated surface", "surveyed": "Excavation surveyed",
            "top_role": "Original ground", "bottom_role": "Excavated surface",
            "top_line": "original ground", "bottom_line": "excavated surface"},
}


def report_mode(rep, job):
    """'fill' (default) or 'cut', from the report entry, else the job."""
    mode = str(rep.get("mode", job.get("mode", "fill"))).lower()
    if mode not in MODES:
        raise ValueError(f"{rep.get('name', '?')}: mode must be 'fill' or 'cut', not {mode!r}")
    return mode


def read_footprint(path):
    """Union (shapely, east/north) of the closed polylines in a design-footprint DXF."""
    from shapely import Polygon, unary_union
    polys = [Polygon(p).buffer(0) for p in io.read_polygons(path)]
    polys = [p for p in polys if p.area > 0]
    if not polys:
        raise ValueError(f"{path}: no closed polylines for a footprint")
    return unary_union(polys)


def volume_inside(initial, final, boundary, footprint):
    """isopach (cut, fill, area) inside both `boundary` (east/north) and the shapely `footprint`.
    Pieces are taken by their outer ring: a footprint with holes counts the holes as inside."""
    from shapely import Polygon
    inter = Polygon(boundary).buffer(0).intersection(footprint)
    cut = fill = area = 0.0
    for p in getattr(inter, "geoms", [inter]):
        if p.geom_type != "Polygon" or p.area < 1e-6:
            continue
        r = isopach.isopach(initial, final, polygon=np.asarray(p.exterior.coords)[:-1])
        cut += r.cut; fill += r.fill; area += r.area_compared
    return cut, fill, area


def plan_grid(Pb, Fb, Pt, Ft, boundary, cells=800, min_step=0.02):
    """Depth (top - bottom) for the plan view: both TINs sampled at cell centres of a grid over `boundary`
    ((k, 2) east/north), about `cells` across the longer side (not finer than `min_step` m). Cells outside the
    boundary or off either TIN are NaN. Returns (grid (ny, nx), (e0, n0, e1, n1) cell-edge extent)."""
    b = np.asarray(boundary, float)[:, :2]
    e0, n0 = b.min(axis=0)
    e1, n1 = b.max(axis=0)
    step = max(max(e1 - e0, n1 - n0) / cells, min_step)
    nx, ny = int(np.ceil((e1 - e0) / step)) + 1, int(np.ceil((n1 - n0) / step)) + 1
    E, N = np.meshgrid(e0 + (np.arange(nx) + 0.5) * step, n0 + (np.arange(ny) + 0.5) * step)
    E, N = E.ravel(), N.ravel()
    g = np.full(E.shape, np.nan)
    k = compare.inside(b, E, N)
    g[k] = compare.Sampler(Pt, Ft)(E[k], N[k]) - compare.Sampler(Pb, Fb)(E[k], N[k])
    return g.reshape(ny, nx), (e0, n0, e0 + nx * step, n0 + ny * step)


def _plan_page(pdf, Pb, Fb, Pt, Ft, boundary, corridor, ortho_loader, ortho_date=None,
               s_sec=None, plan_step=5.0, half_width=4.5, figsize=(8.5, 11), mode="fill", footprint=None,
               footprint_label="design footprint", footprint_color="cyan", shots=True):
    """shots=False leaves out the measured surface's vertices and triangles (e.g. a top built from design, not
    survey, where its vertices would read as shots)."""
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    words = MODES[mode]

    from matplotlib.patches import Polygon as MplPolygon
    grid, gext = plan_grid(Pb, Fb, Pt, Ft, boundary)
    img, ext = ortho_loader()
    ce, cn = float(boundary[:, 0].mean()), float(boundary[:, 1].mean())
    half = max(float(np.ptp(boundary[:, 0])), float(np.ptp(boundary[:, 1]))) / 2.0 + 8.0
    fg = "white" if img is not None else "0.15"

    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0.08, 0.2, 0.84, 0.65])
    if img is not None:
        oe0, oe1, on0, on1 = ext
        ax.imshow(img, extent=(oe0 - ce, oe1 - ce, on0 - cn, on1 - cn), interpolation="bilinear")
    else:
        ax.set_facecolor("#f2f2f2")
    # depth = top - bottom sampled on a fine grid, clipped to the boundary (whole TIN faces reach past a concave
    # boundary, and shading between vertices smears steps in a surface); measured surface's triangles drawn over it
    clip = MplPolygon(np.c_[boundary[:, 0] - ce, boundary[:, 1] - cn], closed=True, fc="none", ec="none")
    ax.add_patch(clip)
    tc = ax.imshow(grid, origin="lower", extent=(gext[0] - ce, gext[2] - ce, gext[1] - cn, gext[3] - cn),
                   cmap=words["cmap"], alpha=0.75, vmin=0, interpolation="nearest", zorder=2)
    tc.set_clip_path(clip)
    Pm, Fm = (Pb, Fb) if mode == "cut" else (Pt, Ft)
    if shots:
        for ln in ax.triplot(mtri.Triangulation(Pm[:, 1] - ce, Pm[:, 0] - cn, Fm), lw=0.3, color="k", alpha=0.4,
                             zorder=3):
            ln.set_clip_path(clip)
    ax.plot(np.r_[boundary[:, 0], boundary[0, 0]] - ce, np.r_[boundary[:, 1], boundary[0, 1]] - cn, "r-", lw=1)
    if shots:
        ax.plot(Pm[:, 1] - ce, Pm[:, 0] - cn, "o", ms=3.2, mfc="white", mec="black", mew=0.65, zorder=6)
    if footprint is not None:
        for k, p in enumerate(getattr(footprint, "geoms", [footprint])):
            x, y = p.exterior.xy
            ax.plot(np.asarray(x) - ce, np.asarray(y) - cn, "--", color=footprint_color, lw=1.6, zorder=7,
                    label=footprint_label if k == 0 else None)
        ax.legend(loc="lower right", fontsize=8, framealpha=0.8)

    sa = corridor.alignment.station_offset(boundary[:, 1], boundary[:, 0])[0]
    for s in np.arange(np.ceil(sa.min() / plan_step) * plan_step, sa.max() + 1e-6, plan_step):
        n, e = corridor.alignment.point(s, 0.0)
        ax.plot(e - ce, n - cn, "+", color=fg, ms=7)
        ax.annotate(fmt_sta(s, 1), (e - ce, n - cn), xytext=(8, 4), textcoords="offset points",
                    fontsize=7, color=fg, weight="bold")
    secs = [] if s_sec is None else (list(s_sec) if np.ndim(s_sec) else [s_sec])
    for i, st in enumerate(secs):                       # section lines A-A, B-B, ...
        n, e = corridor.alignment.point(st, np.array([-half_width, half_width]))
        ax.plot(e - ce, n - cn, "-", color=fg, lw=1.5)
        for k in (0, 1):
            ax.text(e[k] - ce, n[k] - cn, chr(65 + i), color="white", weight="bold", fontsize=10,
                    ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.2", fc="black", ec="white", lw=0.8))

    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    maputil.scale_bar(ax, corner="lower left")          # nice length (~1/5 of the view), not a fixed 5 m
    maputil.north_arrow(ax, size_in=0.6, corner="upper right", label="", background_alpha=0.0)
    cax = fig.add_axes([0.25, 0.14, 0.5, 0.015])
    fig.colorbar(tc, cax=cax, orientation="horizontal", label=words["depth"])
    if ortho_date:
        fig.text(0.08, 0.1, f"Orthophoto {ortho_date}", fontsize=7, color="0.4")
    pdf.savefig(fig)
    plt.close(fig)


def _draw_design(ax, design, s, corridor, zs):
    import matplotlib.pyplot as plt

    if not design or corridor.profile is None:
        return
    zp = float(corridor.profile.elevation(s))
    for item in design:
        if "from" in item and s < float(item["from"]):
            continue
        if "to" in item and s >= float(item["to"]):
            continue
        shape = item.get("shape")
        if shape == "box":
            w = float(item["w"])
            h = float(item["h"])
            top = float(item.get("top", 0.0))
            cx = float(item.get("cx", 0.0))
            ax.add_patch(plt.Rectangle((cx - w / 2.0, zp + top - h), w, h,
                                       fc=item.get("fc", "0.75"), ec=item.get("ec", "0.3"),
                                       lw=float(item.get("lw", 0.8)), label=item.get("label")))
            zs.append(np.array([zp + top - h, zp + top]))  # whole box in view (its top was cut off by the frame)
        elif shape == "circles":
            r = float(item["d"]) / 2.0
            xs_c = [float(v) for v in item["x"]]
            zs_c = [float(v) for v in item["z"]]
            first = True
            for dz in zs_c:
                for x in xs_c:
                    ax.add_patch(plt.Circle((x, zp + dz), r,
                                            fc=item.get("fc", "white"), ec=item.get("ec", "purple"),
                                            lw=float(item.get("lw", 0.8)),
                                            label=item.get("label") if first else None))
                    first = False
            if zs_c:
                zs.append(np.array([zp + min(zs_c) - r]))
        else:
            raise ValueError(f"unknown design shape {shape!r} (expected 'box' or 'circles')")


def _section_page(pdf, s, Pb, Fb, Pt, Ft, boundary, corridor, base_spec, resolve_report,
                  field=None, base_dir=None, design=None, base_label="trench bottom", half_width=4.5, label="A",
                  figsize=(8.5, 11), mode="fill", earlier_label="earlier placements", earlier_color="0.85"):
    import matplotlib.pyplot as plt

    words = MODES[mode]
    offs = np.linspace(-half_width, half_width, 901)
    n, e = corridor.alignment.point(s, offs)
    in_bnd = compare.inside(boundary, e, n)
    zb = compare.Sampler(Pb, Fb)(e, n)
    zt = compare.Sampler(Pt, Ft)(e, n)
    zb[~in_bnd] = np.nan
    zt[~in_bnd] = np.nan

    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0.1, 0.3, 0.82, 0.55])
    zs = [zb, zt]
    ax.fill_between(offs, zb, zt, where=np.isfinite(zb) & np.isfinite(zt) & (zt > zb),
                    color=words["this"][0], alpha=0.6, label=words["this"][1], lw=0)
    cut = np.isfinite(zb) & np.isfinite(zt) & (zt < zb - 0.005)
    if cut.any():
        ax.fill_between(offs, zt, zb, where=cut, color="0.6", alpha=0.6, lw=0, label=words["other"])

    # base line / earlier placements: fill reports; a cut report only when the job names a base
    if mode == "fill" or (base_spec and base_spec != "self"):
        zbase = base_profile(base_spec, s, offs, zb, corridor, resolve_report, field=field, base_dir=base_dir)
        under = np.isfinite(zbase) & np.isfinite(zb) & (zb > zbase + 0.005)
        if under.any():
            ax.fill_between(offs, zbase, zb, where=under, color=earlier_color, lw=0, label=earlier_label)
        ax.plot(offs, zbase, "-", color="tab:blue", lw=1.6, label=base_label)
        zs.append(zbase)
    ax.plot(offs, zt, "k-", lw=1.2, label=words["top_line"])
    ax.plot(offs, zb, "k--", lw=1, label=words["bottom_line"])

    _draw_design(ax, design, s, corridor, zs)

    allz = np.concatenate(zs)
    lo, hi = float(np.nanmin(allz)) - 0.25, float(np.nanmax(allz)) + 0.25
    xo = offs[np.isfinite(zb) | np.isfinite(zt)]
    x0, x1 = float(xo.min()) - 0.5, float(xo.max()) + 0.5
    ax.set_ylim(lo, hi)
    ax.set_xlim(x0, x1)
    ax.set_aspect(1, adjustable="box")
    ax.grid(alpha=0.3)
    ax.set_xlabel("Offset from CL (m), looking up-station")
    ax.set_ylabel("Elevation (m)")
    ax.set_title(f"Section {label}-{label} at {fmt_sta(s, 1)}   (true scale)", fontsize=10)
    fig.canvas.draw()
    pos = ax.get_position()
    ax.set_position([pos.x0, 0.62 - pos.height / 2, pos.width, pos.height])
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", ncol=2, fontsize=8, frameon=False,
               bbox_to_anchor=(pos.x0, 0.62 - pos.height / 2 - 0.05))
    pdf.savefig(fig)
    plt.close(fig)


def svg_inline_css(svg):
    """Copy simple `<style>` class rules (`.cls{fill:#00376a}`) onto the elements as `style="..."`.

    MuPDF ignores SVG `<style>` blocks, so a logo coloured through CSS classes (as Illustrator exports them) came
    out black. Only plain class selectors are handled, which is what logo exports use.
    """
    import re
    css = "".join(re.findall(r"<style[^>]*>(.*?)</style>", svg, re.S))
    rules = {}
    for sels, body in re.findall(r"([^{}]+)\{([^}]*)\}", css):
        for sel in sels.split(","):
            sel = sel.strip()
            if sel.startswith(".") and re.fullmatch(r"\.[\w-]+", sel):
                rules[sel[1:]] = (rules.get(sel[1:], "") + ";" + body.strip()).strip(";")
    if not rules:
        return svg

    def _sub(m):
        style = ";".join(rules[c] for c in m.group(1).split() if c in rules)
        return f'style="{style}"' if style else m.group(0)

    return re.sub(r'class="([^"]+)"', _sub, svg)


def _open_logo_doc(path):
    import pymupdf
    if str(path).lower().endswith(".svg"):
        with open(path, encoding="utf-8") as fh:
            return pymupdf.open("svg", svg_inline_css(fh.read()).encode("utf-8"))
    return pymupdf.open(str(path))


def add_header_footer(path, logo_path=None, project="", now=None):
    """Stamp vector logo top right and footer (path, timestamp, user, project, page i of N) on every page."""
    import pymupdf

    now = now or datetime.datetime.now()
    doc = pymupdf.open(str(path))
    logo = None
    try:
        if logo_path and os.path.isfile(logo_path):
            raw = _open_logo_doc(logo_path)
            logo = raw if raw.is_pdf else pymupdf.open("pdf", raw.convert_to_pdf())
            if logo is not raw:
                raw.close()
        stamp = f"Generated {fielddata.nice_date(now.date())} {now:%H:%M} by {getpass.getuser()}"
        if project:
            stamp += f"   |   {project}"
        grey = (0.35, 0.35, 0.35)
        for i, page in enumerate(doc):
            W, H = page.rect.width, page.rect.height
            if logo is not None:
                page.show_pdf_page(pymupdf.Rect(W - 36 - 150, 24, W - 36, 54), logo, 0)
            page.draw_line((36, H - 34), (W - 36, H - 34), color=(0.7, 0.7, 0.7), width=0.5)
            page.insert_text((36, H - 24), str(path), fontsize=6.5, fontname="helv", color=grey)
            page.insert_text((36, H - 15), stamp, fontsize=6.5, fontname="helv", color=grey)
            txt = f"Page {i + 1} of {len(doc)}"
            page.insert_text((W - 36 - pymupdf.get_text_length(txt, "helv", 6.5), H - 15),
                             txt, fontsize=6.5, fontname="helv", color=grey)
        doc.saveIncr()
    finally:
        if logo is not None:
            logo.close()
        doc.close()


def _open_output_path(out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(str(out_dir), f"{name} Volume Report.pdf")
    try:
        open(out, "ab").close()
    except PermissionError:
        out = out[:-4] + " (NEW).pdf"
        print(f"  ! old PDF is open, wrote {os.path.basename(out)} instead")
    return out


def build_report(job, rep, corridor, out_dir, field=None, ortho_loader=None, surface_cache=None, report_map=None):
    """Build one 3-page volume report PDF and return its summary dict."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    name = rep["name"]
    base_dir = job["_base"]
    year = int(job.get("year", datetime.date.today().year))
    surface_cache = {} if surface_cache is None else surface_cache
    report_map = report_map or {r["name"]: r for r in job.get("reports", [])}
    ortho_loader = ortho_loader or _make_ortho_loader(job, corridor)

    def _resolve(rname):
        if rname not in surface_cache:
            if rname not in report_map:
                raise KeyError(f"referenced report {rname!r} not found in job")
            surface_cache[rname] = _build_report_surfaces(report_map[rname], job, corridor, field)
        return surface_cache[rname]

    mode = report_mode(rep, job)
    words = MODES[mode]
    Pb, Fb, Pt, Ft, boundary = _resolve(name)
    # fill: bottom -> top, the placement is fill. cut: original ground (top) -> excavated surface (bottom).
    initial, final = ((Pb, Fb), (Pt, Ft)) if mode == "fill" else ((Pt, Ft), (Pb, Fb))
    r = isopach.isopach(initial, final, polygon=boundary)
    main = float(r.fill if mode == "fill" else r.cut)
    max_main = float(r.max_fill if mode == "fill" else r.max_cut)

    sa = corridor.alignment.station_offset(boundary[:, 1], boundary[:, 0])[0]
    s_min, s_max = float(sa.min()), float(sa.max())

    lines = [
        ("Stations", f"{fmt_sta(s_min, 1)} to {fmt_sta(s_max, 1)}"),
        (words["bottom_row"], rep.get("bottom_desc", "")),
        (words["top_row"], rep.get("top_desc", "")),
        ("", ""),
        ("Fill", f"{r.fill:.1f} m\u00b3"),
        ("Cut", f"{r.cut:.1f} m\u00b3"),
        ("Area", f"{r.area_compared:.1f} m\u00b2"),
        (words["max"], f"{max_main:.2f} m"),
    ]
    if mode == "cut":
        lines[4], lines[5] = lines[5], lines[4]
    if rep.get("hide_zero_cut") and mode == "fill" and round(float(r.cut), 1) == 0.0:
        lines = [ln for ln in lines if ln[0] != "Cut"]  # a "0.0 m³" cut line says nothing on a fill report

    footprint, inside_v = None, None
    fp_path = rep.get("footprint_dxf", job.get("footprint_dxf"))
    fp_label = rep.get("footprint_label", job.get("footprint_label", "design footprint"))
    fp_color = rep.get("footprint_color", job.get("footprint_color", "cyan"))
    if fp_path:
        footprint = read_footprint(_resolve_path(fp_path, base_dir, "footprint_dxf"))
        c_in, f_in, a_in = volume_inside(initial, final, boundary, footprint)
        inside_v = (c_in if mode == "cut" else f_in, a_in)
        word = "cut" if mode == "cut" else "fill"
        lines += [("Inside footprint", f"{inside_v[0]:.1f} m\u00b3 {word} over {a_in:.1f} m\u00b2  ({fp_label})"),
                  ("Outside it", f"{main - inside_v[0]:.1f} m\u00b3 {word} over {r.area_compared - a_in:.1f} m\u00b2")]

    top_files, bot_files = [], []
    sources = rep.get("sources") or {}
    if field is not None and sources:
        if sources.get("top"):
            top_files = field.files_used(sources["top"], s_min, s_max, corridor)
        if sources.get("bottom"):
            bot_files = sorted(field.files_used(sources["bottom"], s_min, s_max, corridor),
                               key=lambda x: (x[1], x[0]), reverse=True)
    dates = sorted({d for _, d in (top_files if mode == "fill" else bot_files)})
    if dates:
        lines.insert(1, (words["surveyed"], " and ".join(fielddata.nice_date(d) for d in dates)))
    lines = [(k, fielddata.readable(v, year)) for k, v in lines]

    net, dv, stamp = main, 0.0, None
    ded = rep.get("deduction")
    if ded:
        dv, _, stamp = deduction_volume(ded, corridor)
        net -= dv

    out = _open_output_path(out_dir, name)
    rxl_stem = os.path.splitext(os.path.basename(_resolve_path(job.get("alignment"), base_dir, "alignment")))[0]
    ortho_date = (job.get("ortho") or {}).get("date", "")
    title = job.get("title", "Volume Report")
    subtitle = job.get("subtitle", "")
    crs_note = job.get("crs_note", "")
    today = datetime.date.today()
    date_line = f"Report date {fielddata.nice_date(today)}" + (f"    {crs_note}" if crs_note else "")
    sub_line = f"{subtitle}    {name}" if subtitle else name

    footer_tpl = job.get("footer_note")
    if footer_tpl:
        footer_note = footer_tpl.format(alignment=rxl_stem, ortho_date=ortho_date)
    else:
        footer_note = f"Stations on alignment {rxl_stem}.  Volumes TIN to TIN (isopach)."
        if ortho_date:
            footer_note += f"  Orthophoto {ortho_date}."

    half_w = float(job.get("section_half_width", 4.5))
    plan_step = float(job.get("plan_step", 5.0))
    loc_step = float(job.get("locator_step", 50.0))
    base_label = rep.get("base_label", job.get("base_label", "trench bottom"))

    figsize = page_figsize(job.get("page_size", "letter"))
    wide = figsize[0] > figsize[1]

    def xf(f):          # text columns keep their letter-page position in inches; landscape puts the map beside them
        return f * 8.5 / figsize[0]

    with PdfPages(out) as pdf:
        # Page 1: summary + locator
        fig = plt.figure(figsize=figsize)
        fig.text(xf(0.08), 0.93, title, fontsize=15, weight="bold")
        fig.text(xf(0.08), 0.905, sub_line, fontsize=11)
        fig.text(xf(0.08), 0.885, date_line, fontsize=9, color="0.3")
        y = 0.83
        for k, v in lines:
            fig.text(xf(0.08), y, k, fontsize=10, weight="bold")
            fig.text(xf(0.3), y, v, fontsize=10)
            y -= 0.027
        y -= 0.02
        if stamp:
            fig.text(xf(0.08), y, stamp, fontsize=9.5, color="firebrick")
            y -= 0.035
        fig.text(xf(0.08), y, f"{words['net']} = {net:.1f} m\u00b3", fontsize=12, weight="bold")
        y -= 0.045
        if top_files or bot_files:
            fig.text(xf(0.08), y, "Field data", fontsize=10, weight="bold")
            y -= 0.022
            roles = [(words["top_role"], top_files), (words["bottom_role"], bot_files)]
            for role, files in (roles if mode == "fill" else roles[::-1]):
                for i, (f, d) in enumerate(files):
                    fig.text(xf(0.08), y, role if i == 0 else "", fontsize=8.5, color="0.25")
                    fig.text(xf(0.3), y, fielddata.nice_date(d), fontsize=8.5)
                    fig.text(xf(0.47), y, f, fontsize=8.5, color="0.3")
                    y -= 0.019
        if wide:        # locator to the right of the text, full height
            loc_rect = [0.56, 0.1, 0.4, 0.78]
        else:
            loc_rect = [0.08, 0.08, 0.84, max(0.12, y - 0.03 - 0.08)]
        _draw_locator(fig, loc_rect, boundary, corridor, ortho_loader, step=loc_step)
        fig.text(xf(0.08), 0.06, footer_note, fontsize=7, color="0.4")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: plan of fill depth
        # job file override (a station or a list, one section page each), e.g. away from a structure edge
        sec_cfg = rep.get("section_station")
        if sec_cfg is None:
            secs = [section_station(Pb, Fb, Pt, Ft, boundary, s_min, s_max, corridor, half_width=half_w,
                                    shots=Pb if mode == "cut" else None)]
        else:
            secs = [float(x) for x in (sec_cfg if isinstance(sec_cfg, (list, tuple)) else [sec_cfg])]
            if not secs or len(secs) > 26:
                raise ValueError(f"{name}: section_station needs 1-26 stations")
        _plan_page(pdf, Pb, Fb, Pt, Ft, boundary, corridor, ortho_loader,
                   ortho_date=ortho_date, s_sec=secs, plan_step=plan_step, half_width=half_w, figsize=figsize,
                   mode=mode, footprint=footprint, footprint_label=fp_label, footprint_color=fp_color,
                   shots=rep.get("plan_shots", job.get("plan_shots", True)))

        # Page 3+: cross-sections A-A, B-B, ...
        for i, st in enumerate(secs):
            _section_page(pdf, st, Pb, Fb, Pt, Ft, boundary, corridor, rep.get("base", "self"),
                          _resolve, field=field, base_dir=base_dir, design=job.get("design"),
                          base_label=base_label, half_width=half_w, label=chr(65 + i), figsize=figsize,
                          mode=mode,
                          earlier_label=rep.get("earlier_label", job.get("earlier_label", "earlier placements")),
                          earlier_color=rep.get("earlier_color", job.get("earlier_color", "0.85")))

    site, site_dir = load_site(base_dir)
    logo_path = _resolve_path(job.get("logo"), base_dir)
    if not logo_path and site.get("logo"):
        logo_path = _resolve_path(site.get("logo"), site_dir)
    project_name = job.get("project") or site.get("project", "")
    add_header_footer(out, logo_path=logo_path, project=project_name)

    return {
        "name": name,
        "mode": mode,
        "pdf": out,
        "stations": (s_min, s_max),
        "section_station": float(secs[0]),
        "section_stations": [float(x) for x in secs],
        "fill": float(r.fill),
        "cut": float(r.cut),
        "area_compared": float(r.area_compared),
        "area_boundary": float(r.area_boundary),
        "max_fill": float(r.max_fill),
        "max_cut": float(r.max_cut),
        "deduction": float(dv),
        "deduction_text": stamp,
        "net": float(net),
        "inside_footprint": None if inside_v is None else float(inside_v[0]),
        "inside_footprint_area": None if inside_v is None else float(inside_v[1]),
        "outside_footprint": None if inside_v is None else float(main - inside_v[0]),
    }


def run(job_path_or_dict, names=None, out_dir=None, overwrite=False, check_only=False):
    """Run all reports (or those named in `names`) from a volume-report job JSON/dict.

    Existing report PDFs are never replaced unless `overwrite`: the job's `out_dir` is often the folder of reports
    already sent, so a trial run goes to `out_dir=` somewhere else. Checked for all reports before any is built.
    With a fill history (see surfpatch.fillhistory) every fill report is first compared with the lifts placed before it, and
    FillCheckError stops all of them when fill is counted twice or left out; the lifts are saved when `out_dir` is not given.
    `check_only` does the comparison and writes nothing.
    Returns a list of per-report result dicts.
    """
    job = load_job(job_path_or_dict)
    base_dir = job["_base"]
    reports = job.get("reports", [])
    report_map = {r["name"]: r for r in reports}
    if names:
        missing = [n for n in names if n not in report_map]
        if missing:
            raise KeyError(f"unknown report(s): {missing}. Available: {list(report_map)}")
        todo = [report_map[n] for n in names]
    else:
        todo = reports

    target_dir = str(out_dir) if out_dir is not None else _resolve_path(job.get("out_dir", "."), base_dir, "out_dir")
    existing = [r["name"] for r in todo
                if os.path.exists(os.path.join(target_dir, f"{r['name']} Volume Report.pdf"))]
    if existing and not overwrite and not check_only:
        raise FileExistsError(f"{len(existing)} report PDF(s) already in {target_dir}: {existing}. "
                              "Use --overwrite (overwrite=True) to replace them, or --out to write elsewhere.")

    rxl_path = _resolve_path(job.get("alignment"), base_dir, "alignment")
    corridor = Corridor.load(rxl_path)
    year = int(job.get("year", datetime.date.today().year))
    field = fielddata.FieldData(job["field"], year, base_dir=base_dir) if job.get("field") else None

    ortho_loader = _make_ortho_loader(job, corridor)
    surface_cache = {}
    checks, where = _check_fill(job, todo, corridor, field, year, surface_cache)
    if check_only:
        return [{"name": n, **c} for n, c in checks.items()]
    results = []
    for rep in todo:
        res = build_report(job, rep, corridor, target_dir, field=field,
                           ortho_loader=ortho_loader, surface_cache=surface_cache, report_map=report_map)
        c = checks.get(rep["name"], {})
        res.update(checks=c.get("issues", []), compared=c.get("compared", []), notes=c.get("notes", []), saved=None)
        if c and where and out_dir is None and not c["twin"]:
            from . import fillhistory
            try:
                res["saved"] = str(fillhistory.save(where, c["lift"], fill=round(res["fill"], 3), cut=round(res["cut"], 3), net=round(res["net"], 3), accept=rep.get("accept") or {}, pdf=str(res["pdf"])))
            except OSError as e:                      # the PDF is out already: say so, don't fail
                res["notes"] = res["notes"] + [f"NOT saved to the fill history, so the next lift will not be compared with it: {e}"]
        results.append(res)
    return results


def _check_fill(job, todo, corridor, field, year, surface_cache):
    """Compare each fill report with the lifts placed before it: ({name: {issues, compared, notes, twin, lift}}, history folder)."""
    from . import fillhistory, review3d
    where = fillhistory.folder(job)
    if not where:
        return {}, None
    out, stop, earlier = {}, [], []
    for rep in todo:
        if report_mode(rep, job) != "fill":
            continue
        name = rep["name"]
        S = surface_cache[name] = surface_cache.get(name) or _build_report_surfaces(rep, job, corridor, field)
        full = review3d.load_lift(rep, year, field, corridor, S, corridor, concrete=bool(rep.get("concrete")))
        new = {**full, **{k: v for k, v in fillhistory.lift(name, *S, concrete=rep.get("concrete"), placed=rep.get("placed")).items() if k not in ("used", "used_names", "uncounted", "unc_at")}}
        hist, notes = fillhistory.read(where, new["poly"])
        hist = [l for l in hist if l["name"] not in {e["name"] for e in earlier}] + earlier         # this job's own version wins
        issues, compared, twin = fillhistory.check(new, sorted(hist, key=fillhistory.order), corridor, job.get("checks"))
        if twin:
            notes = notes + [f"same area and top as {twin}, so it was treated as that lift and is not saved again"]
        out[name] = dict(issues=issues, compared=compared, notes=notes, twin=twin, lift=new)
        stop += [(name, q) for q in fillhistory.stops(issues, rep.get("accept"))]
        earlier.append(new)
    if stop:
        words = "\n".join(f"  {n}, {fmt_sta(q['sta'])}, {abs(q['off']):.1f} m {'right' if q['off'] > 0 else 'left'}: {q['text']}" for n, q in stop)
        keys = " and ".join(sorted({f'"{fillhistory.STOPS[q["kind"]]}"' for _, q in stop}))
        raise fillhistory.FillCheckError(f"no PDF written, the fill does not fit what was reported before:\n{words}\nFix the surface or boundary. If it is right on site, "
                                         f"add \"accept\" to the report entry in the job file with {keys} and the reason.")
    return out, where
