"""Latest-scan composite C-F map: every wall scan stacked newest first, newest scan wins at each spot.

Works in the unrolled wall view (station x elevation), per wall, newest scan first:
  - a scan's coverage = its own scan mesh (triangles with edges <= max_edge), grown by edge_pad m;
  - an older scan keeps only the points outside everything newer scans already cover.
The surviving points go to one CSV (names prefixed with the scan date) and through cfmap.run with dashed, labelled
outlines of the area each scan governs. Also writes a scan-date map, a scan-use table (how far the wall moved
between an older scan and the newer one that replaced it), an audit CSV of every point of every scan, and puts a
Cover / Scan File Index page in front of the sheets.

Scans = cfg["history"] (folder, pattern, exclude), the same key cfmap uses for the "changes since the last scan" cover;
order = YYMMDD at the start of the file name, then file modified time. Options in cfg["latest"] (all optional):
  name           output file prefix (default "latest scan"); files are "<name> <first>-<last date>..."
                 (+ b, c, ... for the 2nd, 3rd scan of the last date, so each new scan gives a new file)
  title          sheet title ({wall} allowed); drawing_no; cover_title (cover page heading)
  edge_pad       m a newer scan wins past its own mesh edge (default 0.5)
  audit_surface  {"path": LandXML, "column": "above_x_m"}: audit gets the height of each above-the-wall-top point
                 above this surface (e.g. the bench / shelf design above the brow)

    python -m surfpatch cflatest CONFIG --out DIR [--since YYMMDD] [--until YYMMDD]
"""
import csv
import datetime
from pathlib import Path

import numpy as np

from . import cfmap
from .cfchange import scan_date

EDGE_PAD = 0.5


def find_scans(cfg, since=None, until=None):
    """[(date, path)] of cfg["history"] scans, newest first (date, then modified time)."""
    h = cfg["history"]
    exclude = set(h.get("exclude", []))
    out = []
    for p in Path(h["folder"]).glob(h.get("pattern", "*.csv")):
        d = scan_date(p)
        if not p.is_file() or not d or p.name in exclude:
            continue
        if (since and d < since) or (until and d > until):
            continue
        out.append((d, p.stat().st_mtime, p))
    return [(d, p) for d, _, p in sorted(out, key=lambda t: (t[0], t[1], t[2].name), reverse=True)]


def unrolled(design, cfg, P):
    """(station, offset, side, section distance, ok, reason) per point, with the reason a point is not used."""
    s, o = design.al.station_offset(P[:, 1], P[:, 0])
    lo, hi = design.cor.extent
    side = np.where(o < 0, "L", "R")
    reason = np.full(len(P), "", dtype=object)
    ok = (s > lo) & (s < hi) & np.isin(side, list(design.walls))
    reason[~ok] = "NOT USED: OUTSIDE THE DESIGN STATIONS"
    toe = np.array([design.wall_line(s[i], side[i])[1] if ok[i] else np.inf for i in range(len(s))])
    floor = ok & (P[:, 2] < toe + cfg["toe_margin"])
    reason[floor] = f"NOT USED: FLOOR (BELOW WALL TOE + {cfg['toe_margin']:g} m)"
    ok &= ~floor
    d = np.full(len(P), np.nan)
    d[ok] = design.section_distance(s[ok], o[ok], P[ok, 2])
    far = ok & (np.abs(np.nan_to_num(d, nan=1e9)) > cfg["max_dist"])
    reason[far] = f"NOT USED: MORE THAN {cfg['max_dist']:g} m FROM THE DESIGN WALL"
    ok &= ~far
    return s, o, side, d, ok, reason


def footprint(s, z, max_edge):
    import shapely
    from shapely import unary_union
    if len(s) < 3:
        return shapely.Polygon()
    tri = cfmap.scan_mesh(s, z, max_edge)
    T = tri.triangles[~tri.mask] if tri.mask is not None else tri.triangles
    if not len(T):
        return shapely.Polygon()
    xy = np.stack([s, z], 1)[T]
    return unary_union(shapely.polygons(np.concatenate([xy, xy[:, :1]], 1))).buffer(0)


def run(cfg, out_dir, since=None, until=None):
    """Build the composite. Returns a summary dict (paths, scan-use table, per-wall stats)."""
    import shapely
    from matplotlib.tri import LinearTriInterpolator
    from shapely import contains_xy, unary_union
    cfg = cfmap.load_config(cfg)
    lat = cfg.get("latest") or {}
    pad = float(lat.get("edge_pad", EDGE_PAD))
    design = cfmap.Design(cfg)
    scans = find_scans(cfg, since, until)
    if not scans:
        raise ValueError("no scans found (cfg['history'])")
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    covered = {sd: shapely.Polygon() for sd in design.walls}
    newer = {sd: [] for sd in design.walls}        # (date, s, z, d) of scans already processed, for overlap QA
    rows, table, won = [], [], []
    kept_sz = {sd: [] for sd in design.walls}      # (station, elevation) of the points that made it to the map
    fps = {sd: [] for sd in design.walls}          # (date, coverage) newest first: who governs a replaced point
    audit = []                                     # every point of every scan, with what happened to it
    for date, path in scans:
        names, P = cfmap.read_scan([path], design)
        s, o, side, d, ok, reason = unrolled(design, cfg, P)
        status, gov, merged_row = reason.copy(), np.full(len(P), "", dtype=object), np.full(len(P), -1)
        for sd in design.walls:
            k = ok & (side == sd)
            if k.sum() < 3:
                status[k] = "NOT USED: FEWER THAN 3 POINTS ON THIS WALL"
                continue
            cov = covered[sd]
            shapely.prepare(cov)
            hidden = contains_xy(cov, s[k], P[k, 2]) if not cov.is_empty else np.zeros(k.sum(), bool)
            keep = np.flatnonzero(k)[~hidden]
            hid = np.flatnonzero(k)[hidden]
            for i in hid:
                gov[i] = next((nd for nd, f in fps[sd] if contains_xy(f, s[i], P[i, 2])), "")
                status[i] = "NOT USED: NEWER SCAN COVERS THIS SPOT"
            status[keep] = "USED"
            gov[keep] = date
            merged_row[keep] = np.arange(len(rows), len(rows) + len(keep))
            moved = []                              # older points a newer scan replaced vs that scan there
            for nd, ns, nz, ndist in newer[sd]:
                if not len(hid):
                    break
                v = np.ma.filled(LinearTriInterpolator(cfmap.scan_mesh(ns, nz, cfg["max_edge"]), ndist)(
                    s[hid], P[hid, 2]), np.nan)
                m = ~np.isnan(v)
                if m.sum() >= 5:
                    moved.append((nd, int(m.sum()), float(np.median(v[m] - d[hid][m])),
                                  float(np.mean(np.abs(v[m] - d[hid][m]) > 0.10))))
            fp = footprint(s[k], P[k, 2], cfg["max_edge"]).buffer(pad)
            region = fp.difference(cov)
            won.append((sd, date, path.name, region))
            shapely.prepare(fp)
            fps[sd].append((date, fp))
            covered[sd] = unary_union([cov, fp])
            newer[sd].append((date, s[k], P[k, 2], d[k]))
            table.append([cfg["wall_names"].get(sd, sd), date, path.name, int(k.sum()), len(keep),
                          round(region.area, 1), "; ".join(f"{nd}: n={n} med {md:+.3f} m, {f:.0%} moved>0.10"
                                                           for nd, n, md, f in moved[:3])])
            kept_sz[sd].append(np.c_[s[keep], P[keep, 2]])
            for i in keep:
                rows.append([f"{date}_{names[i]}".replace(",", " "), round(P[i, 1], 3), round(P[i, 0], 3),
                             round(P[i, 2], 3), f"{date} {cfg['wall_names'].get(sd, sd)}"])
        for i in range(len(P)):
            onwall = side[i] in design.walls and reason[i] != "NOT USED: OUTSIDE THE DESIGN STATIONS"
            audit.append({"scan_date": date, "scan_file": path.name, "point": names[i] if i < len(names) else "",
                          "northing": round(P[i, 1], 3), "easting": round(P[i, 0], 3), "elevation": round(P[i, 2], 3),
                          "wall": cfg["wall_names"].get(side[i], "") if onwall else "",
                          "station": round(s[i], 3) if onwall else "", "offset": round(o[i], 3) if onwall else "",
                          "status": status[i], "governing_scan": gov[i],
                          "cf_section": "" if np.isnan(d[i]) else cfmap.cf_label(-d[i]), "_row": int(merged_row[i])})

    # one composite per scan added: the 2nd scan of the newest day gives "...-261205b", the 3rd "...c"
    nday = sum(1 for d, _ in scans if d == scans[0][0])
    span = f"{scans[-1][0]}-{scans[0][0]}" + ("" if nday == 1 else chr(ord("a") + nday - 1))
    stem = f"{lat.get('name', 'latest scan')} {span}"
    merged = out / f"{stem}.csv"
    with open(merged, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    use_csv = out / f"{stem} - scan use.csv"
    with open(use_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["wall", "date", "file", "pts on wall", "pts used", "area won m2 (unrolled)",
                    "older pts it replaced: newer minus older distance"])
        w.writerows(table)
    dates_pdf = out / f"{stem} - scan dates.pdf"
    date_map(won, design, cfg, dates_pdf)
    res = cfmap.run(map_config(cfg, won, kept_sz, scans), [merged], out, name=stem)
    audit_csv = out / f"{stem} - AUDIT all points.csv"
    counts = write_audit(audit, out / f"{stem} distances.csv", audit_csv, lat.get("audit_surface"))
    sheet = res["sheet"]
    if sheet and Path(sheet).exists():
        sheet = prepend_cover_page(sheet, cfg, scans, table, res["walls"], audit, span)
    return {"scans": scans, "span": span, "table": table, "merged": merged, "scan_use": use_csv,
            "scan_dates": dates_pdf, "audit": audit_csv, "audit_counts": counts, "sheet": sheet,
            "points": res["points"], "used": res["used"], "check_max_diff": res["check_max_diff"],
            "walls": res["walls"]}


def write_audit(audit, dist_csv, path, surface=None):
    """Every scan point: where it came from, whether the map used it (and if not, why / which scan replaced it),
    and its C-F as on the map (TBC labels: C = rock still to cut, F = overbreak). Returns {status: count}."""
    above_col, sampler = None, None
    if surface:
        from rxlkit.landxml import read_surface
        from .compare import Sampler
        srf = read_surface(surface["path"])
        sampler = Sampler(srf.points, np.asarray(srf.faces))
        above_col = surface.get("column", "above_surface_m")
    dist = list(csv.DictReader(open(dist_csv)))
    cols = ["scan_date", "scan_file", "point", "northing", "easting", "elevation", "wall", "station", "offset",
            "status", "governing_scan", "cf_map", "cf_section"] + ([above_col] if above_col else [])
    counts = {}
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        for r in audit:
            r["cf_map"] = ""
            if r["_row"] >= 0:
                m = dist[r["_row"]]
                if m.get("note") == "ABOVE DESIGN WALL TOP":
                    r["status"] = "NOT USED: ABOVE THE DESIGN WALL TOP / BROW (HATCHED ON THE MAP)"
                    if sampler is not None:
                        zi = float(sampler(r["easting"], r["northing"]))
                        r[above_col] = "" if np.isnan(zi) else round(r["elevation"] - zi, 3)
                elif m["used"] != "1" or m["dist"] == "":
                    r["status"] = "NOT USED: CLOUDCOMPARE DISTANCE MORE THAN MAX FROM THE WALL"
                else:
                    r["cf_map"] = cfmap.cf_label(-float(m["dist"]))
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            w.writerow(r)
    return counts


def map_config(cfg, won, kept_sz, scans):
    """cfg + one outlined region per (wall, scan date), clipped to the mapped outline, + a note naming each file."""
    from shapely import unary_union
    regions = []
    for sd, pts in kept_sz.items():
        if not pts:
            continue
        sz = np.vstack(pts)
        mapped = footprint(sz[:, 0], sz[:, 1], cfg["max_edge"])
        by_date = {}
        for wsd, date, _, region in won:
            if wsd == sd and not region.is_empty:
                by_date.setdefault(date, []).append(region)
        for date, parts in sorted(by_date.items()):
            g = unary_union(parts).intersection(mapped)
            polys = [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area >= 0.5]
            if polys:
                regions.append({"side": sd, "label": date, "polygons": [
                    [np.round(p.exterior.coords, 3).tolist()] + [np.round(h.coords, 3).tolist() for h in p.interiors]
                    for p in polys]})
    lat = cfg.get("latest") or {}
    sheet = dict(cfg.get("sheet", {}))
    for k in ("title", "drawing_no"):
        if lat.get(k):
            sheet[k] = lat[k]
    sheet["notes"] = list(sheet.get("notes", [])) + [
        "NEWEST SCAN WINS AT EACH SPOT; DASHED OUTLINE = SCAN AREA (LABEL = YYMMDD, START OF FILE NAME). LATER ROCK CHANGES NOT SHOWN.",
        "COLOURS BLEND BETWEEN NEIGHBOURING POINTS ACROSS SCAN SEAMS (DASHED LINES) AND MAY DIFFER FROM SINGLE-SCAN MAPS."]
    # The composite gets the scan index cover, not a 'changes' cover; and fixed sheets on round stations
    # (no gap_split) so page numbers stay put from one issue to the next as scans are added.
    return dict(cfg, regions=regions, region_legend="SCAN AREA (DASHED), LABEL = SCAN DATE YYMMDD", sheet=sheet,
                history=None, gap_split=None)


def date_map(won, design, cfg, pdf_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath

    sides = [sd for sd in ("L", "R") if sd in design.walls]
    dates = sorted({d for _, d, _, _ in won})
    cmap = plt.get_cmap("viridis")
    col = {d: cmap(i / max(1, len(dates) - 1)) for i, d in enumerate(dates)}
    fig, axs = plt.subplots(len(sides), 1, figsize=(17, 11))
    for ax, sd in zip(np.atleast_1d(axs), sides):
        for wsd, date, name, region in won:
            if wsd != sd or region.is_empty:
                continue
            for g in getattr(region, "geoms", [region]):
                if g.geom_type != "Polygon" or g.area < 0.05:
                    continue
                verts, codes = [], []
                for ring in [g.exterior, *g.interiors]:
                    c = np.asarray(ring.coords)
                    verts += c.tolist()
                    codes += [MPath.MOVETO] + [MPath.LINETO] * (len(c) - 2) + [MPath.CLOSEPOLY]
                ax.add_patch(PathPatch(MPath(verts, codes), fc=col[date], ec="k", lw=0.4, alpha=0.85))
                if g.area > 4:
                    p = g.representative_point()
                    ax.text(p.x, p.y, f"{date[2:4]}/{date[4:]}", ha="center", va="center", fontsize=6,
                            color="w" if dates.index(date) < len(dates) / 2 else "k")
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_title(f"{cfg['wall_names'].get(sd, sd)} WALL - which scan governs each area (labels MM/DD)", fontsize=10)
        ax.set_xlabel("station (m)")
        ax.set_ylabel("elevation (m)")
        ax.grid(lw=0.3, alpha=0.5)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=col[d]) for d in dates]
    fig.legend(handles, [f"20{d[:2]}-{d[2:4]}-{d[4:]}" for d in dates], loc="lower center", ncol=min(9, len(dates)),
               fontsize=8, title="scan date")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(pdf_path)
    plt.close(fig)


def _fmt_pages(pages):
    """Sorted 1-based PDF page numbers compactly, e.g. [2, 3, 4, 7] -> 'p. 2-4, 7'."""
    if not pages:
        return "Superseded"
    runs = []
    start = prev = pages[0]
    for p in pages[1:]:
        if p == prev + 1:
            prev = p
        else:
            runs.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = p
    runs.append(f"{start}-{prev}" if prev > start else str(start))
    return "p. " + ", ".join(runs)


def prepend_cover_page(tb_pdf, cfg, scans, table, walls, audit, span):
    """Prepend an 11x17 landscape Cover / Scan File Index page (page 1) to tb_pdf. Returns the PDF written."""
    import pymupdf

    file_pages = {p.name: set() for _, p in scans}
    page_dates = {i + 2: set() for i in range(len(walls))}
    for r in audit:
        if r["status"] != "USED" or r["station"] == "":
            continue
        st = float(r["station"])
        for i, w in enumerate(walls):
            if w["wall"] == r["wall"] and w["s0"] - 1e-3 <= st <= w["s1"] + 1e-3:
                file_pages.setdefault(r["scan_file"], set()).add(i + 2)
                page_dates[i + 2].add(r["scan_date"])

    use_by_file = {}
    for wname, date, fname, n_wall, n_used, area, _ in table:
        rec = use_by_file.setdefault(fname, {"walls": [], "n_wall": 0, "n_used": 0, "area": 0.0})
        if wname not in rec["walls"]:
            rec["walls"].append(wname)
        rec["n_wall"] += int(n_wall)
        rec["n_used"] += int(n_used)
        rec["area"] += float(area)

    sheet = cfg.get("sheet", {})
    lat = cfg.get("latest") or {}
    W, H, M = 1224.0, 792.0, 24.0
    NAVY, SLATE, LIGHT_BG = (0.12, 0.23, 0.35), (0.35, 0.42, 0.50), (0.95, 0.96, 0.98)
    MUTED, DARK, LINE = (0.52, 0.54, 0.58), (0.10, 0.12, 0.15), (0.78, 0.81, 0.85)

    def put(pg, x, y, txt, size, font="helv", color=DARK, right=False):
        if right:
            x -= pymupdf.get_text_length(txt, fontname=font, fontsize=size)
        pg.insert_text((x, y), txt, fontsize=size, fontname=font, color=color)

    cover = pymupdf.open()
    pg = cover.new_page(width=W, height=H)
    pg.draw_rect(pymupdf.Rect(M, M, W - M, H - M), color=NAVY, width=1.2)
    hdr_h = 66.0
    pg.draw_rect(pymupdf.Rect(M, M, W - M, M + hdr_h), color=NAVY, fill=NAVY)
    put(pg, M + 16, M + 25, sheet.get("project", ""), 10, "hebo", (0.82, 0.88, 0.95))
    put(pg, M + 16, M + 47, f"{lat.get('cover_title', 'LATEST-SCAN COMPOSITE C-F MAP')}  ({span})", 16, "hebo", (1, 1, 1))
    put(pg, M + 16, M + 60, f"COVER & SCAN FILE INDEX  |  {len(scans)} SOURCE SCANS  |  {len(walls)} C-F MAP SHEETS "
                            f"(PAGES 2-{len(walls) + 1})  |  DESIGN: {Path(cfg['alignment']).name}", 8.5, "helv",
        (0.85, 0.90, 0.96))
    logo_path = Path(sheet.get("logo", "")) if sheet.get("logo") else None
    if logo_path and logo_path.exists():
        badge = pymupdf.Rect(W - M - 196, M + 10, W - M - 10, M + hdr_h - 10)
        pg.draw_rect(badge, color=(1, 1, 1), fill=(1, 1, 1))
        try:
            if logo_path.suffix.lower() == ".svg":
                from .volreport import _open_logo_doc     # inlines CSS class colours (MuPDF ignores <style>)
                ldoc = _open_logo_doc(logo_path)
                pix = ldoc[0].get_pixmap(dpi=200, alpha=False)
                ldoc.close()
                pg.insert_image(badge + (6, 4, -6, -4), stream=pix.tobytes("png"), keep_proportion=True)
            else:
                pg.insert_image(badge + (6, 4, -6, -4), filename=str(logo_path), keep_proportion=True)
        except Exception:
            pass

    # left: source scan files, newest first
    y0 = M + hdr_h + 18
    lx0, lx1 = M + 14, 804.0
    put(pg, lx0, y0, "SOURCE SCAN FILES  (NEWEST FIRST: SCAN DATE, THEN FILE MODIFIED TIME)", 10, "hebo", NAVY)
    y = y0 + 8
    folder = str(Path(cfg["history"]["folder"]))
    cols = [(lx0 + 4, "#", False), (lx0 + 22, "DATE", False), (lx0 + 68, "FILE TIME", False),
            (lx0 + 150, f"SCAN FILE ({folder}\\...)"[:70], False), (lx0 + 496, "WALL", False),
            (lx0 + 604, "USED / TOTAL", True), (lx0 + 672, "AREA (m2)", True), (lx0 + 762, "PDF PAGE(S)", True)]
    pg.draw_rect(pymupdf.Rect(lx0, y, lx1, y + 18), color=NAVY, fill=LIGHT_BG, width=0.6)
    for cx, label, right in cols:
        put(pg, cx, y + 12.5, label, 7.5, "hebo", NAVY, right)
    y += 18
    row_h = min(23.0, max(12.0, (H - M - 70 - y) / max(1, len(scans))))
    for idx, (date, path) in enumerate(scans, 1):
        rec = use_by_file.get(path.name, {"walls": [], "n_wall": 0, "n_used": 0, "area": 0.0})
        sup = rec["n_used"] == 0
        tc = MUTED if sup else DARK
        if idx % 2 == 0:
            pg.draw_rect(pymupdf.Rect(lx0, y, lx1, y + row_h), fill=(0.98, 0.985, 0.992), width=0)
        pg.draw_line((lx0, y + row_h), (lx1, y + row_h), color=LINE, width=0.4)
        wl = "/".join(w[0] for w in rec["walls"]) if rec["walls"] else "-"
        wl = {"W": "West", "E": "East", "W/E": "W & E", "E/W": "W & E"}.get(wl, wl) if len(rec["walls"]) <= 2 else wl
        name = path.name if len(path.name) <= 78 else path.name[:75] + "..."
        vals = [(str(idx), "helv", tc), (date, "helv" if sup else "hebo", MUTED if sup else NAVY),
                (datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M"), "helv", tc),
                (name, "helv", tc), (wl, "helv", tc), (f"{rec['n_used']:,} / {rec['n_wall']:,}", "helv", tc),
                (f"{rec['area']:.1f}" if rec["area"] > 0 else "-", "helv", tc),
                (_fmt_pages(sorted(file_pages.get(path.name, set()))), "helv" if sup else "hebo",
                 MUTED if sup else NAVY)]
        for (cx, _, right), (v, f, c) in zip(cols, vals):
            put(pg, cx, y + row_h * 0.68, v, 7.5, f, c, right)
        y += row_h

    # right: map sheet index + how it was built
    rx0, rx1 = 824.0, W - M - 14
    put(pg, rx0, y0, "C-F MAP SHEET INDEX", 10, "hebo", NAVY)
    ry = y0 + 8
    rcols = [(rx0 + 4, "PAGE", False), (rx0 + 36, "WALL", False), (rx0 + 72, "STATION RANGE", False),
             (rx0 + 198, "PTS", True), (rx0 + 246, "AREA", True), (rx0 + 256, "SCAN DATES", False)]
    pg.draw_rect(pymupdf.Rect(rx0, ry, rx1, ry + 18), color=NAVY, fill=LIGHT_BG, width=0.6)
    for cx, label, right in rcols:
        put(pg, cx, ry + 12.5, label, 7.2, "hebo", NAVY, right)
    ry += 18
    row_h_r = min(22.0, max(15.0, (H - M - 255 - ry) / max(1, len(walls))))
    for i, w in enumerate(walls):
        pno = i + 2
        has_zone = bool(w.get("zone"))
        if has_zone:
            pg.draw_rect(pymupdf.Rect(rx0, ry, rx1, ry + row_h_r), fill=(0.995, 0.955, 0.945), width=0)
        elif i % 2 == 1:
            pg.draw_rect(pymupdf.Rect(rx0, ry, rx1, ry + row_h_r), fill=(0.98, 0.985, 0.992), width=0)
        pg.draw_line((rx0, ry + row_h_r), (rx1, ry + row_h_r), color=LINE, width=0.4)
        dt_txt = ", ".join(sorted(page_dates.get(pno, set()), reverse=True))
        dt_txt = dt_txt if len(dt_txt) <= 28 else dt_txt[:26] + ".."
        w_lbl = w["wall"].title() + ("*" if has_zone else "")
        vals = [(f"p. {pno}", "hebo", NAVY), (w_lbl, "hebo" if has_zone else "helv", (0.70, 0.12, 0.12) if has_zone else DARK),
                (f"{cfmap.fmt_sta(w['s0'])} to {cfmap.fmt_sta(w['s1'])}", "helv", DARK),
                (f"{w['n']:,}", "helv", DARK), (f"{w['area']:.0f} m2", "helv", DARK), (dt_txt, "helv", SLATE)]
        for (cx, _, right), (v, f, c) in zip(rcols, vals):
            put(pg, cx, ry + row_h_r * 0.67, v, 7.3, f, c, right)
        ry += row_h_r
    ny = ry + 14
    notes = [
        "1. Scans are stacked newest-first by the YYMMDD scan date in the filename.",
        "   When two files share the same scan date, the newer file modified time wins.",
        f"2. Each scan covers its own triangulated wall mesh (max edge {cfg['max_edge']:.1f} m) plus a",
        f"   {float(lat.get('edge_pad', EDGE_PAD)):g} m seam buffer. Older scans keep only points outside newer coverage.",
        "3. Dashed outlines on each map sheet show which scan governs each area,",
        "   labelled with its YYMMDD scan date matching the Source Scan Files table.",
        "4. Sign convention (TBC): C (Cut) = rock inside design line (still to excavate);",
        "   F (Fill) = overbreak beyond design line. Measured square to design wall.",
    ]
    zlist = cfg.get("zones") or []
    if zlist:
        zdesc = "; ".join(f"{z.get('name', 'ZONE')} ({cfmap.fmt_sta(z['start'])} to {cfmap.fmt_sta(z['end'])})"
                          for z in zlist)
        notes.append(f"5. *Highlighted pages = separate tolerance zone(s) with own colour scale:")
        notes.append(f"   {zdesc}.")
        notes.append(f"6. Generated {datetime.date.today().isoformat()}  |  "
                     f"{sum(1 for r in audit if r['status'] == 'USED'):,} points mapped of {len(audit):,} audited.")
    else:
        notes.append(f"5. Generated {datetime.date.today().isoformat()}  |  "
                     f"{sum(1 for r in audit if r['status'] == 'USED'):,} points mapped of {len(audit):,} audited.")
    pg.draw_rect(pymupdf.Rect(rx0, ny, rx1, ny + 34 + len(notes) * 14.5 + 10), color=LINE, fill=LIGHT_BG, width=0.7)
    put(pg, rx0 + 10, ny + 18, "HOW THIS COMPOSITE WAS BUILT", 8.5, "hebo", NAVY)
    ty = ny + 34
    for line in notes:
        put(pg, rx0 + 10, ty, line, 7.4)
        ty += 14.5
    put(pg, lx0, H - M - 12, f"DATUM: {sheet.get('datum', '')}   |   SHEET 1 OF {len(walls) + 1} (COVER)   |   "
                             f"DRAWING No.: {lat.get('drawing_no') or sheet.get('drawing_no', '')}", 7.5, "helv", SLATE)

    src = pymupdf.open(tb_pdf)
    cover.insert_pdf(src)
    src.close()
    tb_pdf = Path(tb_pdf)
    tmp = tb_pdf.with_suffix(".cover_tmp.pdf")
    cover.save(tmp, deflate=True)
    cover.close()
    try:
        tmp.replace(tb_pdf)
        return tb_pdf
    except PermissionError:
        alt = tb_pdf.with_stem(tb_pdf.stem + " (with cover)")
        tmp.replace(alt)
        print(f"Note: {tb_pdf.name} is open in another program; wrote {alt.name} instead.")
        return alt
