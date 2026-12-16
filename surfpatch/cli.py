"""Command line: surfpatch <command> ...   (python -m surfpatch also works)

  info     XML...                          surfaces, counts, extents, TIN checks
  spikes   XML [--boundary DXF]            vertices far from their neighbours' median
  sparse   XML                             areas of long-edged triangles (missing data)
  trace    XML --csv F...                  which CSV files the vertices came from
  cut      XML OUT (--csv F... | --boundary DXF)   remove vertices, re-triangulate only the hole
  insert   XML OUT --csv F...              add shots, re-triangulate only around them
  diff     NEW OLD [--boundary DXF]        volume NEW - OLD (quick, on a grid)
  isopach  INITIAL FINAL [--boundary DXF]  exact cut/fill, areas, volumes by elevation range (like TBC's report)
  drone    XML OUT_DIR --laz F...          patch where 2 drone flights agree the ground is lower
  todxf    XML...                          LandXML TIN -> DXF polyface mesh
  rebuild-source XML OUT                   TBC source-data-only export -> TIN (clipped to its Boundary)
  mtx-to-xyz MTX [OUT]                     HYPACK sparse matrix (.MTX) bathymetry -> E N Z .xyz
  cfmap    CONFIG SCAN... --out DIR        cut/fill map sheets of scanned walls vs a design corridor (.rxl)
  cflatest CONFIG --out DIR                one C-F map of all scans in the config's history, newest scan wins
  volreport JOB.json [NAME...] [--out DIR] TIN-to-TIN volume report PDFs (summary, plan, cross-section)
  lazcheck LAZ --control CSV | --against LAZ2   drone/LiDAR vertical bias & tilt vs control or an earlier flight
  seccheck CONFIG --out DIR                design TIN vs every section drawn on vector PDF sheets (full width);
                                           exit 2 on FAIL. `seccheck --styles PDF` lists stroke styles.
  stocheck CONFIG --out DIR                station / offset / dEl check of field shots vs an .rxl design
  blastcheck CONFIG --out DIR              drill holes (blast plan / pre-shear layout) vs an .rxl cut
  rocksupport CONFIG --out DIR             dowel / drain as-builts on the walls: master, bays, spacing, coverage
                                           (11x17 PDF, XLSX, points CSV); exit 2 if any shot is out of tolerance

Drafting
  tie      [CONFIG] --edge DXF --ground XML --out DIR --cut 2:1 --fill 1.5:1 --side left|right|out|in
                                           slope from a design edge to the ground: catch line, slope TIN,
                                           volumes, stations table, sections (exit 2 if a station has no tie)
  drape    INPUT SURFACE --out DIR         lines / points onto a TIN (vertex at every TIN edge crossing);
                                           points with Z: given - surface check
  inverse  POINTS.csv|LINES.dxf [--path A,B,C | --pairs A-B | --radial CP] [--out DIR]
                                           bearings and distances, closed-figure area, DXF line / curve table
  cogo     SCRIPT.cogo --out DIR           points, lines, curves, offsets, fillets, intersections from a
                                           command file (see surfpatch.cogo) -> named DXF, LandXML, CSV, PDF

CSV arguments accept wildcards. Surfaces are read/written with rxlkit.landxml; every written TIN passes
rxlkit.tin.quality_ok and an area check.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

from rxlkit.landxml import Surface, read_surface, read_surfaces, write_surfaces
from rxlkit.tin import quality, quality_ok

from . import compare, io, mesh


def _csvs(patterns):
    out = []
    for p in patterns or []:
        hits = sorted(glob.glob(p))
        if not hits and not os.path.exists(p):
            sys.exit(f"no file matches {p}")
        out += hits or [p]
    return out


def _surface(a):
    return read_surface(a.xml, a.surface)


def _write(a, s, P, F, desc):
    if os.path.abspath(a.out) == os.path.abspath(a.xml):
        sys.exit("refusing to overwrite the input; choose another OUT")
    name = a.name or s.name
    write_surfaces(a.out, [Surface(name, P, F, desc, s.color)], application="surfpatch")
    print(f"wrote {a.out}  ('{name}': {len(P)} points, {len(F)} faces)")


def _report(info):
    q = info["quality"]
    print(f"rebuilt {info['region_faces']} faces -> {info['patch_faces']}; removed {info['removed']} vertices, "
          f"added {info['added']}; area {info['region_area']:.2f} -> {info['patch_area']:.2f} m2"
          + (f" (hull area lost {info['hull_area_lost']:.2f} m2)" if info["hull_area_lost"] > 0.01 else ""))
    for k in ("skipped_near_vertex", "skipped_duplicate", "skipped_outside"):
        if info.get(k):
            print(f"  {k.replace('_', ' ')}: {info[k]}")
    if quality_ok(q):
        print(f"TIN checks: OK {q}")
    else:
        print(f"TIN checks: input already failed them and the patch made nothing worse {q}")


def cmd_info(a):
    for path in a.xml:
        for s in read_surfaces(path):
            q = quality(s.points, s.faces) if len(s.faces) else {}
            P = s.points
            print(f"{os.path.basename(path)} :: '{s.name}'  {len(P)} points, {len(s.faces)} faces")
            if len(P):
                print(f"  E {P[:, 1].min():.2f}..{P[:, 1].max():.2f}  N {P[:, 0].min():.2f}..{P[:, 0].max():.2f}"
                      f"  Z {P[:, 2].min():.2f}..{P[:, 2].max():.2f}")
            if q:
                print(f"  TIN checks: {'OK' if quality_ok(q) else 'FAILED'} {q}")
            elif len(P):
                print("  no faces: TBC 'source data only' export? try: surfpatch rebuild-source")


def cmd_spikes(a):
    s = _surface(a)
    verts = None
    if a.boundary:
        pg = io.read_boundary(a.boundary)
        verts = np.flatnonzero(compare.inside(pg, s.points[:, 1], s.points[:, 0]))
        verts = np.intersect1d(verts, np.unique(s.faces))
    v, dz = compare.spikes(s.points, s.faces, verts)
    big = np.abs(dz) > a.threshold
    print(f"'{s.name}': {len(v)} vertices checked, |dz| > {a.threshold} m: {big.sum()}, > {2 * a.threshold} m: "
          f"{(np.abs(dz) > 2 * a.threshold).sum()}")
    order = np.argsort(-np.nan_to_num(np.abs(dz)))[:a.top]
    for k in order:
        if not big[k]:
            break
        n, e, z = s.points[v[k]]
        print(f"  E {e:.3f} N {n:.3f} Z {z:.3f}  dz {dz[k]:+.2f}")


def cmd_sparse(a):
    s = _surface(a)
    regs = compare.sparse_regions(s.points, s.faces, a.max_edge, a.min_area)
    print(f"'{s.name}': {len(regs)} sparse area(s) (faces with an edge > {a.max_edge} m, clusters > {a.min_area} m2)")
    for r in regs:
        print(f"  {r['area']:8.0f} m2  {len(r['faces'])} faces  ~{r['size'][0]:.0f} x {r['size'][1]:.0f} m  "
              f"centre E {r['centre'][0]:.1f} N {r['centre'][1]:.1f}  z {r['z'][0]:.2f}..{r['z'][1]:.2f}")
    if a.json:
        en = s.points[:, [1, 0]]
        json.dump([{"area": r["area"], "centre": r["centre"],
                    "tris": en[s.faces[r["faces"]]].tolist()} for r in regs], open(a.json, "w"))
        print("wrote", a.json)


def cmd_trace(a):
    s = _surface(a)
    verts = np.unique(s.faces)
    if a.boundary:
        pg = io.read_boundary(a.boundary)
        verts = verts[compare.inside(pg, s.points[verts, 1], s.points[verts, 0])]
    _, dz = compare.spikes(s.points, s.faces, verts)
    tree = cKDTree(s.points[verts])
    hit = np.zeros(len(verts), bool)
    rows = []
    for path in _csvs(a.csv):
        sh = io.read_shots(path, a.order)
        if not len(sh):
            continue
        d, k = tree.query(sh.points, distance_upper_bound=a.tol)
        k = np.unique(k[np.isfinite(d)])
        if len(k):
            hit[k] = True
            rows.append((len(k), int((np.abs(dz[k]) > 0.75).sum()), os.path.basename(path),
                         sorted({c for c, dd in zip(sh.code, d) if np.isfinite(dd)})[:8]))
    print(f"'{s.name}': {len(verts)} vertices, matched to a CSV shot (within {a.tol} m): {hit.sum()}")
    for n, sp, name, codes in sorted(rows, reverse=True):
        print(f"  {n:6d} vertices  spikes>0.75 m {sp:4d}  {name}  codes={codes}")
    if (~hit).any():
        print(f"  {(~hit).sum():6d} vertices from none of these files")


def cmd_cut(a):
    s = _surface(a)
    used = np.unique(s.faces)
    if a.csv:
        sh = io.read_shots_many(_csvs(a.csv), a.order, a.code)
        d, k = cKDTree(s.points[used]).query(sh.points, distance_upper_bound=a.tol)
        drop = np.unique(used[k[np.isfinite(d)]])
        why = f"{len(sh)} shots from {len(a.csv)} CSV pattern(s)"
    elif a.boundary:
        pg = io.read_boundary(a.boundary)
        drop = used[compare.inside(pg, s.points[used, 1], s.points[used, 0])]
        why = f"inside {os.path.basename(a.boundary)}"
    else:
        sys.exit("give --csv or --boundary")
    print(f"vertices to remove ({why}): {len(drop)}")
    P, F, info = mesh.remove_vertices(s.points, s.faces, drop)
    _report(info)
    _write(a, s, P, F, a.desc or f"{s.name} with {len(drop)} vertices removed ({why})")


def cmd_insert(a):
    s = _surface(a)
    sh = io.read_shots_many(_csvs(a.csv), a.order, a.code)
    pts = sh.points
    if a.boundary:
        pg = io.read_boundary(a.boundary)
        pts = pts[compare.inside(pg, pts[:, 1], pts[:, 0])]
    print(f"shots to insert: {len(pts)}")
    P, F, info = mesh.insert_points(s.points, s.faces, pts, a.min_sep, a.rings)
    _report(info)
    _write(a, s, P, F, a.desc or f"{s.name} plus {info['added']} shots")


def cmd_diff(a):
    new, old = read_surface(a.new, a.surface), read_surface(a.old, a.surface_old or a.surface)
    pg = io.read_boundary(a.boundary) if a.boundary else None
    r = compare.diff((new.points, new.faces), (old.points, old.faces), a.step, pg)
    print(f"NEW '{new.name}' minus OLD '{old.name}'" + (f" inside {os.path.basename(a.boundary)}" if pg is not None else ""))
    print(f"  compared {r.compared_area:,.0f} m2, changed {r.changed_area:,.0f} m2 (|dz| > 1 mm), cell {a.step} m")
    print(f"  raised +{r.raised:,.1f} m3, lowered -{r.lowered:,.1f} m3, net {r.net:+,.1f} m3; "
          f"max raise {r.max_raise:+.3f} m, max drop {r.max_drop:+.3f} m")


def cmd_isopach(a):
    from . import isopach
    ini = read_surface(a.initial, a.surface)
    fin = read_surface(a.final, a.surface_final or a.surface)
    pg = io.read_boundary(a.boundary) if a.boundary else None
    r = isopach.isopach((ini.points, ini.faces), (fin.points, fin.faces), pg, interval=a.interval,
                        origin=a.origin, zero_lines=bool(a.zero_dxf))
    print(f"Initial '{ini.name}'  ->  final '{fin.name}'" + (f", inside {os.path.basename(a.boundary)}" if pg is not None else ""))
    print(f"  Material excavated (cut)  {r.cut:12,.1f} m3     area {r.area_cut:10,.1f} m2   max depth {r.max_cut:7.3f} m")
    print(f"  Material placed (fill)    {r.fill:12,.1f} m3     area {r.area_fill:10,.1f} m2   max depth {r.max_fill:7.3f} m")
    print(f"  Difference (cut - fill)   {r.net:12,.1f} m3     zero area {r.area_zero:,.1f} m2")
    print(f"  Compared (both surfaces)  {r.area_compared:12,.1f} m2" +
          (f" of {r.area_boundary:,.1f} m2 inside the boundary" if pg is not None else ""))
    if r.bins:
        print("  Elevation range            cut m3     fill m3")
        for z1, z2, c, f in r.bins:
            print(f"  {z1:8.3f} > {z2:8.3f}  {c:11,.1f} {f:11,.1f}")
    if a.zero_dxf:
        lines = isopach.join_segments(r.zero_lines)
        io.write_dxf_polylines(a.zero_dxf, lines, layer="ZERO CUT-FILL", closed=False)
        print(f"  cut/fill zero line: {len(lines)} polylines -> {a.zero_dxf}")


def cmd_drone(a):
    from . import drone
    s = _surface(a)
    P = s.points
    bbox = (P[:, 1].min(), P[:, 0].min(), P[:, 1].max(), P[:, 0].max())
    flights, names = [], []
    for path in _csvs(a.laz):
        c = io.clip_las(path, bbox, allow_download=a.download)
        if c is None:
            print(f"  skipped {os.path.basename(path)} (online-only, or no points over the surface)")
            continue
        flights.append(c[:3])
        names.append(os.path.basename(path))
        print(f"  {os.path.basename(path)}: {len(c[0]):,} points over the surface")
    check = None
    if a.check:
        c = io.clip_las(a.check, bbox, allow_download=a.download)
        check = None if c is None else c[:3]
        print(f"  check cloud {os.path.basename(a.check)}: " + ("skipped" if c is None else f"{len(c[0]):,} points"))
    mask = io.read_boundary(a.boundary) if a.boundary else None
    r = drone.drone_patch(P, s.faces, flights, a.step, a.confirm, a.min_drop, a.min_area, mask_polygon=mask,
                          check=check, check_tol=a.check_tol)
    st = r.stats
    print(f"surface {st['surface_area']:,.0f} m2; patch {st['patch_area']:,.0f} m2 "
          f"({st['interpolated_area']:,.0f} m2 interpolated across walls / no data)")
    if not len(r.faces):
        print("no area where confirmed drone ground is below the surface; nothing written")
        return
    print(f"patch minus surface: median {st['median_dz']:+.2f} m, volume {st['volume']:+,.1f} m3")
    if "check_area" in st:
        print(f"patch vs check cloud on {st['check_area']:,.0f} m2: median {st['check_median']:+.3f} m")
    print("flight used: " + ", ".join(f"{names[k]} {v:,.0f} m2" for k, v in sorted(st["flight_area"].items())))
    os.makedirs(a.out_dir, exist_ok=True)
    name = a.name or f"{s.name} DRONE PATCH"
    base = os.path.join(a.out_dir, name)
    q = quality(r.points, r.faces)
    write_surfaces(base + ".xml", [Surface(name, r.points, r.faces,
                                           f"confirmed-lowest drone ground ({len(flights)} flights, {a.step} m cells, "
                                           f"2 flights within {a.confirm} m) below '{s.name}'")],
                   application="surfpatch")
    io.write_pnezd(base + ".csv", r.points, "DRONE-LOW")
    io.write_dxf_polylines(base + " BNDY.dxf", drone.region_outline(r.grid, r.region), "DRONE_PATCH_BNDY")
    print(f"wrote {base}.xml ({len(r.points)} pts, {len(r.faces)} faces, TIN checks "
          f"{'OK' if quality_ok(q) else 'FAILED'}), .csv and BNDY.dxf")


def cmd_todxf(a):
    for path in a.xml:
        surfs = read_surfaces(path)
        dst = os.path.splitext(path)[0] + ".dxf" if not a.out else a.out
        io.write_dxf_mesh(dst, surfs)
        print(f"wrote {dst}: " + ", ".join(f"'{s.name}' ({len(s.points)} pts, {len(s.faces)} faces)" for s in surfs))


def cmd_rebuild_source(a):
    s = io.read_source_only(a.xml, a.bbox, a.max_edge, a.name)
    q = quality(s.points, s.faces)
    print(f"'{s.name}': {len(s.points)} points, {len(s.faces)} faces; TIN checks {'OK' if quality_ok(q) else 'FAILED'} {q}")
    write_surfaces(a.out, [s], application="surfpatch")
    print("wrote", a.out)


def cmd_mtx_to_xyz(a):
    P = io.read_mtx(a.mtx)
    out = a.out or os.path.splitext(a.mtx)[0] + " (from MTX).xyz"
    io.write_xyz(out, P)
    print(f"{len(P):,} points  E {P[:, 1].min():.2f} to {P[:, 1].max():.2f}  N {P[:, 0].min():.2f} to "
          f"{P[:, 0].max():.2f}  EL {P[:, 2].min():.2f} to {P[:, 2].max():.2f}\nwrote {out}")


def cmd_cflatest(a):
    from . import cflatest
    r = cflatest.run(a.config, a.out, since=a.since, until=a.until)
    for row in r["table"]:
        print(*row[:6], sep=" | ")
    print(f"{r['points']} pts, {r['used']} used, CC vs sections max {r['check_max_diff']:.3f} m")
    for w in r["walls"]:
        print(f"  {w['wall']} {fmt(w['s0'])}..{fmt(w['s1'])} {w['n']} pts {w['area']:.0f} m2")
    for k, v in sorted(r["audit_counts"].items(), key=lambda t: -t[1]):
        print(f"  {v:6d}  {k}")
    print(f"wrote {r['sheet']}\n      {r['audit']}\n      {r['scan_use']}\n      {r['scan_dates']}")


def cmd_cfmap(a):
    from . import cfmap
    cfg = cfmap.load_config(a.config)
    if a.engine:
        cfg["engine"] = a.engine
    if a.no_changes:
        cfg["history"] = None
    r = cfmap.run(cfg, _csvs(a.scan), a.out, name=a.name, order=a.order, download=a.download,
                  build_sheet=not a.no_sheet)
    print(f"{r['points']} points, {r['used']} used (on a wall, above toe + margin, within max_dist); "
          f"engine {r['engine']}" + (f", max diff vs design sections {r['check_max_diff']:.3f} m"
                                     if r["engine"] == "cloudcompare" else ""))
    for w in r["walls"]:
        print(f"  {w['wall']} wall: {w['n']} pts, {fmt(w['s0'])}..{fmt(w['s1'])}, {w['area']:.1f} m2")
    print(f"wrote {r['views']}\n      {r['job']}" + (f"\n      {r['sheet']}" if r["sheet"] else ""))
    if r.get("changes"):
        c = r["changes"]
        print("changes since the last scan (cover page 1), compared with:", ", ".join(c["compared_with"]) or "none")
        print("  " + c["headline"])
        for line in c["lines"]:
            print("  - " + line)


def cmd_volreport(a):
    from . import volreport
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    results = volreport.run(a.job, names=a.names or None, out_dir=a.out, overwrite=a.overwrite)
    for r in results:
        extra = f"  [{r['deduction_text']}]" if r["deduction_text"] else ""
        if r.get("inside_footprint") is not None:
            extra += f"  inside footprint {r['inside_footprint']:.1f} / outside {r['outside_footprint']:.1f}"
        kind = r.get("mode", "fill")
        print(f"{r['name']}: fill {r['fill']:.1f}  cut {r['cut']:.1f}  "
              f"area {r['area_compared']:.1f}/{r['area_boundary']:.1f} m2  "
              f"max {kind} {r['max_' + kind]:.2f}  net {kind} {r['net']:.1f}{extra}")


def cmd_multilift(a):
    from . import multilift
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    r = multilift.run(a.config, a.out, name=a.name)
    for row in r["lifts"]:
        print(f"{row['name']}: fill {row['fill']:.1f} m3  cut {row['cut']:.1f} m3  "
              f"area {row['area']:.1f} m2  cumul {row['cumul_fill']:.1f} m3")
    print(f"TOTAL: fill {r['total_fill']:.1f} m3, cut {r['total_cut']:.1f} m3 ({r['pages']} pages)\nwrote {r['pdf']}\n      {r['csv']}")


def cmd_seccheck(a):
    from pathlib import Path
    from . import seccheck
    if a.styles:
        for n, col, w in seccheck.stroke_styles(a.styles, page=a.page):
            print(f"{n:7d}  color {col}  width {w}")
        return
    if not a.config or not a.out:
        sys.exit("seccheck: give CONFIG and --out DIR (or --styles PDF)")
    cfg = json.loads(Path(a.config).read_text())
    if a.design:
        cfg["design"] = os.path.abspath(a.design)
    summary = seccheck.run(cfg, a.out, base=Path(a.config).resolve().parent, plots=not a.no_plots)
    print(seccheck.format_summary(summary))
    print(f"wrote {os.path.join(a.out, 'seccheck.json')}" + ("" if a.no_plots else " + section PNGs + seccheck.pdf"))
    if not summary["passed"]:
        sys.exit(2)


def cmd_stocheck(a):
    from . import stocheck
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = stocheck.load_config(a.config)
    for key in ("csv", "alignment"):
        val = getattr(a, key)
        if val:
            cfg[key] = [os.path.abspath(v) for v in val] if key == "csv" else os.path.abspath(val)
    sm, paths = stocheck.run(cfg, a.out, name=a.name)
    print(stocheck.format_summary(sm))
    for kind, path in paths.items():
        print(f"wrote {path}")
    if sm["passed"] < sm["checked"]:
        sys.exit(2)


def cmd_blastcheck(a):
    from . import blastcheck
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = blastcheck.load_config(a.config)
    if a.csv:
        cfg["csv"] = [os.path.abspath(v) for v in a.csv]
    if a.alignment:
        cfg["alignment"] = os.path.abspath(a.alignment)
    sm, paths = blastcheck.run(cfg, a.out, name=a.name)
    print(blastcheck.format_summary(sm))
    for kind, path in paths.items():
        print(f"wrote {path}")
    if sm["failed"]:
        sys.exit(2)


def cmd_rocksupport(a):
    from . import rocksupport
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = rocksupport.load_config(a.config)
    if a.csv:
        cfg["csv"] = [os.path.abspath(v) for v in a.csv]
    if a.alignment:
        cfg["alignment"] = os.path.abspath(a.alignment)
    sm, paths, res = rocksupport.run(cfg, a.out, name=a.name)
    print(rocksupport.format_summary(sm, res, cfg))
    for kind, path in paths.items():
        print(f"wrote {path}")


def _utf8():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def cmd_tie(a):
    from . import tie
    _utf8()
    cfg = tie.load_config(a.config) if a.config else tie.load_config({})
    for key, val in (("edge", a.edge), ("ground", a.ground), ("limit", a.limit)):
        if val:
            cfg[key] = os.path.abspath(val)
    for key, val in (("edge_layer", a.layer), ("edge_name", a.line), ("edge_z", a.z), ("side", a.side),
                     ("cut", a.cut), ("fill", a.fill), ("max_distance", a.max), ("step", a.step),
                     ("report_step", a.report_step), ("start_station", a.start_station), ("ends", a.ends),
                     ("title", a.title)):
        if val is not None:
            cfg[key] = val
    if a.no_fill:
        cfg["fill"] = None
    if a.no_cut:
        cfg["cut"] = None
    if a.bench:
        cfg["cut_bench"] = {"height": a.bench[0], "width": a.bench[1]}
    for key in ("edge", "ground"):
        if not cfg.get(key):
            sys.exit(f"tie: give --{key} (or put it in the config)")
    try:
        sm, paths, _ = tie.run(cfg, a.out, name=a.name)
    except ValueError as e:
        sys.exit(f"tie: {e}")
    print(tie.format_summary(sm))
    for kind, path in paths.items():
        print(f"wrote {path}")
    if sm["tied"] < sm["stations"]:
        sys.exit(2)


def cmd_drape(a):
    from . import drape
    _utf8()
    cfg = {"_base": os.getcwd(), "input": os.path.abspath(a.input), "surface": os.path.abspath(a.surface),
           "mode": a.mode, "step": a.step, "offset": a.offset, "layers": a.layer, "surface_name": a.surface_name}
    if a.title:
        cfg["title"] = a.title
    sm, paths, _ = drape.run(cfg, a.out, name=a.name)
    print(drape.format_summary(sm))
    for kind, path in paths.items():
        print(f"wrote {path}")


def cmd_inverse(a):
    from . import inverse
    _utf8()
    cfg = {"_base": os.getcwd(), "input": os.path.abspath(a.input), "path": a.path, "pairs": a.pairs,
           "radial": a.radial, "closed": a.closed, "layers": a.layer, "seconds_decimals": a.seconds}
    if a.alignment:
        cfg["alignment"] = os.path.abspath(a.alignment)
    if a.title:
        cfg["title"] = a.title
    if a.out:
        res, paths = inverse.run(cfg, a.out, name=a.name)
    else:
        res, paths = inverse.compute(cfg), {}
    print(inverse.format_summary(res))
    for kind, path in paths.items():
        print(f"wrote {path}")


def cmd_cogo(a):
    from . import cogo
    _utf8()
    try:
        c, paths = cogo.run(a.script, a.out, name=a.name, title=a.title)
    except cogo.CogoError as e:
        sys.exit(f"cogo: {e}")
    for no, line, out in c.log:
        print(f"[{no:>3}] {out}")
    for kind, path in paths.items():
        print(f"wrote {path}")


def cmd_contours(a):
    from . import drafting
    _utf8()
    res = drafting.run_contours(
        a.surface, interval=a.interval, out_dir=a.out, name=a.name,
        surface_name=a.surface_name, major_every=a.major, min_len=a.min_len, title=a.title,
    )
    print(f"extracted {res['count']} contours")
    for k in ("dxf", "xml", "pdf"):
        print(f"wrote {res[k]}")


def cmd_surf_intersect(a):
    from . import drafting
    _utf8()
    res = drafting.run_surf_intersect(
        a.surface_a, a.surface_b, out_dir=a.out, name=a.name,
        name_a=a.name_a, name_b=a.name_b, min_len=a.min_len,
    )
    print(f"found {res['count']} intersection polyline(s), total {res['total_length_m']:.2f} m")
    for k in ("dxf", "xml", "csv"):
        print(f"wrote {res[k]}")


def cmd_offset_slope(a):
    from . import drafting
    _utf8()
    res = drafting.run_offset_slope(
        a.lines, dist=a.dist, out_dir=a.out, side=a.side, dz=a.dz, slope=a.slope,
        direction="down" if a.down else "up", layers=a.layer, name=a.name,
    )
    print(f"offset {res['count']} line(s)")
    for k in ("dxf", "xml", "csv"):
        print(f"wrote {res[k]}")


def cmd_surf_to_grid(a):
    from . import drafting
    _utf8()
    off_range = tuple(float(v) for v in a.off_range.split(",")) if a.off_range else (-10.0, 10.0)
    sta_range = tuple(float(v) for v in a.sta_range.split(",")) if a.sta_range else None
    res = drafting.run_surf_to_grid(
        a.surface, out_dir=a.out, spacing=a.spacing, alignment_path=a.alignment,
        alignment_name=a.alignment_name, sta_step=a.sta_step, off_step=a.off_step,
        off_range=off_range, sta_range=sta_range, surface_name=a.surface_name,
        prefix=a.prefix, name=a.name,
    )
    print(f"sampled {res['count']} grid point(s)")
    for k in ("csv", "dxf"):
        print(f"wrote {res[k]}")


def cmd_lineclean(a):
    from . import lineclean
    _utf8()
    res = lineclean.run_lineclean(
        a.input, out_dir=a.out, join_tol=a.join, weed_xy=a.weed, weed_z=a.weed_z,
        do_check_crossings=not a.no_crossings, do_break_crossings=a.break_crossings,
        layers=a.layer, name=a.name,
    )
    print(f"lines {res['lines_in']} -> {res['lines_out']} | vertices {res['vertices_in']} -> {res['vertices_out']} | crossings {res['crossings']}")
    for k in ("dxf", "xml", "crossings_csv"):
        if res.get(k):
            print(f"wrote {res[k]}")


def cmd_bestfit(a):
    from . import lineclean
    _utf8()
    res = lineclean.run_bestfit(a.input, mode=a.mode, out_dir=a.out, name=a.name, title=a.title)
    if a.mode == "line":
        print(f"bestfit line: az {res['azimuth_dms']}, len {res['length_m']:.3f} m, RMS {res['rms_m']*1000:.1f} mm")
    else:
        print(f"bestfit arc: R {res['radius_m']:.4f} m, delta {res['delta_deg']:.2f} deg, RMS {res['rms_m']*1000:.1f} mm")
    for k in ("dxf", "csv", "pdf"):
        print(f"wrote {res[k]}")


def cmd_fit(a):
    from . import cloudgeom
    _utf8()
    p0 = p1 = None
    if a.section:
        vals = [float(v) for v in a.section.split(",")]
        if len(vals) != 4:
            sys.exit("--section requires N0,E0,N1,E1")
        p0, p1 = (vals[0], vals[1]), (vals[2], vals[3])
    res = cloudgeom.run_fit(
        a.input, mode=a.mode, out_dir=a.out, name=a.name, axis_hint=a.axis,
        slice_z=a.slice_z, slice_p0=p0, slice_p1=p1,
        half_thickness=a.half_thickness, bin_step=a.bin_step, closed=a.closed, title=a.title,
    )
    if a.mode == "plane":
        print(f"plane: tilt {res['tilt_deg']:.2f} deg, RMS {res['rms_m']*1000:.1f} mm, range {res['flatness_range_m']*1000:.1f} mm")
    elif a.mode == "cylinder":
        print(f"cylinder: D {res['diameter_m']:.4f} m, len {res['length_m']:.3f} m, tilt {res['tilt_from_vertical_deg']:.2f} deg, RMS {res['rms_m']*1000:.1f} mm")
    else:
        print(f"slice: {res['vertices']} vertices, length {res['length_m']:.2f} m")
    for k in ("pdf", "dxf", "xml", "csv", "json"):
        if res.get(k):
            print(f"wrote {res[k]}")


def cmd_flatness(a):
    from . import flatness
    _utf8()
    res = flatness.run_flatness(
        a.input, out_dir=a.out, name=a.name, surface_name=a.surface_name,
        boundary_path=a.boundary, datum=a.datum, cell=a.cell,
        level_tol_mm=a.level_tol, ruler_m=a.ruler, flat_tol_mm=a.flat_tol,
        line_spacing_m=a.line_spacing, edge_inset_m=a.edge_inset,
        metric_astm=a.metric, target_ff=a.target_ff, target_fl=a.target_fl, title=a.title,
    )
    lv, se, am = res["levelness"], res["straightedge"], res["astm"]
    print(f"levelness: {lv['min_mm']:+.1f} to {lv['max_mm']:+.1f} mm ({lv['pct_in_tol']:.1f}% within +/-{lv['tol_mm']:g} mm)")
    print(f"straightedge ({se['ruler_m']:g} m): max gap {se['max_gap_mm']:.1f} mm ({se['pct_pass']:.1f}% <= {se['tol_mm']:g} mm)")
    print(f"{am['standard']}: composite FF {am['composite_ff']:.1f} / FL {am['composite_fl']:.1f} ({am['line_count']} lines)")
    for k in ("pdf", "json", "csv", "dxf"):
        print(f"wrote {res[k]}")


def cmd_slopes(a):
    from . import slopes
    _utf8()
    breaks = [float(x) for x in a.breaks.split(",")] if a.breaks else None
    res = slopes.run_slopes(
        a.surface, out_dir=a.out, unit=a.unit, breaks=breaks,
        boundary_path=a.boundary, surface_name=a.surface_name, name=a.name, title=a.title,
    )
    u = "deg" if a.unit == "deg" else "%"
    print(f"slopes ({u}): plan {res['plan_area_m2']:,.1f} m2, 3D {res['surface_area_m2']:,.1f} m2, mean {res['mean_slope']:.1f} {u}, max {res['max_slope']:.1f} {u}")
    for k in ("pdf", "csv", "json"):
        print(f"wrote {res[k]}")


def cmd_sections(a):
    from . import sections
    _utf8()
    sta_range = tuple(float(v) for v in a.sta_range.split(",")) if a.sta_range else None
    res = sections.run_sections(
        a.alignment, a.surface_a, out_dir=a.out, surface_b=a.surface_b,
        sta_step=a.step, half_width=a.half_width, off_step=a.off_step, sta_range=sta_range,
        label_a=a.label_a, label_b=a.label_b, name_a=a.name_a, name_b=a.name_b,
        half_thick=a.half_thick, name=a.name, title=a.title,
    )
    msg = f"extracted {res['station_count']} sections"
    if "cum_fill_m3" in res:
        msg += f" | AEA Fill {res['cum_fill_m3']:,.1f} m3, Cut {res['cum_cut_m3']:,.1f} m3, Net {res['cum_net_m3']:+,.1f} m3"
    print(msg)
    for k in ("pdf", "csv", "dxf"):
        print(f"wrote {res[k]}")


def cmd_vol_datum(a):
    from . import stockpile
    _utf8()
    if a.datum is None and not a.base_plane:
        sys.exit("vol-datum requires --datum Z or --base-plane")
    res = stockpile.run_vol_datum(
        a.surface, out_dir=a.out, datum=a.datum, use_base_plane=a.base_plane,
        boundary_path=a.boundary, surface_name=a.surface_name, name=a.name, title=a.title,
    )
    print(f"above {res['volume_above_m3']:,.2f} m3 | below {res['volume_below_m3']:,.2f} m3 | net {res['net_volume_m3']:+,.2f} m3")
    for k in ("pdf", "json"):
        print(f"wrote {res[k]}")


def cmd_unroll(a):
    from . import unroll
    _utf8()
    res = unroll.run_unroll(
        a.input, out_dir=a.out, design_radius=a.radius, axis_hint=a.axis,
        tol_mm=a.tol_mm, name=a.name, title=a.title,
    )
    print(f"unrolled {res['count']:,} pts | R={res['design_radius_m']:.4f} m | RMS {res['rms_mm']:.1f} mm | {res['pct_in_tol']:.1f}% in +/-{res['tol_mm']:g} mm")
    for k in ("pdf", "csv", "json"):
        print(f"wrote {res[k]}")


def cmd_cloudprep(a):
    from . import cloudprep
    _utf8()
    res = cloudprep.run_cloudprep(
        a.input, out_dir=a.out, thin_m=a.thin, do_sor=a.sor, sor_k=a.sor_k, sor_std=a.sor_std,
        do_ground=a.ground, ground_cell=a.ground_cell, ground_dz=a.ground_dz,
        do_walls_floors=a.walls_floors, build_tin=a.tin, tin_max_edge=a.max_edge, name=a.name,
    )
    print(f"cloudprep: {res['points_in']:,} -> {res['points_out']:,} points")
    for k in ("ground", "cloud", "floors", "walls", "tin", "json"):
        if res.get(k):
            print(f"wrote {res[k]}")


def cmd_hachures(a):
    from . import drafting
    _utf8()
    res = drafting.run_hachures(
        a.top, a.toe, out_dir=a.out, step=a.step, short_ratio=a.short_ratio,
        top_layer=a.top_layer, toe_layer=a.toe_layer, name=a.name,
    )
    print(f"generated {res['count']} slope hachure ticks")
    for k in ("dxf", "xml"):
        print(f"wrote {res[k]}")


def cmd_jxl2csv(a):
    from . import io as spio
    from .linework import write_pnezd
    _utf8()
    pts = spio.read_jxl(a.jxl)
    out = a.out or (os.path.splitext(a.jxl)[0] + ".csv")
    write_pnezd(out, [(p["id"], p["n"], p["e"], p["z"], p.get("code", "")) for p in pts])
    print(f"exported {len(pts)} points -> {out}")


def cmd_job_inspect(a):
    from . import io as spio
    from .linework import write_pnezd
    _utf8()
    pts = spio.decode_job_rtk(a.job, crs=a.crs, shift=(a.shift_n, a.shift_e, a.shift_z))
    print(f"decoded {len(pts)} RTK GNSS point(s) from {os.path.basename(a.job)}")
    if a.out:
        write_pnezd(a.out, [(p["id"], p["n"], p["e"], p["z"], p.get("code", "")) for p in pts])
        print(f"wrote {a.out}")


def cmd_read_msg(a):
    from . import io as spio
    _utf8()
    m = spio.read_msg(a.msg, extract_dir=a.extract)
    print(f"Subject: {m.get('subject', '')}")
    print(f"From:    {m.get('sender', '')}")
    print(f"To:      {m.get('to', '')}")
    if m.get("attachments"):
        print(f"Attachments ({len(m['attachments'])}): {', '.join(m['attachments'])}")
    body = (m.get("body") or "").strip()
    if body:
        print("\n" + body[:1200])


def cmd_boundary(a):
    from . import surftools
    _utf8()
    res = surftools.run_boundary(a.surface, out_dir=a.out, surface_name=a.surface_name, name=a.name)
    print(f"extracted {res['outer']} outer boundary loop(s) and {res['holes']} hole(s)")
    for k in ("dxf", "xml", "csv"):
        print(f"wrote {res[k]}")


def cmd_combine(a):
    from . import surftools
    _utf8()
    res = surftools.run_combine(a.surfaces, out_dir=a.out, mode=a.mode, grid_step=a.grid_step, max_edge=a.max_edge, name=a.name)
    print(f"combined ({res['mode']}): {res['points']:,} points, {res['triangles']:,} triangles -> {res['xml']}")


def cmd_transform(a):
    from . import transform
    _utf8()
    c_src, c_tgt = (a.control[0], a.control[1]) if a.control else (None, None)
    orig = tuple(float(v) for v in a.origin.split(",")) if a.origin else (0.0, 0.0)
    res = transform.run_transform(
        a.input, out_dir=a.out, control_src=c_src, control_tgt=c_tgt, allow_scale=not a.no_scale,
        dn=a.dn, de=a.de, dz=a.dz, rot_deg=a.rot_deg, scale=a.scale, origin_ne=orig, name=a.name,
    )
    if "calibration" in res:
        c = res["calibration"]
        print(f"Helmert fit ({c['count']} control): dN {c['dn']:+.4f} m, dE {c['de']:+.4f} m, dZ {c['dz']:+.4f} m, rot {c['rot_dms']}, scale {c['scale_ppm']:+.2f} ppm | RMS H {c['rms_h_mm']:.2f} mm")
    print(f"wrote {res['output']}")
    print(f"wrote {res['json']}")
    if res.get("residuals_csv"):
        print(f"wrote {res['residuals_csv']}")


def cmd_traverse(a):
    from . import traverse
    _utf8()
    start = tuple(float(v) for v in a.start.split(","))
    close = tuple(float(v) for v in a.close.split(",")) if a.close else None
    res = traverse.run_traverse(a.legs, start=start, out_dir=a.out, close_target=close, start_id=a.start_id, name=a.name, title=a.title)
    print(f"traverse ({res['leg_count']} legs, {res['total_length_m']:.2f} m): misclosure {res['misclosure_h_m']*1000:.1f} mm ({res['precision_ratio']})")
    for k in ("pdf", "csv", "json"):
        print(f"wrote {res[k]}")


def cmd_profile(a):
    from . import profile
    _utf8()
    sta_range = tuple(float(v) for v in a.sta_range.split(",")) if a.sta_range else None
    res = profile.run_profile(
        a.alignment, a.surfaces, out_dir=a.out, step=a.step, offset=a.offset,
        sta_range=sta_range, labels=a.labels, half_thick=a.half_thick, name=a.name, title=a.title,
    )
    print(f"profile: {res['station_count']} stations at offset {res['offset_m']:+.2f} m")
    for k in ("pdf", "csv", "dxf"):
        print(f"wrote {res[k]}")


def cmd_cutsheet(a):
    from . import cutsheet
    _utf8()
    res = cutsheet.run_cutsheet(
        a.shots, a.surface, out_dir=a.out, alignment_path=a.alignment,
        surface_name=a.surface_name, tol_m=a.tol, name=a.name, title=a.title,
    )
    print(f"cutsheet: {res['count']} pts | PASS {res['pass_count']} | FAIL {res['fail_count']} | Off {res['off_surface']}")
    for k in ("xlsx", "csv", "pdf"):
        print(f"wrote {res[k]}")


def cmd_devmap(a):
    from . import devmap
    _utf8()
    res = devmap.run_devmap(
        a.input, a.surface, out_dir=a.out, mode=a.mode, tol_mm=a.tol_mm,
        surface_name=a.surface_name, name=a.name, title=a.title,
    )
    print(f"devmap ({res['mode']}): {res['valid_points']:,} pts | RMS {res['rms_mm']:.1f} mm | {res['pct_in_tol']:.1f}% within +/-{res['tol_mm']:g} mm")
    for k in ("pdf", "csv", "dxf", "json"):
        print(f"wrote {res[k]}")


def cmd_icp(a):
    from . import icp
    _utf8()
    res = icp.run_icp(
        a.reference, a.moving, out_dir=a.out, dof=a.dof, voxel_m=a.voxel,
        max_dist=a.max_dist, apply_out=a.apply, name=a.name, title=a.title,
    )
    print(f"{res['dof']}-DOF ICP ({res['iterations']} iters): dN {res['dn_m']*1000:+.1f}, dE {res['de_m']*1000:+.1f}, dZ {res['dz_m']*1000:+.1f} mm, yaw {res['yaw_deg']:+.4f} deg | RMS {res['rms_before_mm']:.1f} -> {res['rms_after_mm']:.1f} mm")
    for k in ("pdf", "json", "registered"):
        if res.get(k):
            print(f"wrote {res[k]}")


def cmd_trench(a):
    from . import trench
    _utf8()
    cfg = {}
    if a.config:
        with open(a.config, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    dzones = [float(x) for x in a.depth_zones.split(",")] if a.depth_zones else cfg.get("depth_zones", trench.DEFAULT_DEPTH_ZONES)
    sm, paths = trench.run_trench(
        a.pipes or cfg["pipes"],
        a.ground or cfg["ground"],
        out_dir=a.out,
        od=a.od if a.od is not None else cfg.get("od", 0.15),
        elevation_ref=a.elevation_ref or cfg.get("elevation_ref", "center"),
        min_cover=a.min_cover if a.min_cover is not None else cfg.get("min_cover", 0.75),
        max_cover=a.max_cover if a.max_cover is not None else cfg.get("max_cover"),
        min_grade_pct=a.min_grade if a.min_grade is not None else cfg.get("min_grade_pct"),
        flow_direction=a.flow or cfg.get("flow_direction", "either"),
        bottom_width=a.width if a.width is not None else cfg.get("bottom_width", 1.0),
        bedding=a.bedding if a.bedding is not None else cfg.get("bedding", 0.15),
        side_slope=a.side_slope if a.side_slope is not None else cfg.get("side_slope", 0.0),
        depth_zones=dzones,
        backfill_layers=cfg.get("backfill_layers"),
        step=a.step if a.step is not None else cfg.get("step", 0.5),
        layers=a.layers or cfg.get("layers"),
        surface_name=a.surface_name or cfg.get("surface_name"),
        name=a.name or cfg.get("name"),
        title=a.title or cfg.get("title"),
    )
    print(
        f"trench ({sm['n_pipes']} pipes, {sm['total_length_m']:.1f} m): "
        f"excavation {sm['total_excavation_m3']:.1f} m3, net backfill {sm['total_net_backfill_m3']:.1f} m3 | "
        f"cover fails {sm['total_cover_fails']}, grade fails {sm['total_grade_fails']} -> {sm['status']}"
    )
    for k in ("pdf", "xlsx", "xml", "dxf", "json"):
        print(f"wrote {paths[k]}")
    if sm["status"] != "PASS" and not a.no_fail_exit:
        sys.exit(2)


def cmd_siteprep(a):
    from . import siteprep
    _utf8()
    cfg = {}
    if a.config:
        with open(a.config, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    layer_map = cfg.get("layer_map") or {}
    for pair in a.map_layer or []:
        if "=" not in pair:
            sys.exit(f"--map-layer expects REGEX=TARGET, got {pair!r}")
        pat, tgt = pair.split("=", 1)
        layer_map[pat] = tgt
    sm, paths = siteprep.run_siteprep(
        a.input or cfg["input"],
        out_dir=a.out,
        boundary_path=a.boundary or cfg.get("boundary"),
        drop_layers=a.drop_layers or cfg.get("drop_layers"),
        keep_layers=a.keep_layers or cfg.get("keep_layers"),
        layer_map=layer_map or None,
        dedupe_tol=a.dedupe_tol if a.dedupe_tol is not None else cfg.get("dedupe_tol", 0.005),
        elevate_contours=bool(a.elevate_contours or cfg.get("elevate_contours", False)),
        contour_layers=a.contour_layers or cfg.get("contour_layers"),
        label_tol=a.label_tol if a.label_tol is not None else cfg.get("label_tol", 2.0),
        spot_points=bool(a.spot_points or cfg.get("spot_points", False)),
        spot_layers=a.spot_layers or cfg.get("spot_layers"),
        drape_ground=a.drape_ground or cfg.get("drape_ground"),
        drape_offset=a.drape_offset if a.drape_offset is not None else cfg.get("drape_offset", 0.0),
        drape_surface_name=a.drape_surface_name or cfg.get("drape_surface_name"),
        join_tol=a.join_tol if a.join_tol is not None else cfg.get("join_tol"),
        weed_xy=a.weed_xy if a.weed_xy is not None else cfg.get("weed_xy"),
        weed_z=a.weed_z if a.weed_z is not None else cfg.get("weed_z"),
        do_break_crossings=bool(a.break_crossings or cfg.get("break_crossings", False)),
        spike_dz=a.spike_dz if a.spike_dz is not None else cfg.get("spike_dz", 5.0),
        name=a.name or cfg.get("name"),
        title=a.title or cfg.get("title"),
    )
    st, qa = sm["stats"], sm["qa"]
    print(
        f"siteprep: lines {st['lines_in']}->{st['lines_out']}, pts {st['points_in']}->{st['points_out']}, "
        f"blocks {st['blocks_exploded']}, dups -{st['duplicates_removed']}, elevated {st['contours_elevated']} | "
        f"QA flags Z=0:{qa['z_zero_count']} spikes:{qa['spike_count']} crossings:{qa['crossing_z_conflict_count']}"
    )
    for k in ("dxf", "spots_csv", "pdf", "json"):
        if paths.get(k):
            print(f"wrote {paths[k]}")


def cmd_fieldqa(a):
    from . import fieldqa
    _utf8()
    sm, paths = fieldqa.run_fieldqa(
        a.inputs,
        out_dir=a.out,
        control_path=a.control,
        fxl_path=a.fxl,
        bs_tol_mm=a.bs_tol_mm,
        mta_tol_mm=a.mta_tol_mm,
        dup_tol=a.dup_tol,
        build_dxf=a.build_dxf,
        name=a.name,
        title=a.title,
    )
    print(
        f"fieldqa ({sm['n_shots']} shots): BS fails {sm['bs_fails']}, MTA fails {sm['mta_fails']}, "
        f"HT flags {sm['target_height_flags']}, dup IDs {sm['dup_id_count']}, "
        f"unknown codes {sm['unknown_code_count']} -> {sm['status']}"
    )
    for k in ("pdf", "xlsx", "dxf", "json"):
        if paths.get(k):
            print(f"wrote {paths[k]}")
    if sm["status"] != "PASS" and not a.no_fail_exit:
        sys.exit(2)


def cmd_audit_tbc(a):
    from . import audit_tbc
    _utf8()
    sm, paths = audit_tbc.run_audit_tbc(
        a.reports,
        out_dir=a.out,
        ctrl_tol_mm=a.ctrl_tol_mm,
        rms_tol_m=a.rms_tol_m,
        min_ratio=a.min_ratio,
        cal_tol_mm=a.cal_tol_mm,
        name=a.name,
        title=a.title,
    )
    print(
        f"audit-tbc ({sm['n_reports']} reports): FAILs {sm['total_fails']}, WARNs {sm['total_warnings']} -> {sm['status']}"
    )
    for k in ("pdf", "xlsx", "json"):
        print(f"wrote {paths[k]}")
    if sm["status"] == "FAIL" and not a.no_fail_exit:
        sys.exit(2)


def cmd_conformance(a):
    from . import conformance
    _utf8()
    res, paths = conformance.run_conformance(
        a.asbuilt,
        a.design,
        out_dir=a.out,
        mode=a.mode,
        match_mode=a.match,
        search_h=a.search_h,
        search_v=a.search_v,
        tol_h=a.tol_h,
        tol_left=a.tol_left,
        tol_right=a.tol_right,
        tol_v=a.tol_v,
        tol_up=a.tol_up,
        tol_down=a.tol_down,
        v_offset=a.v_offset,
        alignment_path=a.alignment,
        design_layers=a.design_layers,
        name=a.name,
        title=a.title,
    )
    print(
        f"conformance ({res['mode']}): {res['matched']}/{res['count']} matched | "
        f"PASS {res['pass_count']} | FAIL {res['fail_count']} ({res['pct_pass']:.1f}%) | "
        f"Max H {res['max_h_mm']:.1f} mm, Max |dZ| {res['max_abs_z_mm']:.1f} mm -> {res['status']}"
    )
    for k in ("pdf", "xlsx", "dxf", "json"):
        print(f"wrote {paths[k]}")
    if res["status"] != "PASS" and not a.no_fail_exit:
        sys.exit(2)


def fmt(s):
    from .cfmap import fmt_sta
    return fmt_sta(s)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="surfpatch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def p(name, fn, xml=True, out=False):
        sp = sub.add_parser(name)
        sp.set_defaults(fn=fn)
        if xml:
            sp.add_argument("xml")
            sp.add_argument("--surface", help="surface name when the file holds several")
        if out:
            sp.add_argument("out")
            sp.add_argument("--name", help="name of the output surface (default: input name)")
            sp.add_argument("--desc", help="description written into the output surface")
        return sp

    def shots(sp, required):
        sp.add_argument("--csv", nargs="+", required=required, help="survey CSV files (wildcards ok)")
        sp.add_argument("--code", help="regex: only shots whose code matches")
        sp.add_argument("--order", default="PNEZD", help="column order for CSVs without a header")

    sp = sub.add_parser("info"); sp.set_defaults(fn=cmd_info); sp.add_argument("xml", nargs="+")
    sp = p("spikes", cmd_spikes); sp.add_argument("--boundary"); sp.add_argument("--threshold", type=float, default=0.75)
    sp.add_argument("--top", type=int, default=20)
    sp = p("sparse", cmd_sparse); sp.add_argument("--max-edge", type=float, default=12.0)
    sp.add_argument("--min-area", type=float, default=300.0); sp.add_argument("--json", help="write regions (for insert)")
    sp = p("trace", cmd_trace); shots(sp, True); sp.add_argument("--boundary"); sp.add_argument("--tol", type=float, default=0.006)
    sp = p("cut", cmd_cut, out=True); shots(sp, False); sp.add_argument("--boundary")
    sp.add_argument("--tol", type=float, default=0.006, help="3D match distance shot -> vertex (m)")
    sp = p("insert", cmd_insert, out=True); shots(sp, True); sp.add_argument("--boundary")
    sp.add_argument("--min-sep", type=float, default=0.10); sp.add_argument("--rings", type=int, default=1)
    sp = sub.add_parser("diff"); sp.set_defaults(fn=cmd_diff); sp.add_argument("new"); sp.add_argument("old")
    sp.add_argument("--surface"); sp.add_argument("--surface-old"); sp.add_argument("--boundary")
    sp.add_argument("--step", type=float, default=0.25)
    sp = sub.add_parser("isopach", help="exact cut/fill volumes between two surfaces (TBC earthwork report)")
    sp.set_defaults(fn=cmd_isopach)
    sp.add_argument("initial", help="initial / work-in-progress surface, e.g. OG"); sp.add_argument("final", help="final / as-built surface")
    sp.add_argument("--surface"); sp.add_argument("--surface-final"); sp.add_argument("--boundary", help="DXF boundary polygon")
    sp.add_argument("--interval", type=float, help="elevation range size for volumes by range (m)")
    sp.add_argument("--origin", type=float, default=0.0, help="range limits are origin + k * interval")
    sp.add_argument("--zero-dxf", help="write the cut/fill zero line to this DXF")
    sp = p("drone", cmd_drone); sp.add_argument("out_dir")
    sp.add_argument("--laz", nargs="+", required=True, help="drone flights (LAS/LAZ, wildcards ok), 2 or more")
    sp.add_argument("--boundary", help="DXF: patch only inside this polygon")
    sp.add_argument("--check", help="independent cloud (e.g. TLS LAZ) to reject cells the drone gets wrong")
    sp.add_argument("--check-tol", type=float, default=0.25)
    sp.add_argument("--step", type=float, default=0.5, help="cell size (m)")
    sp.add_argument("--confirm", type=float, default=0.10, help="second flight must agree within this (m)")
    sp.add_argument("--min-drop", type=float, default=0.10, help="patch only where ground is this far below (m)")
    sp.add_argument("--min-area", type=float, default=4.0, help="drop patch pieces smaller than this (m2)")
    sp.add_argument("--name"); sp.add_argument("--download", action="store_true",
                                               help="allow reading OneDrive online-only files (downloads them)")
    sp = sub.add_parser("todxf"); sp.set_defaults(fn=cmd_todxf); sp.add_argument("xml", nargs="+"); sp.add_argument("--out")
    sp = sub.add_parser("rebuild-source"); sp.set_defaults(fn=cmd_rebuild_source); sp.add_argument("xml"); sp.add_argument("out")
    sp.add_argument("--bbox", type=float, nargs=4, metavar=("EMIN", "NMIN", "EMAX", "NMAX"))
    sp.add_argument("--max-edge", type=float, default=15.0, help="used only when the export has no Boundary")
    sp.add_argument("--name")
    sp = sub.add_parser("mtx-to-xyz"); sp.set_defaults(fn=cmd_mtx_to_xyz); sp.add_argument("mtx")
    sp.add_argument("out", nargs="?", help="default: '<mtx name> (from MTX).xyz' beside it")

    sp = sub.add_parser("cfmap"); sp.set_defaults(fn=cmd_cfmap)
    sp.add_argument("config", help="JSON config (see surfpatch.cfmap)")
    sp.add_argument("scan", nargs="+", help="scan CSV / LAS / LAZ files (wildcards ok), combined")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem (default: first scan's name)")
    sp.add_argument("--order", default="PNEZD", help="column order for CSVs without a header")
    sp.add_argument("--engine", choices=["auto", "cloudcompare", "section"])
    sp.add_argument("--no-sheet", action="store_true", help="map views + sheetwrap job only")
    sp.add_argument("--no-changes", action="store_true", help="skip the 'changes since the last scan' cover")
    sp.add_argument("--download", action="store_true", help="allow reading OneDrive online-only LAZ")

    sp = sub.add_parser("cflatest", help="one C-F map from every scan in the config's history, newest scan wins")
    sp.set_defaults(fn=cmd_cflatest)
    sp.add_argument("config", help="cfmap JSON config with 'history' (and optional 'latest')")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--since", help="only scans dated YYMMDD or later")
    sp.add_argument("--until", help="only scans dated YYMMDD or earlier")

    sp = sub.add_parser("volreport", help="TIN-to-TIN volume report PDFs from a JSON job file")
    sp.set_defaults(fn=cmd_volreport)
    sp.add_argument("job", help="JSON job file (see surfpatch.volreport)")
    sp.add_argument("names", nargs="*", help="report names to build (default: all in job)")
    sp.add_argument("--out", help="output folder (overrides out_dir in job JSON)")
    sp.add_argument("--overwrite", action="store_true", help="replace report PDFs that already exist")

    def cmd_lazcheck(args):
        from . import lazcheck
        if (args.control is None) == (args.against is None):
            sys.exit("lazcheck: give exactly one of --control CSV or --against OTHER.laz")
        classes = [int(c) for c in args.classes.split(",")] if args.classes else None
        if args.control:
            res = lazcheck.check_laz_bias(
                args.laz, args.control, radius=args.radius, min_points=args.min_points,
                max_bias=args.max_bias, max_tilt_per_100m=args.max_tilt, order=args.order,
                classes=classes, stat=args.stat,
            )
            print(lazcheck.format_bias_report(res))
        else:
            res = lazcheck.check_laz_pair(args.laz, args.against, cell=args.cell, max_bias=args.max_bias,
                                          max_tilt_per_100m=args.max_tilt, classes=classes)
            print(lazcheck.format_pair_report(res))
        if res["status"] != "OK":
            sys.exit(2)

    sp = sub.add_parser("lazcheck", help="check LAS/LAZ vertical bias and tilt against control or another flight")
    sp.set_defaults(fn=cmd_lazcheck)
    sp.add_argument("laz", help="LAS or LAZ point cloud")
    sp.add_argument("--control", help="control/check-point CSV (P,N,E,Z[,D])")
    sp.add_argument("--against", help="earlier flight LAS/LAZ: grid both (lowest point per cell) and difference")
    sp.add_argument("--cell", type=float, default=1.0, help="grid cell for --against (m)")
    sp.add_argument("--classes", help="keep only these LAS classes, e.g. 2 (ground) or 2,8")
    sp.add_argument("--stat", choices=("plane", "median", "low"), default="plane",
                    help="cloud elevation at each control point: robust local plane (default), robust median, "
                         "or 5th percentile (vegetated, unclassified)")
    sp.add_argument("--radius", type=float, default=0.5, help="search radius around each point (m)")
    sp.add_argument("--min-points", type=int, default=5, help="min cloud points inside radius")
    sp.add_argument("--max-bias", type=float, default=0.05, help="warning threshold for |median dz| (m)")
    sp.add_argument("--max-tilt", type=float, default=0.05, help="warning threshold for tilt (m per 100 m)")
    sp.add_argument("--order", default="PNEZD", help="column order for headerless control CSV")

    sp = sub.add_parser("seccheck", help="check a design TIN against sections drawn on vector PDF sheets")
    sp.set_defaults(fn=cmd_seccheck)
    sp.add_argument("config", nargs="?", help="JSON config (see surfpatch.seccheck)")
    sp.add_argument("--out", help="output folder")
    sp.add_argument("--design", help="design LandXML (overrides the config)")
    sp.add_argument("--no-plots", action="store_true")
    sp.add_argument("--styles", metavar="PDF", help="list line stroke styles on a PDF page and exit")
    sp.add_argument("--page", type=int, default=0)

    sp = sub.add_parser("stocheck", help="station / offset / dEl check of field shots against an .rxl design")
    sp.set_defaults(fn=cmd_stocheck)
    sp.add_argument("config", help="JSON config (see surfpatch.stocheck)")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--csv", nargs="+", help="field CSV(s), overriding the config's 'csv'")
    sp.add_argument("--alignment", help="alignment .rxl, overriding the config")
    sp.add_argument("--name", help="output file stem, overriding the config's 'name'")

    sp = sub.add_parser("blastcheck", help="drill holes (blast plan / pre-shear layout) vs an .rxl cut: wall "
                        "clearance, sub-drill, spacing")
    sp.set_defaults(fn=cmd_blastcheck)
    sp.add_argument("config", help="JSON config (see surfpatch.blastcheck)")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--csv", nargs="+", help="hole CSV(s), overriding the config's 'csv'")
    sp.add_argument("--alignment", help="corridor .rxl, overriding the config")
    sp.add_argument("--name", help="output file stem, overriding the config's 'name'")

    sp = sub.add_parser("rocksupport", help="dowel / rock bolt / drain as-builts on the walls of an .rxl cut: "
                        "master list, bay names, spacing, coverage, wall elevation sheets")
    sp.set_defaults(fn=cmd_rocksupport)
    sp.add_argument("config", help="JSON config (see surfpatch.rocksupport)")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--csv", nargs="+", help="as-built CSV(s), oldest first, overriding the config's 'csv'")
    sp.add_argument("--alignment", help="corridor .rxl, overriding the config")
    sp.add_argument("--name", help="output file stem, overriding the config's 'name'")

    sp = sub.add_parser("tie", help="slope from a design edge to the ground (daylight): catch line, slope TIN, "
                        "volumes, report")
    sp.set_defaults(fn=cmd_tie)
    sp.add_argument("config", nargs="?", help="JSON config (see surfpatch.tie); flags override it")
    sp.add_argument("--edge", help="edge line: DXF, LandXML PlanFeatures or CSV")
    sp.add_argument("--layer", help="edge layer (wildcards ok)")
    sp.add_argument("--line", help="edge line name (TBC name / PlanFeature name)")
    sp.add_argument("--z", type=float, help="elevation for a 2D edge")
    sp.add_argument("--ground", help="ground surface: LandXML TIN or DXF mesh")
    sp.add_argument("--side", choices=["left", "right", "out", "in"],
                    help="open edge: left / right of its direction; closed edge: out / in (default out)")
    sp.add_argument("--cut", help="cut slope H:V (e.g. 2:1, 0.5:1, 50%%)")
    sp.add_argument("--fill", help="fill slope H:V")
    sp.add_argument("--no-cut", action="store_true", help="no cut slope (fill only)")
    sp.add_argument("--no-fill", action="store_true", help="no fill slope (cut only)")
    sp.add_argument("--bench", nargs=2, type=float, metavar=("HEIGHT", "WIDTH"), help="cut benches")
    sp.add_argument("--limit", help="DXF plan limit: the slope stops at it (reported)")
    sp.add_argument("--max", type=float, help="farthest the slope may reach, m (default 40)")
    sp.add_argument("--step", type=float, help="grid size, m (default 0.25)")
    sp.add_argument("--report-step", type=float, help="station interval for the table / sections, m (default 10)")
    sp.add_argument("--start-station", type=float, help="station of the edge's first vertex (default 0)")
    sp.add_argument("--ends", choices=["square", "round"], help="open edge ends (default square)")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("drape", help="drape lines or points onto a TIN surface")
    sp.set_defaults(fn=cmd_drape)
    sp.add_argument("input", help="DXF, LandXML PlanFeatures or CSV of points")
    sp.add_argument("surface", help="LandXML TIN or DXF mesh")
    sp.add_argument("--surface-name", help="surface name when the file holds several")
    sp.add_argument("--layer", nargs="+", help="only these layers (wildcards ok)")
    sp.add_argument("--mode", choices=["exact", "vertices"], default="exact",
                    help="exact: a vertex at every TIN edge crossing (default); vertices: only the line's own")
    sp.add_argument("--step", type=float, help="also add a vertex every STEP m")
    sp.add_argument("--offset", type=float, default=0.0, help="added to every elevation, m")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("inverse", help="bearings and distances between points; DXF line / curve table")
    sp.set_defaults(fn=cmd_inverse)
    sp.add_argument("input", help="CSV of points, or a DXF (lines + POINTs)")
    g = sp.add_mutually_exclusive_group()
    g.add_argument("--path", help="point names in order, comma separated (default: file order)")
    g.add_argument("--pairs", help="FROM-TO pairs, comma separated")
    g.add_argument("--radial", help="from this point to every other")
    sp.add_argument("--closed", action="store_true", help="close the path; report area and perimeter")
    sp.add_argument("--alignment", help=".rxl or LandXML alignment: station / offset of each point")
    sp.add_argument("--layer", nargs="+", help="DXF layers (wildcards ok)")
    sp.add_argument("--seconds", type=int, default=0, help="decimals on the seconds (default 0)")
    sp.add_argument("--title")
    sp.add_argument("--out", help="output folder (PDF + CSV); without it the table is only printed")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("cogo", help="COGO / drafting command file -> named DXF, LandXML, CSV, PDF")
    sp.set_defaults(fn=cmd_cogo)
    sp.add_argument("script", help="command file (commands: see the README or surfpatch/cogo.py)")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("multilift", help="11x17 multi-lift stacked volume report PDF + schedule CSV")
    sp.set_defaults(fn=cmd_multilift)
    sp.add_argument("config", help="JSON config (base, lifts[], optional alignment, exclude DXF, sections[])")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("contours", help="extract major/minor contours from a TIN -> DXF, LandXML, 11x17 PDF")
    sp.set_defaults(fn=cmd_contours)
    sp.add_argument("surface", help="LandXML TIN or DXF mesh")
    sp.add_argument("--interval", type=float, required=True, help="contour interval, m (e.g. 0.5)")
    sp.add_argument("--major", type=int, default=5, help="major contour every N intervals (default 5)")
    sp.add_argument("--min-len", type=float, default=0.5, help="drop contour slivers shorter than this, m")
    sp.add_argument("--surface-name", help="surface name when file holds several")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("surf-intersect", help="exact 3D daylight/intersection polyline where two TINs cross")
    sp.set_defaults(fn=cmd_surf_intersect)
    sp.add_argument("surface_a", help="first LandXML TIN or DXF mesh")
    sp.add_argument("surface_b", help="second LandXML TIN or DXF mesh")
    sp.add_argument("--name-a", help="surface name in surface_a")
    sp.add_argument("--name-b", help="surface name in surface_b")
    sp.add_argument("--min-len", type=float, default=0.2, help="drop segments shorter than this, m")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("offset-slope", help="3D parallel offset of linework by (H, dZ) or (H, slope H:V or %%)")
    sp.set_defaults(fn=cmd_offset_slope)
    sp.add_argument("lines", help="DXF or LandXML PlanFeatures")
    sp.add_argument("--dist", type=float, required=True, help="horizontal offset distance, m")
    sp.add_argument("--side", choices=["left", "right", "out", "in"], default="right")
    sp.add_argument("--dz", type=float, help="vertical shift, m")
    sp.add_argument("--slope", help="slope H:V (e.g. 2:1) or percent (e.g. -2%%)")
    sp.add_argument("--down", action="store_true", help="apply unsigned slope downward (default upward)")
    sp.add_argument("--layer", nargs="+", help="only these layers (wildcards ok)")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("surf-to-grid", help="sample a TIN on a regular N/E or station/offset grid -> CSV + DXF")
    sp.set_defaults(fn=cmd_surf_to_grid)
    sp.add_argument("surface", help="LandXML TIN or DXF mesh")
    sp.add_argument("--spacing", type=float, help="regular N/E grid spacing, m")
    sp.add_argument("--alignment", help=".rxl or LandXML alignment for station/offset grid")
    sp.add_argument("--alignment-name", help="alignment name if file holds several")
    sp.add_argument("--sta-step", type=float, default=10.0, help="station interval, m (default 10)")
    sp.add_argument("--off-step", type=float, default=2.0, help="offset interval, m (default 2)")
    sp.add_argument("--off-range", default="-10,10", help="offset min,max m (default -10,10)")
    sp.add_argument("--sta-range", help="optional station min,max m")
    sp.add_argument("--surface-name", help="surface name if file holds several")
    sp.add_argument("--prefix", default="G", help="point ID prefix (default G)")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("lineclean", help="Smart Join, 2D/3D Optimize/Weed, and Crossing Breakline QA")
    sp.set_defaults(fn=cmd_lineclean)
    sp.add_argument("input", help="DXF or LandXML PlanFeatures")
    sp.add_argument("--join", type=float, help="Smart Join endpoint snap tolerance, m (e.g. 0.05)")
    sp.add_argument("--weed", type=float, help="Optimize/Weed horizontal tolerance, m (e.g. 0.01)")
    sp.add_argument("--weed-z", type=float, default=0.005, help="grade-break vertical tolerance, m (default 0.005)")
    sp.add_argument("--no-crossings", action="store_true", help="skip crossing breakline check")
    sp.add_argument("--break-crossings", action="store_true", help="auto-split lines at crossings")
    sp.add_argument("--layer", nargs="+", help="only these layers (wildcards ok)")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("bestfit", help="best-fit straight line or circular arc to surveyed points -> DXF, CSV, PDF")
    sp.set_defaults(fn=cmd_bestfit)
    sp.add_argument("input", help="CSV of points or DXF POINTs")
    sp.add_argument("--mode", choices=["line", "arc"], required=True)
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("fit", help="point cloud geometry QC: plane flatness/plumbness, cylinder/pipe, or cloud slice")
    sp.set_defaults(fn=cmd_fit)
    sp.add_argument("input", help="LAS/LAZ point cloud, CSV, or DXF POINTs")
    sp.add_argument("--mode", choices=["plane", "cylinder", "slice"], required=True)
    sp.add_argument("--axis", choices=["vertical", "horizontal"], help="optional cylinder axis hint")
    sp.add_argument("--slice-z", type=float, help="horizontal slice elevation, m")
    sp.add_argument("--section", help="vertical slice endpoints N0,E0,N1,E1")
    sp.add_argument("--half-thickness", type=float, default=0.05, help="slice half-thickness, m (default 0.05)")
    sp.add_argument("--bin-step", type=float, default=0.10, help="slice vertex spacing, m (default 0.10)")
    sp.add_argument("--closed", action="store_true", help="treat horizontal slice as closed loop (shaft/column)")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("flatness", help="concrete slab QC: levelness, virtual straightedge (3mm/3m), and ASTM E1155 FF/FL")
    sp.set_defaults(fn=cmd_flatness)
    sp.add_argument("input", help="LAS/LAZ point cloud, CSV of shots, DXF POINTs, or LandXML TIN")
    sp.add_argument("--surface-name", help="surface name if input is a multi-surface LandXML")
    sp.add_argument("--boundary", help="optional DXF/LandXML closed polygon to clip the slab")
    sp.add_argument("--datum", type=float, help="design slab elevation, m (default: slab mean)")
    sp.add_argument("--cell", type=float, default=0.05, help="grid cell size, m (default 0.05)")
    sp.add_argument("--level-tol", type=float, default=6.0, help="levelness tolerance, +/- mm (default 6.0)")
    sp.add_argument("--ruler", type=float, default=3.0, help="virtual straightedge length, m (default 3.0)")
    sp.add_argument("--flat-tol", type=float, default=3.0, help="straightedge gap tolerance, mm (default 3.0)")
    sp.add_argument("--line-spacing", type=float, default=1.5, help="ASTM E1155 sample line spacing, m (default 1.5)")
    sp.add_argument("--edge-inset", type=float, default=0.60, help="ASTM E1155 edge inset, m (default 0.60)")
    sp.add_argument("--metric", action="store_true", help="use ASTM E1155M (300 mm step) instead of E1155 (1 ft step)")
    sp.add_argument("--target-ff", type=float, help="specified FF target (e.g. 35 or 50)")
    sp.add_argument("--target-fl", type=float, help="specified FL target (e.g. 25 or 35)")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("slopes", help="slope analysis map & area-by-slope-range table -> 11x17 PDF, CSV, JSON")
    sp.set_defaults(fn=cmd_slopes)
    sp.add_argument("surface", help="LandXML TIN or DXF mesh")
    sp.add_argument("--unit", choices=["deg", "pct"], default="deg", help="slope unit (default deg)")
    sp.add_argument("--breaks", help="comma-separated band breaks (e.g. 5,15,30,45)")
    sp.add_argument("--boundary", help="optional DXF/LandXML closed polygon")
    sp.add_argument("--surface-name", help="surface name if file holds several")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("sections", help="cross-sections along an alignment/polyline + section comparison (AEA volumes)")
    sp.set_defaults(fn=cmd_sections)
    sp.add_argument("alignment", help=".rxl, LandXML Alignment, or DXF/LandXML polyline")
    sp.add_argument("surface_a", help="primary surface (LandXML TIN, DXF mesh, or LAS/LAZ/CSV cloud)")
    sp.add_argument("surface_b", nargs="?", help="optional comparison surface (as-built / final)")
    sp.add_argument("--step", type=float, default=10.0, help="station interval, m (default 10)")
    sp.add_argument("--half-width", type=float, default=15.0, help="section half-width each side, m (default 15)")
    sp.add_argument("--off-step", type=float, default=0.5, help="offset sample spacing, m (default 0.5)")
    sp.add_argument("--sta-range", help="optional station min,max m")
    sp.add_argument("--label-a", help="legend label for surface_a")
    sp.add_argument("--label-b", help="legend label for surface_b")
    sp.add_argument("--name-a", help="surface name inside surface_a")
    sp.add_argument("--name-b", help="surface name inside surface_b")
    sp.add_argument("--half-thick", type=float, default=0.25, help="point cloud slice half-thickness, m (default 0.25)")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("vol-datum", help="exact TIN volume above/below a datum elevation or sloped base plane")
    sp.set_defaults(fn=cmd_vol_datum)
    sp.add_argument("surface", help="LandXML TIN or DXF mesh")
    sp.add_argument("--datum", type=float, help="flat reference elevation, m")
    sp.add_argument("--base-plane", action="store_true", help="fit sloped base plane through TIN perimeter (stockpiles)")
    sp.add_argument("--boundary", help="optional DXF/LandXML closed polygon")
    sp.add_argument("--surface-name", help="surface name if file holds several")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("unroll", help="unroll cylindrical/tunnel/shaft cloud into radial deviation map -> PDF, CSV, JSON")
    sp.set_defaults(fn=cmd_unroll)
    sp.add_argument("input", help="LAS/LAZ point cloud, CSV, or DXF POINTs")
    sp.add_argument("--radius", type=float, help="design radius, m (default: fitted radius)")
    sp.add_argument("--axis", choices=["vertical", "horizontal"], help="optional cylinder axis hint")
    sp.add_argument("--tol-mm", type=float, default=25.0, help="radial tolerance, +/- mm (default 25)")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("cloudprep", help="point cloud thinning, SOR noise filter, bare-earth ground, walls/floors")
    sp.set_defaults(fn=cmd_cloudprep)
    sp.add_argument("input", help="LAS/LAZ point cloud, CSV, or DXF POINTs")
    sp.add_argument("--thin", type=float, help="uniform voxel thinning spacing, m (e.g. 0.10)")
    sp.add_argument("--sor", action="store_true", help="run statistical outlier removal (noise filter)")
    sp.add_argument("--sor-k", type=int, default=12, help="SOR neighbour count (default 12)")
    sp.add_argument("--sor-std", type=float, default=2.5, help="SOR std-dev multiplier (default 2.5)")
    sp.add_argument("--ground", action="store_true", help="extract bare-earth ground points")
    sp.add_argument("--ground-cell", type=float, default=0.5, help="ground grid cell, m (default 0.5)")
    sp.add_argument("--ground-dz", type=float, default=0.25, help="max height above ground envelope, m (default 0.25)")
    sp.add_argument("--walls-floors", action="store_true", help="segment floors vs walls by local PCA normal")
    sp.add_argument("--tin", action="store_true", help="also build a LandXML TIN from the output cloud")
    sp.add_argument("--max-edge", type=float, default=5.0, help="max TIN edge length, m (default 5.0)")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("hachures", help="generate CAD slope indicator ticks (hachures) between top and toe lines")
    sp.set_defaults(fn=cmd_hachures)
    sp.add_argument("top", help="top-of-slope DXF or LandXML PlanFeatures")
    sp.add_argument("toe", help="toe-of-slope DXF or LandXML PlanFeatures")
    sp.add_argument("--step", type=float, default=2.0, help="spacing between ticks along top, m (default 2.0)")
    sp.add_argument("--short-ratio", type=float, default=0.5, help="short tick length ratio (default 0.5)")
    sp.add_argument("--top-layer", help="filter top file to this layer")
    sp.add_argument("--toe-layer", help="filter toe file to this layer")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("jxl2csv", help="export Trimble Access .jxl job points to PNEZD CSV")
    sp.set_defaults(fn=cmd_jxl2csv)
    sp.add_argument("jxl", help="Trimble Access .jxl file")
    sp.add_argument("--out", help="output CSV path (default: <jxl>.csv)")

    sp = sub.add_parser("job-inspect", help="decode Trimble Access binary .job RTK GNSS points to PNEZD CSV")
    sp.set_defaults(fn=cmd_job_inspect)
    sp.add_argument("job", help="Trimble Access .job file")
    sp.add_argument("--crs", default="EPSG:3157", help="projected CRS (default EPSG:3157)")
    sp.add_argument("--shift-n", type=float, default=0.0, help="site calibration dN, m")
    sp.add_argument("--shift-e", type=float, default=0.0, help="site calibration dE, m")
    sp.add_argument("--shift-z", type=float, default=0.0, help="site calibration dZ, m")
    sp.add_argument("--out", help="optional output CSV path")

    sp = sub.add_parser("read-msg", help="read Outlook .msg email metadata/body and optionally extract attachments")
    sp.set_defaults(fn=cmd_read_msg)
    sp.add_argument("msg", help="Outlook .msg file")
    sp.add_argument("--extract", help="optional folder to extract attachments into")

    sp = sub.add_parser("boundary", help="extract outer perimeter and interior hole polygons of a TIN -> DXF, XML, CSV")
    sp.set_defaults(fn=cmd_boundary)
    sp.add_argument("surface", help="LandXML TIN or DXF mesh")
    sp.add_argument("--surface-name", help="surface name if file holds several")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("combine", help="combine 2+ LandXML TINs (priority overlay, lowest/min, or highest/max)")
    sp.set_defaults(fn=cmd_combine)
    sp.add_argument("surfaces", nargs="+", help="2+ LandXML TINs or DXF meshes (base first for priority mode)")
    sp.add_argument("--mode", choices=["priority", "min", "max"], default="priority")
    sp.add_argument("--grid-step", type=float, default=0.5, help="grid spacing for min/max mode, m (default 0.5)")
    sp.add_argument("--max-edge", type=float, help="max triangle edge for min/max mode, m")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output surface stem (default combined)")

    sp = sub.add_parser("transform", help="Helmert 2D/3D site calibration and coordinate transformation (CSV/DXF/XML/LAZ)")
    sp.set_defaults(fn=cmd_transform)
    sp.add_argument("input", help="CSV, DXF, LandXML TIN, or LAS/LAZ file to transform")
    sp.add_argument("--control", nargs=2, metavar=("SRC_CSV", "TGT_CSV"), help="matched control CSVs to solve Helmert fit")
    sp.add_argument("--no-scale", action="store_true", help="rigid rotation + translation only (scale = 1.0)")
    sp.add_argument("--dn", type=float, default=0.0, help="northing shift, m")
    sp.add_argument("--de", type=float, default=0.0, help="easting shift, m")
    sp.add_argument("--dz", type=float, default=0.0, help="elevation shift, m")
    sp.add_argument("--rot-deg", type=float, default=0.0, help="clockwise rotation, deg")
    sp.add_argument("--scale", type=float, default=1.0, help="scale factor (default 1.0)")
    sp.add_argument("--origin", help="rotation origin N,E (default 0,0)")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("traverse", help="2D/3D Bowditch (Compass) traverse adjustment & 11x17 closure PDF")
    sp.set_defaults(fn=cmd_traverse)
    sp.add_argument("legs", help="CSV of traverse legs (columns: to, azimuth|bearing, hd, [dz])")
    sp.add_argument("--start", required=True, help="start coordinates N,E,Z")
    sp.add_argument("--close", help="optional closing coordinates N,E,Z (default: closed loop to --start)")
    sp.add_argument("--start-id", default="START", help="start point ID (default START)")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("profile", help="longitudinal profile sheet along an alignment/polyline -> 11x17 PDF, CSV, 3D DXF")
    sp.set_defaults(fn=cmd_profile)
    sp.add_argument("alignment", help=".rxl, LandXML Alignment, or DXF/LandXML polyline")
    sp.add_argument("surfaces", nargs="+", help="1+ surfaces (LandXML TIN, DXF mesh, or LAS/LAZ/CSV cloud)")
    sp.add_argument("--step", type=float, default=1.0, help="station sample interval, m (default 1.0)")
    sp.add_argument("--offset", type=float, default=0.0, help="offset from CL (+ right, - left), m (default 0)")
    sp.add_argument("--sta-range", help="optional station min,max m")
    sp.add_argument("--labels", nargs="+", help="optional legend labels for each surface")
    sp.add_argument("--half-thick", type=float, default=0.25, help="point cloud slice half-thickness, m")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("cutsheet", help="field grade cut sheet (hub shots vs TIN or .rxl) -> XLSX, CSV, 11x17 PDF")
    sp.set_defaults(fn=cmd_cutsheet)
    sp.add_argument("shots", help="field hub/stake shots CSV (PNEZD / header)")
    sp.add_argument("surface", help="design LandXML TIN or .rxl corridor")
    sp.add_argument("--alignment", help="optional .rxl or LandXML alignment for Station/Offset")
    sp.add_argument("--surface-name", help="surface name if file holds several")
    sp.add_argument("--tol", type=float, default=0.02, help="PASS/FAIL elevation tolerance, m (default 0.02)")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("devmap", help="2.5D/3D point-to-surface deviation map -> 11x17 PDF, outliers CSV/DXF, JSON")
    sp.set_defaults(fn=cmd_devmap)
    sp.add_argument("input", help="LAS/LAZ cloud, CSV of shots, or DXF POINTs")
    sp.add_argument("surface", help="reference LandXML TIN or DXF mesh")
    sp.add_argument("--mode", choices=["vertical", "3d"], default="vertical", help="vertical dZ (default) or 3D distance")
    sp.add_argument("--tol-mm", type=float, default=25.0, help="tolerance, +/- mm (default 25)")
    sp.add_argument("--surface-name", help="surface name if file holds several")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("icp", help="3/4/6-DOF point-to-plane ICP cloud registration -> 11x17 QC PDF, JSON, registered cloud")
    sp.set_defaults(fn=cmd_icp)
    sp.add_argument("reference", help="reference LAS/LAZ/CSV/DXF cloud")
    sp.add_argument("moving", help="moving LAS/LAZ/CSV/DXF cloud to align")
    sp.add_argument("--dof", type=int, choices=[3, 4, 6], default=3, help="3=shift only, 4=shift+yaw, 6=full rigid (default 3)")
    sp.add_argument("--voxel", type=float, default=0.05, help="thinning voxel size for dense clouds, m (default 0.05)")
    sp.add_argument("--max-dist", type=float, default=0.50, help="max correspondence search distance, m (default 0.50)")
    sp.add_argument("--apply", action="store_true", help="also write the registered moving cloud")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("trench", help="utility cover-depth QA, hydraulic grade check & trench takeoff -> 11x17 PDF, XLSX, TIN XML, DXF, JSON")
    sp.set_defaults(fn=cmd_trench)
    sp.add_argument("pipes", nargs="?", help="3D pipe/duct linework DXF or LandXML (<PlanFeatures>)")
    sp.add_argument("ground", nargs="?", help="OG or FG surface LandXML TIN or DXF mesh")
    sp.add_argument("--config", help="optional JSON config (pipes, ground, template, backfill_layers, etc.)")
    sp.add_argument("--od", type=float, help="pipe outer diameter, m (default 0.15)")
    sp.add_argument("--elevation-ref", choices=["center", "crown", "invert"], help="what input polyline Z represents (default center)")
    sp.add_argument("--min-cover", type=float, help="minimum required cover above pipe crown, m (default 0.75)")
    sp.add_argument("--max-cover", type=float, help="optional maximum allowed cover above pipe crown, m")
    sp.add_argument("--min-grade", type=float, help="optional minimum hydraulic grade, %% (e.g. 0.1)")
    sp.add_argument("--flow", choices=["either", "down", "up"], help="required slope direction when --min-grade is set (default either)")
    sp.add_argument("--width", type=float, help="trench bottom width, m (default 1.0)")
    sp.add_argument("--bedding", type=float, help="bedding depth below pipe invert, m (default 0.15)")
    sp.add_argument("--side-slope", help="trench side slope H:V (e.g. 0, 0.5:1, 1:1; default 0 = vertical)")
    sp.add_argument("--depth-zones", help="comma-separated depth bracket breaks, m (default 1.5,3.0)")
    sp.add_argument("--step", type=float, help="station sampling interval along pipe CL, m (default 0.5)")
    sp.add_argument("--layers", nargs="+", help="optional DXF/LandXML layer filter for pipes")
    sp.add_argument("--surface-name", help="surface name if ground file holds several")
    sp.add_argument("--no-fail-exit", action="store_true", help="exit 0 even when cover/grade checks fail")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("siteprep", help="CAD site-prep & controller DXF cleaner: explode, relayer, clip, elevate contours/spots, drape & QA")
    sp.set_defaults(fn=cmd_siteprep)
    sp.add_argument("input", nargs="?", help="input DXF (or DWG if AutoCAD Core Console is installed)")
    sp.add_argument("--config", help="optional JSON config (layer_map, drop_layers, boundary, etc.)")
    sp.add_argument("--boundary", help="optional closed boundary DXF to clip lines and points")
    sp.add_argument("--drop-layers", nargs="+", help="regex patterns of layers to exclude")
    sp.add_argument("--keep-layers", nargs="+", help="regex patterns of layers to keep")
    sp.add_argument("--map-layer", action="append", metavar="REGEX=TARGET", help="regex layer rename rule (repeatable)")
    sp.add_argument("--dedupe-tol", type=float, help="tolerance for removing duplicate lines, m (default 0.005; 0 disables)")
    sp.add_argument("--elevate-contours", action="store_true", help="assign Z to 0-Z contours from nearby CAD text labels")
    sp.add_argument("--contour-layers", nargs="+", help="regex patterns of layers eligible for --elevate-contours")
    sp.add_argument("--label-tol", type=float, help="max distance from text label to contour, m (default 2.0)")
    sp.add_argument("--spot-points", action="store_true", help="convert numeric CAD text labels into 3D POINTs + spots CSV")
    sp.add_argument("--spot-layers", nargs="+", help="regex patterns of text layers for --spot-points")
    sp.add_argument("--drape-ground", help="optional LandXML TIN / DXF mesh to drape lines onto")
    sp.add_argument("--drape-offset", type=float, help="vertical offset added when draping, m (e.g. -1.2 for cover)")
    sp.add_argument("--drape-surface-name", help="surface name if --drape-ground holds several")
    sp.add_argument("--join-tol", type=float, help="optional Smart Join endpoint snap tolerance, m")
    sp.add_argument("--weed-xy", type=float, help="optional horizontal polyline weeding tolerance, m")
    sp.add_argument("--weed-z", type=float, help="optional vertical grade-break tolerance for weeding, m")
    sp.add_argument("--break-crossings", action="store_true", help="split crossing breaklines at 2D intersections")
    sp.add_argument("--spike-dz", type=float, help="vertical jump threshold to flag elevation spikes, m (default 5.0)")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("fieldqa", help="TS setup/backsight/MTA residual, duplicate-point & .fxl feature-code QA -> 11x17 PDF, XLSX, JSON, optional DXF")
    sp.set_defaults(fn=cmd_fieldqa)
    sp.add_argument("inputs", nargs="+", help="1+ Trimble .jxl or survey CSV files")
    sp.add_argument("--control", help="optional control point CSV (P,N,E,Z[,D])")
    sp.add_argument("--fxl", help="optional Trimble .fxl feature library (or code,name,type,layer CSV)")
    sp.add_argument("--bs-tol-mm", type=float, default=5.0, help="backsight residual tolerance, mm (default 5.0)")
    sp.add_argument("--mta-tol-mm", type=float, default=5.0, help="mean-angle repeat spread tolerance, mm (default 5.0)")
    sp.add_argument("--dup-tol", type=float, default=0.02, help="2D near-duplicate search radius, m (default 0.02)")
    sp.add_argument("--build-dxf", action="store_true", help="also generate layered 3D linework DXF from coded shots")
    sp.add_argument("--no-fail-exit", action="store_true", help="exit 0 even when QA flags are found")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("audit-tbc", help="auto-detect & audit TBC HTML/PDF reports (Network Adj, Baselines, Loops, Earthwork, etc.) -> 11x17 QC PDF, XLSX, JSON")
    sp.set_defaults(fn=cmd_audit_tbc)
    sp.add_argument("reports", nargs="+", help="1+ TBC HTML or PDF reports")
    sp.add_argument("--ctrl-tol-mm", type=float, default=10.0, help="control coordinate delta warning threshold, mm (default 10)")
    sp.add_argument("--rms-tol-m", type=float, default=0.025, help="baseline RMS warning threshold, m (default 0.025)")
    sp.add_argument("--min-ratio", type=float, default=3.0, help="baseline minimum ratio threshold (default 3.0)")
    sp.add_argument("--cal-tol-mm", type=float, default=20.0, help="site calibration max residual tolerance, mm (default 20)")
    sp.add_argument("--no-fail-exit", action="store_true", help="exit 0 even when FAIL findings exist")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    sp = sub.add_parser("conformance", help="general point & 3D string as-built conformance report -> 11x17 PDF, XLSX, DXF callouts, JSON")
    sp.set_defaults(fn=cmd_conformance)
    sp.add_argument("asbuilt", help="as-built shots CSV or DXF/LandXML points/strings")
    sp.add_argument("design", help="design points CSV/DXF or 3D design strings DXF/LandXML")
    sp.add_argument("--mode", choices=["auto", "points", "string"], default="auto", help="comparison mode (default auto)")
    sp.add_argument("--match", choices=["proximity", "id-exact", "id-closest"], default="proximity", help="point match mode (default proximity)")
    sp.add_argument("--search-h", type=float, default=1.0, help="horizontal search radius, m (default 1.0)")
    sp.add_argument("--search-v", type=float, help="optional vertical search radius for point proximity matching, m")
    sp.add_argument("--tol-h", type=float, default=0.015, help="symmetric horizontal tolerance, m (default 0.015)")
    sp.add_argument("--tol-left", type=float, help="string left lateral tolerance, m (overrides --tol-h on left)")
    sp.add_argument("--tol-right", type=float, help="string right lateral tolerance, m (overrides --tol-h on right)")
    sp.add_argument("--tol-v", type=float, default=0.010, help="symmetric vertical tolerance, m (default 0.010)")
    sp.add_argument("--tol-up", type=float, help="asymmetric upper (+dZ) tolerance, m (e.g. 0.013)")
    sp.add_argument("--tol-down", type=float, help="asymmetric lower (-dZ) tolerance, m (e.g. 0.006)")
    sp.add_argument("--v-offset", type=float, default=0.0, help="vertical offset added to design string, m")
    sp.add_argument("--alignment", help="optional .rxl/LandXML/DXF alignment for Station/Offset in points mode")
    sp.add_argument("--design-layers", nargs="+", help="optional DXF/LandXML layer filter for design")
    sp.add_argument("--no-fail-exit", action="store_true", help="exit 0 even when out-of-tolerance points exist")
    sp.add_argument("--title")
    sp.add_argument("--out", required=True, help="output folder")
    sp.add_argument("--name", help="output file stem")

    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except mesh.PatchError as e:
        sys.exit(f"not written: {e}")


if __name__ == "__main__":
    main()
