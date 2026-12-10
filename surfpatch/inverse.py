"""Inverse: bearings and distances between points, and the line / curve table of DXF linework.

    surfpatch inverse POINTS.csv [--path 1,2,3,1 | --pairs 1-2,5-7 | --radial CP1] [--alignment CL.rxl] --out DIR
    surfpatch inverse LINES.dxf [--layer L...] --out DIR          (segment and curve table, like a plan of survey)

Points come from a CSV (PNEZD or a header row) or the POINT entities of a DXF. Legs:

* `path` (default: every point in file order): leg after leg; `closed` (or a path that ends on its first point)
  adds the closing leg and reports area and perimeter;
* `pairs`: only the pairs given;
* `radial`: from one point to every other (setting-out sheet from a control point).

Each leg: grid azimuth (DMS) and quadrant bearing, horizontal and slope distance, dZ, grade %, and the zenith
angle. With an alignment, every point also gets station and offset (+ right).

DXF linework: every straight segment (bearing, length, dZ, grade) and every arc (radius, delta, arc length,
chord bearing and length, tangent bearings in and out, turn direction), per line. Arcs are read from the DXF's
own bulges and ARC entities, so the numbers are exact, not chorded.

Distances are grid distances in the file's coordinates (no scale factor applied).
"""
from __future__ import annotations

import csv
import math
import os
import re

import numpy as np

from .linework import _layer_ok, _trimble_name, azimuth, fmt_az, fmt_quadrant


def inverse(a, b):
    """a, b = (n, e, z or None). Returns azimuth (deg), hd, sd, dz, grade %, zenith (deg) (None without z)."""
    dn, de = b[1] - a[1], b[2] - a[2]
    hd = math.hypot(dn, de)
    az = azimuth(a[1], a[2], b[1], b[2]) if hd > 0 else 0.0
    za, zb = a[3], b[3]
    if za is None or zb is None or not (np.isfinite(za) and np.isfinite(zb)):
        return {"az": az, "hd": hd, "sd": None, "dz": None, "grade": None, "zenith": None}
    dz = zb - za
    return {"az": az, "hd": hd, "sd": math.hypot(hd, dz), "dz": dz, "grade": 100 * dz / hd if hd > 0 else None,
            "zenith": math.degrees(math.atan2(hd, dz))}


def read_points(path, layers=None):
    """[(name, n, e, z, code)] from a CSV or a DXF's POINT entities."""
    ext = os.path.splitext(str(path))[1].lower()
    if ext == ".dxf":
        from .linework import read_points_dxf
        return [(n, nn, e, z, "") for n, nn, e, z in read_points_dxf(path, layers)]
    from .io import read_shots
    s = read_shots(path)
    out = []
    for name, p, code in zip(s.name, s.points, s.code):
        z = float(p[2]) if np.isfinite(p[2]) else None
        out.append((str(name), float(p[0]), float(p[1]), z, code))
    return out


def _names(spec):
    if spec is None:
        return None
    if isinstance(spec, (list, tuple)):
        return [str(s) for s in spec]
    return [s.strip() for s in str(spec).split(",") if s.strip()]


def legs(points, path=None, pairs=None, radial=None, closed=False):
    """[(from, to)] point tuples for the requested legs; raises on unknown names."""
    by = {}
    for p in points:
        by.setdefault(p[0], p)

    def get(n):
        if n not in by:
            raise ValueError(f"no point named {n!r}")
        return by[n]

    if pairs:
        out = []
        for pr in _names(pairs):
            m = re.match(r"^(.+?)\s*[-:>]\s*(.+)$", pr)
            if not m:
                raise ValueError(f"pair {pr!r}: write it as FROM-TO")
            out.append((get(m.group(1)), get(m.group(2))))
        return out, False
    if radial:
        a = get(str(radial))
        return [(a, p) for p in points if p[0] != a[0]], False
    seq = [get(n) for n in _names(path)] if path else list(points)
    is_closed = closed or (len(seq) > 2 and seq[0][0] == seq[-1][0])
    if closed and seq[0][0] != seq[-1][0]:
        seq = seq + [seq[0]]
    return list(zip(seq[:-1], seq[1:])), is_closed


def polygon_area(pts):
    e = np.array([p[2] for p in pts])
    n = np.array([p[1] for p in pts])
    return 0.5 * abs(float(np.dot(e, np.roll(n, -1)) - np.dot(n, np.roll(e, -1))))


# ---------------------------------------------------------------- DXF line / curve table


def read_geometry(path, layers=None):
    """[(name, layer, [element])] with element {"kind": "line"|"arc", "a": (n, e, z), "b": ..., arc: "center",
    "radius", "ccw"}, from LINE, LWPOLYLINE / 2D POLYLINE (with bulges), 3D POLYLINE and ARC."""
    from ezdxf import recover
    from ezdxf.math import bulge_to_arc
    doc, _ = recover.readfile(str(path))
    out, count = [], {}

    def el_from_bulge(a, b, bulge):
        if abs(bulge) < 1e-12:
            return {"kind": "line", "a": a, "b": b}
        c, _, _, r = bulge_to_arc((a[1], a[0]), (b[1], b[0]), bulge)
        return {"kind": "arc", "a": a, "b": b, "center": (c.y, c.x), "radius": float(r), "ccw": bulge > 0,
                "delta": math.degrees(4 * math.atan(abs(bulge)))}

    for ent in doc.modelspace():
        t = ent.dxftype()
        layer = ent.dxf.get("layer", "0")
        if t not in ("LINE", "LWPOLYLINE", "POLYLINE", "ARC") or not _layer_ok(layer, layers):
            continue
        els = []
        if t == "LINE":
            s, e = ent.dxf.start, ent.dxf.end
            els.append({"kind": "line", "a": (s.y, s.x, s.z), "b": (e.y, e.x, e.z)})
        elif t == "LWPOLYLINE":
            z = float(ent.dxf.get("elevation", 0.0))
            pts = list(ent.get_points("xyb"))
            if ent.closed and len(pts) > 2:
                pts = pts + [pts[0]]
            for (x1, y1, b1), (x2, y2, _) in zip(pts[:-1], pts[1:]):
                els.append(el_from_bulge((y1, x1, z), (y2, x2, z), b1))
        elif t == "POLYLINE":
            if ent.is_poly_face_mesh or ent.is_polygon_mesh:
                continue
            vs = [(v.dxf.location.y, v.dxf.location.x, v.dxf.location.z, v.dxf.get("bulge", 0.0))
                  for v in ent.vertices]
            if ent.is_closed and len(vs) > 2:
                vs = vs + [vs[0]]
            for v1, v2 in zip(vs[:-1], vs[1:]):
                els.append(el_from_bulge(v1[:3], v2[:3], 0.0 if ent.is_3d_polyline else v1[3]))
        elif t == "ARC":
            c, r = ent.dxf.center, float(ent.dxf.radius)
            a0, a1 = math.radians(ent.dxf.start_angle), math.radians(ent.dxf.end_angle)
            sweep = (a1 - a0) % (2 * math.pi)
            a = (c.y + r * math.sin(a0), c.x + r * math.cos(a0), c.z)
            b = (c.y + r * math.sin(a1), c.x + r * math.cos(a1), c.z)
            els.append({"kind": "arc", "a": a, "b": b, "center": (c.y, c.x), "radius": r, "ccw": True,
                        "delta": math.degrees(sweep)})
        if not els:
            continue
        name = _trimble_name(ent)
        if not name:
            count[layer] = count.get(layer, 0) + 1
            name = f"{layer}#{count[layer]}"
        out.append((name, layer, els))
    return out


def element_rows(name, els):
    rows = []
    for i, el in enumerate(els, 1):
        a, b = el["a"], el["b"]
        chord = math.hypot(b[0] - a[0], b[1] - a[1])
        caz = azimuth(a[0], a[1], b[0], b[1]) if chord > 0 else 0.0
        dz = b[2] - a[2]
        row = {"line": name, "n": i, "kind": el["kind"], "from": a, "to": b, "dz": dz}
        if el["kind"] == "line":
            row.update(az=caz, length=chord, grade=100 * dz / chord if chord > 0 else None)
        else:
            d = el["delta"]
            L = el["radius"] * math.radians(d)
            sgn = 1 if el["ccw"] else -1                   # ccw = turning left
            row.update(radius=el["radius"], delta=d, length=L, chord=chord, chord_az=caz,
                       az_in=(caz + sgn * d / 2) % 360, az_out=(caz - sgn * d / 2) % 360,
                       turn="left" if el["ccw"] else "right", center=el["center"],
                       grade=100 * dz / L if L > 0 else None)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- run


def load_config(path_or_dict):
    from .stocheck import load_config as _lc
    return _lc(path_or_dict)


def compute(cfg):
    cfg = load_config(cfg)
    src = cfg["input"] if os.path.isabs(cfg["input"]) else os.path.join(cfg["_base"], cfg["input"])
    layers = cfg.get("layers")
    res = {"cfg": cfg, "src": src, "legs": [], "points": [], "lines": [], "closed": False}
    is_dxf = src.lower().endswith(".dxf")
    pts = read_points(src, layers)
    if is_dxf and not cfg.get("points_only"):
        for name, layer, els in read_geometry(src, layers):
            res["lines"].append({"name": name, "layer": layer, "rows": element_rows(name, els)})
    if pts and (not is_dxf or cfg.get("path") or cfg.get("pairs") or cfg.get("radial") or not res["lines"]):
        lg, closed = legs(pts, cfg.get("path"), cfg.get("pairs"), cfg.get("radial"), bool(cfg.get("closed")))
        res["closed"] = closed
        for a, b in lg:
            res["legs"].append({"from": a, "to": b, **inverse(a, b)})
        if closed:
            ring = [l["from"] for l in res["legs"]]
            res["area"] = polygon_area(ring)
            res["perimeter"] = sum(l["hd"] for l in res["legs"])
    res["points"] = pts
    if cfg.get("alignment"):
        from .stocheck import load_centreline
        path, cl = load_centreline(cfg)
        aln = cl.alignment
        res["alignment"] = os.path.basename(path)
        for p in pts:
            s, o = aln.station_offset(p[1], p[2])
            res.setdefault("sta", {})[p[0]] = (float(s), float(o))
    return res


def fmt_rows(res, sec_dec=0):
    """Table rows (strings) for legs, then line/curve elements."""
    f = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"
    legs_ = [[l["from"][0], l["to"][0], fmt_az(l["az"], sec_dec), fmt_quadrant(l["az"], sec_dec), f(l["hd"]),
              f(l["sd"]), f(l["dz"]), f(l["grade"], 2), "-" if l["zenith"] is None else fmt_az(l["zenith"], sec_dec)]
             for l in res["legs"]]
    elems = []
    for ln in res["lines"]:
        for r in ln["rows"]:
            if r["kind"] == "line":
                elems.append([ln["name"], str(r["n"]), "line", fmt_az(r["az"], sec_dec), f(r["length"]), "", "", "",
                              "", f(r["dz"]), f(r["grade"], 2)])
            else:
                elems.append([ln["name"], str(r["n"]), f"arc {r['turn']}", fmt_az(r["chord_az"], sec_dec),
                              f(r["length"]), f(r["radius"]), fmt_az(r["delta"], sec_dec), f(r["chord"]),
                              f"{fmt_az(r['az_in'], sec_dec)} / {fmt_az(r['az_out'], sec_dec)}", f(r["dz"]),
                              f(r["grade"], 2)])
    return legs_, elems


def format_summary(res):
    out = []
    legs_, elems = fmt_rows(res)
    if legs_:
        out.append(f"{'From':>8} {'To':>8} {'Azimuth':>13} {'Bearing':>17} {'Horiz':>10} {'Slope':>10} "
                   f"{'dZ':>8} {'Grade%':>7}")
        for r in legs_:
            out.append(f"{r[0]:>8} {r[1]:>8} {r[2]:>13} {r[3]:>17} {r[4]:>10} {r[5]:>10} {r[6]:>8} {r[7]:>7}")
    if res.get("closed"):
        out.append(f"Closed figure: perimeter {res['perimeter']:.3f} m, area {res['area']:.3f} m2 "
                   f"({res['area'] / 10000:.4f} ha)")
    if elems:
        out.append(f"{'Line':>12} {'#':>3} {'Kind':>9} {'Az / chord az':>13} {'Length':>10} {'Radius':>9} "
                   f"{'Delta':>12} {'Chord':>9}")
        for r in elems:
            out.append(f"{r[0][:12]:>12} {r[1]:>3} {r[2]:>9} {r[3]:>13} {r[4]:>10} {r[5]:>9} {r[6]:>12} {r[7]:>9}")
    if res.get("sta"):
        from rxlkit.stations import fmt_sta
        out.append(f"Station / offset on {res['alignment']} (+ right):")
        for name, (s, o) in res["sta"].items():
            out.append(f"  {name:>10}  {fmt_sta(s, 3)}  {o:+.3f}")
    return "\n".join(out)


def run(config, out_dir, name=None):
    from .stocheck import _writable
    res = compute(config)
    cfg = res["cfg"]
    sd = int(cfg.get("seconds_decimals", 0))
    stem = name or cfg.get("name") or os.path.splitext(os.path.basename(res["src"]))[0] + " inverse"
    stem = re.sub(r'[<>:"/\\|?*]', "_", stem)
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    legs_, elems = fmt_rows(res, sd)
    if legs_:
        paths["legs"] = _writable(os.path.join(out_dir, stem + " legs.csv"))
        with open(paths["legs"], "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["From", "To", "Azimuth", "Bearing", "Horizontal (m)", "Slope (m)", "dZ (m)", "Grade %",
                        "Zenith"])
            w.writerows(legs_)
    if elems:
        paths["elements"] = _writable(os.path.join(out_dir, stem + " lines.csv"))
        with open(paths["elements"], "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Line", "#", "Kind", "Azimuth / chord azimuth", "Length (m)", "Radius (m)", "Delta",
                        "Chord (m)", "Tangent in / out", "dZ (m)", "Grade %"])
            w.writerows(elems)
    paths["pdf"] = _writable(os.path.join(out_dir, stem + ".pdf"))
    write_pdf(paths["pdf"], res, legs_, elems)
    from .volreport import _resolve_path, add_header_footer, load_site
    site, site_dir = load_site(cfg["_base"])
    logo = _resolve_path(cfg["logo"], cfg["_base"]) if "logo" in cfg else _resolve_path(site.get("logo"), site_dir)
    add_header_footer(paths["pdf"], logo_path=logo, project=cfg.get("project") or site.get("project", ""))
    return res, paths


# ---------------------------------------------------------------- PDF


def write_pdf(path, res, legs_, elems):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from .maputil import coord_grid, north_arrow, scale_bar
    from .rocksupport import _table
    from .stocheck import INK, NAVY, PAGE_H, PAGE_W, SLATE, _page_axes, _text
    from rxlkit.stations import fmt_sta
    cfg = res["cfg"]
    title = cfg.get("title") or f"Inverse: {os.path.basename(res['src'])}"
    leg_cols = [("From", 0.9, "left"), ("To", 0.9, "left"), ("Azimuth", 1.0, "right"), ("Bearing", 1.45, "right"),
                ("Horiz (m)", 0.85, "right"), ("Slope (m)", 0.85, "right"), ("dZ (m)", 0.7, "right"),
                ("Grade %", 0.65, "right"), ("Zenith", 0.95, "right")]
    el_cols = [("Line", 1.0, "left"), ("#", 0.3, "right"), ("Kind", 0.7, "left"), ("Azimuth / chord", 1.0, "right"),
               ("Length", 0.75, "right"), ("Radius", 0.7, "right"), ("Delta", 0.85, "right"),
               ("Chord", 0.7, "right"), ("Tangent in / out", 1.65, "right"), ("dZ", 0.55, "right"),
               ("Grade %", 0.6, "right")]
    pt_rows = []
    for p in res["points"]:
        r = [p[0], f"{p[1]:.3f}", f"{p[2]:.3f}", "-" if p[3] is None else f"{p[3]:.3f}", p[4] or ""]
        if res.get("sta"):
            s, o = res["sta"][p[0]]
            r += [fmt_sta(s, 3), f"{o:+.3f}"]
        pt_rows.append(r)
    pt_cols = [("Point", 0.9, "left"), ("Northing", 1.1, "right"), ("Easting", 1.1, "right"),
               ("Elev", 0.8, "right"), ("Code", 0.9, "left")]
    if res.get("sta"):
        pt_cols += [("Station", 0.95, "right"), ("Offset", 0.75, "right")]
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        ax0 = _page_axes(fig)
        _text(ax0, 0.5, 10.50, title, 13.0, NAVY, "bold")
        sub = "Grid azimuths and distances, no scale factor"
        if res.get("alignment"):
            sub += f"   |   stations on {res['alignment']}"
        _text(ax0, 0.5, 10.22, sub, 8.6, INK, "bold")
        ax0.plot([0.5, 16.5], [10.0, 10.0], color=NAVY, lw=1.4)
        ax = fig.add_axes([0.75 / PAGE_W, 0.95 / PAGE_H, 6.5 / PAGE_W, 8.85 / PAGE_H])
        xy = [np.array([[p[2], p[1]] for p in res["points"]])] if res["points"] else []
        for ln in res["lines"]:
            for r in ln["rows"]:
                xy.append(np.array([[r["from"][1], r["from"][0]], [r["to"][1], r["to"][0]]]))
        allp = np.vstack(xy) if xy else np.zeros((1, 2))
        lo, hi = allp.min(0), allp.max(0)
        c = (lo + hi) / 2
        half = max(float(max(hi - lo)) / 2 * 1.12, 2.0)
        ax.set_xlim(c[0] - half, c[0] + half)
        ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_aspect("equal")
        ax.set_anchor("N")
        for ln in res["lines"]:
            for r in ln["rows"]:
                a, b = r["from"], r["to"]
                if r["kind"] == "line":
                    ax.plot([a[1], b[1]], [a[0], b[0]], color=NAVY, lw=1.2)
                else:
                    cn, ce = r["center"]
                    t0 = math.atan2(a[0] - cn, a[1] - ce)
                    t1 = math.atan2(b[0] - cn, b[1] - ce)
                    sw = (t1 - t0) % (2 * math.pi) if r["turn"] == "left" else -((t0 - t1) % (2 * math.pi))
                    tt = t0 + np.linspace(0, sw, 64)
                    ax.plot(ce + r["radius"] * np.cos(tt), cn + r["radius"] * np.sin(tt), color="#7C3AED", lw=1.2)
                m = ((a[1] + b[1]) / 2, (a[0] + b[0]) / 2)
                ax.annotate(f"{ln['name']}.{r['n']}", m, fontsize=5.5, color=SLATE, xytext=(2, 2),
                            textcoords="offset points")
        for l in res["legs"]:
            a, b = l["from"], l["to"]
            ax.annotate("", (b[2], b[1]), (a[2], a[1]), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.9,
                                                                         shrinkA=3, shrinkB=3))
            ang = math.degrees(math.atan2(b[1] - a[1], b[2] - a[2]))
            ang = (ang + 90) % 180 - 90
            ax.text((a[2] + b[2]) / 2, (a[1] + b[1]) / 2, f"{fmt_az(l['az'])}\n{l['hd']:.3f}", fontsize=5.6,
                    color=NAVY, ha="center", va="center", rotation=ang, rotation_mode="anchor",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
        if res["points"]:
            P = np.array([[p[2], p[1]] for p in res["points"]])
            ax.plot(P[:, 0], P[:, 1], "o", ms=3.5, color="#C2410C")
            for p in res["points"]:
                ax.annotate(p[0], (p[2], p[1]), fontsize=6.5, color="#C2410C", xytext=(4, -8),
                            textcoords="offset points", weight="bold")
        coord_grid(ax)
        north_arrow(ax)
        scale_bar(ax, corner="lower right")
        # tables on the right, continued on extra pages
        blocks = []
        if legs_:
            blocks.append(("Legs", leg_cols, legs_))
        if res.get("closed"):
            blocks.append((f"Closed figure: perimeter {res['perimeter']:.3f} m, area {res['area']:.3f} m² "
                           f"({res['area'] / 10000:.4f} ha)", None, None))
        if elems:
            blocks.append(("Lines and curves (curve azimuth = chord azimuth)", el_cols, elems))
        if pt_rows:
            blocks.append(("Points", pt_cols, pt_rows))
        x0, top, bottom = 7.6, 9.75, 0.9
        y = top
        for head, cols, rows in blocks:
            i = 0
            while True:
                if cols is None:
                    _text(ax0, x0, y, head, 7.6, NAVY, "bold")
                    y -= 0.35
                    break
                room = int((y - 0.3 - 0.26 - bottom) / 0.205)
                if room < 3:
                    pdf.savefig(fig)
                    plt.close(fig)
                    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
                    ax0 = _page_axes(fig)
                    _text(ax0, 0.5, 10.50, title + " (cont.)", 13.0, NAVY, "bold")
                    ax0.plot([0.5, 16.5], [10.0, 10.0], color=NAVY, lw=1.4)
                    x0, y = 0.5, top
                    continue
                chunk = rows[i:i + room]
                _text(ax0, x0, y, head if i == 0 else head + " (cont.)", 7.6, NAVY, "bold")
                y = _table(ax0, cols, chunk, x0, y - 0.12) - 0.3
                i += len(chunk)
                if i >= len(rows):
                    break
        pdf.savefig(fig)
        plt.close(fig)
