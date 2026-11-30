"""Check a design TIN against the cross-sections drawn on vector PDF sheets (CAD plots).

Why: a design surface built from drawings must match every drawn section over its full width. "Verified" means this
check passed, not that a few hand-picked points agree. Typical failure it catches: one side of the section left out
(the drawn line runs past the end of the surface), a bench skipped, a slope invented past the drawn line.

How:
  1. Each section panel is scaled from its own grid labels (offset row + elevation column), snapped to the grid
     lines. The two axes must agree (true 1:1 section) and, when `scale` is given, match it within 0.5 %.
     Nothing about the design (invert level, widths) is assumed.
  2. Only strokes in the configured style (e.g. the orange "minimum line of excavation") are used. They are chained
     outward from the lowest segment into one polyline. Gaps up to `max_gap` m are bridged and reported; anything
     not connected is reported as a stray.
  3. The design TIN is cut along the same section line (station from the config, alignment from an .rxl) and every
     drawn point's perpendicular distance to it is measured. Drawn points with no design under them are "uncovered".
  4. One PNG per section (drawn line, design, optional ground and other surfaces), all of them in one PDF, a JSON
     summary and the extracted polylines (reusable to build the surface).

PASS = every side of every section within `tolerance` and no uncovered drawn line. The CLI exits with code 2 on FAIL.

Config (JSON; relative paths are relative to the config file):
{
  "alignment": "corridor.rxl",            # rxlkit Corridor; station/offset frame of the sections
  "design": "design.xml",                 # LandXML TIN to check
  "compare": ["other.xml"],               # optional: other surfaces drawn on the plots and differenced
  "ground": "ground.laz",                 # optional: LAS/LAZ or LandXML, drawn on the plots
  "stroke": {"color": [1.0, 0.5, 0.0], "width": 1.68},   # style of the line to check (see `surfpatch seccheck --styles`)
  "scale": 400,                           # optional: drawing scale 1:N of the section panels
  "tolerance": 0.10,                      # m, perpendicular
  "max_gap": 3.0,                         # m, longest gap bridged when chaining the drawn line
  "offset_positive": "right",             # which side of the panel is + offset ("right" or "left")
  "sheets": [
    {"pdf": "sections-1.pdf", "page": 0,
     "panels": [{"name": "A", "station": 80.0, "clip": [0.45, 0.02, 0.80, 0.30]}]}   # clip = page fractions
  ]
}
"""
import collections
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_STROKE = {"color": [1.0, 0.5, 0.0], "width": 1.68, "color_tol": 0.02, "width_tol": 0.05}


# ---------------------------------------------------------------- PDF reading

def stroke_styles(pdf, page=0, top=30):
    """[(segment count, color, width)] of line strokes on a page, most common first (to pick the style)."""
    import pymupdf
    pg = pymupdf.open(pdf)[page]
    c = collections.Counter()
    for d in pg.get_drawings():
        if d.get("color") is None:
            continue
        key = (tuple(round(v, 3) for v in d["color"]), round(d.get("width") or 0, 2))
        c[key] += sum(1 for it in d["items"] if it[0] == "l")
    return [(n, list(k[0]), k[1]) for k, n in c.most_common(top)]


def _axis_fit(words, along, value_sign, lines):
    """Fit value = a * coord + b from label words; coord snapped to the nearest grid line within 4 pt."""
    coords, vals = [], []
    for w, v in zip(words, value_sign):
        c = 0.5 * (w[0] + w[2]) if along == "x" else 0.5 * (w[1] + w[3])
        if lines:
            near = min(lines, key=lambda L: abs(L - c))
            if abs(near - c) < 4:
                c = near
        coords.append(c)
        vals.append(v)
    coords, vals = np.array(coords), np.array(vals, float)
    a, b = np.polyfit(coords, vals, 1)
    return a, b, float(np.abs(a * coords + b - vals).max())


def _is_int(s):
    return s.lstrip("-").isdigit()


def _groups(items, key, tol):
    """Cluster items whose key values are within tol of the previous one (sorted)."""
    out = []
    for it in sorted(items, key=key):
        if out and key(it) - key(out[-1][-1]) <= tol:
            out[-1].append(it)
        else:
            out.append([it])
    return out or [[]]


def read_panel(page, clip, stroke, offset_positive="right"):
    """Drawn segments [((o1, z1), (o2, z2))] in metres + scale info for one section panel."""
    import pymupdf
    W, H = page.rect.width, page.rect.height
    x0, y0, x1, y1 = clip[0] * W, clip[1] * H, clip[2] * W, clip[3] * H
    inside = lambda p: x0 <= p.x <= x1 and y0 <= p.y <= y1  # noqa: E731
    st = {**DEFAULT_STROKE, **(stroke or {})}
    hl, vl, segs = [], [], []
    for d in page.get_drawings():
        col = d.get("color")
        match = (col is not None and all(abs(a - b) <= st["color_tol"] for a, b in zip(col, st["color"]))
                 and abs((d.get("width") or 0) - st["width"]) <= st["width_tol"])
        for it in d["items"]:
            if it[0] != "l" or not (inside(it[1]) and inside(it[2])):
                continue
            p, q = it[1], it[2]
            if abs(p.y - q.y) < 0.2 and abs(p.x - q.x) > 0.25 * (x1 - x0):
                hl.append(p.y)
            if abs(p.x - q.x) < 0.2 and abs(p.y - q.y) > 0.25 * (y1 - y0):
                vl.append(p.x)
            if match:
                segs.append((p.x, p.y, q.x, q.y))
    words = [w for w in page.get_text("words", clip=pymupdf.Rect(x0, y0, x1, y1)) if _is_int(w[4])]
    # offset labels: the row (same y) with the most integer labels
    row = sorted(max(_groups(words, lambda w: w[1], 2.0), key=len), key=lambda w: w[0])
    vals = [int(w[4]) for w in row]
    if any(v < 0 for v in vals):
        signed = vals
    else:
        if 0 not in vals:
            raise ValueError(f"panel {clip}: offset label row has no 0 and no signs: {vals}")
        z = vals.index(0)
        signed = [(-v if i < z else v) for i, v in enumerate(vals)]
    if offset_positive == "left":
        signed = [-v for v in signed]
    a, b, res_x = _axis_fit(row, "x", signed, vl)
    # elevation labels: the column (same x) with the most integer labels, excluding the offset row
    col = max(_groups([w for w in words if w not in row], lambda w: w[0], 3.0), key=len)
    c, d0, res_y = _axis_fit(col, "y", [int(w[4]) for w in col], hl)
    info = dict(pt_per_m_x=abs(1 / a), pt_per_m_y=abs(1 / c), res_off=res_x, res_el=res_y,
                n_off_labels=len(row), n_el_labels=len(col))
    out = [((a * px + b, c * py + d0), (a * qx + b, c * qy + d0)) for px, py, qx, qy in segs]
    return out, info


def chain(segs, tol=0.05, max_gap=3.0):
    """Chain drawn segments outward from the lowest near-horizontal segment (else the lowest vertex).

    Returns dict(line=[(o, z)...] left to right, strays=[segment...], bridges=[{...}]).
    """
    seen, uniq = set(), []
    for s in segs:  # drop zero-length and duplicate strokes (either direction)
        if math.dist(s[0], s[1]) <= 1e-4:
            continue
        k = tuple(sorted((round(s[0][0], 3), round(s[0][1], 3), round(s[1][0], 3), round(s[1][1], 3))[i:i + 2]
                         for i in (0, 2)))
        if k not in seen:
            seen.add(k)
            uniq.append(tuple(map(tuple, s)))
    segs = uniq
    if not segs:
        return dict(line=[], strays=[], bridges=[])
    # start in the longest connected run (so a stray tick below the line can't be the start), at its lowest flat segment
    parent = list(range(len(segs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, a in enumerate(segs):
        for j in range(i + 1, len(segs)):
            b = segs[j]
            if min(math.dist(p, q) for p in a for q in b) < tol:
                parent[root(i)] = root(j)
    runs = collections.defaultdict(list)
    for i, s in enumerate(segs):
        runs[root(i)].append(s)
    main = max(runs.values(), key=lambda r: sum(math.dist(*s) for s in r))
    flat = [s for s in main if abs(s[0][1] - s[1][1]) <= 0.05 * max(abs(s[0][0] - s[1][0]), 1e-9)]
    start = min(flat or main, key=lambda s: s[0][1] + s[1][1])
    used = {start}
    bridges = []

    def walk(cur, side):
        line = []
        while True:
            nxt = None
            for s in segs:
                if s in used:
                    continue
                for i in (0, 1):
                    if math.dist(s[i], cur) < tol:
                        nxt = (s, s[1 - i])
                        break
                if nxt:
                    break
            if nxt is None:
                cands = [(math.dist(s[i], cur), s, i) for s in segs if s not in used for i in (0, 1)
                         if side * (s[i][0] - cur[0]) > 0.05 and side * (s[1 - i][0] - s[i][0]) >= -0.05]
                if cands:
                    g, s, i = min(cands, key=lambda c: c[0])
                    if g <= max_gap:
                        bridges.append(dict(side="left" if side < 0 else "right", frm=[float(v) for v in cur],
                                            to=[float(v) for v in s[i]], gap=round(float(g), 3)))
                        used.add(s)
                        line += [s[i], s[1 - i]]
                        cur = s[1 - i]
                        continue
                return line
            used.add(nxt[0])
            line.append(nxt[1])
            cur = nxt[1]

    lo, hi = sorted(start, key=lambda p: p[0])
    left = walk(lo, -1)
    right = walk(hi, +1)
    line = left[::-1] + [lo, hi] + right
    strays = [[list(map(float, p)) for p in s] for s in segs if s not in used]
    return dict(line=_simplify(line), strays=strays, bridges=bridges)


def _simplify(line, tol=0.005):
    if len(line) < 3:
        return [tuple(map(float, p)) for p in line]
    out = [line[0]]
    for p, q in zip(line[1:-1], line[2:]):
        a = out[-1]
        ab, ap = np.subtract(q, a), np.subtract(p, a)
        if abs(ab[0] * ap[1] - ab[1] * ap[0]) / max(math.hypot(*ab), 1e-9) > tol:
            out.append(p)
    out.append(line[-1])
    return [tuple(map(float, p)) for p in out]


def read_sections(cfg, base=Path(".")):
    """Extract every configured panel -> list of section dicts (name, station, line, info, bridges, strays)."""
    import pymupdf
    exp = 72.0 / (cfg["scale"] * 0.0254) if cfg.get("scale") else None
    out = []
    for sh in cfg["sheets"]:
        page = pymupdf.open(_path(sh["pdf"], base))[sh.get("page", 0)]
        for pn in sh["panels"]:
            segs, info = read_panel(page, pn["clip"], cfg.get("stroke"), cfg.get("offset_positive", "right"))
            ch = chain(segs, max_gap=cfg.get("max_gap", 3.0))
            problems = []
            if abs(info["pt_per_m_x"] / info["pt_per_m_y"] - 1) > 0.005:
                problems.append(f"axes disagree: {info['pt_per_m_x']:.3f} vs {info['pt_per_m_y']:.3f} pt/m "
                                "(not a 1:1 section, or labels misread)")
            if exp and abs(info["pt_per_m_x"] / exp - 1) > 0.005:
                problems.append(f"scale {info['pt_per_m_x']:.3f} pt/m, expected {exp:.3f} for 1:{cfg['scale']}")
            if max(info["res_off"], info["res_el"]) > 0.05:
                problems.append(f"grid label fit residual {max(info['res_off'], info['res_el']):.3f} m")
            if not ch["line"]:
                problems.append("no strokes in the configured style inside the panel")
            out.append(dict(name=pn["name"], station=float(pn["station"]), sheet=Path(sh["pdf"]).name, **ch,
                            info=info, problems=problems))
    return out


# ---------------------------------------------------------------- comparison

def _densify(line, step=0.1):
    P = np.asarray(line, float)
    pts = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(math.ceil(math.dist(a, b) / step)))
        t = np.linspace(0, 1, n + 1)[1:, None]
        pts.append(a + t * (b - a))
    return np.vstack(pts)


def _dist_to_polyline(P, L):
    best = np.full(len(P), np.inf)
    for A, B in zip(L[:-1], L[1:]):
        if not (np.isfinite(A).all() and np.isfinite(B).all()):
            continue
        AB = B - A
        t = np.clip(((P - A) @ AB) / max(AB @ AB, 1e-12), 0, 1)
        best = np.minimum(best, np.hypot(*(P - (A + t[:, None] * AB)).T))
    return best


def compare_section(sec, sample, alignment, tolerance, step=0.05):
    """Distances from the drawn line to the design cut on the same section line, per side (offset < 0 / > 0)."""
    P = _densify(sec["line"])
    o0, o1 = P[:, 0].min() - 2, P[:, 0].max() + 2
    # regular samples plus every drawn vertex offset (so drawn corners aren't cut by the sampling)
    offs = np.unique(np.r_[np.arange(o0, o1 + step / 2, step), np.asarray(sec["line"], float)[:, 0]])
    n, e = alignment.point(np.full_like(offs, sec["station"]), offs)
    z = sample(np.asarray(e, float), np.asarray(n, float))
    L = np.c_[offs, z]
    fin = np.isfinite(z)
    k = max(1, int(round(0.1 / step)))  # a drawn point within 0.1 m (horizontal) of design counts as covered
    near = np.convolve(fin.astype(float), np.ones(2 * k + 1), mode="same") > 0
    covered = np.interp(P[:, 0], offs, near.astype(float)) > 0.999
    d = _dist_to_polyline(P, L)
    zat = np.interp(P[:, 0], offs, np.where(np.isfinite(z), z, 0.0))
    res = dict(name=sec["name"], station=sec["station"], sides={})
    ok = True
    for side, sel in (("left", P[:, 0] < 0), ("right", P[:, 0] >= 0)):
        if not sel.any():
            continue
        c = sel & covered
        unc = sel & ~covered
        r = dict(points=int(sel.sum()), uncovered_points=int(unc.sum()),
                 uncovered_m=round(float(unc.sum() * 0.1), 1),
                 uncovered_range=[round(float(P[unc, 0].min()), 2), round(float(P[unc, 0].max()), 2)] if unc.any() else None)
        if c.any():
            i = int(np.argmax(np.where(c, d, -1)))
            r.update(max=round(float(d[c].max()), 3), p90=round(float(np.percentile(d[c], 90)), 3),
                     worst_at=[round(float(P[i, 0]), 2), round(float(P[i, 1]), 2)],
                     worst_is="design above drawn line" if zat[i] > P[i, 1] else "design below drawn line")
        r["pass"] = bool(c.any() and r.get("max", np.inf) <= tolerance and not unc.any())
        ok &= r["pass"]
        res["sides"][side] = r
    dz = np.isfinite(z)
    res["design_range"] = [round(float(offs[dz].min()), 2), round(float(offs[dz].max()), 2)] if dz.any() else None
    res["drawn_range"] = [round(float(P[:, 0].min()), 2), round(float(P[:, 0].max()), 2)]
    res["pass"] = bool(ok and not sec["problems"])
    return res, (offs, z)


# ---------------------------------------------------------------- run

def _path(p, base):
    p = Path(p)
    return p if p.is_absolute() else base / p


def _sampler(path):
    from rxlkit.landxml import read_surface
    from .compare import Sampler
    s = read_surface(path)
    return Sampler(s.points, s.faces)


def _ground_profile(ground, sec, alignment, cache):
    """(offsets, z) of the ground along a section, from LAS/LAZ (median per 0.5 m) or a LandXML TIN."""
    gp = Path(ground)
    lo = math.floor((min(p[0] for p in sec["line"]) - 15) * 2) / 2   # whole 0.5 m bins
    offs = np.arange(lo, max(p[0] for p in sec["line"]) + 15, 0.5)
    if gp.suffix.lower() in (".las", ".laz"):
        if "laz" not in cache:
            from .io import clip_las
            n, e = alignment.point(np.array(cache["stations"]), np.zeros(len(cache["stations"])))
            pad = 80.0
            x, y, z, _ = clip_las(gp, (min(e) - pad, min(n) - pad, max(e) + pad, max(n) + pad), allow_download=False)
            s, o = alignment.station_offset(y, x)
            cache["laz"] = (np.asarray(s), np.asarray(o), np.asarray(z))
        s, o, z = cache["laz"]
        m = np.abs(s - sec["station"]) < 0.4
        b = np.round(o[m] * 2).astype(int)
        zm = z[m]
        zz = np.array([np.median(zm[b == g]) if (b == g).any() else np.nan for g in np.round(offs * 2).astype(int)])
        return offs, zz
    if "xml" not in cache:
        cache["xml"] = _sampler(gp)
    n, e = alignment.point(np.full_like(offs, sec["station"]), offs)
    return offs, cache["xml"](np.asarray(e, float), np.asarray(n, float))


def run(cfg, out_dir, alignment=None, base=Path("."), plots=True):
    """Run the check. Returns the summary dict (also written to out_dir/seccheck.json)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if alignment is None:
        from rxlkit.roadxml import Corridor
        alignment = Corridor.load(_path(cfg["alignment"], base)).alignment
    tol = float(cfg.get("tolerance", 0.10))
    sample = _sampler(_path(cfg["design"], base))
    others = [(Path(p).stem, _sampler(_path(p, base))) for p in cfg.get("compare", [])]
    secs = read_sections(cfg, base)
    (out / "sections_drawn.json").write_text(json.dumps(secs, indent=1))
    results, figs = [], []
    cache = {"stations": [s["station"] for s in secs]}
    for sec in secs:
        if not sec["line"]:
            results.append({"name": sec["name"], "station": sec["station"], "pass": False, "sides": {},
                            "problems": sec["problems"]})
            continue
        r, (offs, z) = compare_section(sec, sample, alignment, tol)
        r["problems"] = sec["problems"]
        r["bridges"] = sec["bridges"]
        r["strays"] = len(sec["strays"])
        r["scale"] = {k: round(v, 4) for k, v in sec["info"].items()}
        for name, smp in others:
            n, e = alignment.point(np.full_like(offs, sec["station"]), offs)
            zo = smp(np.asarray(e, float), np.asarray(n, float))
            both = np.isfinite(zo) & np.isfinite(z)
            r.setdefault("compare", {})[name] = (dict(median=round(float(np.median(zo[both] - z[both])), 3),
                                                      max_abs=round(float(np.abs(zo[both] - z[both]).max()), 3))
                                                 if both.any() else None)
        results.append(r)
        if plots:
            figs.append(_plot(sec, r, offs, z, others, alignment, cfg, base, cache, out))
    if plots and figs:
        from matplotlib.backends.backend_pdf import PdfPages
        import matplotlib.pyplot as plt
        with PdfPages(out / "seccheck.pdf") as pdf:
            for f in figs:
                pdf.savefig(f)
                plt.close(f)
    summary = dict(design=str(cfg["design"]), tolerance=tol, sections=results,
                   passed=all(r.get("pass", False) for r in results))
    (out / "seccheck.json").write_text(json.dumps(summary, indent=1))
    return summary


def _plot(sec, r, offs, z, others, alignment, cfg, base, cache, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 5.5))
    if cfg.get("ground"):
        go, gz = _ground_profile(_path(cfg["ground"], base), sec, alignment, cache)
        ax.plot(go, gz, color="#8c6d31", lw=1, label="ground")
    L = np.asarray(sec["line"])
    ax.plot(L[:, 0], L[:, 1], color="#ff8000", lw=3.2, solid_capstyle="round", label="drawn line (PDF)")
    for s in sec["strays"]:
        S = np.asarray(s)
        ax.plot(S[:, 0], S[:, 1], color="#ff8000", lw=1, ls=":")
    for b in sec["bridges"]:
        ax.plot([b["frm"][0], b["to"][0]], [b["frm"][1], b["to"][1]], color="red", lw=1.5, ls="--")
    ax.plot(offs, z, color="#1f4e9c", lw=1.2, label="design TIN")
    colors = ["#d62728", "#2ca02c", "#9467bd", "#17becf"]
    for (name, smp), c in zip(others, colors):
        n, e = alignment.point(np.full_like(offs, sec["station"]), offs)
        ax.plot(offs, smp(np.asarray(e, float), np.asarray(n, float)), color=c, lw=0.9, label=name)
    ax.set_aspect("equal")
    ax.grid(color="0.9")
    lo = np.nanmin(L[:, 1]) - 3
    ax.set_ylim(lo, max(np.nanmax(L[:, 1]), np.nanmax(np.where(np.isfinite(z), z, lo))) + 3)
    ax.set_xlim(min(L[:, 0].min(), np.nanmin(np.where(np.isfinite(z), offs, np.inf))) - 3,
                max(L[:, 0].max(), np.nanmax(np.where(np.isfinite(z), offs, -np.inf))) + 3)
    side_txt = "   ".join(f"{k}: {'PASS' if v['pass'] else 'FAIL'} max {v.get('max', '-')} m"
                           + (f", {v['uncovered_m']} m not covered" if v["uncovered_points"] else "")
                           for k, v in r["sides"].items())
    ax.set_title(f"{sec['name']}  sta {sec['station']:.2f}  ({sec['sheet']})   {side_txt}", fontsize=9,
                 color="black" if r["pass"] else "#b00000")
    ax.set_xlabel("offset (m)")
    ax.set_ylabel("elevation (m)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in sec["name"])
    fig.savefig(out / f"section_{safe}.png", dpi=110)
    return fig


def format_summary(summary):
    lines = [f"design: {summary['design']}   tolerance {summary['tolerance']} m"]
    for r in summary["sections"]:
        parts = []
        for k, v in r.get("sides", {}).items():
            t = f"{k} {'ok ' if v['pass'] else 'FAIL'} max {v.get('max', '-')}"
            if v["uncovered_points"]:
                t += f" UNCOVERED {v['uncovered_m']} m at {v['uncovered_range']}"
            parts.append(t)
        extra = ""
        if r.get("bridges"):
            extra += f"  bridged {len(r['bridges'])} gap(s) " + ", ".join(f"{b['gap']} m" for b in r["bridges"])
        if r.get("problems"):
            extra += "  PROBLEMS: " + "; ".join(r["problems"])
        lines.append(f"  {'PASS' if r.get('pass') else 'FAIL'}  {r['name']:>6} sta {r['station']:9.2f}  " + " | ".join(parts) + extra)
    lines.append("RESULT: " + ("PASS - every section within tolerance over its full drawn width"
                               if summary["passed"] else
                               "FAIL - do not call this surface verified; fix the design or explain each failure"))
    return "\n".join(lines)
