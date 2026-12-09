"""Changes since the last scan: a cover page for a cfmap C-F sheet.

For every spot of the new scan (station x elevation on the unrolled wall, on a `cell` m grid) the C-F of the newest
earlier scan that covered that spot is compared with the new C-F there. Both are measured the same way (design
cross-section, square to the wall), so the difference is how far the scanned face moved:
    change = earlier C-F - new C-F   (+ = face moved toward the design = rock removed; distances + = C)
Spots no earlier scan covered are "new area". Changes within +-noise are "no measurable change". noise="auto" measures
it from the comparison itself: rock only gets removed, so the spots where the face reads further OUT are scan noise;
the band is 2 x their robust spread (1.4826 x median |change| of the negative side), at least MIN_NOISE.
(2026-12-05, 261205 vs 261204 East wall: the outward spots were lone points spread over the whole wall, none near a
dowel; spread 0.06 m where nothing was worked, so the band came out about 0.10 m.)

    res = compare(cfg, [new_scan], find_previous(new_scan, candidates))
    cover_page(res, cfg, cover_pdf); prepend(cover_pdf, tb_pdf)

Previous scans are found by the YYMMDD date the file name starts with (then file modified time for the same date);
which folder to look in is the caller's (job config), not this module's.
"""
import datetime as dt
import re
import textwrap
from pathlib import Path

import numpy as np

from . import cfmap

MIN_NOISE, PROUD = 0.05, 0.300
CLASSES = [  # code, legend text, colour
    (1, "ROCK REMOVED, MORE THAN {noise:.2f} m (MORE THAN THE SCAN NOISE)", "#0f766e"),
    (3, "NO MEASURABLE CHANGE (WITHIN +/-{noise:.2f} m = SCAN NOISE)", "#e5e7eb"),
    (4, "READS {noise:.2f} m+ CLOSER TO THE CHANNEL THAN BEFORE: SCAN NOISE (OR LOOSE ROCK ON THE FACE), "
        "NOT A REAL CHANGE", "#64748b"),
    (5, "NEW AREA: NOT SCANNED BEFORE", "#ffffff"),
]


def estimate_noise(changes, floor=MIN_NOISE):
    """(band, sigma) from changes (earlier - new, + = removed): sigma from the outward (negative) side, which only
    noise can produce; band = 2 sigma rounded up to 0.01 m, at least floor. (floor, nan) with < 30 outward values."""
    c = np.asarray(changes, float)
    neg = -c[c < 0]
    if len(neg) < 30:
        return floor, float("nan")
    sigma = 1.4826 * float(np.median(neg))
    return max(floor, float(np.ceil(200 * sigma) / 100)), sigma
NAVY, DARK, MUTED = "#1f3b5a", "#1a1f26", "#5f6b7a"


# ---------------------------------------------------------------- which scans

def scan_date(path):
    """YYMMDD at the start of the file name, or None."""
    m = re.match(r"(\d{6})", Path(path).name)
    return m.group(1) if m else None


def _key(p):
    p = Path(p)
    return scan_date(p), p.stat().st_mtime


def find_previous(scan, candidates, exclude=()):
    """Candidate scan files older than `scan` (file-name date, then modified time), newest first."""
    scan = Path(scan)
    k0 = _key(scan)
    out = [Path(p) for p in candidates
           if Path(p).resolve() != scan.resolve() and scan_date(p) and Path(p).name not in exclude
           and _key(p) < k0]
    return sorted(out, key=_key, reverse=True)


def nice_date(d):
    try:
        return dt.datetime.strptime(d, "%y%m%d").strftime("%d %b %Y").lstrip("0").upper()
    except (TypeError, ValueError):
        return d or ""


# ---------------------------------------------------------------- compare

def _wall_points(design, cfg, P, srange=None):
    """(station, side, z, section distance, ok) for points on the design walls (same filters as cfmap.run)."""
    s, o = design.al.station_offset(P[:, 1], P[:, 0])
    lo, hi = design.cor.extent
    side = np.where(o < 0, "L", "R")
    ok = (s > lo) & (s < hi) & np.isin(side, list(design.walls))
    if srange is not None:
        ok &= (s >= srange[0]) & (s <= srange[1])
    idx = np.flatnonzero(ok)
    toe = np.array([design.wall_line(s[i], side[i])[1] for i in idx])
    ok[idx[P[idx, 2] < toe + cfg["toe_margin"]]] = False
    if cfg.get("above_top_margin") is not None:
        idx = np.flatnonzero(ok)
        top = np.array([design.wall_line(s[i], side[i])[3] for i in idx])
        ok[idx[P[idx, 2] > top + float(cfg["above_top_margin"])]] = False
    d = np.full(len(P), np.nan)
    d[ok] = design.section_distance(s[ok], o[ok], P[ok, 2])
    ok &= np.abs(np.nan_to_num(d, nan=1e9)) <= cfg["max_dist"]
    return s, side, P[:, 2], d, ok


def _proud_grid(X, side, cfg, explicit_proud=None):
    """Per-cell cut threshold (m, + = inside design line) for 'red': explicit_proud if given, else zone['proud']
    inside matching cfg['zones'] and cfg['proud'] (default PROUD) outside."""
    base = float(cfg.get("proud", PROUD)) if explicit_proud is None else float(explicit_proud)
    arr = np.full(X.shape, base, float)
    if explicit_proud is None:
        for z in cfmap.zones_for_side(cfg, side):
            if z.get("proud") is not None:
                arr[(X >= z["start"] - 1e-9) & (X <= z["end"] + 1e-9)] = float(z["proud"])
    return arr


def _single_zone(walls, cfg):
    """Return the zone dict if every inside grid cell across all walls lies in that single zone, else None."""
    if not cfg.get("zones"):
        return None
    hit = None
    for sd, w in walls.items():
        xs = w["X"][w["inside"]]
        if not len(xs):
            continue
        z0 = cfmap.zone_for(cfg, float(xs.min()), sd)
        z1 = cfmap.zone_for(cfg, float(xs.max()), sd)
        if z0 is None or z0 is not z1:
            return None
        if hit is not None and hit is not z0:
            return None
        hit = z0
    return hit


def compare(cfg, new_scans, previous, cell=0.25, noise="auto", proud=None, design=None, quiet=False):
    """Compare the new scan(s) with the earlier scans `previous` (newest first). noise = no-change band (m), or
    "auto" (estimate_noise over every compared spot). proud = cut threshold (m) for 'red', or None to use cfg/zones.
    Returns a dict per wall side."""
    from matplotlib.tri import LinearTriInterpolator
    cfg = cfmap.load_config(cfg)
    design = design or cfmap.Design(cfg)
    _, P = cfmap.read_scan(new_scans, design)
    s, side, z, d, ok = _wall_points(design, cfg, P)
    walls = {}
    for sd in ("L", "R"):
        k = ok & (side == sd)
        if k.sum() < 3:
            continue
        tri = cfmap.scan_mesh(s[k], z[k], cfg["max_edge"])
        X, Y = np.meshgrid(np.arange(s[k].min(), s[k].max() + cell, cell), np.arange(z[k].min(), z[k].max() + cell, cell))
        vn = LinearTriInterpolator(tri, d[k])(X, Y)
        inside = ~np.ma.getmaskarray(vn)
        walls[sd] = {"wall": cfg["wall_names"].get(sd, sd), "X": X, "Y": Y, "inside": inside,
                     "new": np.ma.filled(vn, np.nan), "prev": np.full(X.shape, np.nan),
                     "pdate": np.full(X.shape, -1), "s": s[k], "z": z[k], "tri": tri, "n": int(k.sum())}
    if not walls:
        raise ValueError("no wall has 3 or more usable scan points")
    lo = min(w["s"].min() for w in walls.values()) - cfg["max_edge"]
    hi = max(w["s"].max() for w in walls.values()) + cfg["max_edge"]
    used = []                                         # (date, path) of earlier scans that cover a spot
    for path in previous:
        todo = [sd for sd, w in walls.items() if (w["inside"] & np.isnan(w["prev"])).any()]
        if not todo:
            break
        try:
            _, Q = cfmap.read_scan([path], design)
        except Exception as e:                        # unreadable file: say so, carry on
            if not quiet:
                print(f"  skipped {Path(path).name}: {e}")
            continue
        if not len(Q):
            continue
        qs, qside, qz, qd, qok = _wall_points(design, cfg, Q, (lo, hi))
        hit = False
        for sd in todo:
            w, kk = walls[sd], qok & (qside == sd)
            if kk.sum() < 3:
                continue
            need = w["inside"] & np.isnan(w["prev"])
            v = np.ma.filled(LinearTriInterpolator(cfmap.scan_mesh(qs[kk], qz[kk], cfg["max_edge"]), qd[kk])(
                w["X"][need], w["Y"][need]), np.nan)
            got = ~np.isnan(v)
            if got.any():
                ii = np.flatnonzero(need.ravel())[got]
                w["prev"].ravel()[ii] = v[got]
                w["pdate"].ravel()[ii] = len(used)
                hit = True
        if hit:
            used.append((scan_date(path), Path(path)))
    a = cell * cell
    sigma = float("nan")
    if noise == "auto":
        allch = np.concatenate([(w["prev"] - w["new"])[w["inside"] & ~np.isnan(w["prev"])] for w in walls.values()])
        noise, sigma = estimate_noise(allch)
    all_proud = []
    for sd, w in walls.items():
        ins, cmp_ = w["inside"], w["inside"] & ~np.isnan(w["prev"])
        p_arr = _proud_grid(w["X"], sd, cfg, proud)
        w["proud"] = p_arr
        if ins.any():
            all_proud.append(p_arr[ins])
        ch = w["prev"] - w["new"]
        code = np.zeros(w["X"].shape, int)
        code[ins & ~cmp_] = 5
        code[cmp_ & (ch > noise)] = 1
        code[cmp_ & (np.abs(ch) <= noise)] = 3
        code[cmp_ & (ch < -noise)] = 4
        w.update(code=code, change=np.where(cmp_, ch, np.nan), compared=cmp_)
        st = {"area": ins.sum() * a, "compared": cmp_.sum() * a, "new_area": (code == 5).sum() * a}
        for c in (1, 3, 4):
            st[f"c{c}"] = (code == c).sum() * a
        cv = ch[cmp_]
        st["median"] = float(np.median(cv)) if len(cv) else np.nan
        st["max_removed"] = float(cv.max()) if len(cv) else np.nan
        st["max_out"] = float(-cv.min()) if len(cv) else np.nan
        rb = code == 1
        st["where_removed"] = ((*np.percentile(w["X"][rb], [10, 90]), *np.percentile(w["Y"][rb], [10, 90]))
                               if rb.sum() >= 4 else None)
        pb, pn = cmp_ & (w["prev"] > p_arr), cmp_ & (w["new"] > p_arr)
        st["proud_before"], st["proud_now"] = pb.sum() * a, pn.sum() * a
        out_ = pb & ~pn & (ch > noise)                # came out of the red AND the rock really moved
        k = pb & pn                                   # still red (as the C-F sheet shows it)
        st["red_out"], st["red_still"], st["red_new"] = out_.sum() * a, k.sum() * a, (~pb & pn).sum() * a
        st["red_dip"] = (pb & ~pn & ~(ch > noise)).sum() * a   # just under the line now, within the noise
        st["red_still_median"] = float(np.median(ch[k])) if k.any() else np.nan
        st["where_red_still"] = ((*np.percentile(w["X"][k], [10, 90]), *np.percentile(w["Y"][k], [10, 90]))
                                 if k.sum() >= 4 else None)
        st["by_scan"] = []
        for j, (dte, p) in enumerate(used):
            m = cmp_ & (w["pdate"] == j)
            if m.any():
                st["by_scan"].append({"date": dte, "file": p.name, "area": m.sum() * a,
                                      "median": float(np.median(ch[m])), "removed": (m & rb).sum() * a})
        w["stats"] = st
    new_dates = sorted({scan_date(p) or "" for p in new_scans})
    # scans that only touch a sliver (< 0.5 m2) stay in the numbers but are not named on the cover
    named = [(d, p) for d, p in used
             if sum(b["area"] for w in walls.values() for b in w["stats"]["by_scan"] if b["file"] == p.name) >= 0.5]
    p_flat = np.concatenate(all_proud) if all_proud else np.array([float(cfg.get("proud", PROUD))])
    p_min, p_max = float(p_flat.min()), float(p_flat.max())
    proud_mixed = (p_max - p_min) > 1e-9
    proud_val = float(cfg.get("proud", PROUD)) if proud_mixed else p_min
    return {"walls": walls, "used": used, "named": named or used, "cell": cell, "noise": noise, "sigma": sigma,
            "proud": proud_val, "proud_mixed": proud_mixed, "proud_range": (p_min, p_max),
            "zone_single": _single_zone(walls, cfg),
            "scan": [Path(p).name for p in new_scans], "date": new_dates[-1] if new_dates else "",
            "design": design.rxl.name}


# ---------------------------------------------------------------- words

def _where(wr):
    if not wr:
        return ""
    sta = lambda v: cfmap.fmt_sta(round(v)).split(".")[0]
    return f"STA {sta(min(wr[:2]))} TO {sta(max(wr[:2]))}, EL {wr[2]:.0f}-{wr[3]:.0f}"


def headline(res):
    """One or two plain sentences for the top of the cover: did anything change, and what red is left."""
    ws = list(res["walls"].values())
    tot = lambda k: sum(w["stats"][k] for w in ws)
    if tot("compared") <= 0:
        return "FIRST SCAN OF THIS AREA: NO EARLIER SCAN TO COMPARE WITH."
    one = ws[0]["stats"] if len(ws) == 1 else None
    out = []
    if tot("c1") > 0.5:
        wr = f" ({_where(one['where_removed'])})" if one and one["where_removed"] else ""
        out.append(f"ROCK TAKEN OFF ON {tot('c1'):.0f} m2 SINCE THE LAST SCAN{wr}.")
    else:
        out.append(f"NO ROCK REMOVAL THE SCANS CAN MEASURE (NOTHING OVER THE {res['noise']:.2f} m SCAN NOISE) "
                   "SINCE THE LAST SCAN.")
    if tot("red_out") > 0.5:
        out.append(f"{tot('red_out'):.0f} m2 CAME OUT OF THE RED.")
    if tot("red_still") > 0.5:
        unchanged = one and abs(one["red_still_median"]) <= res["noise"]
        wr = f" ({_where(one['where_red_still'])})" if one and one["where_red_still"] else ""
        out.append(f"{tot('red_still'):.0f} m2 IS STILL RED{', UNCHANGED' if unchanged else ''}{wr}.")
    return " ".join(out)


def _red_desc(res):
    if res.get("proud_mixed"):
        lo, hi = res["proud_range"]
        return f"past the cut tolerance ({lo:.3f} m / {hi:.3f} m by zone)"
    if res["proud"] <= 1e-9:
        return "inside the design line (any cut > 0.000 m, 0 underbreak)"
    return f"more than {res['proud']:.3f} m inside the design line"


def _red_short(res):
    if res.get("proud_mixed"):
        return "BY ZONE TOL."
    if res["proud"] <= 1e-9:
        return "CUT > 0.000 m"
    return f"CUT > {res['proud']:.3f} m"


def _red_legend(res):
    if res.get("proud_mixed"):
        lo, hi = res["proud_range"]
        return f"CUT > {lo:.3f} / {hi:.3f} m BY ZONE"
    return _red_short(res)


def summary_lines(res):
    """Plain-language findings, per wall (facts only)."""
    out = []
    noise, proud = res["noise"], res["proud"]
    for w in res["walls"].values():
        st = w["stats"]
        pre = f"{w['wall']} WALL: " if len(res["walls"]) > 1 else ""
        if st["compared"] <= 0:
            out.append(pre + f"No earlier scan covers this area ({st['area']:.0f} m2): this is the first scan of it, "
                             "so there is nothing to compare.")
            continue
        pc = lambda v: f"{100 * v / st['compared']:.0f}%"
        out.append(pre + f"{st['compared']:.0f} m2 of this scan ({100 * st['compared'] / st['area']:.0f}% of it) was "
                         f"compared with earlier scans of the same spot; {st['new_area']:.0f} m2 had not been scanned before.")
        if st["c1"] > 0.5:
            wr = st["where_removed"]
            where = (f", mostly STA {cfmap.fmt_sta(wr[0])} to {cfmap.fmt_sta(wr[1])}, EL {wr[2]:.1f} to {wr[3]:.1f}"
                     if wr else "")
            out.append(f"Rock removed by more than the {noise:.2f} m scan noise on {st['c1']:.1f} m2 ({pc(st['c1'])} "
                       f"of the compared area), up to {st['max_removed']:.2f} m{where}.")
        else:
            out.append(f"No spot shows rock removed by more than the {noise:.2f} m scan noise "
                       f"(largest {max(st['max_removed'], 0):.2f} m).")
        out.append(f"{st['c3']:.0f} m2 ({pc(st['c3'])}) is within +/-{noise:.2f} m of the earlier scan: no change the "
                   f"scans can measure. Median change over the compared area: {st['median']:+.3f} m.")
        red = f"Red on the C-F map = rock still to cut, {_red_desc(res)}. "
        lim = "the limit" if res.get("proud_mixed") else f"{proud:.3f} m"
        if st["proud_before"] < 0.05 and st["proud_now"] < 0.05:
            red += "Nothing in the compared area was red in the earlier scans, and nothing there is red on this scan."
        elif st["proud_before"] < 0.05:
            red += (f"Nothing in the compared area was red in the earlier scans; {st['proud_now']:.1f} m2 of it reads "
                    f"red on this scan.")
        else:
            still = (f"{st['red_still']:.1f} m2 is still red (median change there {st['red_still_median']:+.3f} m)"
                     if st["red_still"] >= 0.05 else "none is still red")
            red += (f"Of the {st['proud_before']:.1f} m2 that was red in the earlier scans, {st['red_out']:.1f} m2 came "
                    f"out of the red (rock removed by more than the noise) and {still}. {st['red_dip']:.1f} m2 now "
                    f"reads just under {lim} and {st['red_new']:.1f} m2 just over it, both within the noise "
                    f"(not real change). Red on this scan: {st['proud_now']:.1f} m2.")
        out.append(red)
        if st["c4"] > 0.5:
            out.append(f"{st['c4']:.1f} m2 ({pc(st['c4'])}) reads more than {noise:.2f} m closer to the channel than "
                       f"before (up to {st['max_out']:.2f} m). Rock does not grow back, so this is scan noise (points "
                       f"land on different spots of rough rock each scan) or loose rock sitting on the face. Shown "
                       f"grey-blue on the change map; it is not red / not rock to cut.")
    return out


def noise_line(res):
    """How the no-change band was set, for the cover notes."""
    if res.get("sigma") == res.get("sigma"):          # not nan: measured
        return (f"SCAN NOISE MEASURED FROM THIS COMPARISON: ROCK ONLY GETS REMOVED, SO SPOTS THAT READ FURTHER OUT ARE "
                f"NOISE. THEIR SPREAD IS {res['sigma']:.3f} m; CHANGES WITHIN +/-{res['noise']:.2f} m (2 x SPREAD) "
                "ARE SHOWN AS NO CHANGE.")
    return f"CHANGES WITHIN +/-{res['noise']:.2f} m ARE SHOWN AS NO CHANGE (TOO FEW SPOTS TO MEASURE THE SCAN NOISE)."


# ---------------------------------------------------------------- cover page

def _band_rows(res, cfg):
    """[(label, colour, before m2, now m2)] per C-F band in the compared area, big cut first."""
    inner, colours = cfmap.resolve_bands(cfg, res.get("zone_single"))
    a = res["cell"] ** 2
    before, now = np.zeros(len(colours)), np.zeros(len(colours))
    for w in res["walls"].values():
        m = w["compared"]
        before += np.bincount(np.digitize(-w["prev"][m], inner), minlength=len(colours)) * a
        now += np.bincount(np.digitize(-w["new"][m], inner), minlength=len(colours)) * a
    rows = []
    b_lbl = lambda v: "0.000" if abs(v) < 1e-9 else cfmap.cf_label(v)
    for i, c in enumerate(colours):
        lab = (f"MORE THAN {b_lbl(inner[0])}" if i == 0 else
               f"MORE THAN {b_lbl(inner[-1])}" if i == len(inner) else
               f"{b_lbl(inner[i - 1])} TO {b_lbl(inner[i])}")
        rows.append((lab, cfmap.as_drawn(c), before[i], now[i]))
    return rows


def _draw_change_map(ax, w, res, cfg):
    from matplotlib.colors import ListedColormap
    X, Y, code = w["X"], w["Y"], w["code"]
    col = {code: c for code, _, c in CLASSES}
    cm = ListedColormap([col.get(k, "#ffffff") for k in range(1, 6)])         # colour by code 1..5
    ax.pcolormesh(X, Y, np.ma.masked_equal(code, 0), cmap=cm, vmin=0.5, vmax=5.5, shading="nearest", zorder=1,
                  rasterized=True)
    if (code == 5).any():
        ax.contourf(X, Y, (code == 5).astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=2)
    # where this scan's C-F sheet is red (cut > proud): solid red outline, so the red tile can be found on the map
    p_arr = w.get("proud", res["proud"])
    red_now = w["inside"] & (np.nan_to_num(w["new"], nan=-9.0) > p_arr)
    if red_now.any():
        ax.contour(X, Y, red_now.astype(float), levels=[0.5], colors="#d83f3f", linewidths=1.6, zorder=6)
    tri = w["tri"]
    for a, b in cfmap.outline_segments(tri):
        ax.plot([w["s"][a], w["s"][b]], [w["z"][a], w["z"][b]], color=cfmap.OUTLINE_C, lw=0.7, zorder=4)
    # earlier-scan areas: dashed boundary + date label
    for j, (dte, _) in enumerate(res["used"]):
        m = w["compared"] & (w["pdate"] == j)
        if m.sum() * res["cell"] ** 2 < 1.0:
            continue
        ax.contour(X, Y, m.astype(float), levels=[0.5], colors="#111827", linewidths=0.8, linestyles="--", zorder=5)
        jj = np.argmin(np.hypot(X[m] - np.median(X[m]), Y[m] - np.median(Y[m])))
        ax.text(X[m][jj], Y[m][jj], f"vs {dte}", fontsize=7, fontweight="bold", color="#111827", ha="center",
                va="center", zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#111827", lw=0.5, alpha=0.9))
    g = {**cfmap.DEFAULTS["grid"], **cfg.get("grid", {})}
    s0, s1 = w["s"].min() - 1.5, w["s"].max() + 1.5
    z0, z1 = w["z"].min() - 1.0, w["z"].max() + 1.0
    for st in np.arange(np.ceil(s0 / g["minor_sta"]) * g["minor_sta"], s1, g["minor_sta"]):
        major = abs(st / g["major_sta"] - round(st / g["major_sta"])) < 1e-6
        ax.axvline(st, color="0.35" if major else "0.75", lw=0.6 if major else 0.4, zorder=0)
        ax.text(st, z0 - 0.3, cfmap.fmt_sta(st), ha="center", va="top", fontsize=8 if major else 7,
                color=NAVY if major else MUTED)
    for el in np.arange(np.ceil(z0), z1, 2.0):
        ax.axhline(el, color="0.85", lw=0.4, zorder=0)
    ax.set_xlim(s0, s1)
    ax.set_ylim(z0, z1)
    if w["side"] == "R":
        ax.invert_xaxis()
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=7, colors=MUTED, length=0)
    ax.set_ylabel("ELEVATION", fontsize=7, color=MUTED)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"CHANGE MAP - {w['wall']} WALL (UNROLLED, LOOKING AT THE WALL FROM THE CHANNEL, VE 1.0)",
                 fontsize=9, fontweight="bold", color=NAVY, loc="left")


def cover_page(res, cfg, pdf_path, project=None, logo=None, drawing_no=""):
    """Write the 11x17 'changes since last scan' page to pdf_path. Returns pdf_path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
    cfg = cfmap.load_config(cfg)
    sheet = cfg.get("sheet", {})
    project = project or sheet.get("project", "")
    walls = list(res["walls"].values())
    for sd, w in res["walls"].items():
        w["side"] = sd
    fig = plt.figure(figsize=(17, 11))
    W = fig.add_axes([0, 0, 1, 1]); W.axis("off"); W.set_xlim(0, 1); W.set_ylim(0, 1)
    W.add_patch(Rectangle((0.015, 0.02), 0.97, 0.965, fill=False, ec=NAVY, lw=1.2))
    W.add_patch(Rectangle((0.015, 0.905), 0.97, 0.08, fc=NAVY, ec=NAVY))
    W.text(0.03, 0.962, project, fontsize=10, fontweight="bold", color="#d1e0f2")
    wn = " & ".join(w["wall"] for w in walls)
    W.text(0.03, 0.933, f"CHANGES SINCE THE LAST SCAN - {wn} WALL - SCAN {res['date']} ({nice_date(res['date'])})",
           fontsize=16, fontweight="bold", color="white")
    prev = ", ".join(d for d, _ in res.get("named", res["used"])) or "NONE"
    W.text(0.03, 0.914, f"SCAN: {', '.join(res['scan'])}   |   COMPARED WITH EARLIER SCANS: {prev}   |   "
                        f"DESIGN: {res['design']}", fontsize=8, color="#d9e4f1")
    logo_rect = (0.835, 0.915, 0.14, 0.06)            # figure fraction; logo goes in later (pymupdf)
    W.add_patch(Rectangle(logo_rect[:2], *logo_rect[2:], fc="white", ec="none"))

    # headline tiles (all walls together)
    tot = lambda k: sum(w["stats"][k] for w in walls)
    comp = tot("compared")
    pc = lambda v: f"{100 * v / comp:.0f}% OF COMPARED AREA" if comp else "-"
    red_short = _red_short(res)
    red_before = tot("proud_before")
    # red now over the whole scan, the number the C-F sheet's legend shows (proud_now is the compared area only)
    red_now = sum((w["inside"] & (np.nan_to_num(w["new"], nan=-9.0) > w.get("proud", res["proud"]))).sum()
                  for w in walls) * res["cell"] ** 2
    tiles = [
        (f"{tot('c1'):.1f} m2", f"ROCK REMOVED > {res['noise']:.2f} m", pc(tot("c1")), CLASSES[0][2], "white"),
        (f"{tot('c3'):.0f} m2", f"NO MEASURABLE CHANGE (+/-{res['noise']:.2f} m)", pc(tot("c3")), CLASSES[1][2], DARK),
        (f"{tot('red_out'):.1f} m2", f"CAME OUT OF THE RED ({red_short})",
         f"OF {red_before:.1f} m2 RED IN THE EARLIER SCANS", "#ffffff", DARK)
        if red_before >= 0.05 else
        ("NONE", "NOTHING RED IN EARLIER SCANS", f"(NO {red_short} IN THE COMPARED AREA)", "#ffffff", DARK),
        (f"{red_now:.1f} m2", f"RED NOW: STILL TO CUT ({red_short})",
         f"{tot('red_still'):.1f} m2 ALSO RED BEFORE + {max(red_now - tot('red_still'), 0):.1f} m2 NEW",
         "#d83f3f", "white")
        if red_now >= 0.05 else
        ("NONE", "NO RED ON THIS SCAN", f"NO {red_short}", "#dcfce7", DARK),
    ]
    hl = textwrap.wrap(headline(res), 90)
    for i, t in enumerate(hl[:2]):
        W.text(0.03, 0.872 - i * 0.024, t, fontsize=12.5, fontweight="bold", color=NAVY)
    ty0 = 0.865 - 0.024 * min(len(hl), 2) - 0.088
    x = 0.03
    for big_t, lab, sub, fc, tc in tiles:
        W.add_patch(FancyBboxPatch((x, ty0), 0.145, 0.083, boxstyle="round,pad=0.003,rounding_size=0.006",
                                   fc=fc, ec="#9aa5b1", lw=0.8))
        W.text(x + 0.01, ty0 + 0.052, big_t, fontsize=17, fontweight="bold", color=tc)
        W.text(x + 0.01, ty0 + 0.028, lab, fontsize=7.4, fontweight="bold", color=tc)
        W.text(x + 0.01, ty0 + 0.01, sub, fontsize=6.6, color=tc)
        x += 0.153

    # method notes (sized first so the change map and its legend stay clear of them on narrow/tall scans)
    notes = [
        f"CHANGE = EARLIER C-F MINUS THIS SCAN'S C-F AT THE SAME STATION AND ELEVATION, BOTH MEASURED SQUARE TO THE DESIGN "
        f"WALL BY DESIGN CROSS-SECTION, ON A {res['cell']:g} m GRID. + = FACE MOVED TOWARD THE DESIGN (ROCK REMOVED).",
        "AT EACH SPOT THE NEWEST EARLIER SCAN COVERING IT IS USED. SCAN DATE = YYMMDD AT THE START OF THE SCAN FILE NAME.",
        noise_line(res) + " SCAN POINTS ARE ABOUT 1 m APART AND TWO SCANS DO NOT HIT THE SAME SPOTS; A SINGLE BLOCK "
        "REMOVED BETWEEN SCAN POINTS MAY NOT SHOW.",
        "AREAS ARE UNROLLED WALL AREAS. THE C-F MAP SHEETS THAT FOLLOW ARE THIS SCAN ONLY (DISTANCES BY CLOUDCOMPARE).",
    ]
    note_lines = [(k == 0, f"{i}. {p}" if k == 0 else p) for i, t in enumerate(notes, 1)
                  for k, p in enumerate(textwrap.wrap(t, 205))]
    ny_top = 0.045 + 0.012 * len(note_lines)
    leg_min_y = ny_top + 0.115                        # room for "NOTES" heading + gap + 4-row legend

    # change map(s)
    n = len(walls)
    top, bot = ty0 - 0.02, max(0.185, leg_min_y + 0.02)
    h = (top - bot) / n
    low = top
    for i, w in enumerate(walls):
        ax = fig.add_axes([0.035, top - (i + 1) * h + 0.02, 0.585, h - 0.035])
        ax.set_anchor("N")                            # equal aspect: keep the map up under the tiles
        _draw_change_map(ax, w, res, cfg)
        ax.apply_aspect()
        low = min(low, ax.get_position().y0)
    handles = [Patch(fc=c, ec="0.5", lw=0.5, hatch="////" if code == 5 else None,
                     label=t.format(noise=res["noise"])) for code, t, c in CLASSES]
    handles += [plt.Line2D([], [], color="#d83f3f", lw=1.6, label=f"RED ON THIS SCAN'S C-F MAP ({_red_legend(res)})"),
                plt.Line2D([], [], color="#111827", ls="--", lw=0.8, label="AREA COMPARED WITH EARLIER SCAN YYMMDD"),
                plt.Line2D([], [], color=cfmap.OUTLINE_C, lw=0.8, label="OUTLINE OF THIS SCAN")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.03, max(low - 0.035, leg_min_y)), ncol=2, fontsize=7,
               frameon=False, handlelength=2.2, columnspacing=1.5)

    # right column: findings
    rx = 0.645
    W.text(rx, 0.87, "WHAT CHANGED", fontsize=10, fontweight="bold", color=NAVY)
    y = 0.85
    for line in summary_lines(res):
        parts = textwrap.wrap(line, 78)
        for k, p in enumerate(parts):
            W.text(rx + (0 if k == 0 else 0.008), y, ("- " if k == 0 else "") + p, fontsize=8, color=DARK, va="top")
            y -= 0.017
        y -= 0.006

    # before / now by C-F band
    rows = _band_rows(res, cfg)
    y_tab = min(y - 0.02, 0.55)
    bt = "C-F IN THE COMPARED AREA: EARLIER SCAN vs THIS SCAN (m2)"
    if res.get("proud_mixed"):
        bt += " (DEFAULT SCALE)"
    W.text(rx, y_tab, bt, fontsize=8.5 if res.get("proud_mixed") else 9, fontweight="bold", color=NAVY)
    bh = min(0.24, y_tab - 0.27)
    bx = fig.add_axes([rx + 0.115, y_tab - 0.012 - bh, 0.215, bh])
    yy = np.arange(len(rows))[::-1]
    bx.barh(yy + 0.2, [r[2] for r in rows], height=0.38, color="white", edgecolor=[r[1] for r in rows], lw=1.2,
            hatch="////", label="EARLIER SCAN")
    bx.barh(yy - 0.2, [r[3] for r in rows], height=0.38, color=[r[1] for r in rows], edgecolor="0.4", lw=0.4,
            label="THIS SCAN")
    mx = max(max(r[2], r[3]) for r in rows) or 1
    for yv, r in zip(yy, rows):
        bx.text(r[2] + mx * 0.02, yv + 0.2, f"{r[2]:.1f}", va="center", fontsize=6.5, color=MUTED)
        bx.text(r[3] + mx * 0.02, yv - 0.2, f"{r[3]:.1f}", va="center", fontsize=6.5, color=DARK, fontweight="bold")
    bx.set_yticks(yy, [r[0] for r in rows], fontsize=6.8)
    bx.set_xlim(0, mx * 1.22)
    bx.tick_params(axis="x", labelsize=6.5)
    from matplotlib.patches import Patch               # neutral swatches: the first row's colour is the red band
    bx.legend(handles=[Patch(fc="white", ec="0.35", hatch="////", label="EARLIER SCAN"),
                       Patch(fc="0.55", ec="0.35", label="THIS SCAN")], fontsize=6.5, loc="lower right", frameon=False)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)

    # earlier scans compared
    ty = y_tab - bh - 0.05
    W.text(rx, ty, "EARLIER SCANS COMPARED (NEWEST EARLIER SCAN AT EACH SPOT)", fontsize=9, fontweight="bold", color=NAVY)
    ty -= 0.02
    cols = [(rx, "SCAN"), (rx + 0.04, "WALL"), (rx + 0.078, "DAYS BEFORE"), (rx + 0.138, "COMPARED"),
            (rx + 0.19, "MEDIAN CHANGE"), (rx + 0.258, "REMOVED > %.2f m" % res["noise"])]
    for cx, t in cols:
        W.text(cx, ty, t, fontsize=7, fontweight="bold", color=NAVY)
    ty -= 0.016
    d_new = dt.datetime.strptime(res["date"], "%y%m%d") if re.fullmatch(r"\d{6}", res["date"] or "") else None
    rowsx = [(w["wall"], b) for w in walls for b in w["stats"]["by_scan"]]
    for wall, b in rowsx[:8]:
        days = (d_new - dt.datetime.strptime(b["date"], "%y%m%d")).days if d_new else ""
        vals = [b["date"], wall, f"{days}", f"{b['area']:.0f} m2", f"{b['median']:+.3f} m", f"{b['removed']:.1f} m2"]
        for (cx, _), v in zip(cols, vals):
            W.text(cx, ty, v, fontsize=7.2, color=DARK)
        ty -= 0.015
    if not rowsx:
        W.text(rx, ty, "NONE: NO EARLIER SCAN COVERS THIS AREA.", fontsize=7.5, color=DARK)

    # method notes (sized above)
    ny = ny_top
    W.text(0.03, ny + 0.014, "NOTES", fontsize=8, fontweight="bold", color=NAVY)
    for first, t in note_lines:
        W.text(0.03 if first else 0.04, ny, t, fontsize=6.8, color=DARK)
        ny -= 0.012
    W.text(0.97, 0.03, f"COVER: CHANGES SINCE LAST SCAN   |   {drawing_no}   |   {dt.date.today().isoformat()}",
           fontsize=7, color=MUTED, ha="right")
    fig.savefig(pdf_path)
    plt.close(fig)

    logo = logo or sheet.get("logo")
    if logo and Path(logo).exists():
        import pymupdf
        doc = pymupdf.open(pdf_path)
        pg = doc[0]
        Wp, Hp = pg.rect.width, pg.rect.height
        x0, y0, w_, h_ = logo_rect
        r = pymupdf.Rect(x0 * Wp, (1 - y0 - h_) * Hp, (x0 + w_) * Wp, (1 - y0) * Hp) + (6, 4, -6, -4)
        try:
            if str(logo).lower().endswith(".svg"):
                from .volreport import _open_logo_doc     # inlines CSS class colours (MuPDF ignores <style>)
                ld = _open_logo_doc(logo)
                pix = ld[0].get_pixmap(dpi=200, alpha=False)
                ld.close()
                pg.insert_image(r, stream=pix.tobytes("png"), keep_proportion=True)
            else:
                pg.insert_image(r, filename=str(logo), keep_proportion=True)
            tmp = Path(pdf_path).with_suffix(".logo_tmp.pdf")
            doc.save(tmp, deflate=True)
            doc.close()
            tmp.replace(pdf_path)
        except Exception as e:
            doc.close()
            print(f"  logo not added: {e}")
    return Path(pdf_path)


def prepend(cover_pdf, tb_pdf):
    """Put the cover page in front of the sheet PDF (in place; ' (with cover)' copy if the PDF is open)."""
    import pymupdf
    doc = pymupdf.open(cover_pdf)
    src = pymupdf.open(tb_pdf)
    doc.insert_pdf(src)
    src.close()
    tb_pdf = Path(tb_pdf)
    tmp = tb_pdf.with_suffix(".cover_tmp.pdf")
    doc.save(tmp, deflate=True)
    doc.close()
    try:
        tmp.replace(tb_pdf)
        return tb_pdf
    except PermissionError:
        alt = tb_pdf.with_stem(tb_pdf.stem + " (with cover)")
        tmp.replace(alt)
        print(f"Note: {tb_pdf.name} is open in another program; wrote {alt.name} instead.")
        return alt
