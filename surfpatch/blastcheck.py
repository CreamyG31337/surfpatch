"""Drill-hole check of a blast plan or a surveyed pre-shear / blast layout against an .rxl cut (channel, trench,
road cut): clearance to the design wall at the collar, at grade and at the toe, sub-drill below grade, spacing
along each wall line, and data flags. Writes an 11x17 PDF, an Excel workbook and a 3D DXF of the holes for TBC.

Geometry, all from the .rxl (no wall TINs needed):
- Each hole runs from its collar for `depth` along the hole at `dip` (degrees from horizontal; 90 = vertical).
  Its plan direction is the `azimuth` column when there is one; otherwise square to the alignment, leaning toward
  the centreline ("in", the usual lean for a battered wall line), or away from it when the hole carries the
  `lean_out_flag` token (e.g. "INV").
- The design cross-section at a station is the .rxl template: the centreline profile elevation plus each side's
  breakpoints. Segments steeper than 1:1 are the wall; the flatter ones out to the first wall segment are the floor
  (grade). Past the last floor breakpoint, grade is held level.
- Wall clearance = distance from a point on the hole to the wall, in the cross-section at the point's own station,
  square to the wall face: + inside the design (rock left in / underbreak), - outside it (overbreak). The lowest wall
  segment is extended down and the highest up, so points below grade or above the top still get a clearance.
- Grade point = where the hole passes design grade. Sub-drill = grade at the toe - toe elevation (+ below grade).

Config (JSON; relative paths resolve against the config file's folder, `${VAR}` is expanded):

    {
      "name": "BLAST 12 hole check",                   # output file stem
      "title": "Blast 12 - Drill Hole Check",
      "subtitle": "Plan rev 2, collars as designed",
      "alignment": "design/CHANNEL.rxl",
      "alignment_label": "CHANNEL CL",
      "csv": ["holes/B12.csv"],                        # one or more, wildcards allowed; a header row is skipped
      "columns": ["P", "N", "E", "Z", "code"],         # any of P N E Z depth dip azimuth code skip
      "code_fields": ["depth", "dip"],                 # numbers in the code column fill these, in order;
                                                      #   words in it are flags (see lean_out_flag)
      "lean_out_flag": "INV",
      "dip_default": 90.0, "depth_default": null,
      "subdrill": {"max": 0.300},                      # m below grade; "min" too if wanted
      "roles": [                                       # first match wins; a role with no selector catches all
        {"name": "Pre-shear", "ids": ["SH*"],          # selectors: ids (wildcards), wall_band (m, |clearance at
         "wall_tolerance": {"inside": 0.300, "outside": 0.300},   #  collar|), dip_below (deg)
         "wall_check_at": ["collar", "grade"],         # collar, grade, toe, hole (whole length collar to grade)
         "spacing": {"max": 0.750}},                   # collar to collar along the line, by station, per side
        {"name": "Buffer", "dip_below": 89.0, "wall_tolerance": {"inside": null, "outside": 0.0},
         "wall_check_at": ["hole"]},
        {"name": "Production", "wall_tolerance": {"inside": null, "outside": 0.0}, "wall_check_at": ["toe"]}
      ],
      "bad_z": 2.0,                                    # collar this far from its neighbours' median -> flagged
      "dip_min": 45.0,                                 # dips below this are flagged and evaluated vertical
      "offset_sides": ["West", "East"],                # names for the left / right of the alignment
      "notes": ["Spec ...: pre-shear holes +/-300 mm square to the design slope."],
      "signature": {"checked_by": "ABC", "date": "today"},   # false: no review box
      "logo": null, "project": "...", "plan_rotate": "auto"
    }

A hole with a data flag (bad collar elevation, odd dip, no depth, duplicate id, off the alignment) is CHECK, not
PASS or FAIL: it is listed with the reason, and kept out of spacing. Tolerances left out (or null) are not checked.
"""
import csv
import fnmatch
import math
import os

import numpy as np

from rxlkit.roadxml import Corridor
from rxlkit.stations import fmt_sta

from . import maputil
from .stocheck import (BORDER, EXCL_C, FAIL_BG, FAIL_FG, HIGH_C, INK, LIGHT_BG, NAVY, OK_C, PAGE_H, PAGE_W,
                       PASS_BG, PASS_FG, RULE, SLATE, _csv_paths, _nice, _notes_and_signature, _page_axes, _text,
                       _writable, load_config, mm, plan_rotation, sgn)
from .volreport import _resolve_path, add_header_footer, load_site

CHECK_C, CHECK_BG, CHECK_FG = "#D97706", "#FEF3C7", "#92400E"
STEP = 0.10                                    # m between check points along a hole
EPS = 1e-4                                     # m slack on every tolerance comparison
DEFAULT_ROLES = [
    {"name": "Wall line", "wall_band": 0.6, "wall_tolerance": {"inside": 0.300, "outside": 0.300},
     "wall_check_at": ["collar", "grade"]},
    {"name": "Production", "wall_tolerance": {"inside": None, "outside": 0.0}, "wall_check_at": ["toe"]},
]
CHECK_AT = ("collar", "grade", "toe", "hole")


# ---------------------------------------------------------------- design section

def section(cor, sta, side):
    """(floor, walls) of the design cross-section on side 'L' or 'R' at `sta`, in (u, z) where u is the distance
    out from the centreline. floor: (k, 2) polyline out to the first wall segment; walls: [(A, B)] steep segments,
    each from its lower to its upper end, in order outward."""
    pts = np.array([(0.0, cor.profile.elevation(sta))] + [(abs(o), z) for o, z in cor.side(sta, side)], float)
    d = np.diff(pts, axis=0)
    steep = np.abs(d[:, 1]) > np.abs(d[:, 0])
    first = int(np.argmax(steep)) if steep.any() else len(d)
    floor = pts[:first + 1]
    walls = []
    for i in np.nonzero(steep)[0]:
        a, b = pts[i], pts[i + 1]
        walls.append((a, b) if b[1] >= a[1] else (b, a))
    return floor, walls


def grade_at(floor, u):
    """Design grade at distance u out from the centreline; level past the floor's last breakpoint."""
    if len(floor) == 1:
        return float(floor[0, 1])
    f = floor[np.argsort(floor[:, 0], kind="stable")]
    return float(np.interp(u, f[:, 0], f[:, 1]))


def wall_clearance(walls, u, z):
    """Signed distance from (u, z) to the wall, square to its face: + inside the design, - outside. None if no wall.
    The lowest wall segment runs on down and the highest on up, so the wall has no ends."""
    if not walls:
        return None
    p = np.array([u, z], float)
    best = None
    for k, (a, b) in enumerate(walls):
        d = b - a
        L2 = float(d @ d)
        t = float((p - a) @ d) / L2 if L2 > 0 else 0.0
        lo = -np.inf if k == 0 else 0.0
        hi = np.inf if k == len(walls) - 1 else 1.0
        q = a + min(max(t, lo), hi) * d
        dist = float(np.hypot(*(p - q)))
        cross = d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])
        val = dist if cross >= 0 else -dist
        if best is None or dist < abs(best):
            best = val
    return best


# ---------------------------------------------------------------- input

def _num(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def read_holes(paths, cfg):
    """[{id, n, e, z, depth, dip, azimuth, flags, code, source, row}] from the CSVs; header rows are skipped."""
    cols = [c.lower() for c in (cfg.get("columns") or ["P", "N", "E", "Z", "code"])]
    code_fields = [c.lower() for c in (cfg.get("code_fields") or ["depth", "dip"])]
    holes = []
    for path in paths:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            for i, row in enumerate(csv.reader(fh), 1):
                if not row or not "".join(row).strip() or row[0].lstrip().startswith("#"):
                    continue
                rec = {c: (row[k].strip() if k < len(row) else "") for k, c in enumerate(cols)}
                n, e, z = _num(rec.get("n")), _num(rec.get("e")), _num(rec.get("z"))
                if n is None or e is None:
                    continue                                    # header or junk row
                h = dict(id=rec.get("p", "") or f"row{i}", n=n, e=e, z=z, depth=_num(rec.get("depth")),
                         dip=_num(rec.get("dip")), azimuth=_num(rec.get("azimuth")), flags=[],
                         code=rec.get("code", ""), source=os.path.basename(path), row=i)
                nums = iter(code_fields)
                for tok in h["code"].split():
                    v = _num(tok)
                    if v is None:
                        h["flags"].append(tok.upper())
                        continue
                    f = next(nums, None)
                    if f and h.get(f) is None:
                        h[f] = v
                holes.append(h)
    return holes


def _tol(t):
    """(inside, outside) limits in m from a number or {"inside", "outside"}; None = not checked."""
    if t is None:
        return None, None
    if isinstance(t, (int, float)):
        return float(t), float(t)
    f = lambda v: None if v is None else float(v)
    return f(t.get("inside")), f(t.get("outside"))


def _lim(d, key):
    d = d or {}
    return None if d.get(key) is None else float(d[key])


def roles(cfg):
    out = []
    for r in cfg.get("roles") or DEFAULT_ROLES:
        r = dict(r)
        r["_tol"] = _tol(r.get("wall_tolerance"))
        r["_at"] = [a for a in (r.get("wall_check_at") or ["collar", "grade"]) if a in CHECK_AT]
        r["_sub"] = (r.get("subdrill") if "subdrill" in r else cfg.get("subdrill")) or {}
        out.append(r)
    return out


def _role_of(h, role_list):
    for r in role_list:
        ok = True
        if r.get("ids"):
            ok &= any(fnmatch.fnmatch(h["id"].upper(), p.upper()) for p in r["ids"])
        if r.get("wall_band") is not None:
            ok &= h["w_collar"] is not None and abs(h["w_collar"]) <= float(r["wall_band"]) + EPS
        if r.get("dip_below") is not None:
            ok &= h["dip_used"] < float(r["dip_below"]) - 1e-9
        if ok:
            return r
    return {"name": "Other", "_tol": (None, None), "_at": [], "_sub": {}}


# ---------------------------------------------------------------- compute

def _trace(cor, h, side_sign):
    """Sample the hole from collar to toe: arrays t (m along), n, e, z, sta, off, u, grade, clearance."""
    aln = cor.alignment
    dip = math.radians(h["dip_used"])
    if h["azimuth"] is not None:
        azh = math.radians(h["azimuth"])
    else:
        _, _, az = aln.at(h["sta"])
        inward = az + math.pi / 2 if side_sign < 0 else az - math.pi / 2     # toward the centreline
        azh = inward + (math.pi if h["lean_out"] else 0.0)
    depth = h["depth"] or 0.0
    t = np.linspace(0.0, depth, max(2, int(math.ceil(depth / STEP)) + 1))
    hz = np.cos(dip) * t
    n = h["n"] + hz * math.cos(azh)
    e = h["e"] + hz * math.sin(azh)
    z = h["z"] - np.sin(dip) * t
    sta, off = (np.atleast_1d(v) for v in aln.station_offset(n, e))
    side = "L" if side_sign < 0 else "R"
    u = off * side_sign
    grade, clr = np.empty(len(t)), np.empty(len(t))
    cache = {}
    for i, (s, uu, zz) in enumerate(zip(sta, u, z)):
        key = round(float(s), 2)
        if key not in cache:
            cache[key] = section(cor, key, side)
        floor, walls = cache[key]
        grade[i] = grade_at(floor, uu)
        c = wall_clearance(walls, uu, zz)
        clr[i] = np.nan if c is None else c
    return dict(t=t, n=n, e=e, z=z, sta=sta, off=off, u=u, grade=grade, clr=clr, azh=azh)


def _cross(tr):
    """Index fraction where the hole first reaches grade, or None."""
    below = tr["z"] - tr["grade"]
    hit = np.nonzero(below <= 0)[0]
    if not len(hit):
        return None
    k = int(hit[0])
    if k == 0:
        return 0.0
    a, b = below[k - 1], below[k]
    return k - 1 + a / (a - b)


def _at(arr, f):
    k = int(math.floor(f))
    if k >= len(arr) - 1:
        return float(arr[-1])
    return float(arr[k] + (arr[k + 1] - arr[k]) * (f - k))


def compute(cfg):
    """Read, flag, trace and check every hole. Returns dict(corridor, holes, spacing, roles, sources, alignment)."""
    paths = _csv_paths(cfg)
    rxl = _resolve_path(cfg.get("alignment"), cfg["_base"], required="alignment")
    cor = Corridor.load(rxl)
    if cor.profile is None:
        raise ValueError("the .rxl has no vertical profile (needed for design grade)")
    aln = cor.alignment
    role_list = roles(cfg)
    holes = read_holes(paths, cfg)
    if not holes:
        raise ValueError(f"no holes read from {', '.join(paths)} (check 'columns')")
    lean_flag = str(cfg.get("lean_out_flag", "INV")).upper()
    dip_min = float(cfg.get("dip_min", 45.0))
    bad_z = cfg.get("bad_z", 2.0)
    lo_st, hi_st = cor.extent
    seen = {}
    for h in holes:
        seen[h["id"]] = seen.get(h["id"], 0) + 1
    zs = np.array([h["z"] if h["z"] is not None else np.nan for h in holes])
    ne = np.array([(h["n"], h["e"]) for h in holes]) if holes else np.zeros((0, 2))

    for i, h in enumerate(holes):
        h["notes"] = []
        h["data"] = []                                          # data flags (-> CHECK)
        h["lean_out"] = lean_flag in h["flags"]
        if h["dip"] is None:
            h["dip"] = cfg.get("dip_default", 90.0)
        if h["depth"] is None and cfg.get("depth_default") is not None:
            h["depth"] = float(cfg["depth_default"])
            h["notes"].append(f"depth {h['depth']:.2f} m assumed")
        h["dip_used"] = float(h["dip"]) if h["dip"] is not None else 90.0
        if not (dip_min <= h["dip_used"] <= 90.0):
            h["data"].append(f"dip {h['dip_used']:g} deg looks wrong (evaluated vertical)")
            h["dip_used"] = 90.0
        if seen[h["id"]] > 1:
            h["data"].append(f"id used {seen[h['id']]} times")
        if h["z"] is None:
            h["data"].append("no collar elevation")
        elif bad_z is not None and len(holes) > 2:
            d = np.hypot(*(ne - ne[i]).T)
            near = (d < 10.0) & (np.arange(len(holes)) != i) & np.isfinite(zs)
            if near.sum() >= 2:
                med = float(np.median(zs[near]))
                if abs(h["z"] - med) > float(bad_z):
                    h["data"].append(f"collar El {h['z']:.3f} is {h['z'] - med:+.2f} m from its neighbours "
                                     f"({med:.2f}): toe shot or bad rod height?")
        if not h["depth"]:
            h["data"].append("no depth")
        sta, off = aln.station_offset(h["n"], h["e"])
        h["sta"], h["off"] = float(sta), float(off)
        n0, e0, az = aln.at(h["sta"])
        along = (h["n"] - n0) * math.cos(az) + (h["e"] - e0) * math.sin(az)
        if abs(along) > 0.01 or not (lo_st - 1e-6 <= h["sta"] <= hi_st + 1e-6):
            h["data"].append("off the ends of the corridor")
        h["side"] = "L" if h["off"] < 0 else "R"
        h["w_collar"] = h["w_grade"] = h["w_toe"] = h["w_min"] = h["w_max"] = None
        h["toe"] = h["gradept"] = None
        h["grade_toe"] = h["subdrill"] = None
        h["trace"] = None
        if "off the ends of the corridor" in h["data"] or h["z"] is None:
            continue
        side_sign = -1.0 if h["side"] == "L" else 1.0
        if not h["depth"]:
            floor, walls = section(cor, h["sta"], h["side"])
            h["w_collar"] = wall_clearance(walls, abs(h["off"]), h["z"])
            h["grade_toe"] = grade_at(floor, abs(h["off"]))
            continue
        tr = _trace(cor, h, side_sign)
        h["trace"] = tr
        clr = tr["clr"]
        has_wall = bool(np.isfinite(clr).any())
        h["w_collar"] = float(clr[0]) if has_wall else None
        h["w_toe"] = float(clr[-1]) if has_wall else None
        h["toe"] = (float(tr["n"][-1]), float(tr["e"][-1]), float(tr["z"][-1]))
        h["toe_sta"], h["toe_off"] = float(tr["sta"][-1]), float(tr["off"][-1])
        h["grade_toe"] = float(tr["grade"][-1])
        h["subdrill"] = h["grade_toe"] - h["toe"][2]
        f = _cross(tr)
        if f is not None:
            h["gradept"] = tuple(_at(tr[k], f) for k in ("n", "e", "z"))
            h["grade_sta"], h["grade_off"] = _at(tr["sta"], f), _at(tr["off"], f)
            h["w_grade"] = _at(clr, f) if has_wall else None
            upto = clr[:int(math.floor(f)) + 1]
            seg = np.r_[upto, h["w_grade"]] if has_wall else upto
        else:
            seg = clr
        if has_wall:
            h["w_min"], h["w_max"] = float(np.nanmin(seg)), float(np.nanmax(seg))
        if f is None:
            h["notes"].append("does not reach grade")

    for h in holes:
        r = _role_of(h, role_list)
        h["role"] = r["name"]
        h["_role"] = r
        _judge(h, r)
    spacing = _spacing(holes, role_list)
    for s in spacing:
        if s["status"] == "FAIL":
            for hid in (s["a"], s["b"]):
                for h in holes:
                    if h["id"] == hid and h["status"] == "PASS":
                        h["status"] = "FAIL"
                    if h["id"] == hid and s["issue"] not in h["issues"]:
                        h["issues"].append(s["issue"])
    rank = {r["name"]: i for i, r in enumerate(role_list)}
    return dict(corridor=cor, holes=sorted(holes, key=lambda h: (rank.get(h["role"], len(rank)), h["side"],
                                                                 h["sta"], abs(h["off"]))),
                spacing=spacing, roles=role_list, sources=paths, alignment=rxl)


def _judge(h, r):
    issues = []
    if h["data"]:
        h["status"], h["issues"] = "CHECK", list(h["data"])
        return
    inside, outside = r["_tol"]
    vals = {"collar": [h["w_collar"]], "grade": [h["w_grade"]], "toe": [h["w_toe"]],
            "hole": [h["w_min"], h["w_max"]]}
    for at in r["_at"]:
        for v in vals[at]:
            if v is None:
                continue
            if inside is not None and v > inside + EPS:
                issues.append(f"{at} {mm(v)} mm inside (limit {inside * 1000:.0f})")
            elif outside is not None and v < -outside - EPS:
                issues.append(f"{at} {mm(v)} mm outside (limit {outside * 1000:.0f})")
    smax, smin = _lim(r["_sub"], "max"), _lim(r["_sub"], "min")
    if h["subdrill"] is not None:
        if smax is not None and h["subdrill"] > smax + EPS:
            issues.append(f"sub-drill {h['subdrill'] * 1000:.0f} mm (max {smax * 1000:.0f})")
        if smin is not None and h["subdrill"] < smin - EPS:
            issues.append(f"sub-drill {h['subdrill'] * 1000:.0f} mm (min {smin * 1000:.0f})")
    h["status"] = "FAIL" if issues else "PASS"
    h["issues"] = issues + h["notes"]


def _spacing(holes, role_list):
    out = []
    for r in role_list:
        sp = r.get("spacing") or {}
        smax, smin = _lim(sp, "max"), _lim(sp, "min")
        if smax is None and smin is None:
            continue
        for side in ("L", "R"):
            line = sorted((h for h in holes if h["role"] == r["name"] and h["side"] == side and not h["data"]),
                          key=lambda h: h["sta"])
            for a, b in zip(line, line[1:]):
                d = math.hypot(b["n"] - a["n"], b["e"] - a["e"])
                dt = (math.hypot(b["toe"][0] - a["toe"][0], b["toe"][1] - a["toe"][1])
                      if a["toe"] and b["toe"] else None)
                bad = (smax is not None and d > smax + EPS) or (smin is not None and d < smin - EPS)
                lim = " / ".join(x for x in (f"min {smin:.3f}" if smin is not None else "",
                                             f"max {smax:.3f}" if smax is not None else "") if x)
                out.append(dict(role=r["name"], side=side, a=a["id"], b=b["id"], sta_a=a["sta"], sta_b=b["sta"],
                                collar=d, toe=dt, limit=lim, status="FAIL" if bad else "PASS",
                                issue=f"spacing {a['id']}-{b['id']} {d:.3f} m ({lim})"))
    return out


def summary(res):
    H = res["holes"]
    ok = [h for h in H if not h["data"]]
    f = lambda key: [h[key] for h in ok if h[key] is not None]

    def wall(key, at):                       # only holes whose role checks the wall at that point
        return [h[key] for h in ok if h[key] is not None and (at in h["_role"]["_at"] or "hole" in h["_role"]["_at"])
                and any(t is not None for t in h["_role"]["_tol"])]
    rng = lambda v: (min(v), max(v)) if v else None
    sp = [s["collar"] for s in res["spacing"]]
    return dict(holes=len(H), passed=sum(h["status"] == "PASS" for h in H),
                failed=sum(h["status"] == "FAIL" for h in H), check=sum(h["status"] == "CHECK" for h in H),
                roles={r["name"]: sum(h["role"] == r["name"] for h in H) for r in res["roles"]
                       if any(h["role"] == r["name"] for h in H)},
                sta=rng([h["sta"] for h in H if "off the ends of the corridor" not in h["data"]]),
                collar=rng(wall("w_collar", "collar")), grade=rng(wall("w_grade", "grade")),
                toe=rng(wall("w_toe", "toe")),
                subdrill=rng(f("subdrill")), spacing=rng(sp),
                spacing_fail=sum(s["status"] == "FAIL" for s in res["spacing"]))


def format_summary(sm):
    out = [f"{sm['holes']} holes: {sm['passed']} PASS, {sm['failed']} FAIL, {sm['check']} CHECK (data flags)"]
    if sm["roles"]:
        out.append("roles: " + ", ".join(f"{k} {v}" for k, v in sm["roles"].items()))
    for key, lab in (("collar", "wall clearance at collar"), ("grade", "at grade"), ("toe", "at toe")):
        if sm[key]:
            out.append(f"{lab}: {mm(sm[key][0])} to {mm(sm[key][1])} mm")
    if sm["subdrill"]:
        out.append(f"sub-drill: {sm['subdrill'][0] * 1000:.0f} to {sm['subdrill'][1] * 1000:.0f} mm")
    if sm["spacing"]:
        out.append(f"spacing: {sm['spacing'][0]:.3f} to {sm['spacing'][1]:.3f} m ({sm['spacing_fail']} out)")
    return "; ".join(out)


# ---------------------------------------------------------------- PDF

STATUS_STYLE = {"PASS": (PASS_BG, PASS_FG, OK_C), "FAIL": (FAIL_BG, FAIL_FG, HIGH_C),
                "CHECK": (CHECK_BG, CHECK_FG, CHECK_C)}


def _side_name(cfg, side):
    names = cfg.get("offset_sides") or ["Left", "Right"]
    return names[0] if side == "L" else names[1]


def _v(v, kind):
    if v is None:
        return "-"
    if kind == "mm":
        return mm(v)
    if kind == "sub":
        return f"{round(v * 1000) + 0:d}"
    if kind == "el":
        return f"{v:.3f}"
    if kind == "m2":
        return f"{v:.2f}"
    if kind == "dip":
        return f"{v:.1f}"
    return str(v)


HCOLS = [  # name, width (in), align, getter
    ("Hole", 0.95, "left", lambda h, c: h["id"]),
    ("Role", 0.95, "left", lambda h, c: h["role"]),
    ("Side", 0.55, "left", lambda h, c: _side_name(c, h["side"])),
    ("Station", 0.78, "right", lambda h, c: fmt_sta(h["sta"], 2)),
    ("Offset\n(m)", 0.62, "right", lambda h, c: sgn(h["off"])),
    ("Collar\nEl", 0.68, "right", lambda h, c: _v(h["z"], "el")),
    ("Depth\n(m)", 0.55, "right", lambda h, c: _v(h["depth"], "m2")),
    ("Dip\n(deg)", 0.50, "right", lambda h, c: _v(h["dip_used"], "dip") + ("*" if h["lean_out"] else "")),
    ("Toe\nEl", 0.68, "right", lambda h, c: _v(h["toe"][2] if h["toe"] else None, "el")),
    ("Grade\nEl", 0.68, "right", lambda h, c: _v(h["grade_toe"], "el")),
    ("Sub-drill\n(mm)", 0.68, "right", lambda h, c: _v(h["subdrill"], "sub")),
    ("Wall at\ncollar (mm)", 0.80, "right", lambda h, c: _v(h["w_collar"], "mm")),
    ("Wall at\ngrade (mm)", 0.80, "right", lambda h, c: _v(h["w_grade"], "mm")),
    ("Wall at\ntoe (mm)", 0.80, "right", lambda h, c: _v(h["w_toe"], "mm")),
    ("Status", 0.62, "center", lambda h, c: h["status"]),
    ("Issues", 5.36, "left", lambda h, c: "; ".join(h["issues"])),
]
HTABLE_W = sum(c[1] for c in HCOLS)            # 16.0 in
HDR_H, ROW_H = 0.36, 0.205


def _hole_table(ax, holes, cfg, x0, top):
    import matplotlib.patches as mp
    ax.add_patch(mp.Rectangle((x0, top - HDR_H), HTABLE_W, HDR_H, fc=NAVY, ec=NAVY, lw=0.6))
    cx = x0
    for name, w, al, _ in HCOLS:
        tx = cx + 0.05 if al == "left" else (cx + w - 0.05 if al == "right" else cx + w / 2)
        _text(ax, tx, top - HDR_H / 2, name, 6.6, "white", "bold", ha=al, va="center")
        cx += w
    for i, h in enumerate(holes):
        y1 = top - HDR_H - i * ROW_H
        ym = y1 - ROW_H / 2
        if i % 2:
            ax.add_patch(mp.Rectangle((x0, y1 - ROW_H), HTABLE_W, ROW_H, fc="#F8FAFC", ec="none"))
        ax.plot([x0, x0 + HTABLE_W], [y1 - ROW_H] * 2, color=RULE, lw=0.45)
        bg, fg, _ = STATUS_STYLE[h["status"]]
        cx = x0
        for name, w, al, get in HCOLS:
            txt, col, wt = get(h, cfg), INK, "bold" if name == "Hole" else "normal"
            if name == "Status":
                ax.add_patch(mp.Rectangle((cx + 0.04, y1 - ROW_H + 0.022), w - 0.08, ROW_H - 0.044, fc=bg, ec="none"))
                col, wt = fg, "bold"
            elif name == "Issues":
                col = fg if h["status"] != "PASS" else SLATE
                lim = int(w * 19.5)
                txt = txt if len(txt) <= lim else txt[:lim - 1] + "..."
            tx = cx + 0.05 if al == "left" else (cx + w - 0.05 if al == "right" else cx + w / 2)
            _text(ax, tx, ym, txt, 6.4, col, wt, ha=al, va="center")
            cx += w
    bot = top - HDR_H - len(holes) * ROW_H
    ax.add_patch(mp.Rectangle((x0, bot), HTABLE_W, top - bot, fc="none", ec=NAVY, lw=0.8))
    return bot


def _simple_table(ax, cols, rows, x0, top, status_col=None):
    """cols: [(name, width, align)]; rows: lists of strings. Returns bottom y."""
    import matplotlib.patches as mp
    W = sum(c[1] for c in cols)
    ax.add_patch(mp.Rectangle((x0, top - 0.26), W, 0.26, fc=NAVY, ec=NAVY, lw=0.6))
    cx = x0
    for name, w, al in cols:
        tx = cx + 0.05 if al == "left" else (cx + w - 0.05 if al == "right" else cx + w / 2)
        _text(ax, tx, top - 0.13, name, 6.6, "white", "bold", ha=al, va="center")
        cx += w
    for i, row in enumerate(rows):
        y1 = top - 0.26 - i * ROW_H
        if i % 2:
            ax.add_patch(mp.Rectangle((x0, y1 - ROW_H), W, ROW_H, fc="#F8FAFC", ec="none"))
        ax.plot([x0, x0 + W], [y1 - ROW_H] * 2, color=RULE, lw=0.45)
        cx = x0
        for k, ((name, w, al), txt) in enumerate(zip(cols, row)):
            col, wt = INK, "normal"
            if k == status_col and txt in STATUS_STYLE:
                bg, col, _ = STATUS_STYLE[txt]
                wt = "bold"
                ax.add_patch(mp.Rectangle((cx + 0.04, y1 - ROW_H + 0.022), w - 0.08, ROW_H - 0.044, fc=bg, ec="none"))
            tx = cx + 0.05 if al == "left" else (cx + w - 0.05 if al == "right" else cx + w / 2)
            _text(ax, tx, y1 - ROW_H / 2, txt, 6.4, col, wt, ha=al, va="center")
            cx += w
    bot = top - 0.26 - len(rows) * ROW_H
    ax.add_patch(mp.Rectangle((x0, bot), W, top - bot, fc="none", ec=NAVY, lw=0.8))
    return bot


def _title(ax, cfg, suffix=""):
    _text(ax, 0.5, 10.50, (cfg.get("title") or "Drill Hole Check") + suffix, 13.0, NAVY, "bold")
    if cfg.get("subtitle"):
        _text(ax, 0.5, 10.22, cfg["subtitle"], 8.6, INK, "bold")
    ax.plot([0.5, 16.5], [10.0, 10.0], color=NAVY, lw=1.4)


def _role_text(r, cfg):
    parts = []
    inside, outside = r["_tol"]
    if r["_at"] and (inside is not None or outside is not None):
        lim = (f"+/-{inside * 1000:.0f}" if inside == outside else
               " / ".join(x for x in (f"{inside * 1000:.0f} inside" if inside is not None else "",
                                      f"{outside * 1000:.0f} outside" if outside is not None else "") if x))
        parts.append(f"wall {lim} mm at {', '.join(r['_at'])}")
    smax, smin = _lim(r["_sub"], "max"), _lim(r["_sub"], "min")
    if smax is not None or smin is not None:
        parts.append("sub-drill " + " to ".join(f"{v * 1000:.0f}" for v in (smin, smax) if v is not None) + " mm"
                     + (" max" if smin is None else ""))
    sp = r.get("spacing") or {}
    if _lim(sp, "max") is not None or _lim(sp, "min") is not None:
        parts.append("spacing " + " / ".join(f"{k} {float(sp[k]):.3f} m" for k in ("min", "max")
                                              if sp.get(k) is not None))
    return f"{r['name']}: " + ("; ".join(parts) if parts else "reported only")


def _summary_block(ax, cfg, res, sm):
    import matplotlib.patches as mp
    used = [r for r in res["roles"] if r["name"] in sm["roles"]]
    lines = [
        ("Drill data:", ", ".join(os.path.basename(p) for p in res["sources"])),
        ("Design:", f"{cfg.get('alignment_label') or os.path.basename(res['alignment'])}  "
                    f"({os.path.basename(res['alignment'])}: profile + templates; wall = segments steeper than 1:1)"),
        ("Checks:", "   |   ".join(_role_text(r, cfg) for r in used) or "-"),
        ("Conventions:", "wall clearance square to the design wall in the cross-section, + inside the design "
                         "(rock left in), - outside (overbreak); sub-drill = grade - toe El (+ below grade); "
                         f"offset - {_side_name(cfg, 'L')}, + {_side_name(cfg, 'R')}"
                         + ("; dip* = leans out from the centreline" if any(h["lean_out"] for h in res["holes"])
                            else "")),
    ]
    top, h = 9.90, 0.98
    ax.add_patch(mp.FancyBboxPatch((0.5, top - h), 16.0, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                   fc=LIGHT_BG, ec=BORDER, lw=0.8))
    for i, (k, v) in enumerate(lines):
        y = top - 0.12 - i * 0.215
        _text(ax, 0.62, y, k, 7.2, NAVY, "bold")
        _text(ax, 1.60, y, v[:230], 7.0)


def _kpis(ax, sm):
    import matplotlib.patches as mp
    rng = lambda r, f: "-" if r is None else f"{f(r[0])} to {f(r[1])}"
    allok = sm["holes"] > 0 and sm["passed"] == sm["holes"]
    cards = [
        ("HOLES", f"{sm['holes']}", ", ".join(f"{v} {k}" for k, v in sm["roles"].items())[:48]),
        ("STATIONS", rng(sm["sta"], lambda v: fmt_sta(v, 1)), ""),
        ("WALL AT COLLAR (mm)", rng(sm["collar"], mm), "+ inside / - outside"),
        ("WALL AT GRADE (mm)", rng(sm["grade"], mm), "+ inside / - outside"),
        ("SUB-DRILL (mm)", rng(sm["subdrill"], lambda v: f"{v * 1000:.0f}"), "+ below grade"),
        ("SPACING (m)", rng(sm["spacing"], lambda v: f"{v:.3f}"),
         f"{sm['spacing_fail']} out of limits" if sm["spacing"] else "not checked"),
        ("RESULT", f"{sm['passed']} / {sm['holes']} PASS",
         f"{sm['failed']} fail, {sm['check']} to check" if not allok else "all within the checks"),
    ]
    top, h, gap = 8.80, 0.66, 0.12
    w = (16.0 - gap * (len(cards) - 1)) / len(cards)
    for i, (lbl, val, sub) in enumerate(cards):
        x = 0.5 + i * (w + gap)
        fc, ec, vc = "white", BORDER, NAVY
        if i == len(cards) - 1:
            fc, ec, vc = ("#ECFDF5", OK_C, PASS_FG) if allok else ("#FEF2F2", HIGH_C, FAIL_FG)
        ax.add_patch(mp.FancyBboxPatch((x, top - h), w, h, boxstyle="round,pad=0.01,rounding_size=0.04",
                                       fc=fc, ec=ec, lw=0.9))
        _text(ax, x + w / 2, top - 0.09, lbl, 6.4, SLATE, "bold", ha="center")
        _text(ax, x + w / 2, top - 0.27, val, 10.0, vc, "bold", ha="center")
        _text(ax, x + w / 2, top - 0.50, sub, 6.2, SLATE, ha="center")


def _wall_lines(cor, s0, s1):
    """{(side, 'toe'|'top'): (stations, offsets)} of the design wall's bottom and top over s0..s1."""
    st = np.linspace(s0, s1, max(2, int((s1 - s0) / 0.5) + 1))
    out = {}
    for side, sg in (("L", -1.0), ("R", 1.0)):
        toe, top = [], []
        for s in st:
            _, walls = section(cor, float(s), side)
            if walls:
                toe.append((s, sg * walls[0][0][0]))
                top.append((s, sg * walls[-1][1][0]))
        if toe:
            out[(side, "toe")] = np.array(toe).T
            out[(side, "top")] = np.array(top).T
    return out


def _plan(fig, rect, res, cfg):
    """Plan: alignment, design wall toe/top, collars coloured by status with a line to the toe."""
    import matplotlib.pyplot as plt
    from .labels import place_labels, text_size
    cor = res["corridor"]
    aln = cor.alignment
    H = [h for h in res["holes"] if "off the ends of the corridor" not in h["data"]] or res["holes"]
    ax = fig.add_axes([rect[0] / PAGE_W, rect[1] / PAGE_H, rect[2] / PAGE_W, rect[3] / PAGE_H])
    ax.set_facecolor("#FAFBFD")
    rot = plan_rotation(cfg, aln, [h["sta"] for h in H])
    E0, N0 = (float(np.mean([h["e"] for h in H])), float(np.mean([h["n"] for h in H]))) if rot else (0.0, 0.0)
    c, s_ = np.cos(np.radians(rot)), np.sin(np.radians(rot))

    def T(e, n):
        de, dn = np.asarray(e, float) - E0, np.asarray(n, float) - N0
        return de * c - dn * s_, de * s_ + dn * c

    pts_e = [h["e"] for h in H] + [h["toe"][1] for h in H if h["toe"]]
    pts_n = [h["n"] for h in H] + [h["toe"][0] for h in H if h["toe"]]
    X, Y = T(pts_e, pts_n)
    dx, dy = max(np.ptp(X), 6.0), max(np.ptp(Y), 3.0)
    pad = 0.08 * max(dx, dy) + 1.0
    half_x = max(dx / 2 + pad, (dy / 2 + pad) * rect[2] / rect[3])
    half_y = half_x * rect[3] / rect[2]
    cx, cy = (X.min() + X.max()) / 2, (Y.min() + Y.max()) / 2
    ax.set_xlim(cx - half_x, cx + half_x)
    ax.set_ylim(cy - half_y, cy + half_y)
    ax.set_aspect("equal", adjustable="box")

    stas = [h["sta"] for h in H]
    lo, hi = cor.extent
    s0, s1 = max(lo, min(stas) - 0.6 * half_x), min(hi, max(stas) + 0.6 * half_x)
    s = np.linspace(s0, s1, max(100, int((s1 - s0) / 0.25)))
    n_, e_, _ = aln.at(s)
    ax.plot(*T(e_, n_), color=NAVY, lw=1.4, zorder=2)
    for (side, kind), (st, off) in _wall_lines(cor, s0, s1).items():
        nn, ee = aln.point(st, off)
        ax.plot(*T(ee, nn), color="#8B4513", lw=1.2 if kind == "toe" else 0.8, ls="-" if kind == "toe" else "--",
                zorder=2)
    step = _nice(s1 - s0, 5)
    tick = 0.012 * 2 * half_x
    sta_lbl = []
    for st in np.arange(np.ceil(s0 / step) * step, s1 + 1e-9, step):
        (nl, el), (nr, er) = aln.point(st, -tick), aln.point(st, tick)
        ax.plot(*T([el, er], [nl, nr]), color=NAVY, lw=1.0, zorder=2)
        n0, e0 = aln.point(st, 0.0)
        sta_lbl.append((*T(e0, n0), fmt_sta(st, 0 if step >= 1 else 1)))
    for h in H:
        col = STATUS_STYLE[h["status"]][2]
        x, y = T(h["e"], h["n"])
        if h["toe"]:
            xt, yt = T(h["toe"][1], h["toe"][0])
            ax.plot([x, xt], [y, yt], color=col, lw=0.9, zorder=3)
        ax.scatter(x, y, s=20, fc=col, ec=INK, lw=0.5, zorder=4)

    # labels: CHECK and FAIL first, then the rest; whatever does not fit is left off
    order = sorted(range(len(H)), key=lambda i: ({"CHECK": 0, "FAIL": 1, "PASS": 2}[H[i]["status"]], H[i]["sta"]))
    fig.canvas.draw()
    to_pt = 72.0 / fig.dpi
    ns = len(sta_lbl)
    anchors = [(x, y) for x, y, _ in sta_lbl] + list(zip(*T([H[i]["e"] for i in order], [H[i]["n"] for i in order])))
    xy = ax.transData.transform(np.array(anchors, float).reshape(-1, 2)) * to_pt
    sizes = [(w + 6, h + 3) for w, h in (text_size(t, 6.2) for _, _, t in sta_lbl)]
    sizes += [text_size(H[i]["id"], 5.6) for i in order]
    bb = ax.get_window_extent()
    placed = place_labels(xy, sizes, (bb.x0 * to_pt, bb.y0 * to_pt, bb.x1 * to_pt, bb.y1 * to_pt), marker=3.0,
                          rings=(10.0, 16.0, 24.0))
    for p in [p for p in placed if p.i < ns]:
        x, y, t = sta_lbl[p.i]
        ax.annotate(t, (x, y), xytext=(p.cx - xy[p.i, 0], p.cy - xy[p.i, 1]), textcoords="offset points",
                    fontsize=6.2, color=NAVY, ha="center", va="center", fontweight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=BORDER, lw=0.4))
    placed = [p for p in placed if p.i >= ns]
    for p in placed:
        p.i -= ns
        xy_i = xy[p.i + ns]
        h = H[order[p.i]]
        ax.annotate(h["id"], T(h["e"], h["n"]), xytext=(p.cx - xy_i[0], p.cy - xy_i[1]),
                    textcoords="offset points", fontsize=5.6, ha="center", va="center", zorder=6,
                    color=STATUS_STYLE[h["status"]][1] if h["status"] != "PASS" else INK,
                    fontweight="bold" if h["status"] != "PASS" else "normal",
                    arrowprops=None if not p.leader else dict(arrowstyle="-", color="0.4", lw=0.4, shrinkA=0,
                                                               shrinkB=2))
    if len(placed) < len(H):
        ax.text(0.5, 0.985, f"{len(H) - len(placed)} hole label(s) left off for space: see the table",
                transform=ax.transAxes, fontsize=5.8, color=SLATE, ha="center", va="top")
    if rot:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.995, 0.01, f"plan rotated {rot:+.0f} deg; arrow shows grid north", transform=ax.transAxes,
                fontsize=5.8, color=SLATE, ha="right", va="bottom")
    else:
        maputil.coord_grid(ax)
    maputil.scale_bar(ax, corner="lower left" if rot else "lower right")
    maputil.north_arrow(ax, size_in=0.5, corner="upper right", label="", rotation_deg=rot)
    ax.set_title("Plan - collars and hole lines to the toe  [true scale]", fontsize=9.0, fontweight="bold",
                 color=NAVY, pad=5)
    handles = [plt.Line2D([0], [0], color=NAVY, lw=1.4, label=cfg.get("alignment_label") or "Alignment"),
               plt.Line2D([0], [0], color="#8B4513", lw=1.2, label="design wall toe"),
               plt.Line2D([0], [0], color="#8B4513", lw=0.8, ls="--", label="design wall top")]
    handles += [plt.Line2D([0], [0], marker="o", color=STATUS_STYLE[k][2], mfc=STATUS_STYLE[k][2], mec=INK, ms=5,
                           lw=0.9, label=k) for k in ("PASS", "FAIL", "CHECK") if any(h["status"] == k for h in H)]
    ax.legend(handles=handles, loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor=BORDER,
              ncol=2, framealpha=0.9)
    return ax


def _section_view(fig, rect, res, cfg):
    """Every hole drawn in its own cross-section, heights relative to the centreline grade, over the design
    template (and the tightest wall tolerance band in use) at the first, middle and last hole station."""
    import matplotlib.pyplot as plt
    cor = res["corridor"]
    H = [h for h in res["holes"] if h["trace"] is not None]
    ax = fig.add_axes([rect[0] / PAGE_W, rect[1] / PAGE_H, rect[2] / PAGE_W, rect[3] / PAGE_H])
    ax.set_facecolor("#FAFBFD")
    ax.set_title("Section - holes in their own cross-section, El relative to centreline grade  [true scale]",
                 fontsize=9.0, fontweight="bold", color=NAVY, pad=5)
    if not H:
        ax.text(0.5, 0.5, "no holes with depth to draw", transform=ax.transAxes, ha="center", color=SLATE)
        return ax
    stas = sorted({round(h["sta"], 1) for h in H})
    picks = sorted({stas[0], stas[len(stas) // 2], stas[-1]})
    tols = [r["_tol"] for r in res["roles"] if r["name"] in {h["role"] for h in H} and r["_at"]]
    band = min((t for tt in tols for t in tt if t), default=None)
    xs, ys = [], []
    for k, st in enumerate(picks):
        zc = cor.profile.elevation(st)
        col = cor.column(st)
        ax.plot([o for o, _ in col], [z - zc for _, z in col], color="#8B4513", lw=1.6 if k == 0 else 0.8,
                alpha=1.0 if k == 0 else 0.55, zorder=2,
                label=f"design section ({', '.join(fmt_sta(p, 1) for p in picks)})" if k == 0 else None)
        if band and k == 0:
            for side, sg in (("L", -1.0), ("R", 1.0)):
                _, walls = section(cor, st, side)
                for a, b in walls:
                    d = (b - a) / np.hypot(*(b - a))
                    nrm = np.array([-d[1], d[0]])                       # toward the inside
                    for m in (band, -band):
                        p, q = a + m * nrm, b + m * nrm
                        ax.plot([sg * p[0], sg * q[0]], [p[1] - zc, q[1] - zc], color="#8B4513", lw=0.6,
                                ls=":", zorder=2)
        xs += [o for o, _ in col]
        ys += [z - zc for _, z in col]
    for h in H:
        tr = h["trace"]
        zc = np.array([cor.profile.elevation(s) for s in tr["sta"]])
        col = STATUS_STYLE[h["status"]][2]
        ax.plot(tr["off"], tr["z"] - zc, color=col, lw=0.9, alpha=0.85, zorder=3)
        ax.scatter(tr["off"][0], tr["z"][0] - zc[0], s=9, color=col, zorder=4)
        xs += list(tr["off"])
        ys += list(tr["z"] - zc)
    hx = np.array([o for h in H for o in h["trace"]["off"]])
    hy = np.array([z for h in H for z in h["trace"]["z"] - np.array([cor.profile.elevation(s)
                                                                       for s in h["trace"]["sta"]])])
    x0, x1 = min(hx.min(), 0.0) - 1.0, max(hx.max(), 0.0) + 1.0
    y0, y1 = hy.min() - 1.0, hy.max() + 1.0
    w_in, h_in = rect[2], rect[3]
    if (x1 - x0) / (y1 - y0) < w_in / h_in:
        cxm, half = (x0 + x1) / 2, (y1 - y0) * w_in / h_in / 2
        x0, x1 = cxm - half, cxm + half
    else:
        cym, half = (y0 + y1) / 2, (x1 - x0) * h_in / w_in / 2
        y0, y1 = cym - half, cym + half
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box")
    ax.axvline(0, color=NAVY, lw=0.6, ls="-.", zorder=1)
    ax.grid(True, ls=":", color=BORDER, lw=0.6)
    ax.tick_params(labelsize=6.8)
    ax.set_xlabel(f"Offset (m): - {_side_name(cfg, 'L')}, + {_side_name(cfg, 'R')}", fontsize=7.6, color=SLATE)
    ax.set_ylabel("El - centreline grade (m)", fontsize=7.6, color=SLATE)
    handles = ax.get_legend_handles_labels()[0]
    if band:
        handles.append(plt.Line2D([0], [0], color="#8B4513", lw=0.6, ls=":",
                                  label=f"wall +/-{band * 1000:.0f} mm"))
    handles += [plt.Line2D([0], [0], color=STATUS_STYLE[k][2], lw=1.0, label=f"hole {k}")
                for k in ("PASS", "FAIL", "CHECK") if any(h["status"] == k for h in H)]
    ax.legend(handles=handles, loc="lower right", fontsize=6.0, frameon=True, facecolor="white", edgecolor=BORDER,
              framealpha=0.9)
    return ax


ROWS_PAGE = int((9.85 - HDR_H - 0.5) / ROW_H)


def write_pdf(path, cfg, res):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    sm = summary(res)
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        ax = _page_axes(fig)
        _title(ax, cfg)
        _summary_block(ax, cfg, res, sm)
        _kpis(ax, sm)
        _plan(fig, (0.5, 2.6, 9.3, 5.2), res, cfg)
        _section_view(fig, (10.5, 2.6, 6.0, 5.2), res, cfg)
        flagged = [h for h in res["holes"] if h["status"] != "PASS"]
        _notes_and_signature(ax, cfg, 2.0, 0.5, 16.5)
        if flagged:
            _text(ax, 0.5, 2.22, f"{len(flagged)} hole(s) need attention: "
                  + ", ".join(f"{h['id']} ({h['status']})" for h in flagged[:10])
                  + (f" and {len(flagged) - 10} more" if len(flagged) > 10 else "") + " - details in the table",
                  7.2, FAIL_FG, "bold")
        pdf.savefig(fig)
        plt.close(fig)

        rest = list(res["holes"])
        fits = _fits_after(res)
        while rest:
            fig = plt.figure(figsize=(PAGE_W, PAGE_H))
            ax = _page_axes(fig)
            _title(ax, cfg, " - holes")
            chunk, rest = rest[:ROWS_PAGE], rest[ROWS_PAGE:]
            bot = _hole_table(ax, chunk, cfg, 0.5, 9.85)
            if not rest and res["spacing"] and fits:
                _spacing_tables(ax, res, cfg, bot - 0.35)
            pdf.savefig(fig)
            plt.close(fig)
        if res["spacing"] and not fits:
            fig = plt.figure(figsize=(PAGE_W, PAGE_H))
            ax = _page_axes(fig)
            _title(ax, cfg, " - spacing")
            _spacing_tables(ax, res, cfg, 9.85)
            pdf.savefig(fig)
            plt.close(fig)


SCOLS = [("Line", 1.3, "left"), ("From", 0.85, "left"), ("To", 0.85, "left"), ("From sta", 0.8, "right"),
         ("To sta", 0.8, "right"), ("Collar (m)", 0.75, "right"), ("Toe (m)", 0.7, "right"), ("Limit", 1.15, "left"),
         ("Result", 0.6, "center")]
SPLIT = sum(c[1] for c in SCOLS) + 0.1


def _fits_after(res):
    n_last = len(res["holes"]) % ROWS_PAGE or (ROWS_PAGE if res["holes"] else 0)
    bot = 9.85 - HDR_H - n_last * ROW_H - 0.35
    per_col = int((bot - 0.26 - 0.5) / ROW_H)
    return per_col > 0 and len(res["spacing"]) <= 2 * per_col


def _spacing_tables(ax, res, cfg, top):
    rows = [[f"{s['role']} {_side_name(cfg, s['side'])}", s["a"], s["b"], fmt_sta(s["sta_a"], 2),
             fmt_sta(s["sta_b"], 2), f"{s['collar']:.3f}", "-" if s["toe"] is None else f"{s['toe']:.3f}",
             s["limit"], s["status"]] for s in res["spacing"]]
    _text(ax, 0.5, top + 0.2, "Spacing along each wall line (collar to collar, plan distance)", 8.6, NAVY, "bold")
    per_col = max(1, int((top - 0.26 - 0.5) / ROW_H))
    bot = top
    for k in range(2):
        chunk = rows[k * per_col:(k + 1) * per_col]
        if chunk:
            bot = min(bot, _simple_table(ax, SCOLS, chunk, 0.5 + k * SPLIT, top, status_col=8))
    left = len(rows) - 2 * per_col
    if left > 0:
        _text(ax, 0.5, bot - 0.1, f"{left} more spacing rows in the Excel workbook", 6.8, SLATE)
    return bot


# ---------------------------------------------------------------- Excel / DXF

def write_excel(path, cfg, res):
    from sheetwrap.xlsx import Col, write_xlsx
    r3 = lambda v: None if v is None else round(float(v), 3) + 0.0
    rmm = lambda v: None if v is None else round(float(v) * 1000) + 0
    sub = f"Design: {cfg.get('alignment_label') or os.path.basename(res['alignment'])}  |  " \
          + "  |  ".join(_role_text(r, cfg) for r in res["roles"])
    hole_rows = [[h["id"], h["role"], _side_name(cfg, h["side"]), r3(h["sta"]), r3(h["off"]), r3(h["n"]),
                  r3(h["e"]), r3(h["z"]), r3(h["depth"]), r3(h["dip_used"]), "out" if h["lean_out"] else "in",
                  r3(h["toe"][0]) if h["toe"] else None, r3(h["toe"][1]) if h["toe"] else None,
                  r3(h["toe"][2]) if h["toe"] else None, r3(h["grade_toe"]), rmm(h["subdrill"]), rmm(h["w_collar"]),
                  rmm(h["w_grade"]), rmm(h["w_toe"]), rmm(h["w_min"]), rmm(h["w_max"]), h["status"],
                  "; ".join(h["issues"]), h["code"], h["source"]] for h in res["holes"]]
    write_xlsx(path, {
        "Holes": {"title": cfg.get("title") or "Drill Hole Check", "subtitle": sub,
                  "columns": [Col("Hole", "text"), Col("Role", "text"), Col("Side", "text"), Col("Station", "station"),
                              Col("Offset (m)", "signed"), Col("Northing", "0.000"), Col("Easting", "0.000"),
                              Col("Collar El", "0.000"), Col("Depth (m)", "0.00"), Col("Dip (deg)", "0.0"),
                              Col("Lean", "text"), Col("Toe N", "0.000"), Col("Toe E", "0.000"),
                              Col("Toe El", "0.000"), Col("Grade El at toe", "0.000"), Col("Sub-drill (mm)", "0"),
                              Col("Wall at collar (mm)", "+0;-0;0"), Col("Wall at grade (mm)", "+0;-0;0"),
                              Col("Wall at toe (mm)", "+0;-0;0"), Col("Wall min along hole (mm)", "+0;-0;0"),
                              Col("Wall max along hole (mm)", "+0;-0;0"), Col("Status", "status"),
                              Col("Issues", "text"), Col("Code", "text"), Col("Source", "text")],
                  "rows": hole_rows,
                  "notes": ["Wall clearance is square to the design wall in the cross-section at each point's own "
                            "station: + inside the design (rock left in), - outside (overbreak). Min/max along the "
                            "hole run from the collar to grade.",
                            "Sub-drill = design grade at the toe - toe El (+ below grade)."]
                  + list(cfg.get("notes") or [])},
        "Spacing": {"title": "Spacing along each wall line", "subtitle": "Collar to collar, plan distance, by station",
                    "columns": [Col("Line", "text"), Col("From", "text"), Col("To", "text"),
                                Col("From sta", "station"), Col("To sta", "station"), Col("Collar (m)", "0.000"),
                                Col("Toe (m)", "0.000"), Col("Limit", "text"), Col("Result", "status")],
                    "rows": [[f"{s['role']} {_side_name(cfg, s['side'])}", s["a"], s["b"], r3(s["sta_a"]),
                              r3(s["sta_b"]), r3(s["collar"]), r3(s["toe"]), s["limit"], s["status"]]
                             for s in res["spacing"]]},
        "Data flags": {"title": "Data flags (holes marked CHECK)", "subtitle": "Confirm with the driller / plan",
                       "columns": [Col("Hole", "text"), Col("Station", "station"), Col("Code", "text"),
                                   Col("Flag", "text"), Col("Source", "text")],
                       "rows": [[h["id"], r3(h["sta"]), h["code"], f, h["source"]]
                                for h in res["holes"] for f in h["data"]]},
    })


def write_dxf(path, cfg, res):
    """3D hole lines collar -> toe by side and status, collar / grade / toe points, and id labels (R2010)."""
    import ezdxf
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    colours = {"PASS": 3, "FAIL": 1, "CHECK": 30}
    pre = cfg.get("dxf_prefix", "HOLES")
    for side in ("L", "R"):
        for st, ci in colours.items():
            doc.layers.add(f"{pre}_{_side_name(cfg, side).upper()}_{st}", color=ci)
    for name, ci in (("COLLAR", 2), ("GRADE", 6), ("TOE", 5), ("LABEL", 7)):
        doc.layers.add(f"{pre}_{name}", color=ci)
    for h in res["holes"]:
        if h["z"] is None:
            continue
        c = (h["e"], h["n"], h["z"])
        msp.add_point(c, dxfattribs={"layer": f"{pre}_COLLAR"})
        msp.add_text(h["id"], dxfattribs={"layer": f"{pre}_LABEL", "height": 0.15,
                                          "insert": (h["e"] + 0.1, h["n"] + 0.05, h["z"])})
        if h["toe"]:
            t = (h["toe"][1], h["toe"][0], h["toe"][2])
            msp.add_line(c, t, dxfattribs={"layer": f"{pre}_{_side_name(cfg, h['side']).upper()}_{h['status']}"})
            msp.add_point(t, dxfattribs={"layer": f"{pre}_TOE"})
        if h["gradept"]:
            g = h["gradept"]
            msp.add_point((g[1], g[0], g[2]), dxfattribs={"layer": f"{pre}_GRADE"})
    doc.saveas(path)


def run(config, out_dir, name=None):
    """Build the PDF, XLSX and DXF. Returns (summary dict, {kind: path})."""
    cfg = load_config(config)
    res = compute(cfg)
    os.makedirs(out_dir, exist_ok=True)
    stem = name or cfg.get("name") or "Drill Hole Check"
    paths = {"pdf": _writable(os.path.join(out_dir, stem + ".pdf")),
             "xlsx": _writable(os.path.join(out_dir, stem + ".xlsx")),
             "dxf": _writable(os.path.join(out_dir, stem + " 3D holes.dxf"))}
    write_pdf(paths["pdf"], cfg, res)
    site, site_dir = load_site(cfg["_base"])
    logo = _resolve_path(cfg["logo"], cfg["_base"]) if "logo" in cfg else _resolve_path(site.get("logo"), site_dir)
    add_header_footer(paths["pdf"], logo_path=logo, project=cfg.get("project") or site.get("project", ""))
    write_excel(paths["xlsx"], cfg, res)
    write_dxf(paths["dxf"], cfg, res)
    return summary(res), paths
