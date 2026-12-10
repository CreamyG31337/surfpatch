"""Rock support as-builts (dowels, rock bolts, drains) on the walls of an .rxl cut: one cleaned master list from every
as-built file, re-shot duplicates removed, station / offset on the alignment, bay-name and numbering checks, spacing
against the design pattern, wall area with no hole near it, and an optional compare against the installer's
completion record. Writes 11x17 wall elevation sheets (each wall unrolled along the alignment, as seen from the
centreline), an Excel workbook and a master CSV for TBC.

How it works:
- Points are read from every CSV in `csv` (P N E Z code by default). Codes are cleaned (case, trailing slashes,
  doubled spaces, `code_aliases` for typos) and each point gets a kind (`kinds`: by code wildcard, else by the type
  letters in its name, e.g. D / DR). The side (left / right wall) comes from the offset, not from the name.
- Re-shot holes: a point within `duplicate_radius` (3D) of an earlier point of the same kind replaces it. Files are
  taken in the order listed (wildcards sorted by name), so list older files first. Removed points are listed.
- Names are parsed with `name_pattern` (a regex with groups letter, bay, type, num, suf). With `bay` set, a hole
  is judged by its column (holes of its kind within `column_gap` m of station, chained): flagged when the column's
  mean station is more than `bay.tolerance` m outside the bay its name gives. A bay is named by its start or end
  station per side (`bay.named_by`). Missing sequence numbers in each bay are listed (information, not a flag).
- Spacing: for each hole, the nearest hole of its kind in the same row (elevation within `row_band`) gives the
  along-row spacing, and the nearest in the same column (station within `column_gap`) the up-wall spacing,
  measured along the face. Reported as median and 10-90 % against the kind's `grid` [along, up].
- Coverage (kinds with a grid and `coverage` true): the wall is the design wall from the .rxl templates (segments
  steeper than 1:1) between its toe and top, cut to what is exposed: within `exposed.radius` of a point in the
  `exposed.csv` scan files, or down to `exposed.down_to` (an elevation), or by default down to half a grid below
  the lowest hole of that kind on that wall. Exposed wall farther than half the grid diagonal plus
  `coverage_allow` from every hole is shaded as "no hole near" and its area reported.

Config (JSON; relative paths resolve against the config file's folder, `${VAR}` is expanded):

    {
      "name": "CHANNEL rock support", "title": "Channel Walls - Rock Dowel and Drain As-builts",
      "subtitle": "As-built shots to Dec 3",
      "alignment": "design/CHANNEL.rxl", "alignment_label": "CHANNEL CL",
      "csv": ["asb/*DOWEL*.csv", "asb/*DRAIN*.csv"],       # oldest first: later shots replace earlier re-shots
      "columns": ["P", "N", "E", "Z", "code"],
      "code_aliases": {"DRIAN": "DRAIN"},
      "kinds": [
        {"name": "Dowel", "codes": ["DOWEL*"], "types": ["D", ""], "grid": [2.0, 2.0], "highlight": ["*BENT*"]},
        {"name": "Drain", "codes": ["DRAIN*"], "types": ["DR"], "grid": [3.0, 3.0], "coverage": false}
      ],
      "duplicate_radius": 0.30,
      "name_pattern": null,                                # default: "W 85 D7", "E 100 DR2", "W 085-3", "E 100 D1A"
      "side_letters": {"L": "W", "R": "E"},                # name letter expected on each side (optional)
      "bay": {"length": 5.0, "named_by": {"L": "start", "R": "end"}, "tolerance": 0.25},
      "column_gap": 0.5, "row_band": 0.5, "coverage_allow": 0.2,
      "exposed": {"csv": ["scans/*.csv"], "columns": ["N", "E", "Z"], "radius": 0.75},   # or {"down_to": 204.0}
      "stations": null, "elevation_range": null, "sheet_length": 40.0,
      "record": {"csv": "record/W085-W115.csv", "name_column": "Dowel ID", "kind": "Dowel"},
      "offset_sides": ["West", "East"],
      "notes": ["Spec ...: dowels 2 m x 2 m, +/-50 mm location."],
      "signature": {"checked_by": "", "date": "today"}, "logo": null, "project": null
    }

Holes flagged CHECK (with the reason): name in the wrong bay, name letter on the wrong wall, the same name at two
places, code not recognised, off the ends of the alignment. Nothing is moved or renamed: the master keeps the
names as shot, with the codes cleaned.
"""
import csv
import fnmatch
import math
import os
import re
from collections import defaultdict

import numpy as np

from rxlkit.roadxml import Corridor
from rxlkit.stations import fmt_sta

from .blastcheck import section
from .stocheck import (BORDER, EXCL_C, INK, LIGHT_BG, NAVY, OK_C, PAGE_H, PAGE_W, RULE, SLATE, _csv_paths,
                       _notes_and_signature, _page_axes, _text, _writable, load_config)
from .volreport import _resolve_path, add_header_footer, load_site

DEFAULT_PATTERN = r"^(?P<letter>[A-Za-z]+)\s*0*(?P<bay>\d+)\s*[-_ ]?\s*(?P<type>[A-Za-z]{0,3}?)\s*0*(?P<num>\d+)" \
                  r"(?P<suf>[A-Za-z]?)$"
DEFAULT_KINDS = [
    {"name": "Dowel", "codes": ["DOWEL*"], "types": ["D"], "grid": [2.0, 2.0], "highlight": ["*BENT*"]},
    {"name": "Drain", "codes": ["DRAIN*"], "types": ["DR"], "grid": [3.0, 3.0], "coverage": False},
]
KIND_COLOURS = ["#0891B2", "#CA8A04", "#7C3AED", "#059669", "#DB2777"]
HIGHLIGHT_C, FLAG_C, GAP_C = "#EA580C", "#C026D3", "#FECACA"
CHECK_BG, CHECK_FG = "#FEF3C7", "#92400E"
CELL = 0.25                                    # m, coverage grid in the unrolled view


# ---------------------------------------------------------------- reading and cleaning

def _num(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def clean_name(s):
    return " ".join(str(s).split())


def clean_code(s, aliases=None):
    """Upper case, doubled spaces and trailing slashes / backslashes dropped, aliases applied (also inside codes:
    'DRIAN 2' -> 'DRAIN 2')."""
    c = " ".join(str(s).replace("\\", " ").replace("/", " ").split()).upper()
    for bad, good in (aliases or {}).items():
        c = re.sub(rf"\b{re.escape(bad.upper())}\b", good.upper(), c)
    return c


def name_key(s):
    """Name for matching across files and records: letter and number runs joined by dots, upper case, numbers
    without leading zeros. 'W 085-1', 'W85-1' and 'w 85 1' all give 'W.85.1'."""
    parts = re.findall(r"[A-Za-z]+|\d+", str(s).upper())
    return ".".join(str(int(p)) if p.isdigit() else p for p in parts)


def parse_name(name, pattern):
    m = re.match(pattern, name)
    if not m:
        return None
    g = m.groupdict()
    return dict(letter=(g.get("letter") or "").upper(), bay=int(g["bay"]) if g.get("bay") else None,
                type=(g.get("type") or "").upper(), num=int(g["num"]) if g.get("num") else None,
                suf=(g.get("suf") or "").upper())


def _kind_of(code, parsed, kinds):
    """(kind index or None, how): by code wildcard first, then by the name's type letters."""
    for k, kd in enumerate(kinds):
        if code and any(fnmatch.fnmatchcase(code, p.upper()) for p in kd.get("codes") or []):
            return k, "code"
    if parsed is not None:
        for k, kd in enumerate(kinds):
            if parsed["type"] in [t.upper() for t in kd.get("types") or []] and (parsed["type"] or not code):
                return k, "name"
    return None, None


def read_points(paths, columns=("P", "N", "E", "Z", "code")):
    """[{name, n, e, z, raw_code, source, row}]; rows without numeric N / E (headers, junk) are skipped."""
    cols = [c.lower() for c in columns]
    out = []
    for path in paths:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            for i, row in enumerate(csv.reader(fh), 1):
                if not row or not "".join(row).strip() or row[0].lstrip().startswith("#"):
                    continue
                rec = {c: (row[k].strip() if k < len(row) else "") for k, c in enumerate(cols)}
                n, e, z = _num(rec.get("n")), _num(rec.get("e")), _num(rec.get("z"))
                if n is None or e is None:
                    continue
                out.append(dict(name=clean_name(rec.get("p") or f"row{i}"), n=n, e=e, z=z,
                                raw_code=rec.get("code", ""), source=os.path.basename(path), row=i))
    return out


# ---------------------------------------------------------------- geometry helpers

def wall_band(cor, sta, side):
    """(toe El, top El, face length per m of elevation) of the design wall on `side` at `sta`, or None."""
    try:
        _, walls = section(cor, sta, side)
    except Exception:
        return None
    if not walls:
        return None
    lo = min(a[1] for a, b in walls)
    hi = max(b[1] for a, b in walls)
    dz = sum(b[1] - a[1] for a, b in walls)
    ln = sum(float(np.hypot(*(b - a))) for a, b in walls)
    return lo, hi, (ln / dz if dz > 0 else 1.0)


def _columns(stas, gap):
    """Chain sorted stations into columns: labels (same order as input)."""
    order = np.argsort(stas)
    lab = np.empty(len(stas), int)
    c = -1
    prev = None
    for i in order:
        if prev is None or stas[i] - prev > gap:
            c += 1
        lab[i] = c
        prev = stas[i]
    return lab


def bay_range(bay, side, cfg):
    b = cfg.get("bay") or {}
    L = float(b.get("length", 5.0))
    by = (b.get("named_by") or {}).get(side, "start")
    return (bay, bay + L) if by == "start" else (bay - L, bay)


# ---------------------------------------------------------------- compute

def compute(cfg):
    base = cfg["_base"]
    path = _resolve_path(cfg.get("alignment"), base, required="alignment")
    cor = Corridor.load(path)
    aln = cor.alignment
    kinds = cfg.get("kinds") or DEFAULT_KINDS
    pattern = cfg.get("name_pattern") or DEFAULT_PATTERN
    aliases = cfg.get("code_aliases") or {}
    sources = _csv_paths(cfg)
    raw = read_points(sources, cfg.get("columns") or ["P", "N", "E", "Z", "code"])
    if not raw:
        raise ValueError("no points read from " + ", ".join(sources))

    # clean, classify, station
    n = np.array([p["n"] for p in raw]); e = np.array([p["e"] for p in raw])
    sta, off = aln.station_offset(n, e)
    lo_s, hi_s = aln.start, aln.end
    for p, s, o in zip(raw, sta, off):
        p.update(sta=float(s), off=float(o), side="L" if o < 0 else "R", flags=[], info=[])
        p["code"] = clean_code(p["raw_code"], aliases)
        p["parsed"] = parse_name(p["name"], pattern)
        k, how = _kind_of(p["code"], p["parsed"], kinds)
        p["kind_i"] = k
        p["kind"] = kinds[k]["name"] if k is not None else "?"
        if k is None:
            p["flags"].append(f"code {p['code'] or '(blank)'} not recognised")
        elif how == "name":
            p["info"].append(f"code {p['code'] or '(blank)'}: kind from the name")
        if p["code"] != p["raw_code"].strip() and p["raw_code"].strip():
            p["info"].append(f"code was {p['raw_code'].strip()!r}")
        p["highlight"] = k is not None and any(fnmatch.fnmatchcase(p["code"], h.upper())
                                               for h in kinds[k].get("highlight") or [])
        if s <= lo_s + 1e-6 or s >= hi_s - 1e-6:
            p["flags"].append("off the ends of the alignment")

    # re-shot duplicates: a later point replaces an earlier one of the same kind within the radius
    rad = float(cfg.get("duplicate_radius", 0.30))
    kept, removed = [], []
    for p in raw:
        best, bd = None, rad
        for q in kept:
            if q["kind_i"] != p["kind_i"] or p["z"] is None or q["z"] is None:
                continue
            d = math.dist((p["n"], p["e"], p["z"]), (q["n"], q["e"], q["z"]))
            if d <= bd:
                best, bd = q, d
        if best is not None:
            kept.remove(best)
            removed.append(dict(name=best["name"], source=best["source"], row=best["row"], by=p["name"],
                                by_source=p["source"], dist=bd, n=best["n"], e=best["e"], z=best["z"]))
            p["info"].append(f"replaces {best['name']} ({best['source']}, {bd:.2f} m)")
        kept.append(p)
    pts = kept

    # same name at two places
    byname = defaultdict(list)
    for p in pts:
        byname[name_key(p["name"])].append(p)
    for group in byname.values():
        if len(group) > 1:
            for p in group:
                others = ", ".join(f"{q['source']} row {q['row']}" for q in group if q is not p)
                p["flags"].append(f"name also used at {others}")

    # name letter vs side
    letters = cfg.get("side_letters") or {}
    for p in pts:
        want = (letters.get(p["side"]) or "").upper()
        if want and p["parsed"] and p["parsed"]["letter"] != want:
            p["flags"].append(f"named {p['parsed']['letter']} but on the {_side_name(cfg, p['side'])} wall")

    # bay names, by column
    gap = float(cfg.get("column_gap", 0.5))
    bcfg = cfg.get("bay")
    if bcfg:
        tol = float(bcfg.get("tolerance", 0.25))
        for side in ("L", "R"):
            for k in range(len(kinds)):
                grp = [p for p in pts if p["side"] == side and p["kind_i"] == k and p["parsed"]
                       and p["parsed"]["bay"] is not None]
                if not grp:
                    continue
                lab = _columns(np.array([p["sta"] for p in grp]), gap)
                mean = {c: float(np.mean([p["sta"] for p, l in zip(grp, lab) if l == c])) for c in set(lab)}
                for p, l in zip(grp, lab):
                    a, b = bay_range(p["parsed"]["bay"], side, cfg)
                    out = max(a - mean[l], mean[l] - b, 0.0)
                    p["col_sta"] = mean[l]
                    if out > tol:
                        p["flags"].append(f"column at {fmt_sta(mean[l], 2)} is {out:.2f} m outside bay "
                                          f"{fmt_sta(a, 0)}-{fmt_sta(b, 0)}")

    # spacing, along the row and up the column, along the face
    face_k = {}
    for side in ("L", "R"):
        ss = [p["sta"] for p in pts if p["side"] == side]
        bands = [wall_band(cor, s, side) for s in np.linspace(min(ss), max(ss), 9)] if ss else []
        ks = [b[2] for b in bands if b]
        face_k[side] = float(np.median(ks)) if ks else 1.0
    row_band = float(cfg.get("row_band", 0.5))
    for p in pts:
        p["along"] = p["up"] = None
        if p["z"] is None or p["kind_i"] is None:
            continue
        for q in pts:
            if q is p or q["kind_i"] != p["kind_i"] or q["side"] != p["side"] or q["z"] is None:
                continue
            ds, dz = abs(q["sta"] - p["sta"]), abs(q["z"] - p["z"])
            if dz <= row_band and ds > gap / 2:
                d = math.hypot(ds, abs(q["off"] - p["off"]))
                p["along"] = d if p["along"] is None else min(p["along"], d)
            if ds <= gap and dz > row_band / 2:
                d = math.hypot(dz, abs(q["off"] - p["off"]))
                p["up"] = d if p["up"] is None else min(p["up"], d)

    for p in pts:
        p["status"] = "CHECK" if p["flags"] else "OK"

    # missing numbers per bay
    bays = defaultdict(list)
    for p in pts:
        if p["parsed"] and p["parsed"]["bay"] is not None and p["kind_i"] is not None:
            bays[(p["side"], p["parsed"]["letter"], p["parsed"]["bay"], p["kind_i"])].append(p)
    bay_rows = []
    for (side, letter, bay, k), grp in sorted(bays.items(), key=lambda kv: (kv[0][0], kv[0][3], kv[0][2])):
        nums = {p["parsed"]["num"] for p in grp if p["parsed"]["num"] is not None}
        missing = sorted(set(range(1, max(nums) + 1)) - nums) if nums else []
        zs = sorted(p["z"] for p in grp if p["z"] is not None)
        rows = _rows(zs, row_band)
        bay_rows.append(dict(side=side, letter=letter, bay=bay, kind=kinds[k]["name"], count=len(grp),
                             added=sum(1 for p in grp if p["parsed"]["suf"]), rows=rows, missing=missing,
                             flagged=sum(1 for p in grp if p["status"] == "CHECK"),
                             highlight=sum(1 for p in grp if p["highlight"]),
                             sta=(min(p["sta"] for p in grp), max(p["sta"] for p in grp))))

    res = dict(alignment=path, corridor=cor, kinds=kinds, sources=sources, points=pts, removed=removed,
               bays=bay_rows, face_k=face_k, read=len(raw))
    res["coverage"] = coverage(cfg, res)
    res["stats"] = _stats(res)
    res["record"] = compare_record(cfg, res) if cfg.get("record") else None
    pts.sort(key=lambda p: (p["side"], p["kind_i"] if p["kind_i"] is not None else 99, p["sta"], -(p["z"] or 0)))
    return res


def _rows(zs, band):
    """Row elevations (mean of each run of elevations within `band`), top first."""
    rows, cur = [], []
    for z in zs:
        if cur and z - cur[-1] > band:
            rows.append(float(np.mean(cur)))
            cur = []
        cur.append(z)
    if cur:
        rows.append(float(np.mean(cur)))
    return rows[::-1]


def _exposed_points(cfg, cor):
    ex = cfg.get("exposed") or {}
    if not ex.get("csv"):
        return None
    paths = _csv_paths({"csv": ex["csv"], "_base": cfg["_base"]})
    pts = read_points(paths, ex.get("columns") or ["N", "E", "Z"])
    if not pts:
        return None
    n = np.array([p["n"] for p in pts]); e = np.array([p["e"] for p in pts]); z = np.array([p["z"] for p in pts])
    s, o = cor.alignment.station_offset(n, e)
    return np.column_stack([s, o, z])


def coverage(cfg, res):
    """Per side and covered kind: grid of the exposed design wall in (station, El), the 'no hole near' cells, and
    their areas (face area, m2). Returns {(side, kind_i): dict}."""
    from scipy.spatial import cKDTree
    cor = res["corridor"]
    pts = res["points"]
    allow = float(cfg.get("coverage_allow", 0.2))
    ex = cfg.get("exposed") or {}
    scan = _exposed_points(cfg, cor)
    out = {}
    for k, kd in enumerate(res["kinds"]):
        if not kd.get("grid") or kd.get("coverage") is False:
            continue
        ga, gu = (float(kd["grid"][0]), float(kd["grid"][1])) if isinstance(kd["grid"], (list, tuple)) \
            else (float(kd["grid"]),) * 2
        reach = math.hypot(ga, gu) / 2 + allow
        for side in ("L", "R"):
            H = [p for p in pts if p["side"] == side and p["kind_i"] == k and p["z"] is not None]
            if not H:
                continue
            fk = res["face_k"][side]
            st = cfg.get("stations")
            s0, s1 = (float(st[0]), float(st[1])) if st else (min(p["sta"] for p in H) - ga / 2,
                                                              max(p["sta"] for p in H) + ga / 2)
            s0, s1 = max(s0, cor.alignment.start), min(s1, cor.alignment.end)
            S = np.arange(s0 + CELL / 2, s1, CELL)
            band = [wall_band(cor, s, side) for s in S]
            zlo = [b[0] for b in band if b]
            zhi = [b[1] for b in band if b]
            if not zlo:
                continue
            er = cfg.get("elevation_range")
            z0 = float(er[0]) if er else min(zlo)
            z1 = float(er[1]) if er else max(zhi)
            Z = np.arange(z0 + CELL / 2, z1, CELL)
            SS, ZZ = np.meshgrid(S, Z)
            wall = np.zeros(SS.shape, bool)
            for j, b in enumerate(band):
                if b:
                    wall[:, j] = (Z + CELL / 2 >= b[0]) & (Z - CELL / 2 <= b[1])   # any overlap; sheets clip
            if scan is not None:
                sel = scan[(scan[:, 1] < 0) == (side == "L")]
                if len(sel):
                    tr = cKDTree(np.column_stack([sel[:, 0], sel[:, 2]]))
                    d, _ = tr.query(np.column_stack([SS.ravel(), ZZ.ravel()]))
                    exposed = (d <= float(ex.get("radius", 0.75))).reshape(SS.shape)
                else:
                    exposed = np.zeros(SS.shape, bool)
                how = f"within {float(ex.get('radius', 0.75)):.2f} m of the exposed-face scan points"
            else:
                down = ex.get("down_to")
                down = float(down) if down is not None else min(p["z"] for p in H) - gu / 2
                exposed = ZZ + CELL / 2 >= down
                how = (f"down to EL {down:.2f}" + ("" if ex.get("down_to") is not None
                                                   else f" (half a grid below the lowest {kd['name'].lower()})"))
            region = wall & exposed
            tr = cKDTree(np.column_stack([[p["sta"] for p in H], [p["z"] * fk for p in H]]))
            d, _ = tr.query(np.column_stack([SS.ravel(), ZZ.ravel() * fk]))
            gapm = region & (d.reshape(SS.shape) > reach)
            cell_area = CELL * CELL * fk
            out[(side, k)] = dict(S=S, Z=Z, region=region, gap=gapm, reach=reach, how=how,
                                  wall_area=float(region.sum() * cell_area), gap_area=float(gapm.sum() * cell_area),
                                  stations=(s0, s1))
    return out


def gap_area_between(cov, a, b):
    m = (cov["S"] >= a) & (cov["S"] < b)
    return float(cov["gap"][:, m].sum() * CELL * CELL)


def _q(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None
    return float(np.median(v)), float(np.percentile(v, 10)), float(np.percentile(v, 90))


def _stats(res):
    out = []
    for side in ("L", "R"):
        for k, kd in enumerate(res["kinds"]):
            H = [p for p in res["points"] if p["side"] == side and p["kind_i"] == k]
            if not H:
                continue
            cov = res["coverage"].get((side, k))
            out.append(dict(side=side, kind=kd["name"], k=k, count=len(H),
                            sta=(min(p["sta"] for p in H), max(p["sta"] for p in H)),
                            z=(min(p["z"] for p in H if p["z"] is not None),
                               max(p["z"] for p in H if p["z"] is not None)),
                            along=_q([p["along"] for p in H]), up=_q([p["up"] for p in H]), grid=kd.get("grid"),
                            highlight=sum(1 for p in H if p["highlight"]),
                            flagged=sum(1 for p in H if p["status"] == "CHECK"),
                            gap_area=cov["gap_area"] if cov else None, wall_area=cov["wall_area"] if cov else None,
                            how=cov["how"] if cov else None))
    unk = [p for p in res["points"] if p["kind_i"] is None]
    if unk:
        out.append(dict(side="-", kind="?", k=None, count=len(unk), sta=None, z=None, along=None, up=None,
                        grid=None, highlight=0, flagged=len(unk), gap_area=None, wall_area=None, how=None))
    return out


def compare_record(cfg, res):
    """Installer's completion record vs the as-builts, matched by name. Returns dict(matched, not_shot, not_on_record)."""
    rc = cfg["record"]
    path = _resolve_path(rc.get("csv"), cfg["_base"], required="record.csv")
    col = rc.get("name_column", 0)
    names = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    if isinstance(col, str):
        hdr = next((i for i, r in enumerate(rows) if col in [c.strip() for c in r]), None)
        if hdr is None:
            raise ValueError(f"{path}: no column named {col!r}")
        ci = [c.strip() for c in rows[hdr]].index(col)
        rows = rows[hdr + 1:]
    else:
        ci = int(col)
    for r in rows:
        if ci < len(r) and r[ci].strip():
            names.append((clean_name(r[ci]), r))
    pattern = cfg.get("name_pattern") or DEFAULT_PATTERN
    kind = rc.get("kind")
    shot = {name_key(p["name"]): p for p in res["points"] if kind is None or p["kind"] == kind}
    rec_keys = {name_key(nm) for nm, _ in names}
    rec_bays = set()
    for nm, _ in names:
        pp = parse_name(nm, pattern)
        if pp and pp["bay"] is not None:
            rec_bays.add((pp["letter"], pp["bay"]))
    matched, not_shot = [], []
    for nm, r in names:
        p = shot.get(name_key(nm))
        (matched if p else not_shot).append(dict(name=nm, point=p, row=r))
    not_on = [p for key, p in shot.items() if key not in rec_keys and p["parsed"]
              and (p["parsed"]["letter"], p["parsed"]["bay"]) in rec_bays]
    not_on.sort(key=lambda p: (p["sta"], -(p["z"] or 0)))
    return dict(source=os.path.basename(path), records=len(names), matched=matched, not_shot=not_shot,
                not_on_record=not_on, bays=sorted(rec_bays))


# ---------------------------------------------------------------- text

def _side_name(cfg, side):
    names = cfg.get("offset_sides") or ["Left", "Right"]
    return {"L": names[0], "R": names[1]}.get(side, side)


def _qtxt(q):
    return "-" if q is None else f"{q[0]:.2f} ({q[1]:.2f}-{q[2]:.2f})"


def _grid_txt(g):
    if not g:
        return "-"
    g = g if isinstance(g, (list, tuple)) else [g, g]
    return f"{float(g[0]):g} x {float(g[1]):g}"


def summary(res):
    pts = res["points"]
    return dict(read=res["read"], kept=len(pts), removed=len(res["removed"]),
                by_kind={kd["name"]: sum(1 for p in pts if p["kind_i"] == k) for k, kd in enumerate(res["kinds"])},
                flagged=sum(1 for p in pts if p["status"] == "CHECK"),
                highlight=sum(1 for p in pts if p["highlight"]),
                missing=sum(len(b["missing"]) for b in res["bays"]),
                gap_area=sum(s["gap_area"] or 0 for s in res["stats"]),
                record=None if not res["record"] else dict(records=res["record"]["records"],
                                                            matched=len(res["record"]["matched"]),
                                                            not_shot=len(res["record"]["not_shot"]),
                                                            not_on_record=len(res["record"]["not_on_record"])))


def format_summary(sm, res, cfg):
    lines = [f"{sm['read']} shots read, {sm['removed']} re-shot duplicates removed, {sm['kept']} in the master: "
             + ", ".join(f"{v} {k.lower()}" for k, v in sm["by_kind"].items() if v)]
    for s in res["stats"]:
        if s["k"] is None:
            lines.append(f"  {s['count']} with an unrecognised code")
            continue
        t = (f"  {_side_name(cfg, s['side'])} {s['kind'].lower()}s: {s['count']}, {fmt_sta(s['sta'][0], 1)} to "
             f"{fmt_sta(s['sta'][1], 1)}; spacing along {_qtxt(s['along'])} m, up {_qtxt(s['up'])} m "
             f"(design {_grid_txt(s['grid'])})")
        if s["gap_area"] is not None:
            t += f"; {s['gap_area']:.0f} m2 of {s['wall_area']:.0f} m2 exposed wall with no hole near"
        lines.append(t)
    lines.append(f"{sm['flagged']} flagged to check, {sm['missing']} missing numbers in the bays"
                 + (f", {sm['highlight']} highlighted codes" if sm["highlight"] else ""))
    if sm["record"]:
        r = sm["record"]
        lines.append(f"Record: {r['records']} rows, {r['matched']} matched, {r['not_shot']} not in the as-builts, "
                     f"{r['not_on_record']} as-built in the record's bays but not on it")
    return "\n".join(lines)


# ---------------------------------------------------------------- PDF

def _colour(k):
    return KIND_COLOURS[k % len(KIND_COLOURS)] if k is not None else EXCL_C


def _title(ax, cfg, suffix=""):
    _text(ax, 0.5, 10.50, (cfg.get("title") or "Rock Support As-builts") + suffix, 13.0, NAVY, "bold")
    if cfg.get("subtitle"):
        _text(ax, 0.5, 10.22, cfg["subtitle"], 8.6, INK, "bold")
    ax.plot([0.5, 16.5], [10.0, 10.0], color=NAVY, lw=1.4)


ROW_H = 0.205


def _table(ax, cols, rows, x0, top, status_col=None):
    """cols: [(name, width, align)]; rows: lists of strings. Returns the bottom y."""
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
            if k == status_col and txt == "CHECK":
                ax.add_patch(mp.Rectangle((cx + 0.04, y1 - ROW_H + 0.022), w - 0.08, ROW_H - 0.044, fc=CHECK_BG,
                                          ec="none"))
                col, wt = CHECK_FG, "bold"
            lim = int(w * 19.5)
            txt = txt if len(txt) <= lim else txt[:lim - 1] + "..."
            tx = cx + 0.05 if al == "left" else (cx + w - 0.05 if al == "right" else cx + w / 2)
            _text(ax, tx, y1 - ROW_H / 2, txt, 6.4, col, wt, ha=al, va="center")
            cx += w
    bot = top - 0.26 - len(rows) * ROW_H
    ax.add_patch(mp.Rectangle((x0, bot), W, top - bot, fc="none", ec=NAVY, lw=0.8))
    return bot


STAT_COLS = [("Wall", 0.8, "left"), ("Kind", 0.8, "left"), ("Count", 0.55, "right"), ("Stations", 1.55, "left"),
             ("Elevations", 1.2, "left"), ("Along row, m: median (10-90 %)", 2.2, "left"),
             ("Up wall, m: median (10-90 %)", 2.2, "left"), ("Design", 0.75, "center"),
             ("No hole near (m2)", 1.3, "right"), ("Exposed wall (m2)", 1.25, "right"), ("Flagged", 0.65, "right"),
             ("Highlighted", 0.8, "right")]
BAY_COLS = [("Wall", 0.7, "left"), ("Bay", 0.55, "left"), ("Kind", 0.6, "left"), ("Shot", 0.45, "right"),
            ("Rows (El, top first)", 2.6, "left"), ("Missing numbers", 1.85, "left"), ("Flag", 0.45, "right")]
FLAG_COLS = [("Point", 1.0, "left"), ("Kind", 0.6, "left"), ("Station", 0.75, "right"), ("El", 0.7, "right"),
             ("Source", 2.2, "left"), ("Reason", 2.75, "left")]


def _stat_rows(res, cfg):
    rows = []
    for s in res["stats"]:
        rows.append([_side_name(cfg, s["side"]), s["kind"], str(s["count"]),
                     "-" if s["sta"] is None else f"{fmt_sta(s['sta'][0], 1)} to {fmt_sta(s['sta'][1], 1)}",
                     "-" if s["z"] is None else f"{s['z'][0]:.1f} to {s['z'][1]:.1f}",
                     _qtxt(s["along"]), _qtxt(s["up"]), _grid_txt(s["grid"]),
                     "-" if s["gap_area"] is None else f"{s['gap_area']:.0f}",
                     "-" if s["wall_area"] is None else f"{s['wall_area']:.0f}", str(s["flagged"]),
                     str(s["highlight"])])
    return rows


def _bay_rows(res, cfg):
    return [[_side_name(cfg, b["side"]), f"{b['letter']} {b['bay']}", b["kind"], str(b["count"]),
             ", ".join(f"{z:.1f}" for z in b["rows"]),
             ", ".join(str(m) for m in b["missing"]) or "-", str(b["flagged"]) if b["flagged"] else ""]
            for b in res["bays"]]


def _flag_rows(res):
    return [[p["name"], p["kind"], fmt_sta(p["sta"], 2), "-" if p["z"] is None else f"{p['z']:.2f}",
             f"{p['source']} row {p['row']}", f] for p in res["points"] for f in p["flags"]]


def _summary_page(pdf, cfg, res, sm):
    import matplotlib.patches as mp
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    ax = _page_axes(fig)
    _title(ax, cfg, " - summary")
    cov_how = sorted({s["how"] for s in res["stats"] if s["how"]})
    lines = [
        ("As-builts:", ", ".join(os.path.basename(p) for p in res["sources"])),
        ("Design:", f"{cfg.get('alignment_label') or os.path.basename(res['alignment'])}  "
                    f"({os.path.basename(res['alignment'])}; design wall = template segments steeper than 1:1)"),
        ("Re-shots:", f"a later shot within {float(cfg.get('duplicate_radius', 0.30)):.2f} m of an earlier one of the "
                      f"same kind replaces it ({len(res['removed'])} removed)"),
        ("Coverage:", "exposed wall " + ("; ".join(cov_how) if cov_how else "-") + "; shaded where no hole is within "
                      "half the design grid diagonal + " + f"{float(cfg.get('coverage_allow', 0.2)):.2f} m"),
        ("Spacing:", "nearest hole of the same kind in the same row (along) and the same column (up), measured "
                     "along the face; side from the offset (- " + _side_name(cfg, "L") + ", + "
                     + _side_name(cfg, "R") + ")"),
    ]
    top, h = 9.90, 1.15
    ax.add_patch(mp.FancyBboxPatch((0.5, top - h), 16.0, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                   fc=LIGHT_BG, ec=BORDER, lw=0.8))
    for i, (k, v) in enumerate(lines):
        y = top - 0.12 - i * 0.205
        _text(ax, 0.62, y, k, 7.2, NAVY, "bold")
        _text(ax, 1.60, y, v[:235], 7.0)

    cards = [("IN THE MASTER", f"{sm['kept']}", ", ".join(f"{v} {k.lower()}" for k, v in sm["by_kind"].items() if v)),
             ("RE-SHOTS REMOVED", f"{sm['removed']}", f"of {sm['read']} shots read"),
             ("NO HOLE NEAR (m2)", f"{sm['gap_area']:.0f}", "exposed wall, all walls"),
             ("MISSING NUMBERS", f"{sm['missing']}", "gaps in each bay's sequence"),
             ("TO CHECK", f"{sm['flagged']}", "names, codes, sides"
              + (f"; {sm['highlight']} highlighted" if sm["highlight"] else ""))]
    if sm["record"]:
        r = sm["record"]
        cards.append(("COMPLETION RECORD", f"{r['matched']} / {r['records']}",
                      f"{r['not_on_record']} shot, not on it; {r['not_shot']} not shot"))
    ctop, ch, gap = 8.55, 0.66, 0.12
    w = (16.0 - gap * (len(cards) - 1)) / len(cards)
    for i, (lbl, val, sub) in enumerate(cards):
        x = 0.5 + i * (w + gap)
        warn = (lbl == "TO CHECK" and sm["flagged"]) or (lbl == "NO HOLE NEAR (m2)" and sm["gap_area"] >= 1)
        ax.add_patch(mp.FancyBboxPatch((x, ctop - ch), w, ch, boxstyle="round,pad=0.01,rounding_size=0.04",
                                       fc=CHECK_BG if warn else "white", ec=CHECK_FG if warn else BORDER, lw=0.9))
        _text(ax, x + w / 2, ctop - 0.09, lbl, 6.4, SLATE, "bold", ha="center")
        _text(ax, x + w / 2, ctop - 0.27, val, 10.0, CHECK_FG if warn else NAVY, "bold", ha="center")
        _text(ax, x + w / 2, ctop - 0.50, sub[:60], 6.2, SLATE, ha="center")

    _text(ax, 0.5, 7.62, "By wall and kind", 8.6, NAVY, "bold")
    bot = _table(ax, STAT_COLS, _stat_rows(res, cfg), 0.5, 7.42)
    y = bot - 0.35
    brows, frows = _bay_rows(res, cfg), _flag_rows(res)
    room = int((y - 0.26 - 0.95) / ROW_H)           # bays run down to the footer
    _text(ax, 0.5, y + 0.2, "By bay", 8.6, NAVY, "bold")
    if brows:
        bot = _table(ax, BAY_COLS, brows[:room], 0.5, y, status_col=None)
        if len(brows) > room:
            _text(ax, 0.5, bot - 0.08, f"{len(brows) - room} more bays on the next pages and in the Excel workbook",
                  6.8, SLATE)
    fx = 0.5 + sum(c[1] for c in BAY_COLS) + 0.3
    froom = int((y - 0.26 - 2.35) / ROW_H)          # flags stop above the notes and signature
    _text(ax, fx, y + 0.2, "To check", 8.6, NAVY, "bold")
    if frows:
        fb = _table(ax, FLAG_COLS, frows[:froom], fx, y)
        if len(frows) > froom:
            _text(ax, fx, fb - 0.08, f"{len(frows) - froom} more on the next pages and in the Excel workbook", 6.8,
                  SLATE)
    else:
        _text(ax, fx, y, "Nothing flagged.", 7.2, OK_C, "bold")
    _notes_and_signature(ax, cfg, 2.0, fx, 16.5)
    pdf.savefig(fig)
    plt.close(fig)
    rest_b, rest_f = brows[room:], frows[froom:]
    per = int((9.85 - 0.26 - 0.6) / ROW_H)
    while rest_b or rest_f:
        fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        ax = _page_axes(fig)
        _title(ax, cfg, " - bays and flags (continued)")
        if rest_b:
            _table(ax, BAY_COLS, rest_b[:per], 0.5, 9.75)
        if rest_f:
            _table(ax, FLAG_COLS, rest_f[:per], fx, 9.75)
        rest_b, rest_f = rest_b[per:], rest_f[per:]
        pdf.savefig(fig)
        plt.close(fig)


def _record_page(pdf, cfg, res):
    import matplotlib.pyplot as plt
    rc = res["record"]
    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    ax = _page_axes(fig)
    _title(ax, cfg, " - completion record")
    _text(ax, 0.5, 9.80, f"{rc['source']}: {rc['records']} rows, {len(rc['matched'])} matched to an as-built by "
                         f"name. Bays on the record: " + ", ".join(f"{a} {b}" for a, b in rc["bays"]), 7.6, INK)
    cols = [("Point", 1.1, "left"), ("Station", 0.8, "right"), ("El", 0.7, "right"), ("Code", 1.2, "left"),
            ("Source", 2.4, "left")]
    per = int((9.3 - 0.26 - 0.6) / ROW_H)
    _text(ax, 0.5, 9.45, f"Shot, in the record's bays, not on the record ({len(rc['not_on_record'])})", 8.4, NAVY,
          "bold")
    rows = [[p["name"], fmt_sta(p["sta"], 2), "-" if p["z"] is None else f"{p['z']:.2f}", p["code"],
             p["source"]] for p in rc["not_on_record"]]
    if rows:
        b = _table(ax, cols, rows[:per], 0.5, 9.25)
        if len(rows) > per:
            _text(ax, 0.5, b - 0.08, f"{len(rows) - per} more in the Excel workbook", 6.8, SLATE)
    x2 = 0.5 + sum(c[1] for c in cols) + 0.6
    _text(ax, x2, 9.45, f"On the record, no as-built of that name ({len(rc['not_shot'])})", 8.4, NAVY, "bold")
    rows2 = [[m["name"], " | ".join(c.strip() for c in m["row"] if c.strip())] for m in rc["not_shot"]]
    if rows2:
        _table(ax, [("Point", 1.1, "left"), ("Record row", 6.2, "left")], rows2[:per], x2, 9.25)
    pdf.savefig(fig)
    plt.close(fig)


def _windows(cfg, res, side):
    H = [p for p in res["points"] if p["side"] == side]
    if not H:
        return []
    L = float(cfg.get("sheet_length", 40.0))
    st = cfg.get("stations")
    s0, s1 = (float(st[0]), float(st[1])) if st else (min(p["sta"] for p in H), max(p["sta"] for p in H))
    step = float((cfg.get("bay") or {}).get("length", 5.0))
    a = math.floor(s0 / step) * step
    out = []
    while a < s1:
        if any(a <= p["sta"] < a + L for p in H) or any(
                c["gap"][:, (c["S"] >= a) & (c["S"] < a + L)].any()
                for (sd, _), c in res["coverage"].items() if sd == side):
            out.append((a, a + L))
        a += L
    return out


def _wall_page(pdf, cfg, res, side, s0, s1):
    import matplotlib.pyplot as plt
    from .labels import place_labels, text_size
    cor = res["corridor"]
    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    pax = _page_axes(fig)
    _title(pax, cfg, f" - {_side_name(cfg, side)} wall {fmt_sta(s0, 0)} to {fmt_sta(s1, 0)}")
    H = [p for p in res["points"] if p["side"] == side and s0 <= p["sta"] < s1 and p["z"] is not None]
    S = np.linspace(s0, s1, int((s1 - s0) / 0.25) + 1)
    bands = [wall_band(cor, s, side) for s in S]
    lo = [b[0] if b else np.nan for b in bands]
    hi = [b[1] if b else np.nan for b in bands]
    er = cfg.get("elevation_range")
    zs = [p["z"] for p in H] + [v for v in lo + hi if np.isfinite(v)]
    z0, z1 = (float(er[0]), float(er[1])) if er else (min(zs) - 1.0, max(zs) + 1.0)
    rect = (0.6, 1.25, 15.8, 8.15)
    ax = fig.add_axes([rect[0] / PAGE_W, rect[1] / PAGE_H, rect[2] / PAGE_W, rect[3] / PAGE_H])
    ax.set_facecolor("#FAFBFD")
    ax.set_xlim(s0, s1)
    ax.set_ylim(z0, z1)
    ax.set_aspect("equal", adjustable="box")
    # as seen from the centreline: the right wall reads with stations decreasing to the right
    if side == "R":
        ax.invert_xaxis()
    import matplotlib.patches as mp
    ok = np.isfinite(lo) & np.isfinite(hi)
    clip = mp.Polygon(np.column_stack([np.r_[S[ok], S[ok][::-1]], np.r_[np.array(lo)[ok], np.array(hi)[ok][::-1]]]),
                      closed=True, fc="none", ec="none", transform=ax.transData) if ok.any() else None
    for (sd, k), c in res["coverage"].items():
        if sd != side:
            continue
        m = (c["S"] >= s0 - CELL) & (c["S"] <= s1 + CELL)
        if not m.any():
            continue
        ext = [c["S"][m][0] - CELL / 2, c["S"][m][-1] + CELL / 2, c["Z"][0] - CELL / 2, c["Z"][-1] + CELL / 2]
        reg = np.where(c["region"][:, m], 1.0, np.nan)
        g = np.where(c["gap"][:, m], 1.0, np.nan)
        for img, colour, zo in ((reg, "#E2E8F0", 0), (g, GAP_C, 1)):
            im = ax.imshow(img, extent=ext, origin="lower", cmap=_flat(colour), alpha=0.9, zorder=zo,
                           aspect="auto", interpolation="nearest")
            if clip is not None:
                im.set_clip_path(clip)
    pad = 0.4                                   # holes on a sheet edge stay whole
    ax.set_xlim(s1 + pad, s0 - pad) if side == "R" else ax.set_xlim(s0 - pad, s1 + pad)
    ax.set_ylim(z0, z1)
    ax.plot(S, lo, color="#8B4513", lw=1.1, zorder=2)
    ax.plot(S, hi, color="#8B4513", lw=0.8, ls="--", zorder=2)
    bcfg = cfg.get("bay")
    if bcfg:
        L = float(bcfg.get("length", 5.0))
        for b in np.arange(math.ceil(s0 / L) * L, s1 + 1e-9, L):
            ax.axvline(b, color="#94A3B8", lw=0.6, ls=":", zorder=1)
        names = sorted({(p["parsed"]["letter"], p["parsed"]["bay"]) for p in H if p["parsed"]
                        and p["parsed"]["bay"] is not None})
        for letter, bay in names:
            a, b = bay_range(bay, side, cfg)
            if s0 <= (a + b) / 2 <= s1:
                ax.text((a + b) / 2, z1 - 0.15, f"{letter} {bay}", ha="center", va="top", fontsize=7.0,
                        color=NAVY, fontweight="bold", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=BORDER, lw=0.4))
    for p in H:
        col = HIGHLIGHT_C if p["highlight"] else _colour(p["kind_i"])
        mk = "s" if (p["kind_i"] or 0) % 2 else "o"
        ax.scatter(p["sta"], p["z"], s=22, marker=mk, fc=col, ec=FLAG_C if p["status"] == "CHECK" else INK,
                   lw=1.4 if p["status"] == "CHECK" else 0.5, zorder=4)
    fig.canvas.draw()
    to_pt = 72.0 / fig.dpi
    order = sorted(range(len(H)), key=lambda i: (H[i]["status"] != "CHECK", not H[i]["highlight"], H[i]["sta"]))
    xy = ax.transData.transform(np.array([(H[i]["sta"], H[i]["z"]) for i in order], float).reshape(-1, 2)) * to_pt
    sizes = [text_size(_label(H[i], cfg), 5.4) for i in order]
    bb = ax.get_window_extent()
    placed = place_labels(xy, sizes, (bb.x0 * to_pt, bb.y0 * to_pt, bb.x1 * to_pt, bb.y1 * to_pt - 14),
                          marker=3.0, rings=(9.0, 14.0, 20.0, 28.0)) if len(H) else []
    for pl in placed:
        p = H[order[pl.i]]
        col = FLAG_C if p["status"] == "CHECK" else (HIGHLIGHT_C if p["highlight"] else INK)
        ax.annotate(_label(p, cfg), (p["sta"], p["z"]), xytext=(pl.cx - xy[pl.i, 0], pl.cy - xy[pl.i, 1]),
                    textcoords="offset points", fontsize=5.4, ha="center", va="center", zorder=6, color=col,
                    fontweight="bold" if p["status"] == "CHECK" else "normal",
                    arrowprops=None if not pl.leader else dict(arrowstyle="-", color="0.45", lw=0.4, shrinkA=0,
                                                                shrinkB=2))
    step = 5.0 if s1 - s0 <= 60 else 10.0
    ticks = np.arange(math.ceil(s0 / step) * step, s1 + 1e-9, step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt_sta(t, 0) for t in ticks], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylabel("Elevation (m)", fontsize=7.5)
    ax.grid(True, color="#E2E8F0", lw=0.4, zorder=0)
    ax.set_title(f"{_side_name(cfg, side)} wall seen from the centreline (station along "
                 f"{cfg.get('alignment_label') or 'the alignment'}, true scale)", fontsize=9, fontweight="bold",
                 color=NAVY, pad=4, loc="left")
    handles = []
    for k, kd in enumerate(res["kinds"]):
        if any(p["kind_i"] == k for p in H):
            handles.append(plt.Line2D([0], [0], marker="s" if k % 2 else "o", color="none", mfc=_colour(k), mec=INK,
                                      ms=5, label=kd["name"]))
    if any(p["highlight"] for p in H):
        handles.append(plt.Line2D([0], [0], marker="o", color="none", mfc=HIGHLIGHT_C, mec=INK, ms=5,
                                  label="highlighted code (" + ", ".join(sorted({p["code"] for p in H
                                                                                if p["highlight"]}))[:40] + ")"))
    if any(p["status"] == "CHECK" for p in H):
        handles.append(plt.Line2D([0], [0], marker="o", color="none", mfc="white", mec=FLAG_C, mew=1.4, ms=5,
                                  label="to check (see summary)"))
    handles += [plt.Line2D([0], [0], color="#8B4513", lw=1.1, label="design wall toe"),
                plt.Line2D([0], [0], color="#8B4513", lw=0.8, ls="--", label="design wall top")]
    if any(sd == side for sd, _ in res["coverage"]):
        handles += [mp.Patch(fc="#E2E8F0", ec="none", label="exposed design wall"),
                    mp.Patch(fc=GAP_C, ec="none", label="no hole near")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=6.0, frameon=False,
              ncol=len(handles), borderaxespad=0.2, handletextpad=0.4, columnspacing=1.2)
    # window stats
    parts = []
    for k, kd in enumerate(res["kinds"]):
        n = sum(1 for p in H if p["kind_i"] == k)
        if n:
            c = res["coverage"].get((side, k))
            parts.append(f"{n} {kd['name'].lower()}s" + (f", {gap_area_between(c, s0, s1) * res['face_k'][side]:.0f}"
                                                          f" m2 with no hole near" if c else ""))
    if len(placed) < len(H):
        parts.append(f"{len(H) - len(placed)} labels left off for space (all in the Excel workbook)")
    _text(pax, 0.6, 0.86, "This sheet: " + "; ".join(parts), 7.2, INK, "bold")
    pdf.savefig(fig)
    plt.close(fig)


def _label(p, cfg):
    """Short label: the name without its wall letter and bay when the bay is drawn ('D7'), else the full name."""
    if cfg.get("bay") and p["parsed"] and p["parsed"]["num"] is not None:
        return f"{p['parsed']['type']}{p['parsed']['num']}{p['parsed']['suf']}" if p["parsed"]["type"] \
            else f"{p['parsed']['num']}{p['parsed']['suf']}"
    return p["name"]


def _flat(colour):
    from matplotlib.colors import ListedColormap
    return ListedColormap([colour])


def write_pdf(path, cfg, res):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    from matplotlib.backends.backend_pdf import PdfPages
    sm = summary(res)
    with PdfPages(path) as pdf:
        _summary_page(pdf, cfg, res, sm)
        for side in ("L", "R"):
            for s0, s1 in _windows(cfg, res, side):
                _wall_page(pdf, cfg, res, side, s0, s1)
        if res["record"]:
            _record_page(pdf, cfg, res)


# ---------------------------------------------------------------- Excel / CSV

def write_excel(path, cfg, res):
    from sheetwrap.xlsx import Col, write_xlsx
    r3 = lambda v: None if v is None else round(float(v), 3) + 0.0
    pts = res["points"]
    sheets = {
        "Master": {"title": cfg.get("title") or "Rock Support As-builts",
                   "subtitle": f"Design: {cfg.get('alignment_label') or os.path.basename(res['alignment'])}",
                   "columns": [Col("Point", "text"), Col("Northing", "0.000"), Col("Easting", "0.000"),
                               Col("Elevation", "0.000"), Col("Code", "text"), Col("Kind", "text"),
                               Col("Wall", "text"), Col("Station", "station"), Col("Offset (m)", "signed"),
                               Col("Bay", "text"), Col("Number", "0"), Col("Along row (m)", "0.00"),
                               Col("Up wall (m)", "0.00"), Col("Status", "text"), Col("Flags", "text"),
                               Col("Notes", "text"), Col("Source", "text"), Col("Row", "0")],
                   "rows": [[p["name"], r3(p["n"]), r3(p["e"]), r3(p["z"]), p["code"], p["kind"],
                             _side_name(cfg, p["side"]), r3(p["sta"]), r3(p["off"]),
                             f"{p['parsed']['letter']} {p['parsed']['bay']}" if p["parsed"] and p["parsed"]["bay"]
                             is not None else "", p["parsed"]["num"] if p["parsed"] else None, r3(p["along"]),
                             r3(p["up"]), p["status"], "; ".join(p["flags"]), "; ".join(p["info"]), p["source"],
                             p["row"]] for p in pts],
                   "notes": ["Side comes from the offset (- left, + right of the alignment). Along / up = distance to "
                             "the nearest hole of the same kind in the same row / column, along the face."]
                   + list(cfg.get("notes") or [])},
        "By wall": {"title": "By wall and kind", "subtitle": "Spacing: median (10-90 %)",
                    "columns": [Col(n, "text") for n, _, _ in STAT_COLS], "rows": _stat_rows(res, cfg)},
        "By bay": {"title": "By bay", "subtitle": "Rows = mean elevation of each row; missing = gaps in the sequence",
                   "columns": [Col(n, "text") for n, _, _ in BAY_COLS], "rows": _bay_rows(res, cfg)},
        "To check": {"title": "Flagged points", "subtitle": "Confirm with the installer / the field crew",
                     "columns": [Col(n, "text") for n, _, _ in FLAG_COLS], "rows": _flag_rows(res)},
        "Re-shots removed": {"title": "Earlier shots replaced by a later re-shot",
                             "subtitle": f"Within {float(cfg.get('duplicate_radius', 0.30)):.2f} m, same kind",
                             "columns": [Col("Point", "text"), Col("Source", "text"), Col("Row", "0"),
                                         Col("Replaced by", "text"), Col("In", "text"), Col("Apart (m)", "0.000"),
                                         Col("Northing", "0.000"), Col("Easting", "0.000"), Col("Elevation", "0.000")],
                             "rows": [[r["name"], r["source"], r["row"], r["by"], r["by_source"], r3(r["dist"]),
                                       r3(r["n"]), r3(r["e"]), r3(r["z"])] for r in res["removed"]]},
    }
    if res["record"]:
        rc = res["record"]
        sheets["Record"] = {
            "title": f"Completion record {rc['source']} vs as-builts",
            "subtitle": f"{rc['records']} rows, {len(rc['matched'])} matched by name",
            "columns": [Col("Point", "text"), Col("Result", "text"), Col("Station", "station"), Col("El", "0.000"),
                        Col("Record row", "text")],
            "rows": [[m["name"], "matched", r3(m["point"]["sta"]), r3(m["point"]["z"]),
                      " | ".join(c.strip() for c in m["row"])] for m in rc["matched"]]
            + [[m["name"], "not in the as-builts", None, None, " | ".join(c.strip() for c in m["row"])]
               for m in rc["not_shot"]]
            + [[p["name"], "as-built, not on the record", r3(p["sta"]), r3(p["z"]), ""] for p in rc["not_on_record"]]}
    write_xlsx(path, sheets)


def write_master_csv(path, res):
    """P,N,E,Z,code, no header (TBC import), duplicates removed, codes cleaned."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for p in sorted(res["points"], key=lambda p: (p["side"], p["sta"], -(p["z"] or 0))):
            w.writerow([p["name"], f"{p['n']:.3f}", f"{p['e']:.3f}", "" if p["z"] is None else f"{p['z']:.3f}",
                        p["code"]])


def run(config, out_dir, name=None):
    """Build the PDF, XLSX and master CSV. Returns (summary dict, {kind: path}, res)."""
    cfg = load_config(config)
    res = compute(cfg)
    os.makedirs(out_dir, exist_ok=True)
    stem = name or cfg.get("name") or "Rock support as-builts"
    paths = {"pdf": _writable(os.path.join(out_dir, stem + ".pdf")),
             "xlsx": _writable(os.path.join(out_dir, stem + ".xlsx")),
             "csv": _writable(os.path.join(out_dir, stem + " master.csv"))}
    write_pdf(paths["pdf"], cfg, res)
    site, site_dir = load_site(cfg["_base"])
    logo = _resolve_path(cfg["logo"], cfg["_base"]) if "logo" in cfg else _resolve_path(site.get("logo"), site_dir)
    add_header_footer(paths["pdf"], logo_path=logo, project=cfg.get("project") or site.get("project", ""))
    write_excel(paths["xlsx"], cfg, res)
    write_master_csv(paths["csv"], res)
    return summary(res), paths, res
