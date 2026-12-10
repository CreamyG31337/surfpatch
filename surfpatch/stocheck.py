"""Station / offset / delta-elevation check of field shots against a design along an alignment (.rxl).

Every shot is projected onto the alignment (station, offset + right), given a design elevation, and checked
against a vertical tolerance. Writes an 11x17 landscape PDF (summary, KPI strip, table, plan view, dEl-by-station
chart, notes, review/signature box), an Excel workbook (checked + excluded shots) and a PNEZD CSV of the shots used.

Typical uses: trench bottom / bedding / subgrade grade checks, conduit or pipe invert checks, pre-pour checks of a
slab along a corridor.

Config (JSON; relative paths resolve against the config file's folder, `${VAR}` is expanded):

    {
      "name": "TRENCH 26-101 Sta-Off-dEl",            # output file stem (PDF, XLSX, "<name> Points.csv")
      "title": "Trench Bottom - Station, Offset & dEl Check",
      "subtitle": "Inspection / drawing reference line",
      "alignment": "design/TRENCH CL.rxl",           # RoadXML with horizontal + vertical alignment,
        # or a LandXML .xml alignment (its design profile = first <ProfAlign>, or "profile_name")
      "alignment_name": null,                       # LandXML only: which <Alignment> if the file has several
      "profile_name": null,                         # LandXML only: which <ProfAlign> to use
      "alignment_label": "TRENCH CL",               # optional; default the file name
      "csv": ["field/26-101 TRENCH.csv"],           # one or more, wildcards allowed
      "order": "PNEZD",                             # headerless CSV column order
      "design": {"profile_offset": -0.720,          # design = alignment profile + offset (m)
                 "label": "Design trench bottom = profile - 0.720 m (570 conc. + 150 bedding)"},
        # or {"surface": "design/BOTTOM.xml", "surface_name": null, "offset": 0.0, "label": "..."}
      "tolerance": {"plus": 0.150, "minus": 0.150, "label": "Spec 5.5 excavation +/-150 mm"},
        # or a number: +/- that many metres
      "codes": ["BOB", "SE"],                       # keep only these field codes (first word, any case); [] = all
      "code_labels": {"BOB": "Trench Bottom", "SE": "CL Spot"},
      "exclude_ids": {"26-101-005": "Pull-box corner shot"},   # or a list of ids
      "exclude_above": 0.150,                       # shots more than this above design are not this surface (m)
      "exclude_below": null,                        # ... or more than this below
      "station_range": [20.0, 45.0],                # optional
      "max_offset": 3.0,                            # optional, |offset| limit (m)
      "marks": [{"station": 30.0, "label": "PB01"}],     # vertical marks (structures, bends)
      "offset_sides": ["NW", "SE"],                 # optional names for - / + offset in the conventions line
      "notes": ["Governing tolerance: ...", "..."],
      "signature": {"checked_by": "ABC", "date": "today", "label": "Survey Manager Digital Signature"},
        # false = no review box; omitted = box with blank 'Checked by' / 'Date'
      "logo": null, "project": null                 # default: site.toml (logo, project)
    }

dEl = surveyed - design (+ high / cut remaining, - low / over-excavated). Shots beyond either end of the alignment,
or with no design elevation (off the design TIN), are listed as excluded with the reason, never silently dropped.
"""
import csv
import datetime as dt
import glob
import json
import os
from pathlib import Path

import numpy as np

from rxlkit.roadxml import Corridor
from rxlkit.stations import fmt_sta

from . import io, maputil
from .volreport import _resolve_path, add_header_footer, load_site

NAVY, SLATE, INK = "#1B365D", "#4A5568", "#1A202C"
LIGHT_BG, BORDER, RULE = "#F4F6F9", "#CBD5E0", "#E2E8F0"
OK_C, NEAR_C, HIGH_C, LOW_C, EXCL_C = "#16A34A", "#0D9488", "#DC2626", "#7C3AED", "#94A3B8"
PASS_BG, PASS_FG, FAIL_BG, FAIL_FG = "#D4EDDA", "#155724", "#F8D7DA", "#721C24"
MARKERS = "os^Dv<>p*h"
PAGE_W, PAGE_H = 17.0, 11.0          # 11x17 landscape (the survey-deliverable default)
END_TOL = 0.01                       # m along the alignment past an end before a shot counts as beyond it


# ---------------------------------------------------------------- config

def load_config(path_or_dict):
    """Config dict with `_base` (folder that relative paths resolve against)."""
    if isinstance(path_or_dict, dict):
        cfg = dict(path_or_dict)
        cfg.setdefault("_base", os.getcwd())
        return cfg
    p = Path(path_or_dict).resolve()
    cfg = json.loads(p.read_text(encoding="utf-8-sig"))
    cfg["_base"] = str(p.parent)
    return cfg


def tolerance(cfg):
    """(minus, plus, label) in metres; minus and plus are both positive numbers."""
    t = cfg.get("tolerance", 0.05)
    if isinstance(t, (int, float)):
        return float(t), float(t), f"+/-{t * 1000:.0f} mm"
    plus, minus = float(t.get("plus", t.get("minus", 0.05))), float(t.get("minus", t.get("plus", 0.05)))
    label = t.get("label") or (f"+/-{plus * 1000:.0f} mm" if plus == minus
                               else f"+{plus * 1000:.0f} / -{minus * 1000:.0f} mm")
    return minus, plus, label


def _csv_paths(cfg):
    pats = cfg.get("csv") or []
    if isinstance(pats, str):
        pats = [pats]
    out = []
    for p in pats:
        full = _resolve_path(p, cfg["_base"], required="csv")
        hits = sorted(glob.glob(full))
        if not hits and not os.path.exists(full):
            raise FileNotFoundError(f"no file matches {full}")
        out += hits or [full]
    if not out:
        raise ValueError("config: 'csv' is missing")
    return out


def _code_key(code):
    return (code or "").strip().split(" ")[0].upper()


def short_ids(ids):
    """Point ids without their shared prefix, cut back to a separator ('26-101-TR-002' -> '002')."""
    ids = [str(i) for i in ids]
    if len(ids) < 2:
        return ids
    pre = os.path.commonprefix(ids)
    cut = max(pre.rfind(c) for c in "-_ .") + 1
    out = [i[cut:] or i for i in ids]
    return out if len(set(out)) == len(set(ids)) else ids


# ---------------------------------------------------------------- compute

def _design_fn(cfg, corridor):
    d = cfg.get("design") or {}
    if d.get("surface"):
        from rxlkit.landxml import read_surface
        from .compare import Sampler
        s = read_surface(_resolve_path(d["surface"], cfg["_base"], required="design.surface"), d.get("surface_name"))
        samp, off = Sampler(s.points, s.faces), float(d.get("offset", 0.0))
        label = d.get("label") or f"Design = {s.name}" + (f" {off:+.3f} m" if off else "")
        return (lambda sta, n, e: samp(e, n) + off), label, "surface"
    prof = corridor.profile
    if prof is None:
        raise ValueError("the alignment has no vertical profile; give design.surface instead")
    off = float(d.get("profile_offset", 0.0))
    label = d.get("label") or ("Design = alignment profile" + (f" {off:+.3f} m" if off else ""))
    lo, hi = prof.grades()[0][0], prof.grades()[-1][0]

    def design(sta, n, e):  # NaN (-> "no design") where the profile does not reach
        return np.asarray([prof.elevation(s) if lo - 1e-6 <= s <= hi + 1e-6 else np.nan for s in sta], float) + off
    return design, label, "profile"


def load_centreline(cfg):
    """(path, object with .alignment and .profile) from an .rxl corridor or a LandXML .xml alignment."""
    path = _resolve_path(cfg.get("alignment"), cfg["_base"], required="alignment")
    if os.path.splitext(path)[1].lower() != ".xml":
        return path, Corridor.load(path)
    from types import SimpleNamespace
    from rxlkit.landxml import read_alignment
    aln = read_alignment(path, cfg.get("alignment_name"))
    profiles = getattr(aln, "profiles", [])  # older rxlkit: no profiles read
    want = cfg.get("profile_name")
    if want is not None:
        profiles = [p for p in profiles if p.name == want]
        if not profiles:
            raise ValueError(f"{path}: no design profile named {want!r} on alignment {aln.name!r}")
    return path, SimpleNamespace(alignment=aln, profile=profiles[0] if profiles else None)


def status_text(dz, minus, plus):
    if -minus - 1e-9 <= dz <= plus + 1e-9:
        return "PASS"
    return f"FAIL ({round(dz * 1000):+d} mm)"


def point_colour(dz, minus, plus):
    """Plan/chart colour: within half the tolerance, near the limit, high (over), low (under)."""
    if dz > plus + 1e-9:
        return HIGH_C
    if dz < -minus - 1e-9:
        return LOW_C
    lim = plus if dz >= 0 else minus
    return OK_C if abs(dz) <= lim / 2 else NEAR_C


def compute(cfg):
    """Read, project, design, filter. Returns dict with corridor, included, excluded (lists of row dicts),
    design_label, design_mode, tolerance (minus, plus, label), sources."""
    paths = _csv_paths(cfg)
    shots = io.read_shots_many(paths, order=cfg.get("order", "PNEZD"))
    rxl, corridor = load_centreline(cfg)
    aln = corridor.alignment
    design, design_label, mode = _design_fn(cfg, corridor)
    minus, plus, tol_label = tolerance(cfg)

    N, E, Z = shots.points[:, 0], shots.points[:, 1], shots.points[:, 2]
    sta, off = (np.atleast_1d(v) for v in aln.station_offset(N, E)) if len(N) else (np.zeros(0), np.zeros(0))
    n0, e0, az = aln.at(sta) if len(N) else (np.zeros(0),) * 3
    along = (N - n0) * np.cos(az) + (E - e0) * np.sin(az)       # non-zero only past an end (station clipped)
    des = np.asarray(design(sta, N, E), float) if len(N) else np.zeros(0)
    dz = Z - des

    codes = {_code_key(c) for c in cfg.get("codes") or []}
    labels = {_code_key(k): v for k, v in (cfg.get("code_labels") or {}).items()}
    ex_ids = cfg.get("exclude_ids") or {}
    if isinstance(ex_ids, list):
        ex_ids = {i: "Excluded by id" for i in ex_ids}
    s_rng = cfg.get("station_range")
    max_off = cfg.get("max_offset")
    above, below = cfg.get("exclude_above"), cfg.get("exclude_below")

    included, excluded = [], []
    for i in range(len(N)):
        k = _code_key(shots.code[i])
        r = {"id": shots.name[i], "code": shots.code[i], "label": labels.get(k, shots.code[i]),
             "n": float(N[i]), "e": float(E[i]), "z": float(Z[i]), "sta": float(sta[i]), "off": float(off[i]),
             "des": float(des[i]), "dz": float(dz[i]), "source": os.path.basename(shots.source[i])}
        reason = None
        if r["id"] in ex_ids:
            reason = ex_ids[r["id"]]
        elif codes and k not in codes:
            reason = f"Code {shots.code[i] or '(none)'} not checked"
        elif abs(along[i]) > END_TOL:
            reason = f"Beyond alignment {'start' if along[i] < 0 else 'end'} ({abs(along[i]):.2f} m)"
        elif s_rng and not (s_rng[0] <= r["sta"] <= s_rng[1]):
            reason = "Outside station range"
        elif max_off is not None and abs(r["off"]) > max_off:
            reason = f"Offset over {max_off:g} m"
        elif not np.isfinite(r["dz"]):
            reason = "No design elevation (off design surface)"
        elif above is not None and r["dz"] > above:
            reason = f"More than {above * 1000:.0f} mm above design (other surface)"
        elif below is not None and r["dz"] < -below:
            reason = f"More than {below * 1000:.0f} mm below design (other surface)"
        if reason:
            r["reason"] = reason
            excluded.append(r)
        else:
            r["status"] = status_text(r["dz"], minus, plus)
            r["colour"] = point_colour(r["dz"], minus, plus)
            included.append(r)
    included.sort(key=lambda r: (round(r["sta"], 3), r["off"]))
    excluded.sort(key=lambda r: (round(r["sta"], 3), r["off"]))
    for r, s in zip(included, short_ids([r["id"] for r in included])):
        r["short"] = s
    return {"corridor": corridor, "included": included, "excluded": excluded, "design_label": design_label,
            "design_mode": mode, "tolerance": (minus, plus, tol_label), "sources": paths, "alignment": rxl}


def summary(res):
    inc = res["included"]
    minus, plus, _ = res["tolerance"]
    out = {"checked": len(inc), "excluded": len(res["excluded"]),
           "passed": sum(r["status"] == "PASS" for r in inc)}
    out["high"] = sum(r["dz"] > plus + 1e-9 for r in inc)
    out["low"] = sum(r["dz"] < -minus - 1e-9 for r in inc)
    if inc:
        dz = np.array([r["dz"] for r in inc])
        out.update(sta_min=min(r["sta"] for r in inc), sta_max=max(r["sta"] for r in inc),
                   dz_min=float(dz.min()), dz_median=float(np.median(dz)), dz_max=float(dz.max()),
                   dz_mean=float(dz.mean()))
    return out


# ---------------------------------------------------------------- PDF

def sgn(v, dec=3):
    """Signed number without a negative zero: -0.0004 -> '+0.000'."""
    r = round(float(v), dec) + 0.0
    return f"{r:+.{dec}f}"


def mm(v):
    return f"{round(float(v) * 1000) + 0:+d}"


def _text(ax, x, y, s, size=7.0, color=INK, weight="normal", **kw):
    kw.setdefault("va", "top")
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, **kw)


COLS = [  # name, width (in), align, key
    ("Point ID", 1.25, "left", "id"), ("Feature", 1.05, "left", "label"), ("Station", 0.82, "right", "sta"),
    ("Offset\n(m)", 0.66, "right", "off"), ("Surveyed\nEl (m)", 0.80, "right", "z"),
    ("Design\nEl (m)", 0.80, "right", "des"), ("dEl\n(m)", 0.68, "right", "dz"), ("dEl\n(mm)", 0.54, "right", "mm"),
    ("Status", 1.20, "center", "status"),
]
TABLE_W = sum(c[1] for c in COLS)    # 7.80 in
HDR_H, ROW_H = 0.34, 0.215


def _cell(r, key):
    if key == "sta":
        return fmt_sta(r["sta"], 2)
    if key == "off":
        return sgn(r["off"])
    if key in ("z", "des"):
        return f"{r[key]:.3f}"
    if key == "dz":
        return sgn(r["dz"])
    if key == "mm":
        return mm(r["dz"])
    return str(r[key])


def _table(ax, rows, x0, top):
    """Draw a table of rows starting at (x0, top) in page inches. Returns the bottom y."""
    import matplotlib.patches as mp
    ax.add_patch(mp.Rectangle((x0, top - HDR_H), TABLE_W, HDR_H, fc=NAVY, ec=NAVY, lw=0.6))
    cx = x0
    for name, w, al, _ in COLS:
        tx = cx + 0.06 if al == "left" else (cx + w - 0.06 if al == "right" else cx + w / 2)
        _text(ax, tx, top - HDR_H / 2, name, 7.0, "white", "bold", ha=al, va="center")
        cx += w
    for i, r in enumerate(rows):
        y1 = top - HDR_H - i * ROW_H
        ym = y1 - ROW_H / 2
        if i % 2:
            ax.add_patch(mp.Rectangle((x0, y1 - ROW_H), TABLE_W, ROW_H, fc="#F8FAFC", ec="none"))
        ax.plot([x0, x0 + TABLE_W], [y1 - ROW_H] * 2, color=RULE, lw=0.45)
        ok = r["status"] == "PASS"
        cx = x0
        for name, w, al, key in COLS:
            col, wt = INK, "bold" if key == "id" else "normal"
            if key == "status":
                ax.add_patch(mp.Rectangle((cx + 0.04, y1 - ROW_H + 0.025), w - 0.08, ROW_H - 0.05,
                                          fc=PASS_BG if ok else FAIL_BG, ec="none"))
                col, wt = (PASS_FG if ok else FAIL_FG), "bold"
            elif key in ("dz", "mm"):
                col, wt = (PASS_FG if ok else FAIL_FG), "bold" if key == "dz" else "normal"
            tx = cx + 0.06 if al == "left" else (cx + w - 0.06 if al == "right" else cx + w / 2)
            _text(ax, tx, ym, _cell(r, key), 6.9, col, wt, ha=al, va="center")
            cx += w
    bot = top - HDR_H - len(rows) * ROW_H
    ax.add_patch(mp.Rectangle((x0, bot), TABLE_W, top - bot, fc="none", ec=NAVY, lw=0.8))
    return bot


def _page_axes(fig):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(0, PAGE_H)
    ax.axis("off")
    return ax


def _title(ax, cfg, suffix=""):
    _text(ax, 0.5, 10.50, (cfg.get("title") or "Station, Offset & dEl Check") + suffix, 13.0, NAVY, "bold")
    if cfg.get("subtitle"):
        _text(ax, 0.5, 10.22, cfg["subtitle"], 8.6, INK, "bold")
    ax.plot([0.5, 16.5], [10.0, 10.0], color=NAVY, lw=1.4)


def _summary_block(ax, cfg, res, sm):
    import matplotlib.patches as mp
    minus, plus, tol_label = res["tolerance"]
    side = cfg.get("offset_sides") or ["Left", "Right"]
    by_label = {}
    for r in res["included"]:
        by_label[r["label"]] = by_label.get(r["label"], 0) + 1
    mix = ", ".join(f"{n} {k}" for k, n in by_label.items())
    top, h = 9.90, 0.98
    ax.add_patch(mp.FancyBboxPatch((0.5, top - h), 16.0, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                   fc=LIGHT_BG, ec=BORDER, lw=0.8))
    srcs = ", ".join(os.path.basename(p) for p in res["sources"])
    rows = [
        [("Field data:", srcs), ("Alignment:", cfg.get("alignment_label") or os.path.basename(res["alignment"]))],
        [("Design:", res["design_label"]), ("Tolerance:", tol_label)],
        [("Shots:", f"{sm['checked']} checked ({mix})" if mix else "none checked"),
         ("Excluded:", f"{sm['excluded']} (listed in the Excel workbook with the reason)")],
        [("Conventions:", f"dEl = surveyed - design (+ high / cut remaining, - low / over-excavated);  "
                          f"offset - {side[0]}, + {side[1]}"), None],
    ]
    for i, pair in enumerate(rows):
        y = top - 0.12 - i * 0.215
        for j, kv in enumerate(pair):
            if kv is None:
                continue
            x = 0.62 + j * 8.3
            _text(ax, x, y, kv[0], 7.2, NAVY, "bold")
            _text(ax, x + 0.95, y, kv[1], 7.0)


def _kpis(ax, res, sm):
    import matplotlib.patches as mp
    minus, plus, tol_label = res["tolerance"]
    n = sm["checked"]
    allok = n > 0 and sm["passed"] == n
    if n:
        cards = [
            ("SHOTS CHECKED", f"{n}", f"{sm['excluded']} excluded"),
            ("STATION RANGE", f"{fmt_sta(sm['sta_min'], 1)} - {fmt_sta(sm['sta_max'], 1)}",
             f"length {sm['sta_max'] - sm['sta_min']:.1f} m"),
            ("LOWEST dEl", f"{sgn(sm['dz_min'])} m", f"{mm(sm['dz_min'])} mm"),
            ("MEDIAN dEl", f"{sgn(sm['dz_median'])} m", f"mean {sgn(sm['dz_mean'])} m"),
            ("HIGHEST dEl", f"{sgn(sm['dz_max'])} m", f"{mm(sm['dz_max'])} mm"),
            (f"TOLERANCE {tol_label}"[:40], f"{sm['passed']} / {n} PASS",
             "all within tolerance" if allok else f"{sm['high']} high, {sm['low']} low"),
        ]
    else:
        cards = [("SHOTS CHECKED", "0", f"{sm['excluded']} excluded")]
    top, h, gap = 8.80, 0.66, 0.12
    w = (16.0 - gap * (len(cards) - 1)) / len(cards)
    for i, (lbl, val, sub) in enumerate(cards):
        x = 0.5 + i * (w + gap)
        last = i == len(cards) - 1 and n
        fc, ec, vc = ("white", BORDER, NAVY)
        if last:
            fc, ec, vc = ("#ECFDF5", OK_C, PASS_FG) if allok else ("#FEF2F2", HIGH_C, FAIL_FG)
        ax.add_patch(mp.FancyBboxPatch((x, top - h), w, h, boxstyle="round,pad=0.01,rounding_size=0.04",
                                       fc=fc, ec=ec, lw=0.9))
        _text(ax, x + w / 2, top - 0.09, lbl, 6.4, SLATE, "bold", ha="center")
        _text(ax, x + w / 2, top - 0.27, val, 10.5, vc, "bold", ha="center")
        _text(ax, x + w / 2, top - 0.50, sub, 6.3, SLATE, ha="center")


def _notes_and_signature(ax, cfg, y_top, x0=0.5, x1=8.3):
    import matplotlib.patches as mp
    sig = cfg.get("signature", {})
    sig_w = 3.0 if sig is not False else 0.0
    notes = cfg.get("notes") or []
    if notes:
        _text(ax, x0, y_top, "Notes & specification references:", 7.3, NAVY, "bold")
        import textwrap
        width = int((x1 - x0 - sig_w - 0.25) * 17)
        y = y_top - 0.17
        for k, line in enumerate(notes):
            for j, part in enumerate(textwrap.wrap(f"{k + 1}. {line}", width, subsequent_indent="   ")):
                _text(ax, x0, y, part, 6.5, SLATE)
                y -= 0.135
    if sig is False:
        return
    sig = sig or {}
    date = sig.get("date", "")
    if date == "today":
        date = dt.date.today().isoformat()
    sx, sh = x1 - sig_w, 1.25
    ax.add_patch(mp.FancyBboxPatch((sx, y_top - sh), sig_w, sh, boxstyle="round,pad=0.02,rounding_size=0.04",
                                   fc=LIGHT_BG, ec=NAVY, lw=0.8))
    _text(ax, sx + 0.1, y_top - 0.08, sig.get("title", "Survey Review & Approval"), 7.2, NAVY, "bold")
    _text(ax, sx + 0.1, y_top - 0.27, f"Checked by:  {sig.get('checked_by') or '________'}      "
                                      f"Date:  {date or '__________'}", 7.0, INK, "bold")
    ax.add_patch(mp.Rectangle((sx + 0.1, y_top - sh + 0.08), sig_w - 0.2, 0.72, fc="white", ec=EXCL_C,
                              lw=0.75, ls="--"))
    _text(ax, sx + 0.16, y_top - sh + 0.75, sig.get("label", "Digital signature"), 5.8, EXCL_C)


def _nice(span, target=5):
    return maputil._nice_step(span, target)


def plan_rotation(cfg, aln, stations):
    """Plan rotation (deg, counter-clockwise) that turns the alignment over `stations` to run left to right.
    Config "plan_rotate": "auto" (default: rotate when the chord is over 10 deg off horizontal), "none", or a number."""
    rot = cfg.get("plan_rotate", "auto")
    if rot in (None, "none", False):
        return 0.0
    if not isinstance(rot, str):
        return float(rot)
    if len(stations) == 0:
        return 0.0
    s0, s1 = min(stations), max(stations)
    if s1 - s0 < 0.5:
        _, _, az = aln.at(s0)
        ang = 90.0 - np.degrees(az)                      # azimuth (from north, clockwise) -> math angle
    else:
        (na, ea, _), (nb, eb, _) = aln.at(s0), aln.at(s1)
        ang = np.degrees(np.arctan2(nb - na, eb - ea))
    rot = -ang
    rot = (rot + 180.0) % 360.0 - 180.0
    return 0.0 if abs(rot) < 10.0 else float(rot)


def _plan(fig, rect, res, cfg):
    """Plan view in page-inch rect (x, y, w, h); rotated so the alignment runs left to right (see plan_rotation)."""
    import matplotlib.pyplot as plt
    from .labels import place_labels, text_size
    inc, exc = res["included"], res["excluded"]
    aln = res["corridor"].alignment
    ax = fig.add_axes([rect[0] / PAGE_W, rect[1] / PAGE_H, rect[2] / PAGE_W, rect[3] / PAGE_H])
    ax.set_facecolor("#FAFBFD")
    shown_exc = [r for r in exc if not r["reason"].startswith(("Code", "Beyond"))]
    pts = inc + shown_exc or exc
    if pts:
        E0, N0 = float(np.mean([r["e"] for r in pts])), float(np.mean([r["n"] for r in pts]))
    else:
        N0, E0, _ = aln.at(aln.start)
    rot = plan_rotation(cfg, aln, [r["sta"] for r in inc])
    if not rot:
        E0 = N0 = 0.0                                    # unrotated: plot true coordinates (grid ticks round)
    c, s_ = np.cos(np.radians(rot)), np.sin(np.radians(rot))

    def T(e, n):
        de, dn = np.asarray(e, float) - E0, np.asarray(n, float) - N0
        return de * c - dn * s_, de * s_ + dn * c

    X, Y = T([r["e"] for r in pts] or [E0], [r["n"] for r in pts] or [N0])
    dx, dy = max(np.ptp(X), 6.0), max(np.ptp(Y), 3.0)
    pad = 0.10 * max(dx, dy) + 1.0
    w_in, h_in = rect[2], rect[3]
    half_x = max(dx / 2 + pad, (dy / 2 + pad) * w_in / h_in)
    half_y = half_x * h_in / w_in
    cx, cy = (X.min() + X.max()) / 2, (Y.min() + Y.max()) / 2
    ax.set_xlim(cx - half_x, cx + half_x)
    ax.set_ylim(cy - half_y, cy + half_y)
    ax.set_aspect("equal", adjustable="box")

    s = np.linspace(aln.start, aln.end, max(200, int((aln.end - aln.start) / 0.25)))
    n_, e_, _ = aln.at(s)
    x_, y_ = T(e_, n_)
    ax.plot(x_, y_, color=NAVY, lw=1.6, zorder=2)
    fixed = []                                           # (x, y, text, kind) placed before the shot labels
    inview = (np.abs(x_ - cx) < half_x) & (np.abs(y_ - cy) < half_y)
    if inview.any():
        s0, s1 = s[inview].min(), s[inview].max()
        step = _nice(s1 - s0, 5)
        tick = 0.012 * 2 * half_x
        for st in np.arange(np.ceil(s0 / step) * step, s1 + 1e-9, step):
            (nl, el), (nr, er) = aln.point(st, -tick), aln.point(st, tick)
            xs, ys = T([el, er], [nl, nr])
            ax.plot(xs, ys, color=NAVY, lw=1.0, zorder=2)
            n0, e0 = aln.point(st, 0.0)
            fixed.append((*T(e0, n0), fmt_sta(st, 0 if step >= 1 else 1), "sta"))
    for mk in cfg.get("marks") or []:
        st = float(mk["station"])
        if aln.start <= st <= aln.end:
            nm, em = aln.point(st, 0.0)
            xm, ym = T(em, nm)
            ax.plot(xm, ym, marker="D", ms=6, mfc="white", mec=NAVY, mew=1.4, zorder=4)
            fixed.insert(0, (xm, ym, f"{mk.get('label', '')} ({fmt_sta(st, 2)})", "mark"))
    if shown_exc:
        xe, ye = T([r["e"] for r in shown_exc], [r["n"] for r in shown_exc])
        ax.scatter(xe, ye, marker="x", s=24, color=EXCL_C, lw=0.9, zorder=3)
    mk_of = {lab: MARKERS[i % len(MARKERS)] for i, lab in enumerate(dict.fromkeys(r["label"] for r in inc))}
    xi, yi = T([r["e"] for r in inc], [r["n"] for r in inc])
    for r, x, y in zip(inc, np.atleast_1d(xi), np.atleast_1d(yi)):
        ax.scatter(x, y, marker=mk_of[r["label"]], s=40, fc=r["colour"], ec=INK, lw=0.6, zorder=5)

    # overlap-free labels: marks, then "<short id> (<dEl mm>)" worst dEl first, then station labels
    order = sorted(range(len(inc)), key=lambda i: -abs(inc[i]["dz"]))
    items = [(x, y, t, k, None) for x, y, t, k in fixed if k == "mark"]
    items += [(float(np.atleast_1d(xi)[i]), float(np.atleast_1d(yi)[i]),
               f"{inc[i]['short']} ({mm(inc[i]['dz'])})", "pt", i) for i in order]
    items += [(x, y, t, k, None) for x, y, t, k in fixed if k == "sta"]
    items += [(float(x), float(y), "", "x", None) for x, y in zip(*T([r["e"] for r in shown_exc],
                                                                       [r["n"] for r in shown_exc]))]
    if items:
        fig.canvas.draw()
        to_pt = 72.0 / fig.dpi
        xy = ax.transData.transform([(it[0], it[1]) for it in items]) * to_pt
        shot_xy = xy[[it[3] == "pt" for it in items]]
        if len(shot_xy):                       # a station label anchored on a shot would block the shot's label
            items = [it for i, it in enumerate(items)
                     if it[3] != "sta" or np.hypot(*(shot_xy - xy[i]).T).min() > 12.0]
        # the centreline as obstacles: unlabelled anchors every ~5 pt along it (placed last, labels not drawn)
        cl = ax.transData.transform(np.c_[x_[inview], y_[inview]]) * to_pt if inview.any() else np.zeros((0, 2))
        if len(cl) > 1:
            seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(cl, axis=0).T))]
            at = np.arange(0.0, seg[-1], 5.0)
            cl_pt = np.c_[np.interp(at, seg, cl[:, 0]), np.interp(at, seg, cl[:, 1])]
            anchors = ax.transData.transform([(it[0], it[1]) for it in items if it[2]]) * to_pt
            if len(anchors):                                 # leave a gap round labelled anchors on the line
                d = np.hypot(*(cl_pt[:, None, :] - anchors[None, :, :]).transpose(2, 0, 1)).min(axis=1)
                cl_pt = cl_pt[d > 12.0]
            cl_pt = cl_pt / to_pt
            cl_data = ax.transData.inverted().transform(cl_pt)
            items += [(float(x), float(y), "", "x", None) for x, y in cl_data]
        xy = ax.transData.transform([(it[0], it[1]) for it in items]) * to_pt
        bb = ax.get_window_extent()
        fs = {"sta": 6.4, "mark": 6.8, "pt": 6.0, "x": 1.0}
        sizes = [text_size(it[2] or "x", fs[it[3]]) if it[2] else (0.1, 0.1) for it in items]
        sizes = [(w + (8 if it[3] != "pt" else 0), h + (4 if it[3] != "pt" else 0)) for (w, h), it in zip(sizes, items)]
        bounds = (bb.x0 * to_pt, bb.y0 * to_pt, bb.x1 * to_pt, bb.y1 * to_pt)
        rings = (10.0, 16.0, 24.0, 34.0, 46.0)
        prio = list(range(len(items)))
        best = None
        for _ in range(4):                     # greedy; retry with the shot labels it missed placed first
            got_p = place_labels(xy[prio], [sizes[i] for i in prio], bounds, marker=4.0, rings=rings)
            for p in got_p:
                p.i = prio[p.i]
            got = {p.i for p in got_p}
            miss = [i for i in range(len(items)) if items[i][3] == "pt" and i not in got]
            if best is None or len(miss) < len(best[1]):
                best = (got_p, miss)
            if not miss:
                break
            prio = [i for i in prio if items[i][3] == "mark"] + miss + \
                   [i for i in prio if i not in miss and items[i][3] != "mark"]
        placed, missing = best
        if missing:
            ax.text(0.5, 0.985, f"{len(missing)} shot label(s) left off for space: see the table",
                    transform=ax.transAxes, fontsize=5.8, color=SLATE, ha="center", va="top")
        for p in placed:
            x, y, text, kind, _ = items[p.i]
            if not text:
                continue
            off = (p.cx - xy[p.i, 0], p.cy - xy[p.i, 1])
            style = dict(fontsize=fs[kind], color=NAVY if kind != "pt" else INK, fontweight="bold", ha="center",
                         va="center", zorder=6 if kind == "pt" else 7)
            if kind != "pt":
                style["bbox"] = dict(boxstyle="round,pad=0.15", fc="white", ec=NAVY if kind == "mark" else BORDER,
                                     lw=0.5)
            ax.annotate(text, (x, y), xytext=off, textcoords="offset points", **style)
            if p.leader:
                ax.annotate("", (x, y), xytext=(p.leader[2] - xy[p.i, 0], p.leader[3] - xy[p.i, 1]),
                            textcoords="offset points", zorder=5,
                            arrowprops=dict(arrowstyle="-", color="0.35", lw=0.45, shrinkA=0, shrinkB=2.5))
    if rot:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.text(0.995, 0.01, f"plan rotated {rot:+.0f} deg; arrow shows grid north", transform=ax.transAxes,
                fontsize=5.8, color=SLATE, ha="right", va="bottom")
    else:
        maputil.coord_grid(ax, xlabel=cfg.get("plan_xlabel", "Easting (m)"),
                           ylabel=cfg.get("plan_ylabel", "Northing (m)"))
    maputil.scale_bar(ax, corner="lower right" if not rot else "lower left")
    maputil.north_arrow(ax, size_in=0.55, corner="upper right", label="", rotation_deg=rot)
    ax.set_title("Plan view - shots labelled with dEl (mm)  [true scale]", fontsize=9.0, fontweight="bold",
                 color=NAVY, pad=5)

    handles = [plt.Line2D([0], [0], color=NAVY, lw=1.6, label=cfg.get("alignment_label") or "Alignment")]
    handles += [plt.Line2D([0], [0], marker=m, color="w", mfc="white", mec=INK, ms=6, label=lab)
                for lab, m in mk_of.items()]
    handles += [plt.Line2D([0], [0], marker="o", color="w", mfc=col, mec=INK, ms=6, label=t) for col, t in
                ((OK_C, "within half tol."), (NEAR_C, "within tol."), (HIGH_C, "high (out)"), (LOW_C, "low (out)"))]
    if shown_exc:
        handles.append(plt.Line2D([0], [0], marker="x", color=EXCL_C, lw=0, ms=6, label=f"excluded ({len(shown_exc)})"))
    ax.legend(handles=handles, loc="upper left", fontsize=6.2, frameon=True, facecolor="white", edgecolor=BORDER,
              ncol=2, framealpha=0.9)
    return ax


def _chart(fig, rect, res, cfg):
    """dEl (mm) by station with the tolerance band."""
    import matplotlib.pyplot as plt
    inc = res["included"]
    minus, plus, tol_label = res["tolerance"]
    ax = fig.add_axes([rect[0] / PAGE_W, rect[1] / PAGE_H, rect[2] / PAGE_W, rect[3] / PAGE_H])
    ax.set_facecolor("#FAFBFD")
    if not inc:
        ax.text(0.5, 0.5, "no shots checked", transform=ax.transAxes, ha="center", va="center", color=SLATE)
        return ax
    st = np.array([r["sta"] for r in inc])
    dz = np.array([r["dz"] for r in inc]) * 1000
    pad = max(1.0, 0.05 * (st.max() - st.min()))
    x0, x1 = st.min() - pad, st.max() + pad
    ax.axhspan(-minus * 1000, plus * 1000, color=PASS_BG, alpha=0.6, zorder=0, label=f"Tolerance {tol_label}")
    ax.axhline(0, color="#8B4513", lw=1.6, zorder=1, label="Design (dEl = 0)")
    for mk in cfg.get("marks") or []:
        s = float(mk["station"])
        if x0 <= s <= x1:
            ax.axvline(s, color=NAVY, ls="-.", lw=0.9, alpha=0.7, zorder=1)
            ax.text(s, 0.98, f" {mk.get('label', '')}", transform=ax.get_xaxis_transform(), fontsize=6.6,
                    color=NAVY, fontweight="bold", va="top")
    mk_of = {lab: MARKERS[i % len(MARKERS)] for i, lab in enumerate(dict.fromkeys(r["label"] for r in inc))}
    for r, d in zip(inc, dz):
        ax.scatter(r["sta"], d, marker=mk_of[r["label"]], s=40, fc=r["colour"], ec=INK, lw=0.6, zorder=4)
    lo, hi = min(dz.min(), -minus * 1000), max(dz.max(), plus * 1000)
    m = 0.15 * (hi - lo)
    ax.set_ylim(lo - m, hi + m)
    ax.set_xlim(x0, x1)
    step = _nice(x1 - x0, 8)
    ticks = np.arange(np.ceil(x0 / step) * step, x1 + 1e-9, step)
    ax.set_xticks(ticks)
    dec = 0 if float(step).is_integer() else (1 if float(step * 10).is_integer() else 2)
    ax.set_xticklabels([fmt_sta(t, dec) for t in ticks], fontsize=7.0)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.grid(True, ls=":", color=BORDER, lw=0.7)
    ax.set_xlabel(f"Station along {cfg.get('alignment_label') or 'the alignment'}", fontsize=7.8, color=SLATE)
    ax.set_ylabel("dEl = surveyed - design (mm)", fontsize=7.8, color=SLATE)
    ax.set_title("dEl by station (+ high, - low)", fontsize=9.0, fontweight="bold", color=NAVY, pad=5)
    hi_r, lo_r = max(inc, key=lambda r: r["dz"]), min(inc, key=lambda r: r["dz"])
    for r, txt, dy in ((hi_r, "highest", 12), (lo_r, "lowest", -14)):
        ax.annotate(f"{txt}: {r['short']} ({mm(r['dz'])})", (r["sta"], r["dz"] * 1000),
                    xytext=(6, dy), textcoords="offset points", fontsize=6.4, fontweight="bold", color=SLATE,
                    arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.6))
    ax.legend(loc="lower right", fontsize=6.4, frameon=True, facecolor="white", edgecolor=BORDER)
    return ax


ROWS_P1 = int((7.86 - HDR_H - 2.15) / ROW_H)        # rows beside the plan on page 1
ROWS_PN = int((9.85 - HDR_H - 0.75) / ROW_H)         # rows per column on continuation pages


def write_pdf(path, cfg, res):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    inc = res["included"]
    sm = summary(res)
    first, rest = inc[:ROWS_P1], inc[ROWS_P1:]
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        ax = _page_axes(fig)
        _title(ax, cfg)
        _summary_block(ax, cfg, res, sm)
        _kpis(ax, res, sm)
        _text(ax, 0.5, 7.98, "Checked shots (by station)", 9.4, NAVY, "bold")
        if rest:
            _text(ax, 8.3, 7.98, f"continued on page 2 ({len(rest)} more)", 6.8, SLATE, ha="right")
        bot = _table(ax, first, 0.5, 7.80) if first else 7.8
        _notes_and_signature(ax, cfg, min(bot - 0.18, 2.05))
        _plan(fig, (9.35, 4.45, 7.1, 3.45), res, cfg)
        _chart(fig, (9.35, 0.95, 7.1, 2.85), res, cfg)
        pdf.savefig(fig)
        plt.close(fig)
        while rest:
            fig = plt.figure(figsize=(PAGE_W, PAGE_H))
            ax = _page_axes(fig)
            _title(ax, cfg, " (continued)")
            for x0 in (0.5, 8.7):
                chunk, rest = rest[:ROWS_PN], rest[ROWS_PN:]
                if chunk:
                    _table(ax, chunk, x0, 9.85)
            pdf.savefig(fig)
            plt.close(fig)


# ---------------------------------------------------------------- Excel / CSV

def write_excel(path, cfg, res):
    from sheetwrap.xlsx import Col, write_xlsx
    minus, plus, tol_label = res["tolerance"]
    common = [Col("Point ID", "text"), Col("Code", "text"), Col("Feature", "text"), Col("Station", "station"),
              Col("Offset (m)", "signed"), Col("Surveyed El (m)", "0.000"), Col("Design El (m)", "0.000"),
              Col("dEl (m)", "signed"), Col("dEl (mm)", "+0;-0;0")]
    tail = [Col("Northing (m)", "0.000"), Col("Easting (m)", "0.000"), Col("Source", "text")]

    def mm3(v):                                      # millimetre values, no float noise in the cells
        return round(float(v), 3) + 0.0 if np.isfinite(v) else None

    def row(r, extra):
        dz = mm3(r["dz"])
        return [r["id"], r["code"], r["label"], mm3(r["sta"]), mm3(r["off"]), mm3(r["z"]), mm3(r["des"]), dz,
                None if dz is None else round(dz * 1000), extra, mm3(r["n"]), mm3(r["e"]), r["source"]]

    sub = (f"Alignment: {cfg.get('alignment_label') or os.path.basename(res['alignment'])}  |  "
           f"{res['design_label']}  |  Tolerance {tol_label}")
    write_xlsx(path, {
        "Checked shots": {"title": cfg.get("title") or "Station, Offset & dEl Check", "subtitle": sub,
                          "columns": common + [Col("Status", "status")] + tail,
                          "rows": [row(r, r["status"]) for r in res["included"]],
                          "notes": ["dEl = surveyed - design (+ high / cut remaining, - low / over-excavated). "
                                    "Offset: - left, + right of the alignment."] + list(cfg.get("notes") or [])},
        "Excluded shots": {"title": "Excluded shots (audit)", "subtitle": sub,
                           "columns": common + [Col("Reason", "text")] + tail,
                           "rows": [row(r, r["reason"]) for r in res["excluded"]]},
    })


def write_points_csv(path, res):
    """Headerless PNEZD of the shots that were checked, original codes kept (re-imports into TBC)."""
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        for r in res["included"]:
            w.writerow([r["id"], f"{r['n']:.3f}", f"{r['e']:.3f}", f"{r['z']:.3f}", r["code"]])


def _writable(path):
    try:
        open(path, "ab").close()
        return path
    except PermissionError:
        root, ext = os.path.splitext(path)
        print(f"  ! {os.path.basename(path)} is open; wrote {os.path.basename(root)} (NEW){ext} instead")
        return f"{root} (NEW){ext}"


def run(config, out_dir, name=None):
    """Build the PDF, XLSX and points CSV. Returns (summary dict, {kind: path})."""
    cfg = load_config(config)
    res = compute(cfg)
    os.makedirs(out_dir, exist_ok=True)
    stem = name or cfg.get("name") or "Sta-Off-dEl Check"
    paths = {"pdf": _writable(os.path.join(out_dir, stem + ".pdf")),
             "xlsx": _writable(os.path.join(out_dir, stem + ".xlsx")),
             "csv": _writable(os.path.join(out_dir, stem + " Points.csv"))}
    write_pdf(paths["pdf"], cfg, res)
    site, site_dir = load_site(cfg["_base"])
    if "logo" in cfg:
        logo = _resolve_path(cfg["logo"], cfg["_base"])
    else:
        logo = _resolve_path(site.get("logo"), site_dir)
    add_header_footer(paths["pdf"], logo_path=logo,
                      project=cfg.get("project") or site.get("project", ""))
    write_excel(paths["xlsx"], cfg, res)
    write_points_csv(paths["csv"], res)
    return summary(res), paths


def format_summary(sm):
    if not sm["checked"]:
        return f"no shots checked ({sm['excluded']} excluded)"
    return (f"{sm['checked']} shots checked, {sm['excluded']} excluded; stations {fmt_sta(sm['sta_min'], 2)} to "
            f"{fmt_sta(sm['sta_max'], 2)}; dEl min {sgn(sm['dz_min'])} median {sgn(sm['dz_median'])} "
            f"max {sgn(sm['dz_max'])} m; {sm['passed']}/{sm['checked']} PASS"
            + (f" ({sm['high']} high, {sm['low']} low)" if sm["passed"] < sm["checked"] else ""))
