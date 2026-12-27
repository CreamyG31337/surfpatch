"""Fill history: a shared folder with the bottom, top and boundary of every fill lift that was reported, so the next
`volreport` can be checked against what is already there before its PDF is written.

Turned on by `fill_history = "FOLDER"` in site.toml (or in the job file; `null` there turns it off for that job). Each lift is
two files: `<report name>.xml` (LandXML with its BOTTOM and TOP surfaces) and `<report name>.json` (boundary, volumes, order).
Issuing a report (no --out) saves its lift. A trial run (--out, --check) only reads.

A fill report stops before its PDF when more than `STOP` m3 is counted twice, or is left out between it and the lift below.
If that is right on site, say why in the report entry and it goes ahead:

    "accept": {"double": "gravel dug out for the crane pad Dec 2", "gap": "concrete infill, reported separately"}

    python -m surfpatch fillhistory list|add CONFIG.json|remove NAME   (add takes a review3d config)
"""
import datetime
import json
import os
import re
import shutil
import tomllib
from pathlib import Path

import numpy as np
import shapely

from rxlkit.landxml import Surface, read_surfaces, write_surfaces

from . import compare, volreport

STOP = 0.3                                                                  # m3, the same limit review3d calls "look first"
STOPS = {"Starts inside earlier fill": "double", "Gap below this lift": "gap"}
NEAR = 1.0                                                                  # m, lifts further apart than this are not compared


class FillCheckError(ValueError):
    """The fill does not fit what was reported before; no PDF was written."""


def folder(job):
    """The history folder for a job, or None. The site.toml is the one above the job file, never the current folder's."""
    if "fill_history" in job:
        return volreport._resolve_path(job["fill_history"], job["_base"])
    base = Path(job["_base"]).resolve()
    for d in (base, *base.parents):
        if (d / "site.toml").is_file():
            return volreport._resolve_path(tomllib.loads((d / "site.toml").read_text("utf-8-sig")).get("fill_history"), str(d))
    return None


def _stem(name):
    return re.sub(r'[<>:"/\\|?*]', "_", name).strip(" .")


def day_key(text):
    """(26, 351) from '26-351 ...'; undated names sort last."""
    m = re.match(r"\s*(\d\d)-(\d{3})(?!\d)", str(text or ""))
    return (int(m[1]), int(m[2])) if m else (99, 999)


def _poly(b):
    p = shapely.Polygon(np.asarray(b, float)[:, :2])
    return p if p.is_valid else p.buffer(0)


def lift(name, Pb, Fb, Pt, Ft, boundary, concrete=False, placed=None, seq=None, title=None):
    """A lift as review3d.find_issues wants it, without its shots."""
    b = np.asarray(boundary, float)[:, :2]
    return dict(name=name, title=title or name, concrete=bool(concrete), Pb=Pb, Fb=Fb, Pt=Pt, Ft=Ft, bnd=b, poly=_poly(b), st=compare.Sampler(Pt, Ft), sb=compare.Sampler(Pb, Fb),
                placed=placed or name, seq=seq, used=np.zeros((0, 3)), used_names=[], uncounted=0.0, unc_at=None)


def order(l):
    return (*day_key(l["placed"]), float("inf") if l["seq"] is None else l["seq"])


def read(where, near=None):
    """(lifts in placement order, problems). `near`: only lifts whose boundary comes within NEAR of this polygon."""
    out, bad = [], []
    if not Path(where).is_dir():
        return out, [f"the fill history folder {where} is not there, so earlier lifts were not compared"]
    for f in sorted(Path(where).glob("*.json")):
        try:
            m = json.loads(f.read_text("utf-8"))
            if near is not None and _poly(m["boundary"]).distance(near) > NEAR:
                continue
            s = {q.name.split(" ", 1)[0]: q for q in read_surfaces(str(f.with_suffix(".xml")))}
            b, t = s["BOTTOM"], s["TOP"]
            out.append(lift(m["name"], b.points, b.faces, t.points, t.faces, m["boundary"], m.get("concrete"), m.get("placed"), m.get("seq"), m.get("title")))
        except (OSError, KeyError, ValueError, TypeError) as e:
            bad.append(f"{f.stem}: could not be read from the fill history, so it was not compared ({e})")
    return sorted(out, key=order), bad


def save(where, l, **info):
    """Write one lift, keeping what it replaces in SUPERSEDED. Returns the .json path."""
    where = Path(where); where.mkdir(parents=True, exist_ok=True)
    x, j = where / f"{_stem(l['name'])}.xml", where / f"{_stem(l['name'])}.json"
    seq = l["seq"]
    if j.exists():
        old = json.loads(j.read_text("utf-8"))
        seq = old.get("seq") if seq is None else seq
        bak = where / "SUPERSEDED"; bak.mkdir(exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H%M%S")
        for f in (x, j):
            if f.exists():
                shutil.move(str(f), str(bak / f"{f.stem} ({stamp}){f.suffix}"))
    if seq is None:
        seq = 1 + max((json.loads(f.read_text("utf-8")).get("seq") or 0 for f in where.glob("*.json")), default=0)
    write_surfaces(x, [Surface(f"BOTTOM {l['name']}", l["Pb"], l["Fb"]), Surface(f"TOP {l['name']}", l["Pt"], l["Ft"])])
    meta = dict(name=l["name"], title=l["title"], placed=l["placed"], seq=seq, concrete=l["concrete"], saved=datetime.datetime.now().isoformat(timespec="seconds"), **info,
                boundary=np.round(l["bnd"], 4).tolist())
    tmp = j.with_suffix(".tmp"); tmp.write_text(json.dumps(meta, indent=1), "utf-8"); os.replace(tmp, j)       # last, so a lift is all there or not listed
    return j


def same_lift(a, b, tol=0.003):
    """Do two entries report the same placement: same area and same top?"""
    both = a["poly"].intersection(b["poly"])
    if both.is_empty or both.area < 0.8 * max(a["poly"].area, b["poly"].area):
        return False
    x0, y0, x1, y1 = both.bounds
    E, N = (q.ravel() for q in np.meshgrid(np.linspace(x0, x1, 80), np.linspace(y0, y1, 80)))
    k = shapely.contains_xy(both, E, N)
    d = np.abs(a["st"](E[k], N[k]) - b["st"](E[k], N[k])); d = d[np.isfinite(d)]
    return len(d) > 0 and float((d < tol).mean()) > 0.9


def check(new, history, corridor, limits=None):
    """Compare `new` with the lifts placed before it (and later ones with it, when it fills in an older day).
    Returns (issues, names compared, name of an entry that is the same lift or None)."""
    from . import review3d
    lim = {**review3d.CHECKS, **(limits or {})}
    twin = next((l["name"] for l in history if l["name"] != new["name"] and same_lift(l, new)), None)
    old = next((l for l in history if l["name"] in (new["name"], twin)), None)
    if old is not None:
        new = {**new, "seq": old["seq"], "placed": old["placed"]}
    others = [l for l in history if l["name"] not in (new["name"], twin) and l["poly"].distance(new["poly"]) <= NEAR]
    before, after = [l for l in others if order(l) < order(new)], [l for l in others if order(l) >= order(new)]
    chain = before + [new] + after
    k = len(before)
    out = review3d.find_issues(chain, corridor, lim, only=[k])
    if after:
        for q in review3d.find_issues(chain, corridor, lim, only=range(k + 1, len(chain))):
            if q["kind"] == "Starts inside earlier fill" and q["prev"] == k:
                out.append({**q, "text": f"{chain[q['lift']]['title']}, placed later: " + q["text"]})
    return out, [l["name"] for l in before + after], twin


def stops(issues, accept):
    """The issues that keep a report from being written."""
    return [q for q in issues if q["kind"] in STOPS and q["vol"] > STOP and not str((accept or {}).get(STOPS[q["kind"]]) or "").strip()]


def add_config(where, config):
    """Save every lift of a review3d config, in its order, under its report name (`history_names`: {name in the config: report name}). Returns the names."""
    from . import review3d
    p = Path(config).resolve()
    cfg = json.loads(p.read_text("utf-8-sig"))
    lifts, _ = review3d.load_lifts(cfg, str(p.parent))
    issued = cfg.get("history_names") or {}
    # one shared number line, so lifts on the same day keep the config's order
    start = 1 + max((json.loads(f.read_text("utf-8")).get("seq") or 0 for f in Path(where).glob("*.json")), default=0) if Path(where).is_dir() else 1
    for i, l in enumerate(lifts):
        save(where, lift(issued.get(l["name"], l["name"]), l["Pb"], l["Fb"], l["Pt"], l["Ft"], l["bnd"], l["concrete"], None, start + i, issued.get(l["name"], l["title"])), fill=round(l["fill"], 3), cut=round(l["cut"], 3))
    return [issued.get(l["name"], l["name"]) for l in lifts]


def remove(where, name):
    """Move a lift to SUPERSEDED."""
    fs = [Path(where) / f"{_stem(name)}{e}" for e in (".json", ".xml")]
    if not fs[0].exists():
        raise FileNotFoundError(f"{name}: not in {where}")
    bak = Path(where) / "SUPERSEDED"; bak.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H%M%S")
    for f in fs:
        if f.exists():
            shutil.move(str(f), str(bak / f"{f.stem} ({stamp}){f.suffix}"))
