"""Total-station setup, backsight/MTA residual, duplicate-point, and Trimble .fxl feature-code QA
(replaces TBC Import Total Station Data, Process Feature Codes & Review Data, Topics 12084, 12086, 10109).

    python -m surfpatch fieldqa INPUT.jxl|csv [INPUT2...] --out DIR \\
        [--control CONTROL.csv] [--fxl PROJECT.fxl] \\
        [--bs-tol-mm 5.0] [--mta-tol-mm 5.0] [--dup-tol 0.02] \\
        [--build-dxf] [--no-fail-exit]

All internal coordinates use (North, East, Z) in metres.

Outputs:
    <stem>_fieldqa.pdf     11x17 landscape QA plan + setup/backsight, duplicate, and feature-code tables
    <stem>_fieldqa.xlsx    print-ready Excel workbook (Summary, Setups_Backsights, Duplicates, Code_Audit)
    <stem>_linework.dxf    optional layered 3D DXF generated from coded shots (--build-dxf)
    <stem>_fieldqa.json    machine-readable QA audit
"""
from __future__ import annotations

import csv
import difflib
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from .io import read_jxl, read_shots
from .linework import Line, write_lines_dxf
from .maputil import coord_grid, north_arrow, scale_bar

_CODE_TOKEN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*?)(\d+)?$")
_START_CODES = {"ST", "START", "B", "BEG", "BEGIN"}
_END_CODES = {"END", "E"}
_CLOSE_CODES = {"CLO", "CLS", "CLOSE"}


def _el_text(el, path: str) -> str:
    v = el.find(path) if el is not None else None
    return (v.text or "").strip() if v is not None else ""


def _el_num(el, path: str) -> float | None:
    try:
        return float(_el_text(el, path))
    except ValueError:
        return None


def _el_coords_nez(el, tag: str) -> tuple[float, float, float | None] | None:
    g = el.find(tag)
    if g is None:
        return None
    n, e, z = _el_num(g, "North"), _el_num(g, "East"), _el_num(g, "Elevation")
    if n is None or e is None:
        return None
    return (n, e, z)


def _load_control_csv(path: str) -> dict[str, tuple[float, float, float]]:
    sh = read_shots(path)
    out = {}
    for nm, pt in zip(sh.name, sh.points):
        out.setdefault(str(nm).strip(), (float(pt[0]), float(pt[1]), float(pt[2])))
    return out


def audit_jxl_setups(
    jxl_path: str,
    *,
    control: dict[str, tuple[float, float, float]] | None = None,
    bs_tol_mm: float = 5.0,
    mta_tol_mm: float = 5.0,
    max_target_ht: float = 4.0,
) -> dict:
    """Audit total-station setups, backsight residuals, MTA repeat spread, and target heights in a ``.jxl``."""
    root = ET.parse(jxl_path).getroot()
    cs = root.find("Environment/CoordinateSystem")
    cs_desc = (
        f"ScaleOnly { _el_text(cs, 'Projection/Scale') }"
        if _el_text(cs, "Projection/Type") == "ScaleOnly"
        else f"{_el_text(cs, 'SystemName')} {_el_text(cs, 'ZoneName')} / {_el_text(cs, 'DatumName')}".strip(" /")
    )

    fb = root.find("FieldBook")
    targets, keyed, instruments, stations, by_id = {}, {}, [], [], {}
    target_flags = []
    if fb is not None:
        for r in fb:
            if r.tag == "InstrumentRecord":
                inst = f"{_el_text(r, 'Model')} s/n {_el_text(r, 'Serial')}".strip()
                if inst and inst not in instruments:
                    instruments.append(inst)
            elif r.tag == "TargetRecord":
                tid = r.get("ID")
                tname = _el_text(r, "Name")
                pc = _el_num(r, "PrismConstant")
                ht = _el_num(r, "TargetHeight")
                targets[tid] = (tname, pc, ht)
                if ht is not None and (ht < 0.0 or ht > max_target_ht):
                    target_flags.append({
                        "file": os.path.basename(jxl_path),
                        "target_id": tid,
                        "name": tname,
                        "target_height_m": ht,
                        "reason": "NEGATIVE_HT" if ht < 0.0 else f"HT_GT_{max_target_ht:g}M",
                    })
            elif r.tag == "StationRecord":
                st = {
                    "name": _el_text(r, "StationName"),
                    "time": r.get("TimeStamp") or "",
                    "type": _el_text(r, "StationType"),
                    "coords": None,
                    "obs": {},
                    "scans": [],
                }
                stations.append(st)
                by_id[r.get("ID")] = st
            elif r.tag == "ScanningFrameRecord":
                st = by_id.get(_el_text(r, "StationID"))
                if st:
                    st["scans"].append(_el_text(r, "ScanFrameName"))
            elif r.tag == "PointRecord" and _el_text(r, "Deleted").lower() != "true":
                name = _el_text(r, "Name")
                cls = _el_text(r, "Classification")
                g = _el_coords_nez(r, "Grid")
                cg = _el_coords_nez(r, "ComputedGrid")
                st = by_id.get(_el_text(r, "StationID"))
                if cls in ("MTA", "BackSight") and st is not None and cg is not None:
                    o = st["obs"].setdefault(name, {"MTA": [], "BackSight": [], "target": None, "keyed": keyed.get(name)})
                    o[cls].append(cg)
                    o["target"] = targets.get(_el_text(r, "TargetID"), o["target"])
                elif g is not None:
                    if stations and name == stations[-1]["name"] and stations[-1]["coords"] is None:
                        stations[-1]["coords"] = g
                    else:
                        keyed[name] = g

    setup_rows = []
    bs_rows = []
    bs_fails = 0
    mta_fails = 0
    ctrl = control or {}

    for st in stations:
        sc = st["coords"] or keyed.get(st["name"])
        setup_rows.append({
            "file": os.path.basename(jxl_path),
            "station": st["name"],
            "time": st["time"],
            "type": st["type"],
            "n": sc[0] if sc else float("nan"),
            "e": sc[1] if sc else float("nan"),
            "z": sc[2] if (sc and sc[2] is not None) else float("nan"),
            "n_backsights": len(st["obs"]),
            "n_scans": len(st["scans"]),
        })
        for bs_name, o in st["obs"].items():
            obs = o["MTA"] or o["BackSight"]
            if not obs:
                continue
            arr_n = np.array([p[0] for p in obs], dtype=float)
            arr_e = np.array([p[1] for p in obs], dtype=float)
            arr_z = np.array([p[2] if p[2] is not None else np.nan for p in obs], dtype=float)
            mean_n = float(np.mean(arr_n))
            mean_e = float(np.mean(arr_e))
            mean_z = float(np.nanmean(arr_z)) if np.any(np.isfinite(arr_z)) else float("nan")

            # Repeat/MTA spread (mm)
            all_obs = o["BackSight"] + o["MTA"]
            spread_h_mm = spread_z_mm = 0.0
            if len(all_obs) >= 2:
                an = np.array([p[0] for p in all_obs], float)
                ae = np.array([p[1] for p in all_obs], float)
                az = np.array([p[2] if p[2] is not None else np.nan for p in all_obs], float)
                spread_h_mm = float(math.hypot(an.max() - an.min(), ae.max() - ae.min()) * 1000.0)
                if np.sum(np.isfinite(az)) >= 2:
                    spread_z_mm = float((np.nanmax(az) - np.nanmin(az)) * 1000.0)

            ref = o["keyed"] or ctrl.get(bs_name)
            dn_mm = de_mm = dz_mm = dh_mm = float("nan")
            if ref is not None:
                dn_mm = (mean_n - ref[0]) * 1000.0
                de_mm = (mean_e - ref[1]) * 1000.0
                dh_mm = math.hypot(dn_mm, de_mm)
                if math.isfinite(mean_z) and ref[2] is not None and math.isfinite(ref[2]):
                    dz_mm = (mean_z - ref[2]) * 1000.0

            ctrl_dn = ctrl_de = ctrl_dz = float("nan")
            if bs_name in ctrl and o["keyed"] is not None:
                c = ctrl[bs_name]
                k = o["keyed"]
                ctrl_dn = (k[0] - c[0]) * 1000.0
                ctrl_de = (k[1] - c[1]) * 1000.0
                if k[2] is not None:
                    ctrl_dz = (k[2] - c[2]) * 1000.0

            bs_bad = (math.isfinite(dh_mm) and dh_mm > bs_tol_mm) or (math.isfinite(dz_mm) and abs(dz_mm) > bs_tol_mm)
            mta_bad = (spread_h_mm > mta_tol_mm) or (spread_z_mm > mta_tol_mm)
            if bs_bad:
                bs_fails += 1
            if mta_bad:
                mta_fails += 1

            t = o["target"] or ("", None, None)
            bs_rows.append({
                "file": os.path.basename(jxl_path),
                "station": st["name"],
                "backsight": bs_name,
                "target": t[0],
                "pc_mm": t[1] * 1000.0 if t[1] is not None else float("nan"),
                "ht_m": t[2] if t[2] is not None else float("nan"),
                "n_obs": len(all_obs),
                "dn_mm": dn_mm,
                "de_mm": de_mm,
                "dh_mm": dh_mm,
                "dz_mm": dz_mm,
                "spread_h_mm": spread_h_mm,
                "spread_z_mm": spread_z_mm,
                "ctrl_dn_mm": ctrl_dn,
                "ctrl_de_mm": ctrl_de,
                "ctrl_dz_mm": ctrl_dz,
                "status": "FAIL" if (bs_bad or mta_bad) else "PASS",
                "reason": ",".join(x for x, b in (("BS_RESID", bs_bad), ("MTA_SPREAD", mta_bad)) if b),
                "_st_ne": (sc[0], sc[1]) if sc else None,
                "_bs_ne": (mean_n, mean_e),
            })

    return {
        "file": os.path.basename(jxl_path),
        "coordinate_system": cs_desc,
        "instruments": instruments,
        "setups": setup_rows,
        "backsights": bs_rows,
        "target_flags": target_flags,
        "bs_fails": bs_fails,
        "mta_fails": mta_fails,
    }


def read_fxl(path: str) -> dict[str, dict]:
    """Read Trimble Feature Definition Library (``.fxl`` XML) or a simple ``code,name,type,layer`` CSV.

    Returns ``{CODE_UPPER: {"code", "name", "kind", "layer"}}`` where ``kind`` is
    ``'point'``, ``'line'``, ``'polygon'``, or ``'control'``.
    """
    ext = os.path.splitext(path)[1].lower()
    defs: dict[str, dict] = {}
    if ext == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for row in csv.reader(fh):
                if not row or row[0].strip().lower() in ("code", "featurecode", ""):
                    continue
                code = row[0].strip()
                name = row[1].strip() if len(row) > 1 else code
                kind = row[2].strip().lower() if len(row) > 2 and row[2].strip() else "point"
                layer = row[3].strip() if len(row) > 3 and row[3].strip() else code
                defs[code.upper()] = {"code": code, "name": name, "kind": kind, "layer": layer}
        return defs

    root = ET.parse(path).getroot()
    tag_map = {
        "PointFeatureDefinition": "point",
        "LineFeatureDefinition": "line",
        "PolygonFeatureDefinition": "polygon",
        "ControlCodeDefinition": "control",
    }
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag not in tag_map:
            continue
        code = (el.get("Code") or _el_text(el, "Code") or "").strip()
        if not code:
            continue
        name = (el.get("Name") or _el_text(el, "Name") or code).strip()
        layer = (el.get("Layer") or _el_text(el, "Layer") or _el_text(el, "DefaultLayer") or code).strip()
        defs[code.upper()] = {"code": code, "name": name, "kind": tag_map[tag], "layer": layer}
    return defs


def _parse_code_tokens(raw_code: str, fxl_defs: dict[str, dict] | None = None) -> list[dict]:
    """Parse a shot's feature code string into ``[{"base", "string", "controls", "raw"}]``."""
    txt = (raw_code or "").strip()
    if not txt:
        return []
    tokens = txt.split()
    fxl = fxl_defs or {}
    parsed = []
    cur = None
    for tok in tokens:
        up = tok.upper()
        if up in _START_CODES or up in _END_CODES or up in _CLOSE_CODES or (up in fxl and fxl[up]["kind"] == "control"):
            if cur is not None:
                cur["controls"].append(up)
            continue
        if tok.isdigit() and cur is not None and not cur["string"]:
            cur["string"] = tok
            continue
        m = _CODE_TOKEN_RE.match(tok)
        if m:
            base, num = m.group(1), m.group(2) or ""
            # If full token is an exact FXL code (e.g. "B1"), keep it whole
            if up in fxl:
                base, num = tok, ""
            cur = {"base": base, "string": num, "controls": [], "raw": tok}
            parsed.append(cur)
        else:
            cur = {"base": tok, "string": "", "controls": [], "raw": tok}
            parsed.append(cur)
    return parsed


def audit_feature_codes(
    shots: list[dict],
    fxl_defs: dict[str, dict] | None = None,
) -> dict:
    """Validate shot feature codes against an ``.fxl`` library, flagging unknowns with close-match suggestions."""
    fxl = fxl_defs or {}
    known_keys = sorted(k for k, v in fxl.items() if v["kind"] != "control")
    blank = 0
    unknown = []
    code_counts: dict[str, int] = {}

    for sh in shots:
        raw = (sh.get("code") or "").strip()
        if not raw:
            blank += 1
            continue
        items = _parse_code_tokens(raw, fxl)
        for it in items:
            bu = it["base"].upper()
            code_counts[bu] = code_counts.get(bu, 0) + 1
            if fxl and bu not in fxl:
                sugg = difflib.get_close_matches(bu, known_keys, n=2, cutoff=0.6)
                unknown.append({
                    "id": sh["id"],
                    "raw_code": raw,
                    "unknown_code": it["base"],
                    "suggestions": [fxl[s]["code"] for s in sugg],
                    "n": sh["n"],
                    "e": sh["e"],
                })

    return {
        "n_shots": len(shots),
        "n_blank_codes": blank,
        "n_unknown_codes": len(unknown),
        "unique_codes": len(code_counts),
        "code_counts": dict(sorted(code_counts.items(), key=lambda x: -x[1])),
        "unknown_flags": unknown[:300],
    }


def audit_duplicates(shots: list[dict], dup_tol: float = 0.02) -> dict:
    """Detect duplicate point IDs and distinct points within ``dup_tol`` m in plan."""
    by_id: dict[str, list[dict]] = {}
    for sh in shots:
        by_id.setdefault(str(sh["id"]), []).append(sh)

    dup_ids = []
    for pid, grp in by_id.items():
        if len(grp) < 2:
            continue
        ns = np.array([g["n"] for g in grp], float)
        es = np.array([g["e"] for g in grp], float)
        zs = np.array([g["z"] for g in grp], float)
        dh_mm = float(math.hypot(ns.max() - ns.min(), es.max() - es.min()) * 1000.0)
        dz_mm = float((np.nanmax(zs) - np.nanmin(zs)) * 1000.0) if np.any(np.isfinite(zs)) else float("nan")
        dup_ids.append({
            "id": pid,
            "count": len(grp),
            "dh_mm": dh_mm,
            "dz_mm": dz_mm,
            "n": float(ns[0]),
            "e": float(es[0]),
            "conflict": dh_mm > 5.0 or (math.isfinite(dz_mm) and dz_mm > 5.0),
        })

    spatial_dups = []
    if len(shots) >= 2 and dup_tol > 0:
        ne = np.array([[s["n"], s["e"]] for s in shots], float)
        tree = cKDTree(ne)
        for i, j in tree.query_pairs(r=float(dup_tol)):
            a, b = shots[i], shots[j]
            if a["id"] == b["id"]:
                continue
            dh_mm = math.hypot(a["n"] - b["n"], a["e"] - b["e"]) * 1000.0
            dz_mm = abs(a["z"] - b["z"]) * 1000.0 if (math.isfinite(a["z"]) and math.isfinite(b["z"])) else float("nan")
            spatial_dups.append({
                "id_a": a["id"], "id_b": b["id"],
                "dh_mm": dh_mm, "dz_mm": dz_mm,
                "n": a["n"], "e": a["e"],
            })

    return {
        "dup_id_count": len(dup_ids),
        "spatial_dup_count": len(spatial_dups),
        "dup_ids": dup_ids[:200],
        "spatial_dups": spatial_dups[:200],
    }


def build_coded_linework(
    shots: list[dict],
    fxl_defs: dict[str, dict] | None = None,
) -> tuple[list[Line], list[tuple[str, float, float, float, str]]]:
    """Convert coded shots into layered 3D polylines and CAD points using FXL definitions and control codes."""
    fxl = fxl_defs or {}
    active: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    finished: list[Line] = []
    cad_points: list[tuple[str, float, float, float, str]] = []
    seq = {}

    def _flush(key: tuple[str, str], closed: bool = False):
        pts = active.pop(key, None)
        if not pts or len(pts) < 2:
            return
        bu, stnum = key
        lay = fxl[bu]["layer"] if bu in fxl else bu
        seq[key] = seq.get(key, 0) + 1
        nm = f"{bu}{stnum}" if seq[key] == 1 else f"{bu}{stnum}_{seq[key]}"
        is_poly = closed or (bu in fxl and fxl[bu]["kind"] == "polygon")
        finished.append(Line(name=nm, pts=np.asarray(pts, dtype=float), layer=lay, closed=is_poly))

    for sh in shots:
        raw = (sh.get("code") or "").strip()
        items = _parse_code_tokens(raw, fxl)
        if not items:
            cad_points.append((str(sh["id"]), sh["n"], sh["e"], sh["z"], "UNCODE"))
            continue
        for it in items:
            bu = it["base"].upper()
            kind = fxl[bu]["kind"] if bu in fxl else ("line" if it["string"] else "point")
            lay = fxl[bu]["layer"] if bu in fxl else bu
            if kind in ("line", "polygon"):
                key = (bu, it["string"])
                ctrls = set(it["controls"])
                if ctrls & _START_CODES:
                    _flush(key, closed=False)
                active.setdefault(key, []).append((sh["n"], sh["e"], sh["z"]))
                if ctrls & _CLOSE_CODES:
                    _flush(key, closed=True)
                elif ctrls & _END_CODES:
                    _flush(key, closed=False)
            else:
                cad_points.append((str(sh["id"]), sh["n"], sh["e"], sh["z"], lay))

    for key in list(active.keys()):
        _flush(key, closed=False)
    return finished, cad_points


def _write_fieldqa_excel(path: str, jxl_audits: list[dict], dups: dict, code_qa: dict) -> str:
    bs_rows = []
    for ja in jxl_audits:
        for b in ja["backsights"]:
            bs_rows.append([
                b["file"], b["station"], b["backsight"], b["target"], b["pc_mm"], b["ht_m"],
                b["n_obs"], b["dn_mm"], b["de_mm"], b["dh_mm"], b["dz_mm"],
                b["spread_h_mm"], b["spread_z_mm"], b["status"], b["reason"],
            ])

    dup_rows = [
        ["DUP_ID", d["id"], f"x{d['count']}", d["dh_mm"], d["dz_mm"], "FAIL" if d["conflict"] else "WARN"]
        for d in dups["dup_ids"]
    ] + [
        ["NEAR_2D", d["id_a"], d["id_b"], d["dh_mm"], d["dz_mm"], "WARN"]
        for d in dups["spatial_dups"]
    ]

    code_rows = [
        [u["id"], u["raw_code"], u["unknown_code"], ", ".join(u["suggestions"]), "FAIL"]
        for u in code_qa["unknown_flags"]
    ]

    sum_rows = [
        ["Total Shots Checked", code_qa["n_shots"], ""],
        ["JXL Files Audited", len(jxl_audits), ""],
        ["Backsight Residual Fails", sum(j["bs_fails"] for j in jxl_audits), "FAIL" if sum(j["bs_fails"] for j in jxl_audits) else "PASS"],
        ["MTA Spread Fails", sum(j["mta_fails"] for j in jxl_audits), "FAIL" if sum(j["mta_fails"] for j in jxl_audits) else "PASS"],
        ["Target Height Flags", sum(len(j["target_flags"]) for j in jxl_audits), "FAIL" if sum(len(j["target_flags"]) for j in jxl_audits) else "PASS"],
        ["Duplicate Point IDs", dups["dup_id_count"], "WARN" if dups["dup_id_count"] else "PASS"],
        ["Near-Duplicate Points", dups["spatial_dup_count"], "WARN" if dups["spatial_dup_count"] else "PASS"],
        ["Unknown FXL Codes", code_qa["n_unknown_codes"], "FAIL" if code_qa["n_unknown_codes"] else "PASS"],
        ["Blank Feature Codes", code_qa["n_blank_codes"], ""],
    ]

    try:
        from sheetwrap.xlsx import Col, write_xlsx

        sheets = {
            "Summary": {
                "title": "Field Survey Pre-Import QA Summary",
                "columns": [Col("Check", "text"), Col("Count", "int"), Col("Status", "status")],
                "rows": sum_rows,
            },
            "Setups_Backsights": {
                "title": "Total Station Backsight & Mean-Angle Residuals",
                "columns": [
                    Col("File", "text"), Col("Station", "text"), Col("Backsight", "text"), Col("Target", "text"),
                    Col("PC (mm)", "num1"), Col("HT (m)", "num3"), Col("Obs", "int"),
                    Col("dN (mm)", "signed"), Col("dE (mm)", "signed"), Col("dH (mm)", "num1"), Col("dZ (mm)", "signed"),
                    Col("MTA H (mm)", "num1"), Col("MTA Z (mm)", "num1"), Col("Status", "status"), Col("Note", "text"),
                ],
                "rows": bs_rows,
            },
            "Duplicates": {
                "title": "Duplicate IDs & Near-Duplicate Points",
                "columns": [
                    Col("Type", "text"), Col("Point A", "text"), Col("Point B / Count", "text"),
                    Col("dH (mm)", "num1"), Col("dZ (mm)", "num1"), Col("Status", "status"),
                ],
                "rows": dup_rows,
            },
            "Code_Audit": {
                "title": "Unknown Feature Codes vs FXL Library",
                "columns": [
                    Col("Point ID", "text"), Col("Raw Code", "text"), Col("Unknown", "text"),
                    Col("Suggested FXL Match", "text"), Col("Status", "status"),
                ],
                "rows": code_rows,
            },
        }
        write_xlsx(path, sheets)
    except Exception:
        import openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Summary"
        ws.append(["Check", "Count", "Status"])
        for r in sum_rows:
            ws.append(r)
        wb.save(path)
    return path


def _write_fieldqa_pdf(
    path: str,
    shots: list[dict],
    jxl_audits: list[dict],
    dups: dict,
    code_qa: dict,
    lines: list[Line],
    title: str,
) -> str:
    """Write 11x17 landscape Field QA plan + setup/backsight & feature-code tables."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    tot_bs_fail = sum(j["bs_fails"] for j in jxl_audits)
    tot_mta_fail = sum(j["mta_fails"] for j in jxl_audits)
    tot_ht_fail = sum(len(j["target_flags"]) for j in jxl_audits)
    overall = "PASS" if (tot_bs_fail == 0 and tot_mta_fail == 0 and tot_ht_fail == 0 and code_qa["n_unknown_codes"] == 0) else "FAIL"

    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(17, 11))
        fig.suptitle(title, fontsize=15, fontweight="bold", y=0.97)
        sub = (
            f"Shots: {len(shots)}  |  BS Fails: {tot_bs_fail}  |  MTA Fails: {tot_mta_fail}  |  "
            f"Target HT Flags: {tot_ht_fail}  |  Dup IDs: {dups['dup_id_count']}  |  "
            f"Unknown Codes: {code_qa['n_unknown_codes']}  |  Overall: {overall}"
        )
        fig.text(0.5, 0.935, sub, ha="center", fontsize=10,
                 color="#1b7a2f" if overall == "PASS" else "#c92a2a", fontweight="bold")

        ax = fig.add_axes([0.05, 0.08, 0.56, 0.81])
        for ln in lines:
            pts = np.asarray(ln.pts, float)
            ax.plot(pts[:, 1], pts[:, 0], color="#1971c2", lw=1.3, alpha=0.8)
        if shots:
            ax.scatter([s["e"] for s in shots], [s["n"] for s in shots], s=14, color="#495057", alpha=0.7, label=f"Shots ({len(shots)})")

        # Plot stations and backsight rays
        st_plotted = False
        for ja in jxl_audits:
            for b in ja["backsights"]:
                if b["_st_ne"] and b["_bs_ne"]:
                    col = "#c92a2a" if b["status"] == "FAIL" else "#2b8a3e"
                    ax.plot([b["_st_ne"][1], b["_bs_ne"][1]], [b["_st_ne"][0], b["_bs_ne"][0]],
                            color=col, lw=1.8, ls="--", zorder=5)
                    ax.scatter([b["_st_ne"][1]], [b["_st_ne"][0]], color="#1864ab", marker="^", s=70, zorder=6,
                               label="TS Setup" if not st_plotted else None)
                    st_plotted = True

        if code_qa["unknown_flags"]:
            ax.scatter([u["e"] for u in code_qa["unknown_flags"]], [u["n"] for u in code_qa["unknown_flags"]],
                       color="#e8590c", s=40, marker="x", zorder=7, label=f"Unknown Code ({code_qa['n_unknown_codes']})")
        if dups["dup_ids"]:
            ax.scatter([d["e"] for d in dups["dup_ids"]], [d["n"] for d in dups["dup_ids"]],
                       color="#ae3ec9", s=45, marker="o", facecolors="none", lw=1.6, zorder=7,
                       label=f"Dup ID ({dups['dup_id_count']})")

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title("Field Data Plan — Setups, Backsights & QA Flags", fontsize=11, fontweight="bold")
        coord_grid(ax)
        north_arrow(ax, corner="upper right")
        scale_bar(ax, corner="lower left")
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

        # Top right: Setups & Backsight Residuals Table
        ax_bs = fig.add_axes([0.64, 0.56, 0.33, 0.33])
        ax_bs.axis("off")
        ax_bs.set_title("TS Setups & Backsight Residuals (mm)", fontsize=11, fontweight="bold", loc="left")
        bs_cells = []
        for ja in jxl_audits:
            for b in ja["backsights"][:10]:
                dh = f"{b['dh_mm']:.1f}" if math.isfinite(b["dh_mm"]) else "-"
                dz = f"{b['dz_mm']:+.1f}" if math.isfinite(b["dz_mm"]) else "-"
                bs_cells.append([b["station"], b["backsight"], dh, dz, f"{b['spread_h_mm']:.1f}", b["status"]])
        if not bs_cells:
            bs_cells = [["(no JXL backsights)", "-", "-", "-", "-", "-"]]
        tbl_bs = ax_bs.table(cellText=bs_cells, colLabels=["Stn", "BS", "dH", "dZ", "MTA", "Stat"],
                             loc="upper center", cellLoc="right")
        tbl_bs.auto_set_font_size(False)
        tbl_bs.set_fontsize(8.5)
        tbl_bs.scale(1.0, 1.35)

        # Bottom right: Unknown Codes & Duplicate Flags
        ax_cf = fig.add_axes([0.64, 0.08, 0.33, 0.42])
        ax_cf.axis("off")
        ax_cf.set_title("Unknown Feature Codes & Duplicate Flags", fontsize=11, fontweight="bold", loc="left")
        flag_cells = []
        for u in code_qa["unknown_flags"][:8]:
            flag_cells.append(["CODE", u["id"], u["unknown_code"], ", ".join(u["suggestions"]) or "-"])
        for d in dups["dup_ids"][:6]:
            flag_cells.append(["DUP", d["id"], f"x{d['count']}", f"dH {d['dh_mm']:.0f} mm"])
        if not flag_cells:
            flag_cells = [["OK", "-", "No flags", "-"]]
        tbl_cf = ax_cf.table(cellText=flag_cells, colLabels=["Kind", "Point", "Issue", "Suggestion / Delta"],
                             loc="upper center", cellLoc="left")
        tbl_cf.auto_set_font_size(False)
        tbl_cf.set_fontsize(8.5)
        tbl_cf.scale(1.0, 1.35)

        pdf.savefig(fig)
        plt.close(fig)
    return path


def _read_jxl_shots(jxl_path: str) -> list[dict]:
    """Read all non-deleted field shots from a ``.jxl`` preserving duplicate point IDs for QA."""
    root = ET.parse(jxl_path).getroot()
    fb = root.find("FieldBook")
    if fb is None:
        return []
    out = []
    src = os.path.basename(jxl_path)
    for r in fb:
        if r.tag != "PointRecord" or _el_text(r, "Deleted").lower() == "true":
            continue
        cls = _el_text(r, "Classification")
        if cls in ("BackSight", "MTA"):
            continue
        c = _el_coords_nez(r, "ComputedGrid") or _el_coords_nez(r, "Grid")
        if c is None:
            continue
        out.append({
            "id": _el_text(r, "Name"),
            "n": c[0],
            "e": c[1],
            "z": c[2] if c[2] is not None else float("nan"),
            "code": _el_text(r, "Code"),
            "source": src,
        })
    return out


def run_fieldqa(
    inputs: Sequence[str],
    out_dir: str,
    *,
    control_path: str | None = None,
    fxl_path: str | None = None,
    bs_tol_mm: float = 5.0,
    mta_tol_mm: float = 5.0,
    dup_tol: float = 0.02,
    build_dxf: bool = False,
    name: str | None = None,
    title: str | None = None,
) -> tuple[dict, dict[str, str]]:
    """Run pre-import QA on one or more ``.jxl`` / survey CSV files -> PDF, XLSX, JSON, optional DXF."""
    os.makedirs(out_dir, exist_ok=True)
    stem = name or os.path.splitext(os.path.basename(inputs[0]))[0]

    ctrl = _load_control_csv(control_path) if control_path else None
    fxl_defs = read_fxl(fxl_path) if fxl_path else None

    jxl_audits = []
    shots: list[dict] = []

    for inp in inputs:
        ext = os.path.splitext(inp)[1].lower()
        if ext == ".jxl":
            jxl_audits.append(audit_jxl_setups(inp, control=ctrl, bs_tol_mm=bs_tol_mm, mta_tol_mm=mta_tol_mm))
            shots.extend(_read_jxl_shots(inp))
        else:
            sh = read_shots(inp)
            for nm, pt, cd in zip(sh.name, sh.points, sh.code):
                shots.append({
                    "id": str(nm).strip(),
                    "n": float(pt[0]),
                    "e": float(pt[1]),
                    "z": float(pt[2]),
                    "code": str(cd or "").strip(),
                    "source": os.path.basename(inp),
                })

    dups = audit_duplicates(shots, dup_tol=dup_tol)
    code_qa = audit_feature_codes(shots, fxl_defs=fxl_defs)
    lines, cad_pts = build_coded_linework(shots, fxl_defs=fxl_defs)

    paths: dict[str, str] = {}
    if build_dxf:
        dxf_path = os.path.join(out_dir, f"{stem}_linework.dxf")
        write_lines_dxf(dxf_path, lines, points=cad_pts)
        paths["dxf"] = dxf_path

    xlsx_path = os.path.join(out_dir, f"{stem}_fieldqa.xlsx")
    _write_fieldqa_excel(xlsx_path, jxl_audits, dups, code_qa)
    paths["xlsx"] = xlsx_path

    pdf_path = os.path.join(out_dir, f"{stem}_fieldqa.pdf")
    _write_fieldqa_pdf(pdf_path, shots, jxl_audits, dups, code_qa, lines,
                       title=title or f"Field Survey Pre-Import QA — {stem}")
    paths["pdf"] = pdf_path

    clean_jx = [
        {**j, "backsights": [{k: v for k, v in b.items() if not k.startswith("_")} for b in j["backsights"]]}
        for j in jxl_audits
    ]
    tot_bs_fail = sum(j["bs_fails"] for j in jxl_audits)
    tot_mta_fail = sum(j["mta_fails"] for j in jxl_audits)
    tot_ht_fail = sum(len(j["target_flags"]) for j in jxl_audits)
    status = "PASS" if (tot_bs_fail == 0 and tot_mta_fail == 0 and tot_ht_fail == 0 and code_qa["n_unknown_codes"] == 0) else "FAIL"

    summary = {
        "n_inputs": len(inputs),
        "n_shots": len(shots),
        "n_lines_built": len(lines),
        "bs_fails": tot_bs_fail,
        "mta_fails": tot_mta_fail,
        "target_height_flags": tot_ht_fail,
        "dup_id_count": dups["dup_id_count"],
        "spatial_dup_count": dups["spatial_dup_count"],
        "unknown_code_count": code_qa["n_unknown_codes"],
        "status": status,
        "jxl_audits": clean_jx,
        "duplicates": dups,
        "code_audit": code_qa,
    }
    json_path = os.path.join(out_dir, f"{stem}_fieldqa.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    paths["json"] = json_path

    return summary, paths
