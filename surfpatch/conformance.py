"""General Point & String Conformance Report (replaces TBC Point Conformance, Point Comparison,
String Conformance & As-Staked Reports, Topics 29971, 21022, 30020, 10809, 10810).

    python -m surfpatch conformance ASBUILT DESIGN --out DIR \\
        [--mode auto|points|string] [--match proximity|id-exact|id-closest] \\
        [--search-h 1.0] [--tol-h 0.013] [--tol-v 0.006] \\
        [--tol-up 0.013 --tol-down 0.006] [--tol-left 0.015 --tol-right 0.015] \\
        [--v-offset 0.0] [--alignment ALN.rxl|xml|dxf] [--no-fail-exit]

Delta sign convention:
    dN = N_asbuilt - N_design,  dE = E_asbuilt - E_design,  dZ = Z_asbuilt - Z_design
    (+ = North / East / High relative to design; - = South / West / Low)
    String lateral offset: + = right of design heading, - = left of design heading.

Outputs:
    <stem>_conformance.pdf    11x17 landscape plan (error arrows + PASS/FAIL) & deviation table
    <stem>_conformance.xlsx   print-ready Excel workbook (Summary, Conformance, Failures)
    <stem>_conformance.dxf    CAD visualization (design, PASS/FAIL points, shift vectors, mm callouts)
    <stem>_conformance.json   machine-readable conformance results
"""
from __future__ import annotations

import difflib
import json
import math
import os
import re
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from rxlkit.landxml import read_plan_features
from rxlkit.stations import fmt_sta

from .io import read_shots
from .linework import Line, read_lines, read_points_dxf
from .maputil import coord_grid, north_arrow, scale_bar

_ID_SUFFIX_RE = re.compile(r"(?:[_\-\s]+(?:AB|ASB|ASBUILT|STK|STAKED|CHK|CHECK|REV\d*))$", re.IGNORECASE)
_ID_PREFIX_RE = re.compile(r"^(?:(?:AB|ASB|ASBUILT|STK)[_\-\s]+)", re.IGNORECASE)


def _norm_id(s: str) -> str:
    t = str(s).strip()
    t = _ID_PREFIX_RE.sub("", t)
    t = _ID_SUFFIX_RE.sub("", t)
    return t.strip().upper()


def _read_point_table(path: str, layers: Sequence[str] | None = None) -> list[dict]:
    """Read points from a survey CSV or DXF POINT entities into ``[{"id", "n", "e", "z", "code"}]``."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".dxf":
        pts = read_points_dxf(path, layers=layers)
        return [{"id": str(nm), "n": float(n), "e": float(e), "z": float(z), "code": ""} for nm, n, e, z in pts]
    sh = read_shots(path)
    return [
        {"id": str(nm).strip(), "n": float(pt[0]), "e": float(pt[1]), "z": float(pt[2]), "code": str(cd or "").strip()}
        for nm, pt, cd in zip(sh.name, sh.points, sh.code)
    ]


def _read_design_lines(path: str, layers: Sequence[str] | None = None) -> list[Line]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xml":
        feats = read_plan_features(path)
        lay_set = {x.lower() for x in layers} if layers else None
        out = []
        for idx, f in enumerate(feats):
            if lay_set and (f.layer or "").lower() not in lay_set:
                continue
            pts = np.asarray(f.points, dtype=float)
            if len(pts) >= 2:
                out.append(Line(name=f.name or f"STR{idx + 1}", pts=pts, layer=f.layer or "DESIGN", closed=bool(f.closed)))
        return out
    return read_lines(path, layers=layers)


def _detect_mode(asbuilt_path: str, design_path: str, design_layers: Sequence[str] | None = None) -> str:
    ext = os.path.splitext(design_path)[1].lower()
    if ext == ".xml":
        return "string"
    if ext == ".dxf":
        pts = read_points_dxf(design_path, layers=design_layers)
        if pts:
            return "points"
        lns = read_lines(design_path, layers=design_layers)
        if lns:
            return "string"
    return "points"


def _project_point_to_polyline(pt_nez: np.ndarray, poly_nez: np.ndarray) -> dict:
    """Project one 3D point ``(N, E, Z)`` perpendicularly onto a 3D polyline ``(k, 3)`` in (N, E, Z).

    Returns ``{"station", "offset", "n_proj", "e_proj", "z_proj", "dist_2d"}`` where ``offset`` is
    signed (+ right, - left of polyline heading).
    """
    best_d2 = math.inf
    best = None
    cum_s = 0.0
    pn, pe = float(pt_nez[0]), float(pt_nez[1])

    for i in range(len(poly_nez) - 1):
        a, b = poly_nez[i], poly_nez[i + 1]
        dn = float(b[0] - a[0])
        de = float(b[1] - a[1])
        L2 = dn * dn + de * de
        if L2 <= 1e-18:
            continue
        L = math.sqrt(L2)
        t = ((pn - float(a[0])) * dn + (pe - float(a[1])) * de) / L2
        t_c = max(0.0, min(1.0, t))
        qn = float(a[0]) + t_c * dn
        qe = float(a[1]) + t_c * de
        qz = float(a[2]) + t_c * float(b[2] - a[2]) if (math.isfinite(a[2]) and math.isfinite(b[2])) else float("nan")
        d2 = (pn - qn) ** 2 + (pe - qe) ** 2
        if d2 < best_d2:
            best_d2 = d2
            # Right normal of heading (dn, de) / L is (-de/L, +dn/L)
            rn_n, rn_e = -de / L, dn / L
            signed_off = (pn - qn) * rn_n + (pe - qe) * rn_e
            best = {
                "station": cum_s + t_c * L,
                "offset": signed_off,
                "n_proj": qn,
                "e_proj": qe,
                "z_proj": qz,
                "dist_2d": math.sqrt(d2),
            }
        cum_s += L
    return best


def _eval_vertical(dz: float, tol_up: float | None, tol_down: float | None) -> bool:
    if not math.isfinite(dz):
        return True
    if tol_up is not None and dz > tol_up + 1e-9:
        return False
    if tol_down is not None and dz < -abs(tol_down) - 1e-9:
        return False
    return True


def check_point_conformance(
    asbuilt_pts: list[dict],
    design_pts: list[dict],
    *,
    match_mode: str = "proximity",
    search_h: float = 1.0,
    search_v: float | None = None,
    tol_h: float | None = 0.015,
    tol_v: float | None = 0.010,
    tol_up: float | None = None,
    tol_down: float | None = None,
    alignment=None,
) -> dict:
    """Compare as-built points against design points (matching by proximity, id-exact, or id-closest)."""
    mode = match_mode.lower().strip()
    if mode not in ("proximity", "id-exact", "id-closest"):
        raise ValueError(f"match_mode must be 'proximity', 'id-exact', or 'id-closest', got {match_mode!r}")

    up_lim = tol_up if tol_up is not None else tol_v
    dn_lim = tol_down if tol_down is not None else tol_v

    des_by_exact = {d["id"].strip().upper(): d for d in design_pts}
    des_by_norm = {_norm_id(d["id"]): d for d in design_pts}
    des_ne = np.array([[d["n"], d["e"]] for d in design_pts], dtype=float) if design_pts else np.zeros((0, 2))
    tree = cKDTree(des_ne) if len(des_ne) else None

    rows = []
    n_pass = n_fail = n_unmatched = 0

    for ab in asbuilt_pts:
        des = None
        if mode == "id-exact":
            des = des_by_exact.get(ab["id"].strip().upper())
        elif mode == "id-closest":
            key = _norm_id(ab["id"])
            des = des_by_norm.get(key)
            if des is None and des_by_norm:
                cand = difflib.get_close_matches(key, list(des_by_norm.keys()), n=1, cutoff=0.75)
                if cand:
                    c_des = des_by_norm[cand[0]]
                    if math.hypot(ab["n"] - c_des["n"], ab["e"] - c_des["e"]) <= max(search_h, 5.0):
                        des = c_des
        else:  # proximity
            if tree is not None:
                d_h, idx = tree.query([ab["n"], ab["e"]])
                if float(d_h) <= search_h:
                    cand = design_pts[int(idx)]
                    if search_v is None or not (math.isfinite(ab["z"]) and math.isfinite(cand["z"])) or abs(ab["z"] - cand["z"]) <= search_v:
                        des = cand

        sta = off = float("nan")
        sta_str = ""
        if alignment is not None and hasattr(alignment, "station_offset"):
            sta, off = alignment.station_offset(ab["n"], ab["e"])
            sta_str = fmt_sta(sta)

        if des is None:
            n_unmatched += 1
            rows.append({
                "ab_id": ab["id"], "des_id": "", "station": sta, "sta_text": sta_str, "offset": off,
                "n_ab": ab["n"], "e_ab": ab["e"], "z_ab": ab["z"],
                "n_des": float("nan"), "e_des": float("nan"), "z_des": float("nan"),
                "dn_mm": float("nan"), "de_mm": float("nan"), "dh_mm": float("nan"), "dz_mm": float("nan"),
                "status": "UNMATCHED", "reason": "NO_DESIGN_MATCH",
            })
            continue

        dn = ab["n"] - des["n"]
        de = ab["e"] - des["e"]
        dh = math.hypot(dn, de)
        dz = (ab["z"] - des["z"]) if (math.isfinite(ab["z"]) and math.isfinite(des["z"])) else float("nan")

        h_ok = (tol_h is None) or (dh <= tol_h + 1e-9)
        v_ok = _eval_vertical(dz, up_lim, dn_lim)
        reasons = []
        if not h_ok:
            reasons.append("H_TOL")
        if not v_ok:
            reasons.append("V_HIGH" if dz > 0 else "V_LOW")
        st = "PASS" if (h_ok and v_ok) else "FAIL"
        if st == "PASS":
            n_pass += 1
        else:
            n_fail += 1

        rows.append({
            "ab_id": ab["id"], "des_id": des["id"], "station": sta, "sta_text": sta_str, "offset": off,
            "n_ab": ab["n"], "e_ab": ab["e"], "z_ab": ab["z"],
            "n_des": des["n"], "e_des": des["e"], "z_des": des["z"],
            "dn_mm": dn * 1000.0, "de_mm": de * 1000.0, "dh_mm": dh * 1000.0,
            "dz_mm": dz * 1000.0 if math.isfinite(dz) else float("nan"),
            "status": st, "reason": ",".join(reasons),
        })

    return _summarize_conformance("points", rows, n_pass, n_fail, n_unmatched, tol_h, up_lim, dn_lim)


def check_string_conformance(
    asbuilt_pts: list[dict],
    design_lines: list[Line],
    *,
    search_h: float = 2.0,
    tol_h: float | None = 0.015,
    tol_left: float | None = None,
    tol_right: float | None = None,
    tol_v: float | None = 0.010,
    tol_up: float | None = None,
    tol_down: float | None = None,
    v_offset: float = 0.0,
) -> dict:
    """Compare as-built points (or string vertices) against 3D design string(s)."""
    l_lim = tol_left if tol_left is not None else tol_h
    r_lim = tol_right if tol_right is not None else tol_h
    up_lim = tol_up if tol_up is not None else tol_v
    dn_lim = tol_down if tol_down is not None else tol_v

    rows = []
    n_pass = n_fail = n_unmatched = 0

    for ab in asbuilt_pts:
        pt = np.array([ab["n"], ab["e"], ab["z"]], dtype=float)
        best = None
        best_line = None
        for ln in design_lines:
            pr = _project_point_to_polyline(pt, np.asarray(ln.pts, dtype=float))
            if pr is not None and (best is None or pr["dist_2d"] < best["dist_2d"]):
                best = pr
                best_line = ln

        if best is None or best["dist_2d"] > search_h:
            n_unmatched += 1
            rows.append({
                "ab_id": ab["id"], "des_id": "", "station": float("nan"), "sta_text": "",
                "offset": float("nan"),
                "n_ab": ab["n"], "e_ab": ab["e"], "z_ab": ab["z"],
                "n_des": float("nan"), "e_des": float("nan"), "z_des": float("nan"),
                "dn_mm": float("nan"), "de_mm": float("nan"), "dh_mm": float("nan"), "dz_mm": float("nan"),
                "status": "UNMATCHED", "reason": "BEYOND_SEARCH",
            })
            continue

        z_des = best["z_proj"] + float(v_offset) if math.isfinite(best["z_proj"]) else float("nan")
        dn = ab["n"] - best["n_proj"]
        de = ab["e"] - best["e_proj"]
        off = best["offset"]
        dh = best["dist_2d"]
        dz = (ab["z"] - z_des) if (math.isfinite(ab["z"]) and math.isfinite(z_des)) else float("nan")

        h_ok = True
        reasons = []
        if r_lim is not None and off > r_lim + 1e-9:
            h_ok = False
            reasons.append("H_RIGHT")
        if l_lim is not None and off < -abs(l_lim) - 1e-9:
            h_ok = False
            reasons.append("H_LEFT")
        v_ok = _eval_vertical(dz, up_lim, dn_lim)
        if not v_ok:
            reasons.append("V_HIGH" if dz > 0 else "V_LOW")

        st = "PASS" if (h_ok and v_ok) else "FAIL"
        if st == "PASS":
            n_pass += 1
        else:
            n_fail += 1

        rows.append({
            "ab_id": ab["id"], "des_id": best_line.name,
            "station": best["station"], "sta_text": fmt_sta(best["station"]),
            "offset": off,
            "n_ab": ab["n"], "e_ab": ab["e"], "z_ab": ab["z"],
            "n_des": best["n_proj"], "e_des": best["e_proj"], "z_des": z_des,
            "dn_mm": dn * 1000.0, "de_mm": de * 1000.0, "dh_mm": dh * 1000.0,
            "dz_mm": dz * 1000.0 if math.isfinite(dz) else float("nan"),
            "status": st, "reason": ",".join(reasons),
        })

    return _summarize_conformance("string", rows, n_pass, n_fail, n_unmatched, tol_h, up_lim, dn_lim)


def _summarize_conformance(mode, rows, n_pass, n_fail, n_unmatched, tol_h, tol_up, tol_down) -> dict:
    matched = [r for r in rows if r["status"] != "UNMATCHED"]
    dhs = np.array([r["dh_mm"] for r in matched if math.isfinite(r["dh_mm"])], dtype=float)
    dzs = np.array([r["dz_mm"] for r in matched if math.isfinite(r["dz_mm"])], dtype=float)
    pct_pass = (100.0 * n_pass / len(matched)) if matched else 0.0
    status = "PASS" if (n_fail == 0 and len(matched) > 0) else "FAIL"
    return {
        "mode": mode,
        "count": len(rows),
        "matched": len(matched),
        "pass_count": n_pass,
        "fail_count": n_fail,
        "unmatched_count": n_unmatched,
        "pct_pass": pct_pass,
        "tol_h_mm": tol_h * 1000.0 if tol_h is not None else None,
        "tol_up_mm": tol_up * 1000.0 if tol_up is not None else None,
        "tol_down_mm": tol_down * 1000.0 if tol_down is not None else None,
        "rms_h_mm": float(np.sqrt(np.mean(dhs ** 2))) if len(dhs) else float("nan"),
        "max_h_mm": float(np.max(dhs)) if len(dhs) else float("nan"),
        "rms_z_mm": float(np.sqrt(np.mean(dzs ** 2))) if len(dzs) else float("nan"),
        "max_abs_z_mm": float(np.max(np.abs(dzs))) if len(dzs) else float("nan"),
        "status": status,
        "rows": rows,
    }


def _write_conformance_dxf(path: str, res: dict, design_lines: list[Line] | None = None) -> str:
    """Write CAD visualization DXF with design geometry, PASS/FAIL points, shift vectors, and mm callouts."""
    import ezdxf

    doc = ezdxf.new("R2013", setup=True)
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()
    for lay, col in (
        ("CONF_DESIGN", 5),
        ("CONF_PASS", 3),
        ("CONF_FAIL", 1),
        ("CONF_UNMATCHED", 8),
        ("CONF_VECTORS", 6),
        ("CONF_CALLOUTS", 2),
    ):
        if lay not in doc.layers:
            doc.layers.add(lay, color=col)

    for ln in design_lines or ():
        pts = np.asarray(ln.pts, dtype=float)
        msp.add_polyline3d([(float(p[1]), float(p[0]), float(p[2]) if math.isfinite(p[2]) else 0.0) for p in pts],
                           dxfattribs={"layer": "CONF_DESIGN"})

    for r in res["rows"]:
        z_ab = r["z_ab"] if math.isfinite(r["z_ab"]) else 0.0
        lay = "CONF_PASS" if r["status"] == "PASS" else ("CONF_FAIL" if r["status"] == "FAIL" else "CONF_UNMATCHED")
        msp.add_point((r["e_ab"], r["n_ab"], z_ab), dxfattribs={"layer": lay})
        if math.isfinite(r["n_des"]) and math.isfinite(r["e_des"]):
            z_d = r["z_des"] if math.isfinite(r["z_des"]) else 0.0
            msp.add_point((r["e_des"], r["n_des"], z_d), dxfattribs={"layer": "CONF_DESIGN"})
            msp.add_line((r["e_des"], r["n_des"], z_d), (r["e_ab"], r["n_ab"], z_ab),
                         dxfattribs={"layer": "CONF_VECTORS"})
            dz_txt = f" dZ {r['dz_mm']:+.0f}" if math.isfinite(r["dz_mm"]) else ""
            lbl = f"{r['ab_id']} dH {r['dh_mm']:.0f}{dz_txt}mm"
            msp.add_text(lbl, dxfattribs={"layer": "CONF_CALLOUTS", "height": 0.15, "insert": (r["e_ab"] + 0.1, r["n_ab"] + 0.1, z_ab)})

    doc.saveas(path)
    return path


def _write_conformance_excel(path: str, res: dict) -> str:
    all_rows = [
        [
            r["ab_id"], r["des_id"], r["station"], r["offset"],
            r["n_ab"], r["e_ab"], r["z_ab"],
            r["dn_mm"], r["de_mm"], r["dh_mm"], r["dz_mm"],
            r["status"], r["reason"],
        ]
        for r in res["rows"]
    ]
    fail_rows = [row for row in all_rows if row[11] != "PASS"]
    sum_rows = [
        ["Mode", res["mode"]],
        ["Total As-Built Points", res["count"]],
        ["Matched", res["matched"]],
        ["PASS", res["pass_count"]],
        ["FAIL", res["fail_count"]],
        ["Unmatched", res["unmatched_count"]],
        ["% In Tolerance", f"{res['pct_pass']:.1f}%"],
        ["RMS Horizontal (mm)", f"{res['rms_h_mm']:.1f}" if math.isfinite(res["rms_h_mm"]) else "-"],
        ["Max Horizontal (mm)", f"{res['max_h_mm']:.1f}" if math.isfinite(res["max_h_mm"]) else "-"],
        ["RMS Vertical (mm)", f"{res['rms_z_mm']:.1f}" if math.isfinite(res["rms_z_mm"]) else "-"],
        ["Max |Vertical| (mm)", f"{res['max_abs_z_mm']:.1f}" if math.isfinite(res["max_abs_z_mm"]) else "-"],
        ["Overall Status", res["status"]],
    ]

    try:
        from sheetwrap.xlsx import Col, write_xlsx
        cols = [
            Col("As-Built ID", "text"), Col("Design ID", "text"), Col("Station", "station"), Col("Offset (m)", "signed"),
            Col("N As-Built", "num3"), Col("E As-Built", "num3"), Col("Z As-Built", "num3"),
            Col("dN (mm)", "signed"), Col("dE (mm)", "signed"), Col("dH (mm)", "num1"), Col("dZ (mm)", "signed"),
            Col("Status", "status"), Col("Note", "text"),
        ]
        write_xlsx(path, {
            "Summary": {"title": "As-Built Conformance Summary", "columns": [Col("Metric", "text"), Col("Value", "text")], "rows": sum_rows},
            "Conformance": {"title": "All As-Built Conformance Results (mm)", "columns": cols, "rows": all_rows},
            "Failures": {"title": "Out-of-Tolerance & Unmatched Points", "columns": cols, "rows": fail_rows},
        })
    except Exception:
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Summary"
        ws.append(["Metric", "Value"])
        for r in sum_rows:
            ws.append(r)
        wc = wb.create_sheet("Conformance")
        wc.append(["As-Built ID", "Design ID", "Station", "Offset", "N", "E", "Z", "dN mm", "dE mm", "dH mm", "dZ mm", "Status", "Note"])
        for r in all_rows:
            wc.append(r)
        wb.save(path)
    return path


def _write_conformance_pdf(path: str, res: dict, design_lines: list[Line] | None, title: str) -> str:
    """Write 11x17 landscape conformance plan (PASS/FAIL + error arrows) and worst-deviation table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    hdr_col = "#1b7a2f" if res["status"] == "PASS" else "#c92a2a"
    rmsh = f"{res['rms_h_mm']:.1f}" if math.isfinite(res["rms_h_mm"]) else "-"
    maxh = f"{res['max_h_mm']:.1f}" if math.isfinite(res["max_h_mm"]) else "-"
    maxz = f"{res['max_abs_z_mm']:.1f}" if math.isfinite(res["max_abs_z_mm"]) else "-"

    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(17, 11))
        fig.suptitle(title, fontsize=15, fontweight="bold", y=0.97)
        sub = (
            f"Mode: {res['mode'].upper()}  |  Matched: {res['matched']}/{res['count']}  |  "
            f"PASS: {res['pass_count']}  |  FAIL: {res['fail_count']} ({res['pct_pass']:.1f}% in tol)  |  "
            f"RMS H: {rmsh} mm  |  Max H: {maxh} mm  |  Max |dZ|: {maxz} mm  |  Overall: {res['status']}"
        )
        fig.text(0.5, 0.935, sub, ha="center", fontsize=10, fontweight="bold", color=hdr_col)

        ax = fig.add_axes([0.05, 0.08, 0.56, 0.81])
        for ln in design_lines or ():
            pts = np.asarray(ln.pts, float)
            ax.plot(pts[:, 1], pts[:, 0], color="#1971c2", lw=2.0, label=f"Design ({ln.name})")

        pass_r = [r for r in res["rows"] if r["status"] == "PASS"]
        fail_r = [r for r in res["rows"] if r["status"] == "FAIL"]
        unm_r = [r for r in res["rows"] if r["status"] == "UNMATCHED"]

        if pass_r:
            ax.scatter([r["e_ab"] for r in pass_r], [r["n_ab"] for r in pass_r],
                       color="#2b8a3e", s=34, zorder=5, label=f"PASS ({len(pass_r)})")
        if fail_r:
            ax.scatter([r["e_ab"] for r in fail_r], [r["n_ab"] for r in fail_r],
                       color="#c92a2a", s=50, marker="x", lw=2.0, zorder=6, label=f"FAIL ({len(fail_r)})")
        if unm_r:
            ax.scatter([r["e_ab"] for r in unm_r], [r["n_ab"] for r in unm_r],
                       color="#868e96", s=24, marker="o", zorder=4, label=f"Unmatched ({len(unm_r)})")

        # Draw error shift arrows (exaggerated so mm shifts are visible)
        matched = [r for r in res["rows"] if r["status"] != "UNMATCHED" and math.isfinite(r["de_mm"])]
        if matched:
            es = np.array([r["e_des"] for r in matched])
            ns = np.array([r["n_des"] for r in matched])
            de = np.array([r["de_mm"] for r in matched])
            dn = np.array([r["dn_mm"] for r in matched])
            cols = ["#2b8a3e" if r["status"] == "PASS" else "#c92a2a" for r in matched]
            ax.quiver(es, ns, de, dn, color=cols, angles="xy", scale_units="inches", scale=max(float(np.max(np.hypot(de, dn))), 10.0) * 1.6,
                      width=0.004, zorder=5)

        # Annotate point IDs when count is readable
        if len(res["rows"]) <= 40:
            for r in res["rows"]:
                ax.annotate(r["ab_id"], (r["e_ab"], r["n_ab"]), xytext=(5, -10),
                            textcoords="offset points", fontsize=7.5, color="#212529")

        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.18)
        ax.set_title("Plan View — As-Built Conformance & Horizontal Shift Arrows", fontsize=11, fontweight="bold")
        coord_grid(ax)
        north_arrow(ax, corner="upper right")
        scale_bar(ax, corner="lower left")
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

        # Right panel: Worst Deviations / Failures Table
        ax_t = fig.add_axes([0.64, 0.08, 0.33, 0.81])
        ax_t.axis("off")
        ax_t.set_title("Worst Deviations & Out-of-Tolerance Points (mm)", fontsize=11, fontweight="bold", loc="left")
        ranked = sorted(
            res["rows"],
            key=lambda r: (
                0 if r["status"] == "FAIL" else (1 if r["status"] == "UNMATCHED" else 2),
                -(r["dh_mm"] if math.isfinite(r["dh_mm"]) else 0.0) - (abs(r["dz_mm"]) if math.isfinite(r["dz_mm"]) else 0.0),
            ),
        )[:22]
        cells = []
        for r in ranked:
            dn_s = f"{r['dn_mm']:+.0f}" if math.isfinite(r["dn_mm"]) else "-"
            de_s = f"{r['de_mm']:+.0f}" if math.isfinite(r["de_mm"]) else "-"
            dh_s = f"{r['dh_mm']:.0f}" if math.isfinite(r["dh_mm"]) else "-"
            dz_s = f"{r['dz_mm']:+.0f}" if math.isfinite(r["dz_mm"]) else "-"
            cells.append([r["ab_id"][:12], r["des_id"][:10], dn_s, de_s, dh_s, dz_s, r["status"]])
        tbl = ax_t.table(
            cellText=cells or [["-", "-", "-", "-", "-", "-", "-"]],
            colLabels=["As-Built", "Design", "dN", "dE", "dH", "dZ", "Stat"],
            loc="upper center", cellLoc="right",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.5)
        tbl.scale(1.0, 1.38)

        pdf.savefig(fig)
        plt.close(fig)
    return path


def run_conformance(
    asbuilt_path: str,
    design_path: str,
    out_dir: str,
    *,
    mode: str = "auto",
    match_mode: str = "proximity",
    search_h: float = 1.0,
    search_v: float | None = None,
    tol_h: float | None = 0.015,
    tol_left: float | None = None,
    tol_right: float | None = None,
    tol_v: float | None = 0.010,
    tol_up: float | None = None,
    tol_down: float | None = None,
    v_offset: float = 0.0,
    alignment_path: str | None = None,
    design_layers: Sequence[str] | None = None,
    name: str | None = None,
    title: str | None = None,
) -> tuple[dict, dict[str, str]]:
    """Run Point or String Conformance check -> 11x17 PDF, XLSX, visualization DXF, JSON."""
    os.makedirs(out_dir, exist_ok=True)
    stem = name or os.path.splitext(os.path.basename(asbuilt_path))[0]

    eff_mode = _detect_mode(asbuilt_path, design_path, design_layers) if mode == "auto" else mode.lower()

    # Load as-built points (from CSV, DXF POINTs, or DXF/LandXML string vertices)
    ab_ext = os.path.splitext(asbuilt_path)[1].lower()
    if ab_ext in (".dxf", ".xml"):
        ab_pts = _read_point_table(asbuilt_path) if ab_ext == ".dxf" else []
        if not ab_pts:
            ab_lines = _read_design_lines(asbuilt_path)
            ab_pts = [
                {"id": f"{ln.name}.{i + 1}", "n": float(p[0]), "e": float(p[1]), "z": float(p[2]), "code": ln.layer}
                for ln in ab_lines for i, p in enumerate(ln.pts)
            ]
    else:
        ab_pts = _read_point_table(asbuilt_path)

    design_lines = None
    if eff_mode == "string":
        design_lines = _read_design_lines(design_path, layers=design_layers)
        if not design_lines:
            raise ValueError(f"no design polylines found in {design_path!r}")
        res = check_string_conformance(
            ab_pts, design_lines, search_h=search_h, tol_h=tol_h,
            tol_left=tol_left, tol_right=tol_right,
            tol_v=tol_v, tol_up=tol_up, tol_down=tol_down, v_offset=v_offset,
        )
    else:
        des_pts = _read_point_table(design_path, layers=design_layers)
        aln = None
        if alignment_path:
            from .sections import load_path
            aln = load_path(alignment_path)
        res = check_point_conformance(
            ab_pts, des_pts, match_mode=match_mode, search_h=search_h, search_v=search_v,
            tol_h=tol_h, tol_v=tol_v, tol_up=tol_up, tol_down=tol_down, alignment=aln,
        )

    pdf_path = os.path.join(out_dir, f"{stem}_conformance.pdf")
    _write_conformance_pdf(pdf_path, res, design_lines, title=title or f"As-Built Conformance Report — {stem}")

    xlsx_path = os.path.join(out_dir, f"{stem}_conformance.xlsx")
    _write_conformance_excel(xlsx_path, res)

    dxf_path = os.path.join(out_dir, f"{stem}_conformance.dxf")
    _write_conformance_dxf(dxf_path, res, design_lines)

    json_path = os.path.join(out_dir, f"{stem}_conformance.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)

    return res, {"pdf": pdf_path, "xlsx": xlsx_path, "dxf": dxf_path, "json": json_path}
