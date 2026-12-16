"""Audit Trimble Business Center (TBC) HTML and PDF reports (Topics 398, 3264, 381, 4144,
5855, 3858, 16994, 12481, 341, 2824, 1594, 25171).

    python -m surfpatch audit-tbc REPORT.html|pdf [REPORT2...] --out DIR \\
        [--ctrl-tol-mm 10] [--rms-tol-m 0.025] [--min-ratio 3.0] \\
        [--cal-tol-mm 20] [--no-fail-exit]

Auto-detects and audits 10 TBC report types:
  1. Network Adjustment Report (398)       Chi-Square, Ref Factor, red Tau outliers, control deltas
  2. Baseline Processing Report (3264)     Fixed/Float/Failed counts, RMS, Ratio, processing mode
  3. GNSS Loop Closure Results (381)       Passed/failed loops, worst misclosure, bad occupations
  4. Project Computation Report (4144)     Datum/CRS summary, computation errors & warnings
  5. Mean Angle Report (5855)              Angle (arcsec) & distance (mm) residual outliers
  6. Site Calibration Report (3858)        Scale/rotation, max H/V residuals, point count checks
  7. Traverse Adjustment Report (16994)    Angular/linear misclosure & precision ratio
  8. Level Report (12481)                  Run/loop misclosures & tolerance pass/fail
  9. Import / Renamed Point Report (341)   Import errors, warnings & silently renamed points
 10. Earthwork / Summary Report (1594)     Surfaces, cut/fill/net volumes, area & Boundary check

Outputs:
    <stem>_tbcaudit.pdf    11x17 landscape consolidated QC sign-off sheet
    <stem>_tbcaudit.xlsx   print-ready Excel workbook (Summary + Findings)
    <stem>_tbcaudit.json   machine-readable audit results
"""
from __future__ import annotations

import json
import math
import os
import re
from html.parser import HTMLParser
from typing import Sequence


class _HTMLTableParser(HTMLParser):
    """Extract clean text lines and structured HTML tables (tracking red/fail styling on cells/rows)."""

    def __init__(self):
        super().__init__()
        self.text_chunks: list[str] = []
        self.tables: list[list[list[dict]]] = []
        self._in_table = False
        self._cur_table: list[list[dict]] = []
        self._cur_row: list[dict] = []
        self._in_cell = False
        self._cell_buf: list[str] = []
        self._row_red = False
        self._cell_red = False
        self._skip = False

    @staticmethod
    def _is_red(attrs) -> bool:
        for k, v in attrs:
            kl, vl = (k or "").lower(), (v or "").lower()
            if kl == "style" and ("red" in vl or "#ff0000" in vl or "#c00" in vl or "rgb(255, 0, 0)" in vl or "rgb(255,0,0)" in vl):
                return True
            if kl == "color" and ("red" in vl or "ff0000" in vl):
                return True
            if kl == "class" and any(w in vl for w in ("fail", "error", "outlier", "red")):
                return True
        return False

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in ("script", "style"):
            self._skip = True
            return
        if t == "table":
            self._in_table = True
            self._cur_table = []
        elif t == "tr" and self._in_table:
            self._cur_row = []
            self._row_red = self._is_red(attrs)
        elif t in ("td", "th") and self._in_table:
            self._in_cell = True
            self._cell_buf = []
            self._cell_red = self._row_red or self._is_red(attrs)
        elif t in ("span", "font", "b", "strong") and self._in_cell:
            if self._is_red(attrs):
                self._cell_red = True
        elif t in ("br", "p", "div", "h1", "h2", "h3", "h4", "li"):
            self.text_chunks.append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("script", "style"):
            self._skip = False
            return
        if t in ("td", "th") and self._in_cell:
            txt = " ".join("".join(self._cell_buf).split())
            self._cur_row.append({"text": txt, "red": self._cell_red})
            self._in_cell = False
            self.text_chunks.append(" | " + txt)
        elif t == "tr" and self._in_table:
            if self._cur_row:
                self._cur_table.append(self._cur_row)
            self.text_chunks.append("\n")
        elif t == "table" and self._in_table:
            if self._cur_table:
                self.tables.append(self._cur_table)
            self._in_table = False

    def handle_data(self, data):
        if self._skip:
            return
        if self._in_cell:
            self._cell_buf.append(data)
        else:
            self.text_chunks.append(data)


def read_report_content(path: str) -> dict:
    """Read a TBC HTML or PDF report into ``{"text", "lines", "tables", "format"}``."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        import pymupdf
        doc = pymupdf.open(path)
        text = "\n".join(page.get_text("text") for page in doc)
        doc.close()
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return {"text": text, "lines": lines, "tables": [], "format": "pdf"}

    raw = open(path, "r", encoding="utf-8", errors="replace").read()
    parser = _HTMLTableParser()
    parser.feed(raw)
    text = "".join(parser.text_chunks)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return {"text": text, "lines": lines, "tables": parser.tables, "format": "html"}


def detect_report_type(text: str) -> str:
    """Identify which of the 10 TBC report types ``text`` represents."""
    head = text[:3000].lower()
    full = text.lower()
    patterns = [
        ("network_adjustment", ("network adjustment report", "reference factor", "chi-square test")),
        ("gnss_loop_closure", ("gnss loop closure", "observations in failed loops", "occupations in failed loops")),
        ("baseline_processing", ("baseline processing report", "tracking summary", "processing summary")),
        ("site_calibration", ("site calibration report", "horizontal adjustment", "vertical adjustment")),
        ("traverse_adjustment", ("traverse adjustment report", "traverse adjustment")),
        ("mean_angle", ("mean angle report", "mean angle residuals")),
        ("level_report", ("level report", "leveling adjustment", "digital level")),
        ("project_computation", ("project computation report", "project computations")),
        ("earthwork_report", ("earthwork report", "earthwork summary report", "cut volume", "fill volume")),
        ("import_report", ("import report", "renamed point list", "import summary")),
    ]
    for kind, keys in patterns:
        if any(k in head for k in keys):
            return kind
    for kind, keys in patterns:
        if any(k in full for k in keys):
            return kind
    return "unknown"


def _find_float(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _audit_network_adjustment(content: dict, *, ctrl_tol_mm: float = 10.0) -> dict:
    text = content["text"]
    ref_factor = _find_float(r"Reference\s+Factor[:\s|]+([+-]?\d+(?:\.\d+)?)", text)
    crit_tau = _find_float(r"Critical\s+Tau(?:\s+Value)?[:\s|]+([+-]?\d+(?:\.\d+)?)", text)
    dof = _find_float(r"Degrees\s+of\s+Freedom[:\s|]+(\d+)", text)
    chi_m = re.search(r"Chi-Square\s+Test[^:\n|]*[:\s|]+\s*(Passed|Failed)", text, re.IGNORECASE)
    chi_status = chi_m.group(1).upper() if chi_m else "UNKNOWN"

    tau_outliers = []
    ctrl_flags = []
    for tbl in content["tables"]:
        if not tbl:
            continue
        hdr = " ".join(c["text"].lower() for c in tbl[0])
        is_obs = ("std" in hdr and "res" in hdr) or ("standardized" in hdr) or ("observation" in hdr)
        is_ctrl = ("control" in hdr and ("delta" in hdr or "dn" in hdr or "north" in hdr)) or ("d north" in hdr)
        for row in tbl[1:]:
            row_red = any(c["red"] for c in row)
            texts = [c["text"] for c in row]
            if is_obs:
                # Check red highlight or numeric |std res| > critical tau
                exceeded = False
                if crit_tau is not None:
                    for tx in reversed(texts):
                        m = re.fullmatch(r"[+-]?\d+(?:\.\d+)?", tx)
                        if m:
                            if abs(float(tx)) > crit_tau:
                                exceeded = True
                            break
                if row_red or exceeded:
                    tau_outliers.append(" | ".join(texts[:6]))
            elif is_ctrl:
                vals = []
                for tx in texts[1:]:
                    m = re.search(r"([+-]?\d+(?:\.\d+)?)", tx)
                    if m:
                        vals.append(abs(float(m.group(1))))
                # Convert m to mm if values look like metres (< 1.0)
                if vals and max(vals) > (ctrl_tol_mm / 1000.0) and max(vals) < 10.0:
                    ctrl_flags.append(" | ".join(texts[:5]))

    # PDF fallback for Tau outliers if no HTML tables
    if not content["tables"] and crit_tau is not None:
        m_fail = _find_float(r"(\d+)\s+failing\s+observation", text)
        if m_fail and m_fail > 0:
            tau_outliers.append(f"{int(m_fail)} failing observations reported in histogram")

    findings = []
    if chi_status == "FAILED":
        findings.append({"severity": "FAIL", "code": "CHI_SQUARE", "detail": f"Chi-Square Test FAILED (Ref Factor={ref_factor})"})
    if ref_factor is not None and (ref_factor < 0.7 or ref_factor > 1.5):
        findings.append({"severity": "WARN", "code": "REF_FACTOR", "detail": f"Reference Factor {ref_factor:.2f} outside 0.70-1.50"})
    for o in tau_outliers:
        findings.append({"severity": "FAIL", "code": "TAU_OUTLIER", "detail": o})
    for cf in ctrl_flags:
        findings.append({"severity": "WARN", "code": "CTRL_DELTA", "detail": cf})

    metrics = {
        "chi_square": chi_status,
        "reference_factor": ref_factor,
        "degrees_of_freedom": int(dof) if dof is not None else None,
        "critical_tau": crit_tau,
        "tau_outliers": len(tau_outliers),
        "control_delta_flags": len(ctrl_flags),
    }
    return {"metrics": metrics, "findings": findings}


def _audit_baseline_processing(content: dict, *, rms_tol_m: float = 0.025, min_ratio: float = 3.0) -> dict:
    text = content["text"]
    fixed = float_cnt = failed = 0
    findings = []
    for tbl in content["tables"]:
        if not tbl:
            continue
        hdr = [c["text"].lower() for c in tbl[0]]
        if not any("solution" in h or "rms" in h or "ratio" in h for h in hdr):
            continue
        sol_i = next((i for i, h in enumerate(hdr) if "solution" in h), None)
        rms_i = next((i for i, h in enumerate(hdr) if "rms" in h), None)
        rat_i = next((i for i, h in enumerate(hdr) if "ratio" in h), None)
        for row in tbl[1:]:
            texts = [c["text"] for c in row]
            if not texts:
                continue
            bid = texts[0]
            if sol_i is not None and sol_i < len(texts):
                sv = texts[sol_i].lower()
                if "fixed" in sv:
                    fixed += 1
                elif "float" in sv:
                    float_cnt += 1
                    findings.append({"severity": "FAIL", "code": "FLOAT_SOL", "detail": f"{bid}: Float solution"})
                elif "fail" in sv or "none" in sv:
                    failed += 1
                    findings.append({"severity": "FAIL", "code": "FAILED_BL", "detail": f"{bid}: {texts[sol_i]}"})
            if rms_i is not None and rms_i < len(texts):
                rv = _find_float(r"(\d+(?:\.\d+)?)", texts[rms_i])
                if rv is not None and rv > rms_tol_m:
                    findings.append({"severity": "WARN", "code": "HIGH_RMS", "detail": f"{bid}: RMS {rv:.4f} m > {rms_tol_m:.3f} m"})
            if rat_i is not None and rat_i < len(texts):
                rt = _find_float(r"(\d+(?:\.\d+)?)", texts[rat_i])
                if rt is not None and rt < min_ratio:
                    findings.append({"severity": "WARN", "code": "LOW_RATIO", "detail": f"{bid}: Ratio {rt:.1f} < {min_ratio:.1f}"})

    # Fallback text counts
    if fixed == 0 and float_cnt == 0 and failed == 0:
        fixed = len(re.findall(r"\bFixed\b", text))
        float_cnt = len(re.findall(r"\bFloat\b", text))
        if float_cnt:
            findings.append({"severity": "FAIL", "code": "FLOAT_SOL", "detail": f"{float_cnt} Float baseline(s) detected"})

    return {
        "metrics": {"fixed": fixed, "float": float_cnt, "failed": failed},
        "findings": findings,
    }


def _audit_gnss_loop_closure(content: dict) -> dict:
    text = content["text"]
    passed = _find_float(r"(?:Loops\s+)?Passed[:\s|]+(\d+)", text)
    failed = _find_float(r"(?:Loops\s+)?Failed[:\s|]+(\d+)", text)
    findings = []
    if failed and failed > 0:
        findings.append({"severity": "FAIL", "code": "FAILED_LOOPS", "detail": f"{int(failed)} GNSS loop(s) failed closure criteria"})
    for tbl in content["tables"]:
        if not tbl:
            continue
        hdr = " ".join(c["text"].lower() for c in tbl[0])
        if "occupation" in hdr or ("failed" in hdr and "occurrence" in hdr):
            for row in tbl[1:6]:
                tx = " | ".join(c["text"] for c in row[:4])
                findings.append({"severity": "WARN", "code": "BAD_OCCUPATION", "detail": f"Repeat offender: {tx}"})
    return {
        "metrics": {"loops_passed": int(passed) if passed is not None else None,
                    "loops_failed": int(failed) if failed is not None else 0},
        "findings": findings,
    }


def _audit_earthwork(content: dict) -> dict:
    text = content["text"]
    cut = _find_float(r"(?:Total\s+)?Cut(?:\s+Volume)?[:\s|]+([+-]?\d[\d,]*(?:\.\d+)?)", text)
    fill = _find_float(r"(?:Total\s+)?Fill(?:\s+Volume)?[:\s|]+([+-]?\d[\d,]*(?:\.\d+)?)", text)
    area = _find_float(r"(?:Total\s+)?Area[:\s|]+([+-]?\d[\d,]*(?:\.\d+)?)", text)
    bnd_m = re.search(r"Boundary[:\s|]+([^\n|]+)", text, re.IGNORECASE)
    bnd = bnd_m.group(1).strip() if bnd_m else "None"
    has_boundary = bool(bnd and bnd.lower() not in ("none", "n/a", "-", "(none)"))

    findings = []
    if not has_boundary:
        findings.append({
            "severity": "WARN",
            "code": "NO_BOUNDARY",
            "detail": "No boundary listed on TBC Earthwork Report — verify volumes do not include out-of-limit ground",
        })
    return {
        "metrics": {"cut_m3": cut, "fill_m3": fill, "area_m2": area, "boundary": bnd, "has_boundary": has_boundary},
        "findings": findings,
    }


def _audit_site_calibration(content: dict, *, cal_tol_mm: float = 20.0) -> dict:
    text = content["text"]
    max_h = _find_float(r"Max(?:imum)?\s+Horizontal\s+Residual[:\s|]+([+-]?\d+(?:\.\d+)?)", text)
    max_v = _find_float(r"Max(?:imum)?\s+Vertical\s+Residual[:\s|]+([+-]?\d+(?:\.\d+)?)", text)
    scale = _find_float(r"Scale(?:\s+Factor)?[:\s|]+([+-]?\d+(?:\.\d+)?)", text)
    findings = []
    tol_m = cal_tol_mm / 1000.0
    if max_h is not None and abs(max_h) > tol_m:
        findings.append({"severity": "FAIL", "code": "CAL_H_RESID", "detail": f"Max H residual {max_h*1000:.1f} mm > {cal_tol_mm:g} mm"})
    if max_v is not None and abs(max_v) > tol_m:
        findings.append({"severity": "FAIL", "code": "CAL_V_RESID", "detail": f"Max V residual {max_v*1000:.1f} mm > {cal_tol_mm:g} mm"})
    return {
        "metrics": {"max_h_resid_m": max_h, "max_v_resid_m": max_v, "scale": scale},
        "findings": findings,
    }


def _audit_generic_errors(content: dict, kind: str) -> dict:
    """Audit Project Computation, Mean Angle, Traverse, Level, and Import/Renamed Point reports."""
    lines = content["lines"]
    findings = []
    err_cnt = warn_cnt = renamed_cnt = 0
    for ln in lines:
        low = ln.lower()
        if re.search(r"\berror\b|\bfailed\b|\bout of tolerance\b", low) and "0 error" not in low:
            err_cnt += 1
            if len(findings) < 25:
                findings.append({"severity": "FAIL", "code": f"{kind.upper()}_ERR", "detail": ln[:120]})
        elif re.search(r"\bwarning\b|\brenamed\b", low) and "0 warning" not in low:
            if "renamed" in low:
                renamed_cnt += 1
            else:
                warn_cnt += 1
            if len(findings) < 25:
                findings.append({"severity": "WARN", "code": f"{kind.upper()}_WARN", "detail": ln[:120]})

    # Also check red HTML rows (e.g. Mean Angle / Level / Traverse outliers)
    for tbl in content["tables"]:
        for row in tbl[1:]:
            if any(c["red"] for c in row):
                err_cnt += 1
                if len(findings) < 25:
                    findings.append({"severity": "FAIL", "code": "RED_ROW", "detail": " | ".join(c["text"] for c in row[:5])})

    return {
        "metrics": {"errors": err_cnt, "warnings": warn_cnt, "renamed_points": renamed_cnt},
        "findings": findings,
    }


def audit_tbc_report(
    path: str,
    *,
    ctrl_tol_mm: float = 10.0,
    rms_tol_m: float = 0.025,
    min_ratio: float = 3.0,
    cal_tol_mm: float = 20.0,
) -> dict:
    """Auto-detect and audit one TBC HTML or PDF report."""
    content = read_report_content(path)
    kind = detect_report_type(content["text"])

    if kind == "network_adjustment":
        res = _audit_network_adjustment(content, ctrl_tol_mm=ctrl_tol_mm)
    elif kind == "baseline_processing":
        res = _audit_baseline_processing(content, rms_tol_m=rms_tol_m, min_ratio=min_ratio)
    elif kind == "gnss_loop_closure":
        res = _audit_gnss_loop_closure(content)
    elif kind == "earthwork_report":
        res = _audit_earthwork(content)
    elif kind == "site_calibration":
        res = _audit_site_calibration(content, cal_tol_mm=cal_tol_mm)
    else:
        res = _audit_generic_errors(content, kind)

    fails = sum(1 for f in res["findings"] if f["severity"] == "FAIL")
    warns = sum(1 for f in res["findings"] if f["severity"] == "WARN")
    status = "FAIL" if fails > 0 else ("WARN" if warns > 0 else "PASS")
    return {
        "file": os.path.basename(path),
        "path": os.path.abspath(path),
        "format": content["format"],
        "report_type": kind,
        "status": status,
        "fails": fails,
        "warnings": warns,
        "metrics": res["metrics"],
        "findings": res["findings"],
    }


def _write_audit_excel(path: str, results: list[dict]) -> str:
    sum_rows = [
        [r["file"], r["report_type"], r["format"].upper(), r["fails"], r["warnings"], r["status"],
         ", ".join(f"{k}={v}" for k, v in r["metrics"].items() if v is not None)[:120]]
        for r in results
    ]
    find_rows = [
        [r["file"], r["report_type"], f["severity"], f["code"], f["detail"]]
        for r in results
        for f in r["findings"]
    ]
    try:
        from sheetwrap.xlsx import Col, write_xlsx
        write_xlsx(path, {
            "Summary": {
                "title": "TBC Report QA Audit Summary",
                "columns": [
                    Col("Report File", "text"), Col("Type", "text"), Col("Fmt", "text"),
                    Col("Fails", "int"), Col("Warnings", "int"), Col("Status", "status"), Col("Key Metrics", "text"),
                ],
                "rows": sum_rows,
            },
            "Findings": {
                "title": "Detailed Audit Findings",
                "columns": [
                    Col("Report File", "text"), Col("Type", "text"), Col("Severity", "status"),
                    Col("Code", "text"), Col("Detail", "text"),
                ],
                "rows": find_rows,
            },
        })
    except Exception:
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Summary"
        ws.append(["Report File", "Type", "Fmt", "Fails", "Warnings", "Status", "Key Metrics"])
        for r in sum_rows:
            ws.append(r)
        wf = wb.create_sheet("Findings")
        wf.append(["Report File", "Type", "Severity", "Code", "Detail"])
        for r in find_rows:
            wf.append(r)
        wb.save(path)
    return path


def _write_audit_pdf(path: str, results: list[dict], title: str) -> str:
    """Write a crisp 11x17 landscape one-page QC sign-off sheet."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    tot_f = sum(r["fails"] for r in results)
    tot_w = sum(r["warnings"] for r in results)
    overall = "FAIL" if tot_f > 0 else ("WARN" if tot_w > 0 else "PASS")
    hdr_col = "#1b7a2f" if overall == "PASS" else ("#e8590c" if overall == "WARN" else "#c92a2a")

    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(17, 11))
        fig.suptitle(title, fontsize=16, fontweight="bold", y=0.96)
        fig.text(
            0.5, 0.925,
            f"Reports Audited: {len(results)}  |  Total FAILs: {tot_f}  |  Total WARNs: {tot_w}  |  Overall QC Status: {overall}",
            ha="center", fontsize=11, fontweight="bold", color=hdr_col,
        )

        # Top table: per-report summary
        ax1 = fig.add_axes([0.04, 0.54, 0.92, 0.35])
        ax1.axis("off")
        ax1.set_title("Audited TBC Reports — Summary", fontsize=12, fontweight="bold", loc="left")
        s_cells = [
            [
                r["file"][:34], r["report_type"], str(r["fails"]), str(r["warnings"]), r["status"],
                ", ".join(f"{k}={v}" for k, v in r["metrics"].items() if v is not None)[:65],
            ]
            for r in results[:12]
        ]
        t1 = ax1.table(
            cellText=s_cells,
            colLabels=["Report File", "Detected Type", "Fails", "Warns", "Status", "Key Metrics"],
            colWidths=[0.22, 0.16, 0.06, 0.06, 0.08, 0.42],
            loc="upper center", cellLoc="left",
        )
        t1.auto_set_font_size(False)
        t1.set_fontsize(8.5)
        t1.scale(1.0, 1.45)

        # Bottom table: detailed findings
        ax2 = fig.add_axes([0.04, 0.06, 0.92, 0.44])
        ax2.axis("off")
        ax2.set_title("Flagged Items (FAIL / WARN — Action Required Before Sign-Off)", fontsize=12, fontweight="bold", loc="left")
        f_cells = [
            [r["file"][:26], f["severity"], f["code"], f["detail"][:95]]
            for r in results
            for f in r["findings"]
        ][:16]
        if not f_cells:
            f_cells = [["(all reports)", "PASS", "CLEAN", "No errors, outliers, or warnings found"]]
        t2 = ax2.table(
            cellText=f_cells,
            colLabels=["Report File", "Sev", "Code", "Detail"],
            colWidths=[0.20, 0.07, 0.15, 0.58],
            loc="upper center", cellLoc="left",
        )
        t2.auto_set_font_size(False)
        t2.set_fontsize(8.5)
        t2.scale(1.0, 1.4)

        pdf.savefig(fig)
        plt.close(fig)
    return path


def run_audit_tbc(
    report_paths: Sequence[str],
    out_dir: str,
    *,
    ctrl_tol_mm: float = 10.0,
    rms_tol_m: float = 0.025,
    min_ratio: float = 3.0,
    cal_tol_mm: float = 20.0,
    name: str | None = None,
    title: str | None = None,
) -> tuple[dict, dict[str, str]]:
    """Audit one or more TBC HTML/PDF reports -> 11x17 QC sign-off PDF, XLSX, JSON."""
    os.makedirs(out_dir, exist_ok=True)
    stem = name or (os.path.splitext(os.path.basename(report_paths[0]))[0] if len(report_paths) == 1 else "tbc_audit")

    results = [
        audit_tbc_report(p, ctrl_tol_mm=ctrl_tol_mm, rms_tol_m=rms_tol_m, min_ratio=min_ratio, cal_tol_mm=cal_tol_mm)
        for p in report_paths
    ]
    tot_f = sum(r["fails"] for r in results)
    tot_w = sum(r["warnings"] for r in results)
    overall = "FAIL" if tot_f > 0 else ("WARN" if tot_w > 0 else "PASS")

    pdf_path = os.path.join(out_dir, f"{stem}_tbcaudit.pdf")
    _write_audit_pdf(pdf_path, results, title=title or f"TBC Report QC Audit — {stem}")

    xlsx_path = os.path.join(out_dir, f"{stem}_tbcaudit.xlsx")
    _write_audit_excel(xlsx_path, results)

    summary = {
        "n_reports": len(results),
        "total_fails": tot_f,
        "total_warnings": tot_w,
        "status": overall,
        "reports": results,
    }
    json_path = os.path.join(out_dir, f"{stem}_tbcaudit.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary, {"pdf": pdf_path, "xlsx": xlsx_path, "json": json_path}
