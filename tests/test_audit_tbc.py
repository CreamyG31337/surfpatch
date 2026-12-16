"""Synthetic tests for surfpatch.audit_tbc (10 TBC HTML/PDF report types + batch sign-off PDF/XLSX/CLI)."""
import json

import pytest

from surfpatch.audit_tbc import audit_tbc_report, detect_report_type, run_audit_tbc

NET_ADJ_HTML = """<html><body>
<h1>Network Adjustment Report</h1>
<table>
  <tr><td>Reference Factor</td><td>1.85</td></tr>
  <tr><td>Chi-Square Test (95%)</td><td>Failed</td></tr>
  <tr><td>Degrees of Freedom</td><td>42</td></tr>
  <tr><td>Critical Tau Value</td><td>2.95</td></tr>
</table>
<h2>Adjusted Observations</h2>
<table>
  <tr><th>Observation</th><th>From</th><th>To</th><th>Residual</th><th>Std. Res.</th></tr>
  <tr style="color: red;"><td>G12</td><td>CP1</td><td>CP4</td><td>0.032 m</td><td>4.12</td></tr>
  <tr><td>G14</td><td>CP1</td><td>CP2</td><td>0.002 m</td><td>0.45</td></tr>
</table>
<h2>Control Coordinate Comparisons</h2>
<table>
  <tr><th>Control Point</th><th>d North (m)</th><th>d East (m)</th><th>d Elev (m)</th></tr>
  <tr><td>CP4</td><td>0.015</td><td>-0.004</td><td>0.002</td></tr>
</table>
</body></html>"""

BASELINE_HTML = """<html><body>
<h1>Baseline Processing Report</h1>
<table>
  <tr><th>Observation</th><th>Solution Type</th><th>H. Prec.</th><th>RMS</th><th>Ratio</th></tr>
  <tr><td>B1</td><td>Fixed</td><td>0.004 m</td><td>0.011 m</td><td>12.4</td></tr>
  <tr><td>B2</td><td>Float</td><td>0.080 m</td><td>0.035 m</td><td>1.8</td></tr>
</table>
</body></html>"""

LOOP_HTML = """<html><body>
<h1>GNSS Loop Closure Results</h1>
<p>Loops Passed: 8</p>
<p>Loops Failed: 2</p>
<h2>Occupations in Failed Loops</h2>
<table>
  <tr><th>Occupation</th><th>Point</th><th>Occurrences</th></tr>
  <tr><td>SESS_02</td><td>CP4</td><td>2</td></tr>
</table>
</body></html>"""

EARTHWORK_NO_BND_HTML = """<html><body>
<h1>Earthwork Report</h1>
<table>
  <tr><td>Initial Surface</td><td>OG_SYNTH</td></tr>
  <tr><td>Final Surface</td><td>DESIGN_SYNTH</td></tr>
  <tr><td>Boundary</td><td>None</td></tr>
  <tr><td>Cut Volume</td><td>12,450.5 m3</td></tr>
  <tr><td>Fill Volume</td><td>3,210.0 m3</td></tr>
  <tr><td>Total Area</td><td>18,500.0 m2</td></tr>
</table>
</body></html>"""

EARTHWORK_WITH_BND_HTML = """<html><body>
<h1>Earthwork Report</h1>
<table>
  <tr><td>Initial Surface</td><td>OG_SYNTH</td></tr>
  <tr><td>Final Surface</td><td>DESIGN_SYNTH</td></tr>
  <tr><td>Boundary</td><td>DESIGN_LIMIT</td></tr>
  <tr><td>Cut Volume</td><td>10,100.0 m3</td></tr>
  <tr><td>Fill Volume</td><td>2,500.0 m3</td></tr>
</table>
</body></html>"""

SITECAL_HTML = """<html><body>
<h1>Site Calibration Report</h1>
<table>
  <tr><td>Scale Factor</td><td>1.000012</td></tr>
  <tr><td>Maximum Horizontal Residual</td><td>0.028 m</td></tr>
  <tr><td>Maximum Vertical Residual</td><td>0.008 m</td></tr>
</table>
</body></html>"""


def test_individual_report_auditors(tmp_path):
    p_net = tmp_path / "net_adj.html"
    p_net.write_text(NET_ADJ_HTML, encoding="utf-8")
    r_net = audit_tbc_report(str(p_net), ctrl_tol_mm=10.0)
    assert r_net["report_type"] == "network_adjustment"
    assert r_net["status"] == "FAIL"
    assert r_net["metrics"]["chi_square"] == "FAILED"
    assert r_net["metrics"]["tau_outliers"] == 1
    assert r_net["metrics"]["control_delta_flags"] == 1

    p_bl = tmp_path / "baselines.html"
    p_bl.write_text(BASELINE_HTML, encoding="utf-8")
    r_bl = audit_tbc_report(str(p_bl), rms_tol_m=0.025, min_ratio=3.0)
    assert r_bl["report_type"] == "baseline_processing"
    assert r_bl["metrics"]["fixed"] == 1
    assert r_bl["metrics"]["float"] == 1
    assert r_bl["status"] == "FAIL"
    codes = {f["code"] for f in r_bl["findings"]}
    assert {"FLOAT_SOL", "HIGH_RMS", "LOW_RATIO"}.issubset(codes)

    p_lp = tmp_path / "loops.html"
    p_lp.write_text(LOOP_HTML, encoding="utf-8")
    r_lp = audit_tbc_report(str(p_lp))
    assert r_lp["report_type"] == "gnss_loop_closure"
    assert r_lp["metrics"]["loops_failed"] == 2
    assert r_lp["status"] == "FAIL"

    p_ew1 = tmp_path / "ew_nobnd.html"
    p_ew1.write_text(EARTHWORK_NO_BND_HTML, encoding="utf-8")
    r_ew1 = audit_tbc_report(str(p_ew1))
    assert r_ew1["report_type"] == "earthwork_report"
    assert r_ew1["metrics"]["has_boundary"] is False
    assert r_ew1["metrics"]["cut_m3"] == pytest.approx(12450.5)
    assert r_ew1["status"] == "WARN"

    p_ew2 = tmp_path / "ew_bnd.html"
    p_ew2.write_text(EARTHWORK_WITH_BND_HTML, encoding="utf-8")
    r_ew2 = audit_tbc_report(str(p_ew2))
    assert r_ew2["metrics"]["has_boundary"] is True
    assert r_ew2["status"] == "PASS"

    p_cal = tmp_path / "cal.html"
    p_cal.write_text(SITECAL_HTML, encoding="utf-8")
    r_cal = audit_tbc_report(str(p_cal), cal_tol_mm=20.0)
    assert r_cal["report_type"] == "site_calibration"
    assert r_cal["status"] == "FAIL"


def test_batch_audit_pdf_xlsx_and_cli(tmp_path):
    files = []
    for nm, body in (
        ("01_network_adj.html", NET_ADJ_HTML),
        ("02_baselines.html", BASELINE_HTML),
        ("03_loops.html", LOOP_HTML),
        ("04_earthwork_nobnd.html", EARTHWORK_NO_BND_HTML),
        ("05_earthwork_ok.html", EARTHWORK_WITH_BND_HTML),
    ):
        fp = tmp_path / nm
        fp.write_text(body, encoding="utf-8")
        files.append(str(fp))

    out_dir = tmp_path / "out"
    sm, paths = run_audit_tbc(files, str(out_dir), name="campaign_qc")
    for k in ("pdf", "xlsx", "json"):
        assert paths[k]
    assert sm["n_reports"] == 5
    assert sm["total_fails"] >= 4
    assert sm["total_warnings"] >= 4
    assert sm["status"] == "FAIL"

    data = json.loads(open(paths["json"], encoding="utf-8").read())
    assert data["n_reports"] == 5

    from surfpatch.cli import main
    cli_out = tmp_path / "cli_out"
    main(["audit-tbc", *files, "--no-fail-exit", "--out", str(cli_out), "--name", "cli_qc"])
    assert (cli_out / "cli_qc_tbcaudit.pdf").exists()
