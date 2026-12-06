"""cfchange on the made-up straight channel of test_cfmap: an older and a newer scan of the right wall."""
import csv
import os

import numpy as np

from surfpatch import cfchange
from test_cfmap import rxl_text, wall_point


def write_scan(path, pts):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        for k, (e, n, z) in enumerate(pts, 1):
            w.writerow([k, round(n, 3), round(e, 3), round(z, 3), "SCAN"])


def test_change_since_last_scan(tmp_path):
    rxl = tmp_path / "test.rxl"
    rxl.write_text(rxl_text())
    cfg = {"alignment": str(rxl), "engine": "section", "wall_names": {"R": "EAST"}}
    old, new = [], []
    for sta in np.arange(20, 40.1, 0.8):
        for z in np.arange(205, 215.1, 0.8):
            old.append(wall_point(sta, z, "R", 0.4))
    for sta in np.arange(20.4, 45.1, 0.8):                 # new scan reaches 5 m further downstream
        for z in np.arange(205.4, 215.1, 0.8):
            dug = 25 <= sta <= 30 and 208 <= z <= 212      # 0.3 m of rock taken off here
            new.append(wall_point(sta, z, "R", 0.1 if dug else 0.4))
    p_old, p_new = tmp_path / "260101-scan old.csv", tmp_path / "260102-scan new.csv"
    write_scan(p_old, old)
    write_scan(p_new, new)
    os.utime(p_old, (1, 1))
    prev = cfchange.find_previous(p_new, [p_old, p_new, tmp_path / "notes.csv"])
    assert prev == [p_old]

    res = cfchange.compare(cfg, [p_new], prev, quiet=True)
    st = res["walls"]["R"]["stats"]
    assert [d for d, _ in res["used"]] == ["260101"]
    assert 14 < st["c1"] < 30                              # ~5 m x 4 m dug patch (edges blur over one spacing)
    assert 0.25 < st["max_removed"] < 0.35
    assert res["noise"] == cfchange.MIN_NOISE                # noise-free data: the floor
    assert st["c3"] > 0.8 * (st["compared"] - st["c1"])
    assert st["c4"] < 1.0                                  # nothing moved out
    assert 15 < st["new_area"] < 75                        # the 5 m strip past the old scan
    assert st["proud_before"] > st["proud_now"] - 1e-9 or st["proud_before"] == 0
    assert any("Rock removed by more than" in s for s in cfchange.summary_lines(res))
    assert "nan" not in " ".join(cfchange.summary_lines(res))

    calm = cfchange.compare(cfg, [p_new], prev, proud=5.0, quiet=True)   # nothing red before or now
    lines = " ".join(cfchange.summary_lines(calm))
    assert "nothing there is red on this scan" in lines and "nan" not in lines
    cfchange.cover_page(calm, cfchange.cfmap.load_config(cfg), tmp_path / "calm.pdf")

    pdf = cfchange.cover_page(res, cfchange.cfmap.load_config(cfg), tmp_path / "cover.pdf")
    assert pdf.exists() and pdf.stat().st_size > 10_000


def test_estimate_noise_from_outward_side():
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 0.04, 4000)                      # unchanged rock, 0.04 m scan scatter
    dug = rng.uniform(0.15, 0.6, 1000)                     # plus real removals (positive only)
    band, sigma = cfchange.estimate_noise(np.r_[noise, dug])
    assert 0.035 < sigma < 0.045 and band == np.ceil(200 * sigma) / 100
    band, sigma = cfchange.estimate_noise(np.r_[np.full(10, -0.01), dug])   # too few outward spots
    assert band == cfchange.MIN_NOISE and np.isnan(sigma)


def test_plan_windows_gap_split():
    cfg = {"sheet_length": 40.0, "gap_split": 10.0, "grid": {"major_sta": 10, "minor_sta": 5}}
    s = np.r_[np.linspace(-50.4, 20.2, 300), np.linspace(36.2, 76.3, 200)]
    assert cfchange.cfmap.plan_windows(s, cfg) == [(-50.4, -15.0), (-15.0, 20.2), (36.2, 76.3)]
    cfg["gap_split"] = None                                  # old behaviour unchanged
    assert cfchange.cfmap.plan_windows(s, cfg) == cfchange.cfmap.windows(s, 40.0, 10)


def test_run_with_history_adds_cover(tmp_path):
    import json
    import pymupdf
    rxl = tmp_path / "test.rxl"
    rxl.write_text(rxl_text())
    scans = tmp_path / "scans"
    scans.mkdir()
    grid = [(sta, z) for sta in np.arange(20, 35.1, 0.8) for z in np.arange(205, 213.1, 0.8)]
    write_scan(scans / "260101-wall scan.csv", [wall_point(s, z, "R", 0.4) for s, z in grid])
    new = scans / "260103-wall scan.csv"
    write_scan(new, [wall_point(s, z, "R", 0.1 if s < 26 else 0.4) for s, z in grid])
    os.utime(scans / "260101-wall scan.csv", (1, 1))
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_bytes(b"\xef\xbb\xbf" + json.dumps({    # with a BOM, as PowerShell writes it
        "alignment": "test.rxl", "engine": "section", "wall_names": {"R": "EAST"},
        "history": {"folder": "scans", "pattern": "*scan*.csv"}}).encode())
    res = cfchange.cfmap.run(cfg_path, [new], tmp_path / "out")
    if res["sheet"] is None:
        import pytest
        pytest.skip("sheetwrap not available")
    assert res["changes"]["compared_with"] == ["260101-wall scan.csv"]
    assert res["changes"]["headline"].startswith("ROCK TAKEN OFF ON")
    with pymupdf.open(res["changes"]["sheet"]) as doc:
        assert len(doc) == 2 and "CHANGES SINCE THE LAST SCAN" in doc[0].get_text()


def test_first_scan_has_nothing_to_compare(tmp_path):
    rxl = tmp_path / "test.rxl"
    rxl.write_text(rxl_text())
    cfg = {"alignment": str(rxl), "engine": "section"}
    p = tmp_path / "260102-scan.csv"
    write_scan(p, [wall_point(s, z, "R", 0.2) for s in np.arange(20, 30, 1.0) for z in np.arange(205, 212, 1.0)])
    res = cfchange.compare(cfg, [p], [], quiet=True)
    assert res["walls"]["R"]["stats"]["compared"] == 0
    assert "first scan" in cfchange.summary_lines(res)[0]
    cfchange.cover_page(res, cfchange.cfmap.load_config(cfg), tmp_path / "cover.pdf")


def test_narrow_scan_legend_clears_notes(tmp_path):
    """On a narrow/tall scan (high Z/station aspect), the change-map legend must stay above the NOTES block."""
    import pymupdf
    rxl = tmp_path / "test.rxl"
    rxl.write_text(rxl_text())
    cfg = {"alignment": str(rxl), "engine": "section", "wall_names": {"R": "EAST"}}
    p_old, p_new = tmp_path / "260101-scan.csv", tmp_path / "260102-scan.csv"
    grid = [(s, z) for s in np.arange(20, 30.1, 0.8) for z in np.arange(205, 214.1, 0.8)]
    write_scan(p_old, [wall_point(s, z, "R", 0.35) for s, z in grid])
    write_scan(p_new, [wall_point(s, z, "R", 0.15 if s < 23 else 0.35) for s, z in grid])
    os.utime(p_old, (1, 1))
    res = cfchange.compare(cfg, [p_new], [p_old], quiet=True)
    pdf = cfchange.cover_page(res, cfchange.cfmap.load_config(cfg), tmp_path / "narrow.pdf")
    with pymupdf.open(pdf) as doc:
        pg = doc[0]
        leg_rects = pg.search_for("NEW AREA: NOT SCANNED BEFORE")
        notes_rects = pg.search_for("NOTES")
        assert leg_rects and notes_rects
        # PDF y increases downward: bottom of last legend row must be strictly above top of NOTES heading
        assert leg_rects[0].y1 < notes_rects[0].y0 - 4.0


def test_zones_proud_threshold_in_cfchange(tmp_path):
    rxl = tmp_path / "test.rxl"
    rxl.write_text(rxl_text())
    # Uniform 0.15 m cut across 20..40: outside zone (proud=0.300) NOT red; inside zone 30..40 (proud=0.0) IS red
    p_old, p_new = tmp_path / "260101-scan.csv", tmp_path / "260102-scan.csv"
    grid = [(s, z) for s in np.arange(20, 40.1, 0.8) for z in np.arange(205, 213.1, 0.8)]
    write_scan(p_old, [wall_point(s, z, "R", 0.15) for s, z in grid])
    write_scan(p_new, [wall_point(s, z, "R", 0.15) for s, z in grid])
    os.utime(p_old, (1, 1))
    zones = [{"name": "STRUCTURE", "start": 30.0, "end": 40.0, "proud": 0.0,
              "bands": {"breaks": [-0.3, -0.1, 0.0, 0.1, 0.3],
                        "colors": ["#990000", "#ff0000", "#ff6600", "#ffffff", "#00ac00", "#0000ff"]}}]
    cfg_mix = {"alignment": str(rxl), "engine": "section", "wall_names": {"R": "EAST"}, "zones": zones}
    res = cfchange.compare(cfg_mix, [p_new], [p_old], quiet=True)
    assert res["proud_mixed"] is True and res["proud_range"] == (0.0, 0.3)
    st = res["walls"]["R"]["stats"]
    # Half the wall (30..40) is red under 0-underbreak; the 20..30 half is not red under 0.300
    assert 0.35 * st["compared"] < st["proud_now"] < 0.65 * st["compared"]
    pdf = cfchange.cover_page(res, cfchange.cfmap.load_config(cfg_mix), tmp_path / "mix_cover.pdf")
    assert pdf.exists() and pdf.stat().st_size > 10_000

    # Scan completely inside the 0-underbreak zone
    p_in_old, p_in_new = tmp_path / "260101-in.csv", tmp_path / "260102-in.csv"
    g_in = [(s, z) for s in np.arange(31, 39.1, 0.8) for z in np.arange(205, 213.1, 0.8)]
    write_scan(p_in_old, [wall_point(s, z, "R", 0.15) for s, z in g_in])
    write_scan(p_in_new, [wall_point(s, z, "R", 0.15) for s, z in g_in])
    os.utime(p_in_old, (1, 1))
    res_in = cfchange.compare(cfg_mix, [p_in_new], [p_in_old], quiet=True)
    assert res_in["proud_mixed"] is False and res_in["proud"] == 0.0
    assert res_in["zone_single"]["name"] == "STRUCTURE"
    assert res_in["walls"]["R"]["stats"]["proud_now"] == res_in["walls"]["R"]["stats"]["compared"]
    assert "0 underbreak" in " ".join(cfchange.summary_lines(res_in))
    cfchange.cover_page(res_in, cfchange.cfmap.load_config(cfg_mix), tmp_path / "in_cover.pdf")
