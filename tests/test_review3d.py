"""review3d: planted mistakes in two made-up lifts must be found, and the page must show the reported volumes."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rxlkit.builder import build_rxl
from rxlkit.roadxml import Corridor
from surfpatch import cli, review3d

N0, E0 = 1000.0, 2000.0


def _csv(path, code, rows):
    path.write_text("".join(f"{path.stem}-{i:03d},{N0 + s:.3f},{E0 + o:.3f},{z:.3f},{code}\n" for i, (s, o, z) in enumerate(rows, 1)), "utf-8")


def _grid(z, s0=10, s1=30, bad=None):
    return [(s, o, z + (bad or {}).get((s, o), 0.0)) for s in range(s0, s1 + 1, 2) for o in (-2, 0, 2)]


@pytest.fixture
def job(tmp_path):
    (tmp_path / "cl.rxl").write_text(build_rxl({
        "name": "CL", "horizontal": {"pis": [{"north": N0, "east": E0}, {"north": N0 + 40.0, "east": E0}]},
        "vertical": {"vpis": [{"station": 0.0, "elevation": 10.0}, {"station": 40.0, "elevation": 10.0}]}}), "utf-8")
    _csv(tmp_path / "26-100-A.csv", "BOT", _grid(10.0))
    _csv(tmp_path / "26-101-A.csv", "TOP1", _grid(10.3))
    _csv(tmp_path / "26-102-A.csv", "BOT2", _grid(10.5))                                    # 0.2 m above the first lift's top
    _csv(tmp_path / "26-103-A.csv", "TOP2", _grid(10.8, bad={(20, 0): 0.4, (12, 2): -0.6}))  # a bust, and one below its bottom

    def rep(name, b, t):
        return {"name": name, "kind": "surf2surf", "bottom_specs": [b], "top_specs": [t], "stations": [10, 30], "sources": {"bottom": [b], "top": [t]}}
    (tmp_path / "job.json").write_text(json.dumps({
        "alignment": "cl.rxl", "year": 2026, "field": {"glob": "{yy}-{doy:03d}-*.csv"},
        "reports": [rep("LIFT 1", [100, "BOT"], [101, "TOP1"]), rep("LIFT 2 </script>", [102, "BOT2"], [103, "TOP2"])]}), "utf-8")
    cfg = tmp_path / "review.json"
    cfg.write_text(json.dumps({"title": "Test <fill>", "jobs": [{"file": "job.json"}],
                               "design": [{"from": 12, "to": 28, "w": 0.8, "h": 0.5, "top": 0, "label": "box"},
                                          {"from": 12, "to": 28, "shape": "circles", "d": 0.1, "x": [0], "z": [0.1, 0.2], "label": "pipes"}]}), "utf-8")
    return cfg


def test_planted_mistakes_are_found_and_volumes_match(job, tmp_path):
    out, lifts, issues = review3d.run(job, tmp_path / "p.html")
    assert lifts[0]["fill"] == pytest.approx(80 * 0.3, abs=1e-6)          # 20 x 4 m, 0.3 thick
    second = [q for q in issues if q["lift"] == 1]
    gap = [q for q in second if q["kind"] == "Gap below this lift"]
    assert len(gap) == 1 and "16.0" in gap[0]["text"] and gap[0]["sev"] == 2    # 80 m2 x 0.2 m
    bust = [q for q in second if q["kind"] == "Shot stands out"]
    assert [round(q["sta"]) for q in bust] == [20] and "above" in bust[0]["text"]
    cut = [q for q in second if q["kind"] == "Top below bottom"]
    assert len(cut) == 1 and cut[0]["sta"] == pytest.approx(12, abs=1.5)
    assert not [q for q in issues if q["lift"] == 0]                      # nothing invented on the clean lift


def test_multilift_stack_with_concrete(job, tmp_path):
    """The same two lifts as a multilift config, the first one concrete: same volumes, and only the fill is listed."""
    from surfpatch import volreport
    from rxlkit.landxml import Surface, write_surfaces
    base = str(tmp_path)
    j = volreport.load_job(tmp_path / "job.json")
    c = Corridor.load(str(tmp_path / "cl.rxl"))
    from surfpatch.fielddata import FieldData
    lifts = []
    for k, r in enumerate(j["reports"]):
        Pb, Fb, Pt, Ft, b = volreport._build_report_surfaces(r, j, c, FieldData(j["field"], 2026, base_dir=base))
        for n, P, F in (("b", Pb, Fb), ("t", Pt, Ft)):
            write_surfaces(tmp_path / f"{k}{n}.xml", [Surface(f"{k}{n}", P, F)])
        from surfpatch import io
        io.write_dxf_polylines(tmp_path / f"{k}.dxf", [b[:, :2]])
        lifts.append({"name": f"L{k}", "date": "Nov 5", "surface": str(tmp_path / f"{k}t.xml"), "bottom": str(tmp_path / f"{k}b.xml"), "boundary": str(tmp_path / f"{k}.dxf")})
    (tmp_path / "stack.json").write_text(json.dumps({"alignment": str(tmp_path / "cl.rxl"), "lifts": lifts}), "utf-8")
    cfg = {"title": "T", "jobs": [{"multilift": "stack.json", "year": 2026, "field": j["field"], "sources": {"L1": [[103, "TOP2"]]}}], "concrete": ["L0"], "order": ["L0", "L1"]}
    (tmp_path / "m.json").write_text(json.dumps(cfg), "utf-8")
    out, got, issues = review3d.run(tmp_path / "m.json", tmp_path / "m.html")
    assert got[0]["fill"] == pytest.approx(24.0, abs=0.02) and got[1]["when"] == "Nov 5" and len(got[1]["used"]) == 33
    assert {q["lift"] for q in issues} == {0}                             # the only listed lift, counted from the page's own list
    assert [q["kind"] for q in issues].count("Gap below this lift") == 1
    data = json.loads(re.search(r"const DATA=(.*?);</script>", out.read_text("utf-8"), re.S).group(1))
    assert [q["name"] for q in data["lifts"]] == ["L1"] and [q["label"] for q in data["design"]] == ["L0"]


def test_page_is_one_safe_file(job, tmp_path):
    assert cli.main(["review3d", str(job), "--out", str(tmp_path / "p.html")]) in (0, None)
    s = (tmp_path / "p.html").read_text("utf-8")
    assert "@@" not in s and "Test &lt;fill&gt;" in s and "LIFT 2 </script>" not in s
    assert not re.search(r'(?:src|href)\s*=\s*["\']?https?://', s)
    node = shutil.which("node") or next((str(p) for p in Path.home().glob(".local/node-*/node.exe")), None)
    if node:
        for i, code in enumerate(re.findall(r"<script>(.*?)</script>", s, re.S)):
            (tmp_path / f"{i}.js").write_text(code, "utf-8")
            r = subprocess.run([node, "--check", str(tmp_path / f"{i}.js")], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr


def test_drawn_solid_is_the_reported_volume():
    # a sloping top crossing a stepped bottom, cut to a slanted boundary: pieces must add up to fill minus cut
    from surfpatch import isopach
    rng = np.random.default_rng(3)
    from scipy.spatial import Delaunay
    Pb, Pt = (np.c_[rng.uniform(0, 10, (60, 2)) + (N0, E0), rng.normal(z, 0.2, 60)] for z in (5.0, 5.2))
    Fb, Ft = Delaunay(Pb[:, [1, 0]]).simplices, Delaunay(Pt[:, [1, 0]]).simplices
    b = np.array([[2, 2], [8, 3], [7, 8], [3, 7]], float) + (E0, N0)
    V, F = review3d.lift_mesh(Pb, Fb, Pt, Ft, b, np.array([E0, N0, 0.0]))
    T = V[F]
    a = 0.5 * np.abs((T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 2, 0] - T[:, 0, 0]) * (T[:, 1, 1] - T[:, 0, 1]))
    r = isopach.isopach((Pb, Fb), (Pt, Ft), polygon=b)
    assert (a * (T[:, :, 2] - T[:, :, 3]).mean(axis=1)).sum() == pytest.approx(r.fill - r.cut, abs=2e-3)


def test_block_and_sweep_are_closed(job):
    c = Corridor.load(str(job.parent / "cl.rxl"))
    off = np.array([E0, N0, 0.0])
    for P, F in (review3d.sweep({"from": 0, "to": 10, "w": 1.0, "h": 0.5, "top": 0}, c, off), review3d.block([[E0, N0], [E0 + 1, N0], [E0 + 1, N0 + 10], [E0, N0 + 10]], 9.5, 10.0, off)):
        E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        assert (np.unique(E, axis=0, return_counts=True)[1] == 2).all()
        assert P[:, 2].min() == pytest.approx(9.5) and P[:, 2].max() == pytest.approx(10.0)


def test_a_sharp_bend_gets_its_corner(tmp_path):
    (tmp_path / "b.rxl").write_text(build_rxl({"name": "B", "horizontal": {"pis": [{"north": N0, "east": E0}, {"north": N0 + 10.3, "east": E0}, {"north": N0 + 10.3, "east": E0 + 10}]},
                                               "vertical": {"vpis": [{"station": 0.0, "elevation": 1.0}, {"station": 20.3, "elevation": 1.0}]}}), "utf-8")
    al = Corridor.load(str(tmp_path / "b.rxl")).alignment
    S = review3d.with_corners(al, np.arange(0, 20.1, 0.5))
    assert np.sum(np.abs(S - 10.3) < 1e-3) == 2
    P = np.array([np.ravel(al.point(float(s), np.zeros(1))) for s in S])
    assert np.hypot(P[:, 0] - N0 - 10.3, P[:, 1] - E0).min() < 1e-3
