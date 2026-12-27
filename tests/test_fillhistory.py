"""fillhistory: a report that counts fill twice or leaves a gap is stopped before its PDF, and issued lifts are remembered."""
import json

import pytest

from surfpatch import cli, fillhistory, volreport
from test_review3d import E0, N0, _csv, _grid, build_rxl


@pytest.fixture
def site(tmp_path):
    (tmp_path / "site.toml").write_text('project = "X"\nfill_history = "hist"\n', "utf-8")
    (tmp_path / "cl.rxl").write_text(build_rxl({
        "name": "CL", "horizontal": {"pis": [{"north": N0, "east": E0}, {"north": N0 + 40.0, "east": E0}]},
        "vertical": {"vpis": [{"station": 0.0, "elevation": 10.0}, {"station": 40.0, "elevation": 10.0}]}}), "utf-8")
    for day, code, z in ((100, "Z0", 10.0), (101, "Z3", 10.3), (102, "Z2", 10.2), (103, "Z5", 10.5), (104, "Z6", 10.6), (105, "Z8", 10.8)):
        _csv(tmp_path / f"26-{day}-A.csv", code, _grid(z))

    def job(name, b, t, **extra):
        day = {"Z0": 100, "Z3": 101, "Z2": 102, "Z5": 103, "Z6": 104, "Z8": 105}
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps({"alignment": "cl.rxl", "year": 2026, "field": {"glob": "{yy}-{doy:03d}-*.csv"}, "out_dir": "out", "reports": [
            {"name": name, "kind": "surf2surf", "bottom_specs": [[day[b], b]], "top_specs": [[day[t], t]], "stations": [10, 30], "sources": {"top": [[day[t], t]]}, **extra}]}), "utf-8")
        return p
    return tmp_path, job


def names(tmp):
    return [l["name"] for l in fillhistory.read(tmp / "hist")[0]]


def test_double_count_stops_the_pdf_until_it_is_explained(site):
    tmp, job = site
    first = volreport.run(job("26-101 A", "Z0", "Z3"))[0]
    assert first["saved"] and first["compared"] == [] and names(tmp) == ["26-101 A"]
    p = job("26-103 B", "Z2", "Z5")                                            # starts 0.1 m down in the first lift: 80 m2 x 0.1
    with pytest.raises(fillhistory.FillCheckError, match=r"8\.00 m³ is counted twice") as e:
        volreport.run(p)
    assert "26-101 A" in str(e.value) and '"double"' in str(e.value)
    assert not list((tmp / "out").glob("26-103*")) and names(tmp) == ["26-101 A"]
    with pytest.raises(SystemExit, match="no PDF written"):
        cli.main(["volreport", str(p)])
    r = volreport.run(job("26-103 B", "Z2", "Z5", accept={"double": "graded down"}))[0]
    assert r["compared"] == ["26-101 A"] and [q["kind"] for q in r["checks"]] == ["Starts inside earlier fill"]
    assert json.loads((tmp / "hist" / "26-103 B.json").read_text("utf-8"))["accept"] == {"double": "graded down"}


def test_gap_stops_and_a_good_lift_does_not(site):
    tmp, job = site
    volreport.run(job("26-101 A", "Z0", "Z3"))
    with pytest.raises(fillhistory.FillCheckError, match=r"16\.00 m³ in between"):
        volreport.run(job("26-104 GAP", "Z5", "Z6"))
    with pytest.raises(fillhistory.FillCheckError, match='"gap"'):              # the reason has to be for the same thing
        volreport.run(job("26-104 GAP", "Z5", "Z6", accept={"double": "no"}))
    good = volreport.run(job("26-103 OK", "Z3", "Z5"))[0]
    assert good["checks"] == [] and names(tmp) == ["26-101 A", "26-103 OK"]


def test_trial_runs_only_read(site, capsys):
    tmp, job = site
    volreport.run(job("26-101 A", "Z0", "Z3"))
    p = job("26-103 OK", "Z3", "Z5")
    assert volreport.run(p, out_dir=tmp / "trial")[0]["saved"] is None
    cli.main(["volreport", str(p), "--check"])
    assert "compared with 26-101 A" in capsys.readouterr().out
    assert names(tmp) == ["26-101 A"] and not (tmp / "out" / "26-103 OK Volume Report.pdf").exists()


def test_reissue_replaces_and_a_renamed_copy_is_recognised(site):
    tmp, job = site
    volreport.run(job("26-101 A", "Z0", "Z3"))
    volreport.run(job("26-103 B", "Z3", "Z5"))
    r = volreport.run(job("26-101 A", "Z0", "Z3"), overwrite=True)[0]           # not compared with itself, keeps its place
    assert r["checks"] == [] and names(tmp) == ["26-101 A", "26-103 B"] and len(list((tmp / "hist" / "SUPERSEDED").glob("*.xml"))) == 1
    r = volreport.run(job("26-103 SAME LIFT", "Z3", "Z5"))[0]
    assert "same area and top as 26-103 B" in r["notes"][0] and r["checks"] == [] and names(tmp) == ["26-101 A", "26-103 B"]


def test_late_report_for_an_older_day_is_checked_against_later_lifts(site):
    tmp, job = site
    volreport.run(job("26-101 A", "Z0", "Z3"))
    volreport.run(job("26-105 C", "Z5", "Z8", accept={"gap": "middle lift to follow"}))
    assert volreport.run(job("26-103 B", "Z3", "Z5"))[0]["checks"] == []          # fills the gap exactly
    fillhistory.remove(tmp / "hist", "26-103 B")
    with pytest.raises(fillhistory.FillCheckError, match="26-105 C, placed later"):
        volreport.run(job("26-104 TOO HIGH", "Z3", "Z6"))
    assert names(tmp) == ["26-101 A", "26-105 C"]


def test_cut_reports_and_jobs_that_opt_out_are_left_alone(site):
    tmp, job = site
    volreport.run(job("26-101 A", "Z0", "Z3"))
    assert volreport.run(job("26-103 CUT", "Z2", "Z5", mode="cut"))[0]["checks"] == []
    p = job("26-103 B", "Z2", "Z5"); d = json.loads(p.read_text("utf-8")); d["fill_history"] = None; p.write_text(json.dumps(d), "utf-8")
    assert volreport.run(p)[0]["saved"] is None
    assert names(tmp) == ["26-101 A"]


def test_a_history_that_cannot_be_read_is_said_out_loud(site):
    tmp, job = site
    volreport.run(job("26-101 A", "Z0", "Z3"))
    (tmp / "hist" / "26-101 A.xml").unlink()
    assert "26-101 A: could not be read" in volreport.run(job("26-103 B", "Z3", "Z5"), out_dir=tmp / "t")[0]["notes"][0]
