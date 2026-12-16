"""Synthetic tests for surfpatch.fieldqa (JXL setups, backsight/MTA residuals, duplicates, FXL codes, linework, CLI)."""
import json

import pytest

from surfpatch.fieldqa import (
    audit_duplicates,
    audit_feature_codes,
    audit_jxl_setups,
    build_coded_linework,
    read_fxl,
    run_fieldqa,
)
from surfpatch.linework import read_lines

SYNTH_FXL = """<?xml version="1.0" encoding="utf-8"?>
<FeatureDefinitionLibrary>
  <PointFeatureDefinition Code="CP" Name="Control Point" Layer="CONTROL"/>
  <LineFeatureDefinition Code="EOP" Name="Edge of Pavement" Layer="ROAD_EOP"/>
  <PolygonFeatureDefinition Code="PAD" Name="Concrete Pad" Layer="CONC_PAD"/>
  <ControlCodeDefinition Code="ST" Name="Start Line"/>
  <ControlCodeDefinition Code="CLO" Name="Close Line"/>
</FeatureDefinitionLibrary>
"""

SYNTH_JXL = """<?xml version="1.0" encoding="utf-8"?>
<JOBFile product="Trimble Access" productVersion="2025.0" TimeStamp="2026-01-15T08:00:00">
  <Environment>
    <CoordinateSystem>
      <SystemName>LocalGrid</SystemName>
      <ZoneName>Zone1</ZoneName>
      <DatumName>LocalDatum</DatumName>
    </CoordinateSystem>
  </Environment>
  <FieldBook>
    <InstrumentRecord ID="I1">
      <Model>S8 1"</Model>
      <Serial>100001</Serial>
    </InstrumentRecord>
    <TargetRecord ID="T1">
      <Name>360 Prism</Name>
      <PrismConstant>0.002</PrismConstant>
      <TargetHeight>1.600</TargetHeight>
    </TargetRecord>
    <TargetRecord ID="T2">
      <Name>Bad Rod</Name>
      <PrismConstant>0.000</PrismConstant>
      <TargetHeight>5.200</TargetHeight>
    </TargetRecord>
    <PointRecord ID="P1">
      <Name>CP1</Name>
      <Code>CP</Code>
      <Classification>Normal</Classification>
      <Grid><North>1000.000</North><East>2000.000</East><Elevation>100.000</Elevation></Grid>
    </PointRecord>
    <PointRecord ID="P2">
      <Name>CP2</Name>
      <Code>CP</Code>
      <Classification>Normal</Classification>
      <Grid><North>1050.000</North><East>2000.000</East><Elevation>101.000</Elevation></Grid>
    </PointRecord>
    <PointRecord ID="P3">
      <Name>CP3</Name>
      <Code>CP</Code>
      <Classification>Normal</Classification>
      <Grid><North>1000.000</North><East>2050.000</East><Elevation>100.500</Elevation></Grid>
    </PointRecord>
    <StationRecord ID="S1" TimeStamp="2026-01-15T08:10:00">
      <StationName>STN1</StationName>
      <StationType>Resection</StationType>
    </StationRecord>
    <PointRecord ID="P4">
      <Name>STN1</Name>
      <Code>CP</Code>
      <Classification>Normal</Classification>
      <Grid><North>1020.000</North><East>2020.000</East><Elevation>100.200</Elevation></Grid>
    </PointRecord>
    <PointRecord ID="B1">
      <Name>CP1</Name>
      <StationID>S1</StationID>
      <TargetID>T1</TargetID>
      <Classification>BackSight</Classification>
      <ComputedGrid><North>1000.001</North><East>2000.001</East><Elevation>100.000</Elevation></ComputedGrid>
    </PointRecord>
    <PointRecord ID="B2">
      <Name>CP2</Name>
      <StationID>S1</StationID>
      <TargetID>T1</TargetID>
      <Classification>BackSight</Classification>
      <ComputedGrid><North>1050.012</North><East>2000.000</East><Elevation>101.001</Elevation></ComputedGrid>
    </PointRecord>
    <PointRecord ID="B3">
      <Name>CP2</Name>
      <StationID>S1</StationID>
      <TargetID>T1</TargetID>
      <Classification>MTA</Classification>
      <ComputedGrid><North>1050.002</North><East>2000.000</East><Elevation>101.000</Elevation></ComputedGrid>
    </PointRecord>
    <PointRecord ID="SH1">
      <Name>101</Name>
      <Code>EOP1 ST</Code>
      <Classification>Normal</Classification>
      <ComputedGrid><North>1010.000</North><East>2010.000</East><Elevation>100.100</Elevation></ComputedGrid>
    </PointRecord>
    <PointRecord ID="SH2">
      <Name>102</Name>
      <Code>EOP1</Code>
      <Classification>Normal</Classification>
      <ComputedGrid><North>1020.000</North><East>2010.000</East><Elevation>100.200</Elevation></ComputedGrid>
    </PointRecord>
    <PointRecord ID="SH3">
      <Name>103</Name>
      <Code>EOPO</Code>
      <Classification>Normal</Classification>
      <ComputedGrid><North>1030.000</North><East>2010.000</East><Elevation>100.300</Elevation></ComputedGrid>
    </PointRecord>
    <PointRecord ID="SH4">
      <Name>102</Name>
      <Code>EOP1</Code>
      <Classification>Normal</Classification>
      <ComputedGrid><North>1020.010</North><East>2010.000</East><Elevation>100.200</Elevation></ComputedGrid>
    </PointRecord>
  </FieldBook>
</JOBFile>
"""


def test_audit_jxl_setups_backsight_mta_and_target_height(tmp_path):
    jxl = tmp_path / "job.jxl"
    jxl.write_text(SYNTH_JXL, encoding="utf-8")

    res = audit_jxl_setups(str(jxl), bs_tol_mm=5.0, mta_tol_mm=5.0, max_target_ht=4.0)
    assert len(res["setups"]) == 1
    assert len(res["backsights"]) == 2
    assert len(res["target_flags"]) == 1
    assert res["target_flags"][0]["target_height_m"] == pytest.approx(5.2)

    by_bs = {b["backsight"]: b for b in res["backsights"]}
    # CP1 residual ~1.4 mm -> PASS
    assert by_bs["CP1"]["status"] == "PASS"
    # CP2 has BackSight at +12 mm and MTA at +2 mm -> MTA spread 10 mm > 5 mm -> FAIL
    assert by_bs["CP2"]["status"] == "FAIL"
    assert by_bs["CP2"]["spread_h_mm"] == pytest.approx(10.0, abs=0.1)
    assert res["mta_fails"] == 1


def test_fxl_audit_duplicates_and_linework(tmp_path):
    fxl_path = tmp_path / "proj.fxl"
    fxl_path.write_text(SYNTH_FXL, encoding="utf-8")
    fxl = read_fxl(str(fxl_path))
    assert set(fxl.keys()) == {"CP", "EOP", "PAD", "ST", "CLO"}

    shots = [
        {"id": "1", "n": 1000.0, "e": 2000.0, "z": 100.0, "code": "EOP1 ST"},
        {"id": "2", "n": 1010.0, "e": 2000.0, "z": 100.1, "code": "EOP1"},
        {"id": "3", "n": 1010.0, "e": 2010.0, "z": 100.2, "code": "PAD1 ST"},
        {"id": "4", "n": 1010.0, "e": 2015.0, "z": 100.2, "code": "PAD1"},
        {"id": "5", "n": 1015.0, "e": 2015.0, "z": 100.2, "code": "PAD1 CLO"},
        {"id": "6", "n": 1020.0, "e": 2000.0, "z": 100.0, "code": "EOPO"},
        {"id": "6", "n": 1020.02, "e": 2000.0, "z": 100.0, "code": "CP"},
    ]

    cqa = audit_feature_codes(shots, fxl_defs=fxl)
    assert cqa["n_unknown_codes"] == 1
    assert cqa["unknown_flags"][0]["unknown_code"] == "EOPO"
    assert "EOP" in cqa["unknown_flags"][0]["suggestions"]

    dups = audit_duplicates(shots, dup_tol=0.05)
    assert dups["dup_id_count"] == 1
    assert dups["dup_ids"][0]["id"] == "6"
    assert dups["dup_ids"][0]["conflict"] is True

    lines, pts = build_coded_linework(shots, fxl_defs=fxl)
    by_lay = {ln.layer: ln for ln in lines}
    assert "ROAD_EOP" in by_lay and not by_lay["ROAD_EOP"].closed
    assert "CONC_PAD" in by_lay and by_lay["CONC_PAD"].closed
    assert len(pts) == 2  # EOPO (unknown treated as point) + CP


def test_run_fieldqa_end_to_end_and_cli(tmp_path):
    jxl = tmp_path / "day1.jxl"
    jxl.write_text(SYNTH_JXL, encoding="utf-8")
    fxl = tmp_path / "proj.fxl"
    fxl.write_text(SYNTH_FXL, encoding="utf-8")

    out_dir = tmp_path / "out"
    sm, paths = run_fieldqa(
        [str(jxl)],
        str(out_dir),
        fxl_path=str(fxl),
        bs_tol_mm=5.0,
        mta_tol_mm=5.0,
        dup_tol=0.02,
        build_dxf=True,
        name="day1_qa",
    )

    for k in ("pdf", "xlsx", "dxf", "json"):
        assert paths[k]
    assert sm["mta_fails"] == 1
    assert sm["target_height_flags"] == 1
    assert sm["unknown_code_count"] == 1
    assert sm["dup_id_count"] == 1
    assert sm["status"] == "FAIL"

    dxf_lines = read_lines(paths["dxf"])
    assert len(dxf_lines) >= 1
    data = json.loads(open(paths["json"], encoding="utf-8").read())
    assert data["status"] == "FAIL"

    from surfpatch.cli import main
    cli_out = tmp_path / "cli_out"
    main([
        "fieldqa", str(jxl), "--fxl", str(fxl), "--build-dxf",
        "--no-fail-exit", "--out", str(cli_out), "--name", "cli_qa",
    ])
    assert (cli_out / "cli_qa_fieldqa.pdf").exists()
