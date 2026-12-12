"""Synthetic unit tests for multi-lift TIN helpers (surfpatch.tinbuild) and Trimble Access .jxl/.job IO (surfpatch.io)."""
import math
import struct

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from surfpatch import compare, io, tinbuild


# ---------------------------------------------------------------- tinbuild helpers

def test_weld_clean_tin_and_max_edge():
    # Two co-located shots at (1000, 2000) differing in Z, plus an outlier 20 m away
    pts = np.array([
        [1000.0, 2000.0, 10.0],
        [1000.005, 2000.005, 10.5],
        [1000.0, 2004.0, 10.0],
        [1004.0, 2004.0, 10.0],
        [1004.0, 2000.0, 10.0],
        [1025.0, 2000.0, 10.0],  # outlier 21 m away
    ])
    wh = tinbuild.weld(pts, tol=0.02, keep="highest")
    wl = tinbuild.weld(pts, tol=0.02, keep="lowest")
    assert len(wh) == 5 and len(wl) == 5
    # At (1000, 2000), highest keeps 10.5 and lowest keeps 10.0
    z_hi = wh[np.argmin(np.hypot(wh[:, 0] - 1000, wh[:, 1] - 2000)), 2]
    z_lo = wl[np.argmin(np.hypot(wl[:, 0] - 1000, wl[:, 1] - 2000)), 2]
    assert z_hi == pytest.approx(10.5)
    assert z_lo == pytest.approx(10.0)

    # tin_max_edge drops long triangles to the outlier and drops the unused outlier vertex
    P, F = tinbuild.tin_max_edge(pts, max_edge=6.0)
    assert len(P) == 4
    assert len(F) == 2
    fp = tinbuild.tin_footprint(P, F)
    assert fp.area == pytest.approx(15.98, abs=1e-3)


def test_clean_tin_fixes_winding_and_degenerate_faces():
    P = np.array([
        [1000.0, 2000.0, 10.0],
        [1000.0, 2005.0, 10.0],
        [1005.0, 2000.0, 10.0],
        [1010.0, 2010.0, 10.0],  # unused
    ])
    # Face 0 is CW (negative area); face 1 is degenerate (collinear)
    F = np.array([[0, 2, 1], [0, 1, 0]])
    Pc, Fc = tinbuild.clean_tin(P, F)
    assert len(Pc) == 3
    assert len(Fc) == 1
    from rxlkit.tin import plan_areas
    assert plan_areas(Pc, Fc)[0] > 0


def test_keyhole_ring_preserves_area_with_hole():
    outer = [(2000, 1000), (2020, 1000), (2020, 1020), (2000, 1020)]
    hole = [(2006, 1006), (2014, 1006), (2014, 1014), (2006, 1014)]
    poly = Polygon(outer, [hole])
    ring = tinbuild.keyhole_ring(poly)
    assert ring.ndim == 2 and ring.shape[1] == 2
    # Shoelace area of keyhole ring equals outer - hole = 400 - 64 = 336 m2
    assert io.polygon_area(ring) == pytest.approx(336.0, rel=1e-6)


def test_clip_tin_and_composite_tin_exact_planes():
    # Outer flat plane at Z = 100 over 20 x 20 m
    outer_pts = np.array([
        [1000.0, 2000.0, 100.0],
        [1000.0, 2020.0, 100.0],
        [1020.0, 2020.0, 100.0],
        [1020.0, 2000.0, 100.0],
    ])
    Po, Fo = tinbuild.tin_from_points(outer_pts)

    # Inner elevated pad at Z = 102 over 6 x 6 m in the centre
    inner_pts = np.array([
        [1007.0, 2007.0, 102.0],
        [1007.0, 2013.0, 102.0],
        [1013.0, 2013.0, 102.0],
        [1013.0, 2007.0, 102.0],
    ])
    Pi, Fi = tinbuild.tin_from_points(inner_pts)

    # Clip outer to a 10 x 10 box
    clipped_P, clipped_F = tinbuild.clip_tin(Po, Fo, Polygon([(2005, 1005), (2015, 1005), (2015, 1015), (2005, 1015)]))
    assert tinbuild.tin_footprint(clipped_P, clipped_F).area == pytest.approx(100.0, rel=1e-5)

    # Composite: inner (102) over outer (100)
    Pc, Fc = tinbuild.composite_tin((Pi, Fi), (Po, Fo), gap=0.01)
    s = compare.Sampler(Pc, Fc)
    # Centre of inner pad = 102.0; outer corner = 100.0
    zs = s(np.array([2010.0, 2002.0]), np.array([1010.0, 1002.0]))
    assert zs[0] == pytest.approx(102.0, abs=1e-4)
    assert zs[1] == pytest.approx(100.0, abs=1e-4)


def test_stack_lifts_monotonic_bands():
    base = np.array([10.0, 10.0, 10.0, np.nan])
    l1 = np.array([10.5, 10.2, np.nan, 10.5])
    l2 = np.array([10.4, 10.8, 10.6, 10.8])  # lift 2 below lift 1 at idx 0 -> skipped there
    bands = tinbuild.stack_lifts(base, [l1, l2])
    assert len(bands) == 2
    lo1, hi1 = bands[0]
    lo2, hi2 = bands[1]
    assert lo1[0] == pytest.approx(10.0) and hi1[0] == pytest.approx(10.5)
    assert np.isnan(lo2[0]) and np.isnan(hi2[0])
    assert lo2[1] == pytest.approx(10.2) and hi2[1] == pytest.approx(10.8)
    assert lo2[2] == pytest.approx(10.0) and hi2[2] == pytest.approx(10.6)
    assert np.isnan(lo1[3]) and np.isnan(lo2[3])


# ---------------------------------------------------------------- Trimble Access .jxl / .job IO

def test_read_jxl_skips_deleted_and_keeps_latest(tmp_path):
    jxl = tmp_path / "sample.jxl"
    jxl.write_text("""<?xml version="1.0" encoding="utf-8"?>
<JOBFile>
  <FieldBook>
    <PointRecord TimeStamp="2026-01-01T08:00:00">
      <Name>PT-001</Name>
      <Code>GRV</Code>
      <Method>RTK</Method>
      <ComputedGrid><North>1000.123</North><East>2000.456</East><Elevation>50.500</Elevation></ComputedGrid>
    </PointRecord>
    <PointRecord TimeStamp="2026-01-01T08:05:00">
      <Name>PT-001</Name>
      <Code>GRV_REV</Code>
      <Method>RTK</Method>
      <ComputedGrid><North>1000.200</North><East>2000.500</East><Elevation>50.600</Elevation></ComputedGrid>
    </PointRecord>
    <PointRecord TimeStamp="2026-01-01T08:10:00">
      <Name>PT-002</Name>
      <Code>BAD</Code>
      <Deleted>true</Deleted>
      <ComputedGrid><North>1005.000</North><East>2005.000</East><Elevation>51.000</Elevation></ComputedGrid>
    </PointRecord>
  </FieldBook>
</JOBFile>""", encoding="utf-8")

    shots = io.read_jxl(jxl)
    assert len(shots) == 1
    assert shots.name == ["PT-001"]
    assert shots.code == ["GRV_REV"]
    assert shots.points[0] == pytest.approx([1000.200, 2000.500, 50.600])

    all_recs = io.read_jxl_records(jxl, include_deleted=True)
    assert len(all_recs) == 2


def test_decode_job_rtk_and_job_strings(tmp_path):
    # Synthetic binary .job payload: base triple (45.0 deg N, -120.0 deg E, h=100.0 m) + rover vector
    base_lat, base_lon, base_h = math.radians(45.0), math.radians(-120.0), 100.0
    rover_lat, rover_lon, rover_h = math.radians(45.0005), math.radians(-119.9995), 102.5
    bx, by, bz = io._geo2ecef(base_lat, base_lon, base_h)
    rx, ry, rz = io._geo2ecef(rover_lat, rover_lon, rover_h)
    vec = (rx - bx, ry - by, rz - bz)

    name = b"26-001-TST-001"
    # Place base triple, then name, pad to offset 56 from name start, then pack (dX, dY, dZ)
    payload = (
        b"HEADER_TEST\x00"
        + struct.pack("<ddd", base_lat, base_lon, base_h)
        + b"\x00" * 12
        + name
        + b"\x00" * (56 - len(name))
        + struct.pack("<ddd", *vec)
        + b"\x00FOOTER_CODE\x00"
    )
    job = tmp_path / "synthetic.job"
    job.write_bytes(payload)

    strs = io.job_strings(job, min_len=6)
    assert "HEADER_TEST" in strs and "26-001-TST-001" in strs and "FOOTER_CODE" in strs

    pts = io.decode_job_rtk(
        job,
        name_re=r"26-\d{3}-[A-Z]+-\d{3}",
        base_lat_deg=(44.9, 45.1),
        base_lon_deg=(-120.1, -119.9),
        shift=(0.0, 0.0, -1.5),
    )
    assert len(pts) == 1
    p = pts[0]
    assert p["name"] == "26-001-TST-001"
    assert p["lat_deg"] == pytest.approx(45.0005, abs=1e-7)
    assert p["lon_deg"] == pytest.approx(-119.9995, abs=1e-7)
    assert p["h_ell"] == pytest.approx(102.5, abs=1e-4)
    assert p["Z"] == pytest.approx(101.0, abs=1e-4)
    assert p["N"] is None and p["E"] is None


def _make_synthetic_ole2_msg(subject, body, att_name=None, att_bytes=b""):
    """Build a minimal valid OLE2 compound file (.msg) in memory for testing io.read_msg."""
    sec_sz = 512
    # Streams (all stored in regular sectors >= 4096 cutoff by setting mini_cutoff = 0)
    streams = [
        ("__substg1.0_0037001F", subject.encode("utf-16-le")),
        ("__substg1.0_1000001F", body.encode("utf-16-le")),
    ]
    att_streams = []
    if att_name is not None:
        att_streams = [
            ("__substg1.0_3707001F", att_name.encode("utf-16-le")),
            ("__substg1.0_37010102", att_bytes),
        ]

    # Sector layout:
    # 0 = FAT, 1..2 = Directory (2 sectors = 1024 bytes, holds up to 8 entries), 3.. = stream data sectors
    next_sec = 3
    stream_info = []
    data_secs = bytearray()
    fat = [0xFFFFFFFD, 2, 0xFFFFFFFE]  # sec 0 = FATSECT, sec 1->2 = dir chain
    for name, raw in streams + att_streams:
        start = next_sec
        n_secs = max(1, (len(raw) + sec_sz - 1) // sec_sz)
        padded = raw + b"\x00" * (n_secs * sec_sz - len(raw))
        data_secs.extend(padded)
        for k in range(n_secs):
            fat.append(start + k + 1 if k < n_secs - 1 else 0xFFFFFFFE)
        next_sec += n_secs
        stream_info.append((name, start, len(raw)))

    while len(fat) < 128:
        fat.append(0xFFFFFFFF)

    def dir_entry(name, obj_type, left, right, child, start_sec, size):
        enc = (name + "\x00").encode("utf-16-le") if name else b""
        buf = bytearray(128)
        buf[:len(enc)] = enc
        struct.pack_into("<H", buf, 64, len(enc))
        buf[66] = obj_type
        buf[67] = 1  # black node
        struct.pack_into("<III", buf, 68, left, right, child)
        struct.pack_into("<II", buf, 116, start_sec, size)
        return bytes(buf)

    # Directory entries:
    # 0: Root Entry (child=1)
    # 1: subject (right=2)
    # 2: body (right=3 if att else NONE)
    # 3: __attach_version1.0_#00000000 (type=1, child=4)
    # 4: att_name (right=5)
    # 5: att_data
    NONE = 0xFFFFFFFF
    dirs = [
        dir_entry("Root Entry", 5, NONE, NONE, 1, NONE, 0),
        dir_entry(stream_info[0][0], 2, NONE, 2, NONE, stream_info[0][1], stream_info[0][2]),
        dir_entry(stream_info[1][0], 2, NONE, 3 if att_name else NONE, NONE, stream_info[1][1], stream_info[1][2]),
    ]
    if att_name is not None:
        dirs.append(dir_entry("__attach_version1.0_#00000000", 1, NONE, NONE, 4, 0, 0))
        dirs.append(dir_entry(stream_info[2][0], 2, NONE, 5, NONE, stream_info[2][1], stream_info[2][2]))
        dirs.append(dir_entry(stream_info[3][0], 2, NONE, NONE, NONE, stream_info[3][1], stream_info[3][2]))
    dir_sec = b"".join(dirs)
    dir_sec += b"\x00" * (2 * sec_sz - len(dir_sec))

    hdr = bytearray(sec_sz)
    hdr[0:8] = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
    struct.pack_into("<HH", hdr, 24, 0x003E, 0x0003)
    struct.pack_into("<HHH", hdr, 28, 0xFFFE, 9, 6)  # sector_shift=9 (512), mini=6 (64)
    struct.pack_into("<IIIIIII", hdr, 44, 1, 1, 0, 0, NONE, 0, NONE)  # 1 FAT, dir=1, mini_cutoff=0
    difat = [0] + [NONE] * 108
    struct.pack_into("<109I", hdr, 76, *difat)

    fat_sec = struct.pack("<128I", *fat[:128])
    return bytes(hdr) + fat_sec + dir_sec + bytes(data_secs)


def test_read_msg_extracts_subject_body_and_attachment(tmp_path):
    raw = _make_synthetic_ole2_msg("Field Update", "Please check Sta 0+050.", "notes.txt", b"hello survey")
    msg_file = tmp_path / "update.msg"
    msg_file.write_bytes(raw)
    out_dir = tmp_path / "att"

    res = io.read_msg(msg_file, extract_dir=out_dir)
    assert res["subject"] == "Field Update"
    assert res["text"] == "Please check Sta 0+050."
    assert len(res["attachments"]) == 1
    assert res["attachments"][0]["name"] == "notes.txt"
    assert res["attachments"][0]["data"] == b"hello survey"
    assert (out_dir / "notes.txt").read_bytes() == b"hello survey"

    bad = tmp_path / "not_ole.msg"
    bad.write_bytes(b"not an ole2 file")
    with pytest.raises(ValueError):
        io.read_msg(bad)

