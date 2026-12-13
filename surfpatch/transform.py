"""2D/3D Helmert coordinate transformation & site calibration (TBC Transform / Site Calibration equivalent).

    python -m surfpatch transform INPUT --out DIR --control SRC.csv TGT.csv [--no-scale]
    python -m surfpatch transform INPUT --out DIR --dn 1.2 --de -0.5 --dz 0.1 [--rot-deg 0.05] [--scale 1.0]

Supports transforming CSV points (PNEZD), DXF linework/points, LandXML TINs, and LAS/LAZ point clouds.
When `--control SRC.csv TGT.csv` is given, matches common point IDs, solves a 2D similarity (Helmert:
translation + rotation + optional scale) + vertical shift (dZ), reports per-control residuals (mm),
scale factor (ppm), and rotation (DMS), then transforms INPUT!
"""
from __future__ import annotations

import csv
import json
import math
import os

import numpy as np

from .linework import Line, dms, read_ground, read_lines, read_points_dxf, write_lines_dxf, write_pnezd


def solve_helmert_2d(src: np.ndarray, tgt: np.ndarray, allow_scale: bool = True) -> dict:
    """Solve 2D Helmert similarity (E, N) + vertical shift (Z) from matched (N, E, Z) control pairs.

    Coordinate convention: (N, E, Z). Rotation `rot_deg` is clockwise (survey azimuth convention)
    around the source centroid `(src_n0, src_e0)`.
    """
    S = np.asarray(src, float)
    T = np.asarray(tgt, float)
    if S.shape != T.shape or S.ndim != 2 or S.shape[1] < 2 or len(S) < 2:
        raise ValueError("solve_helmert_2d requires at least 2 matched (N, E[, Z]) control pairs")

    # Work in (E, N) right-handed plan coordinates; CW rotation by theta maps (x, y) -> (x cos t + y sin t, -x sin t + y cos t)
    s_en = S[:, [1, 0]]
    t_en = T[:, [1, 0]]
    s0 = s_en.mean(axis=0)
    t0 = t_en.mean(axis=0)
    ds = s_en - s0
    dt = t_en - t0

    # Linear least squares for a = k*cos(theta), b = k*sin(theta):
    #   dt_e =  a * ds_e + b * ds_n
    #   dt_n = -b * ds_e + a * ds_n
    denom = float(np.sum(ds[:, 0] ** 2 + ds[:, 1] ** 2))
    if denom < 1e-12:
        raise ValueError("control points are coincident")
    a = float(np.sum(ds[:, 0] * dt[:, 0] + ds[:, 1] * dt[:, 1])) / denom
    b = float(np.sum(ds[:, 1] * dt[:, 0] - ds[:, 0] * dt[:, 1])) / denom

    k = math.hypot(a, b) if allow_scale else 1.0
    theta_rad = math.atan2(b, a)  # CW rotation
    rot_deg = math.degrees(theta_rad)
    scale_ppm = (k - 1.0) * 1e6

    # Vertical shift
    has_z = S.shape[1] >= 3 and T.shape[1] >= 3 and np.all(np.isfinite(S[:, 2])) and np.all(np.isfinite(T[:, 2]))
    dz = float(np.mean(T[:, 2] - S[:, 2])) if has_z else 0.0

    # Compute residuals
    pred = apply_helmert_2d(
        S,
        origin_ne=(float(s0[1]), float(s0[0])),
        dn=float(t0[1] - s0[1]),
        de=float(t0[0] - s0[0]),
        dz=dz,
        rot_deg=rot_deg,
        scale=k,
    )
    res = T[:, :3] - pred[:, :3] if has_z else np.column_stack([T[:, :2] - pred[:, :2], np.zeros(len(S))])
    res_h = np.hypot(res[:, 0], res[:, 1])

    return {
        "count": int(len(S)),
        "origin_n": float(s0[1]),
        "origin_e": float(s0[0]),
        "dn": float(t0[1] - s0[1]),
        "de": float(t0[0] - s0[0]),
        "dz": dz,
        "rot_deg": rot_deg,
        "rot_dms": dms(rot_deg, sec_dec=2),
        "scale": float(k),
        "scale_ppm": float(scale_ppm),
        "rms_n_mm": float(np.sqrt(np.mean(res[:, 0] ** 2)) * 1000.0),
        "rms_e_mm": float(np.sqrt(np.mean(res[:, 1] ** 2)) * 1000.0),
        "rms_h_mm": float(np.sqrt(np.mean(res_h ** 2)) * 1000.0),
        "rms_z_mm": float(np.sqrt(np.mean(res[:, 2] ** 2)) * 1000.0) if has_z else 0.0,
        "max_h_mm": float(np.max(res_h) * 1000.0),
        "residuals": res,
    }


def apply_helmert_2d(
    pts: np.ndarray,
    dn: float = 0.0,
    de: float = 0.0,
    dz: float = 0.0,
    rot_deg: float = 0.0,
    scale: float = 1.0,
    origin_ne: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Apply 2D Helmert (scale, CW rotation about `origin_ne`, translation) + `dz` to (n, 3) (N, E, Z)."""
    P = np.asarray(pts, float)
    out = P.copy()
    th = math.radians(rot_deg)
    c, s = scale * math.cos(th), scale * math.sin(th)
    n0, e0 = float(origin_ne[0]), float(origin_ne[1])
    de_in = P[:, 1] - e0
    dn_in = P[:, 0] - n0
    # CW rotation: e' = e0 + de + (c * de_in + s * dn_in), n' = n0 + dn + (-s * de_in + c * dn_in)
    out[:, 1] = e0 + de + (c * de_in + s * dn_in)
    out[:, 0] = n0 + dn + (-s * de_in + c * dn_in)
    if P.shape[1] >= 3:
        out[:, 2] = P[:, 2] + dz
    return out


def run_transform(
    input_path: str,
    out_dir: str,
    control_src: str | None = None,
    control_tgt: str | None = None,
    allow_scale: bool = True,
    dn: float = 0.0,
    de: float = 0.0,
    dz: float = 0.0,
    rot_deg: float = 0.0,
    scale: float = 1.0,
    origin_ne: tuple[float, float] = (0.0, 0.0),
    name: str | None = None,
) -> dict:
    """CLI runner for `surfpatch transform`: solves optional Helmert calibration and transforms CSV/DXF/XML/LAZ."""
    from .io import read_shots

    os.makedirs(out_dir, exist_ok=True)
    stem = name or os.path.splitext(os.path.basename(input_path))[0]
    cal = None
    res_csv = None

    if control_src and control_tgt:
        s_sh = read_shots(control_src)
        t_sh = read_shots(control_tgt)
        sn, sp = s_sh.name, s_sh.points
        tn, tp = t_sh.name, t_sh.points
        s_map = {str(k).strip().upper(): p for k, p in zip(sn, sp)}
        t_map = {str(k).strip().upper(): p for k, p in zip(tn, tp)}
        common = [k for k in s_map if k in t_map]
        if len(common) < 2:
            raise ValueError(f"need at least 2 matching control point IDs (found {len(common)})")
        cal = solve_helmert_2d(
            np.array([s_map[k] for k in common], float),
            np.array([t_map[k] for k in common], float),
            allow_scale=allow_scale,
        )
        dn, de, dz = cal["dn"], cal["de"], cal["dz"]
        rot_deg, scale = cal["rot_deg"], cal["scale"]
        origin_ne = (cal["origin_n"], cal["origin_e"])

        res_csv = os.path.join(out_dir, f"{stem}_calibration_residuals.csv")
        with open(res_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["point_id", "dn_mm", "de_mm", "dh_mm", "dz_mm"])
            for cid, r in zip(common, cal["residuals"]):
                w.writerow([cid, f"{r[0]*1000:+.2f}", f"{r[1]*1000:+.2f}", f"{math.hypot(r[0], r[1])*1000:.2f}", f"{r[2]*1000:+.2f}"])

    ext = os.path.splitext(input_path)[1].lower()
    out_file = os.path.join(out_dir, f"{stem}_transformed{ext}")

    if ext == ".xml":
        from rxlkit.landxml import Surface, write_surfaces
        P, F = read_ground(input_path)
        P2 = apply_helmert_2d(P, dn=dn, de=de, dz=dz, rot_deg=rot_deg, scale=scale, origin_ne=origin_ne)
        write_surfaces(out_file, [Surface(f"{stem}_transformed", P2, F)])
    elif ext == ".dxf":
        lines = read_lines(input_path)
        pts = read_points_dxf(input_path)
        t_lines = [
            Line(ln.name, apply_helmert_2d(ln.pts, dn=dn, de=de, dz=dz, rot_deg=rot_deg, scale=scale, origin_ne=origin_ne), ln.layer, ln.closed)
            for ln in lines
        ]
        t_pts = []
        if pts:
            arr = np.array([[p[1], p[2], p[3]] for p in pts], float)
            arr2 = apply_helmert_2d(arr, dn=dn, de=de, dz=dz, rot_deg=rot_deg, scale=scale, origin_ne=origin_ne)
            t_pts = [(p[0], float(q[0]), float(q[1]), float(q[2]), "TRANSFORMED") for p, q in zip(pts, arr2)]
        write_lines_dxf(out_file, t_lines, points=t_pts)
    elif ext in (".las", ".laz"):
        import laspy
        las = laspy.read(input_path)
        P = np.column_stack([np.asarray(las.y, float), np.asarray(las.x, float), np.asarray(las.z, float)])
        P2 = apply_helmert_2d(P, dn=dn, de=de, dz=dz, rot_deg=rot_deg, scale=scale, origin_ne=origin_ne)
        las.x = P2[:, 1]
        las.y = P2[:, 0]
        las.z = P2[:, 2]
        las.write(out_file)
    else:
        sh = read_shots(input_path)
        names, P = sh.name, sh.points
        P2 = apply_helmert_2d(P, dn=dn, de=de, dz=dz, rot_deg=rot_deg, scale=scale, origin_ne=origin_ne)
        write_pnezd(out_file, [(nm, float(q[0]), float(q[1]), float(q[2]), "TRANSFORMED") for nm, q in zip(names, P2)])

    params = {
        "dn": dn, "de": de, "dz": dz, "rot_deg": rot_deg, "scale": scale,
        "scale_ppm": (scale - 1.0) * 1e6, "origin_n": origin_ne[0], "origin_e": origin_ne[1],
        "output": out_file,
    }
    if cal is not None:
        params["calibration"] = {k: v for k, v in cal.items() if k != "residuals"}
    if res_csv:
        params["residuals_csv"] = res_csv
    json_path = os.path.join(out_dir, f"{stem}_transform.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
    params["json"] = json_path
    return params
