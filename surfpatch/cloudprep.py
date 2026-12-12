"""Point cloud preparation, noise filtering, bare-earth ground extraction, and normal segmentation.

Replaces Cyclone 3DR `SCloud.ReduceBest`, `SCloud.NoiseReductionSplit`, `SSurveying.ExtractGround`,
and `SSurveying.WallsAndFloors` in pure Python:

    python -m surfpatch cloudprep INPUT --out DIR [--thin 0.10] [--sor] [--ground] [--walls-floors] [--tin]

All coordinates are site metres in (north, east, z) order (matching rxlkit and surfpatch.linework).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from scipy.ndimage import grey_opening
from scipy.spatial import cKDTree

from .cloudgeom import read_cloud_nez
from .linework import write_pnezd


def thin_cloud(pts: np.ndarray, voxel_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Uniform spatial thinning: keeps the point closest to each `voxel_m` cube center.

    Returns (thinned_pts, kept_indices).
    """
    if voxel_m <= 0:
        raise ValueError(f"voxel_m must be > 0, got {voxel_m}")
    P = np.asarray(pts, float)
    if len(P) == 0:
        return P.copy(), np.zeros(0, dtype=int)

    p0 = P.min(axis=0)
    ijk = np.floor((P - p0) / voxel_m).astype(np.int64)
    centers = p0 + (ijk + 0.5) * voxel_m
    d2 = np.sum((P - centers) ** 2, axis=1)

    # Sort by voxel key then distance-to-center so first occurrence in each voxel wins
    order = np.lexsort((d2, ijk[:, 2], ijk[:, 1], ijk[:, 0]))
    ijk_s = ijk[order]
    diff = np.any(ijk_s[1:] != ijk_s[:-1], axis=1)
    first = np.concatenate([[0], np.nonzero(diff)[0] + 1])
    kept = np.sort(order[first])
    return P[kept], kept


def sor_filter(pts: np.ndarray, k: int = 12, std_ratio: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """Statistical Outlier Removal (SOR): drops isolated noise/flying points.

    Returns (clean_pts, inlier_mask).
    """
    P = np.asarray(pts, float)
    n = len(P)
    if n <= k + 1:
        return P.copy(), np.ones(n, dtype=bool)
    tree = cKDTree(P)
    dists, _ = tree.query(P, k=k + 1)
    mean_d = dists[:, 1:].mean(axis=1)
    mu = float(np.mean(mean_d))
    sig = float(np.std(mean_d))
    thresh = mu + std_ratio * max(sig, 1e-9)
    mask = mean_d <= thresh
    return P[mask], mask


def extract_ground(
    pts: np.ndarray,
    cell: float = 0.5,
    window_cells: int = 3,
    max_dz: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Bare-earth ground extraction using a morphological opening envelope on a minimum-Z grid.

    Separates ground points from vegetation, vehicles, equipment, and buildings.
    Returns (ground_pts, ground_mask).
    """
    P = np.asarray(pts, float)
    n = len(P)
    if n < 10:
        return P.copy(), np.ones(n, dtype=bool)

    n0, e0 = float(P[:, 0].min()), float(P[:, 1].min())
    n1, e1 = float(P[:, 0].max()), float(P[:, 1].max())
    ny = max(2, int(math.ceil((n1 - n0) / cell)) + 1)
    nx = max(2, int(math.ceil((e1 - e0) / cell)) + 1)

    iy = np.clip(np.floor((P[:, 0] - n0) / cell).astype(int), 0, ny - 1)
    ix = np.clip(np.floor((P[:, 1] - e0) / cell).astype(int), 0, nx - 1)

    # Minimum elevation per cell (robust to overhead vegetation/vehicles)
    z_grid = np.full((ny, nx), np.inf, dtype=float)
    np.minimum.at(z_grid, (iy, ix), P[:, 2])

    # Fill empty cells via nearest valid cell using KDTree on grid centers
    valid = np.isfinite(z_grid)
    if not valid.all():
        vr, vc = np.nonzero(valid)
        er, ec = np.nonzero(~valid)
        t = cKDTree(np.column_stack([vr, vc]))
        _, nn = t.query(np.column_stack([er, ec]))
        z_grid[er, ec] = z_grid[vr[nn], vc[nn]]

    # Morphological grey opening removes positive bumps (buildings/trucks/trees) while preserving terrain
    w = max(3, int(window_cells) | 1)
    opened = grey_opening(z_grid, size=(w, w))
    # Never let opened ground sit above the actual local minimum
    ground_env = np.minimum(z_grid, opened)

    dz = P[:, 2] - ground_env[iy, ix]
    mask = dz <= max_dz
    return P[mask], mask


def segment_walls_floors(
    pts: np.ndarray,
    k: int = 15,
    floor_max_deg: float = 20.0,
    wall_min_deg: float = 70.0,
) -> dict:
    """Estimate local PCA surface normals and classify scan points into `floor`, `wall`, and `other`.

    Returns dict with boolean masks (`floor_mask`, `wall_mask`, `other_mask`), `tilt_deg`, and counts.
    """
    P = np.asarray(pts, float)
    n = len(P)
    if n < max(k, 4):
        raise ValueError(f"need at least {max(k, 4)} points for normal segmentation")

    kk = min(k, n)
    tree = cKDTree(P)
    _, idx = tree.query(P, k=kk)
    nbrs = P[idx]  # (n, kk, 3)
    centered = nbrs - nbrs.mean(axis=1, keepdims=True)
    # Covariance (n, 3, 3) -> smallest eigenvector is normal
    cov = np.einsum("nki,nkj->nij", centered, centered) / max(kk - 1, 1)
    _, vecs = np.linalg.eigh(cov)
    normals = vecs[:, :, 0]  # smallest eigenvalue's eigenvector
    nz = np.abs(normals[:, 2])
    tilt_deg = np.degrees(np.arccos(np.clip(nz, 0.0, 1.0)))

    floor_mask = tilt_deg <= floor_max_deg
    wall_mask = tilt_deg >= wall_min_deg
    other_mask = ~(floor_mask | wall_mask)

    return {
        "count": n,
        "floor_count": int(floor_mask.sum()),
        "wall_count": int(wall_mask.sum()),
        "other_count": int(other_mask.sum()),
        "floor_mask": floor_mask,
        "wall_mask": wall_mask,
        "other_mask": other_mask,
        "tilt_deg": tilt_deg,
    }


def _write_cloud(path: str, pts: np.ndarray, prefix: str = "P") -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".las", ".laz"):
        import laspy
        hdr = laspy.LasHeader(point_format=3, version="1.4")
        hdr.scales = np.array([0.001, 0.001, 0.001])
        hdr.offsets = np.array([float(pts[:, 1].min()), float(pts[:, 0].min()), float(pts[:, 2].min())]) if len(pts) else np.zeros(3)
        las = laspy.LasData(hdr)
        las.x = pts[:, 1]  # East
        las.y = pts[:, 0]  # North
        las.z = pts[:, 2]
        las.write(path)
        return path
    rows = [(f"{prefix}{i}", float(p[0]), float(p[1]), float(p[2]), prefix) for i, p in enumerate(pts, 1)]
    write_pnezd(path, rows)
    return path


def run_cloudprep(
    input_path: str,
    out_dir: str,
    thin_m: float | None = None,
    do_sor: bool = False,
    sor_k: int = 12,
    sor_std: float = 2.5,
    do_ground: bool = False,
    ground_cell: float = 0.5,
    ground_dz: float = 0.25,
    do_walls_floors: bool = False,
    build_tin: bool = False,
    tin_max_edge: float = 5.0,
    name: str | None = None,
) -> dict:
    """CLI runner for `surfpatch cloudprep`."""
    P = read_cloud_nez(input_path)
    n_in = len(P)
    stem = name or os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    out_ext = ".laz" if input_path.lower().endswith((".las", ".laz")) else ".csv"

    summary: dict = {"input": os.path.basename(input_path), "points_in": n_in}
    written: dict[str, str] = {}

    if thin_m is not None and thin_m > 0:
        P, _ = thin_cloud(P, voxel_m=thin_m)
        summary["after_thin"] = len(P)

    if do_sor:
        P, _ = sor_filter(P, k=sor_k, std_ratio=sor_std)
        summary["after_sor"] = len(P)

    if do_ground:
        P_gnd, mask = extract_ground(P, cell=ground_cell, max_dz=ground_dz)
        P_non = P[~mask]
        summary["ground_points"] = len(P_gnd)
        summary["non_ground_points"] = len(P_non)
        g_path = os.path.join(out_dir, f"{stem}_ground{out_ext}")
        _write_cloud(g_path, P_gnd, prefix="G")
        written["ground"] = g_path
        P = P_gnd
    else:
        c_path = os.path.join(out_dir, f"{stem}_clean{out_ext}")
        _write_cloud(c_path, P, prefix="P")
        written["cloud"] = c_path

    if do_walls_floors and len(P) >= 15:
        seg = segment_walls_floors(P)
        summary["floor_points"] = seg["floor_count"]
        summary["wall_points"] = seg["wall_count"]
        summary["other_points"] = seg["other_count"]
        if seg["floor_count"] > 0:
            fp = os.path.join(out_dir, f"{stem}_floors{out_ext}")
            _write_cloud(fp, P[seg["floor_mask"]], prefix="FLR")
            written["floors"] = fp
        if seg["wall_count"] > 0:
            wp = os.path.join(out_dir, f"{stem}_walls{out_ext}")
            _write_cloud(wp, P[seg["wall_mask"]], prefix="WAL")
            written["walls"] = wp

    if build_tin and len(P) >= 3:
        from rxlkit.landxml import Surface, write_surfaces
        from .tinbuild import tin_from_grid
        P_tin, F_tin = tin_from_grid(P, max_edge=tin_max_edge)
        xml_path = os.path.join(out_dir, f"{stem}_tin.xml")
        write_surfaces(xml_path, [Surface(stem, P_tin, F_tin)])
        summary["tin_triangles"] = int(len(F_tin))
        written["tin"] = xml_path

    summary["points_out"] = len(P)
    json_path = os.path.join(out_dir, f"{stem}_cloudprep.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    written["json"] = json_path

    return {**summary, **written}
