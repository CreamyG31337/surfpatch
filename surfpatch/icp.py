"""Fast point-to-plane ICP point cloud registration (3-DOF, 4-DOF, or 6-DOF, zero TBC/3DR dependency).

    python -m surfpatch icp REF_CLOUD MOV_CLOUD --out DIR [--dof 3|4|6] [--apply]

Promotes and vectorizes the point-to-plane ICP workflow from `check georef/bestfit_clouds.py` and
`tbc-macros/PointCloudTools/BestFitScans.py` into pure NumPy/SciPy + `laspy` (no TBC `las2las64.exe`):
- Overlap crop + shared-zone voxel pre-filter (handles partial overlap cleanly)
- Local PCA plane normals on reference cloud (flatness-filtered so corners/edges don't corrupt the fit)
- Robust MAD-clipped point-to-plane least squares for:
  - `dof=3`: translation only (dN, dE, dZ) — leveled TLS / drone bias check
  - `dof=4`: translation + yaw (rotation around Z) — leveled scan with azimuth drift
  - `dof=6`: full 3D rigid (translation + roll, pitch, yaw)
- Axis-constraint report (how strongly N, E, Z are constrained by reference surface normals)
- Optional `--apply`: writes the registered `.laz`/`.las` (preserving RGB/intensity) or `.csv`

Outputs:
    <stem>_icp.pdf            11x17 landscape before/after residual QC & plan residual map
    <stem>_icp.json           shifts, rotations, before/after RMS, axis-constraint metrics
    <stem>_registered.<ext>   transformed moving cloud (when --apply is set)
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from scipy.spatial import cKDTree

from .cloudgeom import read_cloud_nez
from .cloudprep import thin_cloud


def _rot_matrix_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    """Small/general 3D rotation matrix R = Rz(rz) @ Ry(ry) @ Rx(rx) in (N, E, Z) coordinates."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], float)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], float)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], float)
    return Rz @ Ry @ Rx


def _estimate_ref_planes(P_ref: np.ndarray, k: int = 15, max_planarity: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Estimate local PCA normals on `P_ref`; drop high-curvature/edge points (l3 / (l1+l2+l3) > max_planarity)."""
    n = len(P_ref)
    kk = min(k, n)
    if kk < 4:
        raise ValueError("reference cloud needs at least 4 points")
    tree = cKDTree(P_ref)
    _, idx = tree.query(P_ref, k=kk)
    nbrs = P_ref[idx]
    centered = nbrs - nbrs.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / max(kk - 1, 1)
    evals, evecs = np.linalg.eigh(cov)
    # evals ascending: l3 = evals[:, 0], l2 = evals[:, 1], l1 = evals[:, 2]
    trace = np.maximum(evals.sum(axis=1), 1e-12)
    planarity = evals[:, 0] / trace
    ok = planarity <= max_planarity
    if ok.sum() < 10:
        ok = np.ones(n, dtype=bool)
    normals = evecs[ok, :, 0]
    return P_ref[ok], normals


def _solve_step(src: np.ndarray, tgt: np.ndarray, nrm: np.ndarray, dof: int, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One weighted linearized point-to-plane step. Returns (dR, dt) mapping src -> dR @ src + dt."""
    # Point-to-plane residual: r_i = dot(n_i, src_i - tgt_i)
    # Linearized: dot(n_i, src_i + w x src_i + dt - tgt_i) = 0
    #   => dot(src_i x n_i, w) + dot(n_i, dt) = -dot(n_i, src_i - tgt_i)
    r = np.sum(nrm * (src - tgt), axis=1)
    sw = np.sqrt(weights)
    rhs = -r * sw

    if dof == 3:
        A = nrm * sw[:, None]
        x, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
        return np.eye(3), x
    elif dof == 4:
        # Yaw only (rotation around Z axis: w = (0, 0, wz))
        cxn = np.cross(src, nrm)
        A = np.column_stack([cxn[:, 2], nrm]) * sw[:, None]
        x, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
        wz = float(x[0])
        return _rot_matrix_xyz(0.0, 0.0, wz), x[1:4]
    elif dof == 6:
        cxn = np.cross(src, nrm)
        A = np.column_stack([cxn, nrm]) * sw[:, None]
        x, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
        return _rot_matrix_xyz(float(x[0]), float(x[1]), float(x[2])), x[3:6]
    raise ValueError(f"dof must be 3, 4, or 6; got {dof}")


def icp_register(
    ref_pts: np.ndarray,
    mov_pts: np.ndarray,
    dof: int = 3,
    voxel_m: float = 0.05,
    max_dist: float = 0.50,
    max_iter: int = 30,
    max_samples: int = 25000,
) -> dict:
    """Point-to-plane ICP registering `mov_pts` onto `ref_pts` in (N, E, Z) coordinates.

    Returns dict with `R` (3x3), `t` (3,), `centroid` (3,) such that:
        `P_aligned = (P_mov - centroid) @ R.T + centroid + t`
    plus `dn`, `de`, `dz`, Euler angles (deg), before/after RMS (mm), and axis constraints.
    """
    Pr = np.asarray(ref_pts, float)
    Pm = np.asarray(mov_pts, float)
    Pr = Pr[np.all(np.isfinite(Pr), axis=1)]
    Pm = Pm[np.all(np.isfinite(Pm), axis=1)]
    if len(Pr) < 10 or len(Pm) < 10:
        raise ValueError("both reference and moving clouds need at least 10 finite points")

    # Crop to padded overlap bbox
    lo = np.maximum(Pr.min(axis=0), Pm.min(axis=0)) - max_dist
    hi = np.minimum(Pr.max(axis=0), Pm.max(axis=0)) + max_dist
    if (lo >= hi).any():
        raise ValueError("reference and moving clouds have no overlapping bounding box")
    Pr = Pr[np.all((Pr >= lo) & (Pr <= hi), axis=1)]
    Pm = Pm[np.all((Pm >= lo) & (Pm <= hi), axis=1)]
    if len(Pr) < 10 or len(Pm) < 10:
        raise ValueError("fewer than 10 points inside overlap zone")

    # Uniform thin if huge
    if voxel_m > 0 and len(Pr) > max_samples:
        Pr, _ = thin_cloud(Pr, voxel_m=voxel_m)
    if voxel_m > 0 and len(Pm) > max_samples:
        Pm, _ = thin_cloud(Pm, voxel_m=voxel_m)
    if len(Pm) > max_samples:
        idx = np.linspace(0, len(Pm) - 1, max_samples, dtype=int)
        Pm = Pm[idx]

    # Work centered on moving centroid for numerical stability
    centroid = Pm.mean(axis=0)
    Pr_c = Pr - centroid
    Pm_c = Pm - centroid

    Pr_p, nrm_p = _estimate_ref_planes(Pr_c)
    tree = cKDTree(Pr_p)

    R_tot = np.eye(3)
    t_tot = np.zeros(3)

    # Initial before-ICP point-to-plane residuals
    d0, i0 = tree.query(Pm_c, distance_upper_bound=max_dist)
    ok0 = np.isfinite(d0)
    if ok0.sum() < 10:
        raise ValueError(f"fewer than 10 correspondences within max_dist={max_dist} m")
    res_before = np.sum(nrm_p[i0[ok0]] * (Pm_c[ok0] - Pr_p[i0[ok0]]), axis=1)
    rms_before_mm = float(np.sqrt(np.mean(res_before ** 2)) * 1000.0)

    cur = Pm_c.copy()
    iters_run = 0
    for it in range(max_iter):
        iters_run = it + 1
        dists, nn = tree.query(cur, distance_upper_bound=max_dist)
        ok = np.isfinite(dists)
        if ok.sum() < 10:
            break
        src_k = cur[ok]
        tgt_k = Pr_p[nn[ok]]
        nrm_k = nrm_p[nn[ok]]

        # Robust Huber weights based on MAD of point-to-plane residuals
        r = np.sum(nrm_k * (src_k - tgt_k), axis=1)
        mad = float(np.median(np.abs(r - np.median(r))))
        sig = max(1.4826 * mad, 0.003)
        delta = 2.0 * sig
        abs_r = np.abs(r)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
        # Hard trim extreme > 5 sigma outliers
        w = np.where(abs_r <= 5.0 * sig, w, 0.0)
        if (w > 0).sum() < 10:
            w = np.ones_like(r)

        dR, dt = _solve_step(src_k, tgt_k, nrm_k, dof=dof, weights=w)
        R_tot = dR @ R_tot
        t_tot = dR @ t_tot + dt
        cur = (Pm_c @ R_tot.T) + t_tot

        step_t = float(np.linalg.norm(dt))
        step_ang = float(np.linalg.norm(dR - np.eye(3)))
        if step_t < 1e-5 and step_ang < 1e-6:
            break

    # Final residuals & axis-constraint diagnostics (inliers within 5*MAD to ignore wrong-wall corner matches)
    df, inf_i = tree.query(cur, distance_upper_bound=max_dist)
    okf = np.isfinite(df)
    res_all = np.sum(nrm_p[inf_i[okf]] * (cur[okf] - Pr_p[inf_i[okf]]), axis=1)
    mad_f = float(np.median(np.abs(res_all - np.median(res_all))))
    sig_f = max(1.4826 * mad_f, 0.002)
    inl_f = np.abs(res_all) <= 5.0 * sig_f
    res_after = res_all[inl_f] if inl_f.sum() >= 10 else res_all
    rms_after_mm = float(np.sqrt(np.mean(res_after ** 2)) * 1000.0)
    p95_after_mm = float(np.percentile(np.abs(res_after), 95) * 1000.0)

    pts_ok = cur[okf][inl_f] if inl_f.sum() >= 10 else cur[okf]
    n_used = nrm_p[inf_i[okf]][inl_f] if inl_f.sum() >= 10 else nrm_p[inf_i[okf]]
    # Fraction of normal energy along N, E, Z (1.0 = all normals along that axis; < 0.05 = weakly constrained)
    n2 = np.mean(n_used ** 2, axis=0)

    # Extract Euler angles (roll/pitch/yaw in deg) from R_tot
    ry = math.asin(max(-1.0, min(1.0, -float(R_tot[2, 0]))))
    rx = math.atan2(float(R_tot[2, 1]), float(R_tot[2, 2]))
    rz = math.atan2(float(R_tot[1, 0]), float(R_tot[0, 0]))

    return {
        "dof": int(dof),
        "iterations": int(iters_run),
        "correspondences": int(len(res_after)),
        "centroid": tuple(float(v) for v in centroid),
        "dn_m": float(t_tot[0]),
        "de_m": float(t_tot[1]),
        "dz_m": float(t_tot[2]),
        "rx_deg": float(math.degrees(rx)),
        "ry_deg": float(math.degrees(ry)),
        "yaw_deg": float(math.degrees(rz)),
        "rms_before_mm": rms_before_mm,
        "rms_after_mm": rms_after_mm,
        "p95_after_mm": p95_after_mm,
        "axis_constraint": {"N": float(n2[0]), "E": float(n2[1]), "Z": float(n2[2])},
        "R": R_tot.tolist(),
        "t": t_tot.tolist(),
        "_pts_aligned": pts_ok + centroid,
        "_res_before_mm": res_before * 1000.0,
        "_res_after_mm": res_after * 1000.0,
    }


def apply_icp_transform(pts: np.ndarray, res: dict) -> np.ndarray:
    """Apply an `icp_register` result to `(n, 3)` `(N, E, Z)` points."""
    P = np.asarray(pts, float)
    c = np.array(res["centroid"], float)
    R = np.array(res["R"], float)
    t = np.array(res["t"], float)
    return (P - c) @ R.T + c + t


def run_icp(
    ref_path: str,
    mov_path: str,
    out_dir: str,
    dof: int = 3,
    voxel_m: float = 0.05,
    max_dist: float = 0.50,
    apply_out: bool = False,
    name: str | None = None,
    title: str | None = None,
) -> dict:
    """CLI runner for `surfpatch icp` -> 11x17 QC PDF, JSON, and optional registered cloud."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import maputil
    from .linework import write_pnezd

    Pr = read_cloud_nez(ref_path)
    Pm = read_cloud_nez(mov_path)
    res = icp_register(Pr, Pm, dof=dof, voxel_m=voxel_m, max_dist=max_dist)

    stem = name or f"{os.path.splitext(os.path.basename(mov_path))[0]}_icp"
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, f"{stem}.pdf")
    json_path = os.path.join(out_dir, f"{stem}.json")

    summary = {k: v for k, v in res.items() if not k.startswith("_")}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    reg_path = None
    if apply_out:
        ext = os.path.splitext(mov_path)[1].lower()
        reg_path = os.path.join(out_dir, f"{stem}_registered{ext if ext in ('.las', '.laz', '.csv') else '.csv'}")
        if ext in (".las", ".laz"):
            import laspy
            las = laspy.read(mov_path)
            P_all = np.column_stack([np.asarray(las.y, float), np.asarray(las.x, float), np.asarray(las.z, float)])
            P_new = apply_icp_transform(P_all, res)
            las.x = P_new[:, 1]
            las.y = P_new[:, 0]
            las.z = P_new[:, 2]
            las.write(reg_path)
        else:
            P_new = apply_icp_transform(Pm, res)
            write_pnezd(reg_path, [(f"P{i}", float(p[0]), float(p[1]), float(p[2]), "ICP") for i, p in enumerate(P_new, 1)])

    # 11x17 landscape QC PDF
    pa = res["_pts_aligned"]
    ra = res["_res_after_mm"]
    rb = res["_res_before_mm"]
    vmax = max(float(np.percentile(np.abs(ra), 98)), 5.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.5, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.96, top=0.86, bottom=0.09, wspace=0.20)

    sc = ax1.scatter(pa[:, 1], pa[:, 0], c=ra, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=5, alpha=0.85)
    ax1.set_aspect("equal", adjustable="datalim")
    maputil.coord_grid(ax1)
    maputil.scale_bar(ax1)
    maputil.north_arrow(ax1)
    cb = fig.colorbar(sc, ax=ax1, fraction=0.04, pad=0.02)
    cb.set_label("Post-ICP Point-to-Plane Residual (mm)")
    ax1.set_title("Post-ICP Residual Map (Plan)", fontsize=11, fontweight="bold")

    clip = max(float(np.percentile(np.abs(rb), 98)), vmax, 10.0)
    ax2.hist(np.clip(rb, -clip, clip), bins=40, color="#adb5bd", alpha=0.65, label=f"Before (RMS {res['rms_before_mm']:.1f} mm)")
    ax2.hist(np.clip(ra, -clip, clip), bins=40, color="#1f5aa6", alpha=0.80, label=f"After (RMS {res['rms_after_mm']:.1f} mm)")
    ax2.axvline(0.0, color="#222222", linewidth=1.0)
    ax2.set_xlabel("Point-to-Plane Residual (mm)")
    ax2.set_ylabel("Point Count")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=9)
    ax2.set_title("Before vs. After Residual Distribution", fontsize=11, fontweight="bold")

    ac = res["axis_constraint"]
    banner = (
        f"{dof}-DOF ICP ({res['iterations']} iters, {res['correspondences']:,} pts) | "
        f"Shift dN {res['dn_m']*1000:+.1f}, dE {res['de_m']*1000:+.1f}, dZ {res['dz_m']*1000:+.1f} mm | "
        f"Yaw {res['yaw_deg']:+.4f} deg | RMS {res['rms_before_mm']:.1f} -> {res['rms_after_mm']:.1f} mm | "
        f"Lock N/E/Z {ac['N']:.2f}/{ac['E']:.2f}/{ac['Z']:.2f}"
    )
    fig.suptitle(title or f"Point-to-Plane ICP Registration — {stem}", fontsize=14, fontweight="bold", y=0.96)
    fig.text(0.5, 0.91, banner, ha="center", fontsize=9.6, color="#333333",
             bbox={"facecolor": "#f1f3f5", "edgecolor": "#ced4da", "pad": 5})
    fig.savefig(pdf_path, dpi=150)
    plt.close(fig)

    out = {**summary, "pdf": pdf_path, "json": json_path}
    if reg_path:
        out["registered"] = reg_path
    return out
