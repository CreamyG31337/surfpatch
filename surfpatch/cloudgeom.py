"""Point cloud geometry fitting and slicing (Cyclone 3DR-style scan QC in pure Python).

Commands (exposed via `python -m surfpatch fit ...`):
    plane       Fit a 3D plane (slab flatness / wall plumbness) -> 11x17 deviation heatmap PDF, JSON, CSV
    cylinder    Fit a 3D cylinder (pipe / shaft / pier / column) -> 11x17 QC PDF, 3D DXF centerline+rings, JSON
    slice       Extract a clean 3D polyline from a thin cloud slice (horizontal z or vertical p0->p1) -> DXF, XML, CSV, PDF

All coordinates are site metres in (north, east, z) order (matching rxlkit and surfpatch.linework).
"""
from __future__ import annotations

import csv
import json
import math
import os

import numpy as np
from scipy.optimize import least_squares

from .lineclean import bestfit_arc
from .linework import Line, fmt_az, read_points_dxf, write_lines_dxf, write_lines_landxml, write_pnezd


# ---------------------------------------------------------------- I/O helper


def read_cloud_nez(path: str) -> np.ndarray:
    """Read a point cloud (LAS/LAZ, CSV, or DXF POINTs) into an (n, 3) float64 array of (N, E, Z)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".las", ".laz"):
        import laspy
        las = laspy.read(path)
        # LAS X=East, Y=North, Z=Elev -> return (N, E, Z)
        return np.column_stack([np.asarray(las.y, float), np.asarray(las.x, float), np.asarray(las.z, float)])
    if ext == ".dxf":
        pts = read_points_dxf(path)
        if not pts:
            raise ValueError(f"no DXF POINT entities in {path}")
        return np.array([[p[1], p[2], p[3]] for p in pts], float)
    from .io import read_shots
    sh = read_shots(path)
    return np.asarray(sh.points, float)


# ---------------------------------------------------------------- 1. Plane fitting


def fit_plane(pts: np.ndarray, sigma_clip: float = 3.0, n_iter: int = 3) -> dict:
    """Fit a 3D plane to (n, 3) (N, E, Z) points with iterative MAD/sigma outlier rejection."""
    P = np.asarray(pts, float)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 3:
        raise ValueError("fit_plane requires at least 3 points of shape (n, 3)")

    mask = np.all(np.isfinite(P), axis=1)
    if mask.sum() < 3:
        raise ValueError("fewer than 3 finite points")

    inliers = mask.copy()
    normal = np.array([0.0, 0.0, 1.0])
    centroid = P[inliers].mean(axis=0)

    for _ in range(max(1, n_iter)):
        sub = P[inliers]
        centroid = sub.mean(axis=0)
        _, _, vt = np.linalg.svd(sub - centroid, full_matrices=False)
        normal = vt[-1]
        if normal[2] < 0:
            normal = -normal
        resid = (P - centroid) @ normal
        if sigma_clip is not None and sigma_clip > 0:
            r_in = resid[inliers]
            mad = float(np.median(np.abs(r_in - np.median(r_in))))
            sig = max(1.4826 * mad, float(np.std(r_in)), 1e-6)
            new_in = mask & (np.abs(resid) <= sigma_clip * sig)
            if new_in.sum() >= 3:
                inliers = new_in

    # Final refit on inliers
    sub = P[inliers]
    centroid = sub.mean(axis=0)
    _, _, vt = np.linalg.svd(sub - centroid, full_matrices=False)
    normal = vt[-1]
    if normal[2] < 0:
        normal = -normal
    resid = (P - centroid) @ normal
    r_in = resid[inliers]

    tilt_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, abs(float(normal[2])))))))
    plumb_dev_deg = abs(90.0 - tilt_deg)
    plumb_mm_per_m = math.tan(math.radians(plumb_dev_deg)) * 1000.0 if plumb_dev_deg < 89.0 else float("inf")
    dip_dir_az = float(math.degrees(math.atan2(normal[1], normal[0])) % 360.0) if np.hypot(normal[0], normal[1]) > 1e-9 else 0.0

    return {
        "mode": "plane",
        "count": int(len(P)),
        "inlier_count": int(inliers.sum()),
        "centroid": tuple(float(v) for v in centroid),
        "normal": tuple(float(v) for v in normal),
        "tilt_deg": tilt_deg,
        "plumb_dev_deg": plumb_dev_deg,
        "plumb_mm_per_m": plumb_mm_per_m,
        "dip_dir_az_deg": dip_dir_az,
        "rms_m": float(np.sqrt(np.mean(r_in ** 2))),
        "p95_abs_m": float(np.percentile(np.abs(r_in), 95)),
        "max_abs_m": float(np.max(np.abs(r_in))),
        "min_signed_m": float(np.min(r_in)),
        "max_signed_m": float(np.max(r_in)),
        "flatness_range_m": float(np.max(r_in) - np.min(r_in)),
        "inliers": inliers,
        "residuals": resid,
    }


# ---------------------------------------------------------------- 2. Cylinder fitting


def _orthonormal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = axis / np.linalg.norm(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, ref)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    return u, v


def fit_cylinder(pts: np.ndarray, axis_hint: str | np.ndarray | None = None) -> dict:
    """Fit a 3D cylinder (pipe, shaft, column, pier) to (n, 3) (N, E, Z) points."""
    P = np.asarray(pts, float)
    P = P[np.all(np.isfinite(P), axis=1)]
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 6:
        raise ValueError("fit_cylinder requires at least 6 finite points of shape (n, 3)")

    centroid = P.mean(axis=0)
    Q = P - centroid

    # Initial axis guess
    if isinstance(axis_hint, str):
        h = axis_hint.lower()
        if h == "vertical":
            a0 = np.array([0.0, 0.0, 1.0])
        elif h == "horizontal":
            _, _, vt = np.linalg.svd(Q[:, :2], full_matrices=False)
            a0 = np.array([vt[0, 0], vt[0, 1], 0.0])
        else:
            raise ValueError(f"unknown axis_hint {axis_hint!r}")
    elif axis_hint is not None:
        a0 = np.asarray(axis_hint, float)
    else:
        _, _, vt = np.linalg.svd(Q, full_matrices=False)
        a0 = vt[0]
    a0 = a0 / np.linalg.norm(a0)

    # Initial circle fit in plane perpendicular to a0
    u0, v0 = _orthonormal_basis(a0)
    pu = Q @ u0
    pv = Q @ v0
    # bestfit_arc expects (N, E) -> pass (pv, pu)
    arc0 = bestfit_arc(np.column_stack([pv, pu]))
    c0_3d = arc0["center_e"] * u0 + arc0["center_n"] * v0
    R0 = float(arc0["radius_m"])

    # Parameterize: axis tilt (du, dv) in (u0, v0), center offset (cu, cv) in (u0, v0), radius R
    def _unpack(x):
        a = a0 + x[0] * u0 + x[1] * v0
        a /= np.linalg.norm(a)
        c = x[2] * u0 + x[3] * v0
        R = abs(x[4])
        return a, c, R

    def _res(x):
        a, c, R = _unpack(x)
        d = Q - c
        proj = (d @ a)[:, None] * a[None, :]
        perp = d - proj
        ri = np.linalg.norm(perp, axis=1)
        return ri - R

    x_init = np.array([0.0, 0.0, float(np.dot(c0_3d, u0)), float(np.dot(c0_3d, v0)), R0])
    sol = least_squares(_res, x_init, method="lm")
    axis, c_rel, R = _unpack(sol.x)

    # Orient axis consistently (upward if mostly vertical, else positive N/E)
    if abs(axis[2]) > 0.5:
        if axis[2] < 0:
            axis = -axis
    else:
        dom = 0 if abs(axis[0]) >= abs(axis[1]) else 1
        if axis[dom] < 0:
            axis = -axis

    c_world = centroid + c_rel
    d = P - c_world
    t = d @ axis
    t_min, t_max = float(t.min()), float(t.max())
    p_start = c_world + t_min * axis
    p_end = c_world + t_max * axis

    perp = d - t[:, None] * axis[None, :]
    ri = np.linalg.norm(perp, axis=1)
    resid = ri - R

    tilt_vert_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, abs(float(axis[2])))))))
    horiz = float(np.hypot(axis[0], axis[1]))
    slope_pct = float(axis[2] / horiz * 100.0) if horiz > 1e-9 else float("inf")
    az = float(math.degrees(math.atan2(axis[1], axis[0])) % 360.0) if horiz > 1e-9 else 0.0

    cl_line = Line(name="CYL_CL", pts=np.vstack([p_start, p_end]), layer="CYL_CENTERLINE", closed=False)
    return {
        "mode": "cylinder",
        "count": int(len(P)),
        "center_start": tuple(float(v) for v in p_start),
        "center_end": tuple(float(v) for v in p_end),
        "axis": tuple(float(v) for v in axis),
        "radius_m": float(R),
        "diameter_m": float(2.0 * R),
        "length_m": float(t_max - t_min),
        "tilt_from_vertical_deg": tilt_vert_deg,
        "slope_pct": slope_pct,
        "azimuth_deg": az,
        "rms_m": float(np.sqrt(np.mean(resid ** 2))),
        "max_abs_m": float(np.max(np.abs(resid))),
        "ovality_m": float(np.max(ri) - np.min(ri)),
        "residuals": resid,
        "line": cl_line,
    }


# ---------------------------------------------------------------- 3. Thin cloud slicing


def slice_cloud(
    pts: np.ndarray,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
    half_thickness: float = 0.05,
    bin_step: float = 0.10,
    closed: bool = False,
    name: str = "SLICE",
    layer: str = "CLOUD_SLICE",
) -> Line:
    """Extract a clean 3D polyline from points within `half_thickness` of a plane."""
    P = np.asarray(pts, float)
    origin = np.asarray(plane_origin, float)
    nrm = np.asarray(plane_normal, float)
    nrm = nrm / np.linalg.norm(nrm)

    sd = (P - origin) @ nrm
    sub = P[np.abs(sd) <= half_thickness]
    if len(sub) < 2:
        raise ValueError(f"fewer than 2 points within +/-{half_thickness} m of slice plane")

    # Project onto slice plane
    proj = sub - ((sub - origin) @ nrm)[:, None] * nrm[None, :]
    u, v = _orthonormal_basis(nrm)
    coords_u = (proj - origin) @ u
    coords_v = (proj - origin) @ v

    if closed:
        # Angular binning around centroid (ideal for shafts, columns, tunnels)
        cu, cv = float(np.median(coords_u)), float(np.median(coords_v))
        du, dv = coords_u - cu, coords_v - cv
        ang = np.arctan2(dv, du)
        r_mean = max(float(np.median(np.hypot(du, dv))), 0.1)
        n_bins = max(12, int(round(2.0 * math.pi * r_mean / max(bin_step, 1e-3))))
        edges = np.linspace(-math.pi, math.pi, n_bins + 1)
        out_pts = []
        for bi in range(n_bins):
            m = (ang >= edges[bi]) & (ang < edges[bi + 1])
            if m.any():
                mu, mv = float(np.median(coords_u[m])), float(np.median(coords_v[m]))
                out_pts.append(origin + mu * u + mv * v)
        if len(out_pts) < 3:
            raise ValueError("not enough points to form a closed slice")
        return Line(name=name, pts=np.asarray(out_pts, float), layer=layer, closed=True)

    # Open slice: orient along principal direction in the slice plane and bin at `bin_step`
    uv = np.column_stack([coords_u, coords_v])
    uv_mean = uv.mean(axis=0)
    _, _, vt = np.linalg.svd(uv - uv_mean, full_matrices=False)
    d1, d2 = vt[0], vt[1]
    s = (uv - uv_mean) @ d1
    w = (uv - uv_mean) @ d2

    s_min, s_max = float(s.min()), float(s.max())
    n_bins = max(2, int(math.ceil((s_max - s_min) / max(bin_step, 1e-3))))
    edges = np.linspace(s_min, s_max, n_bins + 1)
    out_pts = []
    for bi in range(n_bins):
        if bi == n_bins - 1:
            m = (s >= edges[bi]) & (s <= edges[bi + 1])
        else:
            m = (s >= edges[bi]) & (s < edges[bi + 1])
        if m.any():
            ms, mw = float(np.median(s[m])), float(np.median(w[m]))
            uv_pt = uv_mean + ms * d1 + mw * d2
            out_pts.append(origin + uv_pt[0] * u + uv_pt[1] * v)
    if len(out_pts) < 2:
        raise ValueError("not enough points to form an open slice")
    return Line(name=name, pts=np.asarray(out_pts, float), layer=layer, closed=False)


def slice_cloud_at_elevation(
    pts: np.ndarray,
    z: float,
    half_thickness: float = 0.05,
    bin_step: float = 0.10,
    closed: bool = False,
    name: str | None = None,
) -> Line:
    """Horizontal slice of a point cloud at elevation `z`."""
    P = np.asarray(pts, float)
    origin = np.array([float(np.median(P[:, 0])), float(np.median(P[:, 1])), float(z)])
    return slice_cloud(
        P, origin, np.array([0.0, 0.0, 1.0]),
        half_thickness=half_thickness, bin_step=bin_step, closed=closed,
        name=name or f"SLICE_Z{z:g}",
    )


def slice_cloud_section(
    pts: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    half_thickness: float = 0.05,
    bin_step: float = 0.10,
    name: str = "SECTION_SLICE",
) -> Line:
    """Vertical cross-section slice along horizontal line p0=(N0, E0) -> p1=(N1, E1)."""
    dn = float(p1[0]) - float(p0[0])
    de = float(p1[1]) - float(p0[1])
    L = math.hypot(dn, de)
    if L < 1e-9:
        raise ValueError("section endpoints p0 and p1 must be distinct")
    # Normal to vertical plane containing p0->p1
    nrm = np.array([-de / L, dn / L, 0.0])
    origin = np.array([float(p0[0]), float(p0[1]), 0.0])
    return slice_cloud(pts, origin, nrm, half_thickness=half_thickness, bin_step=bin_step, closed=False, name=name)


# ---------------------------------------------------------------- CLI runner


def run_fit(
    input_path: str,
    mode: str,
    out_dir: str,
    name: str | None = None,
    axis_hint: str | None = None,
    slice_z: float | None = None,
    slice_p0: tuple[float, float] | None = None,
    slice_p1: tuple[float, float] | None = None,
    half_thickness: float = 0.05,
    bin_step: float = 0.10,
    closed: bool = False,
    title: str | None = None,
) -> dict:
    """CLI runner for `surfpatch fit` (`plane`, `cylinder`, or `slice`)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import maputil

    P = read_cloud_nez(input_path)
    stem = name or os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(out_dir, exist_ok=True)

    if mode == "plane":
        res = fit_plane(P)
        pdf_path = os.path.join(out_dir, f"{stem}_plane.pdf")
        json_path = os.path.join(out_dir, f"{stem}_plane.json")
        csv_path = os.path.join(out_dir, f"{stem}_plane_residuals.csv")

        summary = {k: v for k, v in res.items() if k not in ("inliers", "residuals")}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["n", "e", "z", "residual_m", "residual_mm", "inlier"])
            for p, r, inl in zip(P, res["residuals"], res["inliers"]):
                w.writerow([f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}", f"{r:+.4f}", f"{r*1000:+.1f}", int(inl)])

        # Project onto plane local (u, v) for deviation heatmap
        u, v = _orthonormal_basis(np.array(res["normal"]))
        c = np.array(res["centroid"])
        cu = (P - c) @ u
        cv = (P - c) @ v
        rmm = res["residuals"] * 1000.0
        vmax = max(float(np.percentile(np.abs(rmm[res["inliers"]]), 98)), 5.0)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.6, 1.0]})
        fig.subplots_adjust(left=0.06, right=0.95, top=0.87, bottom=0.09, wspace=0.22)
        sc = ax1.scatter(cu, cv, c=rmm, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=6, alpha=0.85)
        ax1.set_aspect("equal", adjustable="datalim")
        ax1.set_xlabel("Local U (m)")
        ax1.set_ylabel("Local V (m)")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.set_title("Plane Deviation Map (mm)", fontsize=11, fontweight="bold")
        cb = fig.colorbar(sc, ax=ax1, fraction=0.04, pad=0.02)
        cb.set_label("Signed Deviation (mm)")

        ax2.hist(rmm[res["inliers"]], bins=40, color="#1f5aa6", alpha=0.82, edgecolor="white")
        ax2.axvline(0.0, color="#333333", linewidth=1.0)
        ax2.set_xlabel("Signed Deviation (mm)")
        ax2.set_ylabel("Point Count")
        ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax2.set_title("Inlier Residual Distribution", fontsize=11, fontweight="bold")

        sub = (
            f"Points {res['inlier_count']}/{res['count']} | Tilt {res['tilt_deg']:.2f} deg "
            f"(Plumb dev {res['plumb_dev_deg']:.2f} deg) | RMS {res['rms_m']*1000:.1f} mm | "
            f"P95 {res['p95_abs_m']*1000:.1f} mm | Range {res['flatness_range_m']*1000:.1f} mm"
        )
        fig.suptitle(title or f"Plane Fit QC — {stem}", fontsize=14, fontweight="bold", y=0.96)
        fig.text(0.5, 0.92, sub, ha="center", fontsize=10, color="#444444")
        fig.savefig(pdf_path, dpi=150)
        plt.close(fig)
        return {**summary, "pdf": pdf_path, "json": json_path, "csv": csv_path}

    if mode == "cylinder":
        res = fit_cylinder(P, axis_hint=axis_hint)
        pdf_path = os.path.join(out_dir, f"{stem}_cylinder.pdf")
        json_path = os.path.join(out_dir, f"{stem}_cylinder.json")
        dxf_path = os.path.join(out_dir, f"{stem}_cylinder.dxf")

        summary = {k: v for k, v in res.items() if k not in ("residuals", "line")}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Build end-cap rings + 3D centerline for DXF
        axis = np.array(res["axis"])
        u, v = _orthonormal_basis(axis)
        angs = np.linspace(0, 2 * math.pi, 37)[:-1]
        R = res["radius_m"]
        c0 = np.array(res["center_start"])
        c1 = np.array(res["center_end"])
        ring0 = Line("CYL_START", np.array([c0 + R * (math.cos(a) * u + math.sin(a) * v) for a in angs]), layer="CYL_RING", closed=True)
        ring1 = Line("CYL_END", np.array([c1 + R * (math.cos(a) * u + math.sin(a) * v) for a in angs]), layer="CYL_RING", closed=True)
        write_lines_dxf(dxf_path, [res["line"], ring0, ring1])

        # 11x17 QC plot: cross-section circle fit + residual histogram
        d = P - c0
        pu = d @ u
        pv = d @ v
        rmm = res["residuals"] * 1000.0

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.3, 1.0]})
        fig.subplots_adjust(left=0.06, right=0.95, top=0.87, bottom=0.09, wspace=0.22)
        ax1.scatter(pu, pv, s=8, color="#d9480f", alpha=0.6, label="Scan points (projected)")
        th = np.linspace(0, 2 * math.pi, 180)
        ax1.plot(R * np.cos(th), R * np.sin(th), color="#1f5aa6", linewidth=2.0, label=f"Best-fit R={R:.4f} m")
        ax1.set_aspect("equal", adjustable="datalim")
        ax1.set_xlabel("Cross-section U (m)")
        ax1.set_ylabel("Cross-section V (m)")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="lower left", fontsize=9)
        ax1.set_title("Cross-Section Fit", fontsize=11, fontweight="bold")

        ax2.hist(rmm, bins=40, color="#1f5aa6", alpha=0.82, edgecolor="white")
        ax2.axvline(0.0, color="#333333", linewidth=1.0)
        ax2.set_xlabel("Radial Residual (mm)")
        ax2.set_ylabel("Point Count")
        ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax2.set_title(f"Radial Residuals (RMS {res['rms_m']*1000:.1f} mm)", fontsize=11, fontweight="bold")

        sub = (
            f"Diameter {res['diameter_m']:.4f} m (R={R:.4f} m) | Length {res['length_m']:.3f} m | "
            f"Tilt {res['tilt_from_vertical_deg']:.2f} deg | Az {fmt_az(res['azimuth_deg'])} | "
            f"RMS {res['rms_m']*1000:.1f} mm | Ovality {res['ovality_m']*1000:.1f} mm"
        )
        fig.suptitle(title or f"Cylinder Fit QC — {stem}", fontsize=14, fontweight="bold", y=0.96)
        fig.text(0.5, 0.92, sub, ha="center", fontsize=10, color="#444444")
        fig.savefig(pdf_path, dpi=150)
        plt.close(fig)
        return {**summary, "pdf": pdf_path, "json": json_path, "dxf": dxf_path}

    if mode == "slice":
        if slice_z is not None:
            ln = slice_cloud_at_elevation(P, z=slice_z, half_thickness=half_thickness, bin_step=bin_step, closed=closed, name=f"{stem}_SLICE")
        elif slice_p0 is not None and slice_p1 is not None:
            ln = slice_cloud_section(P, p0=slice_p0, p1=slice_p1, half_thickness=half_thickness, bin_step=bin_step, name=f"{stem}_SLICE")
        else:
            raise ValueError("slice mode requires --slice-z Z or --section N0,E0,N1,E1")

        dxf_path = os.path.join(out_dir, f"{stem}_slice.dxf")
        xml_path = os.path.join(out_dir, f"{stem}_slice.xml")
        csv_path = os.path.join(out_dir, f"{stem}_slice.csv")
        pdf_path = os.path.join(out_dir, f"{stem}_slice.pdf")

        write_lines_dxf(dxf_path, [ln])
        write_lines_landxml(xml_path, [ln])
        rows = [(f"{ln.name}.v{i}", float(p[0]), float(p[1]), float(p[2]), ln.layer) for i, p in enumerate(ln.ring(), 1)]
        write_pnezd(csv_path, rows)

        fig, ax = plt.subplots(figsize=(17, 11))
        fig.subplots_adjust(left=0.06, right=0.96, top=0.90, bottom=0.08)
        ring = ln.ring()
        if slice_z is not None:
            ax.plot(ring[:, 1], ring[:, 0], color="#1f5aa6", linewidth=2.0)
            ax.set_aspect("equal", adjustable="datalim")
            maputil.coord_grid(ax)
            maputil.scale_bar(ax)
            maputil.north_arrow(ax)
            sub = f"Horizontal slice Z={slice_z:g} m (+/-{half_thickness:g} m) | {len(ln.pts)} vertices | Length {ln.length2d():.2f} m"
        else:
            d0 = np.hypot(ring[:, 0] - ring[0, 0], ring[:, 1] - ring[0, 1])
            ax.plot(d0, ring[:, 2], color="#1f5aa6", linewidth=2.0)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xlabel("Distance along section (m)")
            ax.set_ylabel("Elevation (m)")
            ax.grid(True, linestyle="--", alpha=0.4)
            sub = f"Vertical section slice (+/-{half_thickness:g} m) | {len(ln.pts)} vertices"
        fig.suptitle(title or f"Point Cloud Slice — {stem}", fontsize=14, fontweight="bold", y=0.96)
        ax.set_title(sub, fontsize=10, color="#444444", pad=8)
        fig.savefig(pdf_path, dpi=150)
        plt.close(fig)
        return {"vertices": len(ln.pts), "length_m": round(ln.length2d(), 3), "dxf": dxf_path, "xml": xml_path, "csv": csv_path, "pdf": pdf_path}

    raise ValueError(f"unknown fit mode {mode!r}; use plane, cylinder, or slice")
