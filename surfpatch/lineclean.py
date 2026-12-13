"""Linework cleanup, breakline QA, and best-fit geometry (TBC / RPS equivalents in pure Python).

Commands (exposed via `python -m surfpatch ...`):
    lineclean   Smart Join, 2D/3D Optimize/Weed (preserving grade breaks), Crossing Breakline QA & auto-break
    bestfit     Best-fit straight line or circular arc to surveyed points -> DXF, residuals CSV, 11x17 QC PDF

All coordinates are site metres in (north, east, z) order (matching rxlkit and surfpatch.linework).
"""
from __future__ import annotations

import csv
import math
import os

import numpy as np

from .linework import Line, fmt_az, read_lines, read_points_dxf, write_lines_dxf, write_lines_landxml


# ---------------------------------------------------------------- 1. Smart Join


def smart_join(
    lines: list[Line],
    tol: float = 0.05,
    same_layer: bool = True,
    close_tol: float | None = None,
) -> list[Line]:
    """Snap and join fragmented open polylines whose 2D endpoints meet within `tol` metres.

    Automatically reverses mismatched segment directions and closes near-closed loops within `close_tol`.
    Already-closed lines pass through untouched.
    """
    if close_tol is None:
        close_tol = tol

    result: list[Line] = []
    open_pool: list[Line] = []
    for ln in lines:
        if ln.closed or len(ln.pts) < 2:
            result.append(ln)
        else:
            open_pool.append(ln)

    used = [False] * len(open_pool)

    def _dist2d(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    for i, seed in enumerate(open_pool):
        if used[i]:
            continue
        used[i] = True
        chain = seed.pts.copy()
        layer = seed.layer
        name = seed.name

        changed = True
        while changed:
            changed = False
            best_j = -1
            best_d = tol + 1e-12
            best_mode = None  # ('tail_start', 'tail_end', 'head_end', 'head_start')

            for j, cand in enumerate(open_pool):
                if used[j]:
                    continue
                if same_layer and cand.layer != layer:
                    continue
                c_pts = cand.pts
                checks = (
                    ("tail_start", _dist2d(chain[-1], c_pts[0])),
                    ("tail_end", _dist2d(chain[-1], c_pts[-1])),
                    ("head_end", _dist2d(chain[0], c_pts[-1])),
                    ("head_start", _dist2d(chain[0], c_pts[0])),
                )
                for mode, d in checks:
                    if d < best_d:
                        best_d = d
                        best_j = j
                        best_mode = mode

            if best_j >= 0:
                used[best_j] = True
                c_pts = open_pool[best_j].pts
                if best_mode == "tail_start":
                    chain = np.vstack([chain, c_pts[1:]])
                elif best_mode == "tail_end":
                    chain = np.vstack([chain, c_pts[-2::-1]])
                elif best_mode == "head_end":
                    chain = np.vstack([c_pts[:-1], chain])
                elif best_mode == "head_start":
                    chain = np.vstack([c_pts[:0:-1], chain])
                changed = True

        closed = False
        if len(chain) >= 3 and _dist2d(chain[0], chain[-1]) <= close_tol:
            closed = True
            if _dist2d(chain[0], chain[-1]) <= close_tol:
                chain = chain[:-1]

        result.append(Line(name=name, pts=chain, layer=layer, closed=closed, source=seed.source))

    return result


# ---------------------------------------------------------------- 2. Optimize / Weed


def _dp_keep_mask(pts: np.ndarray, tol_xy: float, tol_z: float | None) -> np.ndarray:
    """Iterative Douglas-Peucker keeping vertices exceeding `tol_xy` (2D) or `tol_z` (grade break)."""
    n = len(pts)
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    if n <= 2:
        return keep

    stack = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        a = pts[i0]
        b = pts[i1]
        ab_xy = b[:2] - a[:2]
        L2 = float(ab_xy[0] ** 2 + ab_xy[1] ** 2)
        L = math.sqrt(L2)

        sub = pts[i0 + 1 : i1]
        ap_xy = sub[:, :2] - a[:2]
        if L > 1e-12:
            # Perpendicular 2D distance to chord AB
            cross = np.abs(ab_xy[0] * ap_xy[:, 1] - ab_xy[1] * ap_xy[:, 0]) / L
            t = np.clip((ap_xy[:, 0] * ab_xy[0] + ap_xy[:, 1] * ab_xy[1]) / L2, 0.0, 1.0)
        else:
            cross = np.hypot(ap_xy[:, 0], ap_xy[:, 1])
            t = np.zeros(len(sub))

        score = cross / max(tol_xy, 1e-9)
        if tol_z is not None and np.isfinite(a[2]) and np.isfinite(b[2]):
            z_interp = a[2] + t * (b[2] - a[2])
            dz = np.where(np.isfinite(sub[:, 2]), np.abs(sub[:, 2] - z_interp), 0.0)
            score = np.maximum(score, dz / max(tol_z, 1e-9))

        k_rel = int(np.argmax(score))
        if score[k_rel] > 1.0:
            k = i0 + 1 + k_rel
            keep[k] = True
            stack.append((i0, k))
            stack.append((k, i1))
    return keep


def weed_line(line: Line, tol_xy: float = 0.01, tol_z: float | None = 0.005) -> Line:
    """Simplify a 2D/3D polyline while preserving horizontal shape (`tol_xy`) and grade breaks (`tol_z`)."""
    pts = line.ring() if line.closed else line.pts
    if len(pts) <= 2:
        return line
    mask = _dp_keep_mask(pts, tol_xy=tol_xy, tol_z=tol_z)
    out_pts = pts[mask]
    if line.closed and len(out_pts) >= 4:
        out_pts = out_pts[:-1]
    return Line(
        name=line.name,
        pts=out_pts,
        layer=line.layer,
        closed=line.closed,
        source=line.source,
        info={**line.info, "weeded_from": len(line.pts), "weeded_to": len(out_pts)},
    )


def weed_lines(lines: list[Line], tol_xy: float = 0.01, tol_z: float | None = 0.005) -> list[Line]:
    return [weed_line(ln, tol_xy=tol_xy, tol_z=tol_z) for ln in lines]


# ---------------------------------------------------------------- 3. Crossing Breakline QA & Auto-Break


def _seg_intersect_2d(a0, a1, b0, b1, eps=1e-9):
    """Proper/touching 2D segment intersection in (N, E). Returns (ta, tb) in [0, 1] or None."""
    da = a1 - a0
    db = b1 - b0
    det = da[0] * db[1] - da[1] * db[0]
    if abs(det) < eps:
        return None
    diff = b0 - a0
    ta = (diff[0] * db[1] - diff[1] * db[0]) / det
    tb = (diff[0] * da[1] - diff[1] * da[0]) / det
    if -eps <= ta <= 1.0 + eps and -eps <= tb <= 1.0 + eps:
        return max(0.0, min(1.0, float(ta))), max(0.0, min(1.0, float(tb)))
    return None


def check_crossings(lines: list[Line], tol_end: float = 1e-4) -> list[dict]:
    """Detect all 2D crossings between breaklines (and self-crossings), reporting elevation conflicts.

    Returns list of dicts: {'line_a', 'line_b', 'seg_a', 'seg_b', 'n', 'e', 'z_a', 'z_b', 'dz'}.
    """
    # Flatten segments with bboxes
    segs = []
    for li, ln in enumerate(lines):
        ring = ln.ring()
        for si in range(len(ring) - 1):
            p0, p1 = ring[si], ring[si + 1]
            lo = np.minimum(p0[:2], p1[:2])
            hi = np.maximum(p0[:2], p1[:2])
            segs.append((li, si, p0, p1, lo, hi))

    hits: list[dict] = []
    m = len(segs)
    for i in range(m):
        li, si, a0, a1, loa, hia = segs[i]
        la_len = float(np.hypot(*(a1[:2] - a0[:2])))
        if la_len < 1e-9:
            continue
        for j in range(i + 1, m):
            lj, sj, b0, b1, lob, hib = segs[j]
            if hia[0] < lob[0] - 1e-6 or loa[0] > hib[0] + 1e-6 or hia[1] < lob[1] - 1e-6 or loa[1] > hib[1] + 1e-6:
                continue
            # Skip adjacent segments of the same polyline
            if li == lj and (abs(si - sj) <= 1 or (lines[li].closed and {si, sj} == {0, len(lines[li].ring()) - 2})):
                continue
            lb_len = float(np.hypot(*(b1[:2] - b0[:2])))
            if lb_len < 1e-9:
                continue
            res = _seg_intersect_2d(a0[:2], a1[:2], b0[:2], b1[:2])
            if res is None:
                continue
            ta, tb = res
            # Ignore shared endpoints within tol_end
            da_end = min(ta, 1.0 - ta) * la_len
            db_end = min(tb, 1.0 - tb) * lb_len
            if da_end <= tol_end and db_end <= tol_end:
                continue
            pt_a = a0 + ta * (a1 - a0)
            pt_b = b0 + tb * (b1 - b0)
            za = float(pt_a[2]) if np.isfinite(pt_a[2]) else float("nan")
            zb = float(pt_b[2]) if np.isfinite(pt_b[2]) else float("nan")
            dz = za - zb if (np.isfinite(za) and np.isfinite(zb)) else float("nan")
            hits.append({
                "line_a": lines[li].name,
                "line_b": lines[lj].name,
                "idx_a": li,
                "idx_b": lj,
                "seg_a": si,
                "seg_b": sj,
                "ta": ta,
                "tb": tb,
                "n": float(pt_a[0]),
                "e": float(pt_a[1]),
                "z_a": za,
                "z_b": zb,
                "dz": dz,
            })
    return hits


def break_crossings(lines: list[Line], tol_end: float = 1e-4) -> list[Line]:
    """Split lines at every 2D crossing point so breaklines form clean non-crossing segments."""
    hits = check_crossings(lines, tol_end=tol_end)
    if not hits:
        return list(lines)

    splits: dict[tuple[int, int], list[float]] = {}
    for h in hits:
        if tol_end < h["ta"] < 1.0 - tol_end:
            splits.setdefault((h["idx_a"], h["seg_a"]), []).append(h["ta"])
        if tol_end < h["tb"] < 1.0 - tol_end:
            splits.setdefault((h["idx_b"], h["seg_b"]), []).append(h["tb"])

    out: list[Line] = []
    for li, ln in enumerate(lines):
        ring = ln.ring()
        has_split = any(k[0] == li for k in splits)
        if not has_split:
            out.append(ln)
            continue
        cur = [ring[0]]
        part = 1
        for si in range(len(ring) - 1):
            a, b = ring[si], ring[si + 1]
            ts = sorted(set(round(t, 6) for t in splits.get((li, si), ())))
            for t in ts:
                mid = a + t * (b - a)
                cur.append(mid)
                out.append(Line(name=f"{ln.name}_p{part}", pts=np.asarray(cur, float), layer=ln.layer, closed=False))
                part += 1
                cur = [mid]
            cur.append(b)
        if len(cur) >= 2:
            out.append(Line(name=f"{ln.name}_p{part}", pts=np.asarray(cur, float), layer=ln.layer, closed=False))
    return out


# ---------------------------------------------------------------- 4. Best-Fit Line & Arc


def bestfit_line(pts: np.ndarray, name: str = "BESTFIT_LINE", layer: str = "BESTFIT") -> dict:
    """2D total-least-squares straight line fit to surveyed points (N, E[, Z])."""
    arr = np.asarray(pts, float)
    if arr.ndim != 2 or len(arr) < 2 or arr.shape[1] < 2:
        raise ValueError("bestfit_line requires at least 2 points with (N, E[, Z])")

    ne = arr[:, :2]
    mean = ne.mean(axis=0)
    centered = ne - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    u = vt[0]  # unit direction in (dN, dE)
    # Orient consistently along start -> end of input sequence
    if np.dot(ne[-1] - ne[0], u) < 0:
        u = -u
    # Right-hand perpendicular normal in (N, E): if u = (dn, de), right is (-de, dn)
    nrm = np.array([-u[1], u[0]])

    proj = centered @ u
    resid = centered @ nrm
    t0, t1 = float(proj.min()), float(proj.max())
    p0_ne = mean + t0 * u
    p1_ne = mean + t1 * u

    az = math.degrees(math.atan2(u[1], u[0])) % 360.0
    length = t1 - t0

    z0 = z1 = float("nan")
    grade_pct = float("nan")
    if arr.shape[1] >= 3 and np.all(np.isfinite(arr[:, 2])):
        z = arr[:, 2]
        if length > 1e-9:
            slope, intercept = np.polyfit(proj, z, 1)
            z0 = float(slope * t0 + intercept)
            z1 = float(slope * t1 + intercept)
            grade_pct = float(slope * 100.0)
        else:
            z0 = z1 = float(np.mean(z))
            grade_pct = 0.0

    line = Line(
        name=name,
        pts=np.array([[p0_ne[0], p0_ne[1], z0], [p1_ne[0], p1_ne[1], z1]], float),
        layer=layer,
        closed=False,
    )
    return {
        "mode": "line",
        "count": len(arr),
        "start": (float(p0_ne[0]), float(p0_ne[1]), z0),
        "end": (float(p1_ne[0]), float(p1_ne[1]), z1),
        "azimuth_deg": az,
        "azimuth_dms": fmt_az(az),
        "length_m": length,
        "grade_pct": grade_pct,
        "rms_m": float(np.sqrt(np.mean(resid ** 2))),
        "max_abs_m": float(np.max(np.abs(resid))),
        "residuals": resid,
        "line": line,
    }


def bestfit_arc(pts: np.ndarray, name: str = "BESTFIT_ARC", layer: str = "BESTFIT", step_deg: float = 2.0) -> dict:
    """Best-fit 2D circular arc to surveyed points (N, E[, Z]) via Kasa init + Gauss-Newton refinement."""
    arr = np.asarray(pts, float)
    if arr.ndim != 2 or len(arr) < 3 or arr.shape[1] < 2:
        raise ValueError("bestfit_arc requires at least 3 points with (N, E[, Z])")

    e = arr[:, 1]
    n = arr[:, 0]
    e0, n0 = float(e.mean()), float(n.mean())
    x = e - e0
    y = n - n0

    # Algebraic Kasa initial guess: 2*xc*x + 2*yc*y + c = x^2 + y^2
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(x))])
    b = x ** 2 + y ** 2
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    xc, yc = float(sol[0]), float(sol[1])
    R = math.sqrt(max(sol[2] + xc ** 2 + yc ** 2, 1e-12))

    # Gauss-Newton geometric refinement (minimise sum((r_i - R)^2))
    for _ in range(25):
        dx = x - xc
        dy = y - yc
        ri = np.hypot(dx, dy)
        ri = np.where(ri < 1e-12, 1e-12, ri)
        f = ri - R
        J = np.column_stack([-dx / ri, -dy / ri, -np.ones(len(x))])
        step, _, _, _ = np.linalg.lstsq(J, -f, rcond=None)
        xc += float(step[0])
        yc += float(step[1])
        R += float(step[2])
        if np.linalg.norm(step) < 1e-10:
            break

    ce = e0 + xc
    cn = n0 + yc
    ri = np.hypot(e - ce, n - cn)
    resid = ri - R

    # Determine arc angular span in survey azimuth (clockwise from North)
    angs = np.degrees(np.arctan2(e - ce, n - cn)) % 360.0
    ang_sorted = np.sort(angs)
    gaps = np.diff(np.append(ang_sorted, ang_sorted[0] + 360.0))
    max_gap_i = int(np.argmax(gaps))
    start_az = float(ang_sorted[(max_gap_i + 1) % len(ang_sorted)])
    delta_deg = float(360.0 - gaps[max_gap_i])
    end_az = (start_az + delta_deg) % 360.0
    arc_len = R * math.radians(delta_deg)

    z_mean = float(np.nanmean(arr[:, 2])) if arr.shape[1] >= 3 and np.any(np.isfinite(arr[:, 2])) else float("nan")
    n_steps = max(4, int(math.ceil(delta_deg / max(step_deg, 0.5))))
    sample_az = np.radians(np.linspace(start_az, start_az + delta_deg, n_steps + 1))
    arc_pts = np.column_stack([
        cn + R * np.cos(sample_az),
        ce + R * np.sin(sample_az),
        np.full(len(sample_az), z_mean),
    ])
    line = Line(name=name, pts=arc_pts, layer=layer, closed=False)
    return {
        "mode": "arc",
        "count": len(arr),
        "center_n": cn,
        "center_e": ce,
        "radius_m": R,
        "start_az_deg": start_az,
        "end_az_deg": end_az,
        "delta_deg": delta_deg,
        "arc_length_m": arc_len,
        "rms_m": float(np.sqrt(np.mean(resid ** 2))),
        "max_abs_m": float(np.max(np.abs(resid))),
        "residuals": resid,
        "line": line,
    }


# ---------------------------------------------------------------- CLI runners


def run_lineclean(
    input_path: str,
    out_dir: str,
    join_tol: float | None = None,
    weed_xy: float | None = None,
    weed_z: float | None = 0.005,
    do_check_crossings: bool = True,
    do_break_crossings: bool = False,
    layers: list[str] | None = None,
    name: str | None = None,
) -> dict:
    """CLI runner for `surfpatch lineclean`."""
    lines = read_lines(input_path, layers=layers)
    n_in = len(lines)
    v_in = sum(len(ln.pts) for ln in lines)

    if join_tol is not None and join_tol > 0:
        lines = smart_join(lines, tol=join_tol)
    if weed_xy is not None and weed_xy > 0:
        lines = weed_lines(lines, tol_xy=weed_xy, tol_z=weed_z)

    crossings = check_crossings(lines) if (do_check_crossings or do_break_crossings) else []
    if do_break_crossings and crossings:
        lines = break_crossings(lines)

    stem = name or os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    dxf_path = os.path.join(out_dir, f"{stem}_clean.dxf")
    xml_path = os.path.join(out_dir, f"{stem}_clean.xml")
    write_lines_dxf(dxf_path, lines)
    write_lines_landxml(xml_path, lines)

    cross_csv = None
    if do_check_crossings:
        cross_csv = os.path.join(out_dir, f"{stem}_crossings.csv")
        with open(cross_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["line_a", "line_b", "n", "e", "z_a", "z_b", "dz"])
            for h in crossings:
                w.writerow([
                    h["line_a"], h["line_b"],
                    f"{h['n']:.4f}", f"{h['e']:.4f}",
                    "" if math.isnan(h["z_a"]) else f"{h['z_a']:.4f}",
                    "" if math.isnan(h["z_b"]) else f"{h['z_b']:.4f}",
                    "" if math.isnan(h["dz"]) else f"{h['dz']:.4f}",
                ])

    return {
        "lines_in": n_in,
        "lines_out": len(lines),
        "vertices_in": v_in,
        "vertices_out": sum(len(ln.pts) for ln in lines),
        "crossings": len(crossings),
        "dxf": dxf_path,
        "xml": xml_path,
        "crossings_csv": cross_csv,
    }


def _load_points_any(path: str) -> tuple[list[str], np.ndarray]:
    """Load points from CSV (via surfpatch.io.read_shots) or DXF POINT entities."""
    if path.lower().endswith(".dxf"):
        pts = read_points_dxf(path)
        if not pts:
            raise ValueError(f"no DXF POINT entities found in {path}")
        names = [p[0] for p in pts]
        arr = np.array([[p[1], p[2], p[3]] for p in pts], float)
        return names, arr
    from .io import read_shots
    sh = read_shots(path)
    return list(sh.name), np.asarray(sh.points, float)


def run_bestfit(
    input_path: str,
    mode: str,
    out_dir: str,
    name: str | None = None,
    title: str | None = None,
) -> dict:
    """CLI runner for `surfpatch bestfit`: fits line or arc, writes DXF, residuals CSV, and 11x17 QC PDF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import maputil

    pt_names, arr = _load_points_any(input_path)
    stem = name or os.path.splitext(os.path.basename(input_path))[0]
    res = bestfit_line(arr, name=f"{stem}_LINE") if mode == "line" else bestfit_arc(arr, name=f"{stem}_ARC")

    os.makedirs(out_dir, exist_ok=True)
    dxf_path = os.path.join(out_dir, f"{stem}_bestfit.dxf")
    csv_path = os.path.join(out_dir, f"{stem}_residuals.csv")
    pdf_path = os.path.join(out_dir, f"{stem}_bestfit.pdf")

    dxf_pts = [(nm, float(p[0]), float(p[1]), float(p[2]) if np.isfinite(p[2]) else 0.0, "SHOTS") for nm, p in zip(pt_names, arr)]
    write_lines_dxf(dxf_path, [res["line"]], points=dxf_pts)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["point", "n", "e", "z", "residual_m", "residual_mm"])
        for nm, p, r in zip(pt_names, arr, res["residuals"]):
            w.writerow([nm, f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}" if np.isfinite(p[2]) else "", f"{r:+.4f}", f"{r * 1000.0:+.1f}"])

    # 11x17 landscape QC sheet (plan on left, residual bar chart on right)
    fig, (ax_plan, ax_res) = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.5, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.96, top=0.88, bottom=0.09, wspace=0.22)

    ln_pts = res["line"].pts
    ax_plan.plot(ln_pts[:, 1], ln_pts[:, 0], color="#1f5aa6", linewidth=2.0, label=f"Best-fit {mode}")
    ax_plan.scatter(arr[:, 1], arr[:, 0], color="#d9480f", s=28, zorder=5, label=f"Surveyed points (n={len(arr)})")
    ax_plan.set_aspect("equal", adjustable="datalim")
    maputil.coord_grid(ax_plan)
    maputil.scale_bar(ax_plan)
    maputil.north_arrow(ax_plan)
    ax_plan.legend(loc="lower left", fontsize=9)
    ax_plan.set_title("Plan View", fontsize=11, fontweight="bold")

    idx = np.arange(len(arr))
    res_mm = res["residuals"] * 1000.0
    ax_res.axhline(0.0, color="#333333", linewidth=0.9)
    ax_res.bar(idx, res_mm, color=["#2b8a3e" if abs(v) <= 15.0 else "#c92a2a" for v in res_mm], alpha=0.85)
    ax_res.set_ylabel("Residual (mm)")
    ax_res.set_xlabel("Point Index")
    ax_res.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_res.set_title(f"Residuals (RMS {res['rms_m']*1000:.1f} mm | Max {res['max_abs_m']*1000:.1f} mm)", fontsize=11, fontweight="bold")

    if mode == "line":
        sub = f"Azimuth {res['azimuth_dms']} | Length {res['length_m']:.3f} m | RMS {res['rms_m']*1000:.1f} mm | Max {res['max_abs_m']*1000:.1f} mm"
    else:
        sub = f"Center N {res['center_n']:.3f}, E {res['center_e']:.3f} | R {res['radius_m']:.3f} m | Delta {res['delta_deg']:.2f} deg | RMS {res['rms_m']*1000:.1f} mm"
    fig.suptitle(title or f"Best-Fit {mode.title()} QC — {stem}", fontsize=14, fontweight="bold", y=0.96)
    fig.text(0.5, 0.92, sub, ha="center", fontsize=10, color="#444444")
    fig.savefig(pdf_path, dpi=150)
    plt.close(fig)

    return {**{k: v for k, v in res.items() if k not in ("residuals", "line")}, "dxf": dxf_path, "csv": csv_path, "pdf": pdf_path}
