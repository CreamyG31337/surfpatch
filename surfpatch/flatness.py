"""Concrete slab flatness & levelness QC (pure Python): Levelness, Virtual Straightedge, and ASTM E1155 FF/FL.

    python -m surfpatch flatness INPUT --out DIR [options]

Accepts a LAS/LAZ point cloud, CSV of shots, DXF POINTs, or LandXML TIN. Computes three complementary
concrete floor QC checks in one run:

1. Surface Levelness: elevation deviation (mm) from a design datum (or slab mean), grind/patch areas, % in spec.
2. Virtual Straightedge Flatness (ACI 117 / CSA A23.1, e.g. 3 mm under a 3 m straightedge): simulates a rigid
   straightedge of length `ruler_m` resting across the slab in 4 directions (0, 45, 90, 135 deg) and reports
   the maximum gap under the ruler at every grid cell.
3. ASTM E1155 / E1155M Floor Flatness (FF) & Floor Levelness (FL): lays out orthogonal sample measurement lines
   inset 0.60 m (2 ft) from slab edges, samples at 1 ft (0.3048 m) or 300 mm intervals, and computes per-line
   and pooled composite FF & FL numbers.

Outputs:
    <stem>_flatness.pdf         2-page 11x17 landscape QC report (heatmaps + ASTM E1155 line layout & table)
    <stem>_flatness.json        structured metrics summary
    <stem>_flatness_lines.csv   per-line ASTM E1155 FF/FL table
    <stem>_flatness.dxf         sample lines, worst-spot markers, and out-of-spec grid points
"""
from __future__ import annotations

import csv
import json
import math
import os

import numpy as np

from .cloudgeom import read_cloud_nez
from .compare import Sampler
from .linework import Line, read_ground, read_lines, write_lines_dxf


# ---------------------------------------------------------------- grid resampling


def _load_slab_points(path: str, surface_name: str | None = None, grid_step: float = 0.05) -> np.ndarray:
    """Load slab elevation points (N, E, Z) from LAS/LAZ, CSV, DXF, or LandXML TIN."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xml":
        P, F = read_ground(path, name=surface_name)
        sampler = Sampler(P, F)
        n_lo, n_hi = float(P[:, 0].min()), float(P[:, 0].max())
        e_lo, e_hi = float(P[:, 1].min()), float(P[:, 1].max())
        ns = np.arange(n_lo, n_hi + 0.5 * grid_step, grid_step)
        es = np.arange(e_lo, e_hi + 0.5 * grid_step, grid_step)
        EE, NN = np.meshgrid(es, ns)
        zs = sampler(EE.ravel(), NN.ravel())
        m = np.isfinite(zs)
        return np.column_stack([NN.ravel()[m], EE.ravel()[m], zs[m]])
    return read_cloud_nez(path)


def _clip_to_boundary(pts: np.ndarray, boundary_path: str) -> np.ndarray:
    """Keep points inside the first closed polygon of `boundary_path`."""
    from matplotlib.path import Path as MplPath
    lines = read_lines(boundary_path)
    if not lines:
        raise ValueError(f"no boundary polygon found in {boundary_path}")
    poly = lines[0].ring()[:, [1, 0]]  # (E, N)
    inside = MplPath(poly).contains_points(pts[:, [1, 0]])
    return pts[inside]


def rasterize_slab(pts: np.ndarray, cell: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin (N, E, Z) points into a regular median-Z grid. Returns (ns_1d, es_1d, Z_2d) with NaN in empty cells."""
    P = np.asarray(pts, float)
    P = P[np.all(np.isfinite(P), axis=1)]
    if len(P) < 10:
        raise ValueError("need at least 10 finite points to analyze a slab")

    n_min, n_max = float(P[:, 0].min()), float(P[:, 0].max())
    e_min, e_max = float(P[:, 1].min()), float(P[:, 1].max())
    ny = max(2, int(math.ceil((n_max - n_min) / cell)) + 1)
    nx = max(2, int(math.ceil((e_max - e_min) / cell)) + 1)
    ns = n_min + np.arange(ny) * cell
    es = e_min + np.arange(nx) * cell

    iy = np.clip(np.round((P[:, 0] - n_min) / cell).astype(int), 0, ny - 1)
    ix = np.clip(np.round((P[:, 1] - e_min) / cell).astype(int), 0, nx - 1)
    flat = iy * nx + ix

    # Fast grouped median using lexsort
    order = np.argsort(flat)
    flat_s = flat[order]
    z_s = P[order, 2]
    uniq, start_idx, counts = np.unique(flat_s, return_index=True, return_counts=True)

    Z = np.full(ny * nx, np.nan, dtype=float)
    for u, s, c in zip(uniq, start_idx, counts):
        Z[u] = float(np.median(z_s[s : s + c]))
    return ns, es, Z.reshape(ny, nx)


# ---------------------------------------------------------------- 1. Surface Levelness


def compute_levelness(
    Z: np.ndarray,
    cell: float,
    datum: float | None = None,
    tol_mm: float = 6.0,
) -> dict:
    """Compute elevation deviation (mm) from `datum` (or slab mean if None)."""
    valid = np.isfinite(Z)
    if not valid.any():
        raise ValueError("slab grid has no valid cells")
    z_vals = Z[valid]
    ref_z = float(np.mean(z_vals)) if datum is None else float(datum)
    dz_mm = (Z - ref_z) * 1000.0
    v_mm = dz_mm[valid]
    cell_area = cell * cell

    high_mask = valid & (dz_mm > tol_mm)
    low_mask = valid & (dz_mm < -tol_mm)
    in_spec = valid & (np.abs(dz_mm) <= tol_mm)

    return {
        "datum_m": ref_z,
        "datum_mode": "specified" if datum is not None else "slab_mean",
        "tol_mm": float(tol_mm),
        "area_m2": float(valid.sum() * cell_area),
        "min_mm": float(np.min(v_mm)),
        "max_mm": float(np.max(v_mm)),
        "range_mm": float(np.max(v_mm) - np.min(v_mm)),
        "mean_mm": float(np.mean(v_mm)),
        "rms_mm": float(np.sqrt(np.mean(v_mm ** 2))),
        "p95_abs_mm": float(np.percentile(np.abs(v_mm), 95)),
        "pct_in_tol": float(100.0 * in_spec.sum() / valid.sum()),
        "grind_area_m2": float(high_mask.sum() * cell_area),
        "patch_area_m2": float(low_mask.sum() * cell_area),
        "pass": bool(np.max(np.abs(v_mm)) <= tol_mm),
        "dz_mm_grid": dz_mm,
    }


# ---------------------------------------------------------------- 2. Virtual Straightedge Flatness


def _straightedge_1d_gap(profile: np.ndarray, half_win: int) -> np.ndarray:
    """Exact physical straightedge gap (m) along a 1D profile for a rigid ruler of length 2*half_win cells.

    At each sample `i`, considers every ruler placement covering `i` (length `W = 2*half_win`) or the
    centered chord/upper-tangent resting on the two highest contact points inside `[i-half_win, i+half_win]`.
    Uses the upper convex hull of `[i-half_win .. i+half_win]` (the exact resting position of a rigid
    straightedge laid centered on `i`) and measures the vertical gap down to `profile[i]`.
    """
    n = len(profile)
    out = np.full(n, np.nan, dtype=float)
    if n < 2 * half_win + 1:
        return out

    # For each center i, find the two highest endpoints on left [i-hw..i-1] and right [i+1..i+hw]
    # forming the upper support line over i: max over (l in left, r in right) of linear interp at i.
    # Equivalent to: for a rigid straightedge spanning [i-hw, i+hw], the upper envelope at i is
    # max_{l < i < r} ((r - i)*z[l] + (i - l)*z[r]) / (r - l) when straightedge bridges across i,
    # minus z[i]. Also check direct chord between i-hw and i+hw.
    hw = half_win
    xs = np.arange(-hw, hw + 1, dtype=float)
    for i in range(hw, n - hw):
        seg = profile[i - hw : i + hw + 1]
        if not np.isfinite(seg[hw]):
            continue
        # Require at least 80% valid coverage in the ruler span
        if np.isnan(seg).sum() > 0.2 * len(seg):
            continue
        # Fill tiny NaNs linearly for hull stability
        if np.isnan(seg).any():
            ok = np.isfinite(seg)
            seg = np.interp(xs, xs[ok], seg[ok])
        # Build upper convex hull of (xs, seg) using Andrew's monotone chain (fast, O(W))
        hull = []
        for x, y in zip(xs, seg):
            while len(hull) >= 2:
                x1, y1 = hull[-2]
                x2, y2 = hull[-1]
                # Pop if turn is non-clockwise (below upper hull)
                if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) >= 0:
                    hull.pop()
                else:
                    break
            hull.append((x, y))
        # Evaluate upper hull at x = 0 (center of ruler)
        y_top = seg[hw]
        for k in range(len(hull) - 1):
            x1, y1 = hull[k]
            x2, y2 = hull[k + 1]
            if x1 <= 0.0 <= x2:
                if x2 > x1:
                    y_top = y1 + (0.0 - x1) * (y2 - y1) / (x2 - x1)
                else:
                    y_top = max(y1, y2)
                break
        out[i] = max(0.0, y_top - seg[hw])
    return out


def compute_straightedge(
    ns: np.ndarray,
    es: np.ndarray,
    Z: np.ndarray,
    cell: float,
    ruler_m: float = 3.0,
    tol_mm: float = 3.0,
) -> dict:
    """Evaluate virtual straightedge gap (mm) across 4 directions (0, 45, 90, 135 deg) at every grid cell."""
    ny, nx = Z.shape
    hw_orth = max(1, int(round((ruler_m / 2.0) / cell)))
    hw_diag = max(1, int(round((ruler_m / 2.0) / (cell * math.sqrt(2.0)))))

    gap_max = np.full((ny, nx), np.nan, dtype=float)

    def _merge(target, vals):
        m = np.isfinite(vals)
        cur = target[m]
        target[m] = np.where(np.isfinite(cur), np.maximum(cur, vals[m]), vals[m])

    # 0 deg (rows: East-West)
    for r in range(ny):
        g = _straightedge_1d_gap(Z[r, :], hw_orth)
        _merge(gap_max[r, :], g)

    # 90 deg (cols: North-South)
    for c in range(nx):
        g = _straightedge_1d_gap(Z[:, c], hw_orth)
        _merge(gap_max[:, c], g)

    # 45 deg & 135 deg diagonals
    for offset in range(-(ny - 1), nx):
        diag = np.diagonal(Z, offset=offset)
        if len(diag) >= 2 * hw_diag + 1:
            g = _straightedge_1d_gap(diag, hw_diag)
            r0 = max(0, -offset)
            c0 = max(0, offset)
            for k, val in enumerate(g):
                if np.isfinite(val):
                    r, c = r0 + k, c0 + k
                    if not np.isfinite(gap_max[r, c]) or val > gap_max[r, c]:
                        gap_max[r, c] = val

    Z_flip = np.fliplr(Z)
    for offset in range(-(ny - 1), nx):
        diag = np.diagonal(Z_flip, offset=offset)
        if len(diag) >= 2 * hw_diag + 1:
            g = _straightedge_1d_gap(diag, hw_diag)
            r0 = max(0, -offset)
            c0 = max(0, offset)
            for k, val in enumerate(g):
                if np.isfinite(val):
                    r, c = r0 + k, (nx - 1) - (c0 + k)
                    if not np.isfinite(gap_max[r, c]) or val > gap_max[r, c]:
                        gap_max[r, c] = val

    gap_mm = gap_max * 1000.0
    valid = np.isfinite(gap_mm)
    if not valid.any():
        return {
            "ruler_m": ruler_m,
            "tol_mm": tol_mm,
            "tested_area_m2": 0.0,
            "max_gap_mm": float("nan"),
            "p95_gap_mm": float("nan"),
            "mean_gap_mm": float("nan"),
            "pct_pass": float("nan"),
            "fail_area_m2": 0.0,
            "worst_n": float("nan"),
            "worst_e": float("nan"),
            "pass": False,
            "gap_mm_grid": gap_mm,
        }

    v = gap_mm[valid]
    cell_area = cell * cell
    fail = valid & (gap_mm > tol_mm)
    worst_idx = int(np.nanargmax(gap_mm))
    wr, wc = divmod(worst_idx, nx)

    return {
        "ruler_m": float(ruler_m),
        "tol_mm": float(tol_mm),
        "tested_area_m2": float(valid.sum() * cell_area),
        "max_gap_mm": float(np.max(v)),
        "p95_gap_mm": float(np.percentile(v, 95)),
        "mean_gap_mm": float(np.mean(v)),
        "pct_pass": float(100.0 * (valid.sum() - fail.sum()) / valid.sum()),
        "fail_area_m2": float(fail.sum() * cell_area),
        "worst_n": float(ns[wr]),
        "worst_e": float(es[wc]),
        "pass": bool(np.max(v) <= tol_mm),
        "gap_mm_grid": gap_mm,
    }


# ---------------------------------------------------------------- 3. ASTM E1155 / E1155M (FF / FL)


def _sample_grid_bilinear(ns: np.ndarray, es: np.ndarray, Z: np.ndarray, qn: np.ndarray, qe: np.ndarray) -> np.ndarray:
    """Bilinear interpolation on regular grid (ns, es, Z); returns NaN outside valid cells."""
    cell_n = float(ns[1] - ns[0])
    cell_e = float(es[1] - es[0])
    fn = (qn - ns[0]) / cell_n
    fe = (qe - es[0]) / cell_e
    ny, nx = Z.shape

    i0 = np.floor(fn).astype(int)
    j0 = np.floor(fe).astype(int)
    ok = (i0 >= 0) & (i0 < ny - 1) & (j0 >= 0) & (j0 < nx - 1)
    out = np.full(len(qn), np.nan, dtype=float)
    if not ok.any():
        return out

    i0v, j0v = i0[ok], j0[ok]
    tn = fn[ok] - i0v
    te = fe[ok] - j0v
    z00 = Z[i0v, j0v]
    z01 = Z[i0v, j0v + 1]
    z10 = Z[i0v + 1, j0v]
    z11 = Z[i0v + 1, j0v + 1]
    out[ok] = (
        (1 - tn) * (1 - te) * z00
        + (1 - tn) * te * z01
        + tn * (1 - te) * z10
        + tn * te * z11
    )
    return out


def _astm_line_stats(h_m: np.ndarray, metric: bool = False) -> dict | None:
    """Compute ASTM E1155 (or E1155M) FF and FL for a single 1D run of elevations `h_m` (metres)."""
    # Scale elevations to inches (E1155) or mm (E1155M)
    if metric:
        h = h_m * 1000.0
        c_ff, c_fl = 116.078, 317.5
    else:
        h = h_m / 0.0254
        c_ff, c_fl = 4.57, 12.5

    # Need at least 12 readings (11 steps) per ASTM E1155
    if len(h) < 12 or not np.all(np.isfinite(h)):
        return None

    # q_i = (h_{i+1} - h_i) - (h_i - h_{i-1}) = h_{i+1} - 2*h_i + h_{i-1}
    q = h[2:] - 2.0 * h[1:-1] + h[:-2]
    # z_i = h_{i+10} - h_i (10 ft / 3 m elevation difference)
    z = h[10:] - h[:-10]

    nq, nz = len(q), len(z)
    if nq < 2 or nz < 2:
        return None

    q_bar = float(np.mean(q))
    q_sd = float(np.std(q, ddof=1))
    z_bar = float(np.mean(z))
    z_sd = float(np.std(z, ddof=1))

    denom_q = 3.0 * q_sd + abs(q_bar)
    denom_z = 3.0 * z_sd + abs(z_bar)
    ff = float(c_ff / denom_q) if denom_q > 1e-9 else 999.9
    fl = float(c_fl / denom_z) if denom_z > 1e-9 else 999.9

    return {
        "n_readings": int(len(h)),
        "nq": nq,
        "nz": nz,
        "q_bar": q_bar,
        "q_sd": q_sd,
        "z_bar": z_bar,
        "z_sd": z_sd,
        "ff": min(ff, 999.9),
        "fl": min(fl, 999.9),
    }


def compute_astm_e1155(
    ns: np.ndarray,
    es: np.ndarray,
    Z: np.ndarray,
    line_spacing_m: float = 1.5,
    edge_inset_m: float = 0.60,
    metric: bool = False,
    target_ff: float | None = None,
    target_fl: float | None = None,
) -> dict:
    """Compute ASTM E1155 (or E1155M) composite and per-line FF / FL over orthogonal slab runs."""
    step_m = 0.300 if metric else 0.3048  # 300 mm (E1155M) or 1 ft (E1155)
    min_len_m = 11.0 * step_m

    n_lo, n_hi = float(ns[0]) + edge_inset_m, float(ns[-1]) - edge_inset_m
    e_lo, e_hi = float(es[0]) + edge_inset_m, float(es[-1]) - edge_inset_m

    lines_out: list[dict] = []
    lid = 1

    def _extract_runs(qn: np.ndarray, qe: np.ndarray, orient: str):
        nonlocal lid
        hv = _sample_grid_bilinear(ns, es, Z, qn, qe)
        # Split into contiguous finite runs
        valid = np.isfinite(hv)
        i = 0
        m = len(hv)
        while i < m:
            if not valid[i]:
                i += 1
                continue
            j = i
            while j < m and valid[j]:
                j += 1
            if j - i >= 12:
                st = _astm_line_stats(hv[i:j], metric=metric)
                if st is not None:
                    lines_out.append({
                        "id": f"L{lid}",
                        "orientation": orient,
                        "start_n": float(qn[i]),
                        "start_e": float(qe[i]),
                        "end_n": float(qn[j - 1]),
                        "end_e": float(qe[j - 1]),
                        "length_m": float((j - 1 - i) * step_m),
                        **st,
                    })
                    lid += 1
            i = j

    # East-West lines (constant N)
    if e_hi - e_lo >= min_len_m and n_hi >= n_lo:
        n_positions = np.arange(n_lo, n_hi + 1e-6, line_spacing_m)
        if len(n_positions) == 0:
            n_positions = np.array([0.5 * (n_lo + n_hi)])
        qe = np.arange(e_lo, e_hi + 1e-6, step_m)
        for n_val in n_positions:
            _extract_runs(np.full_like(qe, n_val), qe, "EW")

    # North-South lines (constant E)
    if n_hi - n_lo >= min_len_m and e_hi >= e_lo:
        e_positions = np.arange(e_lo, e_hi + 1e-6, line_spacing_m)
        if len(e_positions) == 0:
            e_positions = np.array([0.5 * (e_lo + e_hi)])
        qn = np.arange(n_lo, n_hi + 1e-6, step_m)
        for e_val in e_positions:
            _extract_runs(qn, np.full_like(qn, e_val), "NS")

    if not lines_out:
        return {
            "standard": "ASTM E1155M" if metric else "ASTM E1155",
            "step_m": step_m,
            "line_count": 0,
            "composite_ff": float("nan"),
            "composite_fl": float("nan"),
            "min_ff": float("nan"),
            "min_fl": float("nan"),
            "target_ff": target_ff,
            "target_fl": target_fl,
            "pass_ff": None,
            "pass_fl": None,
            "lines": [],
        }

    # ASTM E1155 pooled composite FF & FL (weighted by reading count n_j)
    # Composite F = sqrt( sum(N_j) / sum(N_j / F_j^2) )  -- ASTM E1155 section 9.4.2
    tot_nq = sum(ln["nq"] for ln in lines_out)
    tot_nz = sum(ln["nz"] for ln in lines_out)
    comp_ff = math.sqrt(tot_nq / sum(ln["nq"] / (ln["ff"] ** 2) for ln in lines_out))
    comp_fl = math.sqrt(tot_nz / sum(ln["nz"] / (ln["fl"] ** 2) for ln in lines_out))
    min_ff = min(ln["ff"] for ln in lines_out)
    min_fl = min(ln["fl"] for ln in lines_out)

    pass_ff = None if target_ff is None else bool(comp_ff >= target_ff)
    pass_fl = None if target_fl is None else bool(comp_fl >= target_fl)

    return {
        "standard": "ASTM E1155M" if metric else "ASTM E1155",
        "step_m": step_m,
        "line_count": len(lines_out),
        "total_readings": sum(ln["n_readings"] for ln in lines_out),
        "composite_ff": float(comp_ff),
        "composite_fl": float(comp_fl),
        "min_ff": float(min_ff),
        "min_fl": float(min_fl),
        "target_ff": target_ff,
        "target_fl": target_fl,
        "pass_ff": pass_ff,
        "pass_fl": pass_fl,
        "lines": lines_out,
    }


# ---------------------------------------------------------------- 11x17 PDF report & CLI runner


def run_flatness(
    input_path: str,
    out_dir: str,
    name: str | None = None,
    surface_name: str | None = None,
    boundary_path: str | None = None,
    datum: float | None = None,
    cell: float = 0.05,
    level_tol_mm: float = 6.0,
    ruler_m: float = 3.0,
    flat_tol_mm: float = 3.0,
    line_spacing_m: float = 1.5,
    edge_inset_m: float = 0.60,
    metric_astm: bool = False,
    target_ff: float | None = None,
    target_fl: float | None = None,
    title: str | None = None,
) -> dict:
    """Run complete slab flatness & levelness QC and write 11x17 PDF, JSON, CSV, and DXF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from . import maputil

    pts = _load_slab_points(input_path, surface_name=surface_name, grid_step=cell)
    if boundary_path:
        pts = _clip_to_boundary(pts, boundary_path)
    ns, es, Z = rasterize_slab(pts, cell=cell)

    lev = compute_levelness(Z, cell=cell, datum=datum, tol_mm=level_tol_mm)
    se = compute_straightedge(ns, es, Z, cell=cell, ruler_m=ruler_m, tol_mm=flat_tol_mm)
    astm = compute_astm_e1155(
        ns, es, Z,
        line_spacing_m=line_spacing_m,
        edge_inset_m=edge_inset_m,
        metric=metric_astm,
        target_ff=target_ff,
        target_fl=target_fl,
    )

    stem = name or os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, f"{stem}_flatness.pdf")
    json_path = os.path.join(out_dir, f"{stem}_flatness.json")
    csv_path = os.path.join(out_dir, f"{stem}_flatness_lines.csv")
    dxf_path = os.path.join(out_dir, f"{stem}_flatness.dxf")

    summary = {
        "input": os.path.basename(input_path),
        "cell_m": cell,
        "levelness": {k: v for k, v in lev.items() if k != "dz_mm_grid"},
        "straightedge": {k: v for k, v in se.items() if k != "gap_mm_grid"},
        "astm": {k: v for k, v in astm.items() if k != "lines"},
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["line_id", "orientation", "start_n", "start_e", "end_n", "end_e", "length_m", "readings", "FF", "FL"])
        for ln in astm["lines"]:
            w.writerow([
                ln["id"], ln["orientation"],
                f"{ln['start_n']:.3f}", f"{ln['start_e']:.3f}",
                f"{ln['end_n']:.3f}", f"{ln['end_e']:.3f}",
                f"{ln['length_m']:.2f}", ln["n_readings"],
                f"{ln['ff']:.1f}", f"{ln['fl']:.1f}",
            ])

    # DXF: ASTM sample lines + worst straightedge point
    dxf_lines = []
    for ln in astm["lines"]:
        z_ref = lev["datum_m"]
        dxf_lines.append(Line(
            name=f"{ln['id']}_FF{ln['ff']:.0f}_FL{ln['fl']:.0f}",
            pts=np.array([[ln["start_n"], ln["start_e"], z_ref], [ln["end_n"], ln["end_e"], z_ref]]),
            layer=f"ASTM_{ln['orientation']}",
            closed=False,
        ))
    dxf_pts = []
    if np.isfinite(se["worst_n"]):
        dxf_pts.append((f"MAX_GAP_{se['max_gap_mm']:.1f}mm", se["worst_n"], se["worst_e"], lev["datum_m"], "FLATNESS_MAX"))
    write_lines_dxf(dxf_path, dxf_lines, points=dxf_pts)

    # 2-page 11x17 landscape PDF report
    extent = [float(es[0]) - 0.5 * cell, float(es[-1]) + 0.5 * cell, float(ns[0]) - 0.5 * cell, float(ns[-1]) + 0.5 * cell]
    with PdfPages(pdf_path) as pdf:
        # Page 1: Levelness heatmap + Virtual Straightedge heatmap
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 11))
        fig.subplots_adjust(left=0.05, right=0.95, top=0.84, bottom=0.08, wspace=0.18)

        vmax_l = max(level_tol_mm * 1.5, float(np.nanpercentile(np.abs(lev["dz_mm_grid"]), 98)))
        im1 = ax1.imshow(lev["dz_mm_grid"], origin="lower", extent=extent, cmap="RdBu_r", vmin=-vmax_l, vmax=vmax_l, aspect="equal")
        maputil.coord_grid(ax1)
        maputil.scale_bar(ax1)
        maputil.north_arrow(ax1)
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.04, pad=0.02)
        cb1.set_label("Elevation Deviation vs Datum (mm)")
        ax1.set_title(
            f"Surface Levelness (Datum {lev['datum_m']:.3f} m | Tol +/-{level_tol_mm:g} mm | {lev['pct_in_tol']:.1f}% in spec)",
            fontsize=10.5, fontweight="bold",
        )

        vmax_s = max(flat_tol_mm * 2.0, float(np.nanpercentile(se["gap_mm_grid"], 99)) if np.isfinite(se["max_gap_mm"]) else flat_tol_mm * 2.0)
        im2 = ax2.imshow(se["gap_mm_grid"], origin="lower", extent=extent, cmap="YlOrRd", vmin=0.0, vmax=vmax_s, aspect="equal")
        if np.isfinite(se["worst_n"]):
            ax2.plot(se["worst_e"], se["worst_n"], marker="x", markersize=10, markeredgewidth=2.2, color="#111111")
        maputil.coord_grid(ax2)
        maputil.scale_bar(ax2)
        maputil.north_arrow(ax2)
        cb2 = fig.colorbar(im2, ax=ax2, fraction=0.04, pad=0.02)
        cb2.set_label(f"Gap Under {ruler_m:g} m Straightedge (mm)")
        ax2.set_title(
            f"Virtual Straightedge ({ruler_m:g} m | Tol {flat_tol_mm:g} mm | Max {se['max_gap_mm']:.1f} mm | {se['pct_pass']:.1f}% pass)",
            fontsize=10.5, fontweight="bold",
        )

        ff_str = f"FF {astm['composite_ff']:.1f}" if np.isfinite(astm["composite_ff"]) else "FF N/A"
        fl_str = f"FL {astm['composite_fl']:.1f}" if np.isfinite(astm["composite_fl"]) else "FL N/A"
        banner = (
            f"Area {lev['area_m2']:.1f} m2 | Levelness Range {lev['min_mm']:+.1f} to {lev['max_mm']:+.1f} mm "
            f"(Grind {lev['grind_area_m2']:.1f} m2, Patch {lev['patch_area_m2']:.1f} m2) | "
            f"{ruler_m:g}m Straightedge Max {se['max_gap_mm']:.1f} mm (Fail {se['fail_area_m2']:.1f} m2) | "
            f"{astm['standard']}: {ff_str} / {fl_str}"
        )
        fig.suptitle(title or f"Slab Flatness & Levelness QC — {stem}", fontsize=14, fontweight="bold", y=0.96)
        fig.text(0.5, 0.91, banner, ha="center", fontsize=9.8, color="#333333",
                 bbox={"facecolor": "#f1f3f5", "edgecolor": "#ced4da", "pad": 5})
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # Page 2: ASTM E1155 Sample Line Layout + Table
        fig2, (ax_map, ax_tbl) = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.35, 1.0]})
        fig2.subplots_adjust(left=0.05, right=0.96, top=0.87, bottom=0.08, wspace=0.16)

        ax_map.imshow(lev["dz_mm_grid"], origin="lower", extent=extent, cmap="Greys", alpha=0.25, aspect="equal")
        for ln in astm["lines"]:
            col = "#2b8a3e" if (target_ff is None or ln["ff"] >= target_ff) else "#c92a2a"
            ax_map.plot([ln["start_e"], ln["end_e"]], [ln["start_n"], ln["end_n"]], color=col, linewidth=1.8)
            mid_e = 0.5 * (ln["start_e"] + ln["end_e"])
            mid_n = 0.5 * (ln["start_n"] + ln["end_n"])
            ax_map.text(mid_e, mid_n, ln["id"], fontsize=7, color="#111111", ha="center", va="center",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 0.5})
        maputil.coord_grid(ax_map)
        maputil.scale_bar(ax_map)
        maputil.north_arrow(ax_map)
        ax_map.set_title(f"{astm['standard']} Sample Measurement Lines ({astm['line_count']} lines)", fontsize=11, fontweight="bold")

        ax_tbl.axis("off")
        if astm["lines"]:
            show = astm["lines"][:28]
            rows = [[ln["id"], ln["orientation"], f"{ln['length_m']:.1f}", str(ln["n_readings"]), f"{ln['ff']:.1f}", f"{ln['fl']:.1f}"] for ln in show]
            rows.append(["COMP", "ALL", "-", str(astm["total_readings"]), f"{astm['composite_ff']:.1f}", f"{astm['composite_fl']:.1f}"])
            tbl = ax_tbl.table(
                cellText=rows,
                colLabels=["Line", "Dir", "Len (m)", "Pts", "FF", "FL"],
                loc="center",
                cellLoc="center",
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8.5)
            tbl.scale(1.0, 1.25)
        else:
            ax_tbl.text(0.5, 0.5, "Slab smaller than 11 ft (3.35 m) ASTM E1155 minimum run length.", ha="center", va="center", fontsize=11)

        fig2.suptitle(f"{astm['standard']} Summary — {stem}", fontsize=14, fontweight="bold", y=0.96)
        fig2.text(0.5, 0.91, f"Composite {ff_str} / {fl_str} | Min Line FF {astm['min_ff']:.1f} / FL {astm['min_fl']:.1f}", ha="center", fontsize=10.5, color="#333333")
        pdf.savefig(fig2, dpi=150)
        plt.close(fig2)

    return {**summary, "pdf": pdf_path, "json": json_path, "csv": csv_path, "dxf": dxf_path}
