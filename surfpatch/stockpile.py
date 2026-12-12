"""Exact TIN volume above/below a datum elevation or sloped perimeter base plane.

Replaces Cyclone 3DR `SPoly.VolumeFromElevation` and TBC Stockpile / Datum Volume:

    python -m surfpatch vol-datum SURFACE (--datum Z | --base-plane) [--boundary DXF] --out DIR

Uses exact sub-triangle splitting along the zero-crossing plane (zero grid discretization error).

Outputs:
    <stem>_voldatum.pdf   11x17 landscape height-above-datum map + volume KPI summary
    <stem>_voldatum.json  exact volume above, volume below, net volume, plan area, min/max height
"""
from __future__ import annotations

import json
import os

import numpy as np

from .linework import read_ground, read_lines


def _boundary_vertex_indices(F: np.ndarray) -> np.ndarray:
    """Return unique vertex indices lying on open boundary edges (edges used by only 1 triangle)."""
    edges = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    edges.sort(axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    b_edges = uniq[counts == 1]
    if len(b_edges) == 0:
        return np.unique(F)
    return np.unique(b_edges.ravel())


def fit_base_plane(P: np.ndarray, F: np.ndarray) -> tuple[float, float, float]:
    """Fit z = a*N + b*E + c to the TIN's perimeter vertices (least squares)."""
    b_idx = _boundary_vertex_indices(F)
    bp = P[b_idx]
    A = np.column_stack([bp[:, 0], bp[:, 1], np.ones(len(bp))])
    sol, _, _, _ = np.linalg.lstsq(A, bp[:, 2], rcond=None)
    return float(sol[0]), float(sol[1]), float(sol[2])


def _split_triangle_volume(area2d: float, h0: float, h1: float, h2: float) -> tuple[float, float, float, float]:
    """Exact (vol_above, vol_below, area_above, area_below) for one triangle with heights (h0, h1, h2)."""
    hs = sorted([h0, h1, h2])
    a, b, c = hs[0], hs[1], hs[2]
    if a >= 0.0:
        return area2d * (a + b + c) / 3.0, 0.0, area2d, 0.0
    if c <= 0.0:
        return 0.0, area2d * (-a - b - c) / 3.0, 0.0, area2d

    if b >= 0.0:
        # 1 negative vertex (a), 2 non-negative (b, c): negative tip fraction = (-a/(b-a)) * (-a/(c-a))
        t1 = -a / (b - a)
        t2 = -a / (c - a)
        a_neg = area2d * t1 * t2
        v_neg = a_neg * (-a) / 3.0
        # Total signed volume = area2d * (a+b+c)/3 = v_pos - v_neg
        v_signed = area2d * (a + b + c) / 3.0
        v_pos = v_signed + v_neg
        return max(0.0, v_pos), max(0.0, v_neg), area2d - a_neg, a_neg
    else:
        # 2 negative vertices (a, b), 1 positive (c): positive tip fraction = (c/(c-a)) * (c/(c-b))
        t1 = c / (c - a)
        t2 = c / (c - b)
        a_pos = area2d * t1 * t2
        v_pos = a_pos * c / 3.0
        v_signed = area2d * (a + b + c) / 3.0
        v_neg = v_pos - v_signed
        return max(0.0, v_pos), max(0.0, v_neg), a_pos, area2d - a_pos


def volume_from_datum(
    P: np.ndarray,
    F: np.ndarray,
    datum: float | None = None,
    use_base_plane: bool = False,
    boundary_pts: np.ndarray | None = None,
) -> dict:
    """Compute exact TIN volume above and below a flat `datum` or perimeter `base_plane`."""
    P = np.asarray(P, float)
    F = np.asarray(F, int)
    if len(F) == 0:
        raise ValueError("TIN has no faces")

    if use_base_plane:
        pa, pb, pc = fit_base_plane(P, F)
        z_ref = pa * P[:, 0] + pb * P[:, 1] + pc
        ref_desc = f"perimeter base plane (z = {pa:.5f}*N + {pb:.5f}*E + {pc:.3f})"
    elif datum is not None:
        z_ref = np.full(len(P), float(datum))
        ref_desc = f"flat datum Z = {datum:.3f} m"
    else:
        raise ValueError("provide either datum or use_base_plane=True")

    h = P[:, 2] - z_ref
    v0, v1, v2 = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    # 2D plan area of each face
    a2 = 0.5 * np.abs((v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0]) - (v2[:, 1] - v0[:, 1]) * (v1[:, 0] - v0[:, 0]))

    keep = a2 > 1e-12
    if boundary_pts is not None and len(boundary_pts) >= 3:
        from matplotlib.path import Path as MplPath
        cent = (v0 + v1 + v2) / 3.0
        poly = np.asarray(boundary_pts, float)[:, [1, 0]]
        keep &= MplPath(poly).contains_points(cent[:, [1, 0]])

    if not keep.any():
        raise ValueError("no valid triangles inside boundary")

    vol_above = 0.0
    vol_below = 0.0
    area_above = 0.0
    area_below = 0.0

    for fi in np.nonzero(keep)[0]:
        i0, i1, i2 = F[fi]
        va, vb, aa, ab = _split_triangle_volume(float(a2[fi]), float(h[i0]), float(h[i1]), float(h[i2]))
        vol_above += va
        vol_below += vb
        area_above += aa
        area_below += ab

    used_v = np.unique(F[keep])
    hv = h[used_v]
    return {
        "reference": ref_desc,
        "datum_m": None if use_base_plane else float(datum),
        "face_count": int(keep.sum()),
        "plan_area_m2": float(area_above + area_below),
        "area_above_m2": float(area_above),
        "area_below_m2": float(area_below),
        "volume_above_m3": float(vol_above),
        "volume_below_m3": float(vol_below),
        "net_volume_m3": float(vol_above - vol_below),
        "max_height_m": float(np.max(hv)),
        "min_height_m": float(np.min(hv)),
        "_keep": keep,
        "_h": h,
    }


def run_vol_datum(
    surface_path: str,
    out_dir: str,
    datum: float | None = None,
    use_base_plane: bool = False,
    boundary_path: str | None = None,
    surface_name: str | None = None,
    name: str | None = None,
    title: str | None = None,
) -> dict:
    """CLI runner for `surfpatch vol-datum` -> 11x17 PDF + JSON."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
    from . import maputil

    P, F = read_ground(surface_path, name=surface_name)
    b_pts = None
    if boundary_path:
        bl = read_lines(boundary_path)
        if not bl:
            raise ValueError(f"no boundary polygon in {boundary_path}")
        b_pts = bl[0].ring()

    res = volume_from_datum(P, F, datum=datum, use_base_plane=use_base_plane, boundary_pts=b_pts)
    stem = name or os.path.splitext(os.path.basename(surface_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, f"{stem}_voldatum.pdf")
    json_path = os.path.join(out_dir, f"{stem}_voldatum.json")

    summary = {k: v for k, v in res.items() if not k.startswith("_")}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    keep = res["_keep"]
    h = res["_h"]
    tri = Triangulation(P[:, 1], P[:, 0], F[keep])
    vmax = max(abs(res["max_height_m"]), abs(res["min_height_m"]), 0.1)

    fig, ax = plt.subplots(figsize=(17, 11))
    fig.subplots_adjust(left=0.06, right=0.92, top=0.86, bottom=0.08)
    tc = ax.tripcolor(tri, h, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="gouraud")
    ax.set_aspect("equal", adjustable="datalim")
    maputil.coord_grid(ax)
    maputil.scale_bar(ax)
    maputil.north_arrow(ax)
    cb = fig.colorbar(tc, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Height Above Reference (m)")

    banner = (
        f"Above: {res['volume_above_m3']:,.2f} m3 ({res['area_above_m2']:,.1f} m2) | "
        f"Below: {res['volume_below_m3']:,.2f} m3 ({res['area_below_m2']:,.1f} m2) | "
        f"Net: {res['net_volume_m3']:+,.2f} m3 | Height {res['min_height_m']:+.3f} to {res['max_height_m']:+.3f} m"
    )
    fig.suptitle(title or f"Datum / Stockpile Volume — {stem}", fontsize=14, fontweight="bold", y=0.96)
    fig.text(0.5, 0.91, banner, ha="center", fontsize=10, color="#333333",
             bbox={"facecolor": "#f1f3f5", "edgecolor": "#ced4da", "pad": 5})
    ax.set_title(f"Reference: {res['reference']}", fontsize=10, color="#444444", pad=6)
    fig.savefig(pdf_path, dpi=150)
    plt.close(fig)

    return {**summary, "pdf": pdf_path, "json": json_path}
