"""TIN boundary extraction and multi-surface combine/composite (TBC / RPS rps-272 equivalents).

Commands (exposed via `python -m surfpatch ...`):
    boundary    Extract exact outer boundary and interior hole polygons of a LandXML TIN -> DXF, LandXML, CSV
    combine     Combine 2+ LandXML TINs (priority overlay, lowest/min, or highest/max) -> LandXML TIN + 11x17 PDF

All coordinates are site metres in (north, east, z) order.
"""
from __future__ import annotations

import os

import numpy as np

from rxlkit.landxml import Surface, write_surfaces
from .compare import Sampler
from .linework import Line, read_ground, write_lines_dxf, write_lines_landxml, write_pnezd
from .tinbuild import clean_tin, composite_tin, tin_from_grid


def extract_tin_boundaries(P: np.ndarray, F: np.ndarray, layer_outer: str = "TIN_BOUNDARY", layer_hole: str = "TIN_HOLE") -> list[Line]:
    """Extract all closed boundary loops (outer perimeter + interior holes) from open TIN edges."""
    P = np.asarray(P, float)
    F = np.asarray(F, int)
    if len(F) == 0:
        return []

    # Directed edges (a -> b); an edge whose reverse (b -> a) does not exist is a boundary edge!
    # First normalize every face to CCW in (E, N) so boundary edges chain consistently.
    v0, v1, v2 = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    signed = (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0]) - (v2[:, 1] - v0[:, 1]) * (v1[:, 0] - v0[:, 0])
    F_ccw = F.copy()
    flip = signed < 0
    F_ccw[flip, 1], F_ccw[flip, 2] = F[flip, 2], F[flip, 1]

    directed = np.vstack([F_ccw[:, [0, 1]], F_ccw[:, [1, 2]], F_ccw[:, [2, 0]]])
    undir = np.sort(directed, axis=1)
    # Count undirected occurrences
    uniq, inv, counts = np.unique(undir, axis=0, return_inverse=True, return_counts=True)
    open_mask = counts[inv] == 1
    b_edges = directed[open_mask]
    if len(b_edges) == 0:
        return []

    nxt_map: dict[int, list[int]] = {}
    for a, b in b_edges:
        nxt_map.setdefault(int(a), []).append(int(b))

    used: set[tuple[int, int]] = set()
    loops: list[tuple[float, np.ndarray]] = []
    for a, b in b_edges:
        a, b = int(a), int(b)
        if (a, b) in used:
            continue
        chain = [a]
        cur_a, cur_b = a, b
        while True:
            used.add((cur_a, cur_b))
            if cur_b == a:
                break
            chain.append(cur_b)
            cands = [nb for nb in nxt_map.get(cur_b, ()) if (cur_b, nb) not in used]
            if not cands:
                break
            cur_a, cur_b = cur_b, cands[0]
        if len(chain) >= 3:
            pts = P[chain]
            e, n = pts[:, 1], pts[:, 0]
            area = 0.5 * float(np.sum(e * np.roll(n, -1) - np.roll(e, -1) * n))
            loops.append((area, pts))

    # Largest positive area loop(s) are outer boundaries; negative-area loops are holes
    loops.sort(key=lambda t: abs(t[0]), reverse=True)
    out: list[Line] = []
    oi = hi = 0
    for area, pts in loops:
        if area >= 0:
            oi += 1
            out.append(Line(name=f"BOUNDARY_{oi}", pts=pts, layer=layer_outer, closed=True, info={"area_m2": abs(area), "is_hole": False}))
        else:
            hi += 1
            out.append(Line(name=f"HOLE_{hi}", pts=pts, layer=layer_hole, closed=True, info={"area_m2": abs(area), "is_hole": True}))
    return out


def run_boundary(surface_path: str, out_dir: str, surface_name: str | None = None, name: str | None = None) -> dict:
    """CLI runner for `surfpatch boundary` -> DXF, LandXML, CSV."""
    P, F = read_ground(surface_path, name=surface_name)
    loops = extract_tin_boundaries(P, F)
    stem = name or os.path.splitext(os.path.basename(surface_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    dxf_path = os.path.join(out_dir, f"{stem}_boundary.dxf")
    xml_path = os.path.join(out_dir, f"{stem}_boundary.xml")
    csv_path = os.path.join(out_dir, f"{stem}_boundary.csv")

    write_lines_dxf(dxf_path, loops)
    write_lines_landxml(xml_path, loops)
    rows = []
    for ln in loops:
        for vi, p in enumerate(ln.ring(), 1):
            rows.append((f"{ln.name}.v{vi}", float(p[0]), float(p[1]), float(p[2]), ln.layer))
    write_pnezd(csv_path, rows)
    outer_n = sum(1 for ln in loops if not ln.info.get("is_hole"))
    hole_n = len(loops) - outer_n
    return {"outer": outer_n, "holes": hole_n, "dxf": dxf_path, "xml": xml_path, "csv": csv_path}


def combine_surfaces(
    surfaces: list[tuple[np.ndarray, np.ndarray]],
    mode: str = "priority",
    grid_step: float = 0.5,
    max_edge: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine 2+ TIN surfaces.

    mode:
      - 'priority': first surface in list is base, each subsequent surface overlays where it exists (exact TIN composite)
      - 'min': lowest elevation across all surfaces on a `grid_step` m grid (e.g. lowest-rock composite)
      - 'max': highest elevation across all surfaces on a `grid_step` m grid (e.g. highest-fill composite)
    """
    if len(surfaces) < 2:
        raise ValueError("combine_surfaces requires at least 2 surfaces")
    m = mode.lower()
    if m == "priority":
        P, F = clean_tin(*surfaces[0])
        for P_over, F_over in surfaces[1:]:
            P_o, F_o = clean_tin(P_over, F_over)
            P, F = composite_tin(P, F, P_o, F_o)
        return P, F

    if m not in ("min", "max"):
        raise ValueError(f"mode must be priority, min, or max; got {mode!r}")

    all_p = np.vstack([s[0] for s in surfaces])
    n_lo, n_hi = float(all_p[:, 0].min()), float(all_p[:, 0].max())
    e_lo, e_hi = float(all_p[:, 1].min()), float(all_p[:, 1].max())
    ns = np.arange(n_lo, n_hi + 0.5 * grid_step, grid_step)
    es = np.arange(e_lo, e_hi + 0.5 * grid_step, grid_step)
    EE, NN = np.meshgrid(es, ns)
    ef, nf = EE.ravel(), NN.ravel()

    Z_out = np.full(len(ef), np.nan, dtype=float)
    for P_s, F_s in surfaces:
        zs = Sampler(P_s, F_s)(ef, nf)
        ok = np.isfinite(zs)
        if not ok.any():
            continue
        cur = Z_out[ok]
        if m == "min":
            Z_out[ok] = np.where(np.isfinite(cur), np.minimum(cur, zs[ok]), zs[ok])
        else:
            Z_out[ok] = np.where(np.isfinite(cur), np.maximum(cur, zs[ok]), zs[ok])

    valid = np.isfinite(Z_out)
    pts = np.column_stack([nf[valid], ef[valid], Z_out[valid]])
    me = max_edge if max_edge is not None else 2.5 * grid_step
    return tin_from_grid(pts, max_edge=me)


def run_combine(
    surface_paths: list[str],
    out_dir: str,
    mode: str = "priority",
    grid_step: float = 0.5,
    max_edge: float | None = None,
    name: str | None = None,
) -> dict:
    """CLI runner for `surfpatch combine` -> LandXML TIN."""
    surfs = [read_ground(p) for p in surface_paths]
    P, F = combine_surfaces(surfs, mode=mode, grid_step=grid_step, max_edge=max_edge)
    stem = name or "combined"
    os.makedirs(out_dir, exist_ok=True)
    xml_path = os.path.join(out_dir, f"{stem}.xml")
    write_surfaces(xml_path, [Surface(stem, P, F)])
    return {"points": int(len(P)), "triangles": int(len(F)), "mode": mode, "xml": xml_path}
