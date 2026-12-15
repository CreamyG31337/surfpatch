"""Build TIN surfaces from survey points, breaklines, depression rings, and overlapping shot clouds.

Points are rxlkit order (north, east, z); faces are 0-based index triples. Plan-only polygons (`boundary`, `band`)
are (east, north).
"""
import numpy as np
import shapely
import triangle
from scipy.spatial import Delaunay

from .compare import inside


def _as_pts(P):
    arr = np.asarray(P, float)
    if arr.size == 0:
        return np.zeros((0, 3), float)
    return arr.reshape(-1, 3)


def _close_ring(R, snap=0.002):
    R = _as_pts(R)
    if len(R) >= 3 and np.hypot(*(R[0, :2] - R[-1, :2])) > snap:
        return np.vstack([R, R[:1]])
    return R


def _steiner_z(q, xy, Z, segs):
    """Linearly interpolate elevation at a Steiner point `q` (e, n) from the breakline segment(s) it lies on."""
    a, b = segs[:, 0], segs[:, 1]
    p0, p1 = xy[a], xy[b]
    d = p1 - p0
    L2 = np.einsum("ij,ij->i", d, d)
    safe = L2 > 0
    u = np.zeros(len(segs), float)
    u[safe] = np.clip(np.einsum("ij,ij->i", q - p0[safe], d[safe]) / L2[safe], 0.0, 1.0)
    proj = p0 + u[:, None] * d
    dist = np.hypot(*(q - proj).T)
    hit = dist <= dist.min() + 1e-6
    z_seg = (1.0 - u[hit]) * Z[a[hit]] + u[hit] * Z[b[hit]]
    return float(np.mean(z_seg))


def tin_from_points(P, breaklines=(), boundary=None, snap=0.002, allow_steiner=False):
    """Constrained Delaunay TIN of `P` (n, e, z) with `breaklines` (each (k, 3) n/e/z) as segments.

    A breakline is closed automatically when its last vertex meets its first within `snap`. Breakline vertices
    within `snap` (plan) of an existing point are reused; others are appended. Faces whose centroid lies outside
    `boundary` ((k, 2) east/north) are dropped. Raises ValueError if crossing breaklines force Steiner points,
    unless `allow_steiner=True` (Steiner elevation is linearly interpolated along the breakline).
    """
    pts = [p.copy() for p in _as_pts(P)]
    segs = []
    for bl in breaklines:
        R = _as_pts(bl)
        if len(R) < 2:
            continue
        idx = []
        for r in R:
            if pts:
                arr = np.asarray(pts, float)
                d = np.hypot(arr[:, 0] - r[0], arr[:, 1] - r[1])
                k = int(np.argmin(d))
                if d[k] <= snap:
                    idx.append(k)
                    continue
            idx.append(len(pts))
            pts.append(r.copy())
        for i, j in zip(idx, idx[1:]):
            if i != j:
                segs.append((i, j))

    if len(pts) < 3:
        raise ValueError(f"need at least 3 points to build a TIN (got {len(pts)})")
    V = np.asarray(pts, float)
    en = V[:, [1, 0]]
    off = en.mean(axis=0)
    xy = (en - off).copy()

    # Deduplicate undirected segments while preserving order
    uniq_segs, seen = [], set()
    for i, j in segs:
        key = (i, j) if i < j else (j, i)
        if key not in seen:
            seen.add(key)
            uniq_segs.append((i, j))

    args = {"vertices": xy}
    if uniq_segs:
        seg_arr = np.asarray(uniq_segs, int)
        args["segments"] = seg_arr
        t = triangle.triangulate(args, "pcQ")
    else:
        seg_arr = np.zeros((0, 2), int)
        t = triangle.triangulate(args, "cQ")

    tv = np.asarray(t["vertices"], float)
    n_steiner = len(tv) - len(V)
    if n_steiner > 0:
        if not allow_steiner:
            raise ValueError(f"breaklines cross ({n_steiner} Steiner point(s) added)")
        extra = []
        for q in tv[len(V):]:
            z = _steiner_z(q, xy, V[:, 2], seg_arr)
            extra.append([q[1] + off[1], q[0] + off[0], z])
        V = np.vstack([V, np.asarray(extra, float)])

    F = np.asarray(t.get("triangles", np.zeros((0, 3), int)), int).reshape(-1, 3)
    if boundary is not None and len(F):
        cen_en = V[F, :2].mean(axis=1)[:, [1, 0]]
        F = F[inside(boundary, cen_en[:, 0], cen_en[:, 1])]
    return V, F


def tin_from_grid(P, max_edge=2.6):
    """TIN of gridded points `P` (n, e, z), e.g. a 0.5 m bathymetry .xyz: plain Delaunay, faces with any edge
    longer than `max_edge` dropped so gaps in the grid stay holes (2.6 m on a 0.5 m grid reproduces TBC's
    surface from the same file). Returns (P, F)."""
    P = _as_pts(P)
    # centred (UTM-size coordinates lose precision). A grid is full of co-circular points, so the diagonal
    # Delaunay picks depends on the last bits of the centred coordinates (the mean of UTM-size values depends on
    # memory layout): keep this exact form (C-ordered E N Z rows, mean of the first two columns) so results
    # don't shift by a few 0.1 m3 between versions.
    a = np.ascontiguousarray(P[:, [1, 0, 2]])
    F = Delaunay(a[:, :2] - a[:, :2].mean(axis=0)).simplices
    e = np.linalg.norm(P[F[:, [1, 2, 0]], :2] - P[F, :2], axis=2)
    return P, F[(e <= max_edge).all(axis=1)]


def depression(P_bottom, rings, rim, P_top=None, snap=0.002):
    """TBC-style depression surfaces: `(bottom (P, F), top_or_lid (P, F))`.

    `bottom` is the constrained Delaunay TIN of `P_bottom` with every ring in `rings` as a closed breakline,
    clipped to `rim`. When `P_top` is None, the upper surface is a lid TIN built from `rim` vertices only
    (TBC Stockpile Volume Analysis). When `P_top` is given, `rim` is merged into `P_top` so the top TIN closes
    cleanly out to the rim boundary.
    """
    rim = _as_pts(rim)
    closed = [_close_ring(r, snap=snap) for r in rings]
    Pb, Fb = tin_from_points(P_bottom, breaklines=closed, boundary=rim[:, [1, 0]], snap=snap)
    top_pts = rim if P_top is None else np.vstack([_as_pts(P_top), rim])
    _, idx = np.unique(np.round(top_pts[:, :2], 3), axis=0, return_index=True)
    Pt = top_pts[idx]
    Ft = Delaunay(Pt[:, [1, 0]]).simplices
    return (Pb, Fb), (Pt, Ft)


def station_band(alignment, s0, s1, half_width=5.0, n=40):
    """Polygon (east, north) of the corridor band from station `s0` to `s1`, +/- `half_width` off the CL."""
    left = [alignment.point(s, -half_width) for s in np.linspace(s0, s1, n)]
    right = [alignment.point(s, half_width) for s in np.linspace(s1, s0, n)]
    return np.array([(e, n_) for n_, e in left + right], float)


def overlap_boundary(tins, band=None):
    """Plan polygon (east, north) where every TIN's convex hull overlaps, optionally clipped to `band`."""
    poly = None
    if band is not None:
        poly = band if isinstance(band, shapely.Geometry) else shapely.Polygon(np.asarray(band, float))
    for tin in tins:
        P = tin[0] if isinstance(tin, tuple) else tin
        hull = shapely.MultiPoint(_as_pts(P)[:, [1, 0]]).convex_hull
        poly = hull if poly is None else poly.intersection(hull)
    if poly is None or poly.is_empty:
        raise ValueError("surfaces do not overlap")
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    elif poly.geom_type == "GeometryCollection":
        polys = [g for g in poly.geoms if g.geom_type == "Polygon"]
        if not polys:
            raise ValueError("surfaces overlap has no area")
        poly = max(polys, key=lambda g: g.area)
    if poly.geom_type != "Polygon" or poly.area <= 0:
        raise ValueError("surfaces overlap has no area")
    return np.array(poly.exterior.coords, float)[:-1]


# ---------------------------------------------------------------- multi-lift & TIN edge/pad helpers

def weld(P, tol=0.02, keep="highest"):
    """Merge shots closer than `tol` m in plan, keeping the 'highest' (upper lift) or 'lowest' (pre-dig ground)."""
    P = _as_pts(P)
    if len(P) == 0:
        return P
    order = np.argsort(-P[:, 2]) if keep == "highest" else np.argsort(P[:, 2])
    out, used = [], np.zeros(len(P), bool)
    for i in order:
        if not used[i]:
            used[np.hypot(P[:, 0] - P[i, 0], P[:, 1] - P[i, 1]) < tol] = True
            out.append(P[i])
    return np.asarray(out, float)


def drop_unused(P, F):
    """Drop vertices not referenced by any face in `F` and remap face indices to 0..k-1."""
    P = _as_pts(P)
    F = np.asarray(F, int).reshape(-1, 3)
    if len(F) == 0:
        return np.zeros((0, 3), float), F
    used = np.unique(F)
    remap = -np.ones(len(P), int)
    remap[used] = np.arange(len(used))
    return P[used], remap[F]


def clean_tin(P, F, min_area=1e-5):
    """Drop degenerate faces (|plan area| <= min_area), orient every triangle CCW in plan, and drop unused vertices."""
    from rxlkit.tin import plan_areas
    P = _as_pts(P)
    F = np.asarray(F, int).reshape(-1, 3).copy()
    if len(F) == 0:
        return np.zeros((0, 3), float), F
    areas = plan_areas(P, F)
    F = F[np.abs(areas) > min_area]
    if len(F) == 0:
        return np.zeros((0, 3), float), F
    areas = plan_areas(P, F)
    neg = areas < 0
    if np.any(neg):
        F[neg] = F[neg][:, [0, 2, 1]]
    return drop_unused(P, F)


def tin_max_edge(P, max_edge, weld_tol=0.02, keep="highest"):
    """Weld shots within `weld_tol`, build Delaunay TIN, drop faces with any edge > `max_edge`, and clean."""
    Q = weld(P, tol=weld_tol, keep=keep) if weld_tol and weld_tol > 0 else _as_pts(P)
    Q, F = tin_from_points(Q, allow_steiner=False)
    T = Q[F][:, :, [1, 0]]
    L = np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2), axis=1)
    return clean_tin(Q, F[L <= max_edge])


def tin_footprint(P, F):
    """Shapely plan polygon (east, north) formed by the union of all triangles in `(P, F)`."""
    from shapely.ops import unary_union
    P = _as_pts(P)
    F = np.asarray(F, int).reshape(-1, 3)
    if len(F) == 0:
        return shapely.Polygon()
    T = P[F][:, :, [1, 0]]
    return unary_union(shapely.polygons(np.concatenate([T, T[:, :1]], axis=1)))


def keyhole_ring(poly, min_part_area=0.05):
    """Convert a Shapely Polygon (possibly with interior holes, e.g. a lift minus a pad) into a single closed
    CCW (east, north) ring by cutting zero-width keyholes to each interior hole. For a MultiPolygon, uses the
    largest polygon above `min_part_area`."""
    if poly.geom_type != "Polygon":
        parts = [g for g in getattr(poly, "geoms", []) if g.geom_type == "Polygon" and g.area > min_part_area]
        if not parts:
            parts = [g for g in getattr(poly, "geoms", []) if g.geom_type == "Polygon" and g.area > 0]
        if not parts:
            raise ValueError("geometry has no polygon area")
        poly = max(parts, key=lambda g: g.area)
    poly = shapely.geometry.polygon.orient(poly, 1.0)
    ring = list(poly.exterior.coords)[:-1]
    for h in poly.interiors:
        hole = list(h.coords)[:-1]
        E, H = np.asarray(ring, float), np.asarray(hole, float)
        d = np.hypot(E[:, None, 0] - H[None, :, 0], E[:, None, 1] - H[None, :, 1])
        i, j = np.unravel_index(np.argmin(d), d.shape)
        ring = ring[:i + 1] + hole[j:] + hole[:j + 1] + ring[i:]
    return np.asarray(ring, float)


def _plane_pieces(T, geom):
    """Rings of `geom` (inside parent triangle T, (3, n/e/z)) with z on T's plane, as (k, 3) n/e/z (closed)."""
    abc = np.linalg.solve(np.c_[T[:, [1, 0]], np.ones(3)], T[:, 2])
    out = []
    for g in getattr(geom, "geoms", [geom]):
        if g.geom_type != "Polygon" or g.area < 1e-8:
            continue
        for r in [g.exterior, *g.interiors]:
            xy = np.asarray(r.coords, float)
            out.append(np.c_[xy[:, 1], xy[:, 0], xy @ abc[:2] + abc[2]])
    return out


def clip_tin(P, F, poly):
    """Clip TIN `(P, F)` exactly to plan polygon `poly` (Shapely Polygon or (k, 2) east/north), preserving planes."""
    if not isinstance(poly, shapely.Geometry):
        poly = shapely.Polygon(np.asarray(poly, float))
    pts, segs = [], []
    for f in np.asarray(F, int).reshape(-1, 3):
        T = P[f]
        g = shapely.Polygon(T[:, [1, 0]]).intersection(poly)
        for P3 in _plane_pieces(T, g):
            pts.append(P3[:-1])
            segs.extend(P3[k:k + 2] for k in range(len(P3) - 1))
    if not pts:
        return np.zeros((0, 3), float), np.zeros((0, 3), int)
    Q = np.vstack(pts)
    Q[:, :2] = np.round(Q[:, :2], 4)
    _, first = np.unique(Q[:, :2], axis=0, return_index=True)
    Q = Q[np.sort(first)]
    segs = [np.c_[np.round(s[:, :2], 4), s[:, 2]] for s in segs]
    segs = [s for s in segs if np.hypot(*(s[1, :2] - s[0, :2])) > 1e-4]
    Q, G = tin_from_points(Q, breaklines=segs, allow_steiner=True)
    c = Q[G][:, :, [1, 0]].mean(axis=1)
    return clean_tin(Q, G[shapely.contains_xy(poly.buffer(1e-6), c[:, 0], c[:, 1])])


def composite_tin(inner, outer, gap=0.005, inner_clip=None):
    """Build one TIN equal to `inner` (P, F) where it exists and `outer` elsewhere, reproducing both planes exactly.

    Outer triangles are clipped `gap` m outside the inner footprint (or `inner_clip`); every inner edge and every
    clipped-piece edge is held as a breakline, so the `gap` strip forms a clean near-vertical transition face."""
    Pi, Fi = inner
    Po, Fo = outer
    if inner_clip is not None:
        Pi, Fi = clip_tin(Pi, Fi, inner_clip)
    foot = tin_footprint(Pi, Fi)
    clip = foot.buffer(gap, join_style="mitre")
    shapely.prepare(clip)
    segs = [Pi[[a, b]] for f in Fi for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))]
    pts = [Pi]
    for f in Fo:
        T = Po[f]
        tri = shapely.Polygon(T[:, [1, 0]])
        rest = tri if not clip.intersects(tri) else tri.difference(clip)
        if rest.is_empty or rest.area < 1e-8:
            continue
        for P3 in _plane_pieces(T, rest):
            pts.append(P3[:-1])
            segs.extend(P3[k:k + 2] for k in range(len(P3) - 1))
    P = np.vstack(pts)
    P[:, :2] = np.round(P[:, :2], 4)
    _, first = np.unique(P[:, :2], axis=0, return_index=True)
    P = P[np.sort(first)]
    segs = [np.c_[np.round(s[:, :2], 4), s[:, 2]] for s in segs]
    segs = [s for s in segs if np.hypot(*(s[1, :2] - s[0, :2])) > 1e-4]
    P, F = tin_from_points(P, breaklines=segs, allow_steiner=True)
    keep_area = tin_footprint(Po, Fo).union(foot.buffer(gap * 2, join_style="mitre"))
    c = P[F][:, :, [1, 0]].mean(axis=1)
    return clean_tin(P, F[shapely.contains_xy(keep_area, c[:, 0], c[:, 1])])


def stack_lifts(z_base, z_lifts, min_thickness=0.0, z_bottoms=None):
    """Stack sequential lift elevation profiles over `z_base` into non-overlapping `(z_low, z_high)` bands.

    `z_base`: 1D array of base elevations (NaN where outside base).
    `z_lifts`: sequence of 1D arrays (same length, NaN where that lift does not cover).
    `z_bottoms`: optional sequence (one per lift, None = sits on the running top) of the surface each lift was
    placed on. Where that bottom is below the running top (a trench dug before the pour), every earlier band is
    cut down to it first, so material placed in an excavation shows instead of hiding under the earlier lifts.
    Returns a list of `(z_low, z_high)` arrays (NaN where the lift has no positive fill above the running top).
    """
    top = np.asarray(z_base, float).copy()
    bands = []
    for k, zl in enumerate(z_lifts):
        z = np.asarray(zl, float)
        zb = None if z_bottoms is None or z_bottoms[k] is None else np.asarray(z_bottoms[k], float)
        if zb is not None:
            dug = np.isfinite(z) & np.isfinite(zb) & np.isfinite(top) & (zb < top - 1e-9)
            for j, (lo, hi) in enumerate(bands):
                hi2 = np.where(dug, np.minimum(hi, zb), hi)
                gone = dug & ~(hi2 > lo)
                bands[j] = (np.where(gone, np.nan, lo), np.where(gone, np.nan, hi2))
            top = np.where(dug, zb, top)
        valid = np.isfinite(top) & np.isfinite(z) & (z > top + min_thickness)
        lo = np.where(valid, top, np.nan)
        hi = np.where(valid, z, np.nan)
        top = np.where(valid, z, top)
        bands.append((lo, hi))
    return bands
