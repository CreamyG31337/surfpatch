"""Surface & breakline drafting helpers (TBC / RPS equivalents in pure Python).

Commands (all exposed via `python -m surfpatch ...`):
    contours        Extract major/minor contour polylines from a LandXML TIN -> DXF, LandXML, 11x17 PDF
    surf-intersect  Exact 3D intersection (daylight) polyline between two TIN surfaces -> DXF, LandXML, CSV
    offset-slope    3D parallel offset of open/closed linework by (H, dZ) or (H, slope H:V or %) -> DXF, LandXML, CSV
    surf-to-grid    Sample a TIN on a regular N/E grid or alignment station/offset grid -> PNEZD CSV + DXF points

All coordinates are site metres in (north, east, z) order (matching rxlkit and surfpatch.linework).
"""
from __future__ import annotations

import csv
import math
import os
import re

import numpy as np

from .compare import Sampler
from .linework import Line, read_ground, read_lines, write_lines_dxf, write_lines_landxml, write_pnezd


# ---------------------------------------------------------------- polyline stitching


def _stitch_segments(segs: list[tuple[np.ndarray, np.ndarray]], decimals: int = 4) -> list[tuple[np.ndarray, bool]]:
    """Stitch unordered 3D segments [(p0, p1), ...] into continuous polylines [(pts, closed), ...]."""
    if not segs:
        return []

    def key(p):
        return (round(float(p[0]), decimals), round(float(p[1]), decimals), round(float(p[2]), decimals))

    adj: dict[tuple, list[int]] = {}
    pts_a = []
    pts_b = []
    for idx, (a, b) in enumerate(segs):
        ka, kb = key(a), key(b)
        if ka == kb:
            continue
        pts_a.append(np.asarray(a, float))
        pts_b.append(np.asarray(b, float))
        i = len(pts_a) - 1
        adj.setdefault(ka, []).append(i)
        adj.setdefault(kb, []).append(i)

    n_seg = len(pts_a)
    used = [False] * n_seg
    chains: list[tuple[np.ndarray, bool]] = []

    def _next_seg(cur_key):
        for si in adj.get(cur_key, ()):
            if not used[si]:
                return si
        return None

    # First trace open chains starting from degree-1 endpoints
    open_starts = [k for k, v in adj.items() if len(v) == 1]
    for start_key in open_starts:
        si = _next_seg(start_key)
        if si is None:
            continue
        used[si] = True
        a, b = pts_a[si], pts_b[si]
        chain = [a, b] if key(a) == start_key else [b, a]
        while True:
            ck = key(chain[-1])
            nxt = _next_seg(ck)
            if nxt is None:
                break
            used[nxt] = True
            na, nb = pts_a[nxt], pts_b[nxt]
            chain.append(nb if key(na) == ck else na)
        closed = len(chain) >= 3 and key(chain[0]) == key(chain[-1])
        if closed:
            chain = chain[:-1]
        chains.append((np.asarray(chain, float), closed))

    # Then trace remaining closed loops / junction chains
    for i in range(n_seg):
        if used[i]:
            continue
        used[i] = True
        chain = [pts_a[i], pts_b[i]]
        # Extend forward
        while True:
            ck = key(chain[-1])
            nxt = _next_seg(ck)
            if nxt is None:
                break
            used[nxt] = True
            na, nb = pts_a[nxt], pts_b[nxt]
            chain.append(nb if key(na) == ck else na)
        # Extend backward if not closed
        if key(chain[0]) != key(chain[-1]):
            chain.reverse()
            while True:
                ck = key(chain[-1])
                nxt = _next_seg(ck)
                if nxt is None:
                    break
                used[nxt] = True
                na, nb = pts_a[nxt], pts_b[nxt]
                chain.append(nb if key(na) == ck else na)
        closed = len(chain) >= 3 and key(chain[0]) == key(chain[-1])
        if closed:
            chain = chain[:-1]
        chains.append((np.asarray(chain, float), closed))

    return chains


# ---------------------------------------------------------------- 1. contours


def extract_contours(
    P: np.ndarray,
    F: np.ndarray,
    interval: float,
    major_every: int = 5,
    min_len: float = 0.5,
    z_min: float | None = None,
    z_max: float | None = None,
    layer_minor: str = "CONTOUR_MINOR",
    layer_major: str = "CONTOUR_MAJOR",
) -> list[Line]:
    """Extract exact marching-triangles contour polylines from a TIN (P, F).

    Returns a list of `Line` objects sorted by elevation, with `info={'elevation': z0, 'major': bool}`.
    """
    if interval <= 0:
        raise ValueError(f"contour interval must be > 0, got {interval}")
    P = np.asarray(P, float)
    F = np.asarray(F, int)
    if len(F) == 0:
        return []

    z = P[:, 2]
    lo = float(np.nanmin(z)) if z_min is None else float(z_min)
    hi = float(np.nanmax(z)) if z_max is None else float(z_max)

    k0 = math.ceil(lo / interval - 1e-9)
    k1 = math.floor(hi / interval + 1e-9)
    if k1 < k0:
        return []

    tri_z = z[F]  # (m, 3)
    tri_lo = tri_z.min(axis=1)
    tri_hi = tri_z.max(axis=1)

    lines: list[Line] = []
    for k in range(k0, k1 + 1):
        z0 = round(k * interval, 6)
        is_major = (major_every > 0) and (k % major_every == 0)
        layer = layer_major if is_major else layer_minor

        mask = (tri_lo <= z0) & (tri_hi >= z0) & (tri_hi > tri_lo)
        if not mask.any():
            continue

        segs: list[tuple[np.ndarray, np.ndarray]] = []
        for fi in np.nonzero(mask)[0]:
            idx = F[fi]
            pts = P[idx]
            dz = pts[:, 2] - z0
            # Perturb vertices lying exactly on the contour plane to avoid degeneracies
            dz = np.where(np.abs(dz) < 1e-11, 1e-9, dz)
            hits = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                if (dz[a] < 0) != (dz[b] < 0):
                    t = -dz[a] / (dz[b] - dz[a])
                    p = pts[a] + t * (pts[b] - pts[a])
                    p[2] = z0
                    hits.append(p)
            if len(hits) == 2:
                segs.append((hits[0], hits[1]))

        chains = _stitch_segments(segs, decimals=4)
        for ci, (pts, closed) in enumerate(chains, 1):
            ln = Line(
                name=f"C_{z0:g}_{ci}",
                pts=pts,
                layer=layer,
                closed=closed,
                info={"elevation": z0, "major": is_major},
            )
            if ln.length2d() >= min_len:
                lines.append(ln)

    return lines


def contours_pdf(
    pdf_path: str,
    lines: list[Line],
    P: np.ndarray | None = None,
    title: str = "Contour Plan",
    subtitle: str = "",
) -> str:
    """Write an 11x17 landscape contour plan PDF with major/minor styling and elevation labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import maputil

    fig, ax = plt.subplots(figsize=(17, 11))
    fig.subplots_adjust(left=0.06, right=0.96, top=0.90, bottom=0.08)

    for ln in lines:
        ring = ln.ring()
        is_maj = bool(ln.info.get("major", False))
        ax.plot(
            ring[:, 1],
            ring[:, 0],
            color="#5c3a1e" if is_maj else "#b08b65",
            linewidth=1.3 if is_maj else 0.65,
            zorder=3 if is_maj else 2,
        )
        if is_maj and ln.length2d() > 1.0:
            mid = len(ring) // 2
            z0 = ln.info.get("elevation", float(ring[mid, 2]))
            ax.text(
                ring[mid, 1],
                ring[mid, 0],
                f"{z0:g}",
                fontsize=7.5,
                color="#3d2410",
                ha="center",
                va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.8},
                zorder=5,
            )

    if P is not None and len(P) > 0:
        e_lo, e_hi = float(P[:, 1].min()), float(P[:, 1].max())
        n_lo, n_hi = float(P[:, 0].min()), float(P[:, 0].max())
        pad = max(e_hi - e_lo, n_hi - n_lo, 1.0) * 0.04
        ax.set_xlim(e_lo - pad, e_hi + pad)
        ax.set_ylim(n_lo - pad, n_hi + pad)

    ax.set_aspect("equal", adjustable="datalim")
    maputil.coord_grid(ax)
    maputil.scale_bar(ax)
    maputil.north_arrow(ax)

    maj_n = sum(1 for ln in lines if ln.info.get("major"))
    min_n = len(lines) - maj_n
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.96)
    sub = subtitle or f"{len(lines)} contours ({maj_n} major, {min_n} minor)"
    ax.set_title(sub, fontsize=10, color="#444444", pad=8)

    os.makedirs(os.path.dirname(os.path.abspath(pdf_path)), exist_ok=True)
    fig.savefig(pdf_path, dpi=150)
    plt.close(fig)
    return pdf_path


def run_contours(
    surface_path: str,
    interval: float,
    out_dir: str,
    name: str | None = None,
    surface_name: str | None = None,
    major_every: int = 5,
    min_len: float = 0.5,
    title: str | None = None,
) -> dict:
    """CLI runner for `surfpatch contours`."""
    P, F = read_ground(surface_path, name=surface_name)
    lines = extract_contours(P, F, interval=interval, major_every=major_every, min_len=min_len)
    stem = name or os.path.splitext(os.path.basename(surface_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    dxf_path = os.path.join(out_dir, f"{stem}_contours.dxf")
    xml_path = os.path.join(out_dir, f"{stem}_contours.xml")
    pdf_path = os.path.join(out_dir, f"{stem}_contours.pdf")

    write_lines_dxf(dxf_path, lines)
    write_lines_landxml(xml_path, lines)
    contours_pdf(
        pdf_path,
        lines,
        P=P,
        title=title or f"Contours — {stem}",
        subtitle=f"Interval {interval:g} m (major every {major_every}) | {len(lines)} lines",
    )
    return {"count": len(lines), "dxf": dxf_path, "xml": xml_path, "pdf": pdf_path}


# ---------------------------------------------------------------- 2. surface intersection


def _tri_plane_clip(tri: np.ndarray, plane_n: np.ndarray, plane_d: float):
    """Intersect triangle edges with plane (plane_n . x + plane_d = 0). Returns list of 2 hit points or None."""
    sd = tri @ plane_n + plane_d
    if (sd > 1e-10).all() or (sd < -1e-10).all():
        return None
    hits = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        sa, sb = sd[a], sd[b]
        if abs(sa) <= 1e-10 and abs(sb) <= 1e-10:
            hits.append(tri[a])
            hits.append(tri[b])
        elif abs(sa) <= 1e-10:
            hits.append(tri[a])
        elif (sa < 0) != (sb < 0):
            t = -sa / (sb - sa)
            hits.append(tri[a] + t * (tri[b] - tri[a]))
    if len(hits) < 2:
        return None
    # Deduplicate near-identical hits (e.g. plane passes right through a vertex)
    uniq = [hits[0]]
    for h in hits[1:]:
        if all(np.linalg.norm(h - u) > 1e-9 for u in uniq):
            uniq.append(h)
    if len(uniq) < 2:
        return None
    return uniq[0], uniq[-1]


def _tri_tri_segment(t1: np.ndarray, t2: np.ndarray):
    """Exact 3D intersection segment between two non-coplanar triangles, or None."""
    n1 = np.cross(t1[1] - t1[0], t1[2] - t1[0])
    n2 = np.cross(t2[1] - t2[0], t2[2] - t2[0])
    l1 = np.linalg.norm(n1)
    l2 = np.linalg.norm(n2)
    if l1 < 1e-12 or l2 < 1e-12:
        return None
    n1 /= l1
    n2 /= l2
    d1 = -float(np.dot(n1, t1[0]))
    d2 = -float(np.dot(n2, t2[0]))

    line_dir = np.cross(n1, n2)
    ld_len = np.linalg.norm(line_dir)
    if ld_len < 1e-9:
        return None  # parallel / coplanar
    line_dir /= ld_len

    c1 = _tri_plane_clip(t1, n2, d2)
    if c1 is None:
        return None
    c2 = _tri_plane_clip(t2, n1, d1)
    if c2 is None:
        return None

    # Project both segments onto the intersection line
    origin = c1[0]
    ta0, ta1 = 0.0, float(np.dot(c1[1] - origin, line_dir))
    if ta0 > ta1:
        ta0, ta1 = ta1, ta0
    tb0 = float(np.dot(c2[0] - origin, line_dir))
    tb1 = float(np.dot(c2[1] - origin, line_dir))
    if tb0 > tb1:
        tb0, tb1 = tb1, tb0

    lo = max(ta0, tb0)
    hi = min(ta1, tb1)
    if hi - lo <= 1e-7:
        return None
    return origin + lo * line_dir, origin + hi * line_dir


def surface_intersection(
    P1: np.ndarray,
    F1: np.ndarray,
    P2: np.ndarray,
    F2: np.ndarray,
    min_len: float = 0.2,
    layer: str = "SURF_INTERSECT",
) -> list[Line]:
    """Compute exact 3D intersection (daylight) polylines where two TIN surfaces cross."""
    P1, F1 = np.asarray(P1, float), np.asarray(F1, int)
    P2, F2 = np.asarray(P2, float), np.asarray(F2, int)
    if len(F1) == 0 or len(F2) == 0:
        return []

    T1 = P1[F1]  # (m1, 3, 3)
    T2 = P2[F2]  # (m2, 3, 3)
    lo1, hi1 = T1.min(axis=1), T1.max(axis=1)
    lo2, hi2 = T2.min(axis=1), T2.max(axis=1)

    # Global bbox overlap check
    g_lo = np.maximum(lo1.min(axis=0), lo2.min(axis=0))
    g_hi = np.minimum(hi1.max(axis=0), hi2.max(axis=0))
    if (g_lo > g_hi + 1e-6).any():
        return []

    keep1 = np.all((hi1 >= g_lo - 1e-6) & (lo1 <= g_hi + 1e-6), axis=1)
    keep2 = np.all((hi2 >= g_lo - 1e-6) & (lo2 <= g_hi + 1e-6), axis=1)
    T1_f, lo1_f, hi1_f = T1[keep1], lo1[keep1], hi1[keep1]
    T2_f, lo2_f, hi2_f = T2[keep2], lo2[keep2], hi2[keep2]

    segs: list[tuple[np.ndarray, np.ndarray]] = []
    eps = 1e-6
    for i in range(len(T1_f)):
        cand = np.nonzero(
            (hi2_f[:, 0] >= lo1_f[i, 0] - eps) & (lo2_f[:, 0] <= hi1_f[i, 0] + eps) &
            (hi2_f[:, 1] >= lo1_f[i, 1] - eps) & (lo2_f[:, 1] <= hi1_f[i, 1] + eps) &
            (hi2_f[:, 2] >= lo1_f[i, 2] - eps) & (lo2_f[:, 2] <= hi1_f[i, 2] + eps)
        )[0]
        if len(cand) == 0:
            continue
        t1 = T1_f[i]
        for j in cand:
            seg = _tri_tri_segment(t1, T2_f[j])
            if seg is not None:
                segs.append(seg)

    chains = _stitch_segments(segs, decimals=3)
    out: list[Line] = []
    for idx, (pts, closed) in enumerate(chains, 1):
        ln = Line(name=f"INT_{idx}", pts=pts, layer=layer, closed=closed)
        if ln.length2d() >= min_len:
            out.append(ln)
    out.sort(key=lambda ln: ln.length2d(), reverse=True)
    for idx, ln in enumerate(out, 1):
        ln.name = f"INT_{idx}"
    return out


def run_surf_intersect(
    surf_a: str,
    surf_b: str,
    out_dir: str,
    name: str | None = None,
    name_a: str | None = None,
    name_b: str | None = None,
    min_len: float = 0.2,
) -> dict:
    """CLI runner for `surfpatch surf-intersect`."""
    P1, F1 = read_ground(surf_a, name=name_a)
    P2, F2 = read_ground(surf_b, name=name_b)
    lines = surface_intersection(P1, F1, P2, F2, min_len=min_len)
    stem = name or f"{os.path.splitext(os.path.basename(surf_a))[0]}_x_{os.path.splitext(os.path.basename(surf_b))[0]}"
    os.makedirs(out_dir, exist_ok=True)
    dxf_path = os.path.join(out_dir, f"{stem}_intersect.dxf")
    xml_path = os.path.join(out_dir, f"{stem}_intersect.xml")
    csv_path = os.path.join(out_dir, f"{stem}_intersect.csv")

    write_lines_dxf(dxf_path, lines)
    write_lines_landxml(xml_path, lines)
    pts_rows = []
    for ln in lines:
        for vi, p in enumerate(ln.ring(), 1):
            pts_rows.append((f"{ln.name}.v{vi}", float(p[0]), float(p[1]), float(p[2]), ln.layer))
    write_pnezd(csv_path, pts_rows)
    total_len = sum(ln.length2d() for ln in lines)
    return {"count": len(lines), "total_length_m": round(total_len, 3), "dxf": dxf_path, "xml": xml_path, "csv": csv_path}


# ---------------------------------------------------------------- 3. 3D offset / slope


def _parse_slope_dz(dist: float, slope: str | float, direction: str = "up") -> float:
    """Convert horizontal offset `dist` and slope ('2:1', '1.5H:1V', '50%', '-2%', float H:V) to signed dZ."""
    sgn = 1.0 if direction.lower() == "up" else -1.0
    if isinstance(slope, (int, float)):
        hv = float(slope)
        if hv == 0:
            raise ValueError("slope H:V cannot be 0")
        return sgn * dist / abs(hv) if hv > 0 else -dist / abs(hv)

    t = str(slope).strip().upper().replace(" ", "")
    if t.endswith("%"):
        pct = float(t[:-1])
        if t.startswith(("+", "-")):
            return dist * (pct / 100.0)
        return sgn * dist * (abs(pct) / 100.0)
    m = re.match(r"^([+-]?[\d.]+)H?:([\d.]+)V?$", t)
    if m:
        h, v = float(m.group(1)), float(m.group(2))
        if h == 0:
            raise ValueError(f"invalid slope {slope!r}")
        if t.startswith("-"):
            return -dist * (v / abs(h))
        if t.startswith("+"):
            return dist * (v / abs(h))
        return sgn * dist * (v / abs(h))
    hv = float(t)
    if hv == 0:
        raise ValueError(f"invalid slope {slope!r}")
    if t.startswith("-"):
        return -dist / abs(hv)
    return sgn * dist / abs(hv)


def _signed_area_en(pts: np.ndarray) -> float:
    """Signed plan area in (E, N) coordinates: + = CCW, - = CW."""
    e, n = pts[:, 1], pts[:, 0]
    return 0.5 * float(np.sum(e * np.roll(n, -1) - np.roll(e, -1) * n))


def offset_slope_line(
    line: Line,
    dist: float,
    side: str = "right",
    dz: float | None = None,
    slope: str | float | None = None,
    direction: str = "up",
    miter_limit: float = 4.0,
    layer: str | None = None,
    name: str | None = None,
) -> Line:
    """3D parallel offset of an open or closed `Line` by horizontal `dist` and `dz` or `slope`.

    `side`: 'right' / 'left' (relative to line direction), or 'out' / 'in' for closed loops.
    Corners are cleanly mitered with bevel capping at `miter_limit * dist`.
    """
    if dist < 0:
        raise ValueError(f"offset distance must be >= 0, got {dist}")
    pts = np.asarray(line.pts, float)
    if len(pts) < 2:
        raise ValueError(f"line {line.name!r} has fewer than 2 vertices")

    if dz is not None:
        v_shift = float(dz)
    elif slope is not None:
        v_shift = _parse_slope_dz(dist, slope, direction=direction)
    else:
        v_shift = 0.0

    # Resolve side -> +1 for right of segment (e, n) direction, -1 for left
    s = side.lower()
    if s in ("out", "in"):
        if not line.closed:
            raise ValueError(f"side={side!r} requires a closed line")
        area = _signed_area_en(pts)
        # For CCW (area > 0), outward is right (+1); for CW (area < 0), outward is left (-1)
        out_sign = 1.0 if area >= 0 else -1.0
        side_sign = out_sign if s == "out" else -out_sign
    elif s == "right":
        side_sign = 1.0
    elif s == "left":
        side_sign = -1.0
    else:
        raise ValueError(f"side must be left, right, out, or in; got {side!r}")

    # Work in (E, N) plan coordinates so right-hand normal of (de, dn) is (dn, -de)
    en = pts[:, [1, 0]]
    z = pts[:, 2]
    n_pts = len(pts)
    closed = bool(line.closed)
    n_seg = n_pts if closed else n_pts - 1

    # Compute unit right-hand offset normals per segment
    seg_a = []
    seg_b = []
    seg_u = []
    seg_n = []
    for i in range(n_seg):
        j = (i + 1) % n_pts
        d = en[j] - en[i]
        L = float(np.hypot(d[0], d[1]))
        if L < 1e-12:
            continue
        u = d / L
        nrm = side_sign * np.array([u[1], -u[0]])
        seg_a.append(en[i] + dist * nrm)
        seg_b.append(en[j] + dist * nrm)
        seg_u.append(u)
        seg_n.append(nrm)

    if not seg_a:
        raise ValueError(f"line {line.name!r} has zero length")

    def _intersect_2d(p1, u1, p2, u2):
        det = u1[0] * u2[1] - u1[1] * u2[0]
        if abs(det) < 1e-10:
            return None
        rhs = p2 - p1
        t = (rhs[0] * u2[1] - rhs[1] * u2[0]) / det
        return p1 + t * u1

    out_en = []
    out_z = []

    if not closed:
        out_en.append(seg_a[0])
        out_z.append(z[0] + v_shift)
        for i in range(len(seg_a) - 1):
            vx = en[i + 1]
            zv = z[i + 1] + v_shift
            inter = _intersect_2d(seg_a[i], seg_u[i], seg_a[i + 1], seg_u[i + 1])
            if inter is not None and np.hypot(*(inter - vx)) <= miter_limit * max(dist, 1e-6):
                out_en.append(inter)
                out_z.append(zv)
            else:
                out_en.append(seg_b[i])
                out_z.append(zv)
                out_en.append(seg_a[i + 1])
                out_z.append(zv)
        out_en.append(seg_b[-1])
        out_z.append(z[-1] + v_shift)
    else:
        m = len(seg_a)
        for i in range(m):
            prev = (i - 1) % m
            vx = en[i]
            zv = z[i] + v_shift
            inter = _intersect_2d(seg_a[prev], seg_u[prev], seg_a[i], seg_u[i])
            if inter is not None and np.hypot(*(inter - vx)) <= miter_limit * max(dist, 1e-6):
                out_en.append(inter)
                out_z.append(zv)
            else:
                out_en.append(seg_b[prev])
                out_z.append(zv)
                out_en.append(seg_a[i])
                out_z.append(zv)

    out_en_arr = np.asarray(out_en, float)
    out_pts = np.column_stack([out_en_arr[:, 1], out_en_arr[:, 0], np.asarray(out_z, float)])
    return Line(
        name=name or f"{line.name}_OFF",
        pts=out_pts,
        layer=layer or f"{line.layer}_OFFSET",
        closed=closed,
        info={"offset_dist": dist, "offset_dz": v_shift, "side": side},
    )


def run_offset_slope(
    lines_path: str,
    dist: float,
    out_dir: str,
    side: str = "right",
    dz: float | None = None,
    slope: str | None = None,
    direction: str = "up",
    layers: list[str] | None = None,
    name: str | None = None,
) -> dict:
    """CLI runner for `surfpatch offset-slope`."""
    src_lines = read_lines(lines_path, layers=layers)
    if not src_lines:
        raise ValueError(f"no lines found in {lines_path}")
    out_lines = [
        offset_slope_line(ln, dist=dist, side=side, dz=dz, slope=slope, direction=direction)
        for ln in src_lines
    ]
    stem = name or os.path.splitext(os.path.basename(lines_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    dxf_path = os.path.join(out_dir, f"{stem}_offset.dxf")
    xml_path = os.path.join(out_dir, f"{stem}_offset.xml")
    csv_path = os.path.join(out_dir, f"{stem}_offset.csv")

    write_lines_dxf(dxf_path, src_lines + out_lines)
    write_lines_landxml(xml_path, out_lines)
    rows = []
    for ln in out_lines:
        for vi, p in enumerate(ln.ring(), 1):
            rows.append((f"{ln.name}.v{vi}", float(p[0]), float(p[1]), float(p[2]), ln.layer))
    write_pnezd(csv_path, rows)
    return {"count": len(out_lines), "dxf": dxf_path, "xml": xml_path, "csv": csv_path}


# ---------------------------------------------------------------- 4. surface to grid


def surface_to_grid(
    P: np.ndarray,
    F: np.ndarray,
    spacing: float | None = None,
    alignment=None,
    sta_step: float = 10.0,
    off_step: float = 2.0,
    off_range: tuple[float, float] = (-10.0, 10.0),
    sta_range: tuple[float, float] | None = None,
    prefix: str = "G",
) -> list[dict]:
    """Sample a TIN on a regular N/E grid or an alignment station/offset grid.

    Returns list of dicts: {'id', 'n', 'e', 'z', 'desc'}.
    """
    P, F = np.asarray(P, float), np.asarray(F, int)
    sampler = Sampler(P, F)
    rows: list[dict] = []

    if alignment is not None:
        from rxlkit.stations import fmt_sta

        aln = getattr(alignment, "alignment", alignment)
        if sta_range is not None:
            s0, s1 = float(sta_range[0]), float(sta_range[1])
        else:
            s0 = float(getattr(aln, "start_station", getattr(aln, "s", [0.0])[0]))
            s1 = float(getattr(aln, "end_station", getattr(aln, "s", [0.0])[-1]))
        o0, o1 = float(off_range[0]), float(off_range[1])
        n_sta = max(1, int(math.floor((s1 - s0) / sta_step + 1e-9)) + 1)
        n_off = max(1, int(math.floor((o1 - o0) / off_step + 1e-9)) + 1)
        stas = [round(s0 + i * sta_step, 6) for i in range(n_sta)]
        offs = [round(o0 + j * off_step, 6) for j in range(n_off)]

        ns, es, meta = [], [], []
        for s in stas:
            for o in offs:
                if hasattr(aln, "xy_at"):
                    n_val, e_val = aln.xy_at(s, o)
                else:
                    n_c, e_c, az = aln.at(s)
                    # Right-hand perpendicular to azimuth
                    n_val = n_c - o * math.sin(az)
                    e_val = e_c + o * math.cos(az)
                ns.append(n_val)
                es.append(e_val)
                meta.append((s, o))

        ns_arr = np.asarray(ns, float)
        es_arr = np.asarray(es, float)
        zs = sampler(es_arr, ns_arr)
        idx = 1
        for k, z_val in enumerate(zs):
            if np.isnan(z_val):
                continue
            s, o = meta[k]
            rows.append({
                "id": f"{prefix}{idx}",
                "n": float(ns_arr[k]),
                "e": float(es_arr[k]),
                "z": float(z_val),
                "desc": f"STA {fmt_sta(s)} OFF {o:+.2f}",
            })
            idx += 1
        return rows

    if spacing is None or spacing <= 0:
        raise ValueError("provide either spacing > 0 or an alignment")

    n_lo = math.ceil(float(P[:, 0].min()) / spacing - 1e-9) * spacing
    n_hi = math.floor(float(P[:, 0].max()) / spacing + 1e-9) * spacing
    e_lo = math.ceil(float(P[:, 1].min()) / spacing - 1e-9) * spacing
    e_hi = math.floor(float(P[:, 1].max()) / spacing + 1e-9) * spacing
    ns_1d = np.arange(n_lo, n_hi + 0.5 * spacing, spacing)
    es_1d = np.arange(e_lo, e_hi + 0.5 * spacing, spacing)
    if len(ns_1d) == 0 or len(es_1d) == 0:
        return []

    EE, NN = np.meshgrid(es_1d, ns_1d)
    ef, nf = EE.ravel(), NN.ravel()
    zs = sampler(ef, nf)
    idx = 1
    for k, z_val in enumerate(zs):
        if np.isnan(z_val):
            continue
        rows.append({
            "id": f"{prefix}{idx}",
            "n": float(nf[k]),
            "e": float(ef[k]),
            "z": float(z_val),
            "desc": f"GRID {spacing:g}m",
        })
        idx += 1
    return rows


def run_surf_to_grid(
    surface_path: str,
    out_dir: str,
    spacing: float | None = None,
    alignment_path: str | None = None,
    alignment_name: str | None = None,
    sta_step: float = 10.0,
    off_step: float = 2.0,
    off_range: tuple[float, float] = (-10.0, 10.0),
    sta_range: tuple[float, float] | None = None,
    surface_name: str | None = None,
    prefix: str = "G",
    name: str | None = None,
) -> dict:
    """CLI runner for `surfpatch surf-to-grid`."""
    P, F = read_ground(surface_path, name=surface_name)
    aln = None
    if alignment_path:
        if alignment_path.lower().endswith(".rxl"):
            from rxlkit.roadxml import Corridor
            aln = Corridor.load(alignment_path).alignment
        else:
            from rxlkit.landxml import read_alignment
            aln = read_alignment(alignment_path, name=alignment_name)
    rows = surface_to_grid(
        P, F,
        spacing=spacing,
        alignment=aln,
        sta_step=sta_step,
        off_step=off_step,
        off_range=off_range,
        sta_range=sta_range,
        prefix=prefix,
    )
    stem = name or os.path.splitext(os.path.basename(surface_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{stem}_grid.csv")
    dxf_path = os.path.join(out_dir, f"{stem}_grid.dxf")

    pts_tuples = [(r["id"], r["n"], r["e"], r["z"], r["desc"]) for r in rows]
    write_pnezd(csv_path, pts_tuples)
    write_lines_dxf(dxf_path, [], points=[(r["id"], r["n"], r["e"], r["z"], "GRID_POINTS") for r in rows])
    return {"count": len(rows), "csv": csv_path, "dxf": dxf_path}


# ---------------------------------------------------------------- 5. Slope Hachures (RPS rps-532)


def _nearest_point_on_polyline(pt_ne: np.ndarray, poly_pts: np.ndarray) -> np.ndarray:
    """Return the 3D point on polyline `poly_pts` (m, 3) closest in 2D plan to `pt_ne` (N, E)."""
    best_d2 = float("inf")
    best_p = poly_pts[0]
    for i in range(len(poly_pts) - 1):
        a, b = poly_pts[i], poly_pts[i + 1]
        ab = b[:2] - a[:2]
        L2 = float(ab[0] ** 2 + ab[1] ** 2)
        t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, float(np.dot(pt_ne - a[:2], ab) / L2)))
        q = a + t * (b - a)
        d2 = float((q[0] - pt_ne[0]) ** 2 + (q[1] - pt_ne[1]) ** 2)
        if d2 < best_d2:
            best_d2 = d2
            best_p = q
    return best_p


def generate_hachures(
    top_line: Line,
    toe_line: Line,
    step: float = 2.0,
    short_ratio: float = 0.5,
    long_ratio: float = 0.95,
    layer: str = "SLOPE_HACHURES",
) -> list[Line]:
    """Generate alternating long/short CAD slope indicator ticks from `top_line` toward `toe_line` (RPS rps-532)."""
    if step <= 0:
        raise ValueError(f"hachure step must be > 0, got {step}")
    top_pts = top_line.ring() if top_line.closed else top_line.pts
    toe_pts = toe_line.ring() if toe_line.closed else toe_line.pts
    if len(top_pts) < 2 or len(toe_pts) < 2:
        raise ValueError("top_line and toe_line each need at least 2 vertices")

    d = np.diff(top_pts[:, :2], axis=0)
    seg_l = np.hypot(d[:, 0], d[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_l)])
    total_l = float(cum[-1])
    if total_l < step:
        return []

    dists = np.arange(0.5 * step, total_l, step)
    ticks: list[Line] = []
    for idx, s in enumerate(dists, 1):
        si = int(np.searchsorted(cum, s, side="right")) - 1
        si = max(0, min(si, len(top_pts) - 2))
        s0, s1 = cum[si], cum[si + 1]
        t = (s - s0) / (s1 - s0) if s1 > s0 else 0.0
        p_top = top_pts[si] + t * (top_pts[si + 1] - top_pts[si])
        p_toe = _nearest_point_on_polyline(p_top[:2], toe_pts)
        ratio = long_ratio if (idx % 2 == 1) else short_ratio
        p_end = p_top + ratio * (p_toe - p_top)
        ticks.append(Line(name=f"HACH_{idx}", pts=np.vstack([p_top, p_end]), layer=layer, closed=False))
    return ticks


def run_hachures(
    top_path: str,
    toe_path: str,
    out_dir: str,
    step: float = 2.0,
    short_ratio: float = 0.5,
    top_layer: str | None = None,
    toe_layer: str | None = None,
    name: str | None = None,
) -> dict:
    """CLI runner for `surfpatch hachures` -> DXF + LandXML."""
    tops = read_lines(top_path, layers=[top_layer] if top_layer else None)
    toes = read_lines(toe_path, layers=[toe_layer] if toe_layer else None)
    if not tops or not toes:
        raise ValueError("need at least one top line and one toe line")
    ticks = generate_hachures(tops[0], toes[0], step=step, short_ratio=short_ratio)
    stem = name or os.path.splitext(os.path.basename(top_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    dxf_path = os.path.join(out_dir, f"{stem}_hachures.dxf")
    xml_path = os.path.join(out_dir, f"{stem}_hachures.xml")
    write_lines_dxf(dxf_path, [tops[0], toes[0]] + ticks)
    write_lines_landxml(xml_path, ticks)
    return {"count": len(ticks), "dxf": dxf_path, "xml": xml_path}
