"""Tie a design edge to the ground at cut / fill slopes (daylight): catch line, slope surface, volumes, report.

    surfpatch tie EDGE GROUND --out DIR --cut 2:1 --fill 1.5:1 [--side left|right|out|in] [--config JSON]

The edge is a 3D line (toe of a cut, edge of a pad, top of a ditch, crest of a fill). From every point of it the
slope runs away at the given ratio until it meets the ground:

* cut where the ground is above the edge (the slope goes up), fill where it is below (the slope goes down);
* the cut surface is the LOWEST surface that rises at the slope from every edge point, the fill surface the
  HIGHEST that falls at it. That is the true slope (measured square to its contours), corners included: outside
  corners come out rounded (cones), inside corners meet in a clean valley / ridge and never fold over. On a graded
  edge it reaches a little farther than a perpendicular projection would (a 0.5 % edge at 2:1 changes the slope by
  0.002 %; a 10 % edge by 0.5 %);
* the result is the ground, cut down to the cut surface and filled up to the fill surface, kept only where it is
  connected to the edge (the first catch going outward, not a hill further out).

Config (JSON; every key optional except edge and ground; the CLI flags fill the same keys):

    {"edge": "toe.dxf", "edge_layer": "TOE*", "edge_name": "Toe 1", "edge_z": null,
     "ground": "existing.xml", "ground_name": null,
     "side": "left" | "right" | "out" | "in",      # open edge: left/right of its direction; closed: out/in
     "cut": "2:1", "fill": "1.5:1",                # H:V, or a number (H per 1 V), "50%", or null = none
     "cut_bench": {"height": 6.0, "width": 2.0},   # optional benches (cut_bench / fill_bench)
     "rules": [{"from": 0, "to": 60, "cut": "1:1"}, ...],   # by edge chainage; override the defaults
     "limit": "limit.dxf",                         # plan limit: the slope stops there (reported)
     "max_distance": 40.0, "step": 0.25, "ends": "square" | "round",
     "start_station": 0.0, "report_step": 10.0, "tin_spacing": 1.0,
     "title": "...", "subtitle": "...", "notes": [...], "name": "output stem"}

Outputs: `<name>.pdf` (11x17: plan, along-edge chart + table, sections), `<name>.dxf` (edge, catch line split
cut / fill, bench lines, slope mesh, all named), `<name> slope.xml` (slope TIN), `<name> lines.xml`
(PlanFeatures), `<name> stations.csv`.
"""
from __future__ import annotations

import csv
import math
import os
import re

import numpy as np

from .linework import Line, read_ground, read_lines, write_lines_dxf, write_lines_landxml

# ---------------------------------------------------------------- slope profiles


def parse_slope(v):
    """'2:1' / '2H:1V' / 2 / '50%' -> H per 1 V; None / 'none' -> None."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        if v <= 0:
            raise ValueError(f"slope {v}: must be > 0 (H per 1 V)")
        return float(v)
    t = str(v).strip().upper().replace(" ", "")
    if t in ("", "NONE", "NULL", "-"):
        return None
    m = re.match(r"^([\d.]+)H?:([\d.]+)V?$", t)
    if m:
        h, vv = float(m.group(1)), float(m.group(2))
        if h <= 0 or vv <= 0:
            raise ValueError(f"slope {v!r}: both parts must be > 0")
        return h / vv
    m = re.match(r"^([\d.]+)%$", t)
    if m:
        return 100.0 / float(m.group(1))
    return parse_slope(float(t))


def fmt_slope(H):
    if H is None:
        return "none"
    return f"{H:g}H:1V"


class Profile:
    """Height gained (cut) or lost (fill) at horizontal distance r from the edge: r / H, or with benches."""

    def __init__(self, H, bench=None):
        self.H = float(H)
        self.bh = float(bench["height"]) if bench else 0.0
        self.bw = float(bench.get("width", 0.0)) if bench else 0.0
        if bench and self.bh <= 0:
            raise ValueError("bench height must be > 0")
        self.T = self.bh * self.H + self.bw if bench else 0.0

    @property
    def H_eff(self):
        """Average H over a tier (face + bench): what the foot of the slope is found with."""
        return self.T / self.bh if self.bh else self.H

    def f(self, r):
        r = np.asarray(r, float)
        if not self.bh:
            return r / self.H
        n = np.floor(r / self.T)
        rr = r - n * self.T
        return n * self.bh + np.minimum(rr, self.bh * self.H) / self.H

    def bench_distances(self, rmax):
        """[(r, label)] of bench crest (face top) and bench back (next face toe) out to rmax."""
        if not self.bh:
            return []
        out, n = [], 0
        while n * self.T < rmax:
            out.append((n * self.T + self.bh * self.H, f"bench {n + 1} crest"))
            out.append(((n + 1) * self.T, f"bench {n + 1} back"))
            n += 1
        return [(r, t) for r, t in out if r < rmax]

    def text(self):
        s = fmt_slope(self.H)
        if self.bh:
            s += f", {self.bw:g} m bench every {self.bh:g} m"
        return s


# ---------------------------------------------------------------- config / inputs


def load_config(path_or_dict):
    from .stocheck import load_config as _lc
    return _lc(path_or_dict)


def _path(cfg, key):
    v = cfg.get(key)
    if not v:
        return None
    return v if os.path.isabs(v) else os.path.normpath(os.path.join(cfg["_base"], v))


def pick_edge(cfg):
    lines = read_lines(_path(cfg, "edge"), [cfg["edge_layer"]] if isinstance(cfg.get("edge_layer"), str)
                       else cfg.get("edge_layer"))
    if cfg.get("edge_name"):
        lines = [ln for ln in lines if ln.name == cfg["edge_name"]]
    if len(lines) != 1:
        names = ", ".join(f"{ln.name} ({ln.layer})" for ln in lines[:12]) or "none"
        raise ValueError(f"{cfg['edge']}: need exactly one edge line, found {len(lines)}: {names}. "
                         "Pick one with edge_layer / edge_name (--layer / --line).")
    ln = lines[0]
    pts = ln.pts.copy()
    if cfg.get("edge_z") is not None:
        pts[:, 2] = float(cfg["edge_z"])
    if not np.all(np.isfinite(pts[:, 2])):
        raise ValueError(f"edge {ln.name}: some vertices have no elevation; give edge_z (--z)")
    keep = np.r_[True, np.hypot(*np.diff(pts[:, :2], axis=0).T) > 1e-6]
    pts = pts[keep]
    if ln.closed and np.hypot(*(pts[0, :2] - pts[-1, :2])) < 1e-6:
        pts = pts[:-1]
    if len(pts) < 2:
        raise ValueError(f"edge {ln.name}: fewer than 2 distinct vertices")
    return Line(ln.name, pts, ln.layer, ln.closed, ln.source)


def edge_segments(edge, cfg):
    """Segments (split at rule boundaries) as a dict of arrays + per-segment cut / fill Profiles."""
    P = edge.ring()
    en = P[:, [1, 0]]
    z = P[:, 2]
    seg_len = np.hypot(*np.diff(en, axis=0).T)
    ch = np.r_[0.0, np.cumsum(seg_len)]
    rules = list(cfg.get("rules") or [])
    cuts = sorted({float(r[k]) for r in rules for k in ("from", "to") if r.get(k) is not None})
    # split at rule boundaries
    A, B, ZA, ZB, C0 = [], [], [], [], []
    for i in range(len(en) - 1):
        bounds = [ch[i]] + [c for c in cuts if ch[i] + 1e-6 < c < ch[i + 1] - 1e-6] + [ch[i + 1]]
        for c0, c1 in zip(bounds, bounds[1:]):
            f0 = (c0 - ch[i]) / seg_len[i]
            f1 = (c1 - ch[i]) / seg_len[i]
            A.append(en[i] + f0 * (en[i + 1] - en[i]))
            B.append(en[i] + f1 * (en[i + 1] - en[i]))
            ZA.append(z[i] + f0 * (z[i + 1] - z[i]))
            ZB.append(z[i] + f1 * (z[i + 1] - z[i]))
            C0.append(c0)
    seg = {"A": np.array(A), "B": np.array(B), "zA": np.array(ZA), "zB": np.array(ZB), "ch0": np.array(C0)}
    seg["L"] = np.hypot(*(seg["B"] - seg["A"]).T)
    base_cut, base_fill = parse_slope(cfg.get("cut", "2:1")), parse_slope(cfg.get("fill"))
    cut_p, fill_p, labels = [], [], []
    for c0, L in zip(seg["ch0"], seg["L"]):
        mid = c0 + L / 2
        rc = dict(cut=base_cut, fill=base_fill, cut_bench=cfg.get("cut_bench"), fill_bench=cfg.get("fill_bench"))
        for r in rules:
            if float(r.get("from", -1e18)) <= mid <= float(r.get("to", 1e18)):
                for k in ("cut", "fill"):
                    if k in r:
                        rc[k] = parse_slope(r[k])
                for k in ("cut_bench", "fill_bench"):
                    if k in r:
                        rc[k] = r[k]
        cut_p.append(Profile(rc["cut"], rc["cut_bench"]) if rc["cut"] else None)
        fill_p.append(Profile(rc["fill"], rc["fill_bench"]) if rc["fill"] else None)
        labels.append((rc["cut"], rc["fill"]))
    seg["cut"], seg["fill"], seg["rule"] = cut_p, fill_p, labels
    seg["length"] = float(ch[-1])
    return seg


# ---------------------------------------------------------------- the envelope


def _foot(a, h, L, k):
    """Along-segment position t in [0, L] minimising g t + r / H (k = g H), r = hypot(t - a, h)."""
    if abs(k) < 1.0:
        t = a - k * h / math.sqrt(1.0 - k * k)
    else:
        t = np.full_like(a, 0.0 if k >= 1 else L)
    return np.clip(t, 0.0, L)


def build_grid(seg, cfg):
    M = float(cfg.get("max_distance", 40.0))
    step = float(cfg.get("step", 0.25))
    pts = np.vstack([seg["A"], seg["B"]])
    lo, hi = pts.min(0) - M - step, pts.max(0) + M + step
    max_cells = float(cfg.get("max_cells", 8e6))
    while ((hi[0] - lo[0]) / step) * ((hi[1] - lo[1]) / step) > max_cells:
        step *= 1.25
    x0, y0 = math.floor(lo[0] / step) * step, math.floor(lo[1] / step) * step
    nx = int(math.ceil((hi[0] - x0) / step)) + 1
    ny = int(math.ceil((hi[1] - y0) / step)) + 1
    return {"x0": x0, "y0": y0, "step": step, "nx": nx, "ny": ny, "M": M,
            "x": x0 + step * np.arange(nx), "y": y0 + step * np.arange(ny)}


def envelope(seg, grid, closed, side, ends="square"):
    """Cut / fill surfaces, nearest-edge info and the side mask on the grid."""
    nx, ny, s, M = grid["nx"], grid["ny"], grid["step"], grid["M"]
    shape = (ny, nx)
    C = np.full(shape, np.inf)
    Fl = np.full(shape, -np.inf)
    Cr = np.full(shape, np.nan)
    Fr = np.full(shape, np.nan)
    Cs = np.full(shape, -1, int)
    Fs = np.full(shape, -1, int)
    D = np.full(shape, np.inf)       # plain distance to the edge
    Ds = np.full(shape, -1, int)     # nearest segment
    Dt = np.full(shape, np.nan)      # along that segment
    Dc = np.full(shape, np.nan)      # cross product sign (left > 0)
    nseg = len(seg["L"])
    for i in range(nseg):
        L = seg["L"][i]
        if L < 1e-9:
            continue
        A, B = seg["A"][i], seg["B"][i]
        lo = np.minimum(A, B) - M - s
        hi = np.maximum(A, B) + M + s
        i0 = max(int((lo[0] - grid["x0"]) / s), 0)
        i1 = min(int((hi[0] - grid["x0"]) / s) + 2, nx)
        j0 = max(int((lo[1] - grid["y0"]) / s), 0)
        j1 = min(int((hi[1] - grid["y0"]) / s) + 2, ny)
        X, Y = np.meshgrid(grid["x"][i0:i1], grid["y"][j0:j1])
        ux, uy = (B - A) / L
        dx, dy = X - A[0], Y - A[1]
        a = dx * ux + dy * uy
        cr = ux * dy - uy * dx            # > 0: left of A -> B
        h = np.abs(cr)
        g = (seg["zB"][i] - seg["zA"][i]) / L
        sl = (slice(j0, j1), slice(i0, i1))
        # plain nearest
        tp = np.clip(a, 0.0, L)
        dp = np.hypot(a - tp, h)
        upd = dp < D[sl]
        D[sl] = np.where(upd, dp, D[sl])
        Ds[sl] = np.where(upd, i, Ds[sl])
        Dt[sl] = np.where(upd, tp, Dt[sl])
        Dc[sl] = np.where(upd, cr, Dc[sl])
        pc = seg["cut"][i]
        if pc is not None:
            t = _foot(a, h, L, g * pc.H_eff)
            r = np.hypot(a - t, h)
            v = seg["zA"][i] + g * t + pc.f(r)
            u = v < C[sl]
            C[sl] = np.where(u, v, C[sl])
            Cr[sl] = np.where(u, r, Cr[sl])
            Cs[sl] = np.where(u, i, Cs[sl])
        pf = seg["fill"][i]
        if pf is not None:
            t = _foot(a, h, L, -g * pf.H_eff)
            r = np.hypot(a - t, h)
            v = seg["zA"][i] + g * t - pf.f(r)
            u = v > Fl[sl]
            Fl[sl] = np.where(u, v, Fl[sl])
            Fr[sl] = np.where(u, r, Fr[sl])
            Fs[sl] = np.where(u, i, Fs[sl])
    # side
    X, Y = np.meshgrid(grid["x"], grid["y"])
    if closed:
        import shapely
        poly = shapely.Polygon(np.vstack([seg["A"], seg["B"][-1:]]))
        inside = shapely.contains_xy(poly, X, Y)
        want = ~inside if side in ("out", "right", None) else inside
        if side in ("left", "right"):
            # left / right of a closed ring = in / out depending on its winding
            ccw = _ring_area(np.vstack([seg["A"], seg["B"][-1:]])) > 0
            want = inside if (side == "left") == ccw else ~inside
    else:
        sgn = np.sign(Dc)
        # at an interior vertex, use the bisector of the two segments
        L = seg["L"]
        at_start = (Dt <= 1e-9) & (Ds > 0)
        at_end = (Dt >= L[np.maximum(Ds, 0)] - 1e-9) & (Ds < len(L) - 1) & (Ds >= 0)
        for mask, k_prev in ((at_start, Ds - 1), (at_end, Ds)):
            if not mask.any():
                continue
            kp = k_prev[mask]
            u1 = (seg["B"][kp] - seg["A"][kp]) / L[kp][:, None]
            u2 = (seg["B"][kp + 1] - seg["A"][kp + 1]) / L[kp + 1][:, None]
            bis = u1 + u2
            V = seg["B"][kp]
            px, py = X[mask] - V[:, 0], Y[mask] - V[:, 1]
            sgn[mask] = np.sign(bis[:, 0] * py - bis[:, 1] * px)
        want = sgn > 0 if side == "left" else sgn < 0
        if ends != "round":
            beyond = ((Ds == 0) & (Dt <= 1e-9)) | ((Ds == len(L) - 1) & (Dt >= L[-1] - 1e-9))
            want &= ~(beyond & (D > 1e-6))
    near = D <= M
    return {"C": C, "Fl": Fl, "Cr": Cr, "Fr": Fr, "Cs": Cs, "Fs": Fs, "D": D, "side": want & near}


def _ring_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# ---------------------------------------------------------------- solve


def solve(cfg):
    """Everything the outputs need, as one dict."""
    from scipy import ndimage

    from .compare import Sampler
    cfg = load_config(cfg)
    edge = pick_edge(cfg)
    side = cfg.get("side") or ("out" if edge.closed else None)
    if side not in ("left", "right", "out", "in"):
        raise ValueError("side: give left or right (of the edge's direction) for an open edge, out or in for a "
                         "closed one")
    if not edge.closed and side in ("out", "in"):
        raise ValueError(f"edge {edge.name} is open: side must be left or right of its direction")
    seg = edge_segments(edge, cfg)
    if all(p is None for p in seg["cut"]) and all(p is None for p in seg["fill"]):
        raise ValueError("no cut or fill slope given")
    grid = build_grid(seg, cfg)
    env = envelope(seg, grid, edge.closed, side, cfg.get("ends", "square"))
    P, F = read_ground(_path(cfg, "ground"), cfg.get("ground_name"))
    X, Y = np.meshgrid(grid["x"], grid["y"])
    G = np.full(X.shape, np.nan)
    m = env["side"]
    G[m] = Sampler(P, F)(X[m], Y[m])
    limit = None
    valid = m & np.isfinite(G)
    if cfg.get("limit"):
        import shapely

        from .io import read_boundary
        limit = read_boundary(_path(cfg, "limit"))
        in_lim = shapely.contains_xy(shapely.Polygon(limit), X, Y)
        limited = valid & ~in_lim
        valid &= in_lim
    else:
        limited = np.zeros_like(valid)
    C, Fl = env["C"], env["Fl"]
    with np.errstate(invalid="ignore"):
        phi = np.maximum(G - C, Fl - G)
    s = grid["step"]
    seed = valid & (env["D"] <= 1.5 * s)
    lab, n = ndimage.label(valid & (phi > 0), structure=np.ones((3, 3), int))
    keep = np.unique(lab[seed & (lab > 0)])
    comp = np.isin(lab, keep[keep > 0])
    final = G.copy()
    cutm = comp & (G > C)
    fillm = comp & ~cutm & (G < Fl)
    final[cutm] = C[cutm]
    final[fillm] = Fl[fillm]
    comp = cutm | fillm
    kind = np.zeros(X.shape, int)
    kind[cutm], kind[fillm] = 1, -1
    with np.errstate(invalid="ignore"):
        phic = np.where(comp, phi, -np.abs(np.nan_to_num(phi, nan=0.0)) - 1e-3)
    phic[~valid] = np.nan
    sampler = Sampler(P, F)
    res = {"cfg": cfg, "edge": edge, "side": side, "seg": seg, "grid": grid, "env": env, "G": G, "phi": phic,
           "final": final, "comp": comp, "kind": kind, "valid": valid, "limited": limited, "limit": limit,
           "ground_P": P, "ground_F": F, "sampler": sampler,
           "phi_fill": _fill_nearest(phic), "final_fill": _fill_nearest(np.where(comp, final, np.nan))}
    cell = s * s
    res["cut_m3"] = float(np.nansum((G - final)[cutm]) * cell)
    res["fill_m3"] = float(np.nansum((final - G)[fillm]) * cell)
    res["area_m2"] = float(comp.sum() * cell)
    res["catch"] = catch_lines(res)
    res["benches"] = bench_lines(res)
    res["stations"] = station_table(res)
    res["at_limit"] = limit_report(res)
    res["flags"] = flags(res)
    return res


def _fill_nearest(arr):
    """Copy of arr with every NaN replaced by the nearest finite value (for bilinear sampling next to masks)."""
    from scipy import ndimage
    bad = ~np.isfinite(arr)
    if not bad.any() or bad.all():
        return arr.copy()
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return arr[tuple(idx)]


def _sample(arr, grid, x, y):
    from scipy.ndimage import map_coordinates
    c = (np.asarray(x, float) - grid["x0"]) / grid["step"]
    r = (np.asarray(y, float) - grid["y0"]) / grid["step"]
    return map_coordinates(arr, [np.ravel(r), np.ravel(c)], order=1, mode="constant", cval=np.nan).reshape(
        np.shape(x))


def catch_lines(res):
    """Catch line pieces [(kind 'cut'/'fill', (k, 3) n/e/z)] where the slope meets the ground."""
    import contourpy
    import shapely
    g = res["grid"]
    z = np.ma.masked_invalid(res["phi"])
    if not res["comp"].any():
        return []
    gen = contourpy.contour_generator(g["x"], g["y"], z, line_type="Separate")
    out = []
    edge_line = shapely.LineString(res["edge"].ring()[:, [1, 0]])
    tol = 0.01
    for xy in gen.lines(0.0):
        if len(xy) < 2:
            continue
        ls = shapely.LineString(xy)
        if ls.length < 2 * g["step"]:
            continue
        ls = ls.simplify(tol)
        xy = np.asarray(ls.coords)
        # drop runs that sit on the edge itself (ground == edge there)
        dist = shapely.distance(shapely.points(xy), edge_line)
        zz = res["sampler"](xy[:, 0], xy[:, 1])
        # nearest-cell kind for each vertex (look a little inside the work area)
        kd = _kind_near(res, xy)
        on = (dist > 0.75 * g["step"]) & np.isfinite(zz)
        # keep the vertex where a run meets the edge (the catch daylights there), or a straight stretch is lost
        on = np.isfinite(zz) & (on | np.r_[False, on[:-1]] | np.r_[on[1:], False])
        run_start = None
        for k in range(len(xy) + 1):
            ok = k < len(xy) and on[k]
            if ok and run_start is not None and kd[k] != kd[run_start] and kd[k] != 0:
                _push(out, xy, zz, kd, run_start, k + 1)
                run_start = k
            if ok and run_start is None:
                run_start = k
            if not ok and run_start is not None:
                _push(out, xy, zz, kd, run_start, k)
                run_start = None
    if not res["edge"].closed and res["cfg"].get("ends", "square") != "round":
        out = [(k, _to_end_lines(res, xyz)) for k, xyz in out]
    return out


def end_lines(res):
    """Open edge, square ends: [(edge end point (e, n), z, outward normal)] for the start and the end."""
    seg = res["seg"]
    out = []
    for ch in (0.0, seg["length"]):
        p, z, nrm, _ = _edge_frame(res, ch)
        out.append((p, z, nrm))
    return out


def _to_end_lines(res, xyz):
    """Carry a catch piece's end onto the square end line when it stops within 1.5 cells of it."""
    g = res["grid"]
    en = xyz[:, [1, 0]]
    pieces = [xyz]
    for p, _, nrm in end_lines(res):
        for at in (0, -1):
            q = en[at]
            v = q - p
            along = v @ nrm
            across = v[0] * nrm[1] - v[1] * nrm[0]       # distance off the end line
            if along > 0 and 1e-6 < abs(across) <= 1.5 * g["step"]:
                foot = p + along * nrm
                z = float(res["sampler"](np.array([foot[0]]), np.array([foot[1]]))[0])
                if np.isfinite(z):
                    row = np.array([[foot[1], foot[0], z]])
                    pieces[0] = np.vstack([row, pieces[0]]) if at == 0 else np.vstack([pieces[0], row])
                    en = pieces[0][:, [1, 0]]
    return pieces[0]


def _push(out, xy, zz, kd, a, b):
    if b - a < 2:
        return
    kinds = kd[a:b]
    kinds = kinds[kinds != 0]
    k = "cut" if (len(kinds) == 0 or (kinds > 0).sum() >= (kinds < 0).sum()) else "fill"
    out.append((k, np.c_[xy[a:b, 1], xy[a:b, 0], zz[a:b]]))


def _kind_near(res, xy):
    g = res["grid"]
    c = np.clip(np.round((xy[:, 0] - g["x0"]) / g["step"]).astype(int), 0, g["nx"] - 1)
    r = np.clip(np.round((xy[:, 1] - g["y0"]) / g["step"]).astype(int), 0, g["ny"] - 1)
    out = np.zeros(len(xy), int)
    K = res["kind"]
    for dr in (0, -1, 1, -2, 2):
        for dc in (0, -1, 1, -2, 2):
            rr = np.clip(r + dr, 0, g["ny"] - 1)
            cc = np.clip(c + dc, 0, g["nx"] - 1)
            v = K[rr, cc]
            out = np.where(out == 0, v, out)
    return out


def bench_lines(res):
    """Bench crest / back lines inside the work area: contours of the slope distance at the bench distances."""
    import contourpy
    g = res["grid"]
    out = []
    for kind, Rkey, Skey, pk in (("cut", "Cr", "Cs", "cut"), ("fill", "Fr", "Fs", "fill")):
        profs = [p for p in res["seg"][pk] if p is not None and p.bh]
        if not profs:
            continue
        mask = res["kind"] == (1 if kind == "cut" else -1)
        if not mask.any():
            continue
        R = np.where(mask, res["env"][Rkey], np.nan)
        rmax = float(np.nanmax(R))
        z = np.ma.masked_invalid(R)
        gen = contourpy.contour_generator(g["x"], g["y"], z, line_type="Separate")
        seen = set()
        for p in profs:
            for r, label in p.bench_distances(rmax):
                if round(r, 3) in seen:
                    continue
                seen.add(round(r, 3))
                for xy in gen.lines(r):
                    if len(xy) < 2:
                        continue
                    zz = _sample(res["final_fill"], g, xy[:, 0], xy[:, 1])
                    ok = np.isfinite(zz)
                    if ok.sum() >= 2:
                        out.append((f"{kind} {label}", np.c_[xy[ok, 1], xy[ok, 0], zz[ok]]))
    return out


# ---------------------------------------------------------------- along the edge


def _edge_frame(res, ch):
    """Point (e, n), z and outward unit normal at chainage ch along the edge."""
    seg = res["seg"]
    i = int(np.clip(np.searchsorted(seg["ch0"], ch, side="right") - 1, 0, len(seg["L"]) - 1))
    L = seg["L"][i]
    f = (ch - seg["ch0"][i]) / L if L > 0 else 0.0
    A, B = seg["A"][i], seg["B"][i]
    p = A + f * (B - A)
    z = seg["zA"][i] + f * (seg["zB"][i] - seg["zA"][i])
    u = (B - A) / L
    nseg = len(seg["L"])
    # at a vertex, the bisector of both segments
    if f <= 1e-9 and (i > 0 or res["edge"].closed):
        j = (i - 1) % nseg
        u = u + (seg["B"][j] - seg["A"][j]) / seg["L"][j]
    elif f >= 1 - 1e-9 and (i < nseg - 1 or res["edge"].closed):
        j = (i + 1) % nseg
        u = u + (seg["B"][j] - seg["A"][j]) / seg["L"][j]
    u = u / np.hypot(*u)
    left = np.array([-u[1], u[0]])
    side = res["side"]
    if res["edge"].closed:
        ccw = _ring_area(np.vstack([seg["A"], seg["B"][-1:]])) > 0
        out_is_left = not ccw
        want_left = out_is_left if side == "out" else (not out_is_left if side == "in" else side == "left")
    else:
        want_left = side == "left"
    nrm = left if want_left else -left
    return p, z, nrm, i


def _cell(g, x, y):
    c = int(np.clip(round((x - g["x0"]) / g["step"]), 0, g["nx"] - 1))
    r = int(np.clip(round((y - g["y0"]) / g["step"]), 0, g["ny"] - 1))
    return r, c


def ray(res, ch):
    """March out from the edge at chainage ch. Returns a dict: catch offset, elevation, height, kind, status."""
    g = res["grid"]
    if not res["edge"].closed and res["cfg"].get("ends", "square") != "round":
        # square ends: the end stations sit on the mask boundary; look 0.6 cell inside it
        ch_eff = float(np.clip(ch, 0.6 * g["step"], res["seg"]["length"] - 0.6 * g["step"]))
    else:
        ch_eff = ch
    p, z, nrm, i = _edge_frame(res, ch_eff)
    ds = g["step"] / 2
    r = np.arange(ds, g["M"] + ds / 2, ds)
    x, y = p[0] + r * nrm[0], p[1] + r * nrm[1]
    phi = _sample(res["phi_fill"], g, x, y)
    rule = res["seg"]["rule"][i]
    out = {"ch": ch, "e": p[0], "n": p[1], "z": z, "nrm": nrm, "rule": rule, "offset": None, "zc": None,
           "height": None, "kind": "", "status": ""}
    crossing, stop = None, None
    for k in range(len(r)):
        if r[k] > 1.01 * g["step"]:
            rr, cc = _cell(g, x[k], y[k])
            if not res["valid"][rr, cc]:
                stop = k
                break
        if phi[k] <= 0:
            crossing = k
            break
    if crossing is not None:
        if crossing == 0:
            ro = 0.0
        else:
            v0, v1 = phi[crossing - 1], phi[crossing]
            ro = r[crossing - 1] + (r[crossing] - r[crossing - 1]) * v0 / (v0 - v1)
        xe, yn = p[0] + ro * nrm[0], p[1] + ro * nrm[1]
        zc = float(res["sampler"](np.array([xe]), np.array([yn]))[0])
        out.update(offset=float(ro), zc=zc, height=zc - z, status="tied", e_c=xe, n_c=yn)
        out["kind"] = "cut" if zc > z + 1e-6 else ("fill" if zc < z - 1e-6 else "on grade")
    elif stop is None:
        out["status"] = f"no tie within {g['M']:g} m"
    else:
        last = float(r[stop - 1]) if stop > 0 else 0.0
        if stop > 0:
            kc = res["kind"][_cell(g, x[stop - 1], y[stop - 1])]
            out["kind"] = {1: "cut", -1: "fill"}.get(int(kc), "")
        rr, cc = _cell(g, x[stop], y[stop])
        if res["limited"][rr, cc]:
            hang = float(phi[stop - 1]) if stop > 0 else float("nan")
            out["status"] = f"stops at the limit {last:.2f} m out, {hang:.2f} m short of the ground"
            out["offset"] = last
            out["hang"] = hang
        elif not res["env"]["side"][rr, cc]:
            out["status"] = "runs into the slope area of another part of the edge"
        else:
            out["status"] = "runs off the ground surface"
    return out


def station_table(res):
    cfg = res["cfg"]
    L = res["seg"]["length"]
    step = float(cfg.get("report_step", 10.0))
    s0 = float(cfg.get("start_station", 0.0))
    # stations on round numbers of the edge's own stationing
    first = math.ceil(s0 / step) * step - s0
    chs = list(np.arange(first, L + 1e-9, step))
    if not chs or chs[0] > 1e-6:
        chs = [0.0] + chs
    if L - chs[-1] > 1e-6 and not res["edge"].closed:
        chs.append(L)
    rows = []
    for ch in chs:
        if res["edge"].closed and ch >= L - 1e-6:
            continue
        rows.append(ray(res, float(ch)))
    return rows


def limit_report(res):
    """Length of the limit where the slope is cut off, and the largest step there."""
    if res["limit"] is None:
        return None
    from scipy import ndimage
    near = ndimage.binary_dilation(res["limited"], structure=np.ones((3, 3), bool)) & res["comp"]
    if not near.any():
        return {"length": 0.0, "max_step": 0.0}
    st = np.abs((res["G"] - res["final"])[near])
    return {"length": float(near.sum() * res["grid"]["step"]), "max_step": float(np.nanmax(st))}


def flags(res):
    out = []
    for r in res["stations"]:
        if r["status"] != "tied":
            out.append(f"{_sta(res, r['ch'])}: {r['status']}")
    lim = res["at_limit"]
    if lim and lim["length"] > 0:
        out.append(f"The slope reaches the plan limit along about {lim['length']:.0f} m; the largest step left "
                   f"between the slope and the ground there is {lim['max_step']:.2f} m (needs a wall or a steeper "
                   "slope).")
    for k, xyz in res["catch"]:
        import shapely
        if not shapely.LineString(xyz[:, [1, 0]]).is_simple:
            out.append(f"A {k} catch line crosses itself; check the plan.")
            break
    return out


def _sta(res, ch):
    from rxlkit.stations import fmt_sta
    return fmt_sta(float(res["cfg"].get("start_station", 0.0)) + ch, 2)


# ---------------------------------------------------------------- slope TIN


def slope_tin(res):
    """(P, F) of the slope from the edge to the catch line: grid nodes thinned to tin_spacing, edge, catch and
    bench lines as breaklines."""
    import triangle
    from scipy.spatial import cKDTree
    g = res["grid"]
    sp = max(float(res["cfg"].get("tin_spacing", 1.0)), g["step"])
    k = max(1, int(round(sp / g["step"])))
    comp = res["comp"]
    if not comp.any():
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    jj, ii = np.nonzero(comp[::k, ::k])
    jj, ii = jj * k, ii * k
    grid_pts = np.c_[g["x"][ii], g["y"][jj], res["final"][jj, ii]]
    lines = []
    edge = res["edge"].ring()
    lines.append(_densify(np.c_[edge[:, 1], edge[:, 0], edge[:, 2]], sp))
    for _, xyz in res["catch"]:
        lines.append(_densify(np.c_[xyz[:, 1], xyz[:, 0], xyz[:, 2]], sp))
    for _, xyz in res["benches"]:
        lines.append(_densify(np.c_[xyz[:, 1], xyz[:, 0], xyz[:, 2]], sp))
    if not res["edge"].closed and res["cfg"].get("ends", "square") != "round":
        ends = [xyz[i] for _, xyz in res["catch"] for i in (0, -1)]
        for p, z0, nrm in end_lines(res):
            for c in ends:
                v = np.array([c[1], c[0]]) - p
                if v @ nrm > 0 and abs(v[0] * nrm[1] - v[1] * nrm[0]) < 1e-3:
                    lines.append(_densify(np.array([[p[0], p[1], z0], [c[1], c[0], c[2]]]), sp))
    bl = np.vstack(lines)
    tree = cKDTree(bl[:, :2])
    d, _ = tree.query(grid_pts[:, :2])
    grid_pts = grid_pts[d > 0.45 * sp]
    V = [grid_pts]
    S = []
    off = len(grid_pts)
    for ln in lines:
        V.append(ln)
        S += [(off + a, off + a + 1) for a in range(len(ln) - 1)]
        off += len(ln)
    V = np.vstack(V)
    key = np.round(V[:, :2], 4)
    uniq, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    Vu = V[first]
    Su = np.array([(inv[a], inv[b]) for a, b in S if inv[a] != inv[b]], int).reshape(-1, 2)
    o = Vu[:, :2].mean(0)
    t = triangle.triangulate({"vertices": Vu[:, :2] - o, "segments": Su}, "pcQ")
    xy = t["vertices"] + o
    Fz = t["triangles"]
    z = np.full(len(xy), np.nan)
    z[:len(Vu)] = Vu[:, 2]
    new = np.isnan(z)
    if new.any():
        z[new] = _sample(res["final_fill"], g, xy[new, 0], xy[new, 1])
    cen = xy[Fz].mean(1)
    c = np.clip(np.round((cen[:, 0] - g["x0"]) / g["step"]).astype(int), 0, g["nx"] - 1)
    r = np.clip(np.round((cen[:, 1] - g["y0"]) / g["step"]).astype(int), 0, g["ny"] - 1)
    from scipy import ndimage
    st = np.ones((3, 3), bool)
    region = ndimage.binary_dilation(comp, st, iterations=2) & ndimage.binary_dilation(res["env"]["side"], st,
                                                                                       iterations=2)
    keepf = region[r, c]
    e = xy[Fz]
    longest = np.max(np.hypot(*(e - np.roll(e, 1, axis=1)).transpose(2, 0, 1)), axis=1)
    keepf &= longest < 4 * sp + 2 * g["step"]
    Fz = Fz[keepf]
    used = np.unique(Fz)
    remap = -np.ones(len(xy), int)
    remap[used] = np.arange(len(used))
    P = np.c_[xy[used, 1], xy[used, 0], z[used]]
    F = remap[Fz]
    ok = np.isfinite(P[:, 2])
    if not ok.all():
        F = F[ok[F].all(1)]
        used2 = np.unique(F)
        rm = -np.ones(len(P), int)
        rm[used2] = np.arange(len(used2))
        P, F = P[used2], rm[F]
    # drop slivers (collinear hull points), then counter-clockwise in (east, north)
    a = P[F[:, 0], :2][:, ::-1]
    b = P[F[:, 1], :2][:, ::-1]
    cc = P[F[:, 2], :2][:, ::-1]
    ar = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (cc[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (cc[:, 0] - a[:, 0]))
    F = F[ar > 1e-6]
    used3 = np.unique(F)
    rm = -np.ones(len(P), int)
    rm[used3] = np.arange(len(used3))
    P, F = P[used3], rm[F]
    a = P[F[:, 0], :2][:, ::-1]
    b = P[F[:, 1], :2][:, ::-1]
    cc = P[F[:, 2], :2][:, ::-1]
    cw = ((b[:, 0] - a[:, 0]) * (cc[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (cc[:, 0] - a[:, 0])) < 0
    F[cw] = F[cw][:, [0, 2, 1]]
    return P, F


def exact_volumes(res):
    """Cut / fill between the ground and the slope TIN, exactly (TIN to TIN, like TBC's earthwork report).
    Replaces the grid estimate when the TIN exists."""
    P, F = res.get("tin", (None, None))
    if P is None or not len(F):
        return
    from .isopach import isopach
    r = isopach((res["ground_P"], res["ground_F"]), (P, F))
    res["grid_cut_m3"], res["grid_fill_m3"] = res["cut_m3"], res["fill_m3"]
    res["cut_m3"], res["fill_m3"] = abs(float(r.cut)), abs(float(r.fill))
    res["area_m2"] = float(r.area_compared)
    res["volume_method"] = (f"slope TIN vs ground, exact; grid check: cut {res['grid_cut_m3']:.1f}, "
                            f"fill {res['grid_fill_m3']:.1f} m3")


def _densify(xyz, sp):
    out = [xyz[:1]]
    for a, b in zip(xyz[:-1], xyz[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(math.ceil(L / sp)))
        f = np.arange(1, n + 1)[:, None] / n
        out.append(a + f * (b - a))
    return np.vstack(out)


# ---------------------------------------------------------------- summary


def summary(res):
    rows = res["stations"]
    tied = [r for r in rows if r["status"] == "tied"]
    hs = [r["height"] for r in tied]
    return {"edge": res["edge"].name, "edge_length": res["seg"]["length"], "side": res["side"],
            "stations": len(rows), "tied": len(tied),
            "max_cut_height": max([h for h in hs if h > 0], default=0.0),
            "max_fill_height": abs(min([h for h in hs if h < 0], default=0.0)),
            "max_offset": max([r["offset"] for r in tied], default=0.0),
            "area_m2": res["area_m2"], "cut_m3": res["cut_m3"], "fill_m3": res["fill_m3"],
            "catch_length": float(sum(np.hypot(*np.diff(x[:, :2], axis=0).T).sum() for _, x in res["catch"])),
            "flags": list(res["flags"]), "step": res["grid"]["step"],
            "volume_method": res.get("volume_method", f"{res['grid']['step']:g} m grid")}


def format_summary(sm):
    out = [f"Edge {sm['edge']}: {sm['edge_length']:.2f} m, slope on the {sm['side']} side",
           f"  stations tied: {sm['tied']} of {sm['stations']}; catch line {sm['catch_length']:.1f} m",
           f"  widest slope {sm['max_offset']:.2f} m; highest cut {sm['max_cut_height']:.2f} m, "
           f"deepest fill {sm['max_fill_height']:.2f} m",
           f"  slope plan area {sm['area_m2']:.1f} m2; cut {sm['cut_m3']:.1f} m3, fill {sm['fill_m3']:.1f} m3 "
           f"({sm['volume_method']})"]
    if sm["flags"]:
        out.append("  to check:")
        out += [f"    - {f}" for f in sm["flags"]]
    return "\n".join(out)


# ---------------------------------------------------------------- outputs


def write_csv(path, res):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Station", "Edge N", "Edge E", "Edge Z", "Slope cut", "Slope fill", "Kind", "Catch offset",
                    "Catch N", "Catch E", "Catch Z", "Height", "Status"])
        for r in res["stations"]:
            f3 = lambda v: "" if v is None else f"{v:.3f}"
            w.writerow([_sta(res, r["ch"]), f"{r['n']:.3f}", f"{r['e']:.3f}", f"{r['z']:.3f}",
                        fmt_slope(r["rule"][0]), fmt_slope(r["rule"][1]), r["kind"], f3(r["offset"]),
                        f3(r.get("n_c")), f3(r.get("e_c")), f3(r["zc"]), f3(r["height"]), r["status"]])


def write_outputs(res, out_dir, stem):
    from rxlkit.landxml import Surface, write_surfaces

    from .stocheck import _writable
    os.makedirs(out_dir, exist_ok=True)
    paths = {k: _writable(os.path.join(out_dir, stem + ext)) for k, ext in
             (("pdf", ".pdf"), ("dxf", ".dxf"), ("tin", " slope.xml"), ("lines", " lines.xml"),
              ("csv", " stations.csv"))}
    edge = res["edge"]
    lines = [Line(edge.name, edge.pts, "TIE-EDGE", edge.closed)]
    for i, (k, xyz) in enumerate(res["catch"], 1):
        lines.append(Line(f"{edge.name} catch {i} {k}", xyz, f"TIE-CATCH-{k.upper()}"))
    for i, (label, xyz) in enumerate(res["benches"], 1):
        lines.append(Line(f"{edge.name} {label} {i}", xyz, "TIE-BENCH"))
    P, F = slope_tin(res)
    res["tin"] = (P, F)
    if len(F):
        from rxlkit.tin import quality, quality_ok
        q = quality(P, F)
        res["tin_ok"] = bool(quality_ok(q))
        if not res["tin_ok"]:
            res["flags"].append(f"The slope TIN failed the TIN checks ({q}); use the catch line instead.")
    exact_volumes(res)
    write_lines_dxf(paths["dxf"], lines, meshes=[("TIE-SLOPE", P, F)] if len(F) else [])
    write_lines_landxml(paths["lines"], lines)
    if len(F):
        write_surfaces(paths["tin"], [Surface(f"{edge.name} tie slope", P, F,
                                              desc=f"surfpatch tie, {res['side']} side")])
    else:
        paths.pop("tin")
    write_csv(paths["csv"], res)
    write_pdf(paths["pdf"], res)
    return paths


def run(config, out_dir, name=None):
    """Solve and write everything. Returns (summary, {kind: path}, res)."""
    res = solve(config)
    cfg = res["cfg"]
    stem = name or cfg.get("name") or f"{res['edge'].name} tie"
    stem = re.sub(r'[<>:"/\\|?*]', "_", stem)
    paths = write_outputs(res, out_dir, stem)
    from .volreport import _resolve_path, add_header_footer, load_site
    site, site_dir = load_site(cfg["_base"])
    logo = _resolve_path(cfg["logo"], cfg["_base"]) if "logo" in cfg else _resolve_path(site.get("logo"), site_dir)
    add_header_footer(paths["pdf"], logo_path=logo, project=cfg.get("project") or site.get("project", ""))
    return summary(res), paths, res


# ---------------------------------------------------------------- PDF

CUT_C, FILL_C, EDGE_C, LIMIT_C = "#C2410C", "#15803D", "#1B365D", "#64748B"


def _contour_interval(zrange):
    for iv in (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        if zrange / iv <= 40:
            return iv
    return 50.0


def write_pdf(path, res):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf:
        _plan_page(pdf, res)
        _chart_pages(pdf, res)
        _section_pages(pdf, res)


def _title(ax, res, suffix=""):
    from .stocheck import NAVY, INK, _text
    cfg = res["cfg"]
    _text(ax, 0.5, 10.50, (cfg.get("title") or f"Slope Tie: {res['edge'].name}") + suffix, 13.0, NAVY, "bold")
    if cfg.get("subtitle"):
        _text(ax, 0.5, 10.22, cfg["subtitle"], 8.6, INK, "bold")
    ax.plot([0.5, 16.5], [10.0, 10.0], color=NAVY, lw=1.4)


def _rules_text(res):
    seen = []
    seg = res["seg"]
    for c0, L, pc, pf in zip(seg["ch0"], seg["L"], seg["cut"], seg["fill"]):
        t = f"cut {pc.text() if pc else 'none'}; fill {pf.text() if pf else 'none'}"
        if seen and seen[-1][2] == t:
            seen[-1][1] = c0 + L
        else:
            seen.append([c0, c0 + L, t])
    if len(seen) == 1:
        return [seen[0][2]]
    return [f"{_sta(res, a)} to {_sta(res, b)}: {t}" for a, b, t in seen]


def _plan_page(pdf, res):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    from .maputil import coord_grid, north_arrow, scale_bar
    from .stocheck import INK, NAVY, PAGE_H, PAGE_W, SLATE, _notes_and_signature, _page_axes, _text
    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    ax0 = _page_axes(fig)
    _title(ax0, res)
    g = res["grid"]
    ax = fig.add_axes([0.75 / PAGE_W, 0.95 / PAGE_H, 10.35 / PAGE_W, 8.85 / PAGE_H])
    comp = res["comp"]
    edge = res["edge"].ring()
    pts = [edge[:, [1, 0]]] + [x[:, [1, 0]] for _, x in res["catch"]]
    if comp.any():
        jj, ii = np.nonzero(comp)
        pts.append(np.c_[g["x"][ii], g["y"][jj]])
    allp = np.vstack(pts)
    lo, hi = allp.min(0), allp.max(0)
    pad = max(3.0, 0.08 * float(max(hi - lo)))
    lo, hi = lo - pad, hi + pad
    # fit the 10.6 x 9.2 in box
    w, h = hi - lo
    box = 10.35 / 8.85
    if w / h < box:
        cx = (lo[0] + hi[0]) / 2
        lo[0], hi[0] = cx - h * box / 2, cx + h * box / 2
    else:
        cy = (lo[1] + hi[1]) / 2
        lo[1], hi[1] = cy - w / box / 2, cy + w / box / 2
    G = res["G"]
    if np.isfinite(G).any():
        iv = _contour_interval(float(np.nanmax(G) - np.nanmin(G)))
        lv = np.arange(math.floor(np.nanmin(G) / iv) * iv, np.nanmax(G) + iv, iv)
        if len(lv) > 1:
            cs = ax.contour(g["x"], g["y"], np.ma.masked_invalid(G), levels=lv, colors="#A0AEC0", linewidths=0.35)
            ax.clabel(cs, cs.levels[::max(1, len(cs.levels) // 10)], fontsize=5, fmt="%.1f", colors="#718096")
    K = np.ma.masked_where(res["kind"] == 0, res["kind"])
    ax.pcolormesh(g["x"], g["y"], K, cmap=ListedColormap([FILL_C, "white", CUT_C]), vmin=-1.5, vmax=1.5,
                  alpha=0.28, shading="nearest", rasterized=True, linewidth=0)
    if res["limit"] is not None:
        L = np.vstack([res["limit"], res["limit"][:1]])
        ax.plot(L[:, 0], L[:, 1], color=LIMIT_C, lw=1.0, ls=(0, (6, 3)), label="Plan limit")
    for k, xyz in res["catch"]:
        ax.plot(xyz[:, 1], xyz[:, 0], color=CUT_C if k == "cut" else FILL_C, lw=1.3)
    for _, xyz in res["benches"]:
        ax.plot(xyz[:, 1], xyz[:, 0], color="#92400E", lw=0.6, ls=(0, (4, 2)))
    ax.plot(edge[:, 1], edge[:, 0], color=EDGE_C, lw=2.0)
    for r in res["stations"]:
        nx_, ny_ = r["nrm"]
        ax.plot([r["e"] - 0.6 * nx_, r["e"]], [r["n"] - 0.6 * ny_, r["n"]], color=EDGE_C, lw=0.8)
        lab = _sta(res, r["ch"])
        gap = 3.5 + 1.55 * len(lab)                   # points: half the label plus a gap, along -normal
        ax.annotate(lab, (r["e"], r["n"]), xytext=(-nx_ * gap, -ny_ * gap), textcoords="offset points",
                    fontsize=5.6, color=EDGE_C, ha="center", va="center",
                    rotation=(math.degrees(math.atan2(ny_, nx_)) + 90) % 180 - 90)
        if r.get("e_c") is not None:
            ax.plot([r["e"], r["e_c"]], [r["n"], r["n_c"]], color=SLATE, lw=0.45, ls=":")
            ax.plot(r["e_c"], r["n_c"], "o", ms=2.2, color=CUT_C if r["kind"] == "cut" else FILL_C)
        else:
            ax.plot(r["e"] + 1.5 * nx_, r["n"] + 1.5 * ny_, "x", ms=5, color="#DC2626", mew=1.2)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    coord_grid(ax)
    north_arrow(ax)
    scale_bar(ax, corner="lower right")
    # legend
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hd = [Line2D([], [], color=EDGE_C, lw=2.0, label=f"Edge {res['edge'].name}"),
          Line2D([], [], color=CUT_C, lw=1.3, label="Catch line, cut"),
          Line2D([], [], color=FILL_C, lw=1.3, label="Catch line, fill"),
          Patch(fc=CUT_C, alpha=0.28, label="Cut slope"), Patch(fc=FILL_C, alpha=0.28, label="Fill slope"),
          Line2D([], [], color="#A0AEC0", lw=0.6, label="Ground contours")]
    if res["benches"]:
        hd.append(Line2D([], [], color="#92400E", lw=0.6, ls=(0, (4, 2)), label="Bench lines"))
    if res["limit"] is not None:
        hd.append(Line2D([], [], color=LIMIT_C, lw=1.0, ls=(0, (6, 3)), label="Plan limit"))
    if any(r["status"] != "tied" for r in res["stations"]):
        hd.append(Line2D([], [], color="#DC2626", marker="x", lw=0, label="No tie (see list)"))
    ax.legend(handles=hd, loc="upper left", fontsize=6.2, framealpha=0.9)
    # right panel
    sm = summary(res)
    cfg = res["cfg"]
    x0, y = 11.45, 9.75
    _text(ax0, x0, y, "Inputs", 8.4, NAVY, "bold")
    y -= 0.24
    items = [("Edge", f"{res['edge'].name} ({res['edge'].source}), {sm['edge_length']:.2f} m"),
             ("Ground", os.path.basename(str(cfg.get("ground")))),
             ("Side", {"left": "left of the edge direction", "right": "right of the edge direction",
                       "out": "outside the closed edge", "in": "inside the closed edge"}[res["side"]]),
             ("Grid", f"{g['step']:g} m; max reach {g['M']:g} m")]
    if cfg.get("limit"):
        items.append(("Plan limit", os.path.basename(str(cfg["limit"]))))
    for k, v in items:
        _text(ax0, x0, y, k, 7.0, SLATE, "bold")
        _text(ax0, x0 + 1.05, y, v, 7.0, INK)
        y -= 0.19
    _text(ax0, x0, y, "Slopes", 7.0, SLATE, "bold")
    for t in _rules_text(res):
        _text(ax0, x0 + 1.05, y, t, 7.0, INK)
        y -= 0.19
    y -= 0.12
    _text(ax0, x0, y, "Results", 8.4, NAVY, "bold")
    y -= 0.24
    for k, v in [("Stations tied", f"{sm['tied']} of {sm['stations']} (every {float(cfg.get('report_step', 10)):g} m)"),
                 ("Widest slope", f"{sm['max_offset']:.2f} m from the edge"),
                 ("Highest cut", f"{sm['max_cut_height']:.2f} m"),
                 ("Deepest fill", f"{sm['max_fill_height']:.2f} m"),
                 ("Catch line", f"{sm['catch_length']:.1f} m"),
                 ("Slope area", f"{sm['area_m2']:.1f} m² (plan)"),
                 ("Cut volume", f"{sm['cut_m3'] + 0:.1f} m³"),
                 ("Fill volume", f"{sm['fill_m3'] + 0:.1f} m³"),
                 ("Volumes by", sm["volume_method"])]:
        _text(ax0, x0, y, k, 7.0, SLATE, "bold")
        _text(ax0, x0 + 1.05, y, v, 7.0, INK)
        y -= 0.19
    y -= 0.12
    _text(ax0, x0, y, "To check" if sm["flags"] else "To check: nothing flagged", 8.4, NAVY, "bold")
    y -= 0.22
    import textwrap
    for f in sm["flags"][:14]:
        for j, part in enumerate(textwrap.wrap(f, 82)):
            _text(ax0, x0 + (0 if j == 0 else 0.15), y, ("- " if j == 0 else "") + part, 6.6, "#B91C1C")
            y -= 0.16
    if len(sm["flags"]) > 14:
        _text(ax0, x0, y, f"... and {len(sm['flags']) - 14} more (stations CSV)", 6.6, "#B91C1C")
        y -= 0.16
    notes = ["The slope is the true slope from every point of the edge: in cut the lowest surface rising at the "
             "slope, in fill the highest falling at it. Outside corners are rounded (cones); inside corners meet "
             "without folding over.",
             "Volumes are between the ground and the slope only (edge to catch line). The catch line is good to "
             "about a hundredth of the grid size."] + list(cfg.get("notes") or [])
    y = min(y - 0.15, 4.2)
    _text(ax0, x0, y, "Notes", 7.3, NAVY, "bold")
    y -= 0.18
    for k, line in enumerate(notes):
        for j, part in enumerate(textwrap.wrap(f"{k + 1}. {line}", 95, subsequent_indent="   ")):
            _text(ax0, x0, y, part, 6.5, SLATE)
            y -= 0.14
    _notes_and_signature(ax0, dict(cfg, notes=[]), 1.85, x0=x0, x1=16.5)
    pdf.savefig(fig)
    plt.close(fig)


def _chart_pages(pdf, res):
    import matplotlib.pyplot as plt

    from .stocheck import NAVY, PAGE_H, PAGE_W, _page_axes, _text
    from .rocksupport import _table
    rows = res["stations"]
    s0 = float(res["cfg"].get("start_station", 0.0))
    st = np.array([s0 + r["ch"] for r in rows])
    off = np.array([np.nan if r["offset"] is None or r["status"] != "tied" else r["offset"] for r in rows])
    hgt = np.array([np.nan if r["height"] is None else r["height"] for r in rows])
    cols = [("Station", 0.8, "right"), ("Edge Z", 0.75, "right"), ("Slope", 1.3, "left"), ("Kind", 0.6, "left"),
            ("Offset", 0.7, "right"), ("Catch Z", 0.75, "right"), ("Height", 0.7, "right"),
            ("Status", 4.1, "left")]
    trows = []
    for r in rows:
        f = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"
        slope = fmt_slope(r["rule"][0] if r["kind"] != "fill" else r["rule"][1])
        trows.append([_sta(res, r["ch"]), f(r["z"], 3), slope, r["kind"] or "-", f(r["offset"]), f(r["zc"], 3),
                      f(r["height"]), r["status"]])
    per_first, per = 26, 40
    chunks = [trows[:per_first]] + [trows[i:i + per] for i in range(per_first, len(trows), per)]
    for pi, chunk in enumerate(chunks):
        fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        ax0 = _page_axes(fig)
        _title(ax0, res, " - along the edge" if pi == 0 else f" - stations (cont. {pi + 1})")
        top = 9.75
        if pi == 0:
            a1 = fig.add_axes([0.9 / PAGE_W, 7.1 / PAGE_H, 15.4 / PAGE_W, 2.45 / PAGE_H])
            a1.plot(st, off, "-o", ms=2.5, lw=1.0, color=NAVY)
            a1.set_ylabel("Catch offset (m)", fontsize=7)
            a2 = fig.add_axes([0.9 / PAGE_W, 4.45 / PAGE_H, 15.4 / PAGE_W, 2.45 / PAGE_H], sharex=a1)
            a2.axhline(0, color="#718096", lw=0.6)
            a2.bar(st, np.nan_to_num(hgt), width=max(np.diff(st).min() * 0.25 if len(st) > 1 else 1, 0.2),
                   color=[CUT_C if h > 0 else FILL_C for h in np.nan_to_num(hgt)])
            a2.set_ylabel("Slope height (m)\n+ cut, - fill", fontsize=7)
            from rxlkit.stations import fmt_sta
            for a in (a1, a2):
                a.grid(True, color="#E2E8F0", lw=0.5)
                a.tick_params(labelsize=6.5)
            a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt_sta(v, 0)))
            plt.setp(a1.get_xticklabels(), visible=False)
            bad = ~np.isfinite(off)
            for s_, b in zip(st, bad):
                if b:
                    a1.axvline(s_, color="#DC2626", lw=0.8, ls="--")
            top = 4.05
        _text(ax0, 0.9, top + 0.08, "Stations", 8.0, NAVY, "bold")
        _table(ax0, cols, chunk, 0.9, top - 0.05)
        pdf.savefig(fig)
        plt.close(fig)


def _section_pages(pdf, res):
    import matplotlib.pyplot as plt

    from .stocheck import NAVY, PAGE_H, PAGE_W, _page_axes, _text
    rows = res["stations"]
    if not rows:
        return
    nmax = int(res["cfg"].get("sections", 12))
    if len(rows) > nmax:
        idx = np.unique(np.round(np.linspace(0, len(rows) - 1, nmax)).astype(int))
        rows = [rows[i] for i in idx]
    g = res["grid"]
    per = 12
    for p0 in range(0, len(rows), per):
        fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        ax0 = _page_axes(fig)
        _title(ax0, res, " - sections square to the edge")
        _text(ax0, 0.5, 9.8, "Looking along the edge; offset from the edge, true scale (1:1). Grey = ground, "
                             "blue = edge, orange / green = cut / fill slope to the catch point.", 7.0, NAVY)
        for k, r in enumerate(rows[p0:p0 + per]):
            cx, cy = k % 4, k // 4
            a = fig.add_axes([(0.6 + cx * 4.05) / PAGE_W, (6.75 - cy * 3.0) / PAGE_H, 3.6 / PAGE_W, 2.45 / PAGE_H])
            reach = (r["offset"] if r["offset"] is not None else g["M"] / 2) + 3.0
            t = np.arange(-2.0, reach, g["step"] / 2)
            x = r["e"] + t * r["nrm"][0]
            y = r["n"] + t * r["nrm"][1]
            zg = res["sampler"](x, y)
            zf = _sample(res["final"], g, x, y)
            zf = np.where(np.isfinite(zf) & (t >= 0), zf, np.nan)
            if r["offset"] is not None:
                zf = np.where(t <= r["offset"] + 1e-9, zf, np.nan)
            a.plot(t, zg, color="#718096", lw=1.0)
            col = CUT_C if r["kind"] == "cut" else FILL_C
            tt = np.r_[0.0, t[(t > 0) & np.isfinite(zf)]]
            zz = np.r_[r["z"], zf[(t > 0) & np.isfinite(zf)]]
            if r["offset"] is not None and r["zc"] is not None:
                tt, zz = np.r_[tt, r["offset"]], np.r_[zz, r["zc"]]
            a.plot(tt, zz, color=col, lw=1.4)
            a.plot(0, r["z"], "o", ms=4, color=EDGE_C)
            if r["offset"] is not None and r["zc"] is not None:
                a.plot(r["offset"], r["zc"], "o", ms=3.5, color=col)
            a.set_aspect("equal", adjustable="datalim")
            a.grid(True, color="#E2E8F0", lw=0.5)
            a.tick_params(labelsize=5.8)
            head = f"{_sta(res, r['ch'])}"
            if r["status"] == "tied":
                head += f"  {r['kind']}  off {r['offset']:.2f}  H {r['height']:+.2f}"
            else:
                head += f"  {r['status']}"
            a.set_title(head, fontsize=6.8, color=NAVY if r["status"] == "tied" else "#B91C1C", loc="left")
        pdf.savefig(fig)
        plt.close(fig)
