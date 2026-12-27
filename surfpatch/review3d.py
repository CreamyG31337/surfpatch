"""One interactive 3D page for reviewing fill lifts: every report's top, bottom and boundary as issued, the shots behind
them, a section anywhere, and a list of spots worth a look. Reads the same job files as `volreport`, so the surfaces
and volumes are the reported ones.

    python -m surfpatch review3d CONFIG.json --out page.html

Config (JSON, paths relative to it):
  title, subtitle     page heading
  alignment           .rxl (default: the first job's)
  jobs                [{"file": "sdb_volreport.json", "reports": [names, default all]}, ...] in placement order
                      or {"multilift": "stack.json", "field": {volreport's field section}, "sources": {lift name: [[day, code], ...]}}
                      for the lifts of a `multilift` config (each needs its own bottom and boundary)
  concrete            report names drawn grey as concrete, not listed as fill lifts
  order               report names in placement order (default: as listed)
  lines               [{"label", "dxf", "margin": 3}] 3D polylines near the fill, such as ducts
  overrides           {report name: {"title", "when" (text), "note"}}
  design              [{"from", "to", "label", "shape": "box", "w", "h", "top", "cx"} | {"shape": "circles", "d", "x", "z"}], heights from the
                      alignment profile, swept along it
  blocks              [{"label", "footprint_dxf", "bottom", "top"}] concrete with vertical sides (vaults), elevations
  ground              {"laz", "ortho", "date", "half_width": 12, "cell": 0.5, "pixel": 0.08} drone ground with its photo
  checks              limits, see CHECKS
  history_names       {report name here: name it was issued under}, for `fillhistory add`
"""
import base64
import datetime
import hashlib
import io as _io
import json
import os
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

from rxlkit.roadxml import Corridor

from . import compare, fielddata, io, isopach, volreport

WEB = Path(__file__).resolve().parent / "web"
CHECKS = {
    "cell": 0.1,            # m, grid the checks run on
    "cut": 0.03,            # m the fill top may be below the bottom before it is listed
    "overlap": 0.05,        # m this bottom may differ from the earlier report's top
    "far_shot": 3.0,        # m from the nearest top shot
    "off_surface": 0.03,    # m a shot may be off the reported top
    "spike": 0.15,          # m a shot may stand out from its neighbours
    "min_area": 0.5,        # m2, smaller patches are not listed
    "uncounted": 3.0,       # m2 surveyed outside the boundary
    "drone": 0.15,          # m the drone may differ from the last lift
    "max_lift": None,       # m, thickest a single lift may be (None = not checked)
}


def _b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def lift_mesh(Pb, Fb, Pt, Ft, boundary, off):
    """The reported fill as pieces on which top and bottom are both flat: (vertices (n, 4) = e, n, top z, bottom z in
    local coordinates, triangles (m, 3)). The sum of area x mean depth is the reported fill minus cut."""
    bnd = shapely.Polygon(np.asarray(boundary, float)[:, :2] - off[:2])
    if not bnd.is_valid:
        bnd = bnd.buffer(0)
    Tt, At = isopach._triangles(Pt, Ft, off)
    Tb, Ab = isopach._triangles(Pb, Fb, off)
    Tt, k = isopach._clip_boundary(Tt, bnd)
    At = At[k]
    T, ia, ib = isopach.overlay(Tt, Tb)
    zt, zb = isopach._at(At[ia], T) - off[2], isopach._at(Ab[ib], T) - off[2]
    V = np.c_[T.reshape(-1, 2), zt.ravel(), zb.ravel()]
    _, first, inv = np.unique(np.round(V * 1000).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    F = inv.reshape(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V[first], F


def walls(boundary, st, sb, off, step=0.25):
    """Sides of the fill body: boundary points (n, 4) = e, n, top, bottom; a new ring piece starts after a NaN row."""
    ring = shapely.Polygon(np.asarray(boundary, float)[:, :2])
    if not ring.is_valid:
        ring = ring.buffer(0)
    out = []
    for g in getattr(ring, "geoms", [ring]):
        for r in [g.exterior, *g.interiors]:
            c = np.asarray(shapely.segmentize(r, step).coords)
            inner = np.asarray(shapely.get_coordinates(shapely.shortest_line(shapely.points(c), g.buffer(-0.004)))).reshape(-1, 2, 2)[:, 1] if not g.buffer(-0.004).is_empty else c
            zt, zb = st(inner[:, 0], inner[:, 1]) - off[2], sb(inner[:, 0], inner[:, 1]) - off[2]
            q = np.c_[c - off[:2], zt, zb]
            q[~np.isfinite(q[:, 2:]).all(axis=1)] = np.nan
            out += [q, np.full((1, 4), np.nan)]
    return np.vstack(out)


def edges(P, F, off):
    """Unique triangle edges as (n, 2) indices plus the points in local e, n, z."""
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    return np.c_[P[:, 1] - off[0], P[:, 0] - off[1], P[:, 2] - off[2]], np.unique(E, axis=0)


def top_shots(field, specs, corridor, s0, s1, reach=12.0):
    """Every shot in the field files behind a top surface: (names, codes, points, wanted code?)."""
    if field is None:
        return [], [], np.zeros((0, 3)), np.zeros(0, bool)
    names, codes, pts, want = [], [], [], []
    codes_by_file = {}
    for day, code in specs:
        for f, _ in field.matching_files(day):
            codes_by_file.setdefault(f, set()).add(str(code).strip().upper())
    for f, wanted in codes_by_file.items():
        sh = io.read_shots(f, order=field.order)
        if not any(c.strip().upper() in wanted for c in sh.code):
            continue
        s, o = corridor.alignment.station_offset(sh.points[:, 0], sh.points[:, 1])
        for i in np.flatnonzero((s > s0 - 6) & (s < s1 + 6) & (np.abs(o) < reach)):
            names.append(sh.name[i]); codes.append(sh.code[i]); pts.append(sh.points[i]); want.append(sh.code[i].strip().upper() in wanted)
    return names, codes, np.array(pts, float).reshape(-1, 3), np.array(want, bool)


def _clusters(mask, cell, min_area):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() * cell * cell >= min_area:
            yield m


def spikes(P, limit, reach=6.0):
    """Shots that stand out from the plane through their nearest neighbours: [(index, height above it)]."""
    out = []
    if len(P) < 8:
        return out
    tree = cKDTree(P[:, :2])
    for i, p in enumerate(P):
        d, k = tree.query(p[:2], k=min(9, len(P)))
        k = k[(k != i) & (d > 0.05) & (d < reach)]
        if len(k) < 5:
            continue
        Q = P[k] - p
        A = np.c_[Q[:, :2], np.ones(len(k))]
        w = 1.0 / np.maximum(np.hypot(Q[:, 0], Q[:, 1]), 0.3)
        c, *_ = np.linalg.lstsq(A * w[:, None], Q[:, 2] * w, rcond=None)
        rest = np.abs(A @ c - Q[:, 2])
        ang = np.sort(np.arctan2(Q[:, 1], Q[:, 0]))                      # only judge shots with neighbours all round
        gap = np.max(np.r_[np.diff(ang), 2 * np.pi - (ang[-1] - ang[0])])
        if gap < np.pi * 0.95 and abs(c[2]) > limit and abs(c[2]) > 3 * np.median(rest):
            out.append((i, -float(c[2])))
    return out


def find_issues(lifts, corridor, lim, ground=None, only=None):
    """Spots a reviewer should look at (`only`: list them for these lift numbers, the rest just count as already placed). Each: lift index, kind, severity (2 look first, 1 look, 0 for information), text, position."""
    out, cell = [], lim["cell"]
    lo = np.floor(np.min([l["bnd"].min(axis=0) for l in lifts], axis=0)) - 1
    hi = np.ceil(np.max([l["bnd"].max(axis=0) for l in lifts], axis=0)) + 1
    nx, ny = np.ceil((hi - lo) / cell).astype(int)
    E, N = lo[0] + (np.arange(nx) + .5) * cell, lo[1] + (np.arange(ny) + .5) * cell
    EE, NN = np.meshgrid(E, N)
    run, src = np.full(EE.shape, np.nan), np.full(EE.shape, -1)            # highest top reported so far, and which lift it is

    def add(i, kind, sev, text, m=None, at=None, z=None, size=None, vol=0.0, prev=None):
        if at is None:
            j, k = np.nonzero(m)
            c = np.argmin((j - j.mean()) ** 2 + (k - k.mean()) ** 2)       # a cell of the patch, not a hole in the middle of it
            at = (EE[j[c], k[c]], NN[j[c], k[c]])
            z = float(z[j[c], k[c]]) if z is not None else None
            size = float(np.hypot(np.ptp(j), np.ptp(k)) * cell)
        s, o = corridor.alignment.station_offset(np.array([at[1]]), np.array([at[0]]))
        out.append(dict(lift=i, kind=kind, sev=sev, text=text, e=float(at[0]), n=float(at[1]), z=z, sta=float(s[0]), off=float(o[0]), size=size or 2.0, vol=float(vol), prev=prev))

    for i, l in enumerate(lifts):
        x0, y0 = ((l["bnd"].min(axis=0) - lo) / cell).astype(int) - 1
        x1, y1 = ((l["bnd"].max(axis=0) - lo) / cell).astype(int) + 2
        w = np.s_[max(y0, 0):y1, max(x0, 0):x1]
        e, n = EE[w].ravel(), NN[w].ravel()
        ins = compare.inside(l["bnd"], e, n)
        zt, zb = np.full(EE.shape, np.nan), np.full(EE.shape, np.nan)
        a, b = np.full(e.shape, np.nan), np.full(e.shape, np.nan)
        a[ins], b[ins] = l["st"](e[ins], n[ins]), l["sb"](e[ins], n[ins])
        zt[w], zb[w] = a.reshape(EE[w].shape), b.reshape(EE[w].shape)
        d = zt - zb
        if l["concrete"] or (only is not None and i not in only):
            k = np.isfinite(zt)
            run[k], src[k] = np.fmax(zt[k], zb[k]), i
            continue
        for m in _clusters(d < -lim["cut"], cell, lim["min_area"]):
            v = -d[m].sum() * cell * cell
            add(i, "Top below bottom", 2 if v > 0.2 or -d[m].min() > 0.15 else 1, f"Top is up to {-d[m].min():.2f} m below the bottom over {m.sum() * cell * cell:.1f} m². {v:.2f} m³ shows as cut. Either it was dug or graded down there, or a surface is off, often where the top runs under a trench wall past the last shot.", m, z=zt, vol=v)
        gap = np.where(np.isfinite(run) & np.isfinite(zb), zb - run, np.nan)
        for sgn, kind in ((-1, "Starts inside earlier fill"), (1, "Gap below this lift")):
            for m in _clusters(sgn * gap > lim["overlap"], cell, lim["min_area"]):
                v = abs(gap[m].sum()) * cell * cell
                ip = int(np.bincount(src[m].astype(int)).argmax())
                prev = lifts[ip]["title"]
                if sgn < 0:
                    t = f"Bottom is up to {-gap[m].min():.2f} m below what was already there ({prev}) over {m.sum() * cell * cell:.1f} m². {v:.2f} m³ is counted twice, unless it was dug or graded down first."
                else:
                    t = f"Bottom is up to {gap[m].max():.2f} m above the last reported top ({prev}) over {m.sum() * cell * cell:.1f} m². {v:.2f} m³ in between is in no report shown here."
                add(i, kind, 2 if v > 0.3 else 1, t, m, z=zb, vol=v, prev=ip)
        if len(l["used"]):
            dist = cKDTree(l["used"][:, [1, 0]]).query(np.c_[EE[w].ravel(), NN[w].ravel()])[0].reshape(EE[w].shape)
            far = np.zeros(EE.shape, bool); far[w] = np.isfinite(d[w]) & (dist > lim["far_shot"])
            for m in _clusters(far, cell, lim["min_area"]):
                add(i, "Far from any shot", 1, f"{m.sum() * cell * cell:.1f} m² is more than {lim['far_shot']:g} m from the nearest top shot. The surface there is only a straight line between shots.", m, z=zt)
        for q, h in spikes(l["used"][:, [1, 0, 2]], lim["spike"]):
            p = l["used"][q]
            add(i, "Shot stands out", 1, f"Shot {l['used_names'][q]} is {abs(h):.2f} m {'above' if h > 0 else 'below'} the shots around it.", at=(p[1], p[0]), z=float(p[2]))
        if len(l["used"]):
            r = l["used"][:, 2] - l["st"](l["used"][:, 1], l["used"][:, 0])
            for q in np.flatnonzero(np.abs(np.nan_to_num(r)) > lim["off_surface"]):
                p = l["used"][q]
                add(i, "Shot not on the surface", 1, f"Shot {l['used_names'][q]} is {abs(r[q]):.2f} m {'above' if r[q] > 0 else 'below'} the reported top.", at=(p[1], p[0]), z=float(p[2]))
        if l["uncounted"] > lim["uncounted"] and len(l["used"]):
            c = l["unc_at"]
            add(i, "Surveyed, not counted", 0, f"{l['uncounted']:.0f} m² of the surveyed top is outside the report boundary.", at=c, size=6.0)
        if lim["max_lift"]:
            for m in _clusters(d > lim["max_lift"], cell, lim["min_area"]):
                add(i, "Thick lift", 1, f"Up to {d[m].max():.2f} m thick over {m.sum() * cell * cell:.1f} m² (limit {lim['max_lift']:g} m).", m, z=zt)
        k = np.isfinite(zt)
        run[k], src[k] = np.fmax(zt[k], zb[k]), i                          # where the top dips under the bottom, the bottom is what is there
    if ground is not None:
        k = np.isfinite(run)
        g = np.full(EE.shape, np.nan); g[k] = ground(EE[k], NN[k])
        ilast = max(i for i, l in enumerate(lifts) if not l["concrete"])
        last = lifts[ilast]
        m0 = src == ilast
        med = float(np.nanmedian((g - run)[m0])) if np.isfinite((g - run)[m0]).any() else 0.0
        for m in _clusters(m0 & (np.abs(g - run - med) > lim["drone"]), cell, max(lim["min_area"], 1.0)):
            t = (g - run - med)[m]
            t = t[np.argmax(np.abs(t))]
            add(ilast, "Drone disagrees", 1, f"The drone is {abs(t):.2f} m {'above' if t > 0 else 'below'} {last['title']} over {m.sum() * cell * cell:.1f} m² (after its usual {med:+.2f} m difference). Could be something parked on it, water or later work.", m, z=run)
    out.sort(key=lambda q: (-q["sev"], -q["vol"], q["lift"], q["sta"]))          # biggest first
    return out


def sweep(d, corridor, off, step=0.5):
    """A design shape swept along the alignment as (points e, n, z; triangles)."""
    al, pr = corridor.alignment, corridor.profile
    s0, s1 = float(d["from"]), float(d["to"])
    S = np.unique(np.r_[np.arange(s0, s1, step), s1])
    rings = []
    if d.get("shape", "box") == "box":
        c, w, t = float(d.get("cx", 0)), float(d["w"]) / 2, float(d.get("top", 0))
        rings.append([(c - w, t), (c + w, t), (c + w, t - float(d["h"])), (c - w, t - float(d["h"]))])
    else:
        a = np.arange(8) * np.pi / 4
        r = float(d["d"]) / 2
        rings += [list(zip(x + r * np.cos(a), z + r * np.sin(a))) for x in d["x"] for z in d["z"]]
    P, F = [], []
    for ring in rings:
        k, base = len(ring), sum(len(p) for p in P)
        for s in S:
            n, e = al.point(float(s), np.array([o for o, _ in ring]))
            P.append(np.c_[e - off[0], n - off[1], np.array([z for _, z in ring]) + float(pr.elevation(s)) - off[2]])
        for i in range(len(S) - 1):
            for j in range(k):
                a, b, c, q = base + i * k + j, base + i * k + (j + 1) % k, base + (i + 1) * k + j, base + (i + 1) * k + (j + 1) % k
                F += [(a, b, q), (a, q, c)]
        for i in (0, len(S) - 1):
            F += [(base + i * k, base + i * k + j, base + i * k + j + 1) for j in range(1, k - 1)]
    return np.vstack(P), np.array(F)


def block(ring, z0, z1, off):
    p = shapely.geometry.polygon.orient(shapely.Polygon(np.asarray(ring, float)[:, :2]), 1.0)
    c = np.asarray(p.exterior.coords)[:-1] - off[:2]
    k = len(c)
    P = np.vstack([np.c_[c, np.full(k, z - off[2])] for z in (z0, z1)])
    F = [t for j in range(k) for t in ((j, (j + 1) % k, k + (j + 1) % k), (j, k + (j + 1) % k, k + j))]
    tri = shapely.constrained_delaunay_triangles(shapely.Polygon(c))
    tree = cKDTree(c)
    for g in tri.geoms:
        q = tree.query(np.asarray(g.exterior.coords)[:3])[1]
        F += [tuple(q[::-1]), tuple(q + k)]
    return P, np.array(F)


def drone_ground(cfg, base, corridor, s0, s1, off, cache_dir):
    """Ground grid within half_width of the alignment and the photo under it. Returns (mesh dict, sampler)."""
    import rasterio
    from PIL import Image
    from rasterio.windows import from_bounds
    from scipy.interpolate import RegularGridInterpolator
    half, cell, pix = float(cfg.get("half_width", 12)), float(cfg.get("cell", 0.5)), float(cfg.get("pixel", 0.08))
    S = np.arange(s0 - half, s1 + half + 1, 1.0)
    c = np.array([np.ravel(corridor.alignment.point(float(s), np.zeros(1))) for s in np.unique(np.clip(S, s0, s1))])
    line = shapely.LineString(c[:, ::-1])
    zone = line.buffer(half)
    b = np.r_[np.floor(np.array(zone.bounds[:2]) - 1), np.ceil(np.array(zone.bounds[2:]) + 1)]
    laz = volreport._resolve_path(cfg["laz"], base, "ground.laz")
    key = hashlib.md5(f"{laz}|{os.path.getmtime(laz)}|{b}|{cell}".encode()).hexdigest()[:12]
    npz = Path(cache_dir) / f"ground_{key}.npz"
    nx, ny = np.ceil((b[2:] - b[:2]) / cell).astype(int)
    if npz.exists():
        Z = np.load(npz)["Z"]
    else:
        got = io.clip_las(laz, tuple(b))
        if got is None:
            raise ValueError(f"{laz}: no points there (or the file is online-only)")
        x, y, z, c = (np.asarray(q) for q in got)
        k = c == 2 if (c == 2).sum() > 0.2 * len(c) else np.isin(c, (0, 1, 2))
        i = (((y[k] - b[1]) / cell).astype(int).clip(0, ny - 1)) * nx + ((x[k] - b[0]) / cell).astype(int).clip(0, nx - 1)
        o = np.lexsort((z[k], i)); i, zz = i[o], z[k][o]
        u, first, cnt = np.unique(i, return_index=True, return_counts=True)
        Z = np.full(nx * ny, np.nan); Z[u] = zz[first + cnt // 2]           # median height in each cell
        Z = Z.reshape(ny, nx)
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, Z=Z)
    miss = ~np.isfinite(Z)
    dist, (ii, jj) = ndimage.distance_transform_edt(miss, return_indices=True)
    Zf = Z[ii, jj]; Zf[dist * cell > 1.5] = np.nan                           # short gaps only; the rest stays empty
    xc, yc = b[0] + (np.arange(nx) + .5) * cell, b[1] + (np.arange(ny) + .5) * cell
    X, Y = np.meshgrid(xc, yc)
    ok = np.isfinite(Zf) & shapely.contains_xy(zone, X, Y)
    num = np.full(ok.shape, -1); num[ok] = np.arange(ok.sum())
    q = np.stack([num[:-1, :-1], num[:-1, 1:], num[1:, 1:], num[1:, :-1]], -1).reshape(-1, 4)
    q = q[(q >= 0).all(axis=1)]
    P = np.c_[X[ok] - off[0], Y[ok] - off[1], Zf[ok] - off[2]]
    with rasterio.open(volreport._resolve_path(cfg["ortho"], base, "ground.ortho")) as r:
        im = r.read([1, 2, 3], window=from_bounds(*b, r.transform), boundless=True, fill_value=0,
                    out_shape=(3, int((b[3] - b[1]) / pix), int((b[2] - b[0]) / pix)))
    img = Image.fromarray(im.transpose(1, 2, 0))
    mask = Image.new("L", (int(nx), int(ny)))
    mask.putdata([255 if v else 0 for v in ndimage.binary_dilation(ok, iterations=3)[::-1].ravel()])
    img = Image.composite(img, Image.new("RGB", img.size, (90, 90, 90)), mask.resize(img.size))   # plain where the page never shows it
    buf = _io.BytesIO(); img.save(buf, "JPEG", quality=int(cfg.get("quality", 72)))
    uv = np.c_[(X[ok] - b[0]) / (b[2] - b[0]), (Y[ok] - b[1]) / (b[3] - b[1])]
    return dict(v=_b64(np.c_[P, uv], "<f4"), f=_b64(np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), "<u4"), date=cfg.get("date", ""),
                img="data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()), \
        (lambda E, N: RegularGridInterpolator((yc, xc), Zf, bounds_error=False, fill_value=np.nan)(np.c_[np.ravel(N), np.ravel(E)]))


def _from_multilift(entry, base):
    """A `multilift` config as a volreport job, so its lifts go through the same loader."""
    path = volreport._resolve_path(entry["multilift"], base, "jobs.multilift")
    m = json.loads(Path(path).read_text("utf-8-sig"))
    src, reports = entry.get("sources") or {}, []
    for q in m["lifts"]:
        if not (q.get("bottom") and q.get("boundary")):
            raise ValueError(f"{q['name']}: needs its own bottom and boundary in {path}")
        reports.append({"name": q["name"], "kind": "surf2surf", "bottom_xml": q["bottom"], "top_xml": q["surface"], "boundary_dxf": q["boundary"],
                        "top_desc": q.get("top_desc", ""), "bottom_desc": q.get("bottom_desc", ""), "when": q.get("date", ""), "sources": {"top": src.get(q["name"], [])},
                        **({"deduction": entry["deductions"][q["name"]]} if q["name"] in (entry.get("deductions") or {}) else {})})
    return {"_base": str(Path(path).parent), "alignment": m["alignment"], "year": entry.get("year", datetime.date.today().year), "field": entry.get("field"), "reports": reports}


def load_lift(r, year, field, corridor, surfaces, ded_corridor, o=None, concrete=False):
    """One report's surfaces with the shots behind its top, as the checks and the page want it."""
    o = o or {}
    name = r["name"]
    Pb, Fb, Pt, Ft, bnd = surfaces
    iso = isopach.isopach((Pb, Fb), (Pt, Ft), polygon=bnd)
    ded = volreport.deduction_volume(r["deduction"], ded_corridor) if r.get("deduction") else None
    src = (r.get("sources") or {}).get("top") or []
    days = sorted({fielddata.parse_day(d, year)[0] for d, _ in src})
    s = corridor.alignment.station_offset(bnd[:, 1], bnd[:, 0])[0]
    names, codes, pts, want = top_shots(field, src, corridor, s.min(), s.max())
    st = compare.Sampler(Pt, Ft)
    on = want & np.isfinite(st(pts[:, 1], pts[:, 0])) if len(pts) else want
    on = on & (compare.inside(shapely.get_coordinates(shapely.Polygon(bnd[:, :2]).buffer(1.0).exterior), pts[:, 1], pts[:, 0])) if len(pts) else on
    foot = shapely.unary_union(shapely.polygons(Pt[Ft][:, :, [1, 0]]))
    P = shapely.Polygon(bnd[:, :2]); P = P if P.is_valid else P.buffer(0)
    rest = foot.difference(P.buffer(0.02))
    big = max(getattr(rest, "geoms", [rest]), key=lambda g: g.area) if not rest.is_empty else None
    return dict(
        name=name, concrete=concrete, title=o.get("title", name), note=o.get("note", ""), when=o.get("when") or r.get("when") or (" and ".join(fielddata.nice_date(d) for d in days[-2:]) if days else ""),
        bottom=fielddata.readable(r.get("bottom_desc", ""), year), top=fielddata.readable(r.get("top_desc", ""), year),
        fill=float(iso.fill), cut=float(iso.cut), area=float(iso.area_compared), max=float(iso.max_fill), ded=ded and float(ded[0]), ded_text=ded and ded[2],
        s0=float(s.min()), s1=float(s.max()), Pb=Pb, Fb=Fb, Pt=Pt, Ft=Ft, bnd=np.asarray(bnd, float)[:, :2], st=st, sb=compare.Sampler(Pb, Fb),
        shots=(names, codes, pts, on), used=pts[on], used_names=[q for q, k in zip(names, on) if k],
        uncounted=float(rest.area), unc_at=(big.representative_point().x, big.representative_point().y) if big is not None else None)


def load_lifts(cfg, base):
    """Every report in the config, built by volreport's own loader."""
    lifts, corridor = [], None
    for entry in cfg["jobs"]:
        job = _from_multilift(entry, base) if entry.get("multilift") else volreport.load_job(volreport._resolve_path(entry["file"], base, "jobs.file"))
        c = Corridor.load(volreport._resolve_path(job["alignment"], job["_base"], "alignment"))
        if corridor is not None and not cfg.get("alignment") and (abs(corridor.alignment.start - c.alignment.start) > 1e-6 or np.hypot(*(np.ravel(corridor.alignment.at(corridor.alignment.start)[:2]) - np.ravel(c.alignment.at(c.alignment.start)[:2]))) > 0.01):
            raise ValueError(f"{entry.get('file') or entry['multilift']}: is on a different alignment from the others. Set \"alignment\" in the review config to choose one")
        corridor = corridor or (Corridor.load(volreport._resolve_path(cfg["alignment"], base, "alignment")) if cfg.get("alignment") else c)
        year = int(job.get("year", datetime.date.today().year))
        field = fielddata.FieldData(job["field"], year, base_dir=job["_base"]) if job.get("field") else None
        by = {r["name"]: r for r in job["reports"]}
        for name in entry.get("reports") or list(by):
            r = by[name]
            lifts.append(load_lift(r, year, field, corridor, volreport._build_report_surfaces(r, job, c, field), c,
                                   (cfg.get("overrides") or {}).get(name), name in (cfg.get("concrete") or [])))
    if cfg.get("order"):
        rank = {n: i for i, n in enumerate(cfg["order"])}
        if set(rank) != {l["name"] for l in lifts}:
            raise ValueError(f"order: must list every report once, differs on {sorted(set(rank) ^ {l['name'] for l in lifts})}")
        lifts.sort(key=lambda l: rank[l["name"]])
    return lifts, corridor


def with_corners(al, S, turn=0.05):
    """Stations S plus both sides of every sharp bend, so straight lines between them don't cut the corner."""
    def side(s):
        n, e = al.point(float(s), np.array([0.0, 1.0]))
        return np.array([e[1] - e[0], n[1] - n[0]])
    out = list(S)
    for a, b in zip(S, S[1:]):
        A, B = side(a), side(b)
        if A @ B > np.cos(turn):
            continue
        while b - a > 1e-4:                                                 # close in on the bend
            m = (a + b) / 2
            a, b = (m, b) if side(m) @ A > side(m) @ B else (a, m)
        out += [a, b]
    return np.unique(out)


def page(cfg, base, cache_dir):
    lifts, corridor = load_lifts(cfg, base)
    al = corridor.alignment
    allb = np.vstack([l["bnd"] for l in lifts])
    off = np.r_[np.round((allb.min(axis=0) + allb.max(axis=0)) / 2, -1), np.floor(min(np.nanmin(l["Pb"][:, 2]) for l in lifts))]
    s0, s1 = min(l["s0"] for l in lifts), max(l["s1"] for l in lifts)
    ground, sampler = drone_ground(cfg["ground"], base, corridor, s0, s1, off, cache_dir) if cfg.get("ground") else (None, None)
    issues = find_issues(lifts, corridor, {**CHECKS, **(cfg.get("checks") or {})}, sampler)
    L, D, at = [], [], {}
    for i, l in enumerate(lifts):
        V, F = lift_mesh(l["Pb"], l["Fb"], l["Pt"], l["Ft"], l["bnd"], off)
        T = V[F]
        a = 0.5 * np.abs((T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 2, 0] - T[:, 0, 0]) * (T[:, 1, 1] - T[:, 0, 1]))
        net = float((a * (T[:, :, 2] - T[:, :, 3]).mean(axis=1)).sum())
        if abs(net - (l["fill"] - l["cut"])) > 0.02 + 0.001 * l["fill"]:
            raise ValueError(f"{l['name']}: the drawn solid is {net:.2f} m3, the report {l['fill'] - l['cut']:.2f}")
        if l["concrete"]:
            P = np.vstack([V[:, :3], V[:, [0, 1, 3]]])
            W = walls(l["bnd"], l["st"], l["sb"], off)
            ok = np.isfinite(W[:-1]).all(axis=1) & np.isfinite(W[1:]).all(axis=1)
            q = np.flatnonzero(ok) * 2 + len(P)
            P = np.vstack([P, np.nan_to_num(W[:, [0, 1, 2, 0, 1, 3]]).reshape(-1, 3)])
            D.append(dict(label=l["title"], v=_b64(P, "<f4"), f=_b64(np.vstack([F, F[:, ::-1] + len(V), np.c_[q + 1, q + 3, q + 2], np.c_[q + 1, q + 2, q]]), "<u4")))
            continue
        at[i] = len(L)
        tp, te = edges(l["Pt"], l["Ft"], off)
        names, codes, pts, on = l["shots"]
        L.append(dict({k: l[k] for k in ("name", "title", "note", "when", "bottom", "top", "fill", "cut", "area", "max", "ded", "ded_text", "s0", "s1", "uncounted")},
                      v=_b64(V, "<f4"), f=_b64(F, "<u4"), w=_b64(walls(l["bnd"], l["st"], l["sb"], off), "<f4"),
                      tp=_b64(tp, "<f4"), tf=_b64(l["Ft"], "<u4"), te=_b64(te, "<u4"),
                      shots=[[n, c, *(round(float(q), 3) for q in (p[1] - off[0], p[0] - off[1], p[2] - off[2])), int(k)] for n, c, p, k in zip(names, codes, pts, on)]))
    S = with_corners(al, np.unique(np.clip(np.arange(np.floor(s0) - 2, s1 + 2, 0.5), al.start, al.end)))
    n, e = zip(*(al.point(float(s), np.array([0.0, 1.0])) for s in S))
    n, e = np.array(n), np.array(e)
    mid = float(np.median(np.concatenate([l["Pt"][:, 2] for l in lifts]))) - off[2]
    line = np.c_[S, e[:, 0] - off[0], n[:, 0] - off[1], e[:, 1] - e[:, 0], n[:, 1] - n[:, 0], [float(corridor.profile.elevation(s)) - off[2] if corridor.profile else mid for s in S]]
    for d in cfg.get("design") or []:
        P, F = sweep(d, corridor, off)
        D.append(dict(label=d["label"], v=_b64(P, "<f4"), f=_b64(F, "<u4")))
    for d in cfg.get("blocks") or []:
        ring = io.read_boundary(volreport._resolve_path(d["footprint_dxf"], base, "footprint_dxf"))
        P, F = block(ring, float(d["bottom"]), float(d["top"]), off)
        D.append(dict(label=d["label"], v=_b64(P, "<f4"), f=_b64(F, "<u4")))
    X = []
    for d in cfg.get("lines") or []:
        m = float(d.get("margin", 3))
        zone = shapely.box(*(allb.min(axis=0) - m), *(allb.max(axis=0) + m))
        seg = []
        for _, P in io.read_polylines_3d(volreport._resolve_path(d["dxf"], base, "lines.dxf")):
            a, b = P[:-1], P[1:]
            k = shapely.contains_xy(zone, a[:, 1], a[:, 0]) & shapely.contains_xy(zone, b[:, 1], b[:, 0]) & (a[:, 2] != 0) & (b[:, 2] != 0)
            seg.append(np.stack([a[k], b[k]], axis=1))
        X.append(dict(label=d["label"], v=_b64(np.concatenate(seg).reshape(-1, 3)[:, [1, 0, 2]] - off, "<f4")))
    half = max(7.0, float(np.ceil(max(np.abs(al.station_offset(l["bnd"][:, 1], l["bnd"][:, 0])[1]).max() for l in lifts) + 1)))
    for q in issues:
        q["lift"] = at[q["lift"]]
        q["e"], q["n"], q["z"] = q["e"] - off[0], q["n"] - off[1], (q["z"] - off[2] if q["z"] is not None else None)
    data = dict(title=cfg.get("title", "Fill review"), subtitle=cfg.get("subtitle", ""), about=cfg.get("about", []), off=[float(x) for x in off], lifts=L, line=np.round(line, 4).tolist(),
                design=D, lines=X, half=half, ground=ground, issues=issues, limits={**CHECKS, **(cfg.get("checks") or {})}, built=datetime.date.today().isoformat(), crs=cfg.get("crs", ""))
    s = (WEB / "review3d.html").read_text("utf-8")
    for k, v in (("@@TITLE@@", _esc(data["title"])), ("@@DATA@@", json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"))):
        if s.count(k) < 1:
            raise ValueError(f"review3d.html has no {k}")
        s = s.replace(k, v)
    return s, lifts, issues


def _esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def run(config, out):
    p = Path(config).resolve()
    cfg = json.loads(p.read_text("utf-8-sig"))
    s, lifts, issues = page(cfg, str(p.parent), p.parent / "cache")
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(s, "utf-8", newline="\n")
    return out, lifts, issues
