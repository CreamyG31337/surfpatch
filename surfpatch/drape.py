"""Drape linework or points onto a TIN surface.

    surfpatch drape INPUT SURFACE --out DIR [--layer L...] [--mode exact|vertices] [--step M] [--offset DZ]

INPUT: a DXF (lines, polylines, arcs, splines; POINT entities too), a LandXML file with PlanFeatures, or a CSV of
points. SURFACE: a LandXML TIN or a DXF mesh.

* mode `exact` (default): a vertex is added wherever a line crosses a TIN edge, so the draped line lies ON the
  surface everywhere, not just at its own vertices (what TBC's "drape" does).
* mode `vertices`: only the line's own vertices get the surface elevation (plus every `step` m if given).
* `offset`: added to every elevation (e.g. -0.30 for a pipe invert under a surface, +0.15 for a curb top).
* A part of a line that runs off the surface is split off and reported, never given a made-up elevation.
* Points: the surface elevation at each point. When the input points have elevations the difference
  (given - surface) is reported per point and summarised: a quick "how far is this surface from these shots".

Outputs: `<name> draped.dxf` (3D polylines and points, names kept), `<name> draped.xml` (PlanFeatures),
`<name> points.csv` (P,N,E,Z,D; points, or line vertices with names like `Line 1.v12`), `<name> check.csv` (points
with a given elevation: given, surface, difference), and `<name>.pdf` (11x17 plan + the longest line profiles).
"""
from __future__ import annotations

import csv
import os
import re

import numpy as np

from .linework import Line, read_ground, read_lines, read_points_dxf, write_lines_dxf, write_lines_landxml, \
    write_pnezd


def tin_edges(F):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e.sort(axis=1)
    return np.unique(e, axis=0)


class Draper:
    """Elevations on a TIN at plan points, and the TIN-edge crossings of plan segments."""

    def __init__(self, P, F):
        from .compare import Sampler
        self.P = np.asarray(P, float)
        self.F = np.asarray(F, int)
        self.sample = Sampler(self.P, self.F)
        E = tin_edges(self.F)
        self.q0 = self.P[E[:, 0]][:, [1, 0]]
        self.q1 = self.P[E[:, 1]][:, [1, 0]]
        self.lo = np.minimum(self.q0, self.q1)
        self.hi = np.maximum(self.q0, self.q1)

    def crossings(self, a, b):
        """Fractions t in (0, 1) along plan segment a -> b (east, north) where it crosses a TIN edge."""
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        m = (self.hi[:, 0] >= lo[0]) & (self.lo[:, 0] <= hi[0]) & (self.hi[:, 1] >= lo[1]) & (self.lo[:, 1] <= hi[1])
        if not m.any():
            return np.zeros(0)
        q0, q1 = self.q0[m], self.q1[m]
        d = b - a
        e = q1 - q0
        den = d[0] * e[:, 1] - d[1] * e[:, 0]
        w = q0 - a
        ok = np.abs(den) > 1e-12
        t = np.where(ok, (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / np.where(ok, den, 1), -1)
        u = np.where(ok, (w[:, 0] * d[1] - w[:, 1] * d[0]) / np.where(ok, den, 1), -1)
        hit = ok & (t > 1e-9) & (t < 1 - 1e-9) & (u >= -1e-9) & (u <= 1 + 1e-9)
        return np.unique(np.round(t[hit], 12))

    def drape(self, xyz, mode="exact", step=None, offset=0.0, closed=False):
        """(pieces [(k, 3) n/e/z], vertices off the surface). Input xyz is (k, 3) north/east/z."""
        pts = np.asarray(xyz, float)
        if closed and len(pts) > 2:
            pts = np.vstack([pts, pts[:1]])
        en = pts[:, [1, 0]]
        out = [en[:1]]
        for a, b in zip(en[:-1], en[1:]):
            ts = []
            if mode == "exact":
                ts.append(self.crossings(a, b))
            if step:
                L = float(np.hypot(*(b - a)))
                n = int(L // step)
                if n:
                    ts.append(np.arange(1, n + 1) * step / L)
            t = np.unique(np.concatenate(ts)) if ts else np.zeros(0)
            t = t[(t > 1e-9) & (t < 1 - 1e-9)]
            out.append(a + t[:, None] * (b - a))
            out.append(b[None])
        en2 = np.vstack(out)
        z = self.sample(en2[:, 0], en2[:, 1]) + float(offset)
        ok = np.isfinite(z)
        pieces, cur = [], []
        for k in range(len(en2)):
            if ok[k]:
                cur.append((en2[k, 1], en2[k, 0], z[k]))
            elif cur:
                pieces.append(np.array(cur))
                cur = []
        if cur:
            pieces.append(np.array(cur))
        pieces = [p for p in pieces if len(p) >= 2]
        return pieces, int((~ok).sum())


# ---------------------------------------------------------------- run


def load_config(path_or_dict):
    from .stocheck import load_config as _lc
    return _lc(path_or_dict)


def _path(cfg, key):
    v = cfg.get(key)
    if not v:
        return None
    return v if os.path.isabs(v) else os.path.normpath(os.path.join(cfg["_base"], v))


def compute(cfg):
    cfg = load_config(cfg)
    src = _path(cfg, "input")
    P, F = read_ground(_path(cfg, "surface"), cfg.get("surface_name"))
    dr = Draper(P, F)
    mode, step, off = cfg.get("mode", "exact"), cfg.get("step"), float(cfg.get("offset", 0.0))
    layers = cfg.get("layers")
    ext = os.path.splitext(src)[1].lower()
    res = {"cfg": cfg, "lines": [], "points": [], "split": [], "P": P, "F": F, "mode": mode}
    pts_in = []
    if ext in (".csv", ".txt"):
        from .io import read_shots
        s = read_shots(src)
        pts_in = [(n, p[0], p[1], p[2], c) for n, p, c in zip(s.name, s.points, s.code)]
    else:
        for ln in read_lines(src, layers):
            pieces, off_n = dr.drape(ln.pts, mode, step, off, ln.closed)
            closed = ln.closed and len(pieces) == 1 and off_n == 0
            if closed:
                pieces = [pieces[0][:-1]]
            if not pieces:
                res["split"].append((ln.name, "entirely off the surface"))
                continue
            if len(pieces) > 1 or off_n:
                res["split"].append((ln.name, f"{off_n} vertices off the surface; {len(pieces)} piece(s) kept"))
            for i, pc in enumerate(pieces):
                name = ln.name if len(pieces) == 1 else f"{ln.name} part {i + 1}"
                res["lines"].append({"line": Line(name, pc, ln.layer, closed, ln.source), "orig": ln})
        if ext == ".dxf":
            pts_in = [(n, nn, e, z, "") for n, nn, e, z in read_points_dxf(src, layers)]
    for name, n, e, z, code in pts_in:
        zs = float(dr.sample(np.array([e]), np.array([n]))[0])
        zs = zs + off if np.isfinite(zs) else zs
        given = z if z is not None and np.isfinite(z) and (ext != ".dxf" or abs(z) > 1e-9) else None
        res["points"].append({"name": str(name), "n": n, "e": e, "z": zs, "given": given, "code": code,
                              "dz": None if given is None or not np.isfinite(zs) else given - zs})
    return res


def summary(res):
    dz = np.array([p["dz"] for p in res["points"] if p["dz"] is not None], float)
    sm = {"lines": len(res["lines"]), "points": len(res["points"]),
          "off": sum(1 for p in res["points"] if not np.isfinite(p["z"])), "split": res["split"],
          "vertices": int(sum(len(d["line"].pts) for d in res["lines"])),
          "vertices_in": int(sum(len(d["orig"].pts) for d in res["lines"]))}
    if len(dz):
        sm["dz"] = {"n": int(len(dz)), "mean": float(dz.mean()), "median": float(np.median(dz)),
                    "sd": float(dz.std(ddof=1)) if len(dz) > 1 else 0.0, "min": float(dz.min()),
                    "max": float(dz.max()), "rms": float(np.sqrt((dz ** 2).mean()))}
    return sm


def format_summary(sm):
    out = []
    if sm["lines"]:
        out.append(f"Lines draped: {sm['lines']} ({sm['vertices_in']} vertices in, {sm['vertices']} out)")
    for name, why in sm["split"]:
        out.append(f"  ! {name}: {why}")
    if sm["points"]:
        out.append(f"Points: {sm['points']}, {sm['off']} off the surface")
    if "dz" in sm:
        d = sm["dz"]
        out.append(f"  given - surface over {d['n']} points: mean {d['mean']:+.3f}, median {d['median']:+.3f}, "
                   f"sd {d['sd']:.3f}, range {d['min']:+.3f} to {d['max']:+.3f}, RMS {d['rms']:.3f} m")
    return "\n".join(out) or "nothing to drape"


def run(config, out_dir, name=None):
    from .stocheck import _writable
    res = compute(config)
    cfg = res["cfg"]
    stem = name or cfg.get("name") or os.path.splitext(os.path.basename(str(cfg["input"])))[0]
    stem = re.sub(r'[<>:"/\\|?*]', "_", stem)
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    lines = [d["line"] for d in res["lines"]]
    pts = [(p["name"], p["n"], p["e"], p["z"], "DRAPED-POINT") for p in res["points"] if np.isfinite(p["z"])]
    if lines or pts:
        paths["dxf"] = _writable(os.path.join(out_dir, stem + " draped.dxf"))
        write_lines_dxf(paths["dxf"], lines, points=pts)
    if lines:
        paths["xml"] = _writable(os.path.join(out_dir, stem + " draped.xml"))
        write_lines_landxml(paths["xml"], lines)
    rows = [(p["name"], p["n"], p["e"], p["z"], p["code"]) for p in res["points"]]
    for ln in lines:
        rows += [(f"{ln.name}.v{i}", n, e, z, ln.layer) for i, (n, e, z) in enumerate(ln.pts)]
    if rows:
        paths["csv"] = _writable(os.path.join(out_dir, stem + " points.csv"))
        write_pnezd(paths["csv"], rows)
    if any(p["given"] is not None for p in res["points"]):
        paths["check"] = _writable(os.path.join(out_dir, stem + " check.csv"))
        with open(paths["check"], "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Point", "Northing", "Easting", "Given Z", "Surface Z", "Given - surface", "Code"])
            for p in res["points"]:
                f = lambda v: "" if v is None or not np.isfinite(v) else f"{v:.3f}"
                w.writerow([p["name"], f"{p['n']:.3f}", f"{p['e']:.3f}", f(p["given"]), f(p["z"]), f(p["dz"]),
                            p["code"]])
    paths["pdf"] = _writable(os.path.join(out_dir, stem + ".pdf"))
    write_pdf(paths["pdf"], res)
    from .volreport import _resolve_path, add_header_footer, load_site
    site, site_dir = load_site(cfg["_base"])
    logo = _resolve_path(cfg["logo"], cfg["_base"]) if "logo" in cfg else _resolve_path(site.get("logo"), site_dir)
    add_header_footer(paths["pdf"], logo_path=logo, project=cfg.get("project") or site.get("project", ""))
    return summary(res), paths, res


# ---------------------------------------------------------------- PDF


def write_pdf(path, res):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from .maputil import coord_grid, north_arrow, scale_bar
    from .stocheck import INK, NAVY, PAGE_H, PAGE_W, SLATE, _page_axes, _text
    cfg = res["cfg"]
    sm = summary(res)
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        ax0 = _page_axes(fig)
        _text(ax0, 0.5, 10.50, cfg.get("title") or f"Drape: {os.path.basename(str(cfg['input']))}", 13.0, NAVY,
              "bold")
        _text(ax0, 0.5, 10.22, f"Surface: {os.path.basename(str(cfg['surface']))}   |   mode {res['mode']}"
              + (f", every {cfg['step']} m" if cfg.get("step") else "")
              + (f"   |   offset {float(cfg.get('offset', 0)):+.3f} m" if cfg.get("offset") else ""), 8.6, INK,
              "bold")
        ax0.plot([0.5, 16.5], [10.0, 10.0], color=NAVY, lw=1.4)
        ax = fig.add_axes([0.75 / PAGE_W, 0.95 / PAGE_H, 8.85 / PAGE_W, 8.85 / PAGE_H])
        P, F = res["P"], res["F"]
        allp = [d["line"].pts[:, [1, 0]] for d in res["lines"]] + [
            np.array([[p["e"], p["n"]] for p in res["points"]])] if res["points"] else \
            [d["line"].pts[:, [1, 0]] for d in res["lines"]]
        allp = np.vstack([a for a in allp if len(a)]) if allp else P[:, [1, 0]]
        lo, hi = allp.min(0), allp.max(0)
        pad = max(2.0, 0.06 * float(max(hi - lo)))
        c = (lo + hi) / 2
        half = float(max(hi - lo)) / 2 + pad
        ax.set_xlim(c[0] - half, c[0] + half)
        ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_aspect("equal")
        if len(F) < 20000:
            ax.triplot(P[:, 1], P[:, 0], F, color="#E2E8F0", lw=0.25)
        from .mesh import outline_edges
        oe = outline_edges(F)
        from matplotlib.collections import LineCollection as _LC
        ax.add_collection(_LC(np.stack([P[oe[:, 0]][:, [1, 0]], P[oe[:, 1]][:, [1, 0]]], axis=1), colors="#94A3B8",
                              linewidths=0.8, linestyles="--"))
        cmap = plt.get_cmap("viridis")
        zs = np.concatenate([d["line"].pts[:, 2] for d in res["lines"]] + [
            np.array([p["z"] for p in res["points"] if np.isfinite(p["z"])])]) if (res["lines"] or res["points"]) \
            else np.zeros(1)
        zs = zs[np.isfinite(zs)]
        z0, z1 = (float(zs.min()), float(zs.max())) if len(zs) else (0.0, 1.0)
        z1 = z1 if z1 > z0 else z0 + 1
        from matplotlib.collections import LineCollection
        for d in res["lines"]:
            p = d["line"].pts
            seg = np.stack([p[:-1, [1, 0]], p[1:, [1, 0]]], axis=1)
            lc = LineCollection(seg, array=(p[:-1, 2] + p[1:, 2]) / 2, cmap=cmap, lw=1.6)
            lc.set_clim(z0, z1)
            ax.add_collection(lc)
            o = d["orig"].pts
            if len(o) <= 60:
                ax.plot(o[:, 1], o[:, 0], "o", ms=2.0, mfc="white", mec=SLATE, mew=0.6)
        if res["points"]:
            pe = np.array([[p["e"], p["n"], p["z"]] for p in res["points"]])
            ok = np.isfinite(pe[:, 2])
            sc = ax.scatter(pe[ok, 0], pe[ok, 1], c=pe[ok, 2], cmap=cmap, vmin=z0, vmax=z1, s=10, zorder=3)
            ax.plot(pe[~ok, 0], pe[~ok, 1], "x", color="#DC2626", ms=5)
        sm_ = plt.cm.ScalarMappable(cmap=cmap)
        sm_.set_clim(z0, z1)
        cb = fig.colorbar(sm_, cax=ax.inset_axes([0.03, 0.955, 0.3, 0.015]), orientation="horizontal")
        cb.ax.tick_params(labelsize=6)
        cb.set_label("Draped elevation (m)", fontsize=6.5)
        coord_grid(ax)
        north_arrow(ax)
        scale_bar(ax, corner="lower right")
        # right: profiles of the longest lines, then the summary
        longest = sorted(res["lines"], key=lambda d: -d["line"].length2d())[:4]
        y_top = 9.75
        for k, d in enumerate(longest):
            a = fig.add_axes([10.4 / PAGE_W, (y_top - 1.65 - k * 1.95) / PAGE_H, 6.1 / PAGE_W, 1.5 / PAGE_H])
            p = d["line"].pts
            ch = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
            a.plot(ch, p[:, 2], color=NAVY, lw=1.0)
            o = d["orig"].pts
            if np.isfinite(o[:, 2]).any() and np.nanmax(np.abs(o[:, 2])) > 1e-9:
                och = np.r_[0, np.cumsum(np.hypot(*np.diff(o[:, :2], axis=0).T))]
                a.plot(och, o[:, 2], color="#94A3B8", lw=0.8, ls="--")
            a.set_title(f"{d['line'].name}  ({len(o)} -> {len(p)} vertices, {ch[-1]:.1f} m)", fontsize=7,
                        loc="left", color=NAVY)
            a.tick_params(labelsize=6)
            a.grid(True, color="#E2E8F0", lw=0.5)
        y = y_top - 0.2 - len(longest) * 1.95
        lines = format_summary(sm).splitlines()
        if longest:
            lines.append("Profiles: draped line (navy); the line's own elevations, if it had any (grey dashed).")
        lines.append("Plan: draped lines coloured by elevation; dashed grey = edge of the surface.")
        for t in lines[:22]:
            _text(ax0, 10.4, y, t, 7.0, "#B91C1C" if t.strip().startswith("!") else INK)
            y -= 0.18
        pdf.savefig(fig)
        plt.close(fig)
