"""Cut/fill (C-F) map sheets of scanned channel walls against a design corridor (RoadXML .rxl).

Each scan point's signed distance to the design wall is measured square to the wall (CloudCompare cloud-to-mesh,
or the design cross-section in Python), so curved walls need no projection planes. Each wall is unrolled to
station / elevation, triangulated, coloured with TBC-style cut/fill bands inside the scanned outline, and placed
on a title-blocked sheet with sheetwrap.

Signs: distances.csv keeps + = rock inside the design line (still to cut), - = overbreak. The map uses TBC's
convention: C = cut, F = fill (overbreak); in a TBC .tcf colour file cuts are the negative values.

Config (JSON), all keys optional except "alignment":
  alignment      .rxl corridor; walls are built from it (rxlkit.wall_surface) unless "walls" gives LandXML files
  walls          {"L": xml, "R": xml}
  wall_names     {"L": "WEST", "R": "EAST"}
  tcf            TBC colour mapping file; default DEFAULT_BANDS
  grid           {"major_sta": 10, "minor_sta": 5, "major_el": [..] or step, "minor_el": [..] or step}
  max_edge       m; scan triangles with a longer edge are gaps (default 3)
  toe_margin     m; points below design toe + this are floor and dropped (default 0.3)
  max_dist       m; points farther than this from the wall are dropped (default 3)
  thin_cell      m; average points into cells this size in the unrolled view; "auto" = 0.1 m above 20k points
  label_cell     m; at most one value label per cell; "auto" = every point when they fit, else spaced so
                 labels don't overlap at the drawing scale
  label_size     pt, type size of the scan-point value labels (default 6.5)
  label_place    EXPERIMENTAL, default false: place labels without overlaps (surfpatch.labels): beside the point,
                 else on a short leader, else omitted (biggest |C/F| first); "auto" label_cell then labels up to
                 label_all_max (600) points
  sheet_length   m of wall per sheet (default 40); longer walls get several sheets, on round stations
  gap_split      m; when set, the wall's stations are first split where scan points are more than this apart
                 (separate stretches never share a sheet), and a stretch longer than sheet_length is cut into equal
                 sheets on minor_sta stations (instead of full-length sheets plus a short last one). Default None.
  history        "changes since the last scan" cover page (surfpatch.cfchange) in front of the sheets:
                 {"folder": dir, "pattern": "*/scans/*scan*.csv", "exclude": [file names]}. Earlier scans = files there
                 whose name starts with an older YYMMDD date. Default None = no cover.
  fade_overlap   dim/fade reference overlap strips outside a sheet's station window (default true)
  label_grid     m; label values interpolated at grid nodes this far apart (TBC labels a 0.6 m grid) instead of
                 at scan points; 0 = off (default)
  label_halo     "auto" (default), "stroke", or "box": "stroke" = white outlined halo (best look on 1-4 sheet
                 maps); "box" = tight translucent pill behind real PDF text (~10x smaller PDF); "auto" uses
                 "stroke" for <= 4 sheets and "box" for larger multi-sheet sets
  dividers       list of vertical station dividing lines (e.g. scan-date seams): [{"station": 20.0 or "0+020",
                 "before": "...", "after": "...", "side": "L"|"R", "color": "#0b4f9c", "label": "..."}]
                 ("left"/"right" alias "before"/"after"; only drawn when strictly inside a sheet's window)
  regions        outlined, labelled areas of the unrolled view (e.g. which scan governs where, when several
                 scans are stacked): [{"side": "L"|"R", "label": "261129", "polygons": [[[sta, el], ...] exterior,
                 [[sta, el], ...] hole, ...], ...]}]; region_legend = its legend text, region_label_min_area =
                 m2 of a region needed inside a sheet's window for a label (default 2)
  above_top_margin  m; points higher than the design wall top + this are not mapped (there is no wall design to
                 measure them to; the nearest face would be the wall's top edge, a false fill). Their area is hatched
                 "ABOVE DESIGN WALL TOP" and they are noted in distances.csv. Default None = off (all mapped).
                 above_top_legend / above_top_text: legend line / in-map label of that hatch (e.g. to name the
                 design that applies above the wall top)
  tcf_keep_top   true = keep the .tcf's last value as a break, coloured above with its colour (TBC's purple)
  zones          optional list of station zones with their own colour scale / tolerance and dedicated sheet(s)
                 (sheets never mix two zones): [{"name": "STRUCTURE", "start": -19.95, "end": 17.23,
                 "side": "L"|"R" (optional), "tcf": path or "bands": {"breaks": [...], "colors": [...]},
                 "tcf_keep_top": bool, "proud": 0.0 (cut threshold m for cfchange cover),
                 "noise_buffer": 0.0 (optional m buffer on cut side; shifts a 0.0 break to -noise_buffer,
                 raises proud=0 to noise_buffer, and adds a sheet note), "title": "...", "subtitle": "...", "note": "..."}]
  proud          m; default cut threshold for "red" on cfchange cover outside any zone (default 0.300)
  engine         "cloudcompare", "section" or "auto"
  sheet          sheetwrap job values (project, datum, drawn_by, logo, extends, sheet_size, ...); "title" may use
                 {wall}; "notes" are added after the standard notes, {scan} and {design} are filled in
"""
import csv
import datetime as dt
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from rxlkit.stations import fmt_sta, parse_sta  # station text; cli imports fmt_sta from here

from .labels import place_labels, text_size

# TBC-like stepped bands when no .tcf is given: (inner breaks, colours) in TBC sign (negative = cut)
DEFAULT_BANDS = ([-0.3, -0.2, -0.1, -0.03, 0.1, 0.2, 0.3],
                 [(1, 0, 0), (1, 165 / 255, 0), (253 / 255, 209 / 255, 2 / 255), (1, 1, 0), (1, 1, 1),
                  (0, 172 / 255, 0), (28 / 255, 141 / 255, 1), (0, 0, 1)])
ALPHA, MESH_GREY = 0.6, 0.62
GRID_MAJOR = dict(color="0.35", lw=0.7, label="#1f3b5a", size=10)
GRID_MINOR = dict(color="0.7", lw=0.4, label="#5f7891", size=8)
OUTLINE_LW, OUTLINE_C = 0.6, "#b0189a"
DAYLIGHT_LW, DAYLIGHT_C = 0.6, "#1e8c1e"                 # 0.00 line (design daylights through the scan)
DIVIDER_LW, DIVIDER_C = 1.4, "#0b4f9c"                   # vertical scan-boundary dividing line
REGION_LW, REGION_C = 1.1, "#111827"                     # outlined regions (e.g. scan-date areas)
ABOVE_C = "#4b5563"                                      # hatch: scan above the design wall top (no design)
ABOVE_LABEL = "ABOVE DESIGN WALL TOP: NO DESIGN, NOT MAPPED"
DEFAULTS = {"wall_names": {"L": "LEFT", "R": "RIGHT"}, "tcf": None,
            "grid": {"major_sta": 10, "minor_sta": 5, "major_el": 10, "minor_el": 5},
            "max_edge": 3.0, "toe_margin": 0.3, "max_dist": 3.0, "thin_cell": "auto", "label_cell": "auto",
            "label_halo": "auto",
            "sheet_length": 40.0, "fade_overlap": True, "dividers": [], "above_top_margin": None,
            "gap_split": None, "history": None, "zones": [], "proud": 0.300, "engine": "auto", "sheet": {}}


# ---------------------------------------------------------------- colours, labels

def read_tcf(path, keep_top=False):
    """TBC colour mapping (.tcf XML) -> (inner breaks, colours), len(colours) == len(breaks) + 1.
    Stepped: colour i fills [value i, value i+1). The first and last values are normally only the min/max of the
    map the file was saved from, so they are not breaks: the first colour fills everything below the second
    value, and the last entry's colour (which only marks the top) is not used. keep_top=True keeps the last value
    as a break with its colour above it, as TBC draws it (e.g. purple over 0.714 F). Duplicates are dropped."""
    vals = [(float(v.findtext("elevation")),
             tuple(int(v.findtext(c)) / 255 for c in ("Red", "Green", "Blue")))
            for v in ET.parse(path).getroot().iter("value")]
    vals = sorted(vals, key=lambda v: v[0])
    vals = [v for i, v in enumerate(vals) if i == len(vals) - 1 or v[0] < vals[i + 1][0]]
    if keep_top:
        return [v[0] for v in vals[1:]], [v[1] for v in vals]
    return [v[0] for v in vals[1:-1]], [v[1] for v in vals[:-1]]




def _parse_color(c):
    """Hex '#rrggbb' or (r, g, b) in 0..1 or 0..255 -> (r, g, b) floats in 0..1."""
    if isinstance(c, str):
        h = c.lstrip("#")
        if len(h) != 6:
            raise ValueError(f"invalid hex colour {c!r}")
        return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    rgb = tuple(float(x) for x in c)
    if len(rgb) != 3:
        raise ValueError(f"invalid RGB colour {c!r}")
    return tuple(x / 255.0 for x in rgb) if max(rgb) > 1.0 else rgb


def resolve_bands(cfg, zone=None):
    """(inner breaks, colours) for a sheet: zone's tcf/bands if set, else cfg's tcf, else DEFAULT_BANDS.
    If zone has noise_buffer > 0 and a 0.0 break, that break is shifted to -noise_buffer."""
    if zone:
        nb = float(zone.get("noise_buffer") or 0.0)
        if zone.get("tcf"):
            breaks, colors = read_tcf(zone["tcf"], zone.get("tcf_keep_top", cfg.get("tcf_keep_top", False)))
        elif zone.get("bands"):
            b = zone["bands"]
            breaks = [float(x) for x in b["breaks"]]
            colors = [_parse_color(c) for c in b["colors"]]
            if len(colors) != len(breaks) + 1:
                raise ValueError(f"zone {zone.get('name', '')!r}: len(colors) must be len(breaks) + 1")
        else:
            breaks, colors = (read_tcf(cfg["tcf"], cfg.get("tcf_keep_top", False)) if cfg.get("tcf") else DEFAULT_BANDS)
            breaks = list(breaks)
        if nb > 0:
            breaks = [-nb if abs(x) < 1e-9 else x for x in breaks]
        if any(breaks[i] >= breaks[i + 1] for i in range(len(breaks) - 1)):
            raise ValueError(f"zone {zone.get('name', '')!r}: breaks must be strictly increasing (check noise_buffer)")
        return breaks, colors
    return read_tcf(cfg["tcf"], cfg.get("tcf_keep_top", False)) if cfg.get("tcf") else DEFAULT_BANDS


def zones_for_side(cfg, side=None):
    """Sorted zones from cfg['zones'] that apply to `side` (or all zones when side is None)."""
    return sorted([z for z in (cfg.get("zones") or []) if side is None or not z.get("side") or z["side"] == side],
                  key=lambda z: z["start"])


def zone_for(cfg, station, side=None):
    """Zone dict covering `station` on `side`, or None."""
    for z in zones_for_side(cfg, side):
        if z["start"] - 1e-9 <= station <= z["end"] + 1e-9:
            return z
    return None


def cf_label(v):
    """TBC-style label from a TBC-signed value (negative = cut)."""
    return f"{abs(v):.3f}{'C' if v < 0 else 'F'}"


def as_drawn(c):
    """Band colour as it looks on the map (translucent over the grey mesh), as hex."""
    return "#" + "".join(f"{round((ALPHA * x + (1 - ALPHA) * MESH_GREY) * 255):02x}" for x in c)


def _levels(spec, lo, hi):
    if isinstance(spec, (int, float)):
        return list(np.arange(np.floor(lo / spec) * spec, hi + 1e-9, spec)) if spec > 0 else []
    return list(spec or [])


# ---------------------------------------------------------------- design walls

class Design:
    """Corridor + wall meshes, with normals wound toward the centreline (into the channel)."""

    def __init__(self, cfg):
        from rxlkit.landxml import read_surface
        from rxlkit.roadxml import Corridor
        from rxlkit.surfaces import wall_surface
        self.rxl = Path(cfg["alignment"])
        self.cor = Corridor.load(self.rxl)
        self.al = self.cor.alignment
        self.walls = {}
        for side in ("L", "R"):
            src = (cfg.get("walls") or {}).get(side)
            try:
                s = read_surface(src) if src else wall_surface(self.cor, side)
            except ValueError:
                continue                          # no wall on this side
            self.walls[side] = s
        if not self.walls:
            raise ValueError(f"{self.rxl.name}: no walls")

    def mesh(self):
        """(V east/north/z, F) of all walls, every face wound counter-clockwise in plan (normal up).
        Design walls are 2.5D TINs that never overhang, so 'up' is the open (channel) side everywhere, including
        corner cross faces, which run square to the CL and so can't be oriented 'toward the CL'."""
        Vs, Fs, n = [], [], 0
        for s in self.walls.values():
            V = s.points[:, [1, 0, 2]]
            F = np.asarray(s.faces, int).copy()
            A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
            up = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
            F[up < 0] = F[up < 0][:, [0, 2, 1]]
            Vs.append(V); Fs.append(F + n); n += len(V)
        return np.concatenate(Vs), np.concatenate(Fs)

    def near_step(self, s, dist):
        """Points within `dist` m of a design step/corner (where a single cross-section is not the nearest wall)."""
        st = [b for a, b in self.cor.steps()]
        if not st:
            return np.zeros(len(s), bool)
        return np.min(np.abs(np.asarray(s)[:, None] - np.array(st)[None, :]), axis=1) < dist

    def bbox(self, pad=5.0):
        P = np.concatenate([s.points for s in self.walls.values()])
        return (P[:, 1].min() - pad, P[:, 0].min() - pad, P[:, 1].max() + pad, P[:, 0].max() + pad)

    def wall_line(self, sta, side):
        """(toe offset, toe z, top offset, top z) of the design wall at sta."""
        pts = self.cor.side(sta, side)
        return pts[0][0], pts[0][1], pts[-1][0], pts[-1][1]

    def section_distance(self, s, o, z):
        """Signed distance in the cross-section plane to the wall line (+ = toward the centreline)."""
        d = np.empty(len(s))
        for i in range(len(s)):
            o0, z0, o1, z1 = self.wall_line(s[i], "L" if o[i] < 0 else "R")
            t = np.array([o1 - o0, z1 - z0]); t /= np.linalg.norm(t)
            nrm = np.array([t[1], -t[0]])
            if np.sign(nrm[0]) == np.sign(o0):
                nrm = -nrm
            d[i] = np.dot([o[i] - o0, z[i] - z0], nrm)
        return d


# ---------------------------------------------------------------- scan input

def read_scan(paths, design, order="PNEZD", download=False):
    """(names, points east/north/z) from CSVs (any order io.read_shots understands; E/N columns swapped
    automatically when the 'northing' looks like an easting and vice versa) and LAS/LAZ (clipped to the walls)."""
    from . import io
    names, pts = [], []
    for p in paths:
        p = str(p)
        if p.lower().endswith((".las", ".laz")):
            c = io.clip_las(p, design.bbox(), allow_download=download)
            if c is None:
                print(f"  skipped {Path(p).name} (online-only, or not over the walls)")
                continue
            names += [""] * len(c[0])
            pts.append(np.stack(c[:3], 1))
        else:
            sh = io.read_shots(p, order)
            ne = sh.points
            if len(ne) and np.median(ne[:, 1]) > 1e6 > np.median(ne[:, 0]):
                ne = ne[:, [1, 0, 2]]
                print(f"  {Path(p).name}: columns look like E,N - swapped")
            names += sh.name
            pts.append(ne[:, [1, 0, 2]])
    return names, (np.concatenate(pts) if pts else np.zeros((0, 3)))


def thin(s, z, d, cell):
    """Average (station, elevation, distance) into square cells of the unrolled view."""
    k = np.stack([np.floor(s / cell), np.floor(z / cell)], 1).astype(np.int64)
    _, inv, cnt = np.unique(k, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    avg = lambda v: np.bincount(inv, v) / cnt
    return avg(s), avg(z), avg(d)


# ---------------------------------------------------------------- map drawing

def scan_mesh(s, Z, max_edge):
    from matplotlib.tri import Triangulation
    tri = Triangulation(s, Z)
    T = tri.triangles
    e = np.stack([np.hypot(s[T[:, a]] - s[T[:, b]], Z[T[:, a]] - Z[T[:, b]]) for a, b in ((0, 1), (1, 2), (2, 0))], 1)
    tri.set_mask(e.max(1) > max_edge)
    return tri


def outline_segments(tri):
    T = tri.triangles[~tri.mask] if tri.mask is not None else tri.triangles
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    u, c = np.unique(E, axis=0, return_counts=True)
    return u[c == 1]


def band_areas(tri, cf, levels, g=0.05, window=None):
    """Unrolled area (m2) of the scanned mesh in each band, from a g-m raster (only stations inside window)."""
    from matplotlib.tri import LinearTriInterpolator
    x0, x1 = tri.x.min(), tri.x.max()
    if window:
        x0, x1 = max(x0, window[0]), min(x1, window[1])
    X, Y = np.meshgrid(np.arange(x0, x1 + g, g), np.arange(tri.y.min(), tri.y.max() + g, g))
    v = LinearTriInterpolator(tri, cf)(X, Y).compressed()
    return np.bincount(np.digitize(v, levels[1:-1]), minlength=len(levels) - 1) * g * g


def label_mask(s, z, cell):
    """One label per cell (the point nearest the cell centre); all if cell is falsy. cell = size or (ds, dz)."""
    if not cell:
        return np.ones(len(s), bool)
    cs, cz = cell if isinstance(cell, (tuple, list)) else (cell, cell)
    k = np.stack([np.floor(s / cs), np.floor(z / cz)], 1)
    dc = np.hypot((s - (k[:, 0] + 0.5) * cs) / cs, (z - (k[:, 1] + 0.5) * cz) / cz)
    order = np.lexsort((dc, k[:, 1], k[:, 0]))
    first = np.ones(len(order), bool)
    first[1:] = np.any(k[order][1:] != k[order][:-1], axis=1)
    m = np.zeros(len(s), bool)
    m[order[first]] = True
    return m


AX_W, AX_H = 14 * 72 * 0.86, 8.5 * 72 * 0.82          # map axes size (pt) on the view page


def _placed_labels(ax, s, Z, cf, idx, side, s0, s1, z0, z1, pt_per_m, halo_kw, fs=6.5):
    """Experimental (config "label_place": true): overlap-free value labels via surfpatch.labels - beside the
    point, else on a short leader, else omitted; biggest |C/F| first. Returns (placed, on leaders, candidates)."""
    idx = idx[np.argsort(-np.abs(cf[idx]), kind="stable")]
    texts = [cf_label(v) for v in cf[idx]]
    sz = {t: text_size(t, fs) for t in set(texts)}
    xd = ((s[idx] - s0) if side != "R" else (s1 - s[idx])) * pt_per_m   # east wall: station increases left
    yd = (Z[idx] - z0) * pt_per_m
    placed = place_labels(np.c_[xd, yd], [sz[t] for t in texts], (0, 0, (s1 - s0) * pt_per_m, (z1 - z0) * pt_per_m))
    for p in placed:
        k = idx[p.i]
        ax.annotate(texts[p.i], (s[k], Z[k]), xytext=(p.cx - xd[p.i], p.cy - yd[p.i]), textcoords="offset points",
                    fontsize=fs, color="0.1", ha="center", va="center", zorder=5, **halo_kw)
        if p.leader:
            ax.annotate("", (s[k], Z[k]), xytext=(p.leader[2] - xd[p.i], p.leader[3] - yd[p.i]),
                        textcoords="offset points", zorder=4,
                        arrowprops=dict(arrowstyle="-", color="0.3", lw=0.45, shrinkA=0, shrinkB=2.2))
    return len(placed), sum(p.leader is not None for p in placed), len(idx)


def _draw_dividers(ax, cfg, side, wa, wb, s0, s1, z0, z1):
    """Draw configured vertical station dividing lines (e.g. scan-date seams) falling inside (wa, wb).
    Returns legend entries for the dividers drawn on this page."""
    shown = []
    gap = max(0.35, 0.012 * (s1 - s0))
    y_banner = z1 - 0.03 * (z1 - z0)
    inv = (side == "R")                                    # right wall: station increases to the left
    for div in cfg.get("dividers") or []:
        if div.get("side") and div["side"] != side:
            continue
        raw = div["station"]
        sta = float(raw) if isinstance(raw, (int, float)) else parse_sta(str(raw))
        if not (wa + 1e-6 < sta < wb - 1e-6):
            continue
        col = div.get("color", DIVIDER_C)
        ax.axvline(sta, color=col, lw=DIVIDER_LW, ls=(0, (6, 2.5, 1.5, 2.5)), zorder=6)
        before = div.get("before") or div.get("left") or ""
        after = div.get("after") or div.get("right") or ""
        if before:
            ax.text(sta - gap, y_banner, f"{before} ->" if inv else f"<- {before}",
                    color=col, fontsize=8.5, fontweight="bold",
                    ha="left" if inv else "right", va="top", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=0.8, alpha=0.92))
        if after:
            ax.text(sta + gap, y_banner, f"<- {after}" if inv else f"{after} ->",
                    color="#334155", fontsize=8.5, fontweight="bold",
                    ha="right" if inv else "left", va="top", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#64748b", lw=0.8, alpha=0.92))
        leg = div.get("label")
        if not leg:
            sides = " / ".join(t for t in (before, after) if t)
            leg = f"SCAN BOUNDARY (STA {fmt_sta(sta)})" + (f": {sides}" if sides else "")
        shown.append({"kind": "line", "color": col, "width": DIVIDER_LW, "dashed": True, "label": leg})
    return shown


def _draw_regions(ax, cfg, side, wa, wb):
    """Draw the configured outlined regions (cfg["regions"]) of this wall that reach into (wa, wb), each labelled
    once per part with enough area inside the window. Shared edges between adjacent regions are merged so dashed
    outlines are drawn once (not doubled into solid lines). Returns the legend entries (one, or none)."""
    from shapely import line_merge, unary_union
    from shapely.geometry import Polygon, box
    win = box(wa, -1e5, wb, 1e5)
    min_area = float(cfg.get("region_label_min_area", 2.0))
    boundaries = []
    for r in cfg.get("regions") or []:
        if r.get("side") and r["side"] != side:
            continue
        for rings in r.get("polygons") or []:
            g = Polygon(rings[0], rings[1:])
            g = g if g.is_valid else g.buffer(0)
            if g.is_empty or not g.intersects(win):
                continue
            boundaries.append(g.boundary)
            if not r.get("label"):
                continue
            vis = g.intersection(win)
            parts = [p for p in getattr(vis, "geoms", [vis]) if p.geom_type == "Polygon" and p.area >= min_area]
            for p in parts:
                q = p.representative_point()
                ax.text(q.x, q.y, r["label"], color=REGION_C, fontsize=7.5, fontweight="bold", ha="center",
                        va="center", zorder=7, clip_on=True,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=REGION_C, lw=0.6, alpha=0.9))
    if not boundaries:
        return []
    merged = line_merge(unary_union(boundaries))
    for seg in getattr(merged, "geoms", [merged]):
        if seg.geom_type == "LineString" and not seg.is_empty:
            c = np.asarray(seg.coords, float)
            ax.plot(c[:, 0], c[:, 1], color=REGION_C, lw=REGION_LW, ls=(0, (5, 2)), zorder=6)
    return [{"kind": "line", "color": REGION_C, "width": REGION_LW, "dashed": True,
             "label": cfg.get("region_legend") or "OUTLINED AREAS (SEE LABELS)"}]


def above_top_areas(design, side, sa, za, max_edge, min_height=0.3):
    """Plan-free outline of the scan above the design wall top: per run of points (station gaps <= max_edge), the
    band from the design top line up to the points' upper envelope. Returns [(stations, top z, upper z)]."""
    if not len(sa):
        return []
    o = np.argsort(sa)
    sa, za = np.asarray(sa)[o], np.asarray(za)[o]
    out = []
    for r in np.split(np.arange(len(sa)), np.flatnonzero(np.diff(sa) > max_edge) + 1):
        a, b = sa[r].min() - 0.25, sa[r].max() + 0.25
        xs = np.linspace(a, b, max(2, int(np.ceil((b - a) / 0.25)) + 1))
        top = np.array([design.wall_line(x, side)[3] for x in xs])
        up = np.array([za[r][np.abs(sa[r] - x) <= max_edge / 2].max(initial=-np.inf) for x in xs])
        out.append((xs, top, np.maximum(up, top + min_height)))
    return out


def _draw_above_top(ax, design, side, sa, za, cfg):
    """Hatch the scan area above the design wall top (points not mapped) and draw the top line there."""
    import matplotlib as mpl
    areas = above_top_areas(design, side, sa, za, cfg["max_edge"])
    if not areas:
        return None
    with mpl.rc_context({"hatch.color": ABOVE_C, "hatch.linewidth": 0.6}):
        for xs, top, up in areas:
            ax.fill(np.r_[xs, xs[::-1]], np.r_[top, up[::-1]], facecolor="white", edgecolor=ABOVE_C, hatch="////",
                    lw=0.8, alpha=0.9, zorder=3.4)
            ax.plot(xs, top, color="saddlebrown", lw=1.2, ls="--", zorder=3.5)
    xs, top, up = max(areas, key=lambda t: float(np.sum(t[2] - t[1]) * (t[0][1] - t[0][0])))
    k = int(np.argmax(up - top))
    if up[k] - top[k] > 1.2:
        ax.text(xs[k], (up[k] + top[k]) / 2, cfg.get("above_top_text") or "ABOVE DESIGN\nWALL TOP\n(NO DESIGN)",
                fontsize=7, fontweight="bold",
                color=ABOVE_C, ha="center", va="center", zorder=7, clip_on=True,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=ABOVE_C, lw=0.6))
    return {"kind": "hatch", "color": ABOVE_C, "label": cfg.get("above_top_legend") or ABOVE_LABEL}


def map_page(pdf, design, s, Z, d, side, cfg, bands, window=None, above=None):
    """One unrolled wall view (VE 1.0) to `pdf`. `window` = (from, to) station: the view shows that range
    (points slightly beyond it keep the mesh continuous at the edges). `above` = (stations, z) of scan points above
    the design wall top (hatched, not mapped). Returns the legend bar and stats."""
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    cf = -d                                           # TBC sign: negative = cut
    inner, colours = bands
    levels = [min(cf.min(), inner[0]) - 1.0] + list(inner) + [max(cf.max(), inner[-1]) + 1.0]
    g = {**DEFAULTS["grid"], **cfg.get("grid", {})}
    pad = 2.0
    wa, wb = window if window else (s.min(), s.max())
    vis = (s >= wa) & (s <= wb)
    s0, s1 = max(s.min(), wa) - pad, min(s.max(), wb) + pad
    sa, za = (np.asarray(above[0]), np.asarray(above[1])) if above is not None else (np.zeros(0), np.zeros(0))
    av = (sa >= wa) & (sa <= wb)
    Zv = np.r_[Z[vis], za[av]]
    major_el = _levels(g["major_el"], Z.min() - 20, Z.max() + 20)
    minor_el = [z for z in _levels(g["minor_el"], Z.min() - 20, Z.max() + 20) if min(
        [abs(z - m) for m in major_el] or [1]) > 1e-6]
    zl = [z for z in major_el if z <= Zv.min()]
    zh = [z for z in major_el if z >= Zv.max()]
    z0 = min(Zv.min() - pad, (max(zl) - 0.8) if zl else Zv.min() - pad)
    z1 = max(Zv.max() + pad, (min(zh) + 0.8) if zh else Zv.max() + pad)
    pt_per_m = min(AX_W / (s1 - s0), AX_H / (z1 - z0))

    fig = plt.figure(figsize=(14, 8.5))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0.03, 0.12, 0.86, 0.82])       # room on the right for the elevation labels
    ax.patch.set_alpha(0)
    tri = scan_mesh(s, Z, cfg["max_edge"])
    ax.tricontourf(tri, np.zeros_like(cf), levels=[-1, 1], colors=[str(MESH_GREY)], zorder=1)
    ax.tricontourf(tri, cf, levels=levels, colors=colours, alpha=ALPHA, zorder=1)
    for a, b in outline_segments(tri):
        ax.plot([s[a], s[b]], [Z[a], Z[b]], color=OUTLINE_C, lw=OUTLINE_LW, zorder=3, solid_capstyle="round")
    daylight = bool((cf.min() < 0 < cf.max()))
    if daylight:                                       # 0.00 cut/fill line, as TBC draws it
        ax.tricontour(tri, cf, levels=[0.0], colors=[DAYLIGHT_C], linewidths=DAYLIGHT_LW, zorder=3)
    use_box = cfg.get("label_halo") == "box"
    box_kw = {"bbox": dict(boxstyle="round,pad=0.02,rounding_size=0.18", facecolor="white", edgecolor="none", alpha=0.38)}
    halo_kw = box_kw if use_box else {"path_effects": [pe.withStroke(linewidth=1.6, foreground=(1, 1, 1, 0.75))]}
    grid_halo_kw = box_kw if use_box else {"path_effects": [pe.withStroke(linewidth=1.0, foreground=(1, 1, 1, 0.7))]}
    lab_cell = cfg["label_cell"]
    grid_step = cfg.get("label_grid") or 0
    n_lab = n_lead = n_cand = 0
    lab_fs = float(cfg.get("label_size", 6.5))         # pt, scan-point value labels
    if grid_step:
        # TBC style: values interpolated on the scan mesh at grid nodes (step m), '+' at each node; scan points
        # as small dots. Type size so a label fits in one grid cell.
        from matplotlib.tri import LinearTriInterpolator
        gs = np.arange(np.ceil(max(s.min(), wa) / grid_step) * grid_step, min(s.max(), wb) + 1e-9, grid_step)
        gz = np.arange(np.ceil(Z.min() / grid_step) * grid_step, Z.max() + 1e-9, grid_step)
        GS, GZ = np.meshgrid(gs, gz)
        gv = LinearTriInterpolator(tri, cf)(GS, GZ)
        m = ~np.ma.getmaskarray(gv)
        fs = float(np.clip(0.85 * grid_step * pt_per_m / 4.2, 3.0, 6.5))   # "0.123C" ~ 4 x size wide
        ax.plot(s[vis], Z[vis], ".", color="0.35", ms=1.2, zorder=4)
        ax.plot(GS[m], GZ[m], "+", color="0.3", ms=3, mew=0.4, zorder=4)
        for x, z, v in zip(GS[m], GZ[m], np.asarray(gv)[m]):
            ax.annotate(cf_label(v), (x, z), xytext=(1, 1), textcoords="offset points", fontsize=fs, color="0.1",
                        zorder=5, **grid_halo_kw)
        lab_cell = 0
    else:
        # Labels go through the overlap-free placer (surfpatch.labels): next to the point if there is room, else
        # on a short leader, else left off (the + stays). Big scans are first thinned to one candidate per
        # label-sized cell so the labels that survive are spread evenly.
        place = cfg.get("label_place", False)          # experimental (2026-11-16); off = the original look
        if lab_cell == "auto" and place:
            lab_cell = 0 if vis.sum() <= cfg.get("label_all_max", 600) else (38 / pt_per_m, 13 / pt_per_m)
        elif lab_cell == "auto":                       # a label is ~24 x 9 pt at 6.5 pt type; keep them apart
            cell = (38 / pt_per_m, 13 / pt_per_m)
            nn = len(s) / max(1e-9, (s.max() - s.min() + 1) * (Z.max() - Z.min() + 1))
            lab_cell = 0 if nn * cell[0] * cell[1] < 0.6 and len(s) <= 400 else cell
        lm = label_mask(s, Z, lab_cell) & vis
        ax.plot(s[lm], Z[lm], "+", color="0.35", ms=5, mew=0.6, zorder=4)
        idx = np.flatnonzero(lm)
        if not place:
            for x, z, v in zip(s[lm], Z[lm], cf[lm]):
                ax.annotate(cf_label(v), (x, z), xytext=(2, 2), textcoords="offset points", fontsize=lab_fs,
                            color="0.1", zorder=5, **halo_kw)
        elif len(idx):
            n_lab, n_lead, n_cand = _placed_labels(ax, s, Z, cf, idx, side, s0, s1, z0, z1, pt_per_m, halo_kw, lab_fs)

    steps = [round(b, 2) for a, b in design.cor.steps() if s0 <= b <= s1]
    lines = {b: True for b in steps}
    for x in np.arange(np.ceil(s0 / g["minor_sta"]) * g["minor_sta"], s1 + 1e-6, g["minor_sta"]):
        lines.setdefault(round(x, 2), abs(x / g["major_sta"] - round(x / g["major_sta"])) < 1e-6)
    label_gap = 55 / pt_per_m                          # m: a station label is ~50 pt wide
    for x, major in sorted(lines.items()):
        st = GRID_MAJOR if major else GRID_MINOR
        ax.axvline(x, color=st["color"], lw=st["lw"], zorder=2)
        if x not in steps and any(abs(x - b) < label_gap for b in steps):
            continue                                   # the step's own label wins
        ax.text(x, z0 - 0.015 * (z1 - z0), fmt_sta(x), color=st["label"], fontsize=st["size"], ha="center",
                va="top", clip_on=False)
    for z in sorted(major_el + minor_el):
        if z0 <= z <= z1:
            st = GRID_MAJOR if z in major_el else GRID_MINOR
            ax.axhline(z, color=st["color"], lw=st["lw"], zorder=2)
            ax.text(1.01, z, f"EL. {z:.3f}", color=st["label"], fontsize=st["size"] + 1, ha="left", va="center",
                    transform=ax.get_yaxis_transform(), clip_on=False)
    ss = np.linspace(s0, s1, 300)
    lo, hi = design.cor.extent
    toe = np.array([design.wall_line(x, side)[1] if lo <= x <= hi else np.nan for x in ss])
    toe_shown = bool(((toe > z0) & (toe < z1)).any())
    if toe_shown:
        ax.plot(ss, toe, color="saddlebrown", lw=1.2, ls="--", zorder=2)
    fade_lo = bool(window and cfg.get("fade_overlap", True) and s.min() < wa - 1e-6)
    fade_hi = bool(window and cfg.get("fade_overlap", True) and s.max() > wb + 1e-6)
    if fade_lo:
        ax.axvspan(s0, wa, facecolor="white", edgecolor="none", alpha=0.68, zorder=3.5)
        ax.axvline(wa, color="0.3", lw=1.0, ls="--", zorder=3.6)
    if fade_hi:
        ax.axvspan(wb, s1, facecolor="white", edgecolor="none", alpha=0.68, zorder=3.5)
        ax.axvline(wb, color="0.3", lw=1.0, ls="--", zorder=3.6)
    dividers_shown = _draw_dividers(ax, cfg, side, wa, wb, s0, s1, z0, z1)
    regions_shown = _draw_regions(ax, cfg, side, wa, wb)
    above_shown = _draw_above_top(ax, design, side, sa, za, cfg) if av.any() else None
    ax.set_xlim(s0, s1); ax.set_ylim(z0, z1)
    if side == "R":           # right wall seen from the channel: station increases to the left
        ax.invert_xaxis()
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    pdf.savefig(fig, transparent=True)
    plt.close(fig)

    areas = band_areas(tri, cf, levels, window=(wa, wb))
    cfv = cf[vis]
    used = [i for i in range(len(colours)) if areas[i] > 0.005 or ((cfv >= levels[i]) & (cfv < levels[i + 1])).any()]
    keep = range(min(used), max(used) + 1)
    bar = {"kind": "colorbar", "top": "FILLS", "bottom": "CUTS",
           "bands": [{"color": as_drawn(colours[i]), "text": f"{areas[i]:.1f} m2"} for i in reversed(keep)],
           "breaks": ["0.000" if abs(levels[i]) < 1e-9 else f"{abs(levels[i]):.3f} {'C' if levels[i] < 0 else 'F'}"
                      for i in reversed(keep) if i > keep[0]]}
    return {"bar": bar, "area": float(areas.sum()), "toe_shown": toe_shown,
            "overlap_faded": fade_lo or fade_hi,
            "dividers": dividers_shown + regions_shown + ([above_shown] if above_shown else []),
            "above_top": int(av.sum()),
            "labels_all": not lab_cell and n_lab == n_cand, "labels": (n_lab, n_lead, n_cand),
            "label_grid": grid_step,
            "daylight": daylight,
            "bands": {f"{levels[i]:+.3f}..{levels[i + 1]:+.3f}": float(areas[i]) for i in keep}}


# ---------------------------------------------------------------- sheet

def sheet_job(cfg, design, scan_names, pages, map_pdf, out_pdf, stem=""):
    """sheetwrap job dict. String values in cfg["sheet"] may use {stem} (output name) and {prefix} (its first
    word, e.g. the date code of '261112-W-Wall-Scan')."""
    import re
    fill = {"stem": stem, "prefix": re.split(r"[-_ ]", stem)[0] if stem else ""}
    sc = {"drawing_no": "{prefix}-CF"}
    sc.update(cfg.get("sheet", {}))
    sc = {k: v.replace("{stem}", fill["stem"]).replace("{prefix}", fill["prefix"]) if isinstance(v, str) else v
          for k, v in sc.items()}
    title = sc.pop("title", "{wall} WALL - C-F MAP VS DESIGN")
    extra_notes = sc.pop("notes", [])
    scan = ", ".join(scan_names)
    job = {"extends": ["company"], "scale": f"AS SHOWN - {cfg['grid'].get('minor_sta', 5)} m STATION GRID, VE 1.0",
           "sheet_size": [1224, 792], "holes_label": "SCAN", "page_order": None, "checked_by": "",
           "revision": "0", "date": dt.date.today().isoformat()}
    job.update(sc)
    job.update({
        "input": str(map_pdf), "output": str(out_pdf),
        "sign_convention": [
            "C (CUT) = SCANNED ROCK IS INSIDE THE DESIGN LINE (STILL TO EXCAVATE). F (FILL) = SCANNED ROCK IS "
            "BEYOND THE DESIGN LINE (OVERBREAK).",
            "VALUES ARE DISTANCES (m) MEASURED SQUARE TO THE DESIGN WALL SURFACE, NOT VERTICAL OR HORIZONTAL.",
            "VIEW IS UNROLLED ALONG THE CL, LOOKING AT THE WALL FROM INSIDE THE CHANNEL.",
        ],
        "notes": [f"DESIGN: {design.rxl.name}.", f"SCAN: {scan}.",
                  "DISTANCES COMPUTED WITH " + ("CLOUDCOMPARE (CLOUD TO MESH) AND CHECKED AGAINST THE DESIGN SECTIONS."
                                                if pages and pages[0]["engine"] == "cloudcompare"
                                                else "THE DESIGN CROSS-SECTIONS."),
                  f"COLOURS ARE SHOWN ONLY INSIDE THE SCANNED OUTLINE (TRIANGLES WITH EDGES OVER {cfg['max_edge']:g} m "
                  "ARE GAPS AND ARE LEFT BLANK). AREAS ARE UNROLLED AREAS ON THE WALL."]
                 + [n.format(scan=scan, design=design.rxl.name) for n in extra_notes],
        "pages": [],
    })
    for i, p in enumerate(pages, 1):
        info, lr = p["info"], ("LT" if p["side"] == "L" else "RT")
        rng = f"{fmt_sta(p['s0'])} TO {fmt_sta(p['s1'])}"
        legend = [info["bar"],
                  {"kind": "line", "color": OUTLINE_C, "width": 1.0, "label": "OUTLINE OF THE SCANNED AREA"}]
        if info.get("daylight"):
            legend.append({"kind": "line", "color": DAYLIGHT_C, "width": 1.0,
                           "label": "DAYLIGHT LINE: CUT/FILL = 0.000 (SCAN ON THE DESIGN SURFACE)"})
        legend += [
                  {"kind": "line", "color": "#595959", "width": 0.7,
                   "label": "GRID: STATIONS AND ELEVATIONS (LIGHTER = MINOR)"},
                  ({"kind": "text", "sample": "+ 0.123C",
                    "label": f"VALUE (m) AT A {info['label_grid']:g} m GRID NODE, INTERPOLATED FROM THE SCAN; "
                             "DOTS = SCAN POINTS"} if info.get("label_grid") else
                   {"kind": "text", "sample": "+ 0.123C", "label": "SCAN POINT AND ITS VALUE (m)"
                    + ("" if p["labels_all"] else
                       "; VALUES LEFT OFF WHERE THEY WOULD OVERLAP" if p.get("label_place") else ", ONE PER CELL")})]
        if info["toe_shown"]:
            legend.append({"kind": "line", "color": "#8b4513", "width": 1.2, "dashed": True, "label": "DESIGN TOE (DASHED)"})
        if info.get("overlap_faded"):
            legend.append({"kind": "line", "color": "#4d4d4d", "width": 1.0, "dashed": True,
                           "label": "MATCHLINE (DASHED): FADED AREA SHOWN ON ADJACENT SHEET"})
        for div_leg in info.get("dividers") or []:
            legend.append(div_leg)
        z = p.get("_zone")
        z_name = z.get("name", "") if z else ""
        if z and z.get("title"):
            pg_title = z["title"].format(wall=p["wall"], zone=z_name) + f"\nSTA {rng}"
        elif z_name:
            pg_title = title.format(wall=p["wall"]) + f" ({z_name})\nSTA {rng}"
        else:
            pg_title = title.format(wall=p["wall"]) + f"\nSTA {rng}"
        sub = (z["subtitle"] if z and z.get("subtitle") else
               "UNROLLED ALONG CL, LOOKING AT THE WALL FROM THE CHANNEL  -  VE 1.0")
        page_dict = {
            "source_page": i,
            "title": pg_title,
            "wall_name": f"{p['wall']} ({'LEFT' if p['side'] == 'L' else 'RIGHT'}) WALL",
            "holes": f"{p['n']} POINTS, {info['area']:.1f} m2",
            "station": rng,
            "offset": f"{lr} {p['o0']:.1f} TO {p['o1']:.1f} m",
            "elevation": f"SCAN EL. {p['z0']:.1f} TO {p['z1']:.1f}",
            "views": [{"title": f"C-F MAP - {p['wall']} WALL" + (f" ({z_name})" if z_name else ""),
                       "subtitle": sub}],
            "legend": legend,
        }
        z_notes = []
        if z and z.get("note"):
            z_notes += [z["note"]] if isinstance(z["note"], str) else list(z["note"])
        nb = float(z.get("noise_buffer") or 0.0) if z else 0.0
        if nb > 0:
            z_notes.append(f"SCAN NOISE BUFFER: {nb:.3f} m ({nb * 1000:.0f} mm) APPLIED ON THE CUT SIDE FOR SCAN "
                           f"SCATTER; CUTS <= {nb:.3f} m SHOWN IN THE ON-GRADE BAND.")
        if z_notes:
            page_dict["notes"] = job["notes"] + [n.format(scan=scan, design=design.rxl.name) for n in z_notes]
        job["pages"].append(page_dict)
    return job


# ---------------------------------------------------------------- driver

def windows(s, length, align):
    """Station windows of `length` m (starting on a multiple of `align`) covering s; a short last window is
    merged into the previous one."""
    if not length or s.max() - s.min() <= length:
        return [(float(s.min()), float(s.max()))]
    a0 = np.floor(s.min() / align) * align
    edges = list(np.arange(a0, s.max(), length)) + [None]
    out = []
    for a, b in zip(edges, edges[1:]):
        b = float(s.max()) if b is None else float(b)
        if ((s >= a) & (s <= b)).any():
            out.append([float(max(a, s.min())), b])
    if len(out) > 1 and out[-1][1] - out[-1][0] < length / 4:
        tail = out.pop()
        out[-1][1] = tail[1]
    return [tuple(w) for w in out]


def _plan_segment(s, cfg):
    """Window a single contiguous zone segment using windows() or gap_split."""
    length, gap = cfg["sheet_length"], cfg.get("gap_split")
    if not gap:
        return windows(s, length, cfg["grid"]["major_sta"])
    xs = np.sort(np.asarray(s, float))
    step = float(cfg["grid"].get("minor_sta") or 5)
    out = []
    for cl in np.split(xs, np.flatnonzero(np.diff(xs) > gap) + 1):
        a, b = float(cl[0]), float(cl[-1])
        n = max(1, int(np.ceil((b - a) / (length * 1.05))))   # 5% slack: a 41 m stretch stays on one sheet
        cuts = [a] + [round((a + (b - a) * i / n) / step) * step for i in range(1, n)] + [b]
        out += [(cuts[i], cuts[i + 1]) for i in range(n) if cuts[i + 1] > cuts[i]]
    return out


def plan_windows(s, cfg, side=None):
    """Sheet windows for stations s: split at cfg['zones'] boundaries first (so zones never share a sheet),
    then apply windows() or cfg['gap_split'] inside each segment."""
    zs = zones_for_side(cfg, side)
    if not zs:
        return _plan_segment(s, cfg)
    s = np.asarray(s, float)
    segs = []
    cur = -np.inf
    for z in zs:
        if z["start"] > cur:
            segs.append((cur, z["start"], None))
        segs.append((z["start"], z["end"], z))
        cur = z["end"]
    segs.append((cur, np.inf, None))
    out = []
    for a, b, z in segs:
        if z is not None:
            m = (s >= a) & (s <= b)
        else:
            m = (s > a) & (s < b)
        if m.sum() < 3:
            continue
        sub = _plan_segment(s[m], cfg)
        if not sub:
            continue
        # Snap window edges that meet a zone boundary when scan points also exist past that boundary
        wa0, wb0 = sub[0]
        if np.isfinite(a) and (s < a).any():
            wa0 = float(a)
        sub[0] = (wa0, wb0)
        wa1, wb1 = sub[-1]
        if np.isfinite(b) and (s > b).any():
            wb1 = float(b)
        sub[-1] = (wa1, wb1)
        out += [(wa, wb) for wa, wb in sub if wb > wa]
    return out


def load_config(path_or_dict):
    if isinstance(path_or_dict, dict):
        cfg, base = dict(path_or_dict), Path.cwd()
    else:
        p = Path(path_or_dict)
        cfg, base = json.loads(p.read_text(encoding="utf-8-sig")), p.parent   # sig: PowerShell writes a BOM
    out = {**DEFAULTS, **cfg}
    out["grid"] = {**DEFAULTS["grid"], **cfg.get("grid", {})}
    rel = lambda v: str(v if Path(v).is_absolute() else base / v)
    out["alignment"] = rel(out["alignment"])
    if out.get("tcf"):
        out["tcf"] = rel(out["tcf"])
    if out.get("walls"):
        out["walls"] = {k: rel(v) for k, v in out["walls"].items()}
    if out.get("history") and out["history"].get("folder"):
        out["history"] = {**out["history"], "folder": rel(out["history"]["folder"])}
    zones = []
    for raw in out.get("zones") or []:
        z = dict(raw)
        a = float(z["start"]) if isinstance(z["start"], (int, float)) else parse_sta(str(z["start"]))
        b = float(z["end"]) if isinstance(z["end"], (int, float)) else parse_sta(str(z["end"]))
        if a == b:
            raise ValueError(f"zone {z.get('name', '')!r}: start and end stations are equal ({a})")
        z["start"], z["end"] = (a, b) if a < b else (b, a)
        nb = float(z.get("noise_buffer") or 0.0)
        if nb < 0:
            raise ValueError(f"zone {z.get('name', '')!r}: noise_buffer must be >= 0")
        z["noise_buffer"] = nb
        if nb > 0 and z.get("proud") is not None and abs(float(z["proud"])) < 1e-9:
            z["proud"] = nb
        if z.get("tcf"):
            z["tcf"] = rel(z["tcf"])
        if z.get("bands") or nb > 0:
            resolve_bands(out, z)                       # validate early
        zones.append(z)
    for i, z1 in enumerate(zones):
        for z2 in zones[i + 1:]:
            same_side = not z1.get("side") or not z2.get("side") or z1["side"] == z2["side"]
            if same_side and z1["start"] < z2["end"] - 1e-9 and z2["start"] < z1["end"] - 1e-9:
                raise ValueError(f"overlapping zones: {z1.get('name')!r} and {z2.get('name')!r}")
    out["zones"] = zones
    return out


def _changes_cover(cfg, design, scans, out, stem, sheet_pdf):
    """cfg["history"]: compare with earlier scans and put the 'changes since the last scan' page in front."""
    from . import cfchange
    h = cfg["history"]
    folder = Path(h["folder"])
    cands = [p for p in folder.glob(h.get("pattern", "*.csv")) if p.is_file()]
    prev = cfchange.find_previous(Path(scans[0]), cands, exclude=set(h.get("exclude", [])))
    res = cfchange.compare(cfg, scans, prev, design=design, quiet=True)
    cover = out / f"{stem} - changes cover.pdf"
    drawing_no = cfg.get("sheet", {}).get("drawing_no", "")
    cfchange.cover_page(res, cfg, cover, drawing_no=drawing_no.replace("{prefix}", re.split(r"[-_ ]", stem)[0]))
    final = cfchange.prepend(cover, sheet_pdf)
    return {"headline": cfchange.headline(res), "lines": cfchange.summary_lines(res), "cover": cover,
            "sheet": final, "compared_with": [p.name for _, p in res["named"]]}


def run(cfg, scans, out_dir, name=None, order="PNEZD", download=False, build_sheet=True):
    """Make the C-F map for scan files `scans`. Returns a summary dict (paths, per-wall stats)."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    from . import cc
    cfg = load_config(cfg)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    design = Design(cfg)
    names, P = read_scan(scans, design, order, download)
    if not len(P):
        raise ValueError("no scan points")
    al = design.al
    s, o = al.station_offset(P[:, 1], P[:, 0])
    lo, hi = design.cor.extent
    side = np.where(o < 0, "L", "R")
    ok = (s > lo) & (s < hi) & np.isin(side, list(design.walls))
    toe = np.array([design.wall_line(s[i], side[i])[1] if ok[i] else np.inf for i in range(len(s))])
    ok &= P[:, 2] >= toe + cfg["toe_margin"]
    above = np.zeros(len(P), bool)
    if cfg.get("above_top_margin") is not None:      # no wall design up there: hatch instead of a false fill
        top = np.array([design.wall_line(s[i], side[i])[3] if ok[i] else np.inf for i in range(len(s))])
        above = ok & (P[:, 2] > top + float(cfg["above_top_margin"]))
        ok &= ~above

    engine = cfg["engine"]
    if engine == "auto":
        engine = "cloudcompare" if cc.find_exe() else "section"
    d_sec = np.full(len(P), np.nan)
    d_sec[ok] = design.section_distance(s[ok], o[ok], P[ok, 2])
    if engine == "cloudcompare":
        V, F = design.mesh()
        d = np.full(len(P), np.nan)
        d[ok] = cc.c2m(P[ok], V, F, workdir=out / "cc")
    else:
        d = d_sec
    ok &= np.abs(d) <= cfg["max_dist"]
    # CloudCompare vs the design sections, away from steps/corners (there the nearest wall isn't in the section)
    ck = ok & ~design.near_step(s, cfg["max_dist"] + 2.0)
    check = float(np.nanmax(np.abs(d - d_sec)[ck])) if ck.any() else 0.0

    stem = name or Path(scans[0]).stem
    with open(out / f"{stem} distances.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["P", "E", "N", "Z", "station", "offset", "used", "dist", "dist_section", "note"])
        for i in range(len(P)):
            w.writerow([names[i] if i < len(names) else "", *np.round(P[i], 3), round(s[i], 3), round(o[i], 3),
                        int(ok[i]), "" if np.isnan(d[i]) else round(d[i], 3),
                        "" if np.isnan(d_sec[i]) else round(d_sec[i], 3),
                        "ABOVE DESIGN WALL TOP" if above[i] else ""])

    wall_plans = []
    for sd in ("L", "R"):
        k = ok & (side == sd)
        if k.sum() < 3:
            continue
        ss, zz, dd = s[k], P[k, 2], d[k]
        cell = cfg["thin_cell"]
        if cell == "auto":
            cell = 0.1 if k.sum() > 20000 else 0
        if cell:
            ss, zz, dd = thin(ss, zz, dd, cell)
        wins = [(wa, wb) for wa, wb in plan_windows(ss, cfg, side=sd)
                if ((ss >= wa - 2 * cfg["max_edge"]) & (ss <= wb + 2 * cfg["max_edge"])).sum() >= 3
                and (k & (s >= wa) & (s <= wb)).sum() >= 1]
        if wins:
            wall_plans.append((sd, k, ss, zz, dd, wins))
    n_pages = sum(len(w) for *_, w in wall_plans)
    page_cfg = dict(cfg)
    if page_cfg.get("label_halo", "auto") == "auto":
        page_cfg["label_halo"] = "box" if n_pages > 4 else "stroke"
    map_pdf = out / f"{stem} C-F MAP - views.pdf"
    pages = []
    with PdfPages(map_pdf) as pdf:
        for sd, k, ss, zz, dd, wins in wall_plans:
            for wa, wb in wins:
                z_cfg = zone_for(cfg, 0.5 * (wa + wb), side=sd)
                bands = resolve_bands(cfg, z_cfg)
                near = (ss >= wa - 2 * cfg["max_edge"]) & (ss <= wb + 2 * cfg["max_edge"])
                kin = k & (s >= wa) & (s <= wb)
                ka = above & (side == sd) & (s >= wa - 2 * cfg["max_edge"]) & (s <= wb + 2 * cfg["max_edge"])
                info = map_page(pdf, design, ss[near], zz[near], dd[near], sd, page_cfg, bands, window=(wa, wb),
                                above=(s[ka], P[ka, 2]))
                nl, nld, nc = info["labels"]
                if nc:
                    print(f"  labels {fmt_sta(wa)}..{fmt_sta(wb)}: {nl} of {nc} placed ({nld} on leaders)")
                pages.append({"side": sd, "wall": cfg["wall_names"].get(sd, sd), "info": info,
                              "zone": z_cfg.get("name") if z_cfg else None, "_zone": z_cfg,
                              "n": int(kin.sum()), "s0": float(s[kin].min()), "s1": float(s[kin].max()),
                              "o0": float(np.abs(o[kin]).min()), "o1": float(np.abs(o[kin]).max()),
                              "z0": float(P[kin, 2].min()), "z1": float(P[kin, 2].max()), "engine": engine,
                              "labels_all": info["labels_all"], "label_place": bool(cfg.get("label_place"))})
    if not pages:
        raise ValueError("no wall has 3 or more usable scan points")
    out_pdf = out / f"{stem} C-F MAP - TB.pdf"
    job_path = out / f"{stem} C-F MAP - sheet.json"
    job_path.write_text(json.dumps(sheet_job(cfg, design, [Path(p).name for p in scans], pages, map_pdf, out_pdf,
                                             stem), indent=2))
    built = False
    if build_sheet:
        r = subprocess.run([sys.executable, "-m", "sheetwrap", "build", str(job_path)], capture_output=True, text=True)
        built = r.returncode == 0
        if not built:
            print(f"sheetwrap did not build the sheet: {(r.stderr or r.stdout).strip()[-400:]}")
    changes = None
    if built and cfg.get("history"):
        changes = _changes_cover(cfg, design, scans, out, stem, out_pdf)
    return {"engine": engine, "points": len(P), "used": int(ok.sum()), "above_top": int(above.sum()),
            "check_max_diff": check, "changes": changes,
            "views": map_pdf, "job": job_path, "sheet": out_pdf if built else None,
            "walls": [{k: v for k, v in p.items() if k not in ("info", "_zone")} | {"area": p["info"]["area"],
                                                                                   "bands": p["info"]["bands"]} for p in pages]}
