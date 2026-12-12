"""COGO / drafting from a command file: points, lines, curves, offsets, fillets, intersections, elevations.

    surfpatch cogo SCRIPT.cogo --out DIR

One command per line, site metres (northing before easting), bearings as grid azimuths (45.5, 45-30-00,
45°30'00") or quadrant bearings (N45-30E). `#` starts a comment. Names with spaces go in quotes.
Every command is logged with what it produced, so the report shows how each point was derived.

Points
    point NAME N E [Z]
    point NAME from P brg BEARING dist D              (also: az; dist is horizontal)
    point NAME from P angle A back Q dist D           angle right (clockwise) from the backsight Q
    point NAME along ENT D [offset O]                 D m along ENT from its start, O + right / - left
    point NAME station STA [offset O] [on ALIGN]      on a loaded alignment
    point NAME int E1 E2 [near P]                     intersection of two lines / arcs / polylines (lines are
                                                      extended; `near` picks among several hits)
    point NAME brgbrg P1 B1 P2 B2                     bearing-bearing intersection
    point NAME distdist P1 D1 P2 D2 left|right        distance-distance, side of the line P1 -> P2
    point NAME brgdist P1 B1 P2 D2 [near|far]         bearing from P1 meets distance from P2
    point NAME perp P ENT                             nearest point of ENT to P (the foot of the perpendicular
                                                      when it falls on ENT, else ENT's nearer end)
    point NAME mid P Q
    points PREFIX divide ENT N                        N + 1 points PREFIX1.. equally spaced
    points PREFIX every ENT STEP                      every STEP m from the start, end included
  Elevation, on any point command: z Z | dz DZ (from the base point) | grade G% (from the base point)
                                    | surf SURF [zoff DZ]

Lines and curves (each command names what it makes)
    line NAME P Q
    pline NAME P1 P2 ... [closed]
    arc NAME 3pt P1 P2 P3
    arc NAME center C from P to Q [cw|ccw]            radius = C to P; Q gives the end direction
    curve NAME after ENT radius R (delta A | length L) left|right    tangent from the end of ENT
    offset NAME ENT D left|right
    fillet NAME L1 L2 R                               trims L1 and L2 (same names) and adds the arc NAME
    chamfer NAME L1 L2 D1 [D2]
    trim L CUTTER start|end                           keep that end of L
    extend L BOUNDARY start|end
    join NAME E1 E2 ... [tol MM]                      one polyline from pieces that meet end to end
    offset-slope NAME ENT D left|right (dz DZ | slope S [up|down])   3D parallel offset with vertical shift or slope
    reverse ENT                                       flip direction of a line, arc, or polyline
    explode PREFIX ENT                                split a polyline into individual named segments PREFIX1..
    break NAME1 NAME2 ENT (at P | dist D)             split a line or polyline at point P or distance D (m)
    densify NAME ENT every STEP                       resample line/polyline every STEP m (interpolating Z)
    weed NAME ENT tol XY [z Z]                        simplify polyline preserving horizontal shape and grade breaks
    hachures PREFIX TOP TOE step S [short R]          alternating slope ticks from TOP toward TOE
    copy NAME ENT dn DN de DE [dz DZ]      move ENT dn DN de DE [dz DZ]
    rotate NAME ENT about P angle A                   copy, turned A degrees clockwise about P
    mirror NAME ENT axis L                            copy, reflected through line L
    delete NAME

Elevations on lines:  elev ENT z Z | elev ENT grade Z1 Z2 | elev ENT surf SURF [zoff DZ]
                      elev P z Z | elev P surf SURF [zoff DZ]

Files and settings
    load surface NAME FILE                            LandXML TIN or DXF mesh
    load alignment NAME FILE [name ALN]               .rxl or LandXML alignment
    load points FILE                                  CSV (PNEZD / header) or DXF POINTs
    load lines FILE [layer L]                         DXF / LandXML lines (DXF arcs and bulges stay exact)
    layer NAME                                        layer for what follows (default COGO)
    origin N E                                        local frame origin (default: the first point)

Reports
    inverse P Q          inverse ENT          area ENT

Outputs: `<name>.dxf` (named points and linework for TBC: LINE, LWPOLYLINE with bulges at one elevation, 3D
POLYLINE where elevations vary along a curve), `<name>.xml` (LandXML PlanFeatures with true lines and curves),
`<name> points.csv` (P,N,E,Z,D: named points, then the key points of each line: ends, PC / PT, curve centres),
`<name> log.txt` (every command and its result), `<name>.pdf` (11x17 plan + point table).

Built on liftdraft.cad (local millimetres), which must be installed alongside.
"""
from __future__ import annotations

import math
import os
import re
import shlex

import numpy as np

from .linework import fmt_az, fmt_quadrant, parse_angle, parse_bearing


class CogoError(ValueError):
    pass


def _cad():
    try:
        from liftdraft import cad
    except ImportError as e:  # pragma: no cover - depends on the hub install
        raise CogoError("cogo needs liftdraft (the hub's drafting tool) installed in the same Python") from e
    return cad


# ---------------------------------------------------------------- geometry helpers (local millimetres)


def elements(ent):
    """[(kind 'L'|'A', obj, length mm)]: obj = (a, b) for a line, an Arc for a curve."""
    cad = _cad()
    if isinstance(ent, cad.Seg):
        return [("L", (ent.a, ent.b), ent.length)]
    if isinstance(ent, cad.Arc):
        return [("A", ent, ent.arc_length)]
    out = []
    for a, b, bulge in ent.segments():
        if abs(bulge) < 1e-12:
            out.append(("L", (a, b), math.hypot(b.x - a.x, b.y - a.y)))
        else:
            arc = cad.arc_from_bulge(a, b, bulge)
            out.append(("A", arc, arc.arc_length))
    return out


def node_chainages(ent):
    """Chainage (mm) of each elevation node: line / arc ends, or every polyline vertex (closed: + the start)."""
    els = elements(ent)
    ch = np.r_[0.0, np.cumsum([e[2] for e in els])]
    return ch


def length(ent):
    return float(sum(e[2] for e in elements(ent)))


def _arc_frac_point(arc, t):
    return arc.point_at_frac(t)


def point_at(ent, d):
    """(Pt, unit tangent (ux, uy)) at chainage d mm along ent. Lines extend past their ends."""
    cad = _cad()
    els = elements(ent)
    total = sum(e[2] for e in els)
    acc = 0.0
    for k, (kind, obj, L) in enumerate(els):
        last = k == len(els) - 1
        if d <= acc + L or last:
            s = d - acc
            if kind == "L":
                a, b = obj
                ux, uy = (b.x - a.x) / L, (b.y - a.y) / L
                return cad.Pt(a.x + ux * s, a.y + uy * s), (ux, uy)
            arc = obj
            t = min(max(s / L, 0.0), 1.0) if L > 0 else 0.0
            p = arc.point_at_frac(t)
            rx, ry = (p.x - arc.center.x) / arc.radius, (p.y - arc.center.y) / arc.radius
            u = (-ry, rx) if arc.ccw else (ry, -rx)
            return p, u
        acc += L
    raise CogoError(f"chainage {d / 1000:.3f} m is past the end ({total / 1000:.3f} m)")


def project(ent, p):
    """(chainage mm, foot Pt, distance mm) of the nearest point of ent to p."""
    cad = _cad()
    best = None
    acc = 0.0
    for kind, obj, L in elements(ent):
        if kind == "L":
            a, b = obj
            if L <= 0:
                acc += L
                continue
            ux, uy = (b.x - a.x) / L, (b.y - a.y) / L
            s = min(max((p.x - a.x) * ux + (p.y - a.y) * uy, 0.0), L)
            f = cad.Pt(a.x + ux * s, a.y + uy * s)
        else:
            arc = obj
            ang = math.atan2(p.y - arc.center.y, p.x - arc.center.x)
            a0 = math.atan2(arc.start.y - arc.center.y, arc.start.x - arc.center.x)
            sw = arc.sweep_rad
            rel = (ang - a0) % (2 * math.pi) if arc.ccw else (a0 - ang) % (2 * math.pi)
            if rel > sw:  # outside the arc: the nearer end
                rel = sw if (rel - sw) < (2 * math.pi - rel) else 0.0
            s = rel * arc.radius
            f = arc.point_at_frac(rel / sw if sw > 0 else 0.0)
        dd = math.hypot(p.x - f.x, p.y - f.y)
        if best is None or dd < best[2] - 1e-9:
            best = (acc + s, f, dd)
        acc += L
    return best


# ---------------------------------------------------------------- the interpreter


class Cogo:
    def __init__(self, base="."):
        self.cad = _cad()
        self.base = base
        self.N0 = self.E0 = None
        self.points = {}        # name -> [n, e, z|None, layer]
        self.ents = {}          # name -> {"geom", "z" (list | None), "layer"}
        self.surfaces = {}
        self.alignments = {}
        self.layer = "COGO"
        self.log = []           # (line no, command, result)
        self.reports = []

    # frame
    def L(self, n, e):
        if self.N0 is None:
            self.N0, self.E0 = math.floor(n / 1000) * 1000.0, math.floor(e / 1000) * 1000.0
        return self.cad.Pt((e - self.E0) * 1000.0, (n - self.N0) * 1000.0)

    def S(self, p):
        return self.N0 + p.y / 1000.0, self.E0 + p.x / 1000.0

    # lookups
    def pt(self, name):
        if name not in self.points:
            raise CogoError(f"no point named {name!r}")
        n, e, z, _ = self.points[name]
        return self.L(n, e), z

    def ent(self, name):
        if name not in self.ents:
            raise CogoError(f"no line / curve named {name!r}")
        return self.ents[name]

    def _num(self, v, what):
        try:
            return float(v)
        except (TypeError, ValueError):
            raise CogoError(f"{what}: expected a number, got {v!r}") from None

    def add_point(self, name, p, z, note):
        n, e = self.S(p)
        replaced = name in self.points
        self.points[name] = [n, e, z, self.layer]
        zt = "" if z is None else f"  Z {z:.3f}"
        return f"{name}: N {n:.4f}  E {e:.4f}{zt}  ({note}){' - replaced' if replaced else ''}"

    def add_ent(self, name, geom, z, note=""):
        cad = self.cad
        if isinstance(geom, (cad.Seg, cad.Arc, cad.Polyline2D)):
            geom = _renamed(geom, name, self.layer)
        replaced = name in self.ents
        self.ents[name] = {"geom": geom, "z": z, "layer": self.layer}
        return f"{name}: {describe(self, geom)}{(' ' + note) if note else ''}{' - replaced' if replaced else ''}"

    def z_at(self, name, d):
        e = self.ent(name)
        if e["z"] is None or any(v is None for v in e["z"]):
            return None
        ch = node_chainages(e["geom"])
        z = np.asarray(e["z"], float)
        if len(z) != len(ch):
            z = np.r_[z, z[:1]] if len(z) + 1 == len(ch) else None
            if z is None:
                return None
        if d <= ch[0]:
            g = (z[1] - z[0]) / (ch[1] - ch[0]) if ch[1] > ch[0] else 0
            return float(z[0] + g * (d - ch[0]))
        if d >= ch[-1]:
            g = (z[-1] - z[-2]) / (ch[-1] - ch[-2]) if ch[-1] > ch[-2] else 0
            return float(z[-1] + g * (d - ch[-1]))
        return float(np.interp(d, ch, z))

    def ent_z_from(self, src, geom):
        """Elevation nodes for `geom` (made from entity src) by projecting each node onto src."""
        e = self.ents.get(src)
        if e is None or e["z"] is None:
            return None
        out = []
        for p in node_points(self.cad, geom):
            d, _, _ = project(e["geom"], p)
            # lines carry on past their ends: use the extended chainage
            g = e["geom"]
            if isinstance(g, self.cad.Seg):
                ux, uy = g.unit_vec
                d = (p.x - g.a.x) * ux + (p.y - g.a.y) * uy
            out.append(self.z_at(src, d))
        return out

    # elevation options on point commands
    def _z_opts(self, kv, base_z=None, base_pt=None, new_pt=None):
        if "z" in kv:
            return self._num(kv["z"], "z")
        if "surf" in kv:
            s = self.surfaces.get(kv["surf"])
            if s is None:
                raise CogoError(f"no surface named {kv['surf']!r} (load surface NAME FILE)")
            n, e = self.S(new_pt)
            z = float(s(np.array([e]), np.array([n]))[0])
            if not np.isfinite(z):
                raise CogoError(f"point is off surface {kv['surf']}")
            return z + float(kv.get("zoff", 0.0))
        if "dz" in kv:
            if base_z is None:
                raise CogoError("dz needs a base point with an elevation")
            return base_z + self._num(kv["dz"], "dz")
        if "grade" in kv:
            if base_z is None:
                raise CogoError("grade needs a base point with an elevation")
            g = self._num(str(kv["grade"]).rstrip("%"), "grade")
            d = math.hypot(new_pt.x - base_pt.x, new_pt.y - base_pt.y) / 1000.0
            return base_z + g / 100.0 * d
        return None

    # ------------------------------------------------------------ run
    def run_text(self, text):
        for no, raw in enumerate(text.splitlines(), 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            try:
                tok = shlex.split(line, posix=True)
            except ValueError as e:
                raise CogoError(f"line {no}: {e}") from None
            try:
                out = self.do(tok)
            except CogoError as e:
                raise CogoError(f"line {no} ({line}): {e}") from None
            except (ValueError, KeyError, ZeroDivisionError) as e:
                raise CogoError(f"line {no} ({line}): {e}") from None
            self.log.append((no, line, out))

    def do(self, t):
        cmd = t[0].lower().replace("-", "_")
        fn = getattr(self, "c_" + cmd, None)
        if fn is None:
            raise CogoError(f"unknown command {t[0]!r}")
        return fn(t[1:])

    # ------------------------------------------------------------ settings / files
    def c_layer(self, a):
        self.layer = a[0]
        return f"layer {a[0]}"

    def c_origin(self, a):
        if self.points or self.ents:
            raise CogoError("origin must come before any point or line")
        self.N0, self.E0 = self._num(a[0], "N"), self._num(a[1], "E")
        return f"origin N {self.N0} E {self.E0}"

    def _file(self, f):
        return f if os.path.isabs(f) else os.path.normpath(os.path.join(self.base, f))

    def c_load(self, a):
        what = a[0].lower()
        if what == "surface":
            from .compare import Sampler
            from .linework import read_ground
            P, F = read_ground(self._file(a[2]))
            self.surfaces[a[1]] = Sampler(P, F)
            return f"surface {a[1]}: {len(P)} points, {len(F)} faces from {os.path.basename(a[2])}"
        if what == "alignment":
            kv = _kv(a[3:])
            from types import SimpleNamespace

            from .stocheck import load_centreline
            path, cl = load_centreline({"_base": self.base, "alignment": a[2], "alignment_name": kv.get("name")})
            self.alignments[a[1]] = cl.alignment
            return f"alignment {a[1]}: {os.path.basename(path)}, {cl.alignment.start:.3f} to {cl.alignment.end:.3f}"
        if what == "points":
            from .inverse import read_points
            pts = read_points(self._file(a[1]))
            for name, n, e, z, code in pts:
                self.L(n, e)
                self.points[str(name)] = [n, e, z, self.layer]
            return f"{len(pts)} points from {os.path.basename(a[1])}"
        if what == "lines":
            kv = _kv(a[2:])
            return self._load_lines(self._file(a[1]), kv.get("layer"))
        raise CogoError("load surface | alignment | points | lines")

    def _load_lines(self, path, layer):
        cad = self.cad
        n = 0
        if path.lower().endswith(".dxf"):
            from .inverse import read_geometry
            for name, lay, els in read_geometry(path, [layer] if layer else None):
                verts, bulges, zs = [], [], []
                for el in els:
                    a = el["a"]
                    if not verts:
                        verts.append(self.L(a[0], a[1]))
                        zs.append(a[2])
                    if el["kind"] == "arc":
                        bulges.append(math.tan(math.radians(el["delta"]) / 4) * (1 if el["ccw"] else -1))
                    else:
                        bulges.append(0.0)
                    verts.append(self.L(el["b"][0], el["b"][1]))
                    zs.append(el["b"][2])
                closed = len(verts) > 2 and math.hypot(verts[0].x - verts[-1].x, verts[0].y - verts[-1].y) < 1e-3
                if closed:
                    verts, zs = verts[:-1], zs[:-1]
                old = self.layer
                self.layer = lay
                self.add_ent(name, cad.Polyline2D(verts, bulges, closed, lay, name), list(map(float, zs)))
                self.layer = old
                n += 1
        else:
            from .linework import read_lines
            for ln in read_lines(path, [layer] if layer else None):
                verts = [self.L(p[0], p[1]) for p in ln.pts]
                z = [None if not np.isfinite(v) else float(v) for v in ln.pts[:, 2]]
                old = self.layer
                self.layer = ln.layer
                self.add_ent(ln.name, cad.Polyline2D(verts, [], ln.closed, ln.layer, ln.name),
                             None if all(v is None for v in z) else z)
                self.layer = old
                n += 1
        return f"{n} lines from {os.path.basename(path)}"

    # ------------------------------------------------------------ points
    def c_point(self, a):
        cad = self.cad
        name = a[0]
        if len(a) < 2:
            raise CogoError("point NAME ...")
        mode = a[1].lower()
        if _isnum(a[1]):
            n, e = self._num(a[1], "N"), self._num(a[2], "E")
            z = self._num(a[3], "Z") if len(a) > 3 and _isnum(a[3]) else None
            p = self.L(n, e)
            kv = _kv(a[3 + (z is not None):])
            if z is None:
                z = self._z_opts(kv, new_pt=p)
            return self.add_point(name, p, z, "given")
        kv = _kv(a[2:])
        if mode == "from":
            base, bz = self.pt(a[2])
            kv = _kv(a[3:])
            d = self._num(kv.get("dist"), "dist") * 1000
            if "brg" in kv or "az" in kv:
                brg = parse_bearing(kv.get("brg", kv.get("az")))
                note = f"from {a[2]} {fmt_az(brg)} {d / 1000:.3f} m"
            elif "angle" in kv:
                bs, _ = self.pt(kv["back"])
                back_az = math.degrees(math.atan2(bs.x - base.x, bs.y - base.y))
                brg = (back_az + parse_angle(kv["angle"])) % 360
                note = f"from {a[2]}, angle right {kv['angle']} from {kv['back']} = {fmt_az(brg)}, {d / 1000:.3f} m"
            else:
                raise CogoError("point NAME from P brg B dist D  (or angle A back Q dist D)")
            p = cad.line_bearing(base, brg, d).b
            return self.add_point(name, p, self._z_opts(kv, bz, base, p), note)
        if mode == "along":
            ent = self.ent(a[2])
            d = self._num(a[3], "distance") * 1000
            kv = _kv(a[4:])
            p, (ux, uy) = point_at(ent["geom"], d)
            off = float(kv.get("offset", 0.0)) * 1000
            p2 = cad.Pt(p.x + uy * off, p.y - ux * off)       # + right of the direction of travel
            z = self._z_opts(kv, self.z_at(a[2], d), p, p2)
            if z is None and "z" not in kv and off == 0:
                z = self.z_at(a[2], d)
            return self.add_point(name, p2, z, f"{d / 1000:.3f} m along {a[2]}, offset {off / 1000:+.3f}")
        if mode == "station":
            sta = self._num(a[2], "station")
            kv = _kv(a[3:])
            alns = self.alignments
            key = kv.get("on") or (next(iter(alns)) if len(alns) == 1 else None)
            if key not in alns:
                raise CogoError("load an alignment first (and name it with `on` when there are several)")
            off = float(kv.get("offset", 0.0))
            n, e = alns[key].point(sta, off)
            p = self.L(float(n), float(e))
            return self.add_point(name, p, self._z_opts(kv, new_pt=p), f"station {sta:.3f} offset {off:+.3f} on {key}")
        if mode == "int":
            e1, e2 = self.ent(a[2]), self.ent(a[3])
            kv = _kv(a[4:])
            hits = intersections(cad, e1["geom"], e2["geom"])
            if not hits:
                raise CogoError(f"{a[2]} and {a[3]} do not meet")
            if "near" in kv:
                q, _ = self.pt(kv["near"])
                hits.sort(key=lambda h: math.hypot(h.x - q.x, h.y - q.y))
            elif len(hits) > 1:
                raise CogoError(f"{a[2]} and {a[3]} meet {len(hits)} times: add near P")
            p = hits[0]
            z = self._z_opts(kv, new_pt=p)
            if z is None:
                z = self.z_at(a[2], _proj_ch(e1["geom"], p, cad))
            return self.add_point(name, p, z, f"intersection of {a[2]} and {a[3]}")
        if mode == "brgbrg":
            p1, _ = self.pt(a[2])
            p2, _ = self.pt(a[4])
            s1 = cad.line_bearing(p1, parse_bearing(a[3]), 1000.0)
            s2 = cad.line_bearing(p2, parse_bearing(a[5]), 1000.0)
            p = cad.intersect_lines(s1, s2, infinite=True)
            if p is None:
                raise CogoError("the bearings are parallel")
            return self.add_point(name, p, self._z_opts(_kv(a[6:]), new_pt=p), f"bearing-bearing from {a[2]}, {a[4]}")
        if mode == "distdist":
            p1, _ = self.pt(a[2])
            p2, _ = self.pt(a[4])
            hits = cad.intersect_circles(p1, self._num(a[3], "D1") * 1000, p2, self._num(a[5], "D2") * 1000)
            if not hits:
                raise CogoError("the distances do not reach each other")
            side = a[6].lower() if len(a) > 6 else ""
            if len(hits) == 2 and side not in ("left", "right"):
                raise CogoError("two solutions: add left or right (of the line P1 -> P2)")
            p = hits[0] if (len(hits) == 1 or side == "left") else hits[1]
            return self.add_point(name, p, self._z_opts(_kv(a[7:]), new_pt=p),
                                  f"distance-distance from {a[2]}, {a[4]}, {side or 'tangent'}")
        if mode == "brgdist":
            p1, _ = self.pt(a[2])
            p2, _ = self.pt(a[4])
            s = cad.line_bearing(p1, parse_bearing(a[3]), 1000.0)
            hits = cad.intersect_line_circle(s, p2, self._num(a[5], "D2") * 1000, infinite=True)
            hits = [h for h in hits if (h.x - p1.x) * (s.b.x - p1.x) + (h.y - p1.y) * (s.b.y - p1.y) >= -1e-6]
            if not hits:
                raise CogoError("the bearing line does not reach that distance")
            which = a[6].lower() if len(a) > 6 and a[6].lower() in ("near", "far") else "near"
            hits.sort(key=lambda h: math.hypot(h.x - p1.x, h.y - p1.y))
            p = hits[0] if which == "near" else hits[-1]
            return self.add_point(name, p, self._z_opts(_kv(a[7:] if len(a) > 6 else []), new_pt=p),
                                  f"bearing-distance from {a[2]}, {a[4]}, {which}")
        if mode == "perp":
            q, _ = self.pt(a[2])
            e = self.ent(a[3])
            d, f, dd = project(e["geom"], q)
            z = self._z_opts(_kv(a[4:]), new_pt=f)
            if z is None:
                z = self.z_at(a[3], d)
            return self.add_point(name, f, z, f"foot from {a[2]} on {a[3]}: {d / 1000:.3f} m along, "
                                              f"{dd / 1000:.3f} m off")
        if mode == "mid":
            p1, z1 = self.pt(a[2])
            p2, z2 = self.pt(a[3])
            p = cad.Pt((p1.x + p2.x) / 2, (p1.y + p2.y) / 2)
            z = self._z_opts(_kv(a[4:]), new_pt=p)
            if z is None and z1 is not None and z2 is not None:
                z = (z1 + z2) / 2
            return self.add_point(name, p, z, f"midpoint of {a[2]}, {a[3]}")
        raise CogoError(f"point: unknown form {a[1]!r}")

    def c_points(self, a):
        pre, mode, en = a[0], a[1].lower(), a[2]
        e = self.ent(en)
        L = length(e["geom"])
        if mode == "divide":
            n = int(a[3])
            if n < 1:
                raise CogoError("divide into at least 1")
            ds = [L * i / n for i in range(n + 1)]
        elif mode == "every":
            st = self._num(a[3], "step") * 1000
            ds = list(np.arange(0, L + 1e-6, st))
            if L - ds[-1] > 1e-3:
                ds.append(L)
        else:
            raise CogoError("points PREFIX divide ENT N | every ENT STEP")
        out = []
        for i, d in enumerate(ds, 1):
            p, _ = point_at(e["geom"], d)
            out.append(self.add_point(f"{pre}{i}", p, self.z_at(en, d), f"{d / 1000:.3f} m along {en}"))
        return f"{len(out)} points {pre}1..{pre}{len(out)}\n" + "\n".join("    " + o for o in out)

    def c_elev(self, a):
        name, mode = a[0], a[1].lower()
        kv = _kv(a[1:])
        if name in self.points:
            p, _ = self.pt(name)
            z = self._z_opts(kv, new_pt=p)
            self.points[name][2] = z
            return f"{name}: Z {z:.3f}"
        e = self.ent(name)
        nodes = node_points(self.cad, e["geom"])
        if mode == "z":
            z = [self._num(a[2], "z")] * len(nodes)
        elif mode == "grade":
            z1, z2 = self._num(a[2], "Z1"), self._num(a[3], "Z2")
            ch = node_chainages(e["geom"])[:len(nodes)]
            total = length(e["geom"])
            z = [z1 + (z2 - z1) * c / total for c in ch]
        elif mode == "surf":
            s = self.surfaces.get(a[2])
            if s is None:
                raise CogoError(f"no surface named {a[2]!r}")
            ne = np.array([self.S(p) for p in nodes])
            z = s(ne[:, 1], ne[:, 0]) + float(kv.get("zoff", 0.0))
            if not np.all(np.isfinite(z)):
                raise CogoError(f"{name} runs off surface {a[2]} (drape it with `surfpatch drape` instead)")
            z = [float(v) for v in z]
        else:
            raise CogoError("elev ENT z Z | grade Z1 Z2 | surf SURF [zoff DZ]")
        e["z"] = z
        return f"{name}: elevations {', '.join(f'{v:.3f}' for v in z[:6])}{' ...' if len(z) > 6 else ''}"

    # ------------------------------------------------------------ lines
    def c_line(self, a):
        p, zp = self.pt(a[1])
        q, zq = self.pt(a[2])
        return self.add_ent(a[0], self.cad.line(p, q), [zp, zq])

    def c_pline(self, a):
        closed = a[-1].lower() == "closed"
        names = a[1:-1] if closed else a[1:]
        pts = [self.pt(n) for n in names]
        return self.add_ent(a[0], self.cad.Polyline2D([p for p, _ in pts], [], closed), [z for _, z in pts])

    def c_arc(self, a):
        cad = self.cad
        if a[1].lower() == "3pt":
            (p1, z1), (p2, _), (p3, z3) = self.pt(a[2]), self.pt(a[3]), self.pt(a[4])
            return self.add_ent(a[0], cad.arc_3pt(p1, p2, p3), [z1, z3])
        if a[1].lower() == "center":
            c, _ = self.pt(a[2])
            kv = _kv(a[3:])
            p, zp = self.pt(kv["from"])
            q, zq = self.pt(kv["to"])
            r = math.hypot(p.x - c.x, p.y - c.y)
            ccw = not any(x.lower() == "cw" for x in a[3:])
            a0 = math.degrees(math.atan2(p.y - c.y, p.x - c.x))
            a1 = math.degrees(math.atan2(q.y - c.y, q.x - c.x))
            arc = cad.arc_center(c, r, a0, a1, ccw)
            off = abs(math.hypot(q.x - c.x, q.y - c.y) - r) / 1000
            note = f"(the end point is {off:.3f} m off the circle; the arc stops on its direction)" if off > 5e-4 else ""
            return self.add_ent(a[0], arc, [zp, zq if off <= 5e-4 else None], note)
        raise CogoError("arc NAME 3pt P1 P2 P3 | arc NAME center C from P to Q [cw|ccw]")

    def c_curve(self, a):
        cad = self.cad
        name, src = a[0], self.ent(a[2] if a[1].lower() == "after" else a[1])
        kv = _kv(a[3:])
        R = self._num(kv["radius"], "radius") * 1000
        turn = "left" if any(x.lower() == "left" for x in a) else ("right" if any(x.lower() == "right" for x in a)
                                                                    else None)
        if turn is None:
            raise CogoError("curve: say left or right")
        if "delta" in kv:
            delta = math.radians(parse_angle(kv["delta"]))
        elif "length" in kv:
            delta = self._num(kv["length"], "length") * 1000 / R
        else:
            raise CogoError("curve: give delta A or length L")
        Ltot = length(src["geom"])
        p, (ux, uy) = point_at(src["geom"], Ltot)
        nx, ny = (-uy, ux) if turn == "left" else (uy, -ux)
        c = cad.Pt(p.x + nx * R, p.y + ny * R)
        a0 = math.degrees(math.atan2(p.y - c.y, p.x - c.x))
        a1 = a0 + (math.degrees(delta) if turn == "left" else -math.degrees(delta))
        arc = cad.arc_center(c, R, a0, a1, turn == "left")
        z0 = self.z_at(a[2] if a[1].lower() == "after" else a[1], Ltot)
        return self.add_ent(name, arc, [z0, z0], f"tangent from the end of {a[2]}")

    def c_offset(self, a):
        cad = self.cad
        name, src = a[0], a[1]
        e = self.ent(src)
        d = self._num(a[2], "distance") * 1000
        side = a[3].lower()
        if side not in ("left", "right"):
            raise CogoError("offset NAME ENT D left|right")
        g = e["geom"]
        if isinstance(g, cad.Seg):
            new = cad.offset_seg(g, d, side)
            z = list(e["z"]) if e["z"] else None
        elif isinstance(g, cad.Arc):
            outward = (side == "right") == g.ccw
            r = g.radius + d if outward else g.radius - d
            if r <= 0:
                raise CogoError("offset is larger than the radius")
            a0 = math.degrees(math.atan2(g.start.y - g.center.y, g.start.x - g.center.x))
            a1 = math.degrees(math.atan2(g.end.y - g.center.y, g.end.x - g.center.x))
            new = cad.arc_center(g.center, r, a0, a1, g.ccw)
            z = list(e["z"]) if e["z"] else None
        else:
            sd = side
            if g.closed:
                # closed figure: left / right of its direction is in / out depending on its winding
                xy = [(v.x, v.y) for v in g.vertices]
                area2 = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(xy, xy[1:] + xy[:1]))
                ccw = area2 > 0
                sd = "out" if (side == "right") == ccw else "in"
            new = cad.offset_polyline(g, d, side=sd)
            z = None
        out = self.add_ent(name, new, z)
        if z is None and e["z"]:
            self.ents[name]["z"] = self.ent_z_from(src, self.ents[name]["geom"])
        return out

    def c_fillet(self, a):
        cad = self.cad
        name, l1, l2 = a[0], a[1], a[2]
        e1, e2 = self.ent(l1), self.ent(l2)
        if not (isinstance(e1["geom"], cad.Seg) and isinstance(e2["geom"], cad.Seg)):
            raise CogoError("fillet works on two lines")
        s1, arc, s2 = cad.fillet(e1["geom"], e2["geom"], self._num(a[3], "radius") * 1000)
        z1 = self.ent_z_from(l1, s1)
        z2 = self.ent_z_from(l2, s2)
        za = self.ent_z_from(l1, cad.line(arc.start, arc.start))
        zb = self.ent_z_from(l2, cad.line(arc.end, arc.end))
        old = self.layer
        self.layer = e1["layer"]
        self.add_ent(l1, s1, z1)
        self.layer = e2["layer"]
        self.add_ent(l2, s2, z2)
        self.layer = old
        return self.add_ent(name, arc, [za[0] if za else None, zb[0] if zb else None], f"(trims {l1}, {l2})")

    def c_chamfer(self, a):
        cad = self.cad
        name, l1, l2 = a[0], a[1], a[2]
        e1, e2 = self.ent(l1), self.ent(l2)
        d1 = self._num(a[3], "D1") * 1000
        d2 = self._num(a[4], "D2") * 1000 if len(a) > 4 else None
        s1, ch, s2 = cad.chamfer(e1["geom"], e2["geom"], d1, d2)
        z1, z2 = self.ent_z_from(l1, s1), self.ent_z_from(l2, s2)
        self.add_ent(l1, s1, z1)
        self.add_ent(l2, s2, z2)
        za = self.ent_z_from(l1, cad.line(ch.a, ch.a))
        zb = self.ent_z_from(l2, cad.line(ch.b, ch.b))
        return self.add_ent(name, ch, [za[0] if za else None, zb[0] if zb else None], f"(trims {l1}, {l2})")

    def c_trim(self, a):
        cad = self.cad
        e = self.ent(a[0])
        new = cad.trim(e["geom"], self.ent(a[1])["geom"], keep_side=a[2].lower())
        z = self.ent_z_from(a[0], new)
        old = self.layer
        self.layer = e["layer"]
        out = self.add_ent(a[0], new, z, f"(trimmed at {a[1]})")
        self.layer = old
        return out

    def c_extend(self, a):
        cad = self.cad
        e = self.ent(a[0])
        new = cad.extend(e["geom"], self.ent(a[1])["geom"], end=a[2].lower())
        z = self.ent_z_from(a[0], new)
        old = self.layer
        self.layer = e["layer"]
        out = self.add_ent(a[0], new, z, f"(extended to {a[1]})")
        self.layer = old
        return out

    def c_join(self, a):
        cad = self.cad
        kv = _kv(a)
        names = [x for x in a[1:] if x not in ("tol", kv.get("tol"))]
        pieces = [self.ent(n)["geom"] for n in names]
        poly, gap = cad.join_close(pieces, float(kv.get("tol", 0.5)))
        out = self.add_ent(a[0], poly, None, f"(joined {', '.join(names)}; largest gap closed {gap:.2f} mm)")
        zs = []
        for p in node_points(cad, self.ents[a[0]]["geom"]):
            best = None
            for n in names:
                d, f, dd = project(self.ent(n)["geom"], p)
                if best is None or dd < best[0]:
                    best = (dd, n, d)
            zs.append(self.z_at(best[1], best[2]))
        self.ents[a[0]]["z"] = zs if all(v is not None for v in zs) else None
        return out

    def _xform(self, a, fn, note):
        name, src = a[0], a[1]
        if src in self.points:
            p, z = self.pt(src)
            q = fn(p)
            return self.add_point(name, q, z, note)
        e = self.ent(src)
        return self.add_ent(name, fn(e["geom"]), list(e["z"]) if e["z"] else None, note)

    def _shift(self, name, src, rest, verb):
        cad = self.cad
        kv = _kv(rest)
        dn, de, dz = (float(kv.get(k, 0.0)) for k in ("dn", "de", "dz"))
        out = self._xform([name, src], lambda g: _translate(cad, g, de * 1000, dn * 1000),
                          f"{verb} dN {dn:+.3f} dE {de:+.3f}" + (f" dZ {dz:+.3f}" if dz else ""))
        if dz:
            if name in self.points and self.points[name][2] is not None:
                self.points[name][2] += dz
            elif name in self.ents and self.ents[name]["z"]:
                self.ents[name]["z"] = [None if v is None else v + dz for v in self.ents[name]["z"]]
        return out

    def c_copy(self, a):
        return self._shift(a[0], a[1], a[2:], f"copy of {a[1]},")

    def c_move(self, a):
        layer = self.points[a[0]][3] if a[0] in self.points else self.ent(a[0])["layer"]
        old, self.layer = self.layer, layer
        try:
            return self._shift(a[0], a[0], a[1:], "moved")
        finally:
            self.layer = old

    def c_rotate(self, a):
        cad = self.cad
        kv = _kv(a[2:])
        c, _ = self.pt(kv["about"])
        ang = parse_angle(kv["angle"])
        return self._xform(a[:2], lambda g: cad.rotate(g, c, -ang) if not isinstance(g, cad.Pt)
                           else _rot_pt(cad, g, c, -ang), f"{a[1]} turned {ang:g}° clockwise about {kv['about']}")

    def c_mirror(self, a):
        cad = self.cad
        kv = _kv(a[2:])
        ax = self.ent(kv["axis"])["geom"]
        if not isinstance(ax, cad.Seg):
            raise CogoError("mirror axis must be a line")
        return self._xform(a[:2], lambda g: cad.mirror(g, ax) if not isinstance(g, cad.Pt) else _mir_pt(g, ax, cad),
                           f"{a[1]} mirrored in {kv['axis']}")

    def c_delete(self, a):
        for n in a:
            if n in self.points:
                del self.points[n]
            elif n in self.ents:
                del self.ents[n]
            else:
                raise CogoError(f"nothing named {n!r}")
        return "deleted " + ", ".join(a)

    # ------------------------------------------------------------ TBC / RPS linework extensions
    def c_offset_slope(self, a):
        from .drafting import _parse_slope_dz
        if len(a) < 6:
            raise CogoError("offset-slope NAME ENT D left|right (dz DZ | slope S [up|down])")
        name, src = a[0], a[1]
        dist_m = self._num(a[2], "distance")
        self.c_offset(a[:4])
        kv = _kv(a[4:])
        if "dz" in kv:
            v_shift = self._num(kv["dz"], "dz")
        elif "slope" in kv:
            direction = "down" if "down" in [x.lower() for x in a[4:]] else "up"
            v_shift = _parse_slope_dz(dist_m, kv["slope"], direction=direction)
        else:
            raise CogoError("offset-slope needs dz DZ or slope S")
        ez = self.ents[name]["z"]
        if ez is not None:
            self.ents[name]["z"] = [None if z is None else z + v_shift for z in ez]
        return f"offset-slope {name} from {src}: {dist_m:.3f} m {a[3].lower()}, dZ {v_shift:+.3f} m"

    def c_reverse(self, a):
        cad = self.cad
        name = a[0]
        e = self.ent(name)
        g = e["geom"]
        if isinstance(g, cad.Seg):
            new = cad.line(g.b, g.a, layer=g.layer, name=g.name)
        elif isinstance(g, cad.Arc):
            a0 = math.degrees(math.atan2(g.end.y - g.center.y, g.end.x - g.center.x))
            a1 = math.degrees(math.atan2(g.start.y - g.center.y, g.start.x - g.center.x))
            new = cad.arc_center(g.center, g.radius, a0, a1, not g.ccw, layer=g.layer, name=g.name)
        else:
            verts = list(reversed(g.vertices))
            b_src = list(g.bulges) if g.bulges else [0.0] * len(g.vertices)
            if g.closed:
                bulges = [-b for b in reversed(b_src)]
            else:
                bulges = [-b for b in reversed(b_src[:-1])] + [0.0]
            new = cad.Polyline2D(verts, bulges, g.closed, layer=g.layer, name=g.name)
        e["geom"] = new
        if e["z"] is not None:
            e["z"] = list(reversed(e["z"]))
        return f"reversed {name}"

    def c_explode(self, a):
        cad = self.cad
        if len(a) < 2:
            raise CogoError("explode PREFIX ENT")
        prefix, src = a[0], a[1]
        e = self.ent(src)
        els = elements(e["geom"])
        ez = e["z"]
        created = []
        for idx, (kind, obj, _) in enumerate(els, 1):
            nm = f"{prefix}{idx}"
            if kind == "L":
                geom = cad.line(obj[0], obj[1], layer=self.layer, name=nm)
            else:
                geom = _renamed(obj, nm, self.layer)
            z_pair = None
            if ez is not None and len(ez) >= idx + 1:
                z_pair = [ez[idx - 1], ez[idx]]
            elif ez is not None and len(ez) == 1:
                z_pair = [ez[0], ez[0]]
            self.add_ent(nm, geom, z_pair)
            created.append(nm)
        return f"exploded {src} -> {len(created)} piece(s): {', '.join(created[:6])}{'...' if len(created) > 6 else ''}"

    def c_break(self, a):
        cad = self.cad
        if len(a) < 5:
            raise CogoError("break NAME1 NAME2 ENT (at P | dist D)")
        n1, n2, src = a[0], a[1], a[2]
        e = self.ent(src)
        g = e["geom"]
        L_mm = length(g)
        mode = a[3].lower()
        if mode == "dist":
            d_mm = self._num(a[4], "dist") * 1000.0
        elif mode == "at":
            p, _ = self.pt(a[4])
            d_mm = _proj_ch(g, p, cad)
        else:
            raise CogoError("break needs `at P` or `dist D`")
        if d_mm <= 1e-3 or d_mm >= L_mm - 1e-3:
            raise CogoError(f"break distance {d_mm/1000:.3f} m is outside {src} (length {L_mm/1000:.3f} m)")

        p_mid, _ = point_at(g, d_mm)
        z_mid = self.z_at(src, d_mm)
        pts = node_points(cad, g)
        chs = node_chainages(g)
        ez = e["z"]

        pts1, z1 = [], []
        pts2, z2 = [], []
        for idx, (pt, ch) in enumerate(zip(pts, chs)):
            zv = ez[idx] if (ez is not None and idx < len(ez)) else None
            if ch < d_mm - 1e-6:
                pts1.append(pt)
                z1.append(zv)
            elif ch > d_mm + 1e-6:
                pts2.append(pt)
                z2.append(zv)
        pts1.append(p_mid)
        z1.append(z_mid)
        pts2.insert(0, p_mid)
        z2.insert(0, z_mid)

        g1 = cad.line(pts1[0], pts1[1]) if len(pts1) == 2 else cad.Polyline2D(pts1, [], False)
        g2 = cad.line(pts2[0], pts2[1]) if len(pts2) == 2 else cad.Polyline2D(pts2, [], False)
        self.add_ent(n1, g1, z1 if any(z is not None for z in z1) else None)
        self.add_ent(n2, g2, z2 if any(z is not None for z in z2) else None)
        return f"broke {src} at {d_mm/1000:.3f} m -> {n1}, {n2}"

    def c_densify(self, a):
        cad = self.cad
        if len(a) < 4 or a[2].lower() != "every":
            raise CogoError("densify NAME ENT every STEP")
        name, src = a[0], a[1]
        step_mm = self._num(a[3], "step") * 1000.0
        if step_mm <= 0:
            raise CogoError("densify step must be > 0")
        e = self.ent(src)
        g = e["geom"]
        L_mm = length(g)
        n_seg = max(1, int(math.ceil(L_mm / step_mm)))
        ds = [L_mm * i / n_seg for i in range(n_seg + 1)]
        pts = [point_at(g, d)[0] for d in ds]
        zs = [self.z_at(src, d) for d in ds]
        poly = cad.Polyline2D(pts, [], False)
        self.add_ent(name, poly, zs if any(z is not None for z in zs) else None)
        return f"densified {src} -> {name} ({len(pts)} vertices, step {L_mm/1000/n_seg:.3f} m)"

    def c_weed(self, a):
        from .lineclean import weed_line
        from .linework import Line
        cad = self.cad
        if len(a) < 4:
            raise CogoError("weed NAME ENT tol XY [z Z]")
        name, src = a[0], a[1]
        kv = _kv(a[2:])
        tol_xy = self._num(kv.get("tol", a[3]), "tol")
        tol_z = self._num(kv["z"], "z") if "z" in kv else 0.005
        e = self.ent(src)
        pts = node_points(cad, e["geom"])
        ez = e["z"] or [None] * len(pts)
        site_pts = []
        for pt, z in zip(pts, ez):
            n_val, e_val = self.S(pt)
            site_pts.append([n_val, e_val, float("nan") if z is None else float(z)])
        closed = bool(getattr(e["geom"], "closed", False))
        w = weed_line(Line(src, np.asarray(site_pts, float), layer=self.layer, closed=closed), tol_xy=tol_xy, tol_z=tol_z)
        lpts = [self.L(p[0], p[1]) for p in w.pts]
        zs = [None if not np.isfinite(p[2]) else float(p[2]) for p in w.pts]
        poly = cad.Polyline2D(lpts, [], closed)
        self.add_ent(name, poly, zs if any(z is not None for z in zs) else None)
        return f"weeded {src} ({len(pts)} -> {len(lpts)} vertices) -> {name}"

    def c_hachures(self, a):
        from .drafting import generate_hachures
        from .linework import Line
        cad = self.cad
        if len(a) < 5:
            raise CogoError("hachures PREFIX TOP TOE step S [short R]")
        prefix, top_nm, toe_nm = a[0], a[1], a[2]
        kv = _kv(a[3:])
        step = self._num(kv.get("step", a[4]), "step")
        short_r = self._num(kv["short"], "short") if "short" in kv else 0.5

        def _to_line(nm):
            e = self.ent(nm)
            pts = node_points(cad, e["geom"])
            ez = e["z"] or [None] * len(pts)
            arr = np.array([[*self.S(p), 0.0 if z is None else float(z)] for p, z in zip(pts, ez)], float)
            return Line(nm, arr, layer=self.layer, closed=bool(getattr(e["geom"], "closed", False)))

        ticks = generate_hachures(_to_line(top_nm), _to_line(toe_nm), step=step, short_ratio=short_r)
        for idx, tk in enumerate(ticks, 1):
            nm = f"{prefix}{idx}"
            p0 = self.L(tk.pts[0, 0], tk.pts[0, 1])
            p1 = self.L(tk.pts[1, 0], tk.pts[1, 1])
            self.add_ent(nm, cad.line(p0, p1), [float(tk.pts[0, 2]), float(tk.pts[1, 2])])
        return f"created {len(ticks)} hachures {prefix}1..{prefix}{len(ticks)}"

    # ------------------------------------------------------------ reports
    def c_inverse(self, a):
        from .inverse import inverse
        if len(a) == 2:
            pa, pb = self.points.get(a[0]), self.points.get(a[1])
            if pa is None or pb is None:
                raise CogoError("inverse P Q needs two points")
            r = inverse((a[0], pa[0], pa[1], pa[2]), (a[1], pb[0], pb[1], pb[2]))
            t = (f"{a[0]} -> {a[1]}: {fmt_az(r['az'])} ({fmt_quadrant(r['az'])}), {r['hd']:.4f} m"
                 + ("" if r["dz"] is None else f", dZ {r['dz']:+.3f}, grade {r['grade']:+.2f}%"))
            self.reports.append(t)
            return t
        e = self.ent(a[0])
        lines = [f"{a[0]}: length {length(e['geom']) / 1000:.4f} m"]
        acc = 0.0
        for kind, obj, L in elements(e["geom"]):
            if kind == "L":
                p, q = obj
                az = math.degrees(math.atan2(q.x - p.x, q.y - p.y)) % 360
                lines.append(f"    line {fmt_az(az)} {L / 1000:.4f} m")
            else:
                lines.append(f"    curve R {obj.radius / 1000:.4f}, delta {fmt_az(obj.sweep_deg)}, "
                             f"L {L / 1000:.4f}, {'left' if obj.ccw else 'right'}")
            acc += L
        t = "\n".join(lines)
        self.reports.append(t)
        return t

    def c_area(self, a):
        e = self.ent(a[0])
        g = e["geom"]
        if not isinstance(g, self.cad.Polyline2D) or not g.closed:
            raise CogoError("area needs a closed polyline")
        ar = g.area_mm2() / 1e6
        t = f"{a[0]}: area {ar:.4f} m² ({ar / 10000:.6f} ha), perimeter {length(g) / 1000:.4f} m"
        self.reports.append(t)
        return t


# ---------------------------------------------------------------- small helpers


def _isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def _kv(tokens):
    """['brg', '45', 'dist', '10', 'closed'] -> {'brg': '45', 'dist': '10', 'closed': True}."""
    keys = {"brg", "az", "dist", "angle", "back", "offset", "on", "near", "z", "dz", "grade", "surf", "zoff",
            "radius", "delta", "length", "from", "to", "dn", "de", "about", "axis", "tol", "name", "layer",
            "slope", "step", "short"}
    out = {}
    i = 0
    while i < len(tokens):
        k = tokens[i].lower()
        if k in keys and i + 1 < len(tokens):
            out[k] = tokens[i + 1]
            i += 2
        else:
            out[k] = True
            i += 1
    return out


def _renamed(g, name, layer):
    from dataclasses import replace
    return replace(g, name=name, layer=layer)


def _translate(cad, g, dx, dy):
    if isinstance(g, cad.Pt):
        return cad.Pt(g.x + dx, g.y + dy)
    from dataclasses import replace
    if isinstance(g, cad.Seg):
        return replace(g, a=cad.Pt(g.a.x + dx, g.a.y + dy), b=cad.Pt(g.b.x + dx, g.b.y + dy))
    if isinstance(g, cad.Arc):
        return replace(g, start=cad.Pt(g.start.x + dx, g.start.y + dy), end=cad.Pt(g.end.x + dx, g.end.y + dy),
                       center=cad.Pt(g.center.x + dx, g.center.y + dy))
    return replace(g, vertices=[cad.Pt(v.x + dx, v.y + dy) for v in g.vertices])


def _rot_pt(cad, p, c, ang_ccw):
    r = math.radians(ang_ccw)
    dx, dy = p.x - c.x, p.y - c.y
    return cad.Pt(c.x + dx * math.cos(r) - dy * math.sin(r), c.y + dx * math.sin(r) + dy * math.cos(r))


def _mir_pt(p, ax, cad):
    ux, uy = ax.unit_vec
    dx, dy = p.x - ax.a.x, p.y - ax.a.y
    t = dx * ux + dy * uy
    fx, fy = ax.a.x + t * ux, ax.a.y + t * uy
    return cad.Pt(2 * fx - p.x, 2 * fy - p.y)


def _proj_ch(g, p, cad):
    if isinstance(g, cad.Seg):
        ux, uy = g.unit_vec
        return (p.x - g.a.x) * ux + (p.y - g.a.y) * uy
    return project(g, p)[0]


def node_points(cad, g):
    if isinstance(g, cad.Seg):
        return [g.a, g.b]
    if isinstance(g, cad.Arc):
        return [g.start, g.end]
    return list(g.vertices)


def intersections(cad, g1, g2):
    """Plan intersections. Line-line, line-arc and arc-arc are exact (lines extended, arcs as drawn);
    anything with a polyline uses its elements, keeping hits on both."""
    def as_els(g):
        out = []
        for kind, obj, _ in elements(g):
            out.append(("L", cad.Seg(obj[0], obj[1])) if kind == "L" else ("A", obj))
        return out

    single = lambda g: isinstance(g, (cad.Seg, cad.Arc))
    hits = []
    for k1, o1 in as_els(g1):
        for k2, o2 in as_els(g2):
            inf = single(g1) and single(g2)
            if k1 == "L" and k2 == "L":
                h = cad.intersect_lines(o1, o2, infinite=inf)
                cand = [h] if h is not None else []
            elif k1 == "L" or k2 == "L":
                s, arc = (o1, o2) if k1 == "L" else (o2, o1)
                cand = [h for h in cad.intersect_line_circle(s, arc.center, arc.radius, infinite=inf)
                        if _on_arc(arc, h)]
            else:
                cand = [h for h in cad.intersect_circles(o1.center, o1.radius, o2.center, o2.radius)
                        if _on_arc(o1, h) and _on_arc(o2, h)]
            hits += cand
    uniq = []
    for h in hits:
        if all(math.hypot(h.x - u.x, h.y - u.y) > 1e-3 for u in uniq):
            uniq.append(h)
    return uniq


def _on_arc(arc, p, tol=1e-6):
    ang = math.atan2(p.y - arc.center.y, p.x - arc.center.x)
    a0 = math.atan2(arc.start.y - arc.center.y, arc.start.x - arc.center.x)
    rel = (ang - a0) % (2 * math.pi) if arc.ccw else (a0 - ang) % (2 * math.pi)
    return rel <= arc.sweep_rad + tol or rel >= 2 * math.pi - tol


def describe(c, g):
    cad = c.cad
    if isinstance(g, cad.Seg):
        n1, e1 = c.S(g.a)
        n2, e2 = c.S(g.b)
        return f"line {fmt_az(g.bearing_deg)} {g.length / 1000:.4f} m, N {n1:.3f} E {e1:.3f} -> N {n2:.3f} E {e2:.3f}"
    if isinstance(g, cad.Arc):
        return (f"curve R {g.radius / 1000:.4f}, delta {fmt_az(g.sweep_deg)}, L {g.arc_length / 1000:.4f} m, "
                f"{'left' if g.ccw else 'right'}")
    return f"polyline, {len(g.vertices)} vertices, {length(g) / 1000:.4f} m{', closed' if g.closed else ''}"


# ---------------------------------------------------------------- outputs


def _ent_site_segments(c, name, e):
    """rxlkit PlanFeature segments (analytical) in site coordinates, z linear per element."""
    cad = c.cad
    els = elements(e["geom"])
    ch = np.r_[0.0, np.cumsum([x[2] for x in els])]
    zs = e["z"] if e["z"] and all(v is not None for v in e["z"]) else None
    zn = lambda d: float("nan") if zs is None else c.z_at(name, d)
    segs = []
    for k, (kind, obj, L) in enumerate(els):
        za, zb = zn(ch[k]), zn(ch[k + 1])
        if kind == "L":
            a, b = obj
            segs.append({"kind": "line", "start": (*c.S(a), za), "end": (*c.S(b), zb)})
        else:
            segs.append({"kind": "curve", "rot": "ccw" if obj.ccw else "cw", "start": (*c.S(obj.start), za),
                         "center": c.S(obj.center), "end": (*c.S(obj.end), zb), "radius": obj.radius / 1000})
    return segs


def _sampled(c, name, e, sag=0.5):
    """(k, 3) n/e/z along the entity, arcs chorded to `sag` mm."""
    cad = c.cad
    pts, ds = [], []
    acc = 0.0
    for kind, obj, L in elements(e["geom"]):
        if kind == "L":
            a, b = obj
            if not pts:
                pts.append(a)
                ds.append(acc)
            pts.append(b)
            ds.append(acc + L)
        else:
            sm = obj.sample(sag)
            if not pts:
                pts.append(sm[0])
                ds.append(acc)
            for i, p in enumerate(sm[1:], 1):
                pts.append(p)
                ds.append(acc + L * i / (len(sm) - 1))
        acc += L
    zs = [c.z_at(name, d) for d in ds] if e["z"] and all(v is not None for v in e["z"]) else [None] * len(pts)
    return np.array([(*c.S(p), np.nan if z is None else z) for p, z in zip(pts, zs)], float)


def write_dxf(c, path):
    import ezdxf

    from .linework import _aci, _named
    cad = c.cad
    doc = ezdxf.new("R2013", setup=True)
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()

    def lay(n):
        if n not in doc.layers:
            doc.layers.add(n, color=_aci(n))
        return n

    EN = lambda p: (c.S(p)[1], c.S(p)[0])
    for name, e in c.ents.items():
        g = e["geom"]
        L = lay(e["layer"])
        zs = e["z"] if e["z"] and all(v is not None for v in e["z"]) else None
        flat = zs is None or max(zs) - min(zs) < 1e-9
        z0 = zs[0] if zs else 0.0
        if isinstance(g, cad.Seg):
            za, zb = (zs if zs else [0.0, 0.0])
            ent = msp.add_line((*EN(g.a), za), (*EN(g.b), zb), dxfattribs={"layer": L})
        elif flat:
            if isinstance(g, cad.Arc):
                pts = [(*EN(g.start), g.bulge), (*EN(g.end), 0.0)]
                closed = False
            else:
                pts = [(*EN(v), g.bulges[i] if i < len(g.bulges) else 0.0) for i, v in enumerate(g.vertices)]
                closed = g.closed
            ent = msp.add_lwpolyline(pts, format="xyb", close=closed, dxfattribs={"layer": L, "elevation": z0})
        else:
            P = _sampled(c, name, e)
            closed = isinstance(g, cad.Polyline2D) and g.closed
            if closed:
                P = P[:-1]
            ent = msp.add_polyline3d([(e_, n_, z_) for n_, e_, z_ in P], close=closed, dxfattribs={"layer": L})
        _named(ent, name)
    for name, (n, e, z, layer) in c.points.items():
        ent = msp.add_point((e, n, 0.0 if z is None else z), dxfattribs={"layer": lay(layer)})
        _named(ent, name)
    doc.saveas(str(path))


def write_landxml(c, path):
    from rxlkit.landxml import PlanFeature, write_plan_features
    feats = []
    for name, e in c.ents.items():
        segs = _ent_site_segments(c, name, e)
        pts = _sampled(c, name, e, sag=2.0)
        closed = isinstance(e["geom"], c.cad.Polyline2D) and e["geom"].closed
        feats.append(PlanFeature(name, pts, e["layer"], "", closed, segs))
    write_plan_features(path, feats, application="surfpatch cogo")


def key_points(c):
    """[(name, n, e, z, code)]: named points, then the ends, PC / PT and centres of each line."""
    cad = c.cad
    rows = [(n, v[0], v[1], v[2], v[3]) for n, v in c.points.items()]
    for name, e in c.ents.items():
        g = e["geom"]
        ch = node_chainages(g)
        nodes = node_points(cad, g)
        zf = lambda d: c.z_at(name, d)
        if isinstance(g, cad.Seg):
            rows += [(f"{name}.a", *c.S(g.a), zf(0.0), e["layer"]), (f"{name}.b", *c.S(g.b), zf(g.length), e["layer"])]
        elif isinstance(g, cad.Arc):
            rows += [(f"{name}.pc", *c.S(g.start), zf(0.0), e["layer"]),
                     (f"{name}.pt", *c.S(g.end), zf(g.arc_length), e["layer"]),
                     (f"{name}.cc", *c.S(g.center), None, e["layer"])]
        else:
            for i, v in enumerate(nodes):
                rows.append((f"{name}.v{i}", *c.S(v), zf(ch[i]), e["layer"]))
            for i, (a, b, bulge) in enumerate(g.segments()):
                if abs(bulge) > 1e-12:
                    rows.append((f"{name}.cc{i}", *c.S(cad.arc_from_bulge(a, b, bulge).center), None, e["layer"]))
    return rows


def run(script, out_dir, name=None, title=None):
    """Run a .cogo file (path) or text. Returns (Cogo, {kind: path})."""
    from .linework import write_pnezd
    from .stocheck import _writable
    if os.path.isfile(str(script)):
        base = os.path.dirname(os.path.abspath(script))
        text = open(script, encoding="utf-8-sig").read()
        stem = name or os.path.splitext(os.path.basename(script))[0]
    else:
        base, text, stem = os.getcwd(), str(script), name or "cogo"
    c = Cogo(base)
    c.run_text(text)
    stem = re.sub(r'[<>:"/\\|?*]', "_", stem)
    os.makedirs(out_dir, exist_ok=True)
    paths = {k: _writable(os.path.join(out_dir, stem + ext)) for k, ext in
             (("dxf", ".dxf"), ("xml", ".xml"), ("csv", " points.csv"), ("log", " log.txt"), ("pdf", ".pdf"))}
    write_dxf(c, paths["dxf"])
    if c.ents:
        write_landxml(c, paths["xml"])
    else:
        paths.pop("xml")
    write_pnezd(paths["csv"], [(n, nn, e, np.nan if z is None else z, code) for n, nn, e, z, code in key_points(c)])
    with open(paths["log"], "w", encoding="utf-8") as fh:
        for no, line, out in c.log:
            fh.write(f"[{no:>3}] {line}\n      {out}\n")
        if c.reports:
            fh.write("\nReports\n" + "\n".join(c.reports) + "\n")
    write_pdf(c, paths["pdf"], title or f"COGO: {stem}")
    from .volreport import _resolve_path, add_header_footer, load_site
    site, site_dir = load_site(base)
    add_header_footer(paths["pdf"], logo_path=_resolve_path(site.get("logo"), site_dir),
                      project=site.get("project", ""))
    return c, paths


def _point_labels(fig, ax, c, line_xy):
    """Point names without overlaps (surfpatch.labels); the linework is kept clear as obstacles."""
    from .labels import place_labels, text_size
    fig.canvas.draw()
    to_pt = 72.0 / fig.dpi
    names = list(c.points)
    anchors = ax.transData.transform([(c.points[n][1], c.points[n][0]) for n in names]) * to_pt
    obst = []
    for P in line_xy:
        q = ax.transData.transform(P) * to_pt
        if len(q) < 2:
            continue
        seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        at = np.arange(0.0, seg[-1], 11.0)
        obst.append(np.c_[np.interp(at, seg, q[:, 0]), np.interp(at, seg, q[:, 1])])
    obst = np.vstack(obst) if obst else np.zeros((0, 2))
    if len(obst) and len(anchors):
        d = np.hypot(*(obst[:, None, :] - anchors[None, :, :]).transpose(2, 0, 1)).min(axis=1)
        obst = obst[d > 12.0]
    xy = np.vstack([anchors, obst])
    sizes = [text_size(n, 6.2) for n in names] + [(0.1, 0.1)] * len(obst)
    bb = ax.get_window_extent()
    bounds = (bb.x0 * to_pt, bb.y0 * to_pt, bb.x1 * to_pt, bb.y1 * to_pt)
    placed = place_labels(xy, sizes, bounds, marker=3.0, rings=(10.0, 16.0, 24.0, 34.0, 46.0))
    missing = len(names) - sum(1 for p in placed if p.i < len(names))
    for p in placed:
        if p.i >= len(names):
            continue
        n = names[p.i]
        ax.annotate(n, (c.points[n][1], c.points[n][0]), xytext=(p.cx - xy[p.i, 0], p.cy - xy[p.i, 1]),
                    textcoords="offset points", fontsize=6.2, color="#C2410C", weight="bold", ha="center",
                    va="center", zorder=6,
                    arrowprops=dict(arrowstyle="-", color="#C2410C", lw=0.4, shrinkA=0, shrinkB=2)
                    if p.leader else None)
    if missing:
        ax.text(0.5, 0.985, f"{missing} point label(s) left off for space: see the table", transform=ax.transAxes,
                fontsize=5.8, color="#4A5568", ha="center", va="top")


def write_pdf(c, path, title):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from .maputil import coord_grid, north_arrow, scale_bar
    from .rocksupport import _table
    from .stocheck import NAVY, PAGE_H, PAGE_W, SLATE, _page_axes, _text
    cols = [("Point", 0.95, "left"), ("Northing", 1.0, "right"), ("Easting", 1.0, "right"), ("Elev", 0.7, "right"),
            ("Layer", 0.85, "left"), ("How", 2.75, "left")]
    how = {}
    for _, line, out in c.log:
        for o in str(out).splitlines():
            m = re.match(r"^\s*(\S+): N [\d.]+\s+E [\d.]+(?:\s+Z [-\d.]+)?\s+\((.*)\)", o)
            if m:
                how[m.group(1)] = m.group(2)
    rows = [[n, f"{v[0]:.3f}", f"{v[1]:.3f}", "-" if v[2] is None else f"{v[2]:.3f}", v[3], how.get(n, "")]
            for n, v in c.points.items()]
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        ax0 = _page_axes(fig)
        _text(ax0, 0.5, 10.50, title, 13.0, NAVY, "bold")
        _text(ax0, 0.5, 10.22, f"{len(c.points)} points, {len(c.ents)} lines / curves. Grid coordinates; "
                               "every command and its result is in the log.", 8.6, SLATE, "bold")
        ax0.plot([0.5, 16.5], [10.0, 10.0], color=NAVY, lw=1.4)
        ax = fig.add_axes([0.75 / PAGE_W, 0.95 / PAGE_H, 8.3 / PAGE_W, 8.85 / PAGE_H])
        xy = [np.array([[v[1], v[0]] for v in c.points.values()])] if c.points else []
        for name, e in c.ents.items():
            P = _sampled(c, name, e, sag=5.0)
            xy.append(P[:, [1, 0]])
            ax.plot(P[:, 1], P[:, 0], color="#1B365D" if not isinstance(e["geom"], c.cad.Arc) else "#7C3AED", lw=1.1)
            mid = P[len(P) // 2]
            ax.annotate(name, (mid[1], mid[0]), fontsize=6, color="#4A5568", xytext=(3, 3), textcoords="offset points",
                        style="italic")
        if c.points:
            Q = np.array([[v[1], v[0]] for v in c.points.values()])
            ax.plot(Q[:, 0], Q[:, 1], "o", ms=3, color="#C2410C", zorder=4)
        allp = np.vstack(xy) if xy else np.zeros((1, 2))
        lo, hi = allp.min(0), allp.max(0)
        cc = (lo + hi) / 2
        half = max(float(max(hi - lo)) / 2 * 1.1, 2.0)
        ax.set_xlim(cc[0] - half, cc[0] + half)
        ax.set_ylim(cc[1] - half, cc[1] + half)
        ax.set_aspect("equal")
        ax.set_anchor("N")
        if c.points and len(c.points) <= 300:
            _point_labels(fig, ax, c, xy[1:] if c.points else xy)
        coord_grid(ax)
        north_arrow(ax)
        scale_bar(ax, corner="lower right")
        x0, y = 9.25, 9.75
        i = 0
        per_first = int((y - 0.6 - 0.9) / 0.205)
        chunk = rows[:per_first]
        _text(ax0, x0, y, "Points", 7.6, NAVY, "bold")
        _table(ax0, cols, chunk, x0 - 0.0, y - 0.12)
        i = len(chunk)
        pdf.savefig(fig)
        plt.close(fig)
        while i < len(rows):
            fig = plt.figure(figsize=(PAGE_W, PAGE_H))
            ax0 = _page_axes(fig)
            _text(ax0, 0.5, 10.50, title + " (points, cont.)", 13.0, NAVY, "bold")
            ax0.plot([0.5, 16.5], [10.0, 10.0], color=NAVY, lw=1.4)
            per = int((9.75 - 0.6 - 0.9) / 0.205)
            _table(ax0, cols, rows[i:i + per], 0.5, 9.6)
            i += per
            pdf.savefig(fig)
            plt.close(fig)
        if c.reports:
            fig = plt.figure(figsize=(PAGE_W, PAGE_H))
            ax0 = _page_axes(fig)
            _text(ax0, 0.5, 10.50, title + " (reports)", 13.0, NAVY, "bold")
            ax0.plot([0.5, 16.5], [10.0, 10.0], color=NAVY, lw=1.4)
            y = 9.7
            for r in c.reports:
                for line in r.splitlines():
                    _text(ax0, 0.6, y, line, 7.4, "#1A202C", family="monospace")
                    y -= 0.19
                y -= 0.1
                if y < 1.0:
                    break
            pdf.savefig(fig)
            plt.close(fig)
