"""3D linework in and out: DXF and LandXML lines, DXF points, ground surfaces from LandXML or a DXF mesh.

Everything is site metres, (north, east, z) like rxlkit. A `Line` keeps its name (TBC's TrimbleName XDATA in a
DXF, the PlanFeature name in LandXML) and layer, so what goes out of `tie`, `drape` and `cogo` imports into TBC
with the same names it came in with.

    read_lines(path, layers=None)      DXF / LandXML PlanFeatures / CSV (points in file order) -> [Line]
    read_points_dxf(path)              DXF POINT entities -> [(name, n, e, z)]
    read_ground(path, name=None)       LandXML TIN or a DXF mesh (polyface / 3DFACE) -> (P, F)
    write_lines_dxf(path, lines, points=())    R2013, 3D polylines + points, TrimbleName on each
    write_lines_landxml(path, lines)   TBC-ready <PlanFeatures>
    fmt_az / parse_bearing             survey bearings (azimuth DMS, quadrant)
"""
from __future__ import annotations

import fnmatch
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

TRIMBLE_NAME = "TrimbleName"


@dataclass
class Line:
    name: str
    pts: np.ndarray                # (k, 3) north, east, z (z NaN = no elevation)
    layer: str = "0"
    closed: bool = False
    source: str = ""
    info: dict = field(default_factory=dict)

    @property
    def en(self):
        return self.pts[:, [1, 0]]

    def length2d(self):
        d = np.diff(self.pts[:, :2], axis=0)
        L = float(np.hypot(d[:, 0], d[:, 1]).sum())
        if self.closed and len(self.pts) > 2:
            L += float(np.hypot(*(self.pts[0, :2] - self.pts[-1, :2])))
        return L

    def ring(self):
        """Vertices with the first repeated at the end when closed."""
        if self.closed and len(self.pts) > 2 and np.hypot(*(self.pts[0, :2] - self.pts[-1, :2])) > 1e-9:
            return np.vstack([self.pts, self.pts[:1]])
        return self.pts


# ---------------------------------------------------------------- bearings

def dms(deg, sec_dec=0):
    """45.5 -> 45°30'00\" ; seconds to `sec_dec` places."""
    sign = "-" if deg < 0 else ""
    deg = abs(deg)
    total = round(deg * 3600, sec_dec)
    d = int(total // 3600)
    m = int((total - d * 3600) // 60)
    s = total - d * 3600 - m * 60
    sw = 2 if sec_dec == 0 else 3 + sec_dec
    return f"{sign}{d}°{m:02d}'{s:0{sw}.{sec_dec}f}\""


def fmt_az(az, sec_dec=0):
    """Azimuth in decimal degrees (clockwise from grid north) as DMS, 0-360."""
    return dms(az % 360.0, sec_dec)


def fmt_quadrant(az, sec_dec=0):
    """Quadrant bearing: N 45°30'00\" E."""
    az %= 360.0
    if az <= 90:
        return f"N {dms(az, sec_dec)} E"
    if az <= 180:
        return f"S {dms(180 - az, sec_dec)} E"
    if az <= 270:
        return f"S {dms(az - 180, sec_dec)} W"
    return f"N {dms(360 - az, sec_dec)} W"


_DMS = re.compile(r"^\s*(-?\d+(?:\.\d+)?)(?:[°d\-\s:]+(\d+(?:\.\d+)?))?(?:['m\-\s:]+(\d+(?:\.\d+)?))?[\"s]?\s*$")


def parse_angle(s):
    """'45.5', '45-30-00', '45°30\\'00"', '45 30 00', '45:30:00', '45d30m' -> decimal degrees.
    A float stays a float. 'DD.MMSS' (HP calculator style) is NOT accepted: it reads as decimal degrees."""
    if isinstance(s, (int, float)):
        return float(s)
    t = str(s).strip().replace("’", "'").replace("”", '"')
    m = _DMS.match(t)
    if not m:
        raise ValueError(f"can't read angle {s!r} (use 45.5, 45-30-00 or 45°30'00\")")
    d = float(m.group(1))
    mm = float(m.group(2) or 0)
    ss = float(m.group(3) or 0)
    if mm >= 60 or ss >= 60:
        raise ValueError(f"angle {s!r}: minutes and seconds must be under 60")
    v = abs(d) + mm / 60 + ss / 3600
    return -v if t.startswith("-") else v


def parse_bearing(s):
    """Azimuth (45.5 / 45-30-00) or quadrant (N45-30E, S 10°00'00\" W) -> azimuth in degrees, 0-360."""
    if isinstance(s, (int, float)):
        return float(s) % 360.0
    t = str(s).strip().upper()
    m = re.match(r"^([NS])\s*(.+?)\s*([EW])$", t)
    if not m:
        return parse_angle(t) % 360.0
    a = parse_angle(m.group(2))
    if a > 90:
        raise ValueError(f"quadrant bearing {s!r} over 90°")
    return {("N", "E"): a, ("S", "E"): 180 - a, ("S", "W"): 180 + a, ("N", "W"): 360 - a}[(m.group(1), m.group(3))] % 360


def azimuth(n1, e1, n2, e2):
    return math.degrees(math.atan2(e2 - e1, n2 - n1)) % 360.0


# ---------------------------------------------------------------- reading

def _layer_ok(layer, layers):
    if not layers:
        return True
    return any(fnmatch.fnmatch(layer.upper(), p.upper()) for p in layers)


def _trimble_name(ent):
    try:
        if ent.has_xdata(TRIMBLE_NAME):
            for code, val in ent.get_xdata(TRIMBLE_NAME):
                if code == 1000:
                    return str(val)
    except Exception:  # noqa: BLE001 - xdata on odd entities
        pass
    return ""


def _read_dxf_lines(path, layers=None, chord=0.005):
    from ezdxf import path as ezpath
    from ezdxf import recover
    doc, _ = recover.readfile(str(path))
    out = []
    count = {}
    for ent in doc.modelspace():
        t = ent.dxftype()
        if t not in ("LINE", "LWPOLYLINE", "POLYLINE", "ARC", "CIRCLE", "SPLINE", "ELLIPSE"):
            continue
        if t == "POLYLINE" and (ent.is_poly_face_mesh or ent.is_polygon_mesh):
            continue
        layer = ent.dxf.get("layer", "0")
        if not _layer_ok(layer, layers):
            continue
        try:
            p = ezpath.make_path(ent)
            v = np.array([(q.y, q.x, q.z) for q in p.flattening(distance=chord)], float)
        except Exception:  # noqa: BLE001 - skip what ezdxf can't flatten
            continue
        if len(v) < 2:
            continue
        closed = bool(getattr(ent, "closed", False)) or t == "CIRCLE" or (
            t == "LWPOLYLINE" and ent.closed) or (t == "POLYLINE" and ent.is_closed)
        if closed and len(v) > 2 and np.hypot(*(v[0, :2] - v[-1, :2])) < 1e-6:
            v = v[:-1]
        if t == "LWPOLYLINE" or (t == "POLYLINE" and not ent.is_3d_polyline):
            pass  # 2D polylines carry one elevation: flattening gives it as z already
        name = _trimble_name(ent)
        if not name:
            count[layer] = count.get(layer, 0) + 1
            name = f"{layer}#{count[layer]}"
        out.append(Line(name, v, layer, closed, os.path.basename(str(path)), {"dxftype": t}))
    return out


def read_lines(path, layers=None, chord=0.005):
    """Lines from a DXF (LINE, (LW)POLYLINE with bulges, ARC, CIRCLE, SPLINE; curves chorded to `chord` m),
    LandXML PlanFeatures, or a CSV of points (one line through them in file order). `layers` = wildcard list."""
    ext = os.path.splitext(str(path))[1].lower()
    if ext == ".dxf":
        return _read_dxf_lines(path, layers, chord)
    if ext == ".xml":
        from rxlkit.landxml import read_plan_features
        out = []
        for f in read_plan_features(path, arc_step=max(chord * 20, 0.05)):
            if not _layer_ok(f.layer or "0", layers):
                continue
            pts = np.asarray(f.points, float).reshape(-1, 3)
            if len(pts) >= 2:
                out.append(Line(f.name, pts, f.layer or "0", bool(f.closed), os.path.basename(str(path))))
        return out
    if ext in (".csv", ".txt"):
        from .io import read_shots
        s = read_shots(path)
        stem = os.path.splitext(os.path.basename(str(path)))[0]
        return [Line(stem, s.points.copy(), "0", False, os.path.basename(str(path)), {"names": list(s.name)})]
    raise ValueError(f"{path}: lines are read from .dxf, .xml (LandXML PlanFeatures) or .csv")


def read_points_dxf(path, layers=None):
    """POINT entities as [(name, n, e, z)]; the name is TrimbleName, else layer#i."""
    from ezdxf import recover
    doc, _ = recover.readfile(str(path))
    out, count = [], {}
    for ent in doc.modelspace().query("POINT"):
        layer = ent.dxf.get("layer", "0")
        if not _layer_ok(layer, layers):
            continue
        name = _trimble_name(ent)
        if not name:
            count[layer] = count.get(layer, 0) + 1
            name = f"{layer}#{count[layer]}"
        loc = ent.dxf.location
        out.append((name, float(loc.y), float(loc.x), float(loc.z)))
    return out


def _dxf_mesh(path):
    from ezdxf import recover
    from ezdxf.render import MeshBuilder
    doc, _ = recover.readfile(str(path))
    V, F = [], []
    for ent in doc.modelspace():
        t = ent.dxftype()
        faces = []
        if t == "3DFACE":
            q = [ent.dxf.vtx0, ent.dxf.vtx1, ent.dxf.vtx2, ent.dxf.vtx3]
            faces.append([(p.x, p.y, p.z) for p in q])
        elif t == "POLYLINE" and ent.is_poly_face_mesh:
            mb = MeshBuilder.from_polyface(ent)
            for f in mb.faces:
                faces.append([tuple(mb.vertices[i]) for i in f])
        else:
            continue
        for f in faces:
            uniq = []
            for p in f:
                if not uniq or any(abs(a - b) > 1e-9 for a, b in zip(p, uniq[-1])):
                    uniq.append(p)
            if len(uniq) > 1 and all(abs(a - b) < 1e-9 for a, b in zip(uniq[0], uniq[-1])):
                uniq.pop()
            for k in range(1, len(uniq) - 1):
                base = len(V)
                V += [uniq[0], uniq[k], uniq[k + 1]]
                F.append([base, base + 1, base + 2])
    if not F:
        raise ValueError(f"{path}: no polyface mesh or 3DFACE entities")
    V = np.array(V, float)
    key = np.round(V, 4)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    F = inv.reshape(-1)[np.array(F)].reshape(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    P = np.c_[uniq[:, 1], uniq[:, 0], uniq[:, 2]]
    return P, F


def read_ground(path, name=None):
    """(P (n, 3) north/east/z, F (m, 3)) from a LandXML TIN (the named or only surface) or a DXF mesh."""
    ext = os.path.splitext(str(path))[1].lower()
    if ext == ".dxf":
        return _dxf_mesh(path)
    from rxlkit.landxml import read_surface
    s = read_surface(path, name)
    return np.asarray(s.points, float), np.asarray(s.faces, int)


# ---------------------------------------------------------------- writing

_ACI = {"CUT": 1, "FILL": 3, "EDGE": 5, "CATCH": 1, "BENCH": 30, "SLOPE": 8, "POINT": 2}


def _aci(layer):
    up = layer.upper()
    for k, v in _ACI.items():
        if k in up:
            return v
    return 1 + (sum(ord(c) for c in layer) % 254)


def _named(ent, name):
    if not name:
        return
    doc = ent.doc
    if doc is not None and TRIMBLE_NAME not in doc.appids:
        doc.appids.new(TRIMBLE_NAME)
    ent.set_xdata(TRIMBLE_NAME, [(1000, str(name)[:255])])


def write_lines_dxf(path, lines, points=(), meshes=()):
    """R2013 DXF in metres. A line with every z equal and finite is an LWPOLYLINE at that elevation, otherwise a 3D
    POLYLINE (NaN z written as 0). `points` = [(name, n, e, z, layer)]; `meshes` = [(layer, P, F)] (polyface).
    Each object carries its name as TrimbleName XDATA, which TBC reads as the object's Name."""
    import ezdxf
    doc = ezdxf.new("R2013", setup=True)
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()

    def lay(name):
        name = name or "0"
        if name not in doc.layers:
            doc.layers.add(name, color=_aci(name))
        return name

    for ln in lines:
        pts = np.asarray(ln.pts, float)
        z = pts[:, 2]
        L = lay(ln.layer)
        if np.all(np.isfinite(z)) and np.ptp(z) < 1e-9 or not np.any(np.isfinite(z)):
            elev = float(z[0]) if np.isfinite(z[0]) else 0.0
            ent = msp.add_lwpolyline([(e, n) for n, e in pts[:, :2]], close=ln.closed,
                                     dxfattribs={"layer": L, "elevation": elev})
        else:
            zz = np.where(np.isfinite(z), z, 0.0)
            ent = msp.add_polyline3d([(e, n, h) for (n, e), h in zip(pts[:, :2], zz)], close=ln.closed,
                                     dxfattribs={"layer": L})
        _named(ent, ln.name)
    for name, n, e, z, layer in points:
        ent = msp.add_point((e, n, 0.0 if z is None or not np.isfinite(z) else z), dxfattribs={"layer": lay(layer)})
        _named(ent, name)
    for layer, P, F in meshes:
        P = np.asarray(P, float)
        mesh = msp.add_polyface(dxfattribs={"layer": lay(layer)})
        mesh.append_faces([[(P[i, 1], P[i, 0], P[i, 2]) for i in f] for f in np.asarray(F, int)])
        mesh.optimize()
    doc.saveas(str(path))
    return str(path)


def write_lines_landxml(path, lines, application="surfpatch"):
    """<PlanFeatures> LandXML, which TBC imports as named linework on its layer."""
    from rxlkit.landxml import PlanFeature, write_plan_features
    feats = [PlanFeature(ln.name, np.asarray(ln.pts, float), ln.layer, "", bool(ln.closed)) for ln in lines]
    write_plan_features(path, feats, application=application)
    return str(path)


def write_pnezd(path, rows):
    """rows = [(name, n, e, z, code)] -> P,N,E,Z,D CSV, no header (TBC import). z None/NaN -> blank."""
    import csv
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for name, n, e, z, code in rows:
            zt = "" if z is None or not np.isfinite(z) else f"{z:.4f}"
            w.writerow([name, f"{n:.4f}", f"{e:.4f}", zt, code])
    return str(path)
