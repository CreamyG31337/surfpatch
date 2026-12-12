"""File helpers: survey CSVs, DXF boundaries and meshes, TBC source-data-only LandXML, LAS/LAZ clipping, orthophotos.

LandXML TIN read/write itself is rxlkit.landxml (Surface: points north, east, z).
"""
import csv
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import triangle

from rxlkit.landxml import Surface

# Windows attributes of an OneDrive online-only (not downloaded) file
ONLINE_ONLY = 0x400000 | 0x40000 | 0x1000


def is_online_only(path):
    return bool(getattr(os.stat(path), "st_file_attributes", 0) & ONLINE_ONLY)


# ---------------------------------------------------------------- survey CSVs

_NAMES = {"p", "pt", "pnt", "point", "name", "id", "pointname", "point name", "point id"}
_NORTH = {"n", "north", "northing", "y"}
_EAST = {"e", "east", "easting", "x"}
_ELEV = {"z", "elev", "elevation", "h", "height", "el"}
_CODE = {"d", "code", "desc", "description", "feature", "feature code"}


@dataclass
class Shots:
    name: list
    points: np.ndarray   # (n, 3) north, east, z  (rxlkit order)
    code: list
    source: str = ""

    def __len__(self):
        return len(self.points)

    def select(self, mask):
        m = np.asarray(mask, bool)
        return Shots([x for x, k in zip(self.name, m) if k], self.points[m],
                     [x for x, k in zip(self.code, m) if k], self.source)


def _num(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def read_shots(path, order="PNEZD"):
    """Points from a survey CSV. A header row is used if present (P/N/E/Z/D or Northing/Easting/... names);
    otherwise columns follow `order` (letters P N E Z D; site default PNEZD)."""
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as fh:
        sample = fh.read(16384)
        fh.seek(0)
        try:
            delim = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
        except csv.Error:
            delim = ","
        rows = [r for r in csv.reader(fh, delimiter=delim) if any(c.strip() for c in r)]
    idx = {}
    if rows and sum(_num(c) for c in rows[0]) <= 1 and len(rows) > 1 and sum(_num(c) for c in rows[1]) >= 3:
        for i, h in enumerate(c.strip().lower() for c in rows[0]):
            for key, names in (("P", _NAMES), ("N", _NORTH), ("E", _EAST), ("Z", _ELEV), ("D", _CODE)):
                if h in names and key not in idx:
                    idx[key] = i
        rows = rows[1:]
    if not {"N", "E", "Z"} <= idx.keys():
        idx = {k: i for i, k in enumerate(order.upper())}
    names, pts, codes = [], [], []
    for r in rows:
        try:
            pts.append((float(r[idx["N"]]), float(r[idx["E"]]), float(r[idx["Z"]])))
        except (ValueError, IndexError):
            continue
        names.append(r[idx["P"]].strip() if "P" in idx and idx["P"] < len(r) else "")
        codes.append(r[idx["D"]].strip() if "D" in idx and idx["D"] < len(r) else "")
    return Shots(names, np.array(pts, float).reshape(-1, 3), codes, str(path))


def read_shots_many(paths, order="PNEZD", code=None):
    """Concatenate shots from several CSVs, optionally keeping codes matching regex `code`."""
    out = Shots([], np.zeros((0, 3)), [], "")
    srcs = []
    rx = re.compile(code) if code else None
    for p in paths:
        s = read_shots(p, order)
        if rx:
            s = s.select([bool(rx.search(c)) for c in s.code])
        out = Shots(out.name + s.name, np.r_[out.points, s.points], out.code + s.code)
        srcs += [str(p)] * len(s)
    out.source = srcs
    return out


# ---------------------------------------------------------------- DXF

def _read_polygons_raw(path):
    """Plain group-code reader for (LW)POLYLINE vertices, for minimal DXFs ezdxf rejects (e.g. LWPOLYLINE
    without subclass markers, as older job scripts wrote)."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = [ln.strip() for ln in fh]
    polys, cur, ent, x = [], None, None, None
    for code, val in zip(lines[0::2], lines[1::2]):
        if code == "0":
            if val in ("POLYLINE", "LWPOLYLINE"):
                cur = []
                polys.append(cur)
            elif val != "VERTEX":
                cur = None
            ent, x = val, None
        elif cur is not None and ent in ("VERTEX", "LWPOLYLINE"):
            if code == "10":
                x = float(val)
            elif code == "20" and x is not None:
                cur.append((x, float(val)))
                x = None
    return [np.array(p, float) for p in polys if len(p) >= 3]


def read_polygons(path):
    """2D/3D polylines with >= 3 vertices from a DXF, as (k, 2) east/north arrays."""
    from ezdxf import recover
    from ezdxf.lldxf.const import DXFError
    try:
        doc, _ = recover.readfile(str(path))
    except DXFError:
        return _read_polygons_raw(path)
    out = []
    for ent in doc.modelspace():
        t = ent.dxftype()
        if t == "LWPOLYLINE":
            pts = np.array([(p[0], p[1]) for p in ent.get_points("xy")], float)
        elif t == "POLYLINE" and not (ent.is_poly_face_mesh or ent.is_polygon_mesh):
            pts = np.array([(v.dxf.location.x, v.dxf.location.y) for v in ent.vertices], float)
        else:
            continue
        if len(pts) >= 3:
            out.append(pts)
    return out


def polygon_area(pg):
    x, y = np.asarray(pg, float).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def read_boundary(path):
    """The largest-area polyline in a DXF (east/north)."""
    polys = read_polygons(path)
    if not polys:
        raise ValueError(f"{path}: no polylines with 3+ vertices")
    return max(polys, key=polygon_area)


def _read_polylines_3d_raw(path):
    """Plain group-code reader for 2D/3D (LW)POLYLINEs with layer and Z, returning [(layer, (k, 3) n/e/z)]."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = [ln.strip() for ln in fh]
    out, cur, layer, ent, v, lw_z = [], None, "0", None, None, 0.0
    for code, val in zip(lines[0::2], lines[1::2]):
        if code == "0":
            if v is not None and cur is not None:
                cur.append([v[1], v[0], v[2]])
            v = None
            if val in ("POLYLINE", "LWPOLYLINE"):
                if cur is not None and len(cur) >= 2:
                    out.append((layer, np.array(cur, float)))
                cur, layer, lw_z = [], "0", 0.0
            elif val == "VERTEX" and cur is not None:
                v = [0.0, 0.0, 0.0]
            elif val == "SEQEND":
                if cur is not None and len(cur) >= 2:
                    out.append((layer, np.array(cur, float)))
                cur = None
            elif cur is not None and ent == "LWPOLYLINE":
                if len(cur) >= 2:
                    out.append((layer, np.array(cur, float)))
                cur = None
            ent = val
        elif cur is not None and ent == "POLYLINE" and code == "8":
            layer = val
        elif cur is not None and ent == "LWPOLYLINE":
            if code == "8":
                layer = val
            elif code == "38":
                lw_z = float(val)
            elif code == "10":
                v = [float(val), 0.0, lw_z]
            elif code == "20" and v is not None:
                v[1] = float(val)
                cur.append([v[1], v[0], v[2]])
                v = None
        elif v is not None and ent == "VERTEX" and code in ("10", "20", "30"):
            v[("10", "20", "30").index(code)] = float(val)
    if v is not None and cur is not None:
        cur.append([v[1], v[0], v[2]])
    if cur is not None and len(cur) >= 2:
        out.append((layer, np.array(cur, float)))
    return out


def read_polylines_3d(path):
    """2D/3D polylines with >= 2 vertices from a DXF, as [(layer, (k, 3) array of (north, east, z))]."""
    from ezdxf import recover
    from ezdxf.lldxf.const import DXFError
    try:
        doc, _ = recover.readfile(str(path))
    except DXFError:
        return _read_polylines_3d_raw(path)
    out = []
    for ent in doc.modelspace():
        t = ent.dxftype()
        layer = ent.dxf.get("layer", "0")
        if t == "LWPOLYLINE":
            z = float(ent.dxf.get("elevation", 0.0))
            pts = np.array([(p[1], p[0], z) for p in ent.get_points("xy")], float)
        elif t == "POLYLINE" and not (ent.is_poly_face_mesh or ent.is_polygon_mesh):
            pts = np.array([(v.dxf.location.y, v.dxf.location.x, v.dxf.location.z) for v in ent.vertices], float)
        else:
            continue
        if len(pts) >= 2:
            out.append((layer, pts))
    return out


def _layer(name):
    return re.sub(r"[^A-Za-z0-9_$-]+", "_", name).strip("_")[:31] or "MESH"


def write_dxf_mesh(path, surfaces):
    """R12 DXF with one polyface mesh per surface (layer = surface name). X = east, Y = north."""
    out = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009", "9", "$INSUNITS", "70", "6",
           "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
    for s in surfaces:
        nv, nf = len(s.points), len(s.faces)
        if nv > 32767 or nf > 32767:
            raise ValueError(f"{s.name}: {nv} vertices / {nf} faces exceeds the R12 polyface limit (32767)")
        lay = _layer(s.name)
        out += ["0", "POLYLINE", "8", lay, "66", "1", "10", "0.0", "20", "0.0", "30", "0.0",
                "70", "64", "71", str(nv), "72", str(nf)]
        for n, e, z in s.points:
            out += ["0", "VERTEX", "8", lay, "10", f"{e:.4f}", "20", f"{n:.4f}", "30", f"{z:.4f}", "70", "192"]
        for a, b, c in s.faces:
            out += ["0", "VERTEX", "8", lay, "10", "0.0", "20", "0.0", "30", "0.0", "70", "128",
                    "71", str(a + 1), "72", str(b + 1), "73", str(c + 1)]
        out += ["0", "SEQEND", "8", lay]
    out += ["0", "ENDSEC", "0", "EOF"]
    with open(path, "w", encoding="ascii", newline="\r\n") as fh:
        fh.write("\n".join(out) + "\n")


def write_dxf_polylines(path, loops, layer="BOUNDARY", closed=True):
    """R12 DXF of 2D polylines (POLYLINE/VERTEX/SEQEND - every reader takes these), e.g. patch outlines.
    loops: lists of (east, north)."""
    lay = _layer(layer)
    out = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009", "0", "ENDSEC",
           "0", "SECTION", "2", "ENTITIES"]
    for lp in loops:
        out += ["0", "POLYLINE", "8", lay, "66", "1", "10", "0.0", "20", "0.0", "30", "0.0",
                "70", "1" if closed else "0"]
        for x, y in lp:
            out += ["0", "VERTEX", "8", lay, "10", f"{x:.3f}", "20", f"{y:.3f}", "30", "0.0"]
        out += ["0", "SEQEND", "8", lay]
    out += ["0", "ENDSEC", "0", "EOF"]
    with open(path, "w", encoding="ascii", newline="\r\n") as fh:
        fh.write("\n".join(out) + "\n")


def write_pnezd(path, points, code="", start=1):
    """PNEZD CSV (no header) of points given as (north, east, z)."""
    with open(path, "w", encoding="ascii", newline="\r\n") as fh:
        for k, (n, e, z) in enumerate(points, start):
            fh.write(f"{k},{n:.4f},{e:.4f},{z:.4f},{code}\n")


# ---------------------------------------------------------------- TBC source-data-only exports

def read_source_only(path, bbox=None, max_edge=15.0, name=None):
    """Rebuild a TBC 'source data only' LandXML export (breaklines that are TIN edges, plus DataPoints, no faces)
    as a Surface: constrained Delaunay of the breaklines. Where breaklines cross, a point is added at the crossing
    with its elevation interpolated along the breaklines. Streams the file, so 100+ MB exports are fine.
    bbox = (emin, nmin, emax, nmax) keeps only that window.

    If the export has <Boundary> elements (and no bbox), faces outside the outer boundaries or inside void ones
    are dropped and max_edge is not used (a designed pad or stockpile can have plateau edges far over 15 m).
    Otherwise hull faces with an edge longer than max_edge are dropped."""
    from .compare import inside
    from .tinbuild import _steiner_z
    key, V, E = {}, [], set()
    bnds, bnd_type = [], None          # [(bndType, (k, 2) east/north)]

    def vid(n, e, z):
        # snap to 0.1 mm, the precision LandXML is written at, so the TIN checked here is the one written
        n, e, z = round(n, 4), round(e, 4), round(z, 4)
        k = (e, n)
        if k not in key:
            key[k] = len(V)
            V.append((n, e, z))
        return key[k]

    def keep(a):
        if bbox is None:
            return np.ones(len(a), bool)
        return (a[:, 1] >= bbox[0]) & (a[:, 0] >= bbox[1]) & (a[:, 1] <= bbox[2]) & (a[:, 0] <= bbox[3])

    in_dp, sname = 0, None
    for ev, el in ET.iterparse(str(path), events=("start", "end")):
        tag = el.tag.rsplit("}", 1)[-1]
        if ev == "start":
            if tag == "DataPoints":
                in_dp += 1
            elif tag == "Surface" and sname is None:
                sname = el.get("name")
            elif tag == "Boundary":
                bnd_type = (el.get("bndType") or "outer").lower()
            continue
        if tag == "DataPoints":
            in_dp -= 1
        elif tag == "Boundary":
            bnd_type = None
            el.clear()
        elif tag == "PntList3D" and el.text:
            a = np.array(el.text.split(), float).reshape(-1, 3)   # N E Z
            if bnd_type is not None:
                bnds.append((bnd_type, a[:, [1, 0]]))
            k = keep(a)
            if in_dp:
                for p in a[k]:
                    vid(*p)
            elif k.all():
                ids = [vid(*p) for p in a]
                E.update(tuple(sorted(x)) for x in zip(ids, ids[1:]) if x[0] != x[1])
            el.clear()
        elif tag in ("Breakline", "Surface"):
            el.clear()
    if len(V) < 3:
        raise ValueError(f"{path}: fewer than 3 points{' in bbox' if bbox else ''}")
    V = np.array(V, float)
    off = V[:, [1, 0]].mean(0)
    xy = V[:, [1, 0]] - off
    args = {"vertices": xy}
    segs = np.array(sorted(E), int).reshape(-1, 2)
    if E:
        args["segments"] = segs
    r = triangle.triangulate(args, "pcQ")
    T = np.asarray(r["triangles"], int)
    rv = np.asarray(r["vertices"], float)
    if len(rv) > len(V):                 # points added where breaklines cross
        z = [_steiner_z(q, xy, V[:, 2], segs) for q in rv[len(V):]]
        V = np.vstack([V, np.column_stack([rv[len(V):, 1] + off[1], rv[len(V):, 0] + off[0], z])])
        xy = rv
    if bnds and bbox is None:
        c = V[T][:, :, [1, 0]].mean(axis=1)
        keepf = np.zeros(len(T), bool)
        for t, pg in bnds:
            if t == "outer":
                keepf |= inside(pg, c[:, 0], c[:, 1])
        for t, pg in bnds:
            if t == "void":
                keepf &= ~inside(pg, c[:, 0], c[:, 1])
        T = T[keepf]
    else:
        Pt = xy[T]
        L = np.max(np.linalg.norm(Pt - np.roll(Pt, 1, axis=1), axis=2), axis=1)
        T = T[L < max_edge]
    return Surface(name or sname or os.path.splitext(os.path.basename(path))[0], V, T,
                   "rebuilt from source-data-only export")


# ---------------------------------------------------------------- grid files (bathymetry)

def read_xyz(path):
    """Points of a gridded `E N Z` text file (.xyz; space- or comma-separated, extra columns ignored) as
    (north, east, z), exact duplicate rows removed."""
    with open(path, encoding="latin1") as fh:
        text = fh.read().replace(",", " ")
    a = np.loadtxt(text.splitlines(), usecols=(0, 1, 2), ndmin=2)
    a = np.unique(a, axis=0)
    return a[:, [1, 0, 2]]


def read_mtx(path):
    """Points of a HYPACK sparse ASCII matrix (.MTX) grid as (north, east, z).

    Header lines: origin E, origin N, grid width, grid height, cell size x, cell size y, rotation (degrees,
    clockwise), mode flag; then `<cell index> <z>` rows. Cells are numbered row by row from the origin
    (width / cell size per row); a point is at its cell centre, rotated clockwise about the origin."""
    with open(path, encoding="latin1") as fh:
        lines = fh.read().splitlines()
    x0, y0, w, h, dx, dy, ang = (float(s) for s in lines[:7])
    rows = [ln.split() for ln in lines[8:]]
    a = np.array([(float(r[0]), float(r[1])) for r in rows if len(r) >= 2]).reshape(-1, 2)
    idx = a[:, 0].astype(np.int64)
    nc = int(round(w / dx))
    u, v = (idx % nc + 0.5) * dx, (idx // nc + 0.5) * dy
    th = math.radians(-ang)
    e = x0 + u * math.cos(th) - v * math.sin(th)
    n = y0 + u * math.sin(th) + v * math.cos(th)
    return np.column_stack([n, e, a[:, 1]])


def write_xyz(path, points, decimals=2):
    """Space-delimited `E N Z` file (CRLF, as TBC and HYPACK write them) from points given as (north, east, z)."""
    P = np.asarray(points, float)
    with open(path, "w", encoding="ascii", newline="\r\n") as out:
        for n, e, z in P:
            out.write(f"{e:.{decimals}f} {n:.{decimals}f} {z:.{decimals}f}\n")


# ---------------------------------------------------------------- point clouds

def clip_las(path, bbox, chunk=5_000_000, allow_download=False):
    """(x, y, z, classification) arrays of the points of a LAS/LAZ inside bbox (emin, nmin, emax, nmax),
    streamed in chunks. Returns None if the file is online-only (unless allow_download) or misses bbox.
    Needs laspy[lazrs]."""
    import laspy
    if not allow_download and is_online_only(path):
        return None
    X, Y, Z, C = [], [], [], []
    with laspy.open(path) as f:
        h = f.header
        if h.maxs[0] < bbox[0] or h.mins[0] > bbox[2] or h.maxs[1] < bbox[1] or h.mins[1] > bbox[3]:
            return None
        for ch in f.chunk_iterator(chunk):
            x, y = np.asarray(ch.x), np.asarray(ch.y)
            m = (x >= bbox[0]) & (x <= bbox[2]) & (y >= bbox[1]) & (y <= bbox[3])
            if m.any():
                X.append(x[m]); Y.append(y[m]); Z.append(np.asarray(ch.z)[m])
                C.append(np.asarray(ch.classification)[m])
    if not X:
        return None
    return tuple(np.concatenate(a) for a in (X, Y, Z, C))


# ---------------------------------------------------------------- orthophotos

def _world_file(image_path):
    stem = os.path.splitext(str(image_path))[0]
    for ext in (".jgw", ".jgwx", ".wld", ".tfw", ".pgw"):
        p = stem + ext
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"no world file (.jgw/.wld/.tfw/.pgw) beside {image_path}")


def ortho_crop(image, bbox_en, cache=None, downsample=2):
    """Crop a georeferenced orthophoto (with a world file beside it) to `bbox_en = (emin, nmin, emax, nmax)`.

    Uses PIL draft mode so gigapixel JPEGs are not decoded at full resolution. When `cache` is given, saves the
    cropped image and `<cache>.json` extent and reuses them on later calls.
    Returns `(PIL.Image, (e0, e1, n0, n1))` where the tuple is matplotlib `imshow` extent order.
    """
    from PIL import Image
    cache_str = str(cache) if cache else None
    if cache_str and os.path.isfile(cache_str) and os.path.isfile(cache_str + ".json"):
        with open(cache_str + ".json", encoding="utf-8") as fh:
            ext = tuple(json.load(fh))
        return Image.open(cache_str), ext
    wf = _world_file(image)
    with open(wf, encoding="utf-8") as fh:
        A, D, B, E, X0, Y0 = [float(x) for x in fh.read().split()[:6]]
    if abs(D) > 1e-9 or abs(B) > 1e-9:
        raise ValueError(f"{wf}: rotated world files are not supported (D={D}, B={B})")
    e0, n0, e1, n1 = [float(v) for v in bbox_en]
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(image) as im:
        W, H = im.size
        if downsample and downsample > 1:
            im.draft("RGB", (max(1, W // downsample), max(1, H // downsample)))
        k = W / im.size[0]
        px, py = A * k, E * k
        # World file (X0, Y0) is the centre of original pixel (0, 0); its outer corner is half an original pixel out.
        e_edge, n_edge = X0 - A / 2.0, Y0 - E / 2.0
        c0 = max(0, int(math.floor((e0 - e_edge) / px)))
        c1 = min(im.size[0], int(math.ceil((e1 - e_edge) / px)))
        r0 = max(0, int(math.floor((n1 - n_edge) / py)))
        r1 = min(im.size[1], int(math.ceil((n0 - n_edge) / py)))
        if c1 <= c0 or r1 <= r0:
            raise ValueError(f"bbox {bbox_en} does not overlap orthophoto {image}")
        crop = im.crop((c0, r0, c1, r1)).convert("RGB")
    ext = (e_edge + c0 * px, e_edge + c1 * px, n_edge + r1 * py, n_edge + r0 * py)
    if cache_str:
        parent = os.path.dirname(cache_str)
        if parent:
            os.makedirs(parent, exist_ok=True)
        crop.save(cache_str, quality=90)
        with open(cache_str + ".json", "w", encoding="utf-8") as fh:
            json.dump(list(ext), fh)
    return crop, ext


# ---------------------------------------------------------------- Trimble Access (.jxl / .job)

def read_jxl_records(path, include_deleted=False):
    """Read computed grid points from a Trimble Access JobXML (.jxl) `<FieldBook>/<PointRecord>` list.

    Returns a list of dicts `{name, code, method, time, N, E, Z}`. Later records with the same point name
    overwrite earlier ones (matching Trimble Access export order). Deleted records are skipped unless
    `include_deleted=True`."""
    root = ET.parse(str(path)).getroot()
    fb = root.find("FieldBook")
    container = fb if fb is not None else root
    pts = {}
    for p in container.iter("PointRecord"):
        if not include_deleted and (p.findtext("Deleted") or "").strip().lower() == "true":
            continue
        name = (p.findtext("Name") or "").strip()
        g = p.find("ComputedGrid")
        if not name or g is None:
            continue
        n_txt, e_txt = g.findtext("North"), g.findtext("East")
        if n_txt in (None, "") or e_txt in (None, ""):
            continue
        z_txt = g.findtext("Elevation")
        pts[name] = {
            "name": name,
            "code": (p.findtext("Code") or "").strip(),
            "method": (p.findtext("Method") or "").strip(),
            "time": p.get("TimeStamp") or "",
            "N": float(n_txt),
            "E": float(e_txt),
            "Z": float(z_txt) if z_txt not in (None, "") else float("nan"),
        }
    return list(pts.values())


def read_jxl(path, include_deleted=False):
    """Read computed grid points from a Trimble Access JobXML (.jxl) as a `Shots` object (N, E, Z)."""
    recs = read_jxl_records(path, include_deleted=include_deleted)
    names = [r["name"] for r in recs]
    codes = [r["code"] for r in recs]
    pts = np.array([(r["N"], r["E"], r["Z"]) for r in recs], float).reshape(-1, 3)
    return Shots(names, pts, codes, str(path))


def job_strings(path, min_len=4):
    """Extract unique printable ASCII strings (length >= `min_len`) from a binary Trimble Access `.job` file,
    preserving first-seen order (useful for inspecting point names, codes, and job metadata without TBC)."""
    with open(path, "rb") as fh:
        data = fh.read()
    seen, out = set(), []
    rx = re.compile(rb"[ -~]{%d,}" % int(min_len))
    for m in rx.finditer(data):
        s = m.group().decode("ascii", errors="ignore").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


_GRS80_A = 6378137.0
_GRS80_E2 = (1.0 / 298.257222101) * (2.0 - 1.0 / 298.257222101)


def _geo2ecef(lat_rad, lon_rad, h):
    n = _GRS80_A / math.sqrt(1.0 - _GRS80_E2 * math.sin(lat_rad) ** 2)
    return (
        (n + h) * math.cos(lat_rad) * math.cos(lon_rad),
        (n + h) * math.cos(lat_rad) * math.sin(lon_rad),
        (n * (1.0 - _GRS80_E2) + h) * math.sin(lat_rad),
    )


def _ecef2geo(x, y, z):
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - _GRS80_E2))
    for _ in range(10):
        n = _GRS80_A / math.sqrt(1.0 - _GRS80_E2 * math.sin(lat) ** 2)
        h = p / math.cos(lat) - n
        lat = math.atan2(z, p * (1.0 - _GRS80_E2 * n / (n + h)))
    return lat, lon, h


def decode_job_rtk(path, name_re, base_lat_deg, base_lon_deg, *,
                   src_crs="EPSG:4326", dst_crs=None, shift=(0.0, 0.0, 0.0),
                   max_baseline=5000.0, vec_offsets=(56, 64, 72)):
    """Decode GNSS RTK rover points from a binary Trimble Access `.job` file without TBC.

    Scans for base-station `(lat_rad, lon_rad, h_ell)` double triples inside `base_lat_deg = (min_deg, max_deg)`
    and `base_lon_deg = (min_deg, max_deg)`, then adds each rover point's ECEF baseline vector `(dX, dY, dZ)`
    stored as little-endian doubles at `vec_offsets` bytes past the start of each `name_re` match.

    When `dst_crs` is given (e.g. `"EPSG:3157"`), transforms `(lon_deg, lat_deg)` via `pyproj` and applies
    `shift = (dN, dE, dZ)` (datum/geoid calibration fitted on a job that also has a CSV export).
    Returns a list of dicts `{name, lat_deg, lon_deg, h_ell, N, E, Z, vec, base}` (`N/E` are None when `dst_crs`
    is None)."""
    import struct
    with open(path, "rb") as fh:
        data = fh.read()
    lat_lo, lat_hi = math.radians(base_lat_deg[0]), math.radians(base_lat_deg[1])
    lon_lo, lon_hi = math.radians(base_lon_deg[0]), math.radians(base_lon_deg[1])

    bases = []
    for off in range(0, max(0, len(data) - 23)):
        la, lo = struct.unpack_from("<dd", data, off)
        if lat_lo < la < lat_hi and lon_lo < lo < lon_hi:
            h = struct.unpack_from("<d", data, off + 16)[0]
            if math.isfinite(h) and -500.0 < h < 10000.0:
                bases.append((off, la, lo, h))

    xf = None
    if dst_crs:
        from pyproj import Transformer
        xf = Transformer.from_crs(src_crs, dst_crs, always_xy=True)

    pat = name_re.encode("ascii") if isinstance(name_re, str) else name_re
    max_off = max(vec_offsets) + 8
    dn, de, dz = (float(shift[0]), float(shift[1]), float(shift[2]))
    out = []
    for m in re.finditer(pat, data):
        o = m.start()
        if o + max_off > len(data):
            continue
        v = [struct.unpack_from("<d", data, o + k)[0] for k in vec_offsets]
        if not all(math.isfinite(x) and 1e-4 < abs(x) < max_baseline for x in v):
            continue
        prev = [b for b in bases if b[0] < o]
        if not prev:
            continue
        _, la, lo, bh = prev[-1]
        bx, by, bz = _geo2ecef(la, lo, bh)
        rlat, rlon, rh = _ecef2geo(bx + v[0], by + v[1], bz + v[2])
        lat_d, lon_d = math.degrees(rlat), math.degrees(rlon)
        if xf is not None:
            e, n = xf.transform(lon_d, lat_d)
            n_val, e_val = n + dn, e + de
        else:
            n_val, e_val = None, None
        out.append({
            "name": m.group().decode("ascii", errors="replace"),
            "lat_deg": lat_d,
            "lon_deg": lon_d,
            "h_ell": rh,
            "N": n_val,
            "E": e_val,
            "Z": rh + dz,
            "vec": tuple(v),
            "base": (math.degrees(la), math.degrees(lo), bh),
        })
    return out


# ---------------------------------------------------------------- Outlook .msg (pure-Python OLE2)

def read_msg(path, extract_dir=None):
    """Parse an Outlook OLE2 ``.msg`` file using the Python standard library only.

    Returns ``{"subject", "sender", "body_text", "body_html", "text", "attachments"}`` where ``text`` is
    plain text (falling back to HTML-stripped ``body_html``) and each attachment is
    ``{"name", "size", "data", "saved_to"}``. When ``extract_dir`` is given, attachments are written there."""
    import struct
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise ValueError(f"Not an OLE2 .msg file: {path}")

    sector_shift = struct.unpack_from("<H", data, 30)[0]
    mini_sector_shift = struct.unpack_from("<H", data, 32)[0]
    sector_size = 1 << sector_shift
    mini_sector_size = 1 << mini_sector_shift
    first_dir_sector = struct.unpack_from("<I", data, 48)[0]
    mini_cutoff = struct.unpack_from("<I", data, 56)[0]
    first_minifat_sector = struct.unpack_from("<I", data, 60)[0]
    num_minifat_sectors = struct.unpack_from("<I", data, 64)[0]
    first_difat_sector = struct.unpack_from("<I", data, 68)[0]
    num_difat_sectors = struct.unpack_from("<I", data, 72)[0]

    def read_sector(sec_id):
        off = (sec_id + 1) * sector_size
        return data[off:off + sector_size]

    fat_sectors = list(struct.unpack_from("<109I", data, 76))
    difat_sec = first_difat_sector
    for _ in range(num_difat_sectors):
        if difat_sec >= 0xFFFFFFFE:
            break
        buf = read_sector(difat_sec)
        count = (sector_size // 4) - 1
        fat_sectors.extend(struct.unpack_from(f"<{count}I", buf, 0))
        difat_sec = struct.unpack_from("<I", buf, count * 4)[0]
    fat_sectors = [s for s in fat_sectors if s < 0xFFFFFFFC]

    fat = []
    for s in fat_sectors:
        buf = read_sector(s)
        fat.extend(struct.unpack_from(f"<{sector_size // 4}I", buf, 0))

    def read_chain(start_sec, max_len=None):
        out_b = bytearray()
        sec = start_sec
        seen = set()
        while sec < 0xFFFFFFFE and sec not in seen:
            seen.add(sec)
            out_b.extend(read_sector(sec))
            if max_len is not None and len(out_b) >= max_len:
                return bytes(out_b[:max_len])
            if sec >= len(fat):
                break
            sec = fat[sec]
        return bytes(out_b[:max_len] if max_len is not None else out_b)

    dir_bytes = read_chain(first_dir_sector)
    entries = []
    for idx, off in enumerate(range(0, len(dir_bytes), 128)):
        ent = dir_bytes[off:off + 128]
        if len(ent) < 128:
            break
        name_len = struct.unpack_from("<H", ent, 64)[0]
        obj_type = ent[66]
        left_sib, right_sib, child = struct.unpack_from("<III", ent, 68)
        name = ent[:max(0, name_len - 2)].decode("utf-16-le", errors="replace") if obj_type != 0 else ""
        start_sec = struct.unpack_from("<I", ent, 116)[0]
        size = struct.unpack_from("<I", ent, 120)[0] if sector_size == 512 else struct.unpack_from("<Q", ent, 120)[0]
        entries.append({
            "idx": idx, "name": name, "type": obj_type,
            "left": left_sib, "right": right_sib, "child": child,
            "start": start_sec, "size": size,
        })

    if not entries:
        raise ValueError(f"Empty OLE2 directory in {path}")
    root = entries[0]
    mini_stream = read_chain(root["start"], root["size"]) if root["size"] > 0 else b""
    minifat = []
    if num_minifat_sectors > 0 and first_minifat_sector < 0xFFFFFFFE:
        mf_bytes = read_chain(first_minifat_sector)
        minifat = list(struct.unpack_from(f"<{len(mf_bytes) // 4}I", mf_bytes, 0))

    def read_mini_chain(start_sec, size):
        out_b = bytearray()
        sec = start_sec
        seen = set()
        while sec < 0xFFFFFFFE and sec not in seen and len(out_b) < size:
            seen.add(sec)
            off = sec * mini_sector_size
            out_b.extend(mini_stream[off:off + mini_sector_size])
            if sec >= len(minifat):
                break
            sec = minifat[sec]
        return bytes(out_b[:size])

    def read_stream(ent):
        if ent["size"] < mini_cutoff:
            return read_mini_chain(ent["start"], ent["size"])
        return read_chain(ent["start"], ent["size"])

    def collect_children(node_idx, prefix=""):
        if node_idx >= len(entries) or node_idx == 0xFFFFFFFF:
            return []
        res, stack, visited = [], [node_idx], set()
        while stack:
            i = stack.pop()
            if i == 0xFFFFFFFF or i >= len(entries) or i in visited:
                continue
            visited.add(i)
            e = entries[i]
            full = f"{prefix}/{e['name']}" if prefix else e["name"]
            res.append((full, e))
            if e["left"] != 0xFFFFFFFF:
                stack.append(e["left"])
            if e["right"] != 0xFFFFFFFF:
                stack.append(e["right"])
            if e["type"] == 1 and e["child"] != 0xFFFFFFFF:
                res.extend(collect_children(e["child"], full))
        return res

    all_nodes = collect_children(root["child"])
    subject, sender, body_text, body_html = "", "", "", ""
    for full, e in all_nodes:
        if e["type"] != 2 or "/" in full or not full.startswith("__substg1.0_"):
            continue
        tag = full[12:16].upper()
        ptype = full[16:20].upper()
        raw = read_stream(e)
        dec = "utf-16-le" if ptype == "001F" else "cp1252"
        if tag == "1000" and ptype in ("001F", "001E"):
            body_text = raw.decode(dec, errors="replace").rstrip("\x00")
        elif tag == "1013":
            if ptype == "0102":
                body_html = raw.decode("utf-8", errors="replace")
            elif ptype in ("001F", "001E"):
                body_html = raw.decode(dec, errors="replace")
        elif tag == "0037":
            subject = raw.decode(dec, errors="replace").rstrip("\x00")
        elif tag in ("0C1A", "0C1F") and not sender:
            sender = raw.decode(dec, errors="replace").rstrip("\x00")

    attach_groups = {}
    for full, e in all_nodes:
        if full.startswith("__attach_version1.0_#") and "/" in full:
            grp, leaf = full.split("/", 1)
            attach_groups.setdefault(grp, {})[leaf] = e

    attachments = []
    if extract_dir is not None:
        os.makedirs(str(extract_dir), exist_ok=True)
    for grp, leaves in sorted(attach_groups.items()):
        fname = None
        for k in ("__substg1.0_3707001F", "__substg1.0_3704001F", "__substg1.0_3707001E"):
            if k in leaves:
                raw = read_stream(leaves[k])
                fname = raw.decode("utf-16-le" if k.endswith("1F") else "cp1252", errors="replace").rstrip("\x00")
                break
        if "__substg1.0_37010102" in leaves:
            raw = read_stream(leaves["__substg1.0_37010102"])
            safe_name = os.path.basename(fname or f"{grp}.bin")
            saved_to = None
            if extract_dir is not None:
                dest = os.path.join(str(extract_dir), safe_name)
                with open(dest, "wb") as out_f:
                    out_f.write(raw)
                saved_to = dest
            attachments.append({"name": safe_name, "size": len(raw), "data": raw, "saved_to": saved_to})

    text = body_text
    if not text and body_html:
        txt = re.sub(r"<style.*?</style>", "", body_html, flags=re.S | re.I)
        txt = re.sub(r"<[^>]+>", "\n", txt)
        text = re.sub(r"\n{3,}", "\n\n", txt).strip()

    return {
        "subject": subject,
        "sender": sender,
        "body_text": body_text,
        "body_html": body_html,
        "text": text,
        "attachments": attachments,
    }
