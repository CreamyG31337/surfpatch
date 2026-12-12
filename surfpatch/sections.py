"""Cross-sections along an alignment or polyline + section-to-section comparison.

Replaces Cyclone 3DR `SSurveying.CreateCrossSections` & `CompareCrossSections` and TBC Stored Cross-Sections:

    python -m surfpatch sections ALIGNMENT SURFACE_A [SURFACE_B] --step 10 --half-width 15 --out DIR

Supports:
- Alignment/path: Trimble `.rxl`, LandXML `<Alignment>`, or any DXF/LandXML polyline.
- Surfaces: LandXML TIN (`.xml`), DXF mesh, or point clouds (`.las`/`.laz`/`.csv`/DXF POINTs via thin slice).
- When two surfaces are provided (e.g. design vs. as-built, or pre vs. post), computes per-station cut/fill
  (overbreak/underbreak) areas, max deviations, RMS, and average-end-area cumulative volumes.

Outputs:
    <stem>_sections.pdf   multi-page 11x17 landscape cross-section sheets (6 sections/page, shaded cut/fill)
    <stem>_sections.csv   per-station area, deviation, and average-end-area cumulative volume table
    <stem>_sections.dxf   3D cross-section polylines on per-surface layers with station names
"""
from __future__ import annotations

import csv
import math
import os

import numpy as np

from rxlkit.stations import fmt_sta
from .cloudgeom import read_cloud_nez
from .compare import Sampler
from .linework import Line, read_ground, read_lines, write_lines_dxf


# ---------------------------------------------------------------- path / alignment adapter


class _PolylinePath:
    """Wrap a `Line` as an alignment-like path with `start_station`, `end_station`, and `xy_at(sta, off)`."""

    def __init__(self, line: Line, start_station: float = 0.0):
        pts = line.ring() if line.closed else line.pts
        if len(pts) < 2:
            raise ValueError("path polyline needs at least 2 vertices")
        self.pts = np.asarray(pts[:, :2], float)  # (N, E)
        d = np.diff(self.pts, axis=0)
        seg_l = np.hypot(d[:, 0], d[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(seg_l)]) + float(start_station)
        self.start_station = float(self.cum[0])
        self.end_station = float(self.cum[-1])

    def xy_at(self, sta: float, off: float = 0.0) -> tuple[float, float]:
        s = max(self.start_station, min(self.end_station, float(sta)))
        idx = int(np.searchsorted(self.cum, s, side="right")) - 1
        idx = max(0, min(idx, len(self.pts) - 2))
        s0, s1 = self.cum[idx], self.cum[idx + 1]
        t = (s - s0) / (s1 - s0) if s1 > s0 else 0.0
        p0, p1 = self.pts[idx], self.pts[idx + 1]
        base = p0 + t * (p1 - p0)
        d = p1 - p0
        L = float(np.hypot(d[0], d[1]))
        if L < 1e-12:
            return float(base[0]), float(base[1])
        # Unit forward (dn, de); right-hand perpendicular is (-de, dn)
        un, ue = d[0] / L, d[1] / L
        return float(base[0] - off * ue), float(base[1] + off * un)


def load_path(path: str, name: str | None = None, start_station: float = 0.0):
    """Load an alignment (.rxl, LandXML Alignment) or polyline (DXF / LandXML PlanFeatures)."""
    low = path.lower()
    if low.endswith(".rxl"):
        from rxlkit.roadxml import Corridor
        return Corridor.load(path).alignment
    if low.endswith(".xml"):
        try:
            from rxlkit.landxml import read_alignment
            return read_alignment(path, name=name)
        except Exception:
            pass
    lines = read_lines(path)
    if not lines:
        raise ValueError(f"no alignment or polyline found in {path}")
    return _PolylinePath(lines[0], start_station=start_station)


def _xy_at(aln, sta: float, off: float) -> tuple[float, float]:
    if hasattr(aln, "xy_at"):
        return aln.xy_at(sta, off)
    n_c, e_c, az = aln.at(sta)
    return float(n_c - off * math.sin(az)), float(e_c + off * math.cos(az))


# ---------------------------------------------------------------- surface / cloud sampler


class _SectionSource:
    """Unified sampler for a TIN surface or point cloud along section lines."""

    def __init__(self, path: str, label: str, surface_name: str | None = None, half_thick: float = 0.25):
        self.label = label
        self.half_thick = float(half_thick)
        ext = os.path.splitext(path)[1].lower()
        self.kind = "tin"
        self._sampler = None
        self._cloud = None

        if ext in (".las", ".laz", ".csv", ".txt", ".xyz"):
            self.kind = "cloud"
            self._cloud = read_cloud_nez(path)
        else:
            try:
                P, F = read_ground(path, name=surface_name)
                self._sampler = Sampler(P, F)
            except Exception:
                self.kind = "cloud"
                self._cloud = read_cloud_nez(path)

    def sample(self, ns: np.ndarray, es: np.ndarray, offs: np.ndarray) -> np.ndarray:
        if self.kind == "tin":
            return self._sampler(es, ns)
        # Thin slice projection from point cloud onto section line
        P = self._cloud
        p0 = np.array([ns[0], es[0]], float)
        p1 = np.array([ns[-1], es[-1]], float)
        d = p1 - p0
        L = float(np.hypot(d[0], d[1]))
        if L < 1e-9 or len(P) == 0:
            return np.full(len(offs), np.nan)
        u = d / L  # along-section unit vector (left -> right)
        nrm = np.array([-u[1], u[0]])  # normal to section plane
        rel = P[:, :2] - p0[None, :]
        dist_plane = np.abs(rel @ nrm)
        m = dist_plane <= self.half_thick
        if not m.any():
            return np.full(len(offs), np.nan)
        sub_s = rel[m] @ u + float(offs[0])
        sub_z = P[m, 2]
        step = float(offs[1] - offs[0]) if len(offs) > 1 else 0.5
        out = np.full(len(offs), np.nan)
        for i, o in enumerate(offs):
            bm = np.abs(sub_s - o) <= 0.6 * step
            if bm.any():
                out[i] = float(np.median(sub_z[bm]))
        return out


# ---------------------------------------------------------------- core computation


def compare_profile(offs: np.ndarray, z_a: np.ndarray, z_b: np.ndarray) -> dict:
    """Compare profile B against reference A (`dz = z_b - z_a`, + = fill/over, - = cut/under)."""
    ok = np.isfinite(z_a) & np.isfinite(z_b)
    if ok.sum() < 2:
        return {
            "overlap_m": 0.0,
            "fill_area_m2": 0.0,
            "cut_area_m2": 0.0,
            "net_area_m2": 0.0,
            "max_fill_m": float("nan"),
            "max_cut_m": float("nan"),
            "rms_m": float("nan"),
        }
    dz = z_b - z_a
    # Integrate contiguous overlapping runs cleanly
    fill_a = 0.0
    cut_a = 0.0
    ov_len = 0.0
    for i in range(len(offs) - 1):
        if not (ok[i] and ok[i + 1]):
            continue
        dx = float(offs[i + 1] - offs[i])
        ov_len += dx
        y0, y1 = float(dz[i]), float(dz[i + 1])
        if y0 >= 0 and y1 >= 0:
            fill_a += 0.5 * (y0 + y1) * dx
        elif y0 <= 0 and y1 <= 0:
            cut_a += 0.5 * (-y0 - y1) * dx
        else:
            # Crosses zero inside segment
            t = abs(y0) / (abs(y0) + abs(y1))
            if y0 > 0:
                fill_a += 0.5 * y0 * (t * dx)
                cut_a += 0.5 * (-y1) * ((1.0 - t) * dx)
            else:
                cut_a += 0.5 * (-y0) * (t * dx)
                fill_a += 0.5 * y1 * ((1.0 - t) * dx)

    dv = dz[ok]
    return {
        "overlap_m": ov_len,
        "fill_area_m2": fill_a,
        "cut_area_m2": cut_a,
        "net_area_m2": fill_a - cut_a,
        "max_fill_m": float(np.max(dv)),
        "max_cut_m": float(np.min(dv)),
        "rms_m": float(np.sqrt(np.mean(dv ** 2))),
    }


def extract_sections(
    aln,
    src_a: _SectionSource,
    src_b: _SectionSource | None = None,
    sta_step: float = 10.0,
    half_width: float = 15.0,
    off_step: float = 0.5,
    sta_range: tuple[float, float] | None = None,
) -> list[dict]:
    """Slice `src_a` (and optional `src_b`) along `aln` and compute per-station comparison + AEA volumes."""
    if sta_range is not None:
        s0, s1 = float(sta_range[0]), float(sta_range[1])
    else:
        s0 = float(getattr(aln, "start_station", getattr(aln, "s", [0.0])[0]))
        s1 = float(getattr(aln, "end_station", getattr(aln, "s", [0.0])[-1]))

    n_sta = max(1, int(math.floor((s1 - s0) / sta_step + 1e-9)) + 1)
    stations = [round(s0 + i * sta_step, 6) for i in range(n_sta)]
    offs = np.arange(-half_width, half_width + 0.5 * off_step, off_step)

    out: list[dict] = []
    cum_fill = 0.0
    cum_cut = 0.0
    prev = None

    for sta in stations:
        xy = [_xy_at(aln, sta, float(o)) for o in offs]
        ns = np.array([p[0] for p in xy], float)
        es = np.array([p[1] for p in xy], float)
        za = src_a.sample(ns, es, offs)
        zb = src_b.sample(ns, es, offs) if src_b is not None else None

        rec = {
            "station": sta,
            "sta_str": fmt_sta(sta),
            "offs": offs,
            "ns": ns,
            "es": es,
            "z_a": za,
            "z_b": zb,
        }
        if zb is not None:
            cmp = compare_profile(offs, za, zb)
            if prev is not None:
                ds = sta - prev["station"]
                cum_fill += 0.5 * (prev["fill_area_m2"] + cmp["fill_area_m2"]) * ds
                cum_cut += 0.5 * (prev["cut_area_m2"] + cmp["cut_area_m2"]) * ds
            rec.update(cmp)
            rec["cum_fill_m3"] = cum_fill
            rec["cum_cut_m3"] = cum_cut
            rec["cum_net_m3"] = cum_fill - cum_cut
            prev = rec
        out.append(rec)
    return out


# ---------------------------------------------------------------- CLI runner & 11x17 PDF


def run_sections(
    alignment_path: str,
    surface_a: str,
    out_dir: str,
    surface_b: str | None = None,
    sta_step: float = 10.0,
    half_width: float = 15.0,
    off_step: float = 0.5,
    sta_range: tuple[float, float] | None = None,
    label_a: str | None = None,
    label_b: str | None = None,
    name_a: str | None = None,
    name_b: str | None = None,
    half_thick: float = 0.25,
    name: str | None = None,
    title: str | None = None,
) -> dict:
    """CLI runner for `surfpatch sections` -> multi-page 11x17 PDF, CSV, 3D DXF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    aln = load_path(alignment_path)
    la = label_a or os.path.splitext(os.path.basename(surface_a))[0]
    lb = (label_b or os.path.splitext(os.path.basename(surface_b))[0]) if surface_b else None
    src_a = _SectionSource(surface_a, la, surface_name=name_a, half_thick=half_thick)
    src_b = _SectionSource(surface_b, lb, surface_name=name_b, half_thick=half_thick) if surface_b else None

    secs = extract_sections(aln, src_a, src_b, sta_step=sta_step, half_width=half_width, off_step=off_step, sta_range=sta_range)
    stem = name or f"{la}_sections"
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, f"{stem}_sections.pdf")
    csv_path = os.path.join(out_dir, f"{stem}_sections.csv")
    dxf_path = os.path.join(out_dir, f"{stem}_sections.dxf")

    # CSV summary
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if src_b is not None:
            w.writerow(["station", "sta_text", "overlap_m", "fill_area_m2", "cut_area_m2", "net_area_m2",
                        "max_fill_m", "max_cut_m", "rms_m", "cum_fill_m3", "cum_cut_m3", "cum_net_m3"])
            for s in secs:
                w.writerow([
                    f"{s['station']:.3f}", s["sta_str"], f"{s['overlap_m']:.2f}",
                    f"{s['fill_area_m2']:.3f}", f"{s['cut_area_m2']:.3f}", f"{s['net_area_m2']:+.3f}",
                    "" if math.isnan(s["max_fill_m"]) else f"{s['max_fill_m']:+.4f}",
                    "" if math.isnan(s["max_cut_m"]) else f"{s['max_cut_m']:+.4f}",
                    "" if math.isnan(s["rms_m"]) else f"{s['rms_m']:.4f}",
                    f"{s['cum_fill_m3']:.2f}", f"{s['cum_cut_m3']:.2f}", f"{s['cum_net_m3']:+.2f}",
                ])
        else:
            w.writerow(["station", "sta_text", "valid_pts", "z_min", "z_max"])
            for s in secs:
                ok = np.isfinite(s["z_a"])
                w.writerow([
                    f"{s['station']:.3f}", s["sta_str"], int(ok.sum()),
                    f"{float(np.nanmin(s['z_a'])):.3f}" if ok.any() else "",
                    f"{float(np.nanmax(s['z_a'])):.3f}" if ok.any() else "",
                ])

    # 3D DXF polylines
    dxf_lines = []
    for s in secs:
        ok_a = np.isfinite(s["z_a"])
        if ok_a.sum() >= 2:
            dxf_lines.append(Line(
                name=f"STA_{s['sta_str']}_{la}",
                pts=np.column_stack([s["ns"][ok_a], s["es"][ok_a], s["z_a"][ok_a]]),
                layer=f"SEC_{la}",
            ))
        if s["z_b"] is not None:
            ok_b = np.isfinite(s["z_b"])
            if ok_b.sum() >= 2:
                dxf_lines.append(Line(
                    name=f"STA_{s['sta_str']}_{lb}",
                    pts=np.column_stack([s["ns"][ok_b], s["es"][ok_b], s["z_b"][ok_b]]),
                    layer=f"SEC_{lb}",
                ))
    write_lines_dxf(dxf_path, dxf_lines)

    # Multi-page 11x17 landscape cross-section sheets (6 per page: 3 rows x 2 cols)
    per_page = 6
    n_pages = max(1, math.ceil(len(secs) / per_page))
    with PdfPages(pdf_path) as pdf:
        for pi in range(n_pages):
            chunk = secs[pi * per_page : (pi + 1) * per_page]
            fig, axes = plt.subplots(3, 2, figsize=(17, 11))
            fig.subplots_adjust(left=0.05, right=0.97, top=0.90, bottom=0.06, hspace=0.38, wspace=0.16)
            for idx, ax in enumerate(axes.ravel()):
                if idx >= len(chunk):
                    ax.axis("off")
                    continue
                s = chunk[idx]
                offs = s["offs"]
                za = s["z_a"]
                ax.plot(offs, za, color="#1f5aa6", linewidth=1.6, label=la)
                if s["z_b"] is not None:
                    zb = s["z_b"]
                    ax.plot(offs, zb, color="#d9480f", linewidth=1.4, linestyle="--", label=lb)
                    ok = np.isfinite(za) & np.isfinite(zb)
                    if ok.any():
                        ax.fill_between(offs, za, zb, where=ok & (zb >= za), color="#2b8a3e", alpha=0.25, interpolate=True)
                        ax.fill_between(offs, za, zb, where=ok & (zb < za), color="#c92a2a", alpha=0.25, interpolate=True)
                    hdr = f"STA {s['sta_str']}  |  Fill {s['fill_area_m2']:.2f} m2  Cut {s['cut_area_m2']:.2f} m2"
                else:
                    hdr = f"STA {s['sta_str']}"
                ax.axvline(0.0, color="#888888", linewidth=0.7, linestyle=":")
                ax.grid(True, linestyle="--", alpha=0.35)
                ax.set_title(hdr, fontsize=9.5, fontweight="bold")
                ax.set_xlabel("Offset (m)", fontsize=8)
                ax.set_ylabel("Elev (m)", fontsize=8)
                if idx == 0:
                    ax.legend(loc="upper right", fontsize=8)

            sheet_title = title or (f"Cross-Sections: {la} vs {lb}" if lb else f"Cross-Sections: {la}")
            fig.suptitle(f"{sheet_title} — Sheet {pi + 1}/{n_pages}", fontsize=13, fontweight="bold", y=0.96)
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

    summary = {"station_count": len(secs), "pdf": pdf_path, "csv": csv_path, "dxf": dxf_path}
    if src_b is not None and secs:
        summary["cum_fill_m3"] = round(secs[-1]["cum_fill_m3"], 2)
        summary["cum_cut_m3"] = round(secs[-1]["cum_cut_m3"], 2)
        summary["cum_net_m3"] = round(secs[-1]["cum_net_m3"], 2)
    return summary
