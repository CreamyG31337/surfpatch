# surfpatch

Check and repair LandXML TIN surfaces built from survey data, compute exact TBC-matched isopach volumes, generate 3-page TIN-to-TIN volume report PDFs, build cut/fill wall map sheets from laser scans, and verify design surfaces against drawn PDF cross-sections. Every surface it writes passes [rxlkit](../rxlkit)'s TIN checks (one winding, no zero-area faces, no duplicate XY, no edge on more than two faces) plus an area check. Faces outside the repaired area are kept exactly as they were.

![Cut/fill map sheet of a synthetic rock channel wall](docs/cfmap_example.png)

*`surfpatch cfmap` — unrolled rock-wall cut/fill map sheet against an `.rxl` design corridor, with TBC stepped bands, daylight line, scan-date divider, and title block (`sheetwrap`). Synthetic local-grid example.*

![3-page TIN-to-TIN volume report](docs/volreport_example.png)

*`surfpatch volreport` — 3-page TIN-to-TIN utility duct-bank volume report (summary + locator, fill-depth plan over orthophoto, true-scale cross-section with design conduits and volume deduction). Synthetic local-grid example.*

## Commands

```
python -m surfpatch info     SURF.xml [...]                       counts, extents, TIN checks
python -m surfpatch spikes   SURF.xml [--boundary B.dxf] [--threshold 0.75]
python -m surfpatch sparse   SURF.xml [--max-edge 12 --min-area 300] [--json regions.json]
python -m surfpatch trace    SURF.xml --csv "DIR\*.csv" [--boundary B.dxf]      which CSVs the vertices came from
python -m surfpatch cut      SURF.xml OUT.xml --csv BAD.csv ... [--code REGEX] [--name "X REV1"]
python -m surfpatch cut      SURF.xml OUT.xml --boundary AREA.dxf               remove every vertex inside
python -m surfpatch insert   SURF.xml OUT.xml --csv SHOTS.csv ... [--code REGEX] [--boundary AREA.dxf]
python -m surfpatch diff     NEW.xml OLD.xml [--boundary AREA.dxf] [--step 0.25]  volume NEW - OLD (grid, quick)
python -m surfpatch isopach  OG.xml ASBUILT.xml [--boundary AREA.dxf] [--interval 4 --origin 1] [--zero-dxf ZERO.dxf]
                             exact cut/fill, areas, max depths, volumes by elevation range (TBC Earthwork Volume Report)
python -m surfpatch drone    SURF.xml OUT_DIR --laz "flights\*.laz" [--boundary AREA.dxf] [--check TLS.laz]
python -m surfpatch todxf    SURF.xml [...]                                       R12 polyface mesh per surface
python -m surfpatch rebuild-source EXPORT.xml OUT.xml [--bbox EMIN NMIN EMAX NMAX]
python -m surfpatch mtx-to-xyz GRID.MTX [OUT.xyz]                               HYPACK .MTX bathymetry -> E N Z .xyz
python -m surfpatch cfmap    CONFIG.json SCAN.csv|.laz [...] --out DIR [--name STEM] [--engine section]
python -m surfpatch volreport JOB.json [NAME...] [--out DIR] [--overwrite] [--check]  3-page TIN-to-TIN volume report PDFs
                                                    (existing PDFs are kept unless --overwrite)
python -m surfpatch multilift CONFIG.json --out DIR [--name STEM]                 11x17 multi-lift stacked volume report PDF + CSV
python -m surfpatch review3d CONFIG.json --out page.html                          one interactive 3D page of the lifts in volreport job files,
                                                                                  with automatic checks (config: see surfpatch/review3d.py)
python -m surfpatch lazcheck FLIGHT.laz --control CTRL.csv [--radius 0.5] [--classes 2] [--stat plane|median|low]
                                                    vertical bias & planar tilt vs control (robust local plane per point)
python -m surfpatch lazcheck NEW.laz --against OLD.laz [--cell 1]                 flight vs flight: lowest-per-cell difference,
                                                    tilt plane (real change dropped) and 100 m block medians
python -m surfpatch seccheck CONFIG.json --out DIR [--design D.xml] [--no-plots]  design TIN vs every section drawn on vector
                                                    PDF sheets, full width; exit code 2 on FAIL
python -m surfpatch seccheck --styles SHEET.pdf [--page N]                      stroke colours/widths on a sheet (pick the line)
python -m surfpatch stocheck CONFIG.json --out DIR [--csv F...] [--alignment A.rxl] [--name STEM]
python -m surfpatch blastcheck CONFIG.json --out DIR [--csv F...] [--alignment A.rxl] [--name STEM]
python -m surfpatch rocksupport CONFIG.json --out DIR [--csv F...] [--alignment A.rxl] [--name STEM]
                                                    dowel / rock bolt / drain as-builts on the walls of an .rxl cut
                                                    station / offset / dEl check of field shots vs an .rxl design
                                                    (11x17 PDF + XLSX + points CSV); exit code 2 if any shot is out
python -m surfpatch tie [CONFIG.json] --edge DXF --ground XML --side left|right|out|in --cut 2:1 --fill 1.5:1 --out DIR
                                                    slope from a design edge to the ground: catch line, slope TIN,
                                                    exact volumes, stations table, sections
python -m surfpatch drape INPUT SURFACE --out DIR   lines / points onto a TIN (vertex at every TIN-edge crossing)
python -m surfpatch inverse POINTS.csv|LINES.dxf [--path A,B,C | --pairs A-B | --radial CP] [--closed] [--out DIR]
                                                    bearings / distances / area; DXF line and curve table
python -m surfpatch cogo SCRIPT.cogo --out DIR      COGO / drafting command file -> named DXF, LandXML, CSV, PDF
```

- `cut --csv` removes the vertices that match a shot within 6 mm in 3D (`--tol`). The faces that used them are
  re-triangulated (constrained Delaunay, the hole's outline held fixed), so the patch meets the rest
  edge-for-edge. If a removed vertex was on the outer hull, the small hull area it made is lost and reported.
- `insert` skips shots within 0.10 m of an existing vertex (`--min-sep`), duplicates, and shots off the
  surface. It rebuilds the faces containing a shot plus one ring of neighbours (`--rings`).
- CSVs: a header row is used if present (Point/Northing/Easting/Elevation/Code or P/N/E/Z/D). Otherwise the
  columns are `--order PNEZD`.
- `rebuild-source` turns a TBC "source data only" export (2-point breaklines = TIN edges, no faces) back into a
  TIN. It streams the file, so 100+ MB exports are fine. Where breaklines cross, a point is added at the crossing
  (elevation interpolated along the breaklines). If the export has a `<Boundary>` (outer / void), the TIN is clipped
  to it, as TBC does; only without one are hull triangles with an edge over `--max-edge` (15 m) dropped. (Before
  2026-11-20 it always used the 15 m limit, which removed the plateau of a designed pad, and fell back to a plain
  Delaunay when breaklines crossed.)
- `mtx-to-xyz` converts a HYPACK sparse ASCII matrix (.MTX: origin, size, cell size, clockwise rotation, then
  `cell z` rows) to a space-delimited `E N Z` file, points at cell centres. Checked exact against paired
  .MTX/.xyz deliveries. In Python: `io.read_mtx`, `io.read_xyz`, `io.write_xyz`, and `tinbuild.tin_from_grid`
  (Delaunay, edges over 2.6 m dropped: matches TBC's TIN of a 0.5 m grid).
- `drone` patches a surface that is out of date because the ground was dug lower after it was built. The flights
  are binned into 0.5 m cells (`--step`), taking each flight's median Z per cell. A cell's ground is the lowest
  value that a second flight confirms within 0.10 m (`--confirm`), so one bad or low flight is never used on its
  own. The patch covers only cells where that ground is more than 0.10 m below the surface (`--min-drop`). Wall
  cells (high spread or steeper than 45 deg) are not trusted. Neither are cells where an independent `--check`
  cloud (e.g. a terrestrial scan) disagrees by more than 0.25 m. Small pieces under 4 m2 (`--min-area`) are
  dropped. The patch never raises the surface. It writes `NAME.xml` (grid TIN), `NAME.csv` (PNEZD) and
  `NAME BNDY.dxf` to OUT_DIR, for pasting into the composite in TBC. OneDrive online-only flights are skipped
  unless `--download` is given.
- Multi-surface files: `--surface NAME`.
- `cfmap` makes cut/fill map sheets of a wall scan against a design corridor (.rxl).
  - **Distance:** each point is measured square to the design wall, by CloudCompare cloud-to-mesh (`surfpatch.cc`)
    or, without CloudCompare, the design cross-section (`--engine section`). The wall mesh is built from the RXL
    (`rxlkit.wall_surface`) unless the config names LandXML walls. Faces are wound up, i.e. toward the open side.
  - **Points dropped:** floor points (below toe + `toe_margin`), points off the walls' station range, and points
    more than `max_dist` from a wall.
  - **Map:** each wall is unrolled to station / elevation and split into `sheet_length` (40 m) windows. Points are
    triangulated, with triangles over `max_edge` dropped as gaps. The view is coloured with stepped TBC cut/fill
    bands (a TBC `.tcf` file or the built-in scheme), outlined, and labelled C/F where the labels fit.
  - **Sheets:** sheetwrap places the views on title-blocked sheets.
  - **Outputs:** `STEM distances.csv`, `STEM C-F MAP - views.pdf`, `STEM C-F MAP - sheet.json` (editable;
    rebuild with `python -m sheetwrap build`) and `STEM C-F MAP - TB.pdf`.
  - **Config:** keys are listed in `surfpatch/cfmap.py`.
  - **Sign:** distances.csv `dist` is + for rock inside the design (cut). The sheet shows TBC's C (cut) / F (fill).
- `seccheck` checks a design surface built from drawings against every cross-section drawn on the (CAD-plotted,
  vector) PDF sheets. Use it before calling a surface "verified" or reporting volumes from it.
  - **Reading a panel:** the panel is scaled from its own grid labels (offset row, elevation column) snapped to the
    grid lines; both axes must agree, and match `scale` (1:N) within 0.5 % if given. Only strokes of the configured
    colour/width are read (find them with `--styles`). They are chained outward from the lowest segment of the longest
    connected run; gaps up to `max_gap` are bridged and reported, unconnected bits reported as strays, duplicates dropped.
  - **Check:** the design is cut along the same section (station from the config, alignment from an .rxl) and every
    drawn point's perpendicular distance to it is measured, per side. Drawn line with no design under it (more than
    0.1 m horizontally from any design) is **uncovered**: the usual sign of a side or bench left out.
  - **PASS** only if every side of every section is within `tolerance` and nothing is uncovered. Otherwise the
    command prints FAIL and exits with code 2.
  - **Outputs:** `seccheck.json`, `sections_drawn.json` (the extracted lines: reuse them to build the surface),
    `section_NAME.png` per section (drawn line, design, optional ground and comparison surfaces) and `seccheck.pdf`.
  - **Config:** keys and an example are in the `surfpatch/seccheck.py` docstring.
- `stocheck` checks field shots against a design along an alignment: trench bottoms, bedding, subgrade, inverts,
  pre-pour checks along a corridor.
  - **Design elevation:** the `.rxl` vertical profile plus an offset (`"profile_offset": -0.720` for a trench bottom
    0.720 m below a top-of-concrete profile), or a design TIN (`"surface"`) plus an offset.
  - **Alignment:** an `.rxl`, or a LandXML `.xml` alignment (Civil 3D, TBC) with its design profile
    (`<ProfAlign>`; `"alignment_name"` / `"profile_name"` pick one when the file has several). Shots past the end of
    the profile are excluded as having no design. LandXML profiles need rxlkit with `read_profiles`.
  - **Each shot:** station and offset (+ right) by projection onto the alignment, dEl = surveyed - design, PASS/FAIL
    against a symmetric or one-sided tolerance (`{"plus": 0.0, "minus": 0.050}`).
  - **Filters:** field codes, ids, station range, `max_offset`, and `exclude_above` / `exclude_below` for shots on
    another surface (top of bank). Shots beyond either end of the alignment or off the design TIN are excluded with
    the reason, never dropped silently. Every excluded shot is listed on its own Excel sheet with the reason.
  - **PDF (11x17 landscape):** summary block, KPI strip (lowest, median, highest dEl, pass count), table by station
    (continues on extra pages, two columns each), plan view with overlap-free `id (dEl mm)` labels (rotated so the
    alignment runs left to right unless `"plan_rotate": "none"`), dEl-by-station chart with the tolerance band,
    marks (`"marks"`: pull boxes, bends), notes, and a review box with a digital-signature space (`"signature"`).
    Logo and footer as in `volreport` (from `site.toml` unless the config sets `logo` / `project`).
  - **Also writes** `<name>.xlsx` (checked + excluded shots, stations as numbers shown `0+000.00`) and
    `<name> Points.csv` (headerless PNEZD of the checked shots, original codes, for TBC).
  - **Config:** keys and an example are in the `surfpatch/stocheck.py` docstring.

![Station / offset / dEl check sheet](docs/stocheck_example.png)

*`surfpatch stocheck` — trench-bottom check against an `.rxl` profile minus 0.720 m: 24 shots, one 214 mm low.
Synthetic local-grid example.*
- `blastcheck` checks drill holes (a blast plan, or a surveyed pre-shear / blast layout) against an `.rxl` cut such as
  a channel, trench or road cut.
  - **Design:** from the `.rxl` alone: the cross-section at each station is the profile plus the templates; segments
    steeper than 1:1 are the wall, the flatter ones out to it are grade. No wall TINs needed.
  - **Holes:** collar from the CSV, then `depth` along the hole at `dip` (90 = vertical). Plan direction is the
    `azimuth` column, or square to the alignment leaning toward the centreline (away from it with a flag such as
    `INV`). Depth, dip and flags can come from a code like `5.40 89.5 INV`.
  - **Checks, per role** (`roles`: pre-shear, buffer, production ... picked by id wildcards, distance to the wall or
    dip): wall clearance square to the wall at the collar, at grade, at the toe or along the whole hole (+ inside the
    design, - outside), sub-drill below grade, and spacing along each wall line.
  - **Data flags** make a hole CHECK, not PASS/FAIL: a collar far from its neighbours' elevation (toe shot or bad rod
    height), a dip that can't be right (8.5 for 89.5), no depth, a duplicate id, off the corridor.
  - **PDF (11x17 landscape):** summary, KPI strip, plan (holes coloured by result, design wall toe and top), every
    hole drawn in its own cross-section over the design with the tolerance band, then the hole table, spacing
    tables, notes and the review box. **Also writes** `<name>.xlsx` (holes, spacing, data flags) and
    `<name> 3D holes.dxf` (collar-to-toe lines by side and result, collar / grade / toe points) for TBC.
  - **Config:** keys and an example are in the `surfpatch/blastcheck.py` docstring. Exits 2 if any hole fails.

![Drill hole check sheet](docs/blastcheck_example.png)

*`surfpatch blastcheck` — surveyed pre-shear layout in 1H:8V channel walls: vertical holes 300 mm inside at the collar
are 235-397 mm outside by grade. Synthetic local-grid example.*
- `rocksupport` turns the installer's dowel, rock bolt and drain as-built files for the walls of an `.rxl` cut into
  one checked master and wall elevation sheets.
  - **Master:** every as-built CSV read in order, codes cleaned (case, stray `\`, aliases for typos), each point
    given a kind (by code, or by the type letters in its name) and a station / offset; the wall side comes from the
    offset. A later shot within `duplicate_radius` of an earlier one of the same kind replaces it (re-shots).
  - **Checks:** bay names (a hole's column is more than `bay.tolerance` outside the 5 m bay its name gives; bays named
    by their start or end station per wall), the name's wall letter against the side it is on, one name used at two
    places, unrecognised codes, gaps in each bay's numbering, spacing along the row and up the wall (measured along
    the face) against the design grid, and exposed wall with no hole within half the grid diagonal (+ 0.2 m).
  - **Exposed wall:** the design wall from the templates, cut to what scan points show (`exposed.csv`), or down to an
    elevation, or by default half a grid below the lowest hole.
  - **Completion record** (optional CSV from the installer): matched by name; lists holes shot in the record's bays
    but not on it, and record rows with no as-built.
  - **Outputs:** 11x17 PDF (summary with per-wall / per-bay tables, flags and review box; one sheet per wall per
    `sheet_length`, seen from the centreline, with bays, design toe / top, shaded gaps, labels on leaders; record
    page), `<name>.xlsx` (master, by wall, by bay, to check, re-shots removed, record) and `<name> master.csv`
    (P,N,E,Z,code for TBC).
  - **Config:** keys and an example are in the `surfpatch/rocksupport.py` docstring.

![Rock support wall elevation sheet](docs/rocksupport_example.png)

*`surfpatch rocksupport` — west wall of a synthetic channel: dowels on 2 m x 2 m and drains on 3 m x 3 m in 5 m bays,
a 6 m stretch with no dowels shaded, a bent bar highlighted. Synthetic local-grid example.*
### Drafting: tie, drape, inverse, cogo

Commands an agent (or a person) calls to make and check linework the way CAD / TBC would, with a report that shows
the numbers. Everything is grid coordinates in metres, northing before easting; outputs import into TBC with their
names (DXF objects carry `TrimbleName`; LandXML PlanFeatures keep true lines and curves).

- `tie` runs a cut / fill slope from a design edge (toe, pad edge, ditch top) out to the ground and finds the
  catch line (daylight):

  ```
  python -m surfpatch tie --edge toe.dxf --ground existing.xml --side left --cut 2:1 --fill 1.5:1 --out DIR
  python -m surfpatch tie CONFIG.json --out DIR          (station-range slopes, benches, plan limit: see tie.py)
  ```

  - Cut where the ground is above the edge, fill where it is below; slopes as `2:1`, `0.5H:1V`, `50%`; optional
    benches (`--bench HEIGHT WIDTH`), slopes that change by edge chainage (`rules`), and a plan limit the slope must
    stay inside (where it can't, the step left is reported).
  - The slope is the true slope from every point of the edge (lowest surface rising at the slope in cut, highest
    falling in fill), so outside corners are rounded and inside corners meet cleanly instead of folding over.
  - **Outputs:** 11x17 PDF (plan with ground contours, catch line, cut / fill shading, station ticks; catch offset
    and slope height along the edge with a station table; sections square to the edge at true scale),
    `<name>.dxf` (edge, catch line split cut / fill, bench lines, slope mesh), `<name> slope.xml` (slope TIN),
    `<name> lines.xml`, `<name> stations.csv`.
  - **Volumes** are exact TIN-to-TIN (`isopach`) between the ground and the slope TIN, with a grid sum alongside
    as an independent check. Exit code 2 if any station has no tie.
- `drape` puts DXF / LandXML lines and points onto a TIN. By default a vertex is added at every TIN-edge crossing,
  so the line lies on the surface between vertices too; `--offset` shifts it (pipe under a surface, curb on top).
  Parts off the surface are split off and reported, never given a made-up elevation. Points that already have an
  elevation get a given-minus-surface check (mean, spread, RMS, per point CSV).
- `inverse` gives bearings (azimuth DMS and quadrant) and horizontal / slope distances, dZ, grade and zenith
  between points (`--path`, `--pairs`, `--radial`; `--closed` adds area and perimeter), station / offset on an
  alignment, and the line / curve table of DXF linework (radius, delta, arc and chord length, tangent bearings)
  read from the DXF's own bulges and arcs, so the numbers are exact.
- `cogo` runs a command file, one command per line, and writes named DXF, LandXML, a P,N,E,Z,D CSV (named points
  plus ends, PC / PT and curve centres), a log of every command and what it produced, and an 11x17 plan with a
  point table. It uses liftdraft's 2D toolkit (install it alongside).

  ```
  load surface EG existing.xml
  point CP1 1000 2000 100.000
  point A from CP1 brg 45-00-00 dist 14.1421 dz 0.5       # bearing / distance, elevation by dZ
  point B from A brg 90 dist 30 grade 2%
  point C from B angle 90 back A dist 20                 # angle right from a backsight
  line AB A B
  line BC B C
  fillet F1 AB BC 5                                       # trims AB and BC, adds the arc F1
  offset AB1 AB 2.5 left
  point X int AB1 BC                                      # intersection (lines extended)
  point S along BC 7.5 offset -1.2 surf EG                # chainage / offset, elevation from a surface
  pline PAD A B C closed
  area PAD
  ```

  Commands: `point` (coordinates, `from` bearing-distance or angle-right, `along`, `station` on an alignment, `int`,
  `brgbrg`, `distdist`, `brgdist`, `perp`, `mid`), `points` (`divide`, `every`), `line`, `pline`, `arc` (`3pt`,
  `center`), `curve after` (tangent curve), `offset`, `fillet`, `chamfer`, `trim`, `extend`, `join`, `copy`,
  `move`, `rotate`, `mirror`, `delete`, `elev` (constant, grade, surface), `load` (surface, alignment, points,
  lines), `layer`, `origin`, `inverse`, `area`. The full syntax is in the `surfpatch/cogo.py` docstring. An error
  names the line of the file and why (e.g. "the bearing line does not reach that distance").

![Slope tie plan sheet](docs/tie_example.png)

*`surfpatch tie` — an L-shaped pad on rolling ground: fill on the west and south, benched cut on the east where a
plan limit stops the slope two stations short. Synthetic local-grid example.*

- `volreport` builds 3-page TIN-to-TIN volume report PDFs from a JSON job file (depression reports or
  surface-to-surface reports along a RoadXML `.rxl` corridor):
  - **Page 1:** summary (stations, placement survey dates, bottom/top descriptions with `YY-DDD` converted to readable
    dates, exact isopach fill/cut/area/max fill depth, optional slope-length deduction, `NET FILL`, field data table,
    and an alignment locator map over an optional orthophoto).
  - **Page 2:** plan view of fill depth over the orthophoto with TIN edges, red boundary, station ticks, section line
    A-A, scale bar, north arrow, and colorbar.
  - **Page 3:** true-scale cross-section A-A at the top-surface shot line nearest mid-report (preferring lines with
    cut <= 5% of fill), showing this report's fill (and any cut), earlier placements down to a configurable base line,
    and optional design template shapes (`box`, `circles`).
  - **Header/footer:** optional vector logo (SVG/PDF, `${ENV}` expanded and skipped quietly if missing) top right,
    plus output path, timestamp, user, project name, and `Page i of N` on every page. If the target PDF is open in a
    viewer, writes `<name> Volume Report (NEW).pdf` beside it.

### `volreport` job-file schema

Relative paths resolve against the JSON file's directory. `page_size` is `"letter"` (8.5x11 portrait, default) or
`"11x17"` (17x11 landscape; the summary page puts the locator map beside the text). Example (synthetic local coordinates):

```json
{
  "alignment": "trench.rxl",
  "year": 2026,
  "out_dir": "reports",
  "project": "0000 - UTILITY TRENCH",
  "title": "Volume Report",
  "subtitle": "Utility Trench - Section 1",
  "crs_note": "LOCAL GRID",
  "logo": "${COMPANY_LOGO}",
  "base_label": "trench bottom",
  "page_size": "letter",
  "ortho": {
    "image": "ortho.jpg",
    "cache": "ortho_crop.jpg",
    "date": "Oct 30 2026",
    "downsample": 2
  },
  "footer_note": "Stations on alignment {alignment}.  Volumes TIN to TIN (isopach).  Orthophoto {ortho_date}.",
  "field": {
    "glob": "field/*/CREW/{yy}-{doy:03d}-*{filter}*.csv",
    "filename_date": "(?P<yy>\\d\\d)-(?P<doy>\\d{3})-",
    "exclude": ["ORIG", "UTIL", "ASBUILT"],
    "filter": "TRENCH",
    "max_offset": 5.0
  },
  "design": [
    {"from": 0, "to": 50, "shape": "circles", "d": 0.1143, "x": [-0.2, 0.0, 0.2], "z": [0.14285, -0.05715], "label": "ducts (design)"},
    {"from": 50, "shape": "box", "w": 0.77, "h": 0.57, "top": 0.0, "label": "concrete encasement (design)"},
    {"from": 50, "shape": "circles", "d": 0.1143, "x": [-0.2, 0.0, 0.2], "z": [-0.185, -0.385], "label": "ducts (design)"}
  ],
  "reports": [
    {
      "name": "26-299 TRENCH LIFT1",
      "kind": "depression",
      "bottom_csv": "26-299 TRENCH LIFT1.csv",
      "boundary_dxf": "26-299 TRENCH LIFT1 BOUNDARY.dxf",
      "top_csv": "26-299 TRENCH LIFT1 TOP.csv",
      "bottom_desc": "Trench bottom",
      "top_desc": "26-299 FILL LIFT1",
      "sources": {"bottom": [[290, "BOT"]], "top": [[299, "LIFT1"]]},
      "base": "self",
      "deduction": {
        "label": "DUCT VOL",
        "area_m2": 0.01026,
        "count": 6,
        "stations": [10.0, 30.0]
      }
    },
    {
      "name": "26-301 LIFT2",
      "kind": "surf2surf",
      "bottom_specs": [[299, "LIFT1"]],
      "top_specs": [[301, "LIFT2"]],
      "stations": [10.0, 30.0],
      "bottom_desc": "26-299 FILL LIFT1",
      "top_desc": "26-301 FILL LIFT2",
      "sources": {"bottom": [[299, "LIFT1"]], "top": [[301, "LIFT2"]]},
      "base": [{"report": "26-299 TRENCH LIFT1"}]
    }
  ]
}
```

- `kind = "depression"`: constrained TIN of `bottom_csv` with rings from `boundary_dxf` vs `top_csv` + rim ring (or lid of the rim ring alone when `top_csv` is omitted).
- `kind = "surf2surf"`: plain Delaunay TINs from `bottom_specs`/`top_specs` (or `bottom_csv`/`top_csv` or `bottom_xml`/`top_xml`), clipped to `boundary_dxf` or the overlap of both convex hulls inside `stations`.
- `base`: `"self"`, or a preference-ordered list of `{"report": name}`, `{"depression": stem}`, `{"field": [day, code]}`, or `{"xml": path}`.
- **Fill history** (optional): with `fill_history = "FOLDER"` in `site.toml` (or in the job file; `null` turns it off), each
  issued fill report saves its bottom, top and boundary there, and each new one is first compared with the lifts placed
  before it. More than 0.3 m³ counted twice, or left out between it and the lift below, stops the run before any PDF. If that
  is right on site, give the reason in the report entry: `"accept": {"double": "...", "gap": "..."}`. Cut, shots that stand
  out and spots far from a shot are only listed. `--check` compares without writing; runs with `--out` don't save.
  `"concrete": true` marks a lift that is concrete, `"placed": "26-322"` its day if the name doesn't start with it.
  `python -m surfpatch fillhistory list|add REVIEW3D.json|remove NAME` looks after the folder.
- `section_station` (optional): a station, or a list of stations, e.g. `[13.0, 28.0]`. Each one gets its own
  section page (A-A, B-B, ...) and its own line on the plan. By default there is one section, at the top-surface
  shot line nearest mid-report that is nearly all fill. Set it when that lands on the edge of a structure, or to
  show both sides of one.
- `deduction`: `count * area_m2 * slope_length` over `stations` along the corridor profile; optional `"format"` string customises the stamp text (`{label}`, `{count}`, `{area_m2}`, `{slope}`, `{volume}`).
- `mode` (report or job, default `"fill"`): `"cut"` makes an excavation report. The bottom is the excavated
  surface (e.g. the trench topo) and the top is the original ground. The volume is the cut from original ground
  to the excavated surface: `NET CUT`, cut depth plan (shots of the excavated surface), excavation shading in the
  sections, "Excavation surveyed" date from the bottom's `sources`. Sections draw no base line unless `base` names
  one. A `deduction` comes off the cut.
- `footprint_dxf` (report or job, optional) + `footprint_label`: closed polylines of the design element the volume
  is for (vault, footing, duct bank). Page 1 states the volume inside the footprint and outside it, and the plan
  draws it. Works in both modes. Result keys `inside_footprint`, `inside_footprint_area`, `outside_footprint`.

Excavation example (one report entry):

```json
{
  "name": "26-334 TRENCH EXCAVATION",
  "kind": "surf2surf",
  "mode": "cut",
  "bottom_xml": "trench bottom 26-334.xml",
  "top_xml": "original ground.xml",
  "boundary_dxf": "trench outline.dxf",
  "bottom_desc": "26-334 trench topo",
  "top_desc": "Original ground (drone)",
  "footprint_dxf": "vault footprint.dxf",
  "footprint_label": "vault + duct bank",
  "section_station": [13.0, 18.0]
}
```

Checked on real data: `cut` on a 14,000-point original-ground surface, using three CSVs of wrongly included
post-excavation shots, reproduced a hand-built repair exactly. It had the same points and faces and zero volume
difference, and spikes in the bad area went from 98 to 0. `drone` was checked against a hand-built patch of a
1,600 m2 excavation composite. With 8 of the original 11 weekly flights it matched exactly on 75% of the shared
area. The rest differs where the 3 missing flights had supplied the lower ground.

`isopach` overlays the two triangulations in plan (each triangle of one surface cut by the triangles of the
other and by the boundary), so on every piece both surfaces are flat planes and the volume is exact. Pieces are
also split at the cut/fill zero line and wherever either surface crosses an elevation-range limit. Checked
against two TBC Earthwork Volume Reports with the exact input surfaces (49,000 and 65,000 m3 cut): totals within
0.01 %, fill, max depths and z range identical, all but two elevation ranges within 0.1 m3. It
handles about 1 M triangles in 20-30 s. `diff` (grid sampling) is faster and, at 0.1 m cells, was within 0.005 %
of `isopach` on that job; its error is at the surface and boundary edges.

## Library

```python
from rxlkit.landxml import read_surface, write_surfaces, Surface
from surfpatch import mesh, compare, io

s = read_surface("og.xml")                                    # points (north, east, z), faces 0-based
P, F, info = mesh.remove_vertices(s.points, s.faces, ids)     # or insert_points(P, F, pts) / retriangulate(...)
r = compare.diff((P, F), (s.points, s.faces), step=0.25, polygon=io.read_boundary("area.dxf"))
r = isopach.isopach((og.points, og.faces), (ab.points, ab.faces), polygon, interval=4, origin=1)
#   r.cut, r.fill, r.area_cut, r.area_fill, r.area_compared, r.max_cut, r.max_fill, r.bins = [(z1, z2, cut, fill)]
z = compare.Sampler(P, F)(east_array, north_array)            # NaN off the surface
v, dz = compare.spikes(P, F)
x, y, z, cls = io.clip_las("flight.laz", (emin, nmin, emax, nmax))   # None if online-only / outside
from surfpatch import drone
r = drone.drone_patch(P, F, [(x1, y1, z1), (x2, y2, z2), ...], mask_polygon=None, check=None)
r.points, r.faces, r.stats                                      # patch TIN + area / volume / flights used
```

`mesh.PatchError` is raised instead of returning a bad TIN.

```python
from surfpatch import cc, cfmap, tinbuild, fielddata, volreport, maputil, pipes, pdfmarkup, lazcheck
d = cc.c2m(points_enz, V_enz, F)                        # signed cloud-to-mesh via CloudCompare -SILENT (+ = normal side)
r = cfmap.run("site_cfmap.json", ["scan.csv"], "out")   # same as the cfmap command; returns paths + stats
bot, lid = tinbuild.depression(P_bot, [rim, bring], rim)
P, F = tinbuild.tin_max_edge(shots.points, max_edge=5.0)                # weld + max-edge + CCW clean_tin
ring = tinbuild.keyhole_ring(fp_lift.difference(pad_poly))              # single closed ring around interior hole(s)
Pc, Fc = tinbuild.composite_tin((Pi, Fi), (Po, Fo), gap=0.005)          # plane-preserving inner-over-outer TIN
bands = tinbuild.stack_lifts(z_base, [z_lift1, z_lift2])                # monotonic stacked lift bands for sections
jxl_shots = io.read_jxl("field.jxl")                                    # Trimble Access JobXML -> Shots (N, E, Z)
rtk_pts = io.decode_job_rtk("backup.job", r"PT-\d{3}", (45, 46), (-120, -119), dst_crs="EPSG:32611")
res = volreport.run("job.json", out_dir="out")          # 3-page volume report PDFs; returns per-report metrics
maputil.north_arrow(ax); maputil.coord_grid(ax); maputil.scale_bar(ax)
pipes.pipes_to_dxf("pipes.dxf", [pipes.Pipe("PF1", cl_nez, 0.103)], blockouts=[blk])  # + 3D vault knockout faces
p = pipes.Pipe.from_segments("PF1", line_curve_segs, 0.103)             # true arcs: rails written as <Curve>
pipes.pipes_to_landxml("pipes.xml", [p], blockouts=[blk]); pipes.min_pipe_clearance([p, q])
msg = io.read_msg("field_note.msg", extract_dir="out")                  # pure-Python Outlook .msg reader
pdfmarkup.overlay_boundaries("plan.pdf", "marked.pdf", pages_georef, layers)  # + "legend_rect" per page
chk = lazcheck.check_laz_bias("flight.laz", "control.csv", classes=(2,))
pair = lazcheck.check_laz_pair("nov.laz", "oct.laz", cell=1.0)
```

`cc` finds CloudCompare from `$CLOUDCOMPARE_EXE` or `C:\Projects\cloudcompare\CloudCompare_*_bin_x64`. It shifts
UTM coordinates to a local origin, runs CloudCompare inside the work folder (its `-SAVE_CLOUDS FILE` splits on
spaces), and checks that the results come back in input order. Tests that need CloudCompare skip without it.

## Install / test

Inside `C:\Projects` it's already installed (editable) in the shared venv. Run
`C:\Projects\.venv\Scripts\python.exe -m pytest` in this folder; the tests use synthetic surfaces and need no site
data. Standalone: `uv sync` here (needs `../rxlkit`).

## Not yet

Tracing via file-finder's footprints index (finding the candidate CSVs automatically); `trace` takes the CSVs
to check as arguments.

## License

GNU AGPL-3.0 (matching PyMuPDF). See [LICENSE](LICENSE).
