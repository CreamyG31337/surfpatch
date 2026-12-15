# surfpatch

Tool repo: check and repair LandXML TIN surfaces built from survey data. v0.1 (2026-11-11) has these CLI
commands: `info`, `spikes`, `sparse`, `trace`, `cut`, `insert`, `diff`, `drone`, `todxf`, `rebuild-source`,
`cfmap` (added 2026-11-13), `isopach` (added 2026-11-17), `volreport` (added 2026-11-19), `mtx-to-xyz`
(added 2026-11-20).
See README.md.

- `surfpatch/mesh.py`: local re-triangulation core (`retriangulate`, `remove_vertices`, `insert_points`,
  `locate`, `grow`). Every edit to a TIN goes through `retriangulate`, which constrains the region outline,
  filters by centroid-in-region, checks area, orients faces, and refuses (PatchError) if TIN quality gets worse.
- `surfpatch/compare.py`: `Sampler`, `diff`, `spikes`, `sparse_regions`, `inside`.
- `surfpatch/isopach.py` (2026-11-17): `isopach` = exact TIN-to-TIN cut/fill like TBC's Earthwork Volume Report
  (plan overlay of both TINs via STRtree candidates + half-plane `clip`; boundary via shapely intersection +
  constrained Delaunay only for pieces whose parents both cross it). Bins = overlap of [lower, upper] with each
  elevation range, integrated exactly as max(plane - c, 0) terms. CLI `isopach`. `join_segments` for the zero line.
- `surfpatch/io.py`: `read_shots` (CSV), `read_boundary`/`read_polygons`/`read_polylines_3d` (ezdxf), `write_dxf_mesh`,
  `read_source_only` (2026-11-20: Steiner points at crossing breaklines, clipped to the export's <Boundary>;
  max_edge only without one), `read_mtx` / `read_xyz` / `write_xyz` (grid bathymetry), `clip_las`,
  `is_online_only`, `ortho_crop` (PIL draft-mode crop + world file + cache).
- `surfpatch/tinbuild.py` (2026-11-19): `tin_from_points` (constrained Delaunay with breaklines and optional boundary),
  `tin_from_grid` (2026-11-20: Delaunay of a grid, long edges dropped; keep its centring exactly as is, grid
  diagonals depend on the last bits),
  `depression` (TBC depression method: constrained bottom TIN + rim lid or top+rim TIN), `station_band`,
  `overlap_boundary` (surface-to-surface hull intersection clipped to a corridor band).
- `surfpatch/fielddata.py` (2026-11-19): `FieldData` (config-driven glob/date/code lookup for survey CSVs),
  `doy_date`, `parse_day`, `nice_date`, `readable` (rewrites `YY-DDD` tokens in descriptions to month/day),
  `date_from_filename`.
- `surfpatch/volreport.py` (2026-11-19): config-driven 3-page TIN-to-TIN volume report PDFs (summary + locator,
  fill-depth plan over orthophoto, true-scale cross-section A-A with design template, base line, earlier placements,
  slope-length deductions, vector logo + footer). CLI `volreport`. 2026-12-10: `mode` "cut" (excavation report:
  bottom = excavated surface, top = original ground, isopach run top -> bottom so `cut` is the excavation; wording
  in `MODES`) and `footprint_dxf` (volume inside / outside a design footprint, `volume_inside`, both modes).
- `surfpatch/drone.py`: `drone_patch` (confirmed-lowest ground from repeat flights), `cell_stats`,
  `confirmed_lowest`, `grid_tin`, `region_outline`. Uses generic `mask_polygon`/`--boundary` and `check`/`--check`.
- `surfpatch/cc.py`: CloudCompare command-line wrapper (`find_exe`, `run`, `c2m`). Arrays are (east, north, z).
- `surfpatch/cfmap.py`: cut/fill map sheets of wall scans vs an .rxl corridor. Config `gap_split` (2026-12-05:
  `plan_windows` splits sheets on scan gaps, equal sheets on minor_sta) and `history` (cfchange cover in front;
  CLI `--no-changes` skips it). `load_config` reads utf-8-sig.
  Design wall faces are wound up (CCW in plan), not "toward the CL", which got corner cross faces wrong.
- `surfpatch/cfchange.py` (2026-12-05): "changes since the last scan" cover page for a cfmap sheet. `find_previous`
  (earlier scans by YYMMDD file-name date, then mtime), `compare` (newest earlier scan at each spot on a 0.25 m
  station/EL grid, both by design section; change = earlier - new distance, + = rock removed; classes removed > 0.10,
  removed / no change / further out / new area, split at the no-change band), `estimate_noise` (band measured from
  the outward side, which only noise makes: 2 x 1.4826 x median, floor 0.05 m), `headline`, `summary_lines`,
  `cover_page` (11x17), `prepend`. Which folders to search is the caller's config (`history`).
- `surfpatch/cflatest.py` (2026-12-05): latest-scan composite (all `history` scans stacked newest first, newest wins
  per spot; merged CSV, scan-use, scan-date map, audit CSV, cover / scan index). Config `latest` (name, title,
  drawing_no, cover_title, edge_pad, audit_surface). CLI `cflatest`. Fixed 40 m sheets (no gap_split) so page
  numbers stay put between issues.
- `surfpatch/labels.py` (2026-11-16): `place_labels`, overlap-free point labels in one greedy pass (8 positions
  beside the point, then rings on leaders, else dropped; priority = input order). EXPERIMENTAL: cfmap uses it only with config `"label_place": true`; the default is the
  original fixed-offset labels (user preferred their regular look on evenly spaced scans).
- `surfpatch/maputil.py` (2026-11-27): `north_arrow`, `coord_grid`, `scale_bar` plan-view furniture (volreport uses them).
  `north_arrow` is the standard arrow for every plan view (`rotation_deg` for rotated plans). Since 2026-12-09 it is
  semi-transparent by default (`alpha=0.75` arrow, `background_alpha=0.35` disc); pass `alpha=1.0` for solid.
- `surfpatch/pipes.py` (2026-11-27): `Pipe` (+ `from_segments` for analytical line/curve runs), `sweep_pipe` (miter rings
  stretched 1/cos(half bend) at vertices), `offset_segments` (concentric rail arcs), `min_pipe_clearance` (exact
  segment-segment, KD pruned), `pipes_to_dxf` (R12, polyface split under 32767), `pipes_to_landxml`.
- `surfpatch/pdfmarkup.py` (2026-11-27): `fit_affine` (residuals + redundancy/scale/skew), footprints (vectorised
  coverage union), `draw_layer_on_page`, `draw_legend`, `overlay_boundaries` (OCG layers; `xy_space` for rotated sheets).
- `surfpatch/lazcheck.py` (2026-11-27): `check_laz_bias` (robust local plane per control point, LAS class filter,
  collinear-control tilt) and `check_laz_pair` (flight vs flight lowest-per-cell). CLI `lazcheck`.
- `surfpatch/stocheck.py` (2026-12-09): station / offset / dEl check of field shots against an .rxl or LandXML .xml
  alignment (profile + offset, or a design TIN + offset; `load_centreline`). `compute` (projection, filters with reasons, beyond-end detection by the
  along-track residual), `summary`, `write_pdf` (11x17: table + rotated plan with `labels.place_labels`, centreline
  as label obstacles, + dEl chart; extra pages for long tables), `write_excel`, `write_points_csv`, `run`. CLI
  `stocheck` (exit 2 if any shot fails). Generalised from a trench-bottom grade report job script.
- `surfpatch/blastcheck.py` (2026-12-09): drill holes (blast plan / pre-shear layout) vs an .rxl cut. Design section
  from the .rxl only (`section`: floor up to the first segment steeper than 1:1, walls = steep segments; `grade_at`,
  `wall_clearance` square to the wall, + inside, lowest/highest wall segment extended). `read_holes` (columns +
  code tokens: numbers fill code_fields, words are flags), roles (ids / wall_band / dip_below selectors), `compute`
  (holes traced every 0.1 m, each point in its own section), data flags -> CHECK, spacing per role per side.
  `write_pdf` (11x17: plan + per-hole section view + tables), `write_excel`, `write_dxf`, `run`. CLI `blastcheck`
  (exit 2 on any FAIL). Generalised from the blast / pre-shear plan-check job scripts.
- `surfpatch/rocksupport.py` (2026-12-09): dowel / rock bolt / drain as-builts on the walls of an .rxl cut. `read_points`,
  `clean_code` (aliases), `parse_name` (`name_pattern` regex: letter, bay, type, num, suf), `name_key`, `compute`
  (kinds by code then name type, side from offset, later re-shot within `duplicate_radius` replaces earlier, name
  clashes, wall letter vs side, bay check by column mean station, spacing along row / up column along the face),
  `wall_band` (toe / top / face factor from `blastcheck.section`), `coverage` (0.25 m station/El grid of exposed
  design wall, cells farther than grid diagonal / 2 + allow from every hole), `compare_record`, `write_pdf` (summary +
  one sheet per wall window, right wall drawn with stations decreasing = seen from the CL; shading clipped to the
  design wall), `write_excel`, `write_master_csv`, `run`. CLI `rocksupport`. Generalised from the dowel / drain
  as-built job scripts.
- `surfpatch/linework.py` (2026-12-09): `Line` (name, (k, 3) n/e/z, layer, closed), `read_lines` (DXF via ezdxf.path
  flattening, so bulges / arcs / splines / OCS work; LandXML PlanFeatures; CSV), `read_points_dxf`, `read_ground`
  (LandXML TIN or DXF polyface / 3DFACE), `write_lines_dxf` (TrimbleName XDATA on every object), `write_lines_landxml`,
  `write_pnezd`, bearings (`parse_bearing` azimuth or quadrant, `parse_angle` DMS, `fmt_az`, `fmt_quadrant`).
- `surfpatch/tie.py` (2026-12-09): slope from a design edge to the ground. Envelope on a grid: per segment the closed-form
  foot of the cone (`_foot`, k = grade x H), cut = min, fill = max, final = ground clipped between them, kept only in
  the component connected to the edge (first catch). Side mask by nearest segment / bisector at vertices (open) or
  polygon (closed); square ends masked. Catch line = contour of phi at 0 (contourpy, masked cells end lines), runs
  split cut / fill, ends carried onto square end lines. `ray` per station (uses nearest-filled arrays, masks checked
  per cell), `slope_tin` (thinned grid + edge / catch / bench / end lines, triangle "pc"), `exact_volumes`
  (isopach vs ground; grid sum kept as the check). `Profile` (benches), `parse_slope`. CLI `tie` (exit 2 on no tie).
- `surfpatch/drape.py` (2026-12-09): `Draper` (TIN edge crossings by bbox filter + vectorised segment intersection),
  lines split where they leave the surface, points with a given-minus-surface check. CLI `drape`.
- `surfpatch/inverse.py` (2026-12-09): `inverse`, `legs` (path / pairs / radial / closed + area), `read_geometry`
  (DXF elements with exact bulge arcs), `element_rows` (curve data). CLI `inverse` (prints without `--out`).
- `surfpatch/cogo.py` (2026-12-09): command-file interpreter over liftdraft.cad (local mm frame, origin rounded to
  1000 m; elevations tracked per node and interpolated by chainage). Commands in the module docstring. Outputs DXF
  (LINE / LWPOLYLINE with bulges / 3D POLYLINE when z varies on a curve), LandXML with analytical segments, key-point
  CSV, log, PDF with `labels.place_labels`. `CogoError` names the script line. CLI `cogo`.
- `surfpatch/multilift.py` (2026-12-12; 2026-12-15 events, design, long list): config-driven stacked multi-lift
  report (summary + schedule CSV, cumulative plan, sections). Each lift is drawn and counted only inside its
  measured area (`boundary`, or bottom/top overlap); footprint total = union of those areas. `"count": false` =
  event (concrete pour) listed but out of totals, hatched. A lift's explicit `bottom` below the running top trims
  earlier lifts (`tinbuild.stack_lifts(z_bottoms=)`: trench dug, then poured). `design` boxes (exact section /
  footprint intersection) and `longitudinal` as a list. `base` / `bottom` / `surface` may be a list of LandXML
  paths in priority order, merged with `tinbuild.composite_tin` (use this, not the old job-folder `tinmerge`).
  Checked 2026-12-15 against a real 11-lift job script: every lift's fill/cut/area equal to 0.0002 m3.
- `compare.Sampler` falls back to an STRtree + barycentric lookup when matplotlib rejects the mesh
  ("Triangulation is invalid": overlapping slivers in composites), so sampling never fails on a usable TIN.
- `tests/test_drafting.py`: tie (straight cut and fill vs hand answers, benches, closed L-pad with limit), drape,
  inverse, cogo (skips without liftdraft).
- `tests/test_surfpatch.py`, `tests/test_drone.py`, `tests/test_cfmap.py`, `tests/test_isopach.py`,
  `tests/test_tinbuild.py`, `tests/test_fielddata.py`, `tests/test_volreport.py`: synthetic data only.
  The CloudCompare tests skip when it isn't installed.

Keep site specifics (paths, codes, surface names) out of this repo; put them in job configs or a parent `site.toml`.

## Conventions

- Run with the shared venv: `C:\Projects\.venv\Scripts\python.exe -m surfpatch ...` and `-m pytest`. Not the
  `surfpatch.exe` shim, which Defender ASR blocks.
- Surfaces are `rxlkit.landxml.Surface`: points (north, east, z), matching LandXML `<P>` order. Plan-only
  arrays are (east, north) and named `en`/`xy`. Polygons from DXF are (east, north).
- Every TIN written must pass `rxlkit.tin.quality_ok` (or be no worse than the input), plus the area check.
- Check OneDrive online-only (`io.is_online_only`) before opening big files on S:.
- Code defaults generic; project specifics in config or on the command line.
