"""surfpatch: check and repair LandXML TIN surfaces built from survey data.

    from surfpatch import mesh, compare, io, tinbuild, fielddata, volreport, maputil, pipes, pdfmarkup, lazcheck, stocheck,
        blastcheck, rocksupport, linework, tie, drape, inverse, cogo
    mesh.remove_vertices / insert_points / retriangulate   local re-triangulation, kept faces untouched
    compare.Sampler / diff / spikes / sparse_regions        checks and volumes
    io.read_shots / read_jxl / decode_job_rtk / read_boundary / write_dxf_mesh / read_source_only / clip_las / ortho_crop
    tinbuild.tin_from_points / depression / overlap_boundary / clean_tin / keyhole_ring / composite_tin / stack_lifts
    volreport.run                                           3-page TIN-to-TIN volume report PDFs
    multilift.run                                           11x17 multi-lift stacked volume report PDF + CSV
    maputil.north_arrow / coord_grid / scale_bar            plan-view survey map furniture
    pipes.sweep_pipe / pipes_to_dxf / pipes_to_landxml      3D pipe/conduit meshes, rails, clearance checks
    trench.check_pipe_cover_grade / compute_trench_takeoff  utility cover/grade QA & depth-zone trench takeoff
    siteprep.run_siteprep                                   CAD site-prep: explode, relayer, clip, elevate, drape & QA
    fieldqa.run_fieldqa                                     TS setup/backsight/MTA, duplicate & .fxl feature-code QA
    audit_tbc.run_audit_tbc                                 auto-detect & audit 10 TBC HTML/PDF report types
    conformance.run_conformance                             general point & 3D string as-built conformance report
    pdfmarkup.fit_affine / overlay_boundaries               georeferenced Bluebeam/Acrobat layered PDF markups
    lazcheck.check_laz_bias                                 streaming LAZ vs control vertical bias & tilt check
    stocheck.run                                            station / offset / dEl check of shots vs an .rxl design
    blastcheck.run                                          drill holes vs an .rxl cut: wall clearance, sub-drill, spacing
    rocksupport.run                                         dowel / drain as-builts on the walls: master, bays, coverage
    linework.read_lines / write_lines_dxf / read_ground     3D linework and surfaces in and out, TBC names kept
    tie.run                                                 slope from a design edge to the ground (daylight)
    drape.Draper / run                                      lines / points onto a TIN, exactly
    inverse.inverse / run                                   bearings, distances, areas, DXF line / curve tables
    cogo.Cogo / run                                         COGO / drafting command files (uses liftdraft.cad)

Surfaces are rxlkit.landxml.Surface (points north, east, z).
"""
__version__ = "0.1.0"
