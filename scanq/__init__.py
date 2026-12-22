"""scanq: scan-quality assessment for mobile LiDAR scans.

    io.py      sweeps from the bag, each point with its own pose (motion-corrected)
    build.py   one pass over a scan: octree and patch store
    store.py   PatchStore: incremental, mergeable per-patch statistics
    session.py the built scan on disk, so that later runs reuse it
    sensor.py  sensor specification, and the range from which a scan is dense enough
    quality.py achieved point spacing per surface patch, against a requirement
    grid.py    dense occupancy labels from the octree, floor map, line of sight
    glass.py   window lines: where the building ends and its mirror image begins
    shell.py   building or furniture, and the building surface hidden behind furniture
    plan.py    standpoints that would fix each deficient patch -> ranked actions
    assess.py  all of the above in order: assess() is the check
    report.py  JSON and the phone page (page.html)

See DESIGN.md for the mechanism.
"""
