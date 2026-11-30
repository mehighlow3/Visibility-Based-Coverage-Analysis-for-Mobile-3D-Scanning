"""scanq: scan-quality assessment for mobile LiDAR scans.

    io.py      sweeps from the bag, each point with its own pose (motion-corrected)
    store.py   PatchStore: incremental, mergeable per-patch statistics
    quality.py achieved point spacing per surface patch, against a requirement
    grid.py    dense occupancy labels from the octree, floor map, line of sight
    plan.py    standpoints that would fix each deficient patch -> ranked actions
    report.py  JSON and the phone page

See DESIGN.md for the mechanism.
"""
