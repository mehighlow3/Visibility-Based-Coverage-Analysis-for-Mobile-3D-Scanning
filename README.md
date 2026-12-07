# Scan check for mobile LiDAR scans

From a mobile LiDAR scan and its trajectory, `scanq` measures which building surfaces meet a point-spacing requirement and lists the places to stand to fix the ones that fail. It writes `quality.json` for a program and one self-contained page, `scan_check.html`, that works offline on a phone, tablet or PC.

**The requirement.** A 20 cm surface patch passes only if every one of its sixteen 5 cm cells holds a point (`s = 5 cm`, no empty cell allowed). The cells are projected onto the nearest world-axis plane, so every point of a passing patch lies within √2·s = 7.1 cm of a sample on axis-aligned walls and floors; on a surface at angle θ to that plane the bound is √2·s / cos θ (7.5 cm at 20°, 10 cm at 45°). The bound is in the plane: how far samples lie off it (the plane fit allows a scatter up to σ = 4 cm) comes on top. The rule is strict: what passes is right, but much of what fails is fine, so the percentage is a lower bound (see Validation).

## Results (s = 5 cm, building surface only)

| Scan | Page | Result |
|---|---|---|
| Institute floor, 24 min walk | [`out/institutGesamt/scanq/scan_check.html`](out/institutGesamt/scanq/scan_check.html) | **87.0 %** of 3,076 m² passes. 12 priority places are expected to add 115 m² (44 m² of that is a hallway behind a glass door, outside the institute), plus 3 openings not walked into |
| Virtual office, 3 passes | [`out/virtual_office/virtual_office_eval.html`](out/virtual_office/virtual_office_eval.html) | True coverage **73.8 % → 90.3 % → 96.3 %** of 706.7 m², following the list |

GitHub shows HTML files as source code. To view a page, download it ("Download raw file") and open it in Chrome, Edge, Firefox or Safari. Nothing is loaded from the internet.

## What the page shows

- **Where to go:** the places to stand, ranked by expected gain per walking distance (with a fixed cost per stop); priority places first, minor ones folded away. Tapping a place shows the failing surface it would fix. Places can be marked as rescanned or dismissed (for example a hallway outside the scope); the projected percentage follows.
- **Surface quality:** the share that passes per surface class (walls, floor, ceiling, tilted, edges), with switches for what is counted and shown, and the wall and floor hidden behind furniture, shown as "presumed wall" and "presumed floor" and not counted.
- **Scanning tips** derived from where and why surfaces failed.

## How it works

1. **Patch store** (`scanq/store.py`). Each point updates a 20 cm patch: running moments, three 8×8 bit masks of which cells hold points, and the closest viewing range per direction. No points are kept, so two sessions merge exactly.
2. **Quality** (`scanq/quality.py`). Each patch fits a plane, drops cells a laser ray passed through (the surface ends there), and checks that every remaining 5 cm cell holds a point.
3. **Viewing range** (`scanq/sensor.py`). The ring spacing of the 16-ring sensor gives 1.08 m at 5 cm for a still sensor. The tilted scanner carried at walking pace fills in between its rings: a factor of 3.2, measured on the institute scan, gives **R = 3.44 m**. If the scan's own data shows a shorter range, the tool uses that and says so. The factor was measured at 5 cm only, so for another spacing the page warns that R is extrapolated. The minimum range is 0.5 m.
4. **Building or furniture** (`scanq/shell.py`). Rules on the surface normal, the height above the floor and the neighbouring patches. Furniture and clutter are left out by default (`--things` counts them).
5. **Where one can stand** (`scanq/grid.py`). Obstacles count from 0.3 m to 2.0 m above the floor, so chairs and low tables block, and the free floor is shrunk by half the body width (0.5 m body). Places and paths stay on what is left. Surface seen only through a window, with no floor in front of it, is outside and not counted.
6. **Places** (`scanq/plan.py`). For every free floor cell, the failing patches it views within 0.5 m to R, under 60°, with a free line of sight. A place is credited only with surface it sees within range for the first time, or from at least a quarter closer than before; 95 % of that area for flat surface and 80 % for edges is counted as fixed (rates measured on the institute scan). A second look from the same distance is not planned: such surface is reported as "seen before, no closer spot". Places are chosen greedily by gain / (walk + 5 m).

## Validation

**Virtual office** (`experiments/sim_scan.py`, `experiments/export_sim_3d.py`). A furnished 18 × 12 m office wing, scanned by a simulated version of the same sensor (16 rings, the tilt measured on the institute walk, 5 mm noise), so the true distance from every surface point to the nearest sample is known.

- **Following the list:** after the first walk 73.8 % of the building surface is truly within 5 cm of a point. After the 8 priority places (98 s) it is 90.3 %, and after the 3 stops that remain on the next list (33 s) 96.3 %.
- **Expected gain:** an upper estimate. For the 8 priority places, 87.8 m² was expected and 67.7 m² was fixed.
- **Per patch:** a pass is almost never wrong (0.02–0.07 % of the passed area misses 7.1 cm). A fail often is: 80–89 % of the failed area truly meets 7.1 cm, so the percentage is a lower bound, 20 points under the truth after one walk and about 4 once the space is well covered.
- **Collisions:** no place or path enters furniture or walls (9 of 9). With the earlier rules (obstacles from 0.6 m, floor not shrunk), 3 of 11 places and 5 of 11 paths did.
- **Presumed wall:** 7.7 m² estimated, 11.0 m² true.

**Institute scan, branch deletion** (`experiments/val_branches.py`). Ten stretches of the real walk were deleted one at a time and the scan reassessed. A place on the deleted path is ranked first in 5 of 10 cases and among the first three in 9.

**Regression tests:** `experiments/test_store.py` (synthetic planes and merging) and `experiments/test_edge_cases.py` (9 synthetic scenes: windows on the ground floor, low and tall ceilings, a rotated building, a level robot sensor, a split level, a custom spacing, a narrow hallway).

## Limits

- The gain weights and the range factor were measured on one building at 5 cm; a rescan that follows the list and a second building are the next tests.
- Building versus furniture was checked by eye and in the virtual office, not against a labelled real scan.
- The virtual office is a best case: a perfect trajectory, no glass, mirrors or people, and a walk about 4× faster than the real one.
- Glass, mirrors and stacked storeys are not handled; out-of-scope places are dismissed on the page.

## Run it

```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt     # Python 3.12

# Tests and the virtual office (no scans needed):
.venv\Scripts\python experiments/test_store.py
.venv\Scripts\python experiments/test_edge_cases.py
.venv\Scripts\python experiments/export_sim_3d.py

# A real scan folder holding LIDAR_*.bag + recalculate_trj.txt (RayStudio trajectory):
$env:P1_SCANS = "<folder with the scan folders>"
.venv\Scripts\python assess.py --scan institutGesamt             # 5 cm, building only
.venv\Scripts\python assess.py --scan institutGesamt --s 0.08    # another spacing [m]; R is extrapolated
.venv\Scripts\python assess.py --scan institutGesamt --things    # count furniture and clutter too
```

| File | Role |
|---|---|
| `assess.py` | Command line |
| `scanq/sensor.py` | Sensor parameters, viewing range R(s), range check on the scan |
| `scanq/io.py`, `build.py`, `session.py` | Reading the ROS bags, per-point poses, cache |
| `scanq/store.py`, `quality.py` | Patch store, spacing check |
| `scanq/shell.py` | Building or furniture, presumed wall and floor |
| `scanq/grid.py`, `plan.py` | Floor map, free space for the body, line of sight, places |
| `scanq/assess.py`, `report.py` | The whole assessment, tips, `quality.json` and `scan_check.html` |
| `experiments/` | Virtual office, branch deletion, tests |

Earlier versions (October 2026, `coverage.py`) are in the git history.
