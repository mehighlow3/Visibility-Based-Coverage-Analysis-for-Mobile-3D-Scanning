# Scan check for mobile LiDAR scans

From a mobile LiDAR scan and its trajectory, `scanq` measures which building surfaces meet a point-spacing requirement and lists the places to stand to fix the ones that fail. It writes `quality.json` for a program and self-contained offline HTML pages (`scan_check.html`) that work on a phone, tablet or PC.

**The requirement.** A 20 cm surface patch passes only if every one of its sixteen 5 cm cells holds a point (`s = 5 cm`, no empty cell allowed). The cells are projected onto the nearest world-axis plane, so every point of a passing patch lies within √2·s = 7.1 cm of a sample on axis-aligned walls and floors; on a surface at angle θ to that plane the bound is √2·s / cos θ (7.5 cm at 20°, 10 cm at 45°). The bound is in the plane: how far samples lie off it (the plane fit allows a scatter up to σ = 4 cm) comes on top. The rule is strict: what passes is right, but much of what fails is fine, so the percentage is a lower bound on the scanned surface (see Validation).

## Results (s = 5 cm, building surface only)

| Scan | Page | Result |
|---|---|---|
| Institute floor + targeted rescan (24 min + 2.1 min) | [`out/institutGesamt_rescan/institutGesamt_scan_check.html`](out/institutGesamt_rescan/institutGesamt_scan_check.html) | **87.0 %** of 3,076 m² passes initially (12 priority places + 3 openings; 44 m² of that is an out-of-scope hallway behind a glass door). A 2.1 min targeted rescan of accessible stairwell corridor stops #1 & #6 fixes **89.6 %** of their failing surface (`26.2 / 29.2 m²`), clears both stops (`12 → 10`), and lifts overall passing share to **88.0 %** (`2,676.5 → 2,777.5 m²`). *(Initial scan only: [`out/institutGesamt/scanq/scan_check.html`](out/institutGesamt/scanq/scan_check.html).)* |
| Virtual office, 3 passes | [`out/virtual_office/virtual_office_eval.html`](out/virtual_office/virtual_office_eval.html) | True whole-office coverage **73.8 % → 90.3 % → 96.3 %** of 706.7 m² (≤ 5 cm), following the list |

GitHub shows HTML files as source code. To view a page, download it ("Download raw file") and open it in Chrome, Edge, Firefox or Safari. Nothing is loaded from the internet.

## What the page shows

- **Where to go:** the places to stand, ranked by expected gain per walking distance (with a 5 m stop overhead); priority places first, minor touch-ups folded away. Uses a colour-blind-safe palette with an explicit legend for floor classes, failing-surface pixels, walked paths, and stop markers. Tapping a place shows its failing surface and range circle and lets the operator mark it rescanned or dismiss out-of-scope spaces; the projected percentage follows.
- **Surface quality:** the share that passes per surface class (walls, floor, ceiling, tilted, edges), with switches for what is counted and shown, interactive gap-tolerance sensitivity (`0–3` empty cells), and the wall and floor hidden behind furniture shown as "presumed wall" and "presumed floor" (not counted).
- **Rescans (multi-session page):** Before → After 2D Diff and interactive 3D WebGL views (ceiling cutaway, gold/silver walked paths, 1 m / 5 m floor grid), target recovery & selectivity bars, spacing curves, and per-surface delta table, with a header pass switcher (`Initial` ↔ `+Rescan`) active across all three tabs.
- **Scanning tips** derived from where and why surfaces failed.

## How it works

1. **Patch store** (`scanq/store.py`). Each point updates a 20 cm patch: running moments, three 8×8 bit masks of which 2.5 cm cells hold points, and the closest viewing range per direction. No points are kept, so two sessions merge exactly.
2. **Quality** (`scanq/quality.py`). Each patch fits a plane, drops cells a laser ray passed through (the surface ends there), and checks that every remaining 5 cm cell holds a point.
3. **Viewing range** (`scanq/sensor.py`). The ring spacing of the 16-ring sensor (Vanjee WLR-722Z: 360° horizontal, 40.4° vertical FOV, ~2.66° ring spacing, 0.50 m minimum range) gives 1.08 m at 5 cm for a still sensor. The tilted scanner carried at walking pace fills in between its rings: a factor of 3.2, measured on the institute scan, gives **R = 3.44 m**. If the scan's own data shows a shorter range, the tool uses that and says so. The factor was measured at 5 cm only, so for another spacing the page warns that R is extrapolated.
4. **Building or furniture** (`scanq/shell.py`). Rules on the surface normal, the height above the floor and the neighbouring patches. Furniture and clutter are left out by default (`--things` counts them).
5. **Where one can stand** (`scanq/grid.py`). Obstacles count from 0.3 m to 2.0 m above the local floor, so chairs and low tables block, and the free floor is shrunk by half the body width (0.5 m body). Places and paths stay on what is left. Surface seen only through a window, with no floor (or no overhead ceiling) in front of it, is outside and not counted.
6. **Places** (`scanq/plan.py`). For every free floor cell, the failing patches it views within 0.5 m to R, under 60°, with a free line of sight. A place is credited only with surface it sees within range for the first time, or from at least a quarter closer than before; 95 % of that area for flat surface and 80 % for edges is counted as fixed (rates measured on the institute scan). A second look from the same distance is not planned: such surface is reported as "seen before, no closer spot". Places are chosen greedily by gain / (walk + 5 m).

## Validation

**Virtual office** (`experiments/sim_scan.py`, `experiments/export_sim_3d.py`). A furnished 18 × 12 × 3.0 m office wing (`706.7 m²` accessible building ground truth + `112.2 m²` locked room S3), scanned by a simulated 16-ring sensor (real walking tilt, 5 mm noise), so the true same-side distance from every surface point to the nearest building hit is known.

- **Following the list:** after Pass 1 (`43.6 m`), **73.8 %** of the accessible building surface is truly within 5 cm of a point. After Pass 2 (8 priority stops, `62.7 m`, 98 s) it rises to **90.3 %**, and after Pass 3 (3 remaining stops, `20.5 m`, 33 s) to **96.3 %** (`0` priority stops left).
- **Expected gain:** an upper estimate. For the 8 Pass 1 priority stops, `87.8 m²` was expected and `67.7 m²` was fixed on their targets.
- **Per patch (1 cm GT lattice):** a pass is almost never wrong (`0.02–0.07 %` of passed area misses 7.1 cm). A fail often is: `80–89 %` of failed area truly meets 7.1 cm (on the `435.5 m²` matched after Pass 1, `scanq` passes `75.1 %` where `95.0 %` truly meets 7.1 cm), so `scanq`'s percentage is a conservative lower bound on scanned surface.
- **Collisions:** no place or path enters furniture or walls (`9/9` standpoints and `9/9` paths clear of exact 0.50 m body box). With the earlier rules (obstacles from 0.6 m, floor not shrunk), `3/11` places and `5/11` paths collided.
- **Presumed wall:** `7.7 m²` estimated vs. `11.0 m²` truly hidden behind furniture (`~70 %`).

**Real targeted rescan** (`experiments/export_rescan_eval.py`, `experiments/two_sessions.py`). Following `scan_check.html` on the real Raven scanner (`44.2 m` / `2.1 min`) for the two accessible stairwell corridor stops (#1 and #6; offices were locked) and merging into `institutGesamt` via zero-point-retention `PatchStore.merge` (`171,634 + 21,533 → 178,390` patches in `15 s`):

- **Targeted recovery:** #1 fixed **93.6 %** (`22.6 / 24.1 m²`, vs. `+22.6 m²` predicted) and #6 fixed **70.7 %** (`3.6 / 5.1 m²`, vs. `+4.8 m²` predicted) — combined **89.6 %** (`26.2 / 29.2 m²`, `95.5 %` of predicted gain), clearing strictly `#1` and `#6` from the priority list (`12 → 10`; remaining 10 stops stay within 0.5 m and keep their numbers).
- **Selectivity:** **71.6 %** of failing surface predicted as fixable along the rescan walk passed after merging, vs. **1.1 %** of other failing surface within 6 m (**63×** separation) and **0.03 %** elsewhere.
- **Overall passing surface:** `87.0 % → 88.0 %` (`2,676.5 → 2,777.5 m²`, `+101.0 m²` net: `+68.6 m²` newly revealed stairwell surface, `+34.1 m²` fixed, `−1.7 m²` lost in merge).
- **Registration & alignment:** blind global FPFH+RANSAC matched a symmetric hallway 15 m away (`fitness 0.613`); seeding RANSAC within 20 m of the targeted corridor + full-cloud point-to-plane ICP converged identically across 12/12 seeds (`fitness 0.745`, `tilt 0.79°`). Across `5,018` flat patches well-seen in both sessions, the aligned surfaces agree to **`0.5 cm` median** (`90 %` within `1.3 cm`; `25.6 / 26.2 m²` of the fixed area passes from the rescan's points alone).

**Institute scan, branch deletion** (`experiments/val_branches.py`). Ten stretches of the real walk were deleted one at a time and the scan reassessed. A place on the deleted path is ranked first in **5 of 10** cases and among the first three in **9 of 10** (median precision `0.70` vs. `0.05` base rate).

**Pass-rule sensitivity** (`experiments/pass_rule.py`). Testing a shift-invariant `3×3` rule on the stored 2.5 cm sub-cells (same worst-case `7.1 cm` bound; kept as a standalone experiment while the tool stays on strict 0-gap) closes nearly half the strict false-fail gap in the virtual office (`75.1 % → 84.1 %` vs. `95.0 %` true; wrong passes `0.07 % → 0.19 %`) and moves `institutGesamt` from `87.0 %` to `90.4 %` (`12 → 6` priority places).

**Regression tests:** `experiments/test_store.py` (synthetic planes and merging) and `experiments/test_edge_cases.py` (9/9 synthetic scenes: ground-floor windows, low and tall ceilings, a 45°-rotated building, a sparse level robot sensor, a split-level ramp, custom spacing `s = 4 cm`, and a narrow 0.70 m hallway).

## Limits

- The gain weights and range factor were measured on one building at 5 cm, and the real rescan covered two accessible corridor stops (offices were locked); a full multi-room rescan and a second independent building are the next tests.
- The headline percentage grades **scanned surface only** (surfaces never hit, such as rooms behind closed doors, are not in the denominator).
- Building versus furniture was checked by eye and in the virtual office, not against a labelled real scan.
- The virtual office is a best case: a perfect trajectory, no glass, mirrors or people, and a walk ~4× faster than the real handheld walk.
- Glass, mirrors and stacked storeys are not handled; out-of-scope places are dismissed on the page.

## Run it

```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt     # Python 3.12

# Tests and the virtual office (no raw scans needed):
.venv\Scripts\python experiments/test_store.py
.venv\Scripts\python experiments/test_edge_cases.py
.venv\Scripts\python experiments/export_sim_3d.py

# A real scan folder holding LIDAR_*.bag + recalculate_trj.txt (RayStudio trajectory):
$env:P1_SCANS = "<folder with the scan folders>"
.venv\Scripts\python assess.py --scan institutGesamt             # 5 cm, building only
.venv\Scripts\python assess.py --scan institutGesamt --s 0.08    # another spacing [m]; R is extrapolated
.venv\Scripts\python assess.py --scan institutGesamt --things    # count furniture and clutter too

# Targeted two-session rescan evaluation & pass-rule study (requires institutGesamt + rescan bags):
.venv\Scripts\python experiments/export_rescan_eval.py institutGesamt 20261214181715
.venv\Scripts\python experiments/pass_rule.py
```

| File | Role |
|---|---|
| `assess.py` | Command line |
| `scanq/sensor.py` | Sensor parameters, viewing range R(s), range check on the scan |
| `scanq/io.py`, `build.py`, `session.py` | Reading ROS bags, per-point poses, cache |
| `scanq/store.py`, `quality.py` | Zero-point-retention patch store, strict spacing check |
| `scanq/shell.py` | Building vs. furniture classification, presumed wall & floor |
| `scanq/grid.py`, `plan.py` | Floor map, eroded C-space, line of sight, ROI-ranked places |
| `scanq/assess.py`, `report.py` | Full assessment, scanning tips, `quality.json` & `scan_check.html` |
| `experiments/` | Virtual office benchmark, real rescan exporter, branch deletion, pass-rule study, tests |

Earlier versions (October 2026, `coverage.py`) are in the git history.
