# Scan check for mobile LiDAR scans

From a mobile LiDAR scan and its trajectory, `scanq` measures which building surfaces meet a strict point-spacing requirement and computes collision-free standpoints that fix what failed. The output is machine-readable JSON (`quality.json`) and one self-contained HTML page (`scan_check.html`) that works offline on a phone, tablet, or PC.

The requirement is a strict bound on gaps: **user-specified spacing `s` (default 5 cm) with 0 empty sub-cells allowed per `4s × 4s` surface patch.**

## Offline action pages

| Scan | Page | Result (`s = 5 cm`, strict 0-gap, building only) |
|---|---|---|
| Institute floor, 24-min walk | [`out/institutGesamt/scanq/scan_check.html`](out/institutGesamt/scanq/scan_check.html) | **85.3%** of 3,218 m² passes (`R = 3.5 m` auto-calibrated); 19 priority stops (+4.3%) |
| Office, 3-min walk | [`out/20260827172211/scanq/scan_check.html`](out/20260827172211/scanq/scan_check.html) | **69.8%** of 499 m² passes (`R = 4.0 m`); 9 priority stops (+12.2%) |
| Virtual 3D office — Pass 1 | [`out/virtual_office/scanq/scan_check.html`](out/virtual_office/scanq/scan_check.html) | **70.1%** of 524 m² scanned (67.5% true 3D mesh `≤ 5 cm`); 5 priority stops |
| Virtual 3D office — After Pass 2 | [`out/virtual_office_pass2/scanq/scan_check.html`](out/virtual_office_pass2/scanq/scan_check.html) | **81.0%** of 737 m² scanned (**80.6%** true 3D mesh `≤ 5 cm`, +105 m² fixed in 63 s) |

GitHub shows HTML files as source code. To view one, download it ("Download raw file") and open it in Chrome, Edge, Firefox, or Safari. Nothing is loaded from the internet. `quality.json` next to each page holds the same numbers for programmatic use.

### Using the page

- **Navigation:** drag to pan, scroll/pinch to zoom at cursor, double-click to zoom in, arrow keys / `+` `−` `0` / `Esc` over the map.
- **Tab "Where to go":**
  - **Top summary:** current quality %, live **projected quality %** from remaining stops, and priority vs. hidden minor touch-up count.
  - **Map legend & floor plan:** walkable floor (blue), unvisited indoor floor (orange), window / outdoor space (pale blue-green), furniture / obstacles (sand), walls / blocked (dark grey), unobserved (light grey), walk (green line), and numbered action circles.
  - **Priority list & ROI sort:** reachable stops are ranked by damped efficiency `gain / (walk + d_stop)` (with a toggle to sort by largest m²); low-impact minor touch-ups are collapsed by default so every room is not cluttered. Clicking a place highlights its failing patches in yellow and lets you label/dismiss it (`labels_<scan>.json`).
  - **General scanning recommendations:** auto-derived from the sensor specs and where/why surfaces failed.
- **Tab "Surface quality":**
  - Per-class quality breakdown (walls, floor, ceiling, tilted flat, edges; table tops, clutter; failing outside surface) with count/map switches and a gap-tolerance sensitivity toggle (default **0**: strict).
  - **Presumed & unseen overlays** (not counted as missed): obstacles footprint, **presumed floor** under obstacles, **presumed wall** behind obstacles (which may hide a wall, window, or recess), unseen wall, and openings.

## How it works

1. **Incremental patch store (`scanq/store.py`).** Each LiDAR point gets its own SLERP-interpolated pose and updates a 10 cm OctoMap and a `g = 4s` (default 20 cm) `PatchStore` keeping running moments, three 8×8 axis bitmasks, and closest viewing range across 64 directions. No points are kept; updates are O(1) per sweep and two sessions merge exactly.
2. **Strict gap measure (`scanq/quality.py`).** Each patch fits a local plane, drops expected sub-cells in observed free space (surface ends), and checks sub-cell fill at `s/2, s, 2s, 4s`. Default `FILL_OK = 1.0` (0 empty cells allowed) gives a clean geometric bound ($\le \sqrt{2}\,s$ on axis-aligned walls/floors; dominant-axis projection factor $1/|n_{\text{dom}}|$ on tilted planes).
3. **Sensor-spec & self-calibrated range (`scanq/sensor.py`).** Viewing limits derive from `SensorSpec` (`beam_deg = 2.66°`, `r_min = 0.50 m`, `body_m = 0.50 m`; minimum scannable corridor width `0.75 m` for one wall / `1.00 m` for both opposing walls). Default `--range auto` self-calibrates effective range `R(s)` from the scan's own planar patches and falls back to the analytical formula `motion_gain * s / tan(beam_deg)` when all surfaces are close.
4. **Building vs. obstacles (`scanq/shell.py`).** Uses signed patch normals (`normal_z < -0.8` above sensor height = ceiling, working for both low 2.08 m and tall 7.2 m rooms), local floor height, and neighbour classes. Furniture and clutter are excluded by default (`--things` counts them). Wall/floor occluded behind obstacles is estimated separately as **presumed wall / floor**.
5. **Collision-free C-space & outdoor filtering (`scanq/grid.py`, `scanq/plan.py`).** Obstacles in `0.30–band_hi` m above the local floor (catching chairs and low tables; local `floor_z_xy` adapts automatically to ramps/split-levels) are eroded by `body_m` so every standpoint and walking path stays in collision-free C-space. Cut-off spaces require both **floor support (`≥ 20%`) and overhead ceiling support (`≥ 15%`)** on indoor scans, excluding both upper-floor and ground-floor outdoor windows.
6. **ROI-damped set cover (`scanq/plan.py`, `scanq/assess.py`).** Hierarchical line-of-sight tests (`REACH → CUT → AIR → UNK`) find standpoints within `[r_min, R(s)]` and `≤ 60°` incidence; greedy set cover ranks reachable stops by `expected_gain / (walk_m + d_stop)`.

## Virtual 3D office ground-truth benchmark

![Virtual office ground-truth evaluation](figures/sim_office_eval.png)

`experiments/sim_scan.py` simulates the 16-ring Raven LiDAR via Open3D `RaycastingScene` in a furnished 18 m × 12 m × 3.0 m office wing (sloped soffits, 0.42–0.45 m chairs/coffee table, 2nd-floor windows + exterior facades, 0.65 m narrow nook, closed room):

- **Coverage vs. true 3D mesh:** Pass 1 `scanq` 70.1% (scanned) vs. true mesh `≤ 5 cm` 67.5% (`≤ 3.54 cm` 63.2%); tilted soffits track true mesh with the same ~8 pp offset as flat walls.
- **Presumed wall:** `7.9–9.5 m²` estimated vs. `9.6 m²` true furniture-occluded wall.
- **3D collision feasibility:** **7/7 (100%)** standpoints and paths collision-free against true 3D furniture mesh (vs. 7/10 with legacy 0.60 m band + opening).
- **Closed-loop virtual rescan (5 stops, 63 s):** predicted `+54.4 m²` → `scanq` fixed `48.0 / 61.4 m²` (**78.2%**), raising exact 3D mesh coverage (`≤ 5 cm`) from **67.5% → 80.6% (+104.6 m²)**.
- **Real-scan 10-branch deletion test (`institutGesamt`):** **10/10** deleted branches detected (**8/10** in top 3, **5/10** at rank #1; median precision 0.68 vs. base rate 0.02–0.09).
- **Adversarial stress suite (`experiments/test_edge_cases.py`):** **9/9 PASS** (ground-floor windows, 2.08 m low ceiling, 5.2 m & 7.2 m tall halls, 45° rotation, sparse 8-ring fast level robot, +1.10 m split-level ramp, custom `s = 0.04 m` overlay alignment, cramped 0.70 m hallway & 0-action room).

## Run it

```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt     # Python 3.12

# Run virtual ground-truth benchmark & tests (no raw scans needed):
.venv\Scripts\python experiments/test_store.py
.venv\Scripts\python experiments/sim_scan.py
.venv\Scripts\python experiments/test_edge_cases.py

# Assess a real scan folder holding LIDAR_*.bag + recalculate_trj.txt:
$env:P1_SCANS = "<folder with the scan folders>"
.venv\Scripts\python assess.py --scan institutGesamt             # 5 cm strict 0-gap, auto R(s), building only
.venv\Scripts\python assess.py --scan institutGesamt --s 0.04    # any custom spacing [m]
.venv\Scripts\python assess.py --scan institutGesamt --things    # include furniture and clutter
```

| File | Role |
|---|---|
| `assess.py` | CLI entry point |
| `scanq/sensor.py` | `SensorSpec`, minimum scannable space widths, Level-2 `R(s)` & self-calibration |
| `scanq/io.py`, `build.py`, `session.py` | ROS bag streaming (auto-detects PointCloud2 topic), SLERP deskewing, cache |
| `scanq/store.py`, `quality.py` | Incremental/mergeable `PatchStore` and strict 0-gap spacing check |
| `scanq/shell.py` | Signed-normal building vs. obstacle classification & presumed wall/floor estimates |
| `scanq/grid.py`, `plan.py` | Adaptive obstacle band, local floor map, eroded C-space, hierarchical LOS & ROI set cover |
| `scanq/assess.py`, `report.py` | Full assessment, scanning tips, `quality.json` & offline `scan_check.html` |
| `experiments/sim_scan.py`, `test_edge_cases.py`, `test_store.py` | Virtual 3D office benchmark, 9-scenario stress suite, unit checks |

## Limits

- **Real multi-building validation pending:** real-scan gain weights (`P_FIX`, `SAME_FRAC`) were measured on one building; a follow-the-list rescan and second real building scan are next.
- **Stacked multi-storey scans:** split-levels/ramps are handled via local `floor_z_xy`, while overlapping stacked storeys trigger a warning to split per floor.
- **Glass, mirrors, moving people, and covered ground-floor porches:** not yet segmented automatically (handled via operator dismissal on the page).

Earlier versions of this repository (October 2026, `coverage.py`) are preserved in the git history.
