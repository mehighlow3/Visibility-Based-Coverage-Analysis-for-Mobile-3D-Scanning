# Scan check for mobile LiDAR scans

From a mobile LiDAR scan and its trajectory, `scanq` measures which building surfaces meet a strict point-spacing requirement and computes collision-free standpoints that fix what failed. The output is machine-readable JSON (`quality.json`) and one self-contained HTML page (`scan_check.html`) that works offline on a phone, tablet, or PC.

The requirement is a strict bound on gaps: **user-specified spacing `s` (default 5 cm) with 0 empty sub-cells allowed per `4s × 4s` surface patch.**

## Offline action & evaluation pages

| Scan | Page | Result (`s = 5 cm`, strict 0-gap, building only) |
|---|---|---|
| Institute floor, 24-min walk | [`out/institutGesamt/scanq/scan_check.html`](out/institutGesamt/scanq/scan_check.html) | **85.5%** of 3,009 m² passes (`R = 3.5 m` auto-calibrated); 16 priority stops (+3.9%), 0.0 m² false tilted |
| Virtual 3D office (3-pass 2D + 3D + CDF) | [`out/virtual_office/virtual_office_eval.html`](out/virtual_office/virtual_office_eval.html) | **72.8% → 88.9% → 95.5%** exact exposed 3D mesh GT (`≤ 5 cm`), tracking `scanq` (**72.9% → 89.8% → 94.3%**) within 0.1–1.2 pp |

GitHub shows HTML files as source code. To view one, download it ("Download raw file") and open it in Chrome, Edge, Firefox, or Safari. Nothing is loaded from the internet. `quality.json` next to each scan page holds the same numbers for programmatic use.

### Using `scan_check.html`

- **Navigation:** drag to pan, scroll/pinch to zoom at cursor, double-click to zoom in, arrow keys / `+` `−` `0` / `Esc` over the map.
- **Tab "Where to go":**
  - **Top summary:** current quality %, live **projected quality %** from remaining stops (automatically recalculates in-scope % when out-of-scope places are dismissed and tracks `✓ Rescanned` progress), and priority vs. hidden minor touch-up count.
  - **Collapsible floating Map Legend (top-left):** walkable floor (blue), unvisited indoor floor (orange), window / outdoor space (pale blue-green), furniture / obstacles (sand), walls / blocked (dark grey), unobserved (light grey), walk (green line), and decluttered numbered action pins. Automatically switches to the 5-color spacing scale on Tab 2.
  - **Priority list & ROI sort:** reachable stops are ranked by damped efficiency `gain / (walk + d_stop)` (with a toggle to sort by largest m²); low-impact minor touch-ups are collapsed by default. Clicking a place highlights its failing patches in yellow and separates **Status** (`✓ Rescanned`, `Missed`) from **Skip** exclusion labels (`labels_<scan>.json`).
  - **General scanning recommendations:** auto-derived from the sensor specs and where/why surfaces failed.
- **Tab "Surface quality":**
  - Per-class quality breakdown (walls, floor, ceiling, tilted flat, edges; table tops, clutter; failing outside surface) with count/map switches and a gap-tolerance sensitivity toggle (default **0**: strict).
  - **Presumed & unseen overlays** (not counted as missed): obstacles footprint, **presumed floor** under obstacles, **presumed wall** behind obstacles (which may hide a wall, window, or recess), unseen wall, and openings.

## How it works

1. **Incremental patch store (`scanq/store.py`).** Each LiDAR point gets its own SLERP-interpolated pose and updates a 10 cm OctoMap and a `g = 4s` (default 20 cm) `PatchStore` keeping running moments, three 8×8 axis bitmasks, and closest viewing range across 64 directions. No points are kept; updates are O(1) per sweep and two sessions merge exactly.
2. **Strict gap measure & boundary deduplication (`scanq/quality.py`).** Each patch fits a local plane, drops expected sub-cells in observed free space (surface ends), deduplicates same-facing planes straddling a voxel boundary along their dominant normal axis, and checks sub-cell fill at `s/2, s, 2s, 4s`. Default `FILL_OK = 1.0` (0 empty cells allowed) gives a clean geometric bound ($\le \sqrt{2}\,s$ on axis-aligned walls/floors; dominant-axis projection factor $1/|n_{\text{dom}}|$ on tilted planes).
3. **Sensor-spec & self-calibrated range (`scanq/sensor.py`).** Viewing limits derive from `SensorSpec` (`beam_deg = 2.66°`, `r_min = 0.50 m`, `body_m = 0.50 m`; minimum scannable corridor width `0.75 m` for one wall / `1.00 m` for both opposing walls). Default `--range auto` self-calibrates effective range `R(s)` from the scan's own planar patches and falls back to the analytical formula `motion_gain * s / tan(beam_deg)` when all surfaces are close.
4. **Building vs. obstacles (`scanq/shell.py`).** Uses signed patch normals (`|n_z| > 0.90` for horizontal floor/ceiling/tops, `|n_z| < 0.35` for vertical walls), local floor height, neighbour classes, and a normal-coherent indoor sheet filter for real tilted architectural surfaces (≥ 1.0 m²; routing 90° corner seams to `edge` and scattered scraps to `clutter`). Furniture and clutter are excluded by default (`--things` counts them). Wall/floor occluded behind obstacles is estimated separately as **presumed wall / floor**.
5. **Collision-free C-space & outdoor filtering (`scanq/grid.py`, `scanq/plan.py`).** Obstacles in `0.30–band_hi` m above the local floor (catching chairs and low tables; local `floor_z_xy` adapts automatically to ramps/split-levels) are eroded by `body_m` so every standpoint and walking path stays in collision-free C-space. Cut-off spaces require both **floor support (`≥ 20%`) and overhead ceiling support (`≥ 15%`)** on indoor scans, excluding both upper-floor and ground-floor outdoor windows.
6. **ROI-damped set cover (`scanq/plan.py`, `scanq/assess.py`).** Hierarchical line-of-sight tests (`REACH → CUT → AIR → UNK`) find standpoints within `[r_min, R(s)]` and `≤ 60°` incidence; greedy set cover ranks reachable stops by `expected_gain / (walk_m + d_stop)`.

## Virtual 3D office ground-truth benchmark

Interactive 3-pass 2D + 3D WebGL + CDF viewer: [`out/virtual_office/virtual_office_eval.html`](out/virtual_office/virtual_office_eval.html) (generated by `experiments/export_sim_3d.py` & `experiments/sim_scan.py`).

`experiments/sim_scan.py` simulates the 16-ring Raven LiDAR via Open3D `RaycastingScene` (matching `institutGesamt`'s handheld tilt `54° ± 10°`) in a furnished 18 m × 12 m × 3.0 m office wing (`698.7 m²` strictly exposed accessible building GT + `112.2 m²` locked room S3 = `810.9 m²` full building; 2 sloped soffits `10.0 m²`, 0.42–0.45 m chairs/coffee table, 2nd-floor windows + exterior facades, `0.65 m` narrow nook):

- **3-pass closed-loop convergence vs. 100% exposed 3D mesh GT (`≤ 5 cm`):**
  - **Pass 1 (initial):** **72.8%** GT vs. **72.9%** `scanq` (`+0.1 pp`; `62.7%` incl. locked room S3).
  - **Pass 2 (+7 stops):** **88.9%** GT vs. **89.8%** `scanq` (`+0.9 pp`; `76.6%` incl. S3).
  - **Pass 3 (+6 stops):** **95.5%** GT (`95.2%` at `≤ 3.5 cm`) vs. **94.3%** `scanq` (`−1.2 pp`; `82.3%` incl. S3), sloped soffits **100.0%** GT vs. **100.0%** `scanq`, total area **`707.9 m²`** vs. **`698.7 m²`** true (**within 1.3%**).
- **Presumed wall (Pass 1):** `7.7 m²` estimated vs. `9.5 m²` true furniture-occluded wall.
- **3D collision feasibility:** **10/10 (100%)** standpoints and paths collision-free against true 3D furniture mesh (vs. **7/9 = 78%** with legacy 0.60 m band + opening).
- **Real-scan 10-branch deletion test (`institutGesamt`):** **10/10** deleted branches detected (**8/10** in top 3, **5/10** at rank #1; median precision 0.68 vs. base rate 0.02–0.09).
- **Adversarial stress suite (`experiments/test_edge_cases.py`):** **9/9 PASS** (ground-floor windows, 2.08 m low ceiling, 5.2 m & 7.2 m tall halls, 45° rotation, sparse 8-ring fast level robot, +1.10 m split-level ramp, custom `s = 0.04 m` overlay alignment, cramped 0.70 m hallway & 0-action room).

## Run it

```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt     # Python 3.12

# Run virtual ground-truth benchmark & tests (no raw scans needed):
.venv\Scripts\python experiments/test_store.py
.venv\Scripts\python experiments/export_sim_3d.py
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
| `scanq/sensor.py` | `SensorSpec`, minimum scannable space widths, analytical `R(s)` & self-calibration |
| `scanq/io.py`, `build.py`, `session.py` | ROS bag streaming (auto-detects PointCloud2 topic), SLERP deskewing, cache |
| `scanq/store.py`, `quality.py` | Incremental/mergeable `PatchStore`, strict 0-gap spacing check, boundary deduplication |
| `scanq/shell.py` | Signed-normal building vs. obstacle classification, coherent tilted sheets & presumed wall/floor |
| `scanq/grid.py`, `plan.py` | Adaptive obstacle band, local floor map, eroded C-space, hierarchical LOS & ROI set cover |
| `scanq/assess.py`, `report.py` | Full assessment, scanning tips, `quality.json` & offline `scan_check.html` |
| `experiments/sim_scan.py`, `export_sim_3d.py`, `test_edge_cases.py`, `test_store.py` | Virtual 3D office benchmark, unified 2D+3D+CDF deliverable, 9-scenario stress suite, unit checks |

## Limits

- **Real multi-building validation pending:** real-scan gain weights (`P_FIX`, `SAME_FRAC`) were measured on one building; a follow-the-list rescan and second real building scan are next.
- **Stacked multi-storey scans:** split-levels/ramps are handled via local `floor_z_xy`, while overlapping stacked storeys trigger a warning to split per floor.
- **Glass, mirrors, moving people, and covered ground-floor porches:** not yet segmented automatically (handled via operator dismissal on the page).

Earlier versions of this repository (October 2026, `coverage.py`) are preserved in the git history.
