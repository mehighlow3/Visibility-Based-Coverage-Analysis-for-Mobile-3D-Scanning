"""Adversarial multi-building & edge-case stress test suite for scanq.

    python experiments/test_edge_cases.py

Tests 12 challenging scenarios that expose hidden hardcoded assumptions:
  1. ground_floor    : 1st-floor room with windows onto a flat street/sidewalk at z=0
  2. low_ceiling     : 2.08 m basement room (tests hardcoded 2.2 m ceiling & 2.0-3.2 wall span)
  3. high_hall       : 5.20 m lecture hall (tests tall ceiling & upper wall range)
  4. rotated_45      : 45-deg rotated office (tests non-axis-aligned walls, quality & presumed wall)
  5. level_robot     : 0-deg level-mounted LiDAR (Unitree Go2 style; tests hardcoded motion_gain=3.2)
  6. split_level     : two rooms connected by a +0.55 m ramp (tests global scalar floor_z)
  7. custom_s        : custom spacing s=0.04 m (g=0.16 m) and s=0.08 m (g=0.32 m) + HTML overlay alignment
  8. zero_def_cramped: tiny thoroughly scanned room (0 actions / 100% edge case) + tight 0.65 m corridor
  9. tall_hall       : 7.20 m hall (above the old floor_z + 6 m crop)
 10. mirrored_room   : the room mirrored behind a window pane (floor and ceiling included) is not building
 11. twin_room       : a real room of the same shape behind an open door is NOT taken for a mirror image
 12. neighbour_glass : a real room with the same walls behind a pane, never entered, is NOT deleted

Each test prints PASS / FAIL with quantitative diagnostics and writes experiments/edge_case_results.json.
"""
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from scanq import assess as A, report, sensor  # noqa: E402
from experiments.sim_scan import (  # noqa: E402
    GT_CEILING, GT_FLOOR, GT_FURNITURE, GT_OUTSIDE, GT_WALL,
    SceneBuilder, build_scanq_state, raycaster, simulate_walk, waypoints_to_traj,
)


def _assess_walk(name, mesh, t, p, R_rot, spec=sensor.RAVEN, s_req=0.05, g=None):
    """Scan the scene along a trajectory and assess it."""
    sweeps, _, _ = simulate_walk(raycaster(mesh), t, p, R_rot, spec=spec)
    B = build_scanq_state(name, sweeps, t, p, g=spec.patch_size(s_req) if g is None else g)
    return A.assess(B, s_req=s_req, spec=spec, log=lambda s: None)


def _run_sim(name, sb, wp, speed=0.80, sensor_h=1.55, **kw):
    return _assess_walk(name, sb.build()[0], *waypoints_to_traj(wp, speed=speed, sensor_h=sensor_h, tilt_deg=32.0), **kw)


def _empty_room(X, Y, H, north=()):
    """A closed room of X x Y x H m. north: openings in its wall at y = Y."""
    sb = SceneBuilder()
    sb.add_box(0.0, X, 0.0, Y, -0.15, 0.0, GT_FLOOR)
    sb.add_box(0.0, X, 0.0, Y, H, H + 0.15, GT_CEILING)
    sb.add_wall_x(Y - 0.2, Y, 0.0, X, 0.0, H, north, GT_WALL)
    sb.add_wall_x(0.0, 0.2, 0.0, X, 0.0, H, (), GT_WALL)
    sb.add_wall_y(0.0, 0.2, 0.0, Y, 0.0, H, (), GT_WALL)
    sb.add_wall_y(X - 0.2, X, 0.0, Y, 0.0, H, (), GT_WALL)
    return sb


def test_1_ground_floor():
    """Ground-floor room with large window onto flat sidewalk (z=0) & street facade outside."""
    sb = _empty_room(8.0, 6.0, 3.0, north=[(1.2, 6.8, 0.85, 2.35)])          # window: sill 0.85 m, top 2.35 m
    sb.add_desk(0.6, 2.2, 0.6, 1.4, h=0.75)
    # FLAT GROUND OUTSIDE at z = 0 (sidewalk/courtyard) + opposite building facade at y = 11.5!
    sb.add_box(-2.0, 10.0, 6.0, 12.0, -0.15, 0.0, GT_OUTSIDE)
    sb.add_box(-2.0, 10.0, 11.5, 11.8, 0.0, 6.0, GT_OUTSIDE)

    wp = [(1.5, 3.0, 1.0), (6.5, 3.0, 1.0), (6.5, 4.6, 1.0), (1.5, 4.6, 1.0), (1.5, 3.0)]
    R = _run_sim("t1_ground_floor", sb, wp)
    s = R["summary"]
    enter_acts = [a for a in R["actions"] if a["kind"] == "enter"]
    # Ground outside should NOT be listed as 'enter' indoor room!
    ok = (len(enter_acts) == 0) and (s["floor"]["cut_off_m2"] < 2.0) and (s["outside_m2"] > 10.0)
    return ok, dict(
        cut_off_m2=s["floor"]["cut_off_m2"],
        no_floor_m2=s["floor"]["no_floor_m2"],
        outside_m2=s["outside_m2"],
        enter_actions=len(enter_acts),
        met_pct=s["met_pct"],
    )


def test_2_low_ceiling():
    """Low-ceiling basement (H = 2.08 m) with a desk and walls."""
    sb = _empty_room(7.0, 5.0, 2.08)
    sb.add_desk(0.5, 2.0, 0.5, 1.3, h=0.75)

    wp = [(1.5, 2.5, 1.0), (5.5, 2.5, 1.0), (5.5, 3.5, 1.0), (1.5, 3.5, 1.0)]
    R = _run_sim("t2_low_ceiling", sb, wp, sensor_h=1.45)
    s = R["summary"]
    ceil_m2 = s["by_class"]["ceiling"]["m2"]
    top_m2 = s["by_class"]["top"]["m2"]
    things_fp = s["hidden"]["things_footprint_m2"]
    # True ceiling ~30 m2, true desk top ~1.2 m2, true furniture footprint ~1.5 m2
    ok = (ceil_m2 >= 20.0) and (top_m2 < 6.0) and (things_fp < 6.0)
    return ok, dict(
        ceiling_m2=ceil_m2,
        top_m2=top_m2,
        things_footprint_m2=things_fp,
        wall_m2=s["by_class"]["wall"]["m2"],
        met_pct=s["met_pct"],
    )


def test_3_high_hall():
    """Tall lecture hall (10 m x 8 m x 5.2 m ceiling)."""
    sb = _empty_room(10.0, 8.0, 5.2)

    wp = [(2.0, 2.0, 1.0), (8.0, 2.0, 1.0), (8.0, 6.0, 1.0), (2.0, 6.0, 1.0), (2.0, 2.0)]
    R = _run_sim("t3_high_hall", sb, wp)
    s = R["summary"]
    ceil_m2 = s["by_class"]["ceiling"]["m2"]
    # Ceiling is 5.2 m above floor (~75 m2); upper ceiling is 3.65 m above sensor (> 3.44 m -> beyond!)
    ok = (ceil_m2 >= 50.0) and (s["deficit_by_kind"]["beyond"] > 5.0)
    return ok, dict(
        ceiling_m2=ceil_m2,
        wall_m2=s["by_class"]["wall"]["m2"],
        beyond_m2=s["deficit_by_kind"]["beyond"],
        met_pct=s["met_pct"],
    )


def test_4_rotated_45():
    """Room rotated 45 deg around Z (all walls diagonal to lattice axes) + desk against diagonal wall."""
    sb = _empty_room(8.0, 6.0, 3.0)
    # Cabinet against west wall (2.0 m wide x 1.1 m tall -> ~2.2 m2 occluded wall)
    sb.add_box(0.22, 0.70, 2.0, 4.0, 0.0, 1.10, GT_FURNITURE)
    mesh, V, *_ = sb.build()
    # Rotate mesh + waypoints by 45 degrees about Z!
    c, s = math.cos(math.radians(45.0)), math.sin(math.radians(45.0))
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    mesh.vertices = o3d.utility.Vector3dVector(V @ Rz.T)
    wp = [(x * c - y * s, x * s + y * c, pause) for x, y, pause in
          ((2.0, 2.0, 1.0), (6.0, 2.0, 1.0), (6.0, 4.0, 1.0), (2.0, 4.0, 1.0), (2.0, 2.0, 0.0))]
    R = _assess_walk("t4_rotated_45", mesh, *waypoints_to_traj(wp, speed=0.80))
    s = R["summary"]
    # Compare scanq wall_m2 against true interior wall area (~(7.6+5.6)*2*3 = 79.2 m2) and met_pct
    # within 10 % of the true 79.2 m2 (some wall area near the corners is graded as edge)
    ok = (s["met_pct"] >= 75.0) and (0.90 * 79.2 <= s["by_class"]["wall"]["m2"] <= 1.10 * 79.2) and (s["presumed"]["presumed_wall_m2"] >= 1.0)
    return ok, dict(
        met_pct=s["met_pct"],
        wall_m2=s["by_class"]["wall"]["m2"],
        presumed_wall_m2=s["presumed"]["presumed_wall_m2"],
        actions=s["actions"],
    )


def test_5_level_robot():
    """Fast level-mounted coarser robot LiDAR (8 rings, 3.5 m/s, 0 deg tilt): tests R='auto' self-calibration."""
    sb = _empty_room(16.0, 10.0, 3.2)

    wp = [(2.0, 1.4, 0.0), (14.0, 1.4, 0.0), (14.0, 5.0, 0.0), (2.0, 5.0, 0.0)]
    t, p, _ = waypoints_to_traj(wp, speed=3.5, hz=10.0, sensor_h=0.70, tilt_deg=0.0)
    R_level = np.broadcast_to(np.eye(3), (len(p), 3, 3)).copy()
    # Coarser 8-ring / sparser azimuth LiDAR (passed with default Raven spec so R="auto" must self-calibrate!)
    import experiments.sim_scan as sim_mod
    orig_dirs = sim_mod.raven_ray_dirs
    sim_mod.raven_ray_dirs = lambda: orig_dirs().reshape(16, 300, 3)[::2, ::2, :].reshape(-1, 3)
    try:
        R = _assess_walk("t5_sparse_robot", sb.build()[0], t, p, R_level)
    finally:
        sim_mod.raven_ray_dirs = orig_dirs
    s = R["summary"]
    ok = (s["range_source"] == "auto-calibrated") and (s["range_m"] <= 2.0) and (len(s["warnings"]) >= 1)
    return ok, dict(
        range_used_m=s["range_m"],
        range_source=s.get("range_source"),
        warnings=s.get("warnings"),
        met_pct=s["met_pct"],
    )


def test_6_split_level():
    """Two rooms separated by a +1.10 m split-level ramp (6 steps; breaks global scalar floor_z!)."""
    sb = SceneBuilder()
    H = 3.0
    dz = 1.10
    # Lower room: x in [0, 6], y in [0, 5], floor z = 0.0
    sb.add_box(0.0, 6.0, 0.0, 5.0, -0.15, 0.0, GT_FLOOR)
    sb.add_box(0.0, 6.0, 0.0, 5.0, H, H + 0.15, GT_CEILING)
    # Ramp: x in [6, 9], floor rises z=0.0 -> z=1.10
    sb.add_prism_y([(6.0, -0.15), (9.0, -0.15), (9.0, dz), (6.0, 0.0)], 0.0, 5.0, GT_FLOOR)
    sb.add_box(6.0, 9.0, 0.0, 5.0, H + dz, H + dz + 0.15, GT_CEILING)
    # Upper room: x in [9, 15], y in [0, 5], floor z = 1.10
    sb.add_box(9.0, 15.0, 0.0, 5.0, dz - 0.15, dz, GT_FLOOR)
    sb.add_box(9.0, 15.0, 0.0, 5.0, H + dz, H + dz + 0.15, GT_CEILING)
    # Outer walls
    sb.add_wall_x(4.8, 5.0, 0.0, 15.0, 0.0, H + dz, (), GT_WALL)
    sb.add_wall_x(0.0, 0.2, 0.0, 15.0, 0.0, H + dz, (), GT_WALL)
    sb.add_wall_y(0.0, 0.2, 0.0, 5.0, 0.0, H, (), GT_WALL)
    sb.add_wall_y(14.8, 15.0, 0.0, 5.0, dz, H + dz, (), GT_WALL)

    wp_3d = [(1.5, 2.5, 1.55), (5.5, 2.5, 1.55), (9.5, 2.5, 1.55 + dz),
             (13.5, 2.5, 1.55 + dz), (13.5, 3.5, 1.55 + dz), (9.5, 3.5, 1.55 + dz), (5.5, 2.5, 1.55)]
    pts_tr, ts = [], []
    tcur = 0.0
    for i in range(len(wp_3d)):
        p1 = np.array(wp_3d[i], float)
        if i == 0:
            pts_tr.append(p1); ts.append(tcur)
        else:
            p0 = pts_tr[-1]
            steps = max(1, int(round(np.linalg.norm(p1 - p0) / 0.80 * 10.0)))
            for s in range(1, steps + 1):
                tcur += 0.1
                pts_tr.append(p0 + (s / steps) * (p1 - p0))
                ts.append(tcur)
    p = np.array(pts_tr); t = np.array(ts)
    _, _, R_rot = waypoints_to_traj([(x, y) for x, y, _ in wp_3d], speed=0.80, hz=10.0)
    R_rot = np.resize(R_rot, (len(p), 3, 3))
    R = _assess_walk("t6_split_level", sb.build()[0], t, p, R_rot)
    s = R["summary"]
    # Both lower (~25 m2) and upper (~25 m2) rooms must be reachable (> 40 m2, traj_on_walk >= 0.85)
    ok = (s["floor"]["reachable_m2"] >= 40.0) and (s["floor"]["traj_on_walk"] >= 0.85)
    return ok, dict(
        reachable_m2=s["floor"]["reachable_m2"],
        traj_on_walk=s["floor"]["traj_on_walk"],
        traj_on_stand=s["floor"]["traj_on_stand"],
        local_floor=s["floor"].get("local_floor", False),
        met_pct=s["met_pct"],
    )


def test_7_custom_s():
    """Custom spacing s = 0.04 m (g = 0.16 m, NOT a multiple of res = 0.10 m): check HTML overlay alignment!"""
    sb = _empty_room(12.0, 6.0, 3.0)

    wp = [(2.0, 3.0, 1.0), (10.0, 3.0, 1.0), (2.0, 3.0)]
    R = _run_sim("t7_custom_s", sb, wp, s_req=0.04, g=0.16)
    qa = report.analysis(R)
    import base64, zlib
    raw = zlib.decompress(base64.b64decode(qa["b64"]))
    n = qa["w"] * qa["h"]
    lay = np.frombuffer(raw, dtype="<u2", count=len(qa["rows"]) * n).reshape(len(qa["rows"]), qa["h"], qa["w"])
    # Wall layer is row 0; convert painted pixels back to world x and compare with true wall x in [0, 12]!
    wall_px = (lay[0] & 7) > 0
    # Image rows are flipped y; columns are x: x = (col + gl[0] + 0.5) * res
    _, cols = np.nonzero(wall_px)
    F = R["F"]
    wx = (cols + F["gl"][0] + 0.5) * F["res"]
    x_min_painted, x_max_painted = float(wx.min()), float(wx.max())
    # True walls sit at x = 0.2 and x = 11.8! If kk=round(0.16/0.10)=2 bug exists, x_max drifts to ~14.7 m!
    drift = max(abs(x_min_painted - 0.1), abs(x_max_painted - 11.9))
    # at most one 0.16 m patch of drift (the old kk rounding bug drifted ~2.8 m)
    ok = (drift <= R["B"]["store"].g + 1e-9) and (abs(R["summary"]["s_req_m"] - 0.04) < 1e-6)
    return ok, dict(
        g=R["B"]["store"].g,
        painted_x_range=[round(x_min_painted, 2), round(x_max_painted, 2)],
        true_x_range=[0.1, 11.9],
        overlay_drift_m=round(drift, 2),
        met_pct=R["summary"]["met_pct"],
    )


def test_8_zero_deficit_and_cramped():
    """Tiny thoroughly scanned room (very high coverage) + tight 0.65 m corridor (tests seed & eroded)."""
    # Small room 3.2 x 3.2 m + tight 0.65 m hallway connecting to a 2.5 x 2.5 m closet
    H = 2.6
    sb = _empty_room(8.0, 3.4, H)
    # Partition creating a tight 0.70 m doorway/corridor (y in [1.35, 2.05]) between x=3.4 and x=5.0
    sb.add_box(3.4, 5.0, 0.2, 1.35, 0.0, H, GT_WALL)
    sb.add_box(3.4, 5.0, 2.05, 3.2, 0.0, H, GT_WALL)

    # Walk thoroughly through BOTH rooms and through the tight 0.70 m hallway
    wp = [(1.2, 1.7, 2.0), (2.4, 1.7, 2.0), (2.4, 2.3, 1.0), (1.2, 1.1, 1.0), (2.4, 1.7),
          (4.2, 1.7, 1.0), (6.4, 1.7, 2.0), (6.4, 2.3, 1.5), (6.4, 1.1, 1.5), (6.4, 1.7)]
    R = _run_sim("t8_cramped", sb, wp, speed=0.50)
    s = R["summary"]
    # Verify HTML generation succeeds cleanly even with 0 or very few actions!
    tmp_html = ROOT / "out" / "t8_cramped_check.html"
    report.to_html(R, tmp_html)
    html_ok = tmp_html.exists() and tmp_html.stat().st_size > 10_000
    tmp_html.unlink(missing_ok=True)
    # Explicitly test the tight 0.70 m hallway (x in [3.4, 5.0], y in [1.35, 2.05]):
    # walkable reach must pass through it connecting both rooms, while C-space stand_reach
    # (0.50 m body -> >= 0.25 m clearance from walls) remains narrow/valid along the centerline.
    F = R["F"]
    res, gl = F["res"], F["gl"]
    ix0, ix1 = int(round(3.5 / res)) - gl[0], int(round(4.9 / res)) - gl[0]
    iy0, iy1 = int(round(1.35 / res)) - gl[1], int(round(2.05 / res)) - gl[1]
    hall_reach = F["reach"][max(ix0, 0):ix1, max(iy0, 0):iy1]
    hall_connected = bool(hall_reach.size > 0 and hall_reach.any(axis=1).all())
    hall_stand = F["stand_reach"][max(ix0, 0):ix1, max(iy0, 0):iy1]
    hall_stand_connected = bool(hall_stand.size > 0 and hall_stand.any(axis=1).all())
    # Both rooms were walked: cut_off_m2 should be ~0, reachable should cover both rooms (> 10 m2)
    ok = (html_ok and hall_connected and hall_stand_connected and (s["floor"]["cut_off_m2"] < 0.5)
          and (s["floor"]["reachable_m2"] >= 10.0) and (s["met_pct"] >= 85.0))
    return ok, dict(
        met_pct=s["met_pct"],
        reachable_m2=s["floor"]["reachable_m2"],
        standable_m2=s["floor"]["standable_m2"],
        hall_connected=hall_connected,
        hall_stand_connected=hall_stand_connected,
        cut_off_m2=s["floor"]["cut_off_m2"],
        actions=s["actions"],
        html_ok=html_ok,
    )


def test_9_very_high_hall():
    """Very tall industrial/atrium hall (H = 7.2 m, above old hardcoded floor_z + 6.0 m crop!)."""
    sb = _empty_room(10.0, 8.0, 7.2)

    wp = [(2.0, 2.0, 1.0), (8.0, 2.0, 1.0), (8.0, 6.0, 1.0), (2.0, 6.0, 1.0), (2.0, 2.0)]
    R = _run_sim("t9_tall_hall_7.2m", sb, wp)
    s = R["summary"]
    ceil_m2 = s["by_class"]["ceiling"]["m2"]
    ok = (ceil_m2 >= 45.0) and (s["by_class"]["wall"]["m2"] >= 200.0)
    return ok, dict(
        ceiling_m2=ceil_m2,
        wall_m2=s["by_class"]["wall"]["m2"],
        beyond_m2=s["deficit_by_kind"]["beyond"],
        met_pct=s["met_pct"],
    )


def _room(sb, y0, y1, label):
    """Floor, ceiling and side walls of a room x in [0, 8], y in [y0, y1], 3 m high."""
    H = 3.0
    lab = dict(f=GT_FLOOR, c=GT_CEILING, w=GT_WALL) if label is None else dict(f=label, c=label, w=label)
    sb.add_box(0.0, 8.0, y0, y1, -0.15, 0.0, lab["f"])
    sb.add_box(0.0, 8.0, y0, y1, H, H + 0.15, lab["c"])
    sb.add_wall_y(0.0, 0.2, y0, y1, 0.0, H, (), lab["w"])
    sb.add_wall_y(7.8, 8.0, y0, y1, 0.0, H, (), lab["w"])


FURNITURE = [(2.8, 4.6, 2.4, 3.2, 0.75), (0.2, 0.8, 0.4, 1.8, 1.8), (6.2, 7.8, 0.2, 0.8, 1.2), (3.2, 4.8, 0.2, 0.6, 1.8)]
OTHER_FURNITURE = [(1.2, 2.8, 7.4, 8.2, 0.75), (5.2, 6.8, 9.4, 10.2, 0.75), (0.2, 1.4, 11.0, 11.6, 1.2), (7.2, 7.8, 8.4, 10.0, 1.8)]
PANE_Y = 5.9


def _behind_pane(name, mirrored):
    """A furnished room with a window (y = 5.9); behind the pane its mirror image, or the real room
    next door: same walls (same building grid), its own furniture. Nobody walks behind the pane."""
    sb = SceneBuilder()
    _room(sb, 0.0, PANE_Y, None)
    sb.add_wall_x(0.0, 0.2, 0.0, 8.0, 0.0, 3.0, (), GT_WALL)
    sb.add_wall_x(5.8, 6.0, 0.0, 8.0, 0.0, 3.0, [(0.6, 7.4, 0.60, 2.70)], GT_WALL)
    behind = GT_OUTSIDE if mirrored else None
    _room(sb, PANE_Y, 2 * PANE_Y, behind)
    sb.add_wall_x(11.6, 11.8, 0.0, 8.0, 0.0, 3.0, (), behind or GT_WALL)
    for x0, x1, y0, y1, h in FURNITURE:
        sb.add_box(x0, x1, y0, y1, 0.0, h, GT_WALL)
        if mirrored:
            sb.add_box(x0, x1, 2 * PANE_Y - y1, 2 * PANE_Y - y0, 0.0, h, GT_OUTSIDE)
    for x0, x1, y0, y1, h in () if mirrored else OTHER_FURNITURE:
        sb.add_box(x0, x1, y0, y1, 0.0, h, GT_WALL)
    wp = [(1.5, 1.6, 1.0), (5.6, 1.6, 1.0), (6.5, 4.8, 2.0), (4.0, 4.8, 2.0), (1.5, 4.8, 2.0), (1.5, 2.0)]
    R = _run_sim(name, sb, wp)
    s, Q = R["summary"], R["Q"]
    far = Q["centre"][:, 1] > PANE_Y + 0.4
    counted = R["graded"] & ~R["outside"]

    def m2(m):
        return round(float(Q["area"][m].sum()), 1)
    return dict(window_lines=s.get("window_lines", []), seen_behind_m2=m2(R["graded"] & far), counted_behind_m2=m2(counted & far),
                room_m2=m2(counted & ~far), places_behind=sum(a["kind"] != "closer" and a["xy"][1] > PANE_Y for a in R["actions"]),
                met_pct=s["met_pct"])


def test_10_mirrored_room():
    """A window pane mirrors the room: the scan holds a second room behind it, with floor and ceiling."""
    r = _behind_pane("t10_mirrored_room", True)
    L = r["window_lines"]
    ok = r["counted_behind_m2"] < 0.5 and r["places_behind"] == 0 and len(L) == 1 and abs(L[0]["offset_m"] - PANE_Y) <= 0.15
    return ok, r


def test_12_neighbour_behind_glass():
    """The real room next door, seen through the pane: same walls, other furniture. It must stay."""
    r = _behind_pane("t12_neighbour", False)
    ok = not r["window_lines"] and r["counted_behind_m2"] > 0.9 * r["seen_behind_m2"] > 0 and r["places_behind"] >= 1
    return ok, r


def test_11_twin_room():
    """Two real rooms of the same shape, wall to wall, joined by an open door; only one was entered."""
    sb = SceneBuilder()
    _room(sb, 0.0, 5.9, None)
    sb.add_wall_x(0.0, 0.2, 0.0, 8.0, 0.0, 3.0, (), GT_WALL)
    sb.add_wall_x(5.8, 6.0, 0.0, 8.0, 0.0, 3.0, [(3.4, 4.6, 0.0, 2.1)], GT_WALL)
    _room(sb, 5.9, 11.8, None)
    sb.add_wall_x(11.6, 11.8, 0.0, 8.0, 0.0, 3.0, (), GT_WALL)
    wp = [(1.5, 2.0, 1.0), (6.5, 2.0, 1.0), (6.5, 4.6, 1.0), (4.0, 4.8, 3.0), (1.5, 4.6, 1.0), (1.5, 2.0)]
    R = _run_sim("t11_twin_room", sb, wp)
    s, Q = R["summary"], R["Q"]
    counted = R["graded"] & ~R["outside"]
    twin = float(Q["area"][counted & (Q["centre"][:, 1] > 6.3)].sum())
    seen = float(Q["area"][R["graded"] & (Q["centre"][:, 1] > 6.3)].sum())
    places = [a for a in R["actions"] if a["xy"][1] > 6.0]
    ok = not s.get("window_lines", []) and twin > 0.9 * seen and seen > 20.0 and len(places) >= 1
    return ok, dict(window_lines=s.get("window_lines", []), twin_seen_m2=round(seen, 1), twin_counted_m2=round(twin, 1),
                    places_in_twin=len(places), met_pct=s["met_pct"])


TESTS = [
    ("1. ground_floor_window", test_1_ground_floor),
    ("2. low_ceiling_2.08m", test_2_low_ceiling),
    ("3. high_hall_5.20m", test_3_high_hall),
    ("4. rotated_45_deg", test_4_rotated_45),
    ("5. level_robot_0deg", test_5_level_robot),
    ("6. split_level_1.1m", test_6_split_level),
    ("7. custom_s_0.04m", test_7_custom_s),
    ("8. cramped_high_cov", test_8_zero_deficit_and_cramped),
    ("9. tall_hall_7.20m", test_9_very_high_hall),
    ("10. mirrored_room", test_10_mirrored_room),
    ("11. twin_room_open_door", test_11_twin_room),
    ("12. neighbour_behind_glass", test_12_neighbour_behind_glass),
]


def _run(i):
    name, fn = TESTS[i]
    ta = time.time()
    try:
        ok, info = fn()
        status = "PASS" if ok else "FAIL"
    except Exception as e:
        status, info = "ERROR", {"error": repr(e)}
    return name, dict(status=status, time_s=round(time.time() - ta, 1), **info)


def main(workers=6):
    from multiprocessing import Pool
    t0 = time.time()
    results = {}
    with Pool(workers) as p:
        for name, r in p.imap(_run, range(len(TESTS))):
            results[name] = r
            print(f"  [{r['status']:5s}] {name:24s} ({r['time_s']:4.1f}s) -> { {k: v for k, v in r.items() if k not in ('status', 'time_s')} }", flush=True)
    n_pass = sum(r["status"] == "PASS" for r in results.values())
    out = HERE / "edge_case_results.json"
    json.dump(dict(passed=n_pass, total=len(TESTS), elapsed_s=round(time.time() - t0, 1), tests=results),
              open(out, "w"), indent=1)
    print(f"\nSummary: {n_pass}/{len(TESTS)} passed ({time.time() - t0:.1f} s). Wrote {out}")


if __name__ == "__main__":
    main()
