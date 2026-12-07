"""Virtual 3D office-complex ground-truth benchmark for scanq (Phase 2).

    python experiments/sim_scan.py

Builds a furnished multi-room 3D office wing (18 m x 12 m x 3.0 m) with exact per-triangle
semantic ground truth (walls, floor, ceiling, tilted soffit/wall, desks, low chairs/tables,
cabinets, windows + exterior facades, narrow 0.65 m nook, and a closed room).

Simulates the 3DMakerpro Raven (Vanjee WLR-722Z: 16 rings, 2.66 deg spacing, -0.2..+40.2 deg
sensor FOV, 10 Hz, realistic handheld tilt & range noise, r_min = 0.50 m) via Open3D
RaycastingScene, then evaluates four ground-truth metrics:
  1. True mesh coverage vs scanq strict 0-gap estimate (flat vs tilted vs edges).
  2. Presumed-wall accuracy against true furniture-occluded wall area.
  3. 3D standpoint & path collision feasibility against true 3D furniture mesh
     (comparing legacy BAND=(0.6,2.0)+opening vs Phase 1 BAND=(0.3,2.0)+eroded C-space).
  4. Closed-loop virtual rescan: walks C-space paths to top priority standpoints, merges
     Pass 2 into Pass 1, and compares predicted gain vs scanq actual vs true mesh gain.

Outputs:
  experiments/sim_office_results.json
  out/virtual_office/scanq/{quality.json, scan_check.html}          (Pass 1)
  out/virtual_office_pass2/scanq/{quality.json, scan_check.html}    (Pass 1 + Pass 2)
  figures/sim_office_eval.png
"""
from collections import deque
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from scanq import assess as A, grid, io as sq_io, plan, quality, report, sensor  # noqa: E402
from scanq.store import PatchStore  # noqa: E402

# Ground-truth semantic labels per mesh triangle
GT_WALL = 0
GT_FLOOR = 1
GT_CEILING = 2
GT_TILTED = 3
GT_FURNITURE = 4
GT_OUTSIDE = 5
GT_CLOSED = 6
GT_NAMES = ("wall", "floor", "ceiling", "tilted", "furniture", "outside", "closed")


class SceneBuilder:
    """Builds a watertight-ish multi-room architectural mesh with per-triangle semantic labels."""
    def __init__(self):
        self.verts = []
        self.tris = []
        self.labels = []
        self.boxes = []          # (lo, hi, label) for fast exact 3D AABB collision checks

    def add_mesh(self, mesh, label, record_box=True):
        v = np.asarray(mesh.vertices, dtype=np.float64)
        t = np.asarray(mesh.triangles, dtype=np.int64)
        off = sum(len(x) for x in self.verts)
        self.verts.append(v)
        self.tris.append(t + off)
        self.labels.append(np.full(len(t), label, np.int32))
        if record_box and len(v):
            self.boxes.append((v.min(0), v.max(0), label))

    def add_box(self, x0, x1, y0, y1, z0, z1, label):
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        if dx <= 1e-6 or dy <= 1e-6 or dz <= 1e-6:
            return
        m = o3d.geometry.TriangleMesh.create_box(dx, dy, dz)
        m.translate([x0, y0, z0])
        self.add_mesh(m, label, record_box=True)

    def add_wall_x(self, y0, y1, x0, x1, z0, z1, openings=(), label=GT_WALL):
        """Wall spanning [x0, x1] with thickness [y0, y1], supporting door/window openings (xa, xb, za, zb)."""
        xs = sorted({x0, x1} | {v for op in openings for v in (op[0], op[1]) if x0 < v < x1})
        for xa, xb in zip(xs[:-1], xs[1:]):
            xm = 0.5 * (xa + xb)
            hits = [(za, zb) for oa, ob, za, zb in openings if oa - 1e-6 <= xm <= ob + 1e-6]
            if not hits:
                self.add_box(xa, xb, y0, y1, z0, z1, label)
            else:
                zcur = z0
                for za, zb in sorted(hits):
                    if za > zcur + 1e-4:
                        self.add_box(xa, xb, y0, y1, zcur, za, label)
                    zcur = max(zcur, zb)
                if z1 > zcur + 1e-4:
                    self.add_box(xa, xb, y0, y1, zcur, z1, label)

    def add_wall_y(self, x0, x1, y0, y1, z0, z1, openings=(), label=GT_WALL):
        """Wall spanning [y0, y1] with thickness [x0, x1], supporting openings (ya, yb, za, zb)."""
        ys = sorted({y0, y1} | {v for op in openings for v in (op[0], op[1]) if y0 < v < y1})
        for ya, yb in zip(ys[:-1], ys[1:]):
            ym = 0.5 * (ya + yb)
            hits = [(za, zb) for oa, ob, za, zb in openings if oa - 1e-6 <= ym <= ob + 1e-6]
            if not hits:
                self.add_box(x0, x1, ya, yb, z0, z1, label)
            else:
                zcur = z0
                for za, zb in sorted(hits):
                    if za > zcur + 1e-4:
                        self.add_box(x0, x1, ya, yb, zcur, za, label)
                    zcur = max(zcur, zb)
                if z1 > zcur + 1e-4:
                    self.add_box(x0, x1, ya, yb, zcur, z1, label)

    def add_prism_y(self, pts_xz, y0, y1, label):
        """Extrude a 2D polygon in (x, z) along y in [y0, y1] (for sloped soffits/walls)."""
        n = len(pts_xz)
        v = np.zeros((2 * n, 3), np.float64)
        for i, (x, z) in enumerate(pts_xz):
            v[i] = [x, y0, z]
            v[n + i] = [x, y1, z]
        tris = []
        for i in range(1, n - 1):
            tris.append([0, i, i + 1])
            tris.append([n, n + i + 1, n + i])
        for i in range(n):
            j = (i + 1) % n
            tris.append([i, j, n + j])
            tris.append([i, n + j, n + i])
        m = o3d.geometry.TriangleMesh()
        m.vertices = o3d.utility.Vector3dVector(v)
        m.triangles = o3d.utility.Vector3iVector(np.array(tris, np.int32))
        self.add_mesh(m, label, record_box=True)

    def add_desk(self, x0, x1, y0, y1, h=0.75):
        # Tabletop + 4 legs
        self.add_box(x0, x1, y0, y1, h - 0.04, h, GT_FURNITURE)
        lw = 0.06
        for lx in (x0, x1 - lw):
            for ly in (y0, y1 - lw):
                self.add_box(lx, lx + lw, ly, ly + lw, 0.0, h - 0.04, GT_FURNITURE)

    def add_chair(self, cx, cy, facing="N"):
        """Office chair: seat at 0.45 m (below legacy 0.6 m band!), backrest at 0.45..0.92 m."""
        s = 0.24
        self.add_box(cx - s, cx + s, cy - s, cy + s, 0.41, 0.46, GT_FURNITURE)
        self.add_box(cx - 0.05, cx + 0.05, cy - 0.05, cy + 0.05, 0.0, 0.41, GT_FURNITURE)
        self.add_box(cx - 0.20, cx + 0.20, cy - 0.04, cy + 0.04, 0.0, 0.06, GT_FURNITURE)
        self.add_box(cx - 0.04, cx + 0.04, cy - 0.20, cy + 0.20, 0.0, 0.06, GT_FURNITURE)
        if facing == "N":
            self.add_box(cx - s, cx + s, cy - s, cy - s + 0.05, 0.46, 0.92, GT_FURNITURE)
        elif facing == "S":
            self.add_box(cx - s, cx + s, cy + s - 0.05, cy + s, 0.46, 0.92, GT_FURNITURE)
        elif facing == "E":
            self.add_box(cx - s, cx - s + 0.05, cy - s, cy + s, 0.46, 0.92, GT_FURNITURE)
        else:
            self.add_box(cx + s - 0.05, cx + s, cy - s, cy + s, 0.46, 0.92, GT_FURNITURE)

    def build(self):
        V = np.vstack(self.verts)
        T = np.vstack(self.tris)
        L = np.concatenate(self.labels)
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(V)
        mesh.triangles = o3d.utility.Vector3iVector(T.astype(np.int32))
        mesh.compute_triangle_normals()
        return mesh, V, T, L, self.boxes


def build_office_complex():
    """18 m x 12 m x 3.0 m furnished office wing with 6 rooms, corridor, tilted surfaces, windows."""
    sb = SceneBuilder()
    H = 3.0
    t = 0.20

    # Main building floor & ceiling (excluding closed room S3 labeled GT_CLOSED so observable truth is exact)
    # Observable interior: x in [0, 18], y in [4.8, 12.0] and x in [0, 12.0], y in [0, 4.8]
    sb.add_box(0.0, 18.0, 4.8, 12.0, -0.15, 0.0, GT_FLOOR)
    sb.add_box(0.0, 12.0, 0.0, 4.8, -0.15, 0.0, GT_FLOOR)
    sb.add_box(12.0, 18.0, 0.0, 4.8, -0.15, 0.0, GT_CLOSED)

    sb.add_box(0.0, 18.0, 4.8, 12.0, H, H + 0.15, GT_CEILING)
    sb.add_box(0.0, 12.0, 0.0, 4.8, H, H + 0.15, GT_CEILING)
    sb.add_box(12.0, 18.0, 0.0, 4.8, H, H + 0.15, GT_CLOSED)

    # Outer walls with 2nd-floor windows (sill 0.9 m, top 2.3 m)
    north_wins = [(1.2, 4.6, 0.9, 2.3), (7.0, 10.6, 0.9, 2.3), (13.0, 16.6, 0.9, 2.3)]
    south_wins = [(1.2, 4.6, 0.9, 2.3), (7.0, 10.6, 0.9, 2.3)]
    sb.add_wall_x(11.8, 12.0, 0.0, 18.0, 0.0, H, north_wins, GT_WALL)
    sb.add_wall_x(0.0, 0.2, 0.0, 12.0, 0.0, H, south_wins, GT_WALL)
    sb.add_wall_x(0.0, 0.2, 12.0, 18.0, 0.0, H, (), GT_CLOSED)
    sb.add_wall_y(0.0, t, 0.0, 12.0, 0.0, H, (), GT_WALL)
    sb.add_wall_y(17.8, 18.0, 4.8, 12.0, 0.0, H, (), GT_WALL)
    sb.add_wall_y(17.8, 18.0, 0.0, 4.8, 0.0, H, (), GT_CLOSED)

    # Corridor walls (y = 7.2 north side, y = 4.8 south side) with 1.1 m open doorways (h = 2.15 m)
    north_doors = [(2.2, 3.3, 0.0, 2.15), (8.2, 9.3, 0.0, 2.15), (13.5, 14.6, 0.0, 2.15)]
    south_doors = [(2.2, 3.3, 0.0, 2.15), (8.2, 9.3, 0.0, 2.15)]   # S3 has NO open door (closed room)
    sb.add_wall_x(7.2, 7.2 + t, 0.2, 17.8, 0.0, H, north_doors, GT_WALL)
    sb.add_wall_x(4.8 - t, 4.8, 0.2, 17.8, 0.0, H, south_doors, GT_WALL)

    # Interior partition walls between rooms (x = 5.8..6.0, x = 11.8..12.0)
    sb.add_wall_y(5.8, 6.0, 7.2 + t, 11.8, 0.0, H, (), GT_WALL)
    sb.add_wall_y(11.8, 12.0, 7.2 + t, 11.8, 0.0, H, (), GT_WALL)
    sb.add_wall_y(5.8, 6.0, 0.2, 4.8 - t, 0.0, H, (), GT_WALL)
    sb.add_wall_y(11.8, 12.0, 0.2, 4.8 - t, 0.0, H, (), GT_WALL)

    # Sloped architectural soffit at corridor east end (x in [15.8, 17.8], slopes z=3.0 -> 2.0, 26.6 deg)
    # and a 35 deg angled decorative soffit in the west corridor (x in [0.2, 1.8]) -> tests tilted surfaces!
    sb.add_prism_y([(15.8, 3.0), (17.8, 3.0), (17.8, 2.0)], 4.8, 7.2, GT_TILTED)
    sb.add_prism_y([(0.2, 3.0), (1.8, 3.0), (0.2, 1.9)], 4.8, 7.2, GT_TILTED)

    # Exterior facades seen through 2nd-floor windows (NO floor at z=0 outside -> tests floor-support filter!)
    sb.add_box(-2.0, 20.0, 16.2, 16.5, -2.5, 6.0, GT_OUTSIDE)
    sb.add_box(-2.0, 20.0, -4.5, -4.2, -2.5, 6.0, GT_OUTSIDE)

    # --- Furniture & obstacles ---
    # Room N1 (x in [0.2, 5.8], y in [7.4, 11.8]) — thoroughly scanned office
    sb.add_desk(0.4, 2.0, 10.6, 11.4, h=0.75)
    sb.add_chair(1.2, 10.1, facing="N")
    sb.add_desk(3.8, 5.4, 10.6, 11.4, h=0.75)
    sb.add_chair(4.6, 10.1, facing="N")
    # Low bookshelf against west wall -> ground truth for presumed wall behind furniture!
    sb.add_box(0.22, 0.65, 7.8, 9.8, 0.0, 1.15, GT_FURNITURE)
    # Low filing cabinet against east wall
    sb.add_box(5.30, 5.78, 7.8, 9.4, 0.0, 1.10, GT_FURNITURE)

    # Room N2 (x in [6.0, 11.8], y in [7.4, 11.8]) — conference room (entered partway in Pass 1)
    sb.add_desk(7.6, 10.2, 9.2, 10.3, h=0.75)
    for cx in (8.1, 8.9, 9.7):
        sb.add_chair(cx, 8.85, facing="N")
        sb.add_chair(cx, 10.65, facing="S")
    sb.add_box(11.30, 11.78, 8.4, 10.8, 0.0, 0.95, GT_FURNITURE)  # credenza along east wall

    # Room N3 (x in [12.0, 17.8], y in [7.4, 11.8]) — open door, NEVER entered in Pass 1
    sb.add_desk(12.6, 14.2, 10.6, 11.4, h=0.75)
    sb.add_chair(13.4, 10.1, facing="N")
    sb.add_desk(15.6, 17.2, 10.6, 11.4, h=0.75)
    sb.add_chair(16.4, 10.1, facing="N")
    sb.add_box(17.30, 17.78, 8.0, 9.8, 0.0, 1.20, GT_FURNITURE)

    # Room S1 (x in [0.2, 5.8], y in [0.2, 4.6]) — office with low coffee table + narrow 0.65 m nook
    sb.add_desk(0.4, 2.0, 0.6, 1.4, h=0.75)
    sb.add_chair(1.2, 1.9, facing="S")
    # Low coffee table (0.42 m high — invisible to old 0.60 m band, caught by new 0.30 m band!)
    sb.add_box(3.3, 4.4, 2.2, 3.0, 0.0, 0.42, GT_FURNITURE)
    sb.add_chair(3.85, 3.35, facing="S")
    # Narrow 0.65 m storage nook along east wall (tests r_min = 0.50 m / min scannable width!)
    sb.add_wall_y(4.95, 5.15, 0.2, 2.2, 0.0, H, (), GT_WALL)
    # Low cabinet along west wall
    sb.add_box(0.22, 0.65, 2.5, 4.1, 0.0, 1.05, GT_FURNITURE)

    # Room S2 (x in [6.0, 11.8], y in [0.2, 4.6]) — open door, walked past in corridor, NEVER entered!
    sb.add_desk(6.5, 8.1, 0.6, 1.4, h=0.75)
    sb.add_chair(7.3, 1.9, facing="S")
    sb.add_desk(9.6, 11.2, 0.6, 1.4, h=0.75)
    sb.add_chair(10.4, 1.9, facing="S")
    sb.add_box(11.30, 11.78, 2.2, 3.8, 0.0, 1.10, GT_FURNITURE)

    return sb.build()


def waypoints_to_traj(waypoints, speed=0.85, hz=10.0, sensor_h=1.55, tilt_deg=54.0):
    """Turn 2D waypoints [(x, y), ...] or [(x, y, dwell_s), ...] into 10 Hz sensor poses (pos, R)."""
    pts, times = [], []
    t = 0.0
    for i, wp in enumerate(waypoints):
        x, y = float(wp[0]), float(wp[1])
        dwell = float(wp[2]) if len(wp) > 2 else 0.0
        if i > 0:
            x0, y0 = pts[-1][0], pts[-1][1]
            dist = math.hypot(x - x0, y - y0)
            steps = max(1, int(round(dist / speed * hz)))
            for s in range(1, steps + 1):
                u = s / steps
                t += 1.0 / hz
                pts.append([x0 + u * (x - x0), y0 + u * (y - y0), sensor_h])
                times.append(t)
        else:
            pts.append([x, y, sensor_h])
            times.append(t)
        if dwell > 0:
            for _ in range(int(round(dwell * hz))):
                t += 1.0 / hz
                pts.append([x, y, sensor_h])
                times.append(t)
    P = np.array(pts, np.float64)
    T = np.array(times, np.float64)
    # Realistic walking orientation: yaw follows heading (slow pan during dwell), handheld tilt ~32 deg
    R = np.zeros((len(P), 3, 3), np.float64)
    yaw = 0.0
    for i in range(len(P)):
        if i + 1 < len(P):
            dx, dy = P[i + 1, 0] - P[i, 0], P[i + 1, 1] - P[i, 1]
            if math.hypot(dx, dy) > 1e-3:
                yaw = math.atan2(dy, dx)
            else:
                yaw += 0.15  # gentle scan pan while dwelling at a standpoint
        # Handheld tilt with gentle walking sway (matches real institutGesamt tilt: med ~58 deg, el [-48, +74] deg)
        pitch = math.radians(tilt_deg + 10.0 * math.sin(1.7 * T[i]))
        roll = math.radians(8.0 * math.sin(2.3 * T[i] + 0.5))
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        R[i] = Rz @ Ry @ Rx
    return T, P, R


def raven_ray_dirs(n_az=300, n_rings=16, el_lo=-0.2, el_hi=40.2):
    """Unit ray directions in the Vanjee WLR-722Z sensor frame (16 rings x 300 az = 4,800 rays/sweep)."""
    els = np.radians(np.linspace(el_lo, el_hi, n_rings))
    azs = np.linspace(0.0, 2.0 * np.pi, n_az, endpoint=False)
    E, A_ = np.meshgrid(els, azs, indexing="ij")
    dirs = np.stack([np.cos(E) * np.cos(A_), np.cos(E) * np.sin(A_), np.sin(E)], axis=-1).reshape(-1, 3)
    return dirs.astype(np.float32)


def simulate_walk(rc_scene, traj_t, traj_pos, traj_R, spec=sensor.RAVEN, noise_m=0.005, seed=42):
    """Cast Raven 16-ring sweeps along the trajectory; return sweeps + hit triangle IDs + all points."""
    rng = np.random.default_rng(seed)
    base_dirs = raven_ray_dirs()
    n_rays = len(base_dirs)
    sweeps_out = []
    all_pts = []
    all_tids = []
    for i in range(len(traj_pos)):
        # Slight azimuth phase offset per sweep (spinning rotor)
        phi = (i * 0.37) % (2.0 * np.pi)
        cp, sp = math.cos(phi), math.sin(phi)
        R_spin = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]], np.float32)
        Rw = traj_R[i].astype(np.float32) @ R_spin
        dirs_w = base_dirs @ Rw.T
        orig = np.broadcast_to(traj_pos[i].astype(np.float32), (n_rays, 3))
        rays = o3d.core.Tensor(np.hstack([orig, dirs_w]), dtype=o3d.core.Dtype.Float32)
        ans = rc_scene.cast_rays(rays)
        t_hit = ans["t_hit"].numpy()
        prim = ans["primitive_ids"].numpy()
        ok = np.isfinite(t_hit) & (t_hit >= spec.r_min) & (t_hit <= spec.max_range)
        if not ok.any():
            continue
        r = t_hit[ok].astype(np.float64) + rng.normal(0.0, noise_m, int(ok.sum()))
        r = np.clip(r, spec.r_min, spec.max_range)
        world = traj_pos[i][None, :] + dirs_w[ok].astype(np.float64) * r[:, None]
        pos_arr = np.broadcast_to(traj_pos[i], world.shape).copy()
        sweeps_out.append((float(traj_t[i]), world, pos_arr, r))
        all_pts.append(world.astype(np.float32))
        all_tids.append(prim[ok].astype(np.int32))
    return sweeps_out, np.vstack(all_pts), np.concatenate(all_tids)


def build_scanq_state(name, sweeps, traj_t, traj_pos, res=0.10, g=0.20, nb=8, max_range=15.0, into=None):
    """Feed simulated sweeps into OctoMap + PatchStore (same dict structure as scanq.build)."""
    import octomap
    if into is None:
        lo = traj_pos.min(0) - np.array([max_range, max_range, 4.0])
        hi = traj_pos.max(0) + np.array([max_range, max_range, 6.0])
        store = PatchStore(lo, hi, g, nb)
        tree = octomap.OcTree(res)
        el_hist = np.zeros(180, np.int64)
        prev_t = np.zeros(0); prev_pos = np.zeros((0, 3))
    else:
        tree = into["tree"]
        store = into["store"]
        el_hist = into["el_hist"].copy()
        prev_t = into["traj_t"]; prev_pos = into["traj"]
    n_pts = 0
    for trel, world, pos, r in sweeps:
        sq_io.insert_octree(tree, world, pos, chunks=1)
        store.add(world, pos, r)
        el = np.degrees(np.arcsin(np.clip((world[:, 2] - pos[:, 2]) / r, -1, 1)))
        el_hist += np.bincount(np.clip((el + 90).astype(int), 0, 179), minlength=180)
        n_pts += len(world)
    tree.updateInnerOccupancy()
    all_pos = np.vstack([prev_pos, traj_pos]) if len(prev_pos) else traj_pos
    all_t = np.concatenate([prev_t, traj_t + (prev_t[-1] + 1.0 if len(prev_t) else 0.0)]) if len(prev_t) else traj_t
    return dict(scan=name, tree=tree, store=store, res=res, max_range=max_range,
                traj_t=all_t, traj=all_pos, traj_full=all_pos, el_hist=el_hist,
                n_sweep=len(sweeps), n_pts=n_pts, timing=dict())


def _tri_lattice(a, b, c, n, h):
    """Regular h-spaced lattice of points inside triangle (a, b, c) with unit normal n."""
    e1 = b - a
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    P2 = np.array([[0.0, 0.0], [(b - a) @ e1, (b - a) @ e2], [(c - a) @ e1, (c - a) @ e2]])
    lo, hi = P2.min(0), P2.max(0)
    su = np.arange(lo[0] + h / 2, hi[0], h)
    sv = np.arange(lo[1] + h / 2, hi[1], h)
    cen = ((a + b + c) / 3.0)[None]
    if not len(su) or not len(sv):
        return cen
    U, W = np.meshgrid(su, sv, indexing="ij")
    q = np.stack([U.ravel(), W.ravel()], 1)
    d = P2[1:] - P2[0]
    det = d[0, 0] * d[1, 1] - d[1, 0] * d[0, 1]
    l1 = (q[:, 0] * d[1, 1] - d[1, 0] * q[:, 1]) / det
    l2 = (d[0, 0] * q[:, 1] - q[:, 0] * d[0, 1]) / det
    q = q[(l1 >= -1e-9) & (l2 >= -1e-9) & (l1 + l2 <= 1 + 1e-9)]
    if not len(q):
        return cen
    return a + q[:, :1] * e1 + q[:, 1:] * e2


def sample_gt_building(V, T, L, spacing=0.04, boxes=None, lattice=False):
    """Dense ground-truth samples on every physically exposed interior building surface.

    Default: uniform random samples at one per spacing^2 (area-weighted coverage shares).
    lattice=True: a regular spacing-h lattice in every triangle, so any surface point is within
    about h of a sample; used for per-patch WORST-CASE distances, where random samples (or a
    coarse lattice) would hide holes between samples."""
    v0, v1, v2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    nrm = cross / np.maximum(2.0 * area[:, None], 1e-12)
    ctr = (v0 + v1 + v2) / 3.0

    # Keep only interior-facing surfaces inside the observable wing
    interior = (
        np.isin(L, (GT_WALL, GT_FLOOR, GT_CEILING, GT_TILTED))
        & (ctr[:, 0] > 0.15) & (ctr[:, 0] < 17.85)
        & (ctr[:, 1] > 0.15) & (ctr[:, 1] < 11.85)
        & (ctr[:, 2] > -0.02) & (ctr[:, 2] < 3.02)
        # Drop closed-room S3 faces (x > 11.95 and y < 4.75)
        & ~((ctr[:, 0] > 11.95) & (ctr[:, 1] < 4.75))
    )
    # Drop downward-facing floor undersides, upward-facing ceiling tops, and interior wall caps inside slabs
    interior &= ~((L == GT_FLOOR) & (nrm[:, 2] < 0.5))
    interior &= ~((L == GT_CEILING) & (nrm[:, 2] > -0.5))
    interior &= ~((L == GT_WALL) & (np.abs(nrm[:, 2]) > 0.5))
    # Keep ONLY the visible downward-sloped interior faces of the soffit prisms (drop hidden top, back & end-caps)
    interior &= ~((L == GT_TILTED) & ((nrm[:, 2] > -0.15) | (nrm[:, 2] < -0.95)))
    # Drop ceiling/end-wall triangles buried behind the solid soffit prisms (physically un-hittable)
    in_cor_y = (ctr[:, 1] > 4.75) & (ctr[:, 1] < 7.25)
    interior &= ~((L == GT_CEILING) & in_cor_y & ((ctr[:, 0] < 1.8) | (ctr[:, 0] > 15.8)))
    interior &= ~((L == GT_WALL) & in_cor_y & (((ctr[:, 0] < 0.25) & (ctr[:, 2] > 1.9)) | ((ctr[:, 0] > 17.75) & (ctr[:, 2] > 2.0))))

    rng = np.random.default_rng(123)
    pts_list, lbl_list, area_list, nrm_list = [], [], [], []
    cell_a = spacing * spacing
    for ti in np.flatnonzero(interior):
        a = area[ti]
        if lattice:
            p = _tri_lattice(v0[ti], v1[ti], v2[ti], nrm[ti], spacing)
            n = len(p)
        else:
            n = max(1, int(round(a / cell_a)))
            u = np.sqrt(rng.random(n))
            v = rng.random(n)
            p = (1.0 - u)[:, None] * v0[ti] + (u * (1.0 - v))[:, None] * v1[ti] + (u * v)[:, None] * v2[ti]
        pts_list.append(p)
        lbl_list.append(np.full(n, L[ti], np.int32))
        area_list.append(np.full(n, a / n, np.float64))
        nrm_list.append(np.broadcast_to(nrm[ti], (n, 3)))
    pts = np.vstack(pts_list)
    lbl = np.concatenate(lbl_list)
    ar = np.concatenate(area_list)
    nm = np.vstack(nrm_list)

    # Drop any sample whose front side (p + 2 cm * normal) is buried inside a solid wall/slab/soffit/furniture
    # or outside the building envelope (eliminates floor/ceiling strips buried under 20 cm walls,
    # floor directly underneath solid floor-resting cabinets, and hidden wall-wall junction faces).
    if boxes is not None:
        probe = pts + 0.02 * nm
        buried = ((probe[:, 0] < 0.0) | (probe[:, 0] > 18.0)
                  | (probe[:, 1] < 0.0) | (probe[:, 1] > 12.0)
                  | (probe[:, 2] < 0.0) | (probe[:, 2] > 3.0)
                  # closed room S3 and its north wall (y < 4.80). Not 4.82: the corridor face of
                  # that wall (y = 4.80) has its probe at exactly 4.82, so rounding dropped it
                  | ((probe[:, 0] > 11.98) & (probe[:, 1] < 4.80 - 1e-4)))
        for lo, hi, bl in boxes:
            if bl in (GT_WALL, GT_FLOOR, GT_CEILING, GT_CLOSED, GT_FURNITURE):
                buried |= ((probe >= lo + 1e-4) & (probe <= hi - 1e-4)).all(1)
        in_cor = (probe[:, 1] > 4.8) & (probe[:, 1] < 7.2)
        buried |= in_cor & (probe[:, 0] > 15.8) & (probe[:, 0] < 17.8) & (probe[:, 2] > 3.0 - 0.5 * (probe[:, 0] - 15.8) + 0.005)
        buried |= in_cor & (probe[:, 0] > 0.2) & (probe[:, 0] < 1.8) & (probe[:, 2] > 1.9 + (1.1 / 1.6) * (probe[:, 0] - 0.2) + 0.005)
        on_outer_wall = (probe[:, 0] < 0.20) | (probe[:, 0] > 17.80) | (probe[:, 1] < 0.20) | (probe[:, 1] > 11.80)
        buried |= np.isin(lbl, (GT_FLOOR, GT_CEILING)) & on_outer_wall
        keep = ~buried
        pts, lbl, ar, nm = pts[keep], lbl[keep], ar[keep], nm[keep]
    return pts, lbl, ar, nm


BUILDING_GT_LABELS = (GT_WALL, GT_FLOOR, GT_CEILING, GT_TILTED)


def filter_building_scan_pts(scan_pts, scan_tids, mesh_labels):
    """Keep only simulated LiDAR hits that actually struck building surfaces (excludes furniture/outside)."""
    m = np.isin(mesh_labels[scan_tids], BUILDING_GT_LABELS)
    return scan_pts[m]


GT_BEHIND_TOL = 0.05        # m: a hit further than this behind a GT surface's plane lies on another face


def same_side_dist(scan_pts, gt_pts, gt_nrm, r_max=0.30, k=32, behind=GT_BEHIND_TOL, chunk=100_000):
    """Distance from each GT sample to the nearest scan point that lies in front of the sample's
    surface (or at most `behind` behind its plane; gt_nrm points into the free side).

    Plain nearest-neighbour distance matches an unscanned wall face to hits on the other face of
    the same 20 cm wall, which shows up as a jump at ~20 cm. Points closer than any such far-face
    hit are always among the k nearest, so distances below the wall thickness are exact; beyond
    r_max, or when the k nearest are all behind, the distance is returned as inf (only thresholds
    up to 0.20 m are evaluated)."""
    tree = cKDTree(scan_pts)
    out = np.full(len(gt_pts), np.inf)
    for a in range(0, len(gt_pts), chunk):
        q, n = gt_pts[a:a + chunk], gt_nrm[a:a + chunk]
        d, j = tree.query(q, k=k, distance_upper_bound=r_max, workers=-1)
        ok = np.isfinite(d)
        jj = np.where(ok, j, 0)
        off = np.einsum("nkd,nd->nk", scan_pts[jj] - q[:, None, :], n)
        out[a:a + chunk] = np.where(ok & (off >= -behind), d, np.inf).min(1)
    return out


def eval_gt_coverage(gt_pts, gt_lbl, gt_area, scan_pts, s_req=0.05, *, gt_nrm):
    """Exact ground-truth coverage: distance from each true building point to the nearest building
    scan point on the same side of the surface (same_side_dist).

    Mathematical guarantee of a strict s x s cell grid (FILL_OK=1.0):
      - Every surface point lies inside an occupied s x s cell, so its distance to the
        nearest sample is <= sqrt(2) * s (= 7.07 cm for s = 5 cm) on axis-aligned surfaces
        (worst-case empty circle diameter <= 2*sqrt(2)*s = 14.1 cm when samples sit at
        opposite corners of 4 adjacent cells).
    We report both <= s (5.0 cm) and <= sqrt(2)*s (7.07 cm).
    """
    dist = same_side_dist(np.asarray(scan_pts, np.float64), gt_pts, gt_nrm)
    r_s = s_req                         # 5.0 cm: nearest building sample within s
    r_bound = math.sqrt(2.0) * s_req    # 7.07 cm: exact worst-case point-to-sample bound of strict s x s grid
    res = {}
    for code, name in ((None, "all_building"), (GT_WALL, "wall"), (GT_FLOOR, "floor"),
                       (GT_CEILING, "ceiling"), (GT_TILTED, "tilted")):
        m = np.ones(len(gt_lbl), bool) if code is None else (gt_lbl == code)
        tot = float(gt_area[m].sum())
        if tot <= 0:
            continue
        res[name] = dict(
            area_m2=round(tot, 1),
            within_s_pct=round(100.0 * float(gt_area[m & (dist <= r_s)].sum()) / tot, 1),
            within_sqrt2_s_pct=round(100.0 * float(gt_area[m & (dist <= r_bound)].sum()) / tot, 1),
            unseen_gt_20cm_m2=round(float(gt_area[m & (dist > 0.20)].sum()), 1),
        )
    return res, dist


SCANQ_CLASS_NAMES = ("wall", "floor", "ceiling", "other_flat", "edge")


def eval_patch_agreement(R_assess, gt_pts, gt_nrm, gt_dist, s_req=0.05, rc=None, mesh_labels=None, gt_spacing=None):
    """Per-patch validation on matching scanned building patches (apples-to-apples confusion matrix).

    Matches each GT building sample to the nearest graded scanq building patch within 0.75 g
    with compatible normal (|n_gt . n_patch| >= 0.70; 0.45 for two-plane edge patches).
    For every matched patch (>= 3 samples), compares scanq's binary grade (achieved <= s_req)
    against the patch's true worst-case GT point-to-sample distance at two thresholds:
    sqrt(2)*s (the bound the strict rule guarantees) and s.

    Reported per threshold, all on the same matched area:
      agree_pct        (TP + TN) / matched
      false_pass_pct   FP / (TP + FP): share of scanq-passed area that truly fails
      false_fail_pct   FN / (TN + FN): share of scanq-failed area that truly passes
      underreport_pp   GT pass % - scanq pass % on the matched area
    gt_pts should be a fine lattice (gt_spacing): the max over samples underestimates the true
    worst-case distance by up to about gt_spacing.
    """
    Q = R_assess["Q"]
    g = R_assess["B"]["store"].g
    graded = R_assess["graded"] & ~R_assess["outside"]
    p_idx = np.flatnonzero(graded)
    if not len(p_idx):
        return {}
    p_ctr = Q["centre"][p_idx]
    p_nrm = Q["normal"][p_idx]
    p_area = Q["area"][p_idx]
    p_pass = Q["achieved"][p_idx] <= s_req + 1e-9
    p_cls = R_assess["cls"][p_idx]
    p_is_edge = p_cls == 4  # shell.EDGE (two-plane corners have blended ~45 deg normals)

    # Query top-3 nearest patches for each GT sample so wall/floor corner samples pick the normal-matching patch
    tree = cKDTree(p_ctr)
    dists, nn = tree.query(gt_pts, k=3, distance_upper_bound=0.75 * g, workers=-1)
    best_p = np.full(len(gt_pts), -1, np.int32)
    for k in range(3):
        cand = nn[:, k]
        valid = (best_p < 0) & (cand < len(p_idx)) & np.isfinite(dists[:, k])
        if not valid.any():
            continue
        vi = np.flatnonzero(valid)
        ci = cand[vi]
        dot = np.abs(np.einsum("ni,ni->n", gt_nrm[vi], p_nrm[ci]))
        min_dot = np.where(p_is_edge[ci], 0.45, 0.70)
        ok = dot >= min_dot
        best_p[vi[ok]] = ci[ok]
    near0 = np.isfinite(dists[:, 0]) & (nn[:, 0] < len(p_idx))
    cnt_any = np.bincount(nn[near0, 0], minlength=len(p_idx))      # GT samples nearest, any normal

    has_match = best_p >= 0
    cnt = np.bincount(best_p[has_match], minlength=len(p_idx))
    max_d = np.full(len(p_idx), -1.0)
    np.maximum.at(max_d, best_p[has_match], gt_dist[has_match])
    matched = cnt >= 3
    tot_m = max(float(p_area[matched].sum()), 1e-9)
    sc_pass_pct = 100.0 * float(p_area[matched & p_pass].sum()) / tot_m

    out = dict(
        graded_m2=round(float(p_area.sum()), 1),
        matched_building_m2=round(float(p_area[matched].sum()), 1),
        unmatched_non_gt_m2=round(float(p_area[~matched].sum()), 1),
        scanq_pass_on_matched_pct=round(sc_pass_pct, 1),
        gt_lattice_cm=None if gt_spacing is None else round(100.0 * gt_spacing, 1),
    )
    thr = {"sqrt2_s": math.sqrt(2.0) * s_req, "s": s_req}
    for label, t in thr.items():
        gt_ok = max_d <= t + 1e-9
        tp = float(p_area[matched & p_pass & gt_ok].sum())
        tn = float(p_area[matched & ~p_pass & ~gt_ok].sum())
        fp = float(p_area[matched & p_pass & ~gt_ok].sum())
        fn = float(p_area[matched & ~p_pass & gt_ok].sum())
        out[label] = dict(
            threshold_cm=round(100.0 * t, 2),
            gt_pass_pct=round(100.0 * (tp + fn) / tot_m, 1),
            scanq_pass_pct=round(sc_pass_pct, 1),
            underreport_pp=round(100.0 * (tp + fn) / tot_m - sc_pass_pct, 1),
            agree_pct=round(100.0 * (tp + tn) / tot_m, 1),
            false_pass_pct=round(100.0 * fp / max(tp + fp, 1e-9), 2),
            false_fail_pct=round(100.0 * fn / max(tn + fn, 1e-9), 1),
            tp_m2=round(tp, 1), tn_m2=round(tn, 1), fp_m2=round(fp, 1), fn_m2=round(fn, 1),
        )

    # Per scanq class (matched area only)
    by_class = {}
    ok71, ok5 = max_d <= thr["sqrt2_s"] + 1e-9, max_d <= thr["s"] + 1e-9
    for k, name in enumerate(SCANQ_CLASS_NAMES):
        m = matched & (p_cls == k)
        a = float(p_area[m].sum())
        if a <= 0:
            continue
        by_class[name] = dict(
            matched_m2=round(a, 1),
            scanq_pass_pct=round(100.0 * float(p_area[m & p_pass].sum()) / a, 1),
            gt_pass_sqrt2_s_pct=round(100.0 * float(p_area[m & ok71].sum()) / a, 1),
            gt_pass_s_pct=round(100.0 * float(p_area[m & ok5].sum()) / a, 1),
            false_fail_sqrt2_s_m2=round(float(p_area[m & ~p_pass & ok71].sum()), 1),
            false_pass_sqrt2_s_m2=round(float(p_area[m & p_pass & ~ok71].sum()), 1),
        )
    out["by_class"] = by_class

    # How many s-cells are empty in the patches scanq fails although GT meets sqrt(2)*s?
    lv = np.flatnonzero(np.isclose(Q["levels"], s_req))
    if "n_exp_lv" in Q and len(lv):
        lv = int(lv[0])
        ne = Q["n_exp_lv"][p_idx, lv]
        empty = np.rint((1.0 - Q["fills"][p_idx, lv]) * ne).astype(int)
        ff = matched & ~p_pass & ok71
        tf = matched & ~p_pass & ~ok71

        def hist(m):
            return {lab: round(float(p_area[m & sel].sum()), 1) for lab, sel in (
                ("1", empty == 1), ("2", empty == 2), ("3-4", (empty >= 3) & (empty <= 4)), ("5+", empty >= 5))}
        out["empty_cells_false_fail_m2"] = hist(ff)
        out["empty_cells_true_fail_m2"] = hist(tf)
        out["false_fail_max_dist_m2"] = {
            "<= s": round(float(p_area[ff & ok5].sum()), 1),
            "s .. sqrt2*s": round(float(p_area[ff & ~ok5].sum()), 1)}

    # What are the unmatched patches? Nearest mesh triangle label + scanq class + reason
    um = ~matched
    out["unmatched_by_class_m2"] = {name: round(float(p_area[um & (p_cls == k)].sum()), 1)
                                    for k, name in enumerate(SCANQ_CLASS_NAMES) if (um & (p_cls == k)).any()}
    if rc is not None and mesh_labels is not None and um.any():
        ans = rc.compute_closest_points(o3d.core.Tensor(p_ctr[um].astype(np.float32)))
        lab = np.asarray(mesh_labels)[ans["primitive_ids"].numpy().astype(np.int64)]
        dmesh = np.linalg.norm(ans["points"].numpy() - p_ctr[um], axis=1)
        ua = p_area[um]
        by_lab = {}
        for code, name in enumerate(GT_NAMES):
            m = lab == code
            if m.any():
                by_lab[name] = round(float(ua[m].sum()), 1)
        out["unmatched_by_mesh_label_m2"] = by_lab
        bld = np.isin(lab, BUILDING_GT_LABELS)
        has_gt = cnt_any[um] > 0
        out["unmatched_building_reason_m2"] = dict(
            gt_nearby_normal_or_count_mismatch=round(float(ua[bld & has_gt].sum()), 1),
            no_gt_nearby=round(float(ua[bld & ~has_gt].sum()), 1),
            far_from_mesh_gt_10cm=round(float(ua[dmesh > 0.10].sum()), 1),
        )
    return out


def eval_presumed_wall_gt(gt_pts, gt_lbl, gt_area, gt_nrm, boxes, scan_dist):
    """Ground-truth wall area with no scan points (> 0.20 m from the nearest same-side hit, see
    same_side_dist) because furniture sits in front."""
    furn_boxes = [(lo, hi) for lo, hi, lbl in boxes if lbl == GT_FURNITURE]
    w = (gt_lbl == GT_WALL) & (scan_dist > 0.20)
    wp = gt_pts[w]
    wn = gt_nrm[w]
    wa = gt_area[w]
    # Check if any furniture box sits within 1.0 m in front of the wall sample along its inward normal
    occluded = np.zeros(len(wp), bool)
    for t in np.linspace(0.08, 1.0, 12):
        q = wp + t * wn
        for lo, hi in furn_boxes:
            occluded |= ((q >= lo - 0.02) & (q <= hi + 0.02)).all(1)
    return dict(
        gt_wall_occluded_by_furniture_m2=round(float(wa[occluded].sum()), 1),
        gt_wall_unseen_no_furniture_m2=round(float(wa[~occluded].sum()), 1),
    )


CONTACT_TOL = 0.001        # m: a body touching an obstacle face (C-space edge on the 0.10 m grid) is not a collision


def point_collides(xy, boxes, half_w=0.25, z_lo=0.05, z_hi=1.95):
    """True if a body box [x-half_w, x+half_w] x [y-half_w, y+half_w] x [z_lo, z_hi] hits any obstacle.
    Default half_w=0.25 m matches sensor.RAVEN.body_m = 0.50 m."""
    x, y = xy
    plo = np.array([x - half_w, y - half_w, z_lo])
    phi = np.array([x + half_w, y + half_w, z_hi])
    for lo, hi, lbl in boxes:
        if lbl in (GT_FLOOR, GT_CEILING, GT_OUTSIDE, GT_CLOSED):
            continue
        if (plo < hi - CONTACT_TOL).all() and (phi > lo + CONTACT_TOL).all():
            return True, GT_NAMES[lbl]
    return False, None


def body_overlaps(xy, boxes, half_w=0.25, z_lo=0.05, z_hi=1.95):
    """Every obstacle box the body box overlaps: (label, horizontal shift needed to clear [m],
    obstacle z_lo, obstacle z_hi)."""
    x, y = xy
    plo = np.array([x - half_w, y - half_w, z_lo])
    phi = np.array([x + half_w, y + half_w, z_hi])
    out = []
    for lo, hi, lbl in boxes:
        if lbl in (GT_FLOOR, GT_CEILING, GT_OUTSIDE, GT_CLOSED):
            continue
        if (plo < hi - CONTACT_TOL).all() and (phi > lo + CONTACT_TOL).all():
            pen = min(phi[0] - lo[0], hi[0] - plo[0], phi[1] - lo[1], hi[1] - plo[1])
            out.append((GT_NAMES[lbl], float(pen), float(lo[2]), float(hi[2])))
    return out


def shortest_path_cells(mask, seed_mask, target_ij):
    """4-connected BFS shortest path on 2D boolean mask from any True cell in seed_mask to target_ij."""
    H, W = mask.shape
    ti, tj = int(target_ij[0]), int(target_ij[1])
    if not (0 <= ti < H and 0 <= tj < W and mask[ti, tj]):
        return None
    parent = np.full((H, W, 2), -1, np.int32)
    vis = np.zeros((H, W), bool)
    q = deque()
    for si, sj in zip(*np.nonzero(seed_mask & mask)):
        vis[si, sj] = True
        q.append((int(si), int(sj)))
    while q:
        i, j = q.popleft()
        if i == ti and j == tj:
            path = [(i, j)]
            while parent[i, j, 0] >= 0:
                i, j = int(parent[i, j, 0]), int(parent[i, j, 1])
                path.append((i, j))
            return path[::-1]
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < H and 0 <= nj < W and mask[ni, nj] and not vis[ni, nj]:
                vis[ni, nj] = True
                parent[ni, nj] = (i, j)
                q.append((ni, nj))
    return None


def check_feasibility(R_assess, boxes, legacy_mode=False, band_lo=None):
    """Check every reachable ('closer') standpoint and its 4-connected C-space path against the
    true 3D boxes with a 0.50 m body (z 0.05-1.95 m).

    Strict counts (standpoints_ok, paths_ok) fail on ANY overlap. Overlaps are also split by
    the obstacle's height: obstacles whose top is below the planner's obstacle band (band_lo,
    0.30 m: chair feet, rugs) are deliberately treated as step-over by the planner, so
    *_ok_band counts standpoints/paths whose only overlaps are such low items. Penetration =
    the horizontal shift the body would need to clear the obstacle."""
    band_lo = grid.BAND[0] if band_lo is None else band_lo
    F = R_assess["F"]
    res, gl = F["res"], F["gl"]
    nav_mask = F["reach"] if legacy_mode else F["stand_reach"]
    seed = F["seed"]
    closer = [a for a in R_assess["actions"] if a["kind"] == "closer"]
    n_sp_ok = n_sp_band = n_path_ok = n_path_band = 0
    details = []
    for a in closer:
        ov_sp = body_overlaps(a["xy"], boxes)
        sp_in_band = [o for o in ov_sp if o[3] > band_lo]
        n_sp_ok += not ov_sp
        n_sp_band += not sp_in_band
        ij = np.floor(np.array(a["xy"]) / res).astype(int) - gl
        # Snap to nearest nav_mask cell within 1 pixel if rounding sits on cell boundary
        if not (0 <= ij[0] < nav_mask.shape[0] and 0 <= ij[1] < nav_mask.shape[1] and nav_mask[ij[0], ij[1]]):
            best = None
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    ni, nj = ij[0] + di, ij[1] + dj
                    if 0 <= ni < nav_mask.shape[0] and 0 <= nj < nav_mask.shape[1] and nav_mask[ni, nj]:
                        best = (ni, nj); break
                if best: break
            if best:
                ij = np.array(best)
        path = shortest_path_cells(nav_mask, seed, ij)
        ov_path = []
        if path is not None:
            for pi, pj in path:
                xy = ((pi + gl[0] + 0.5) * res, (pj + gl[1] + 0.5) * res)
                ov_path += body_overlaps(xy, boxes)
        path_in_band = [o for o in ov_path if o[3] > band_lo]
        n_path_ok += path is not None and not ov_path
        n_path_band += path is not None and not path_in_band
        worst = max(ov_path, key=lambda o: o[1]) if ov_path else None
        details.append(dict(
            id=a["id"], xy=a["xy"], priority=a.get("priority"),
            standpoint_ok=not ov_sp, standpoint_ok_band=not sp_in_band,
            path_found=path is not None, path_ok=path is not None and not ov_path,
            path_ok_band=path is not None and not path_in_band,
            path_cells=len(path) if path else 0,
            worst_hit=None if worst is None else dict(obstacle=worst[0], pen_cm=round(100 * worst[1], 1),
                                                     z_m=[round(worst[2], 2), round(worst[3], 2)]),
            max_pen_in_band_cm=round(100 * max((o[1] for o in path_in_band), default=0.0), 1),
        ))
    return dict(n_closer=len(closer), standpoints_ok=n_sp_ok, standpoints_ok_band=n_sp_band,
                paths_ok=n_path_ok, paths_ok_band=n_path_band, band_lo_m=band_lo, details=details)


def plan_virtual_rescan_waypoints(R_assess, max_stops=8):
    """Build a continuous Pass-2 walk visiting the top priority 'closer' standpoints along C-space paths."""
    F = R_assess["F"]
    res, gl = F["res"], F["gl"]
    mask = F["stand_reach"]
    # Start at the end of Pass 1 (closest valid stand_reach pixel)
    end_xy = R_assess["B"]["traj"][-1, :2]
    cur_ij = np.floor(end_xy / res).astype(int) - gl
    if not mask[cur_ij[0], cur_ij[1]]:
        ii, jj = np.nonzero(mask)
        k = int(np.argmin((ii - cur_ij[0]) ** 2 + (jj - cur_ij[1]) ** 2))
        cur_ij = np.array([ii[k], jj[k]])

    # Select priority 'closer' actions (or top actions if fewer)
    stops = [a for a in R_assess["actions"] if a["kind"] == "closer" and a.get("priority") == "high"][:max_stops]
    if not stops:
        stops = [a for a in R_assess["actions"] if a["kind"] == "closer"][:max_stops]

    # Greedy nearest-next tour order among the chosen priority stops
    remaining = list(stops)
    waypoints = [((cur_ij[0] + gl[0] + 0.5) * res, (cur_ij[1] + gl[1] + 0.5) * res, 0.0)]
    visited = []
    while remaining:
        cur_xy = np.array(waypoints[-1][:2])
        j = int(np.argmin([np.linalg.norm(np.array(a["xy"]) - cur_xy) for a in remaining]))
        a = remaining.pop(j)
        t_ij = np.floor(np.array(a["xy"]) / res).astype(int) - gl
        if not (0 <= t_ij[0] < mask.shape[0] and 0 <= t_ij[1] < mask.shape[1] and mask[t_ij[0], t_ij[1]]):
            ii, jj = np.nonzero(mask)
            k = int(np.argmin((ii - t_ij[0]) ** 2 + (jj - t_ij[1]) ** 2))
            t_ij = np.array([ii[k], jj[k]])
        seed_cur = np.zeros_like(mask); seed_cur[cur_ij[0], cur_ij[1]] = True
        path = shortest_path_cells(mask, seed_cur, t_ij)
        if path is None:
            continue
        # Subsample path every 4 cells (0.4 m) to produce smooth walking waypoints, dwell 2.5 s at target
        for pi, pj in path[1::4]:
            waypoints.append(((pi + gl[0] + 0.5) * res, (pj + gl[1] + 0.5) * res, 0.0))
        waypoints.append((a["xy"][0], a["xy"][1], 2.5))
        cur_ij = t_ij
        visited.append(a)
    return waypoints, visited


def make_figure(R1, R2, gt_pts, dist1, dist2, visited, boxes, out_path):
    """Side-by-side figure: Pass 1 action map vs Pass 1+2 ground-truth improvement."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.8))
    F1 = R1["F"]
    x0, y0 = F1["gl"] * F1["res"]
    x1 = x0 + F1["reach"].shape[0] * F1["res"]
    y1 = y0 + F1["reach"].shape[1] * F1["res"]
    ext = [x0, x1, y0, y1]

    # Panel 1: Pass 1 floor map + priority standpoints
    axs[0].imshow(report.floor_image(R1), extent=ext)
    tr1 = R1["B"]["traj"]
    axs[0].plot(tr1[:, 0], tr1[:, 1], "-", color="#1b7a3a", lw=1.8, label="Pass 1 walk")
    for a in R1["actions"]:
        if a["priority"] == "high":
            c = {"closer": "#e87814", "enter": "#c8283c", "explore": "#823cbe"}[a["kind"]]
            axs[0].plot(a["xy"][0], a["xy"][1], "o", color=c, ms=7, mec="w", mew=1.0)
            axs[0].text(a["xy"][0], a["xy"][1], str(a["id"]), color="w", fontsize=6.5,
                        ha="center", va="center", weight="bold")
    axs[0].set_title(f"Pass 1: {R1['summary']['met_pct']:.1f}% (scanq)\n{R1['summary']['priority_actions']} priority stops", fontsize=10)
    axs[0].set_xlim(-0.5, 18.5); axs[0].set_ylim(-0.5, 12.5); axs[0].set_aspect("equal")
    axs[0].set_xlabel("x [m]"); axs[0].set_ylabel("y [m]")

    # Panel 2: Pass 1 + Pass 2 (closed-loop virtual rescan)
    F2 = R2["F"]
    x0_2, y0_2 = F2["gl"] * F2["res"]
    ext2 = [x0_2, x0_2 + F2["reach"].shape[0] * F2["res"], y0_2, y0_2 + F2["reach"].shape[1] * F2["res"]]
    axs[1].imshow(report.floor_image(R2), extent=ext2)
    tr2 = R2["B"]["traj"][len(tr1):]
    axs[1].plot(tr1[:, 0], tr1[:, 1], "-", color="#1b7a3a", lw=1.2, alpha=0.5, label="Pass 1")
    axs[1].plot(tr2[:, 0], tr2[:, 1], "-", color="#0b6bcb", lw=2.0, label="Pass 2 (rescan)")
    for a in visited:
        axs[1].plot(a["xy"][0], a["xy"][1], "*", color="#ffd000", ms=9, mec="#333", mew=0.6)
    axs[1].set_title(f"After Pass 2 ({len(visited)} stops): {R2['summary']['met_pct']:.1f}% (scanq)", fontsize=10)
    axs[1].set_xlim(-0.5, 18.5); axs[1].set_ylim(-0.5, 12.5); axs[1].set_aspect("equal")
    axs[1].set_xlabel("x [m]"); axs[1].legend(loc="lower right", fontsize=8, frameon=True)

    # Panel 3: True 3D mesh gap reduction (Pass 1 vs Pass 1+2 CDF)
    xs = np.linspace(0.0, 0.25, 250)
    c1 = [100.0 * (dist1 <= x).mean() for x in xs]
    c2 = [100.0 * (dist2 <= x).mean() for x in xs]
    axs[2].plot(100 * xs, c1, "-", color="#e87814", lw=2.0, label="Pass 1 (true mesh)")
    axs[2].plot(100 * xs, c2, "-", color="#1b7a3a", lw=2.0, label="Pass 1 + Pass 2 (true mesh)")
    axs[2].axvline(5.0, color="#333", ls="--", lw=1.0, label="s = 5.0 cm")
    axs[2].axvline(5.0 * math.sqrt(2), color="#888", ls=":", lw=1.0, label="sqrt(2)*s = 7.1 cm (grid bound)")
    axs[2].set_xlabel("Distance to nearest same-side building LiDAR point [cm]")
    axs[2].set_ylabel("Observable building surface covered [%]")
    axs[2].set_title("Exact 3D Mesh Ground-Truth CDF", fontsize=10)
    axs[2].set_xlim(0, 20); axs[2].set_ylim(40, 101); axs[2].grid(alpha=0.25)
    axs[2].legend(loc="lower right", fontsize=8, frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp_path, dpi=150)
    plt.close(fig)
    tmp_path.replace(out_path)


GT_LATTICE_M = 0.01


def patch_validation(R_assess, gtf_pts, gtf_nrm, bpts, rc, L, s_req=0.05):
    """Per-patch confusion matrix against a fine GT lattice (worst-case distance per patch).
    Plain nearest-neighbour distance is enough here: only thresholds <= 7.1 cm are graded, and a
    hit on the far face of a wall is >= ~19.5 cm away (same_side_dist is for the 20 cm tail)."""
    dfine, _ = cKDTree(bpts).query(gtf_pts, workers=-1)
    return eval_patch_agreement(R_assess, gtf_pts, gtf_nrm, dfine, s_req=s_req, rc=rc,
                                mesh_labels=L, gt_spacing=GT_LATTICE_M)


def main():
    t0 = time.time()
    print("1. Building furnished 3D office complex mesh...")
    mesh, V, T, L, boxes = build_office_complex()
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    gt_pts, gt_lbl, gt_area, gt_nrm = sample_gt_building(V, T, L, spacing=0.04, boxes=boxes)
    print(f"   Mesh: {len(T):,} triangles | GT observable building area: {gt_area.sum():.1f} m2 ({len(gt_pts):,} samples)")
    # 1 cm GT lattice for per-patch worst-case distances (max over samples underestimates by <= ~1 cm)
    gtf_pts, _, _, gtf_nrm = sample_gt_building(V, T, L, spacing=GT_LATTICE_M, boxes=boxes, lattice=True)
    print(f"   GT lattice for per-patch validation: {len(gtf_pts):,} samples at {100 * GT_LATTICE_M:g} cm")

    # Pass 1 trajectory:
    # - Walks corridor west -> x=12.0 (stops 5.8 m short of corridor east end!)
    # - Thoroughly scans Room N1 and Room S1
    # - Steps just inside Room N2 doorway (stays > 3.5 m from north wall/corners)
    # - Walks right past open Room S2 and open Room N3 WITHOUT entering them!
    wp1 = [
        (1.4, 6.0, 1.0), (2.75, 6.0),
        # Enter Room N1 thoroughly
        (2.75, 8.2), (1.8, 8.8), (1.8, 9.5), (3.8, 9.5), (4.6, 8.5), (2.75, 8.2), (2.75, 6.0),
        # Enter Room S1 thoroughly (around coffee table, avoiding narrow nook)
        (2.75, 3.8), (1.8, 3.2), (1.8, 2.6), (2.6, 2.2), (2.75, 3.8), (2.75, 6.0),
        # Walk corridor east; peek into N2 doorway only; walk past open S2; stop at x=12.0
        (6.0, 6.0), (8.75, 6.0), (8.75, 8.0, 1.0), (8.75, 6.0), (12.0, 6.0, 1.0),
        (8.75, 6.0), (3.0, 6.0),
    ]
    t1, p1, R1_rot = waypoints_to_traj(wp1, speed=0.85, hz=10.0)
    print(f"2. Simulating Raven Pass 1 ({len(p1)} sweeps, {t1[-1]:.1f} s)...")
    sweeps1, pts1, tids1 = simulate_walk(rc, t1, p1, R1_rot)
    bpts1 = filter_building_scan_pts(pts1, tids1, L)
    print(f"   Simulated {len(pts1):,} points ({len(bpts1):,} on building surfaces)")

    B1 = build_scanq_state("virtual_office", sweeps1, t1, p1)
    R1 = A.assess(B1, s_req=0.05)

    # Ground truth evaluation on Pass 1 (building scan points only + per-patch confusion matrix)
    gt1, dist1 = eval_gt_coverage(gt_pts, gt_lbl, gt_area, bpts1, s_req=0.05, gt_nrm=gt_nrm)
    pa1 = patch_validation(R1, gtf_pts, gtf_nrm, bpts1, rc, L)
    pw1 = eval_presumed_wall_gt(gt_pts, gt_lbl, gt_area, gt_nrm, boxes, dist1)
    feas_new = check_feasibility(R1, boxes, legacy_mode=False)

    # Apples-to-apples collision feasibility vs LEGACY grid settings (BAND=(0.6,2.0), un-eroded reach):
    # uses the IDENTICAL R, r_min, and target set as Phase 1 so only floor-map/C-space differs.
    print("3. Comparing collision feasibility vs legacy BAND=(0.6,2.0) (same R, r_min, 0.50 m body)...")
    old_band = grid.BAND
    grid.BAND = (0.60, 2.0)
    F_leg = grid.floor_map(R1["G"], R1["summary"]["floor_z"], B1["traj"][:, :2], 8.0)
    grid.BAND = old_band
    F_leg_open = dict(F_leg, stand_reach=F_leg["reach"], stand_cut=F_leg["cut"],
                      dist=grid.geodesic(F_leg["reach"], F_leg["seed"], F_leg["res"]))
    S_leg, V_leg = plan.standpoints(R1["Q"], R1["idx"], F_leg_open, R1["G"], R1["summary"]["range_m"], 60.0,
                                    R1["summary"]["elevation_deg"], R1["summary"]["sensor_height_m"], 0.20,
                                    r_min=sensor.RAVEN.r_min)
    k_leg = plan.classify(S_leg, V_leg)
    a_leg, _ = plan.actions(S_leg, V_leg, R1["Q"]["area"][R1["idx"]] * A.P_FIX_CLASS[R1["cls"][R1["idx"]]],
                            k_leg, R1["Q"]["centre"][R1["idx"]], 1.0, same_frac=A.PLAN_SAME_FRAC, d_stop=5.0)
    for i, a in enumerate(a_leg):
        a["id"] = i + 1; a["priority"] = "high"
    feas_leg = check_feasibility(dict(F=F_leg_open, actions=a_leg), boxes, legacy_mode=True)

    # Save Pass 1 HTML/JSON
    d1 = ROOT / "out" / "virtual_office" / "scanq"
    d1.mkdir(parents=True, exist_ok=True)
    report.to_json(R1, d1 / "quality.json")
    report.to_html(R1, d1 / "scan_check.html", title="Virtual Office — Pass 1")

    # 4. Closed-loop virtual rescan following scanq's top priority standpoints
    print("4. Running closed-loop virtual Pass 2 following priority standpoints...")
    wp2, visited = plan_virtual_rescan_waypoints(R1, max_stops=10)
    pred_gain_m2 = round(sum(a["gain_m2"] for a in visited), 1)
    t2, p2, R2_rot = waypoints_to_traj(wp2, speed=0.85, hz=10.0)
    sweeps2, pts2, tids2 = simulate_walk(rc, t2, p2, R2_rot, seed=99)
    bpts2 = filter_building_scan_pts(pts2, tids2, L)
    print(f"   Pass 2 visited {len(visited)} priority stops ({len(p2)} sweeps, {t2[-1]:.1f} s, predicted +{pred_gain_m2} m2)")

    B2 = build_scanq_state("virtual_office_pass2", sweeps2, t2, p2, into=B1)
    R2 = A.assess(B2, s_req=0.05)
    all_bpts2 = np.vstack([bpts1, bpts2])
    gt2, dist2 = eval_gt_coverage(gt_pts, gt_lbl, gt_area, all_bpts2, s_req=0.05, gt_nrm=gt_nrm)
    pa2 = patch_validation(R2, gtf_pts, gtf_nrm, all_bpts2, rc, L)

    d2 = ROOT / "out" / "virtual_office_pass2" / "scanq"
    d2.mkdir(parents=True, exist_ok=True)
    report.to_json(R2, d2 / "quality.json")
    report.to_html(R2, d2 / "scan_check.html", title="Virtual Office — After Pass 2")

    # Also measure how much of visited actions' target area was actually fixed in scanq
    def _key(ijk):
        q = ijk + (1 << 19)
        return (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2]
    Q1, Q2 = R1["Q"], R2["Q"]
    k2 = _key(Q2["ijk"]); o2 = np.argsort(k2); k2s = k2[o2]
    met2 = Q2["achieved"] <= 0.05 + 1e-9
    tgt_idx = np.unique(np.concatenate([R1["idx"][a["t"]] for a in visited])) if visited else np.zeros(0, int)
    kt = _key(Q1["ijk"][tgt_idx])
    pos = np.clip(np.searchsorted(k2s, kt), 0, len(k2s) - 1)
    hit = k2s[pos] == kt
    fixed = np.zeros(len(tgt_idx), bool); fixed[hit] = met2[o2[pos[hit]]]
    tgt_area = Q1["area"][tgt_idx]
    scanq_fixed_m2 = round(float(tgt_area[fixed].sum()), 1)
    scanq_tgt_m2 = round(float(tgt_area.sum()), 1)

    gt_gain_s_m2 = round((gt2["all_building"]["within_s_pct"] - gt1["all_building"]["within_s_pct"]) / 100.0 * gt1["all_building"]["area_m2"], 1)
    gt_gain_bound_m2 = round((gt2["all_building"]["within_sqrt2_s_pct"] - gt1["all_building"]["within_sqrt2_s_pct"]) / 100.0 * gt1["all_building"]["area_m2"], 1)

    make_figure(R1, R2, gt_pts, dist1, dist2, visited, boxes, ROOT / "figures" / "sim_office_eval.png")

    results = dict(
        pass1_summary=R1["summary"],
        pass2_summary=R2["summary"],
        gt_pass1=gt1,
        gt_pass2=gt2,
        patch_agreement_pass1=pa1,
        patch_agreement_pass2=pa2,
        presumed_wall_eval=dict(
            scanq_presumed_wall_m2=R1["summary"]["presumed"]["presumed_wall_m2"],
            scanq_unseen_wall_m2=R1["summary"]["presumed"]["unseen_wall_m2"],
            **pw1,
        ),
        feasibility_phase1=feas_new,
        feasibility_legacy=feas_leg,
        closed_loop=dict(
            stops_visited=len(visited),
            pass2_duration_s=round(float(t2[-1]), 1),
            scanq_predicted_gain_m2=pred_gain_m2,
            scanq_target_area_m2=scanq_tgt_m2,
            scanq_target_fixed_m2=scanq_fixed_m2,
            scanq_target_fixed_pct=round(100.0 * scanq_fixed_m2 / max(scanq_tgt_m2, 1e-9), 1),
            scanq_met_pct_before=R1["summary"]["met_pct"],
            scanq_met_pct_after=R2["summary"]["met_pct"],
            gt_within_5cm_before_pct=gt1["all_building"]["within_s_pct"],
            gt_within_5cm_after_pct=gt2["all_building"]["within_s_pct"],
            gt_within_5cm_gain_m2=gt_gain_s_m2,
            gt_within_sqrt2_s_before_pct=gt1["all_building"]["within_sqrt2_s_pct"],
            gt_within_sqrt2_s_after_pct=gt2["all_building"]["within_sqrt2_s_pct"],
            gt_within_sqrt2_s_gain_m2=gt_gain_bound_m2,
        ),
        elapsed_s=round(time.time() - t0, 1),
    )
    out_json = HERE / "sim_office_results.json"
    json.dump(results, open(out_json, "w"), indent=1)
    print("\n=== VIRTUAL 3D OFFICE GROUND-TRUTH SUMMARY ===")
    print(f"  1. Coverage Pass 1:  scanq={R1['summary']['met_pct']}% (of {R1['summary']['surface_m2']} m2 scanned) | "
          f"GT <=5cm={gt1['all_building']['within_s_pct']}% | GT <=7.1cm={gt1['all_building']['within_sqrt2_s_pct']}% (of {gt1['all_building']['area_m2']} m2 true)")
    print(f"     Per-patch agreement (Pass 1, {pa1['matched_building_m2']} m2 matched, {pa1['unmatched_non_gt_m2']} m2 cabinet/non-GT): "
          f"at <=7.1cm agree={pa1['sqrt2_s']['agree_pct']}% (false pass={pa1['sqrt2_s']['false_pass_pct']}%, false fail={pa1['sqrt2_s']['false_fail_pct']}%, "
          f"under-report {pa1['sqrt2_s']['underreport_pp']} pp) | at <=5cm agree={pa1['s']['agree_pct']}% (false pass={pa1['s']['false_pass_pct']}%, "
          f"false fail={pa1['s']['false_fail_pct']}%)")
    print(f"     Unmatched by mesh label: {pa1.get('unmatched_by_mesh_label_m2')} | building reasons: {pa1.get('unmatched_building_reason_m2')}")
    print(f"     False-fail empty 5 cm cells: {pa1.get('empty_cells_false_fail_m2')} | by class: "
          + ", ".join(f"{k} {v['scanq_pass_pct']}/{v['gt_pass_sqrt2_s_pct']}%" for k, v in pa1['by_class'].items()))
    for cls in ("wall", "floor", "ceiling", "tilted"):
        sc_k = "other_flat" if cls == "tilted" else cls
        sc_p = R1["summary"]["by_class"][sc_k]["met_pct"]
        print(f"       {cls:8s}: scanq={sc_p:5.1f}%  |  GT <=5cm={gt1[cls]['within_s_pct']:5.1f}%  |  GT <=7.1cm={gt1[cls]['within_sqrt2_s_pct']:5.1f}%  (true {gt1[cls]['area_m2']} m2)")
    print(f"  2. Presumed wall:    scanq={R1['summary']['presumed']['presumed_wall_m2']} m2 vs GT furniture-occluded={pw1['gt_wall_occluded_by_furniture_m2']} m2 "
          f"| unseen (no furn): scanq={R1['summary']['presumed']['unseen_wall_m2']} m2 vs GT={pw1['gt_wall_unseen_no_furniture_m2']} m2")
    print(f"  3. 3D Feasibility (0.50m body, same R={R1['summary']['range_m']}m, r_min=0.50m): "
          f"Phase 1: {feas_new['standpoints_ok']}/{feas_new['n_closer']} standpoints OK, {feas_new['paths_ok']}/{feas_new['n_closer']} paths OK "
          f"({feas_new['paths_ok_band']} without in-band hits) | "
          f"Legacy: {feas_leg['standpoints_ok']}/{feas_leg['n_closer']} standpoints OK, {feas_leg['paths_ok']}/{feas_leg['n_closer']} paths OK "
          f"({feas_leg['standpoints_ok_band']} sp / {feas_leg['paths_ok_band']} paths without in-band hits)")
    for d in feas_new["details"]:
        if d["worst_hit"]:
            print(f"       Phase-1 action {d['id']}: worst hit {d['worst_hit']} (in-band max {d['max_pen_in_band_cm']} cm)")
    print(f"  4. Closed-loop ({len(visited)} stops, {t2[-1]:.0f}s): predicted +{pred_gain_m2} m2 | scanq fixed {scanq_fixed_m2}/{scanq_tgt_m2} m2 ({results['closed_loop']['scanq_target_fixed_pct']}%) | "
          f"scanq {R1['summary']['met_pct']}% -> {R2['summary']['met_pct']}% | GT <=5cm {gt1['all_building']['within_s_pct']}% -> {gt2['all_building']['within_s_pct']}% (+{gt_gain_s_m2} m2) | "
          f"GT <=7.1cm {gt1['all_building']['within_sqrt2_s_pct']}% -> {gt2['all_building']['within_sqrt2_s_pct']}% (+{gt_gain_bound_m2} m2)")
    print(f"  Wrote {out_json}, figures/sim_office_eval.png, and out/virtual_office*/scanq/scan_check.html ({results['elapsed_s']} s)")


if __name__ == "__main__":
    main()
