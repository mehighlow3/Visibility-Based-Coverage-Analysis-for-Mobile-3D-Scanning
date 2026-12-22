"""One pass over the sweeps: occupancy octree + PatchStore, with timings.

The loop body is the online update: one sweep in, both structures updated.
"""
import time

import numpy as np

from . import io
from .store import PatchStore


def lattice_bounds(xyz_traj, max_range=15.0):
    lo = xyz_traj.min(0) - np.array([max_range, max_range, 4.0])
    hi = xyz_traj.max(0) + np.array([max_range, max_range, 6.0])
    return lo, hi


def elevation_hist(world, pos, rng):
    """World elevation of the rays, counted in 180 bins of 1 deg from -90."""
    el = np.degrees(np.arcsin(np.clip((world[:, 2] - pos[:, 2]) / rng, -1, 1)))
    return np.bincount(np.clip((el + 90).astype(int), 0, 179), minlength=180)


def _move(T, xyz):
    return xyz if T is None else xyz @ T[:3, :3].T + T[:3, 3]


def build(scan, drop=(), stride=1, res=0.10, g=0.20, nb=8, max_range=15.0, t_end=None,
          octree=True, on_sweep=None, T=None, into=None, log=print):
    """Returns dict(tree, store, traj..., timing). on_sweep(t_rel, state) is called
    after every sweep (used for the online replay).
    T:    4x4 rigid transform applied to this scan (a second session registered to the first).
    into: (tree, store) of an earlier session: the tree is filled further, and this session gets
          its own store on the same lattice, ready to be merged."""
    traj = io.trajectory(scan)
    t_traj, xyz_traj = traj[0], _move(T, traj[1])
    if into is not None:
        tree, store = into[0], PatchStore.like(into[1])
    else:
        store = PatchStore(*lattice_bounds(xyz_traj, max_range), g, nb)
        tree = None
        if octree:
            import octomap
            tree = octomap.OcTree(res)
    t_oct = t_store = 0.0
    n_sweep = n_pts = 0
    el_hist = np.zeros(180, np.int64)
    t0 = time.time()
    for trel, world, pos, rng in io.sweeps(scan, traj, drop, stride, max_range=max_range, t_end=t_end):
        world, pos = _move(T, world), _move(T, pos)
        a = time.perf_counter()
        if tree is not None:
            io.insert_octree(tree, world, pos)
        b = time.perf_counter()
        store.add(world, pos, rng)
        c = time.perf_counter()
        t_oct += b - a; t_store += c - b
        el_hist += elevation_hist(world, pos, rng)
        n_sweep += 1; n_pts += len(world)
        if on_sweep is not None:
            on_sweep(trel, dict(scan=scan, tree=tree, store=store, res=res, max_range=max_range,
                                el_hist=el_hist, traj_all=xyz_traj, traj_t_all=t_traj - t_traj[0]))
    if tree is not None:
        tree.updateInnerOccupancy()
    timing = dict(wall_s=time.time() - t0, octree_ms_per_sweep=1e3 * t_oct / max(n_sweep, 1),
                  store_ms_per_sweep=1e3 * t_store / max(n_sweep, 1))
    log(f"    build {scan}: {n_sweep:,} sweeps, {n_pts:,} pts, {store.n_rows:,} patches, "
        f"{timing['wall_s']:.0f}s (octree {timing['octree_ms_per_sweep']:.1f} ms/sweep, "
        f"store {timing['store_ms_per_sweep']:.1f} ms/sweep)")
    trel = t_traj - t_traj[0]
    keep = np.ones(len(trel), bool)
    for a, b in drop:
        keep &= ~((trel >= a) & (trel < b))
    if t_end is not None:
        keep &= trel <= t_end
    return dict(scan=scan, tree=tree, store=store, res=res, max_range=max_range,
                traj_t=trel[keep][::20], traj=xyz_traj[keep][::20],
                traj_full=xyz_traj[::20], el_hist=el_hist, n_sweep=n_sweep, n_pts=n_pts, timing=timing)
