"""Window lines: where the building ends.

Window panes do two things to a scan. They mirror the room: part of the light comes back by way
of the pane, and the scanner, which knows only straight rays, records a second, mirrored room
behind it. And they let light through: points on what really lies outside. Either way, what is
behind the outer panes is not the building.

window_lines() finds the glass from the mirror image: the pane is the plane across which the walls
behind it fold back onto real walls of the room (the symmetry used by Yun & Sim, CVPR 2018, to
remove reflections from laser scans). A mirrored room has a floor and a ceiling, so the
floor-support test of grid.py cannot tell it from a room nobody entered.

One straight line per side of the building, along the main direction of its walls. It is searched
only near the outermost floor the walk is connected to, and only where no such floor lies behind
it: whoever walked there was not walking behind the glass.
It stays silent where nothing is mirrored (corridor ends, inner walls), and inner facades of an
L-shaped building get no line.

How much folds back is not enough: buildings stand on a grid, so the real room next door can have
its far wall and its two side walls exactly where a mirror image would, and one facade opposite
can match one inner wall. A mirror repeats everything. So at least MIN_PLANES separate surfaces
must fold back (partition walls along the facade, wall steps, cabinets, table tops). Without that
there is no line and the space stays a place to go to: a phantom room costs the operator one tap,
a deleted real room would go unnoticed.

experiments/glass.py finds the panes in a second, independent way: patches that let rays through.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import grid

MIN_SHARE = 0.5      # share of the wall area behind the line that must fold back onto walls of the room
MIN_WALL_M2 = 20.0   # ... and the wall area there must be behind it at all
MIN_PLANES = 5       # ... and the number of separate surfaces that must fold back
FOLD_TOL = 0.20      # m: folded patch to nearest real wall patch (one patch size)
MARGIN = 0.30        # m: pane, frame and reveal stay with the building
STEP = 0.05          # m: search step for the line


def _wall_direction(n, area):
    """Main direction of the walls with these normals [rad], modulo 90 degrees."""
    deg = np.degrees(np.arctan2(n[:, 1], n[:, 0])) % 90
    h = np.bincount((deg * 2).astype(int) % 180, weights=area, minlength=180)
    return np.radians((np.argmax(h + np.roll(h, 1) + np.roll(h, -1)) + 0.5) / 2)


def folds(c, n, tree, n_tree, off, e):
    """Which patches (centres c, normals n) lie on a real one once mirrored at the line xy @ e = off.
    tree, n_tree: the centres and normals of the real ones."""
    c, n = c.copy(), n.copy()
    c[:, :2] += 2 * (off - c[:, :2] @ e)[:, None] * e
    n[:, :2] -= 2 * (n[:, :2] @ e)[:, None] * e
    dist, i = tree.query(c, distance_upper_bound=FOLD_TOL)
    hit = np.isfinite(dist)
    hit[hit] = np.abs((n_tree[i[hit]] * n[hit]).sum(1)) > 0.9
    return hit


def _n_surfaces(v, area):
    """Number of separate positions v that hold at least 0.5 m2."""
    if not len(v):
        return 0
    k = np.round(v / 0.2).astype(int)
    h = np.bincount(k - k.min() + 1, area, k.max() - k.min() + 3)
    return ndimage.label(np.convolve(h, np.ones(3), "same") >= 0.5)[1]


def window_lines(Q, indom, F, R, floor_z):
    """[dict(e, off, share, wall_m2, planes)]: beyond means xy @ e > off + MARGIN, e points out of the building."""
    c, n, a = Q["centre"], Q["normal"], Q["area"]
    d = grid.sample(ndimage.distance_transform_edt(~F["reach"]) * F["res"], c, F, np.inf)     # m to the reachable floor
    flat = indom & Q["planar"]
    vert = flat & (np.abs(n[:, 2]) < 0.3)
    level = flat & (np.abs(n[:, 2]) > 0.9) & (c[:, 2] > floor_z + 0.3) & (c[:, 2] < floor_z + 1.6)     # table tops, sills
    close_by = (Q["r_best"] <= R) & (d < 2.0)                      # seen from close by: real ones
    walls, both = vert & close_by, (vert | level) & close_by
    if not walls.any() or not F["reach"].any():
        return []
    t = _wall_direction(n[vert], a[vert])
    wall_tree, tree = cKDTree(c[walls]), cKDTree(c[both])
    floor = (np.argwhere(F["reach"]) + F["gl"] + 0.5) * F["res"]
    out = []
    for q in range(4):
        e = np.array([np.cos(t + q * np.pi / 2), np.sin(t + q * np.pi / 2)])
        u, edge, best = c[:, :2] @ e, np.percentile(floor @ e, 99), None
        for off in np.arange(edge - 0.5, edge + 2.0, STEP):
            if (floor @ e > off + MARGIN).any():                   # walked or reachable: not behind glass
                continue
            b = np.flatnonzero(vert & (u > off + 0.4) & (d > 1.0))
            wall_m2 = float(a[b].sum())
            if wall_m2 < MIN_WALL_M2:
                continue
            share = float(a[b][folds(c[b], n[b], wall_tree, n[walls], off, e)].sum()) / wall_m2
            if best is None or share > best["share"]:
                best = dict(e=e, off=float(off), share=share, wall_m2=wall_m2)
        if best is None or best["share"] < MIN_SHARE:
            continue
        b = np.flatnonzero((vert | level) & (u > best["off"] + 0.4) & (d > 1.0))
        b = b[folds(c[b], n[b], tree, n[both], best["off"], e)]
        facing = np.abs(n[b, :2] @ e)
        side, front, lev = b[vert[b] & (facing < 0.3)], b[vert[b] & (facing > 0.9)], b[level[b]]
        best["planes"] = (_n_surfaces(c[side, :2] @ np.array([-e[1], e[0]]), a[side])
                          + _n_surfaces(u[front], a[front]) + _n_surfaces(c[lev, 2], a[lev]))
        if best["planes"] >= MIN_PLANES:
            out.append(best)
    return out


def beyond(xy, lines):
    """True for positions behind a window line."""
    return np.any([xy @ w["e"] > w["off"] + MARGIN for w in lines], axis=0) if lines else np.zeros(len(xy), bool)


def close(F, lines):
    """The floor map with nothing to stand on or to enter behind the window lines.
    Free space there is free space without a floor. Unobserved space there is no standpoint at all:
    calling it no_floor would outrank "go and look" for surface that belongs to the building."""
    sh = F["reach"].shape
    xy = (np.indices(sh).reshape(2, -1).T + F["gl"] + 0.5) * F["res"]
    far = beyond(xy, lines).reshape(sh) & ~F["reach"]
    line = np.zeros(sh, bool)                                      # for the page
    r = np.argwhere(F["reach"] | F["blocked"] & ~far)
    for w in lines:
        along = np.array([-w["e"][1], w["e"][0]])
        s = ((r + F["gl"] + 0.5) * F["res"]) @ along
        u = np.arange(s.min(), s.max(), F["res"] / 2)
        p, ok = grid.cells(u[:, None] * along + (w["off"] + MARGIN) * w["e"], F)
        p = p[ok & (u % 0.8 < 0.5)]
        line[p[:, 0], p[:, 1]] = True
    G = dict(F, window_line=line, behind=far & F["domain"], opening=F["opening"] & ~far,
             openings=[o for o in F["openings"] if not beyond(np.array([o["xy"]]), lines)[0]])
    for k in ("cut", "stand_cut", "unknown"):
        G[k] = F[k] & ~far
    G["nofloor"] = F["nofloor"] | F["cut"] & far
    return G
