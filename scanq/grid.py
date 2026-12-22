"""Dense occupancy labels from the octree, the floor map, and line of sight.

Labels: 1 occupied, 0 free (a ray passed through), -1 unknown (no ray ever).

Floor map (2-D, from the body-height band above the floor, 0.30-2.0 m; on ramps and
split-levels above the local floor height read under the walk, local_floor_grid):
    blocked      any occupied cell in the band (walls, desks, chairs, low furniture)
    open         no occupied cell and >= OPEN_MIN of the band seen free
    unknown      no occupied cell and >= UNK_MIN of the band unknown
    eroded       C-space: centers where a BODY_M-wide body fits with full clearance
    walk         open cells covered by a BODY_M body standing on eroded (footprint)
    stand_reach  eroded C-space connected to the trajectory (feasible standpoints & paths)
    reach        walkable floor footprint of stand_reach
    stand_cut    eroded C-space NOT connected to trajectory, with floor seen (>= SUPPORT_MIN)
    cut          walkable floor footprint of stand_cut
    nofloor      walkable cells NOT connected to trajectory, with no floor seen (windows/voids)
    opening      unknown columns next to reach, wide enough to walk into
"""
import itertools

import numpy as np
from scipy import ndimage

OPEN_MIN = 0.7
UNK_MIN = 0.5
BODY_M = 0.5
MIN_WIDTH_M = 0.6
MIN_BEYOND_M2 = 1.0
BAND = (0.30, 2.0)           # m above the local floor (catches chairs/low tables; capped below low ceilings)
FLOOR_TOL = 0.3              # m: a floor counts as seen if a cell within this of local floor height is occupied
SUPPORT_MIN = 0.2            # share of a cut-off region's columns with a floor seen
CEIL_SUPPORT_MIN = 0.15      # ... and overhead ceiling (occupied over free air) on indoor scans (excludes ground-floor streets)
LOCAL_FLOOR_SPAN = 0.35      # m: p98-p2 span of the floor heights under the walk above which a local floor map is built
FLOOR_BELOW = (0.8, 2.3)     # m below the sensor where the floor under a walk sample is looked for
FLOOR_HALF = 2               # cells: ... over a (2 * FLOOR_HALF + 1)^2 block of columns (0.5 m at 0.10 m)
S4 = ndimage.generate_binary_structure(2, 1)
S8 = np.ones((3, 3), bool)


def floor_height(Q, traj_z):
    """Height of the floor: the largest horizontal upward-facing area below the sensor."""
    m = (Q["normal"][:, 2] > 0.85) & (Q["centre"][:, 2] < np.median(traj_z) - 0.5)
    if m.sum() < 20:
        m = (np.abs(Q["normal"][:, 2]) > 0.9) & (Q["centre"][:, 2] < np.median(traj_z) - 0.5)
    if m.sum() < 20:
        return float(np.median(traj_z) - 1.5)
    z = Q["centre"][m, 2]
    h, e = np.histogram(z, bins=np.arange(z.min() - 0.05, z.max() + 0.1, 0.05), weights=Q["area"][m])
    h = np.convolve(h, np.ones(3), "same")
    return float(e[np.argmax(h)] + 0.025)


def ceiling_height(Q, traj_z, floor_z):
    """Dominant indoor ceiling height from downward-facing horizontal patches above the sensor (or None if outdoor)."""
    m = (Q["normal"][:, 2] < -0.85) & (Q["centre"][:, 2] > np.median(traj_z) + 0.20)
    if m.sum() < 20:
        return None
    z = Q["centre"][m, 2]
    h, e = np.histogram(z, bins=np.arange(z.min() - 0.05, z.max() + 0.15, 0.05), weights=Q["area"][m])
    h = np.convolve(h, np.ones(3), "same")
    cz = float(e[np.argmax(h)] + 0.025)
    return cz if cz > floor_z + 1.6 else None


def local_floor_grid(G, traj):
    """Per-column floor height for ramps/split-levels, read from the floor the walk stood on.

    Under each walked cell: the lowest occupied cell FLOOR_BELOW (0.8-2.3 m) below the sensor,
    median over a 5 x 5 block of columns. The sensor height itself is not used as the floor
    height: a handheld scanner is raised and lowered by up to a metre along the walk, the floor
    is not. Returns (None, False) when these floor heights span <= LOCAL_FLOOR_SPAN; the scan
    then uses its one floor height."""
    traj = np.asarray(traj, float)
    if traj.ndim < 2 or traj.shape[1] < 3 or len(traj) < 2:
        return None, False
    L, gl, res = G["L"], G["gl"], G["res"]
    shape_xy, h = L.shape[:2], FLOOR_HALF
    ij = np.floor(traj[:, :2] / res).astype(np.int64) - gl[:2]
    ok = ((ij >= h) & (ij < np.array(shape_xy) - h)).all(1)
    if ok.sum() < 2:
        return None, False
    key = ij[ok, 0] * shape_xy[1] + ij[ok, 1]
    uk, inv = np.unique(key, return_inverse=True)
    zc = np.bincount(inv, traj[ok, 2]) / np.bincount(inv)        # mean sensor height per walked cell
    ci, cj = uk // shape_xy[1], uk % shape_xy[1]
    fz = np.full(len(uk), np.nan)
    for n in range(len(uk)):
        k0 = max(int(np.floor((zc[n] - FLOOR_BELOW[1]) / res)) - gl[2], 0)
        k1 = min(int(np.ceil((zc[n] - FLOOR_BELOW[0]) / res)) - gl[2], L.shape[2])
        if k1 <= k0:
            continue
        occ = L[ci[n] - h:ci[n] + h + 1, cj[n] - h:cj[n] + h + 1, k0:k1] == 1
        has = occ.any(2)
        if has.sum() >= 3:
            fz[n] = (np.median(np.argmax(occ, axis=2)[has]) + k0 + gl[2] + 0.5) * res
    m = np.isfinite(fz)
    if m.sum() < 10 or float(np.percentile(fz[m], 98) - np.percentile(fz[m], 2)) <= LOCAL_FLOOR_SPAN:
        return None, False
    seed = np.full(shape_xy, np.nan)
    seed[ci[m], cj[m]] = fz[m]
    has = np.isfinite(seed)
    _, idx = ndimage.distance_transform_edt(~has, return_indices=True)
    fz_xy = ndimage.gaussian_filter(seed[idx[0], idx[1]], sigma=3.0)
    return fz_xy.astype(np.float32), True


def dense(tree, lo, hi, res):
    """Label every cell of the box [lo, hi) at the octree resolution."""
    gl = np.floor(np.asarray(lo) / res).astype(np.int64)
    gh = np.ceil(np.asarray(hi) / res).astype(np.int64)
    shape = tuple((gh - gl).tolist())
    ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    xy = (np.stack([ii.ravel(), jj.ravel()], 1) + gl[:2] + 0.5) * res
    L = np.empty(shape, np.int8)
    for k in range(shape[2]):
        z = (gl[2] + k + 0.5) * res
        P = np.ascontiguousarray(np.column_stack([xy, np.full(len(xy), z)]))
        L[:, :, k] = np.asarray(tree.getLabels(P)).reshape(shape[:2])
    return dict(L=L, gl=gl, res=res, shape=shape)


def cells(xy, F):
    """Floor-map cell (i, j) of each position, and whether it lies on the map."""
    ij = np.floor(np.asarray(xy)[:, :2] / F["res"]).astype(np.int64) - F["gl"]
    return ij, ((ij >= 0) & (ij < np.array(F["reach"].shape))).all(1)


def sample(layer, xy, F, outside):
    """Value of a floor-map layer at each position; `outside` for positions off the map."""
    ij, ok = cells(xy, F)
    v = np.full(len(ij), outside, layer.dtype)
    v[ok] = layer[ij[ok, 0], ij[ok, 1]]
    return v


def floor_under(F, xy):
    """Floor height at each position (one number where the scan has one floor height)."""
    if not F["local_floor"]:
        return F["floor_z"]
    ij = np.clip(cells(xy, F)[0], 0, np.array(F["reach"].shape) - 1)
    return F["floor_z_xy"][ij[:, 0], ij[:, 1]]


def layers(G, floor, z, snap, lo=0):
    """Grid layer at z [m] above the floor, which is one height or one per column (nx, ny, 1)."""
    k = snap((np.atleast_2d(floor)[:, :, None] + z) / G["res"]).astype(np.int32) - G["gl"][2]
    return np.clip(k, lo, G["L"].shape[2] - 1 + lo)


def geodesic(mask, seed, res):
    d = np.full(mask.shape, np.inf)
    cur = seed & mask
    d[cur] = 0.0
    k = 0
    while cur.any():
        k += 1
        nxt = ndimage.binary_dilation(cur, S4) & mask & ~np.isfinite(d)
        d[nxt] = k * res
        cur = nxt
    return d


def _columns(G, floor, band):
    """Per column: the number of layers in the body band, how many of them are occupied and free, and
    whether a floor and a ceiling were seen. Ceiling: an occupied cell above the band with observed free
    air right underneath (not a wall or a tree outside, nor the open sky over a street)."""
    occ, free = G["L"] == 1, G["L"] == 0
    kz = np.arange(G["L"].shape[2], dtype=np.int32)[None, None, :]

    def between(z_lo, z_hi):
        return (kz >= layers(G, floor, z_lo, np.floor)) & (kz < layers(G, floor, z_hi, np.ceil, lo=1))
    in_band = between(*band)
    underside = np.zeros_like(occ)
    underside[:, :, 1:] = occ[:, :, 1:] & free[:, :, :-1]
    return (np.maximum(in_band.sum(2), 1), (in_band & occ).sum(2), (in_band & free).sum(2),
            (between(-FLOOR_TOL, FLOOR_TOL) & occ).any(2),
            ((kz >= layers(G, floor, band[1], np.ceil, lo=1)) & underside).any(2))


def _openings(unknown, reach, dist, gl, res, b):
    """Unobserved columns next to the reachable floor, wide enough to walk into (b: body width in cells)."""
    ulab, _ = ndimage.label(unknown, S4)
    usize = np.bincount(ulab.ravel())
    flab, _ = ndimage.label(unknown & ndimage.binary_dilation(reach, S4), S8)
    walk_to = ndimage.grey_erosion(np.where(np.isfinite(dist), dist, 1e9), footprint=np.ones((b + 2, b + 2), bool))
    ops, ids = [], []
    for i, sl in enumerate(ndimage.find_objects(flab), 1):
        m = flab[sl] == i
        ii, jj = np.nonzero(m)
        width = (max(np.ptp(ii), np.ptp(jj)) + 1) * res
        behind = float(usize[np.unique(ulab[sl][m])].sum()) * res * res
        if width < MIN_WIDTH_M or behind < MIN_BEYOND_M2:
            continue
        c = (np.array([ii.mean() + sl[0].start, jj.mean() + sl[1].start]) + gl + 0.5) * res
        walk_m = float(walk_to[sl][m].min())
        ids.append(i)
        ops.append(dict(xy=[round(float(c[0]), 2), round(float(c[1]), 2)], width_m=round(float(width), 1),
                        beyond_m2=round(behind, 1), walk_m=round(walk_m, 1) if walk_m < 1e8 else None))
    return ops, np.isin(flab, ids)


def floor_map(G, floor_z, traj, radius=8.0, body_m=BODY_M, ceil_z=None):
    """The layers listed at the top of this file, on the horizontal grid of G."""
    gl, res = G["gl"][:2], G["res"]
    traj = np.asarray(traj, float)
    shape = G["L"].shape[:2]
    band_lo, band_hi = map(float, BAND)
    if ceil_z is not None:                   # keep the band below a low ceiling (2.08 m basement -> 1.90 m)
        band_hi = min(band_hi, max(band_lo + 0.4, (ceil_z - floor_z) - 0.18))
    fz_xy, is_local = local_floor_grid(G, traj)
    n, n_occ, n_free, floor_seen, ceil_seen = _columns(G, fz_xy if is_local else floor_z, (band_lo, band_hi))
    ij = np.floor(traj[:, :2] / res).astype(np.int64) - gl
    ij = ij[((ij >= 0) & (ij < np.array(shape))).all(1)]
    seed = np.zeros(shape, bool); seed[ij[:, 0], ij[:, 1]] = True
    domain = ndimage.distance_transform_edt(~seed) * res <= radius
    blocked = n_occ > 0
    open_ = ~blocked & (n_free >= OPEN_MIN * n)
    unknown = ~blocked & (n - n_occ - n_free >= UNK_MIN * n) & domain

    # Eroded C-space: centers where a body_m square fits without touching any obstacle.
    # Dilation back gives the walkable floor footprint (for display/area), while standpoints
    # and geodesic walking paths stay strictly inside the eroded C-space.
    b = max(1, int(round(body_m / res)))
    body = np.ones((b, b), bool)
    eroded = ndimage.binary_erosion(open_, body)
    walk = ndimage.binary_dilation(eroded, body) & open_
    # Connect walked rooms safely: grow the trajectory up to b//2 steps strictly inside open_
    # (never crosses walls), so walking slightly off-center in a narrow room still connects it.
    seed_open = seed & open_
    for _ in range(max(1, b // 2)):
        seed_open = ndimage.binary_dilation(seed_open, S4) & open_
    lab, _ = ndimage.label(eroded, S4)
    stand_reach = eroded & np.isin(lab, np.unique(lab[seed_open & eroded]))
    reach = ndimage.binary_dilation(stand_reach, body) & open_

    # Cut-off regions count as a space to enter with support from below AND above:
    #   floor seen   (excludes upper-floor windows & voids), and on indoor scans
    #   ceiling seen (excludes ground-floor streets/courtyards seen through windows, which have
    #                 flat ground at z=0 but open sky above).
    off_stand = eroded & ~stand_reach & domain
    olab, no = ndimage.label(off_stand, S4)
    stand_cut = np.zeros(shape, bool)
    if no:
        ids = np.arange(1, no + 1)
        ok = np.asarray(ndimage.mean(floor_seen, olab, ids)) >= SUPPORT_MIN
        if ceil_z is not None:
            ok &= np.asarray(ndimage.mean(ceil_seen, olab, ids)) >= CEIL_SUPPORT_MIN
        stand_cut = np.isin(olab, ids[ok])
    cut = ndimage.binary_dilation(stand_cut, body) & open_ & ~reach
    nofloor = walk & ~reach & domain & ~cut
    dist = geodesic(stand_reach, seed_open & stand_reach, res)          # walking distance along feasible standpoints
    openings, opening = _openings(unknown, reach, dist, gl, res, b)

    def share(layer):
        return {k: float(layer[m].mean()) if m.any() else 0.0 for k, m in (("reach", reach), ("cut", cut), ("nofloor", nofloor))}
    return dict(blocked=blocked, open=open_, unknown=unknown, walk=walk, reach=reach, cut=cut, nofloor=nofloor,
                stand_reach=stand_reach, stand_cut=stand_cut, floor_seen=floor_seen, opening=opening, openings=openings,
                dist=dist, domain=domain, seed=seed, gl=gl, res=res, body_m=body_m, band=(band_lo, round(band_hi, 2)),
                floor_z=floor_z, ceil_z=ceil_z, floor_z_xy=fz_xy, local_floor=is_local,
                floor_seen_share=share(floor_seen), ceil_seen_share=share(ceil_seen),
                traj_on_walk=float(walk[ij[:, 0], ij[:, 1]].mean()) if len(ij) else 0.0,
                traj_on_stand=float(stand_reach[ij[:, 0], ij[:, 1]].mean()) if len(ij) else 0.0)


def los_blocked(G, P0, P1, skip_end=0.25, step=0.07, chunk=400_000):
    """True where the segment P0 -> P1 crosses an occupied cell (the last skip_end m
    before P1 are ignored: that is the target itself)."""
    L, gl, res = G["L"], G["gl"], G["res"]
    sh = np.array(L.shape)
    out = np.zeros(len(P0), bool)
    for s in range(0, len(P0), chunk):
        a, b = P0[s:s + chunk], P1[s:s + chunk]
        v = b - a
        d = np.linalg.norm(v, axis=1)
        u = v / np.maximum(d, 1e-9)[:, None]
        blk = np.zeros(len(a), bool)
        for k in itertools.count(1):             # one step further along every ray that is still open
            t = k * step
            i = np.flatnonzero((t < d - skip_end) & ~blk)
            if not len(i):
                break
            c = np.floor((a[i] + t * u[i]) / res).astype(np.int64) - gl
            inside = ((c >= 0) & (c < sh)).all(1)
            i, c = i[inside], c[inside]
            blk[i[L[c[:, 0], c[:, 1], c[:, 2]] == 1]] = True
        out[s:s + chunk] = blk
    return out
