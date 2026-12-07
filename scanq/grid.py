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


def floor_map(G, floor_z, traj, radius=8.0, band=BAND, body_m=BODY_M, ceil_z=None):
    L, gl, res = G["L"], G["gl"], G["res"]
    traj = np.asarray(traj, float)
    traj_xy = traj[:, :2]
    shape = L.shape[:2]
    nz_grid = L.shape[2]
    # Cap upper obstacle band safely below low ceilings (e.g. 2.08 m basement -> band_hi = 1.90 m)
    band_lo = float(band[0])
    band_hi = float(band[1])
    if ceil_z is not None:
        band_hi = min(band_hi, max(band_lo + 0.4, (ceil_z - floor_z) - 0.18))
    band_use = (band_lo, round(band_hi, 2))
    fz_xy, is_local = local_floor_grid(G, traj)
    if not is_local:
        k0 = max(int(np.floor((floor_z + band_lo) / res)) - gl[2], 0)
        k1 = min(int(np.ceil((floor_z + band_hi) / res)) - gl[2], nz_grid)
        S = L[:, :, k0:k1]
        nbz = max(k1 - k0, 1)
        n_occ = (S == 1).sum(2); n_free = (S == 0).sum(2); n_unk = nbz - n_occ - n_free
        f0 = max(int(np.floor((floor_z - FLOOR_TOL) / res)) - gl[2], 0)
        f1 = min(int(np.ceil((floor_z + FLOOR_TOL) / res)) - gl[2], nz_grid)
        floor_seen = (L[:, :, f0:f1] == 1).any(2)
        c0 = max(k1, 1)
        # Overhead ceiling: occupied voxel above body band with observed free air right underneath
        # (ignores vertical exterior walls/trees and open sky outside ground-floor windows)
        ceil_seen = ((L[:, :, c0:] == 1) & (L[:, :, c0 - 1:-1] == 0)).any(2) if c0 < nz_grid else np.zeros(shape, bool)
    else:
        # Vectorized per-column slicing for ramps and split-level floors
        kz = np.arange(nz_grid, dtype=np.int32)[None, None, :]
        k0 = np.clip(np.floor((fz_xy + band_lo) / res).astype(np.int32) - gl[2], 0, nz_grid - 1)[:, :, None]
        k1 = np.clip(np.ceil((fz_xy + band_hi) / res).astype(np.int32) - gl[2], 1, nz_grid)[:, :, None]
        in_band = (kz >= k0) & (kz < k1)
        nbz = np.maximum(in_band.sum(2), 1)
        n_occ = (in_band & (L == 1)).sum(2)
        n_free = (in_band & (L == 0)).sum(2)
        n_unk = nbz - n_occ - n_free
        f0 = np.clip(np.floor((fz_xy - FLOOR_TOL) / res).astype(np.int32) - gl[2], 0, nz_grid - 1)[:, :, None]
        f1 = np.clip(np.ceil((fz_xy + FLOOR_TOL) / res).astype(np.int32) - gl[2], 1, nz_grid)[:, :, None]
        floor_seen = ((kz >= f0) & (kz < f1) & (L == 1)).any(2)
        above = kz >= np.maximum(k1, 1)
        ovh = np.zeros_like(L, bool)
        ovh[:, :, 1:] = (L[:, :, 1:] == 1) & (L[:, :, :-1] == 0)
        ceil_seen = (above & ovh).any(2)
    ij = np.floor(traj_xy / res).astype(np.int64) - gl[:2]
    ij = ij[((ij >= 0) & (ij < np.array(shape))).all(1)]
    seed = np.zeros(shape, bool); seed[ij[:, 0], ij[:, 1]] = True
    domain = ndimage.distance_transform_edt(~seed) * res <= radius
    blocked = n_occ > 0
    open_ = ~blocked & (n_free >= OPEN_MIN * nbz)
    unknown = ~blocked & (n_unk >= UNK_MIN * nbz) & domain
    b = max(1, int(round(body_m / res)))
    ker = np.ones((b, b), bool)
    # Eroded C-space: centers where a body_m square fits without touching any obstacle.
    # Dilation back gives the walkable floor footprint (for display/area), while standpoints
    # and geodesic walking paths stay strictly inside the eroded C-space.
    eroded = ndimage.binary_erosion(open_, ker)
    walk = ndimage.binary_dilation(eroded, ker) & open_
    lab, _ = ndimage.label(eroded, S4)
    # Connect walked rooms safely: grow trajectory seed up to b//2 steps strictly inside open_
    # (never crosses walls), so walking slightly off-center in a narrow room still connects it.
    seed_open = seed & open_
    for _ in range(max(1, b // 2)):
        seed_open = ndimage.binary_dilation(seed_open, S4) & open_
    ids = np.unique(lab[seed_open & eroded]); ids = ids[ids > 0]
    stand_reach = np.isin(lab, ids)
    reach = ndimage.binary_dilation(stand_reach, ker) & open_
    # Dual indoor support for cut-off regions:
    #   1) floor_seen >= SUPPORT_MIN (excludes upper-floor windows & voids)
    #   2) ceil_seen  >= CEIL_SUPPORT_MIN on indoor scans (excludes ground-floor streets/courtyards
    #      seen through windows, which have flat ground at z=0 but open sky above).
    off_stand = eroded & ~stand_reach & domain
    olab, no = ndimage.label(off_stand, S4)
    if no:
        idx_c = np.arange(1, no + 1)
        f_share = np.asarray(ndimage.mean(floor_seen, olab, idx_c))
        c_share = np.asarray(ndimage.mean(ceil_seen, olab, idx_c))
        indoor_ok = (f_share >= SUPPORT_MIN) & (c_share >= CEIL_SUPPORT_MIN if ceil_z is not None else True)
        stand_cut = np.isin(olab, np.flatnonzero(indoor_ok) + 1)
    else:
        stand_cut = np.zeros(shape, bool)
    stand_nofloor = off_stand & ~stand_cut
    cut = ndimage.binary_dilation(stand_cut, ker) & open_ & ~reach
    nofloor = (walk & ~reach & domain) & ~cut
    # C-space geodesic walking distance along feasible standpoints
    dist = geodesic(stand_reach, seed_open & stand_reach, res)
    front = unknown & ndimage.binary_dilation(reach, S4)
    ulab, _ = ndimage.label(unknown, S4)
    usize = np.bincount(ulab.ravel())
    flab, _ = ndimage.label(front, S8)
    dnear = ndimage.grey_erosion(np.where(np.isfinite(dist), dist, 1e9), footprint=np.ones((b + 2, b + 2), bool))
    ops = []
    for i, sl in enumerate(ndimage.find_objects(flab), 1):
        m = flab[sl] == i
        ii, jj = np.nonzero(m)
        width = (max(np.ptp(ii), np.ptp(jj)) + 1) * res
        beyond = float(usize[np.unique(ulab[sl][m])].sum()) * res * res
        if width < MIN_WIDTH_M or beyond < MIN_BEYOND_M2:
            continue
        c = (np.array([ii.mean() + sl[0].start, jj.mean() + sl[1].start]) + gl[:2] + 0.5) * res
        wm = float(dnear[sl][m].min())
        ops.append(dict(xy=[round(float(c[0]), 2), round(float(c[1]), 2)], width_m=round(float(width), 1),
                        beyond_m2=round(beyond, 1), walk_m=round(wm, 1) if wm < 1e8 else None, _id=i))
    opening = np.isin(flab, [o["_id"] for o in ops])
    clab, nc = ndimage.label(cut, S4)
    return dict(blocked=blocked, open=open_, unknown=unknown, walk=walk, reach=reach, cut=cut,
                nofloor=nofloor, stand_reach=stand_reach, stand_cut=stand_cut, stand_nofloor=stand_nofloor,
                floor_seen=floor_seen, ceil_seen=ceil_seen, ceil_z=ceil_z,
                floor_z_xy=fz_xy, local_floor=is_local,
                floor_seen_share=dict(reach=float(floor_seen[reach].mean()) if reach.any() else 0.0,
                                      cut=float(floor_seen[cut].mean()) if cut.any() else 0.0,
                                      nofloor=float(floor_seen[nofloor].mean()) if nofloor.any() else 0.0),
                ceil_seen_share=dict(reach=float(ceil_seen[reach].mean()) if reach.any() else 0.0,
                                     cut=float(ceil_seen[cut].mean()) if cut.any() else 0.0,
                                     nofloor=float(ceil_seen[nofloor].mean()) if nofloor.any() else 0.0),
                cut_lab=clab, opening=opening, openings=ops, dist=dist, domain=domain, seed=seed,
                gl=gl[:2], res=res, floor_z=floor_z, body_m=body_m, band=band_use,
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
        K = int(np.ceil(d.max() / step)) if len(d) else 0
        blk = np.zeros(len(a), bool)
        for k in range(1, K + 1):
            t = k * step
            act = (t < d - skip_end) & ~blk
            if not act.any():
                if t > d.max():
                    break
                continue
            p = a[act] + t * u[act]
            c = np.floor(p / res).astype(np.int64) - gl
            inside = ((c >= 0) & (c < sh)).all(1)
            hit = np.zeros(len(c), bool)
            ci = c[inside]
            hit[inside] = L[ci[:, 0], ci[:, 1], ci[:, 2]] == 1
            idx = np.flatnonzero(act)
            blk[idx[hit]] = True
        out[s:s + chunk] = blk
    return out
