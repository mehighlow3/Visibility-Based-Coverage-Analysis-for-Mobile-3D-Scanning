"""From deficient patches to actions: where would the sensor have to be?

A requirement on a patch (point spacing <= s) is turned into a viewing condition
the sensor can meet: range <= R(s), incidence <= max_inc, inside the elevation
range the sensor covers, with a free line of sight. The set of floor cells that
satisfy it for a patch is that patch's STANDPOINT SET. Its relation to the floor
map decides the action:

    closer    a standpoint on floor reachable from the walk   -> stand there
    enter     only on walkable floor cut off from the walk    -> get into that space
    no_floor  only in free space with no floor seen under it  -> not a place to stand: the patch
                                                                 is outside a window or across a void
    explore   only in space never observed                    -> unknown, go and look
    blocked   candidates exist, all lines of sight obstructed -> go around / move something
    beyond    no floor cell within range and angle at all     -> not reachable with this sensor
                                                                 from the floor (height, range)

Summing the area of deficient patches over the standpoint sets gives, for every
floor cell, the surface area a scan from there would bring up to the requirement.
That field is the utility of a next-best-view planner; the action list is its
greedy maximisation (set cover).
"""
import numpy as np
from scipy import sparse

from . import grid

# Kind of a deficient patch: what has to happen to fix it (see above). The first three are places to
# go to. AGAIN: seen within R before, and no floor views it closer than before; only a repeat look
# from the same distance is left. Set by assess.py when second looks are not planned.
KIND_NAMES = ("closer", "enter", "explore", "no_floor", "blocked", "beyond", "again")
CLOSER, ENTER, EXPLORE, NO_FLOOR, BLOCKED, BEYOND, AGAIN = range(7)
# Floor under a standpoint cell (0: none), and the kind of patch it makes
REACH, CUT, UNK, AIR = 1, 2, 3, 4
FLOOR_OF = {CLOSER: REACH, ENTER: CUT, EXPLORE: UNK, NO_FLOOR: AIR}

ZONE_M = 0.6                            # a place is every standpoint cell within this of the best one
MAX_PLACES = {CLOSER: 20, ENTER: 15, EXPLORE: 10}
CHUNK = 1500                            # targets per batch


def stand_cells(F, cell=0.20):
    """Coarse standpoint lattice from the floor map: class and walking distance per cell.
    REACH and CUT use the eroded C-space (stand_reach, stand_cut) so every standpoint
    center is guaranteed to have full body clearance and a collision-free path."""
    k = max(1, int(round(cell / F["res"])))
    sh = (F["reach"].shape[0] // k, F["reach"].shape[1] // k)

    def pool(a, f):
        return f(a[:sh[0] * k, :sh[1] * k].reshape(sh[0], k, sh[1], k), axis=(1, 3))
    need = (k * k + 1) // 2
    cls = np.zeros(sh, np.int8)
    cls[pool(F["unknown"], np.sum) >= need] = UNK
    cls[pool(F["nofloor"], np.sum) >= need] = AIR
    # Every pixel of stand_reach / stand_cut is already eroded by BODY_M (full clearance).
    # Requiring all k*k sub-cells keeps every standpoint center strictly inside C-space (>= body_m/2 clearance).
    cls[pool(F["stand_cut"], np.sum) == k * k] = CUT
    cls[pool(F["stand_reach"], np.sum) == k * k] = REACH
    floor = pool(F["floor_z_xy"], np.mean) if F["local_floor"] else np.full(sh, F["floor_z"])
    return dict(cls=cls, dist=pool(F["dist"], np.min), floor=floor, cell=k * F["res"], origin=F["gl"] * F["res"])


def centres(S):
    """(x, y) of every standpoint cell, in the row order of V."""
    ij = np.indices(S["cls"].shape).reshape(2, -1).T
    return S["origin"] + (ij + 0.5) * S["cell"]


def viewed_from(V, cells):
    """Which targets the given standpoint cells (indices) view, together."""
    return np.asarray(V[cells].sum(0)).ravel() > 0


def standpoints(Q, idx, F, G, R, max_inc_deg, el, sensor_h, cell=0.20, Rt=None, r_min=0.50):
    """Visibility of target patches idx from the standpoint lattice.
    Returns (S, V): V is a sparse bool matrix cells x targets, true where the cell views
    the target within [r_min, R], under the incidence limit, with a free line of sight.
    Evaluates LOS hierarchically (REACH -> CUT -> AIR -> UNK) skipping lower-precedence
    rays for targets already resolved by a higher-precedence class (exact output, ~2x faster).
    Rt: a tighter range limit per target (a patch already seen within R: closer than
    before). S["Vc"] is V restricted to the pairs within Rt."""
    S = stand_cells(F, cell)
    cls, c, org = S["cls"], S["cell"], S["origin"]
    sh = cls.shape
    Rt = np.full(len(idx), float(R)) if Rt is None else np.minimum(np.asarray(Rt, float), R)
    rad = int(np.ceil(R / c))
    oi, oj = np.meshgrid(np.arange(-rad, rad + 1), np.arange(-rad, rad + 1), indexing="ij")
    keep = oi ** 2 + oj ** 2 <= rad ** 2
    oi, oj = oi[keep], oj[keep]
    cmin = np.cos(np.radians(max_inc_deg))
    centre, normal, two = Q["centre"][idx], Q["normal"][idx], Q["two_sided"][idx]
    rows, cols, near = [], [], []
    geo = np.zeros(len(idx), bool)          # some cell meets range/angle (ignoring line of sight)
    for s in range(0, len(idx), CHUNK):
        cc, nn, tt = centre[s:s + CHUNK], normal[s:s + CHUNK], two[s:s + CHUNK]
        ci = np.floor((cc[:, 0] - org[0]) / c).astype(np.int64)[:, None] + oi[None, :]
        cj = np.floor((cc[:, 1] - org[1]) / c).astype(np.int64)[:, None] + oj[None, :]
        ok = (ci >= 0) & (ci < sh[0]) & (cj >= 0) & (cj < sh[1])
        ti, k = np.nonzero(ok)
        ci, cj = ci[ti, k], cj[ti, k]
        k_cls = cls[ci, cj]
        m = k_cls > 0
        ti, ci, cj, k_cls = ti[m], ci[m], cj[m], k_cls[m]
        P0 = np.column_stack([org[0] + (ci + 0.5) * c, org[1] + (cj + 0.5) * c, S["floor"][ci, cj] + sensor_h])
        v = cc[ti] - P0
        r = np.linalg.norm(v, axis=1)
        cosi = -np.einsum("ni,ni->n", v, nn[ti]) / np.maximum(r, 1e-9)
        cosi = np.where(tt[ti], np.abs(cosi), cosi)
        elev = np.degrees(np.arcsin(np.clip(v[:, 2] / np.maximum(r, 1e-9), -1, 1)))
        m = (r <= R) & (r >= r_min) & (cosi >= cmin) & (elev >= el[0]) & (elev <= el[1])
        ti, ci, cj, k_cls, P0, r = ti[m], ci[m], cj[m], k_cls[m], P0[m], r[m]
        if not len(ti):
            continue
        geo[s + np.unique(ti)] = True
        resolved = np.zeros(len(cc), bool)
        # Strict precedence order: REACH > CUT > AIR > UNK. A target is resolved only once a
        # higher-precedence floor class has a clear view within its own limit (r <= Rt), which
        # satisfies both V (r <= R) and Vc (r <= Rt); if REACH/CUT only saw it at > Rt, lower
        # classes may still offer a closer (<= Rt) view for Vc.
        for cl_code in (REACH, CUT, AIR, UNK):
            q = np.flatnonzero((k_cls == cl_code) & ~resolved[ti])
            q = q[~grid.los_blocked(G, P0[q], cc[ti[q]])]
            in_rt = r[q] <= Rt[s + ti[q]]
            resolved[ti[q[in_rt]]] = True
            rows.append(ci[q] * sh[1] + cj[q]); cols.append(ti[q] + s); near.append(in_rt)
    rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    cols = np.concatenate(cols) if cols else np.zeros(0, np.int64)
    near = np.concatenate(near) if near else np.zeros(0, bool)
    shape = (sh[0] * sh[1], len(idx))
    V = sparse.csr_matrix((np.ones(len(rows), bool), (rows, cols)), shape=shape)
    # Vc: the pairs that are also within the target's own range limit (a better view than before)
    S["Vc"] = sparse.csr_matrix((np.ones(int(near.sum()), bool), (rows[near], cols[near])), shape=shape)
    S["geo"] = geo
    return S, V


def classify(S, V):
    """Class per target patch: the best kind of floor its standpoint set reaches.
    closer > enter > no_floor > explore; with no standpoint at all: blocked or beyond."""
    kind = np.full(V.shape[1], BLOCKED, np.int8)
    for code in (EXPLORE, NO_FLOOR, ENTER, CLOSER):
        kind[viewed_from(V, np.flatnonzero(S["cls"].ravel() == FLOOR_OF[code]))] = code
    kind[(kind == BLOCKED) & ~S["geo"]] = BEYOND
    return kind


def actions(S, V, area, kind, centre, min_gain=1.0, same_frac=0.0, d_stop=5.0):
    """Greedy set cover, kind by kind. Each action is a zone of cells around the best one.
    area: what a target is worth (expected area fixed by a full view).
    same_frac: what a view within R but not within the target's own limit (S["Vc"]) is worth, as a
    share of a full view; the rest stays to be claimed. 0 (P1 default since 07.12): only views
    within the target's own limit count, and an action's targets are only the ones it views that way.
    d_stop: fixed stop/scan overhead [m equivalent] for ROI efficiency scoring on reachable
    cells: score = gain / (walk_m + d_stop). Set d_stop=None for pure gain maximisation.
    Each action carries t (indices of its targets) and t_full (viewed within their limit).
    Returns the actions, and for every target the index of the action that covers it (-1: none)."""
    cls, dist, Vc = S["cls"].ravel(), S["dist"].ravel(), S["Vc"]
    xy = centres(S)
    ij = np.indices(S["cls"].shape).reshape(2, -1).T
    zone_r = int(round(ZONE_M / S["cell"]))
    a = float(same_frac)
    worth = a * V.astype(np.float32) + (1 - a) * Vc.astype(np.float32)
    out = []
    covered_by = np.full(len(area), -1, np.int32)
    for code, most in MAX_PLACES.items():
        on_floor = cls == FLOOR_OF[code]
        w = np.where(kind == code, area, 0.0)                    # what is left to claim
        for _ in range(most):
            gain = worth @ w
            valid = on_floor & (gain >= min_gain)
            if not valid.any():
                break
            by_walk = code == CLOSER and d_stop is not None
            score = gain / np.maximum(dist + float(d_stop), 1e-6) if by_walk else gain
            b = int(np.argmax(np.where(valid, score, -1.0)))
            zone = np.flatnonzero(on_floor & (((ij - ij[b]) ** 2).sum(1) <= zone_r ** 2))
            full = viewed_from(Vc, zone)
            # with no credit for a repeat view (a == 0) a target seen only from as close is not claimed
            got = (full if a == 0.0 else viewed_from(V, zone)) & (w > 0)
            wg = w[got] * np.where(full[got], 1.0, a)
            g, d, z = float(wg.sum()), float(dist[b]), centre[got, 2]
            walkable = np.isfinite(d)
            out.append(dict(kind=KIND_NAMES[code], xy=[round(float(v), 2) for v in xy[b]], gain_m2=round(g, 1),
                            roi=round(g / (d + float(d_stop)), 3) if walkable and d_stop is not None else None,
                            n_patches=int(got.sum()), walk_m=round(d, 1) if walkable else None,
                            target=[round(float(v), 2) for v in (centre[got] * wg[:, None]).sum(0) / max(g, 1e-9)],
                            target_z=[round(float(z.min()), 2), round(float(z.max()), 2)],
                            t=np.flatnonzero(got), t_full=full[got]))
            # a target belongs to the first action that views it fully, else to the first that views it
            covered_by[got & (full | (covered_by < 0))] = len(out) - 1
            w[got & full] = 0.0
            w[got & ~full] *= 1 - a

    def rank(x):                # what can be done now comes first, then by ROI (if reachable) or gain
        return KIND_NAMES.index(x["kind"]), -(x["gain_m2"] if x["roi"] is None else x["roi"]), -x["gain_m2"]
    return reorder(out, covered_by, rank)


def reorder(acts, covered_by, rank):
    """Sort the actions, and let covered_by point at their new places."""
    order = sorted(range(len(acts)), key=lambda i: rank(acts[i]))
    new = np.full(len(acts) + 1, -1, np.int32)                   # the last entry serves -1: covered by none
    new[order] = np.arange(len(acts))
    return [acts[i] for i in order], new[covered_by]


def utility(S, V, area):
    """Deficient area a scan from each standpoint cell would fix: the field behind the actions, for figures."""
    U = np.asarray(V.astype(np.float32) @ area).reshape(S["cls"].shape)
    U[S["cls"] == AIR] = 0.0            # nowhere to stand
    return U
