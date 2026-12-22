"""Building or thing? And how much of the building is hidden behind the things.

The requirement is about the building: walls, floor, ceiling. A scan of a used building
is full of furniture and clutter, which the plane model of quality.py grades badly and
which nobody wants rescanned. This module separates the two with rules on the patches
(no learned model), and estimates the building surface that received no points because
a thing stands on it or in front of it.

Classes per patch:
    wall         flat, vertical                       (cupboard fronts and doors too)
    floor        flat, horizontal, at floor height
    ceiling      flat, horizontal, facing down, above sensor height (+0.12 m, at least 1.6 m)
    other_flat   flat, tilted                         (reveals, frames, sloped parts)
    edge         not flat, where two building surfaces meet (wall-floor, wall-ceiling,
                 two walls): the patch holds two planes
    top          flat, horizontal, neither floor nor ceiling: table tops, seats, shelves
    clutter      not flat and not an edge: chairs, plants, cables, lamps, shelves with things
The first five are BUILDING, the last two are THINGS.

What the rules cannot tell: a cupboard front from a wall (both flat and vertical), a
window sill or a step from a table top (all flat, horizontal and facing up at mid
height), a wall whose upper part was not scanned from a low thing.
"""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components

from . import grid
from .store import Lookup

WALL, FLOOR, CEILING, OTHER_FLAT, EDGE, TOP, CLUTTER = range(7)
CLASS_NAMES = ("wall", "floor", "ceiling", "other_flat", "edge", "top", "clutter")
N_BUILDING = 5                      # classes below this are building
EDGE_MIN = 2                        # neighbours of each of the two surfaces
WALL_NZ = 0.35                      # |nz| < 0.35 (~20.5 deg from vertical) -> wall
HORIZ_NZ = 0.90                     # |nz| > 0.90 (~25.8 deg from horizontal) -> floor/ceiling/top
TILT_MIN_AREA = 1.0                 # m^2: minimum normal-coherent sheet area for a real tilted building surface
TILT_COS = 0.90                     # normal dot-product threshold (~25.8 deg) for coherent tilted sheet growth
OFFS26 = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]
THING_TOP_M = 2.0                   # a thing ends below this height; what goes on above is a wall
WALL_SPAN = (2.0, 3.2)              # m above the floor: a column occupied over this span is a wall
WALL_SPAN_MIN = 0.4                 # ... share of the span occupied
THING_DEPTH_M = 1.5                 # a thing column lies within this of floor a person fits on
FRONT_M = 1.0                       # "behind a thing": something occupied within this in front


def classify(Q, floor_z, sensor_h=1.55, F=None):
    """Class per patch, from the signed normal and the height above the floor (the local one, if F
    is given and has it). The sign of normal_z tells ceilings (facing down) from table tops and
    shelves (facing up), also in low rooms. Tilted flat patches count as building only as part of
    a real sheet (_real_sheets); seams between wall and floor or ceiling are edges, the rest clutter."""
    nz = Q["normal"][:, 2]
    h = Q["centre"][:, 2] - (floor_z if F is None else grid.floor_under(F, Q["centre"]))
    flat = Q["planar"]
    c = np.full(len(nz), OTHER_FLAT, np.int8)
    c[np.abs(nz) > HORIZ_NZ] = TOP
    c[(nz > HORIZ_NZ) & (h < 0.30)] = FLOOR
    c[(nz < -HORIZ_NZ) & (h >= max(1.60, float(sensor_h) + 0.12))] = CEILING
    c[np.abs(nz) < WALL_NZ] = WALL
    c[~flat] = CLUTTER

    # what the 26 neighbours of each patch are
    look = Lookup(Q["ijk"])
    nbr = np.stack([look(Q["ijk"] + np.array(d)) for d in OFFS26], 1)
    cn = np.where(nbr >= 0, c[nbr], -1)
    n_wall, n_floor, n_ceil = ((cn == k).sum(1) for k in (WALL, FLOOR, CEILING))
    n_level = np.maximum(n_floor, n_ceil)
    hn = Q["normal"][:, :2] / np.maximum(np.linalg.norm(Q["normal"][:, :2], axis=1), 1e-9)[:, None]
    S = np.zeros((len(c), 2, 2))            # scatter of the horizontal normals of the wall neighbours
    for r, w in zip(nbr.T, (cn == WALL).T):
        v = np.where(w[:, None], hn[r], 0.0)
        S += v[:, :, None] * v[:, None, :]
    two_walls = np.linalg.eigvalsh(S)[:, 0] >= EDGE_MIN          # two wall directions, each >= EDGE_MIN strong
    c[~flat & ((n_wall >= EDGE_MIN) & (n_level >= EDGE_MIN) | two_walls)] = EDGE

    tilted = np.flatnonzero(c == OTHER_FLAT)
    if len(tilted):
        seam = ((n_wall >= 1) & (n_level >= 1) | two_walls)[tilted]
        n_thing = ((cn == TOP) | (cn == CLUTTER)).sum(1)
        keep = _real_sheets(Q, tilted, nbr[tilted], seam, n_thing[tilted], (nbr >= 0).sum(1)[tilted], F)
        c[tilted[~keep]] = np.where(seam, EDGE, CLUTTER)[~keep]
    return c


def _real_sheets(Q, tilted, nbr, seam, n_thing, n_nbr, F):
    """Which tilted patches belong to a sloped building surface (soffit, pitched ceiling, ramp): a
    connected sheet with one normal direction and enough area, not a wall-floor seam, not among
    furniture, and not outside, like the roofs seen through a window."""
    at = np.full(len(Q["area"]) + 1, -1); at[tilted] = np.arange(len(tilted))     # patch -> tilted; the last entry serves -1
    i, k = np.nonzero(at[nbr] >= 0)
    j = at[nbr[i, k]]
    n = Q["normal"][tilted]
    same = np.abs(np.einsum("ni,ni->n", n[i], n[j])) >= TILT_COS
    N, sheet = connected_components(sparse.coo_matrix((same[same], (i[same], j[same])), shape=(len(tilted),) * 2), directed=False)

    def total(x):
        return np.bincount(sheet, x, N)
    d_in = np.zeros(len(tilted))                                 # m to the walkable floor
    if F is not None and (F["reach"] | F["cut"]).any():
        d_in = grid.sample(ndimage.distance_transform_edt(~(F["reach"] | F["cut"])) * F["res"], Q["centre"][tilted], F, 99.0)
    good = ((total(Q["area"][tilted]) >= TILT_MIN_AREA) & (total(seam) / total(None) < 0.40)
            & (total(n_thing) / np.maximum(total(n_nbr), 1.0) < 0.35)
            & (ndimage.median(d_in, sheet, np.arange(N)) <= 1.5))
    return good[sheet]


def is_thing(cls):
    return cls >= N_BUILDING


def _things(G, F):
    """2-D mask at the grid resolution: a low object stands there (not a wall, which is occupied up
    to near-ceiling height), next to floor a person fits on. Adapts to the room height."""
    room_h = max((F["ceil_z"] - F["floor_z"]) if F["ceil_z"] is not None else 3.0, 1.8)
    top = min(THING_TOP_M, 0.75 * room_h)
    wall_hi = min(room_h - 0.12, WALL_SPAN[1])
    wall_lo = min(top, max(0.8, wall_hi - 0.4))
    occ = G["L"] == 1
    kz = np.arange(occ.shape[2], dtype=np.int32)[None, None, :]
    floor = F["floor_z_xy"] if F["local_floor"] else F["floor_z"]
    k_low, k_top, k_w0, k_w1 = (grid.layers(G, floor, z, np.round, lo) for z, lo in ((0.3, 0), (top, 1), (wall_lo, 0), (wall_hi, 1)))
    low = (occ & (kz >= k_low) & (kz < k_top)).any(2)
    span = (kz >= k_w0) & (kz < np.maximum(k_w1, k_w0 + 1))
    wall = (span & ndimage.maximum_filter(occ, size=(3, 3, 1))).sum(2) / np.maximum(span.sum(2), 1) >= WALL_SPAN_MIN
    cand = low & ~wall
    # things stand in the room: connected, through thing columns and gaps too narrow to walk,
    # to floor a person fits on, and not deeper than a piece of furniture
    room = F["reach"] | F["cut"]
    near = ndimage.distance_transform_edt(~room) * F["res"] <= THING_DEPTH_M
    lab, _ = ndimage.label((cand | (F["open"] & ~F["walk"])) & near | room)
    return cand & near & np.isin(lab, np.unique(lab[room]))


def _label(G, p):
    """Grid label at each position, -1 (never seen) off the grid."""
    c = np.floor(p / G["res"]).astype(np.int64) - G["gl"]
    ok = ((c >= 0) & (c < np.array(G["L"].shape))).all(1)
    o = np.full(len(p), -1, np.int8)
    o[ok] = G["L"][tuple(c[ok].T)]
    return o


def _wall_columns(Q, w):
    """The wall patches w as columns: lattice (i, j), dominant axis, top layer, number of patches,
    mean position and unit normal, and whether it is a thin wall seen from both sides."""
    ijk, dom = Q["ijk"][w], Q["dom"][w]
    u, inv = np.unique((ijk[:, 0].astype(np.int64) << 22) ^ (ijk[:, 1].astype(np.int64) << 2) ^ dom, return_inverse=True)
    top = np.full(len(u), -10 ** 9); np.maximum.at(top, inv, ijk[:, 2])
    n = np.bincount(inv)
    xy, nrm = (np.column_stack([np.bincount(inv, X[w, a]) / n for a in (0, 1)]) for X in (Q["centre"], Q["normal"]))
    one = np.zeros(len(u), np.int64); one[inv] = np.arange(len(w))          # any patch of the column
    # seen from both sides, the normals cancel: use the lattice axis
    both = np.linalg.norm(nrm, axis=1) < 0.5
    nrm[both] = np.eye(2)[dom[one][both]]
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)[:, None]
    return dict(ij=ijk[one, :2], dom=dom[one], top=top, n=n, xy=xy, nrm=nrm, both=both)


# what an empty cell of a wall turns out to be (code in the last column of wall_cells)
OPENING, FEW_POINTS, BEHIND_THING, NOT_SEEN = range(4)


def _wall_cells(look, G, g, C, k):
    """The cells without a patch in lattice layer k of the wall columns C: (x, y, z, code).
    look: Lookup of all patches."""
    ij = np.column_stack([C["ij"], np.full(len(C["ij"]), k)])
    step = np.zeros_like(ij); step[np.arange(len(ij)), C["dom"]] = 1
    # no patch here, nor in the cell in front or behind (a wall on a cell boundary
    # falls into one or the other from layer to layer)
    empty = (look(ij) < 0) & (look(ij + step) < 0) & (look(ij - step) < 0)

    def cell(q):
        return np.column_stack([q[:, :2], C["dom"]])
    # the same wall can form two neighbouring columns (cell boundary): count the cell once
    e = empty & (Lookup(cell(ij)[empty])(cell(ij - step)) < 0)
    p = np.column_stack([C["xy"][e], np.full(int(e.sum()), (k + 0.5) * g)])
    nrm = np.column_stack([C["nrm"][e], np.zeros(len(p))])
    lower, upper = _label(G, p + [0, 0, -0.05]), _label(G, p + [0, 0, 0.05])       # either half of the cell's height
    front = np.zeros(len(p), bool)
    for t in np.arange(0.2, FRONT_M + 1e-9, 0.1):                                  # something in front, on either side of a thin wall
        front |= (_label(G, p + t * nrm) == 1) | C["both"][e] & (_label(G, p - t * nrm) == 1)
    return np.column_stack([p, np.select([(lower == 0) | (upper == 0), (lower == 1) | (upper == 1), front],
                                         [OPENING, FEW_POINTS, BEHIND_THING], NOT_SEEN)])


def hidden(Q, cls, G, F, g, use):
    """Building surface that received no points, estimated. use: patches to start from
    (those inside the analysis domain).
    floor: columns where a thing stands and no floor was seen under it.
    wall:  cells of a wall column (20 cm lattice) with no patch, between the floor and the
           top of the wall seen in that column, and not observed free (free = an opening).
           Split by whether something stands in front of the cell (behind a thing) or not.
    Returns areas in m2, the 2-D thing mask for the map, and the wall cells (x, y, z, code)."""
    things = _things(G, F)
    if "behind" in F:                                        # furniture mirrored in a window
        things &= ~F["behind"]
    cells = np.zeros((0, 4))
    w = np.flatnonzero((cls == WALL) & (Q["dom"] < 2) & use)
    if len(w):
        C = _wall_columns(Q, w)
        look = Lookup(Q["ijk"])
        k0 = int(np.floor((F["floor_z"] + 0.05) / g))        # lowest lattice layer above the floor
        layers = []
        for k in range(k0, int(C["top"].max()) + 1):
            m = (C["n"] >= 2) & (C["top"] > k)               # n >= 2: a wall, not a single patch
            if m.any():
                layers.append(_wall_cells(look, G, g, {key: v[m] for key, v in C.items()}, k))
        cells = np.concatenate([cells] + layers)
    m2 = np.bincount(cells[:, 3].astype(int), minlength=4) * g * g
    return dict(thing_cols=things, wall_cells=cells, things_footprint_m2=float(things.sum()) * F["res"] ** 2,
                floor_under_things_m2=float((things & ~F["floor_seen"]).sum()) * F["res"] ** 2,
                wall_behind_things_m2=float(m2[BEHIND_THING]), wall_not_seen_m2=float(m2[NOT_SEEN]))
