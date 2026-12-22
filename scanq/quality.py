"""Achieved sampling per surface patch, read from a PatchStore.

The measure is the largest point spacing the patch is free of gaps at, not a
density. A spinning multi-line LiDAR puts points close together along a line and
far apart across lines, so points per m^2 can be high while a strip between two
lines has nothing in it. Sampling conditions for reconstruction (epsilon-sampling)
bound the gap, so that is what is measured.

Per patch:
  * a plane (centroid, normal) from the moments of the patch and its 26 neighbours;
  * the patch's sub-cells (nb x nb, projected along the dominant axis of the normal)
    that the plane passes through inside this cell: the EXPECTED sub-cells;
  * which of them received a point (the cell's own mask, OR-ed with the two cells
    in front and behind along that axis, so a wall lying on a cell boundary is not
    split in two);
  * expected sub-cells in observed free space are dropped: the surface ends there;
  * fill = hit / expected at sub-cell sizes g/nb, 2g/nb, 4g/nb, g (s/2, s, 2s, 4s);
  * achieved spacing = the finest size with fill >= FILL_OK (default 1.0: no empty
    sub-cells allowed, guaranteeing every surface point is within sqrt(2)*s of a
    sample on axis-aligned walls/floors and <= sqrt(2)*s/|n_dom| on tilted surfaces;
    worst-case empty circle diameter <= 2*sqrt(2)*s; two-plane edges are graded
    against their dominant plane).
"""
import numpy as np
from scipy import ndimage

from .store import DIRS

FILL_OK = 1.0               # strict: no empty sub-cell allowed (clean gap bound)
PLANE_SIGMA = 0.04          # m, a patch thicker than this is not treated as one plane
MIN_POINTS = 3              # own points a patch needs to be graded
MIN_POINTS_NB = 20          # ... and points together with its 26 neighbours
MIN_EXPECTED = 8            # sub-cells; smaller plane fragments are slivers and are skipped
SAME_DOT = 0.90             # two neighbouring patches lie on the same surface if their normals agree this well
OFFS27 = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
PLANE_AXES = {0: (1, 2), 1: (0, 2), 2: (0, 1)}      # mask d is indexed [a * nb + b]


def beside(nbr, d, step):
    """Row of each patch's neighbour one step (-1 or 1) along axis d. nbr: store.neighbours(OFFS27)."""
    off = [0, 0, 0]; off[d] = step
    return nbr[:, OFFS27.index(tuple(off))]


def _plane(M):
    """centroid, eigenvalues (ascending), eigenvectors from moment rows."""
    n = np.maximum(M[:, 0], 1.0)
    c = M[:, 1:4] / n[:, None]
    C = np.empty((len(M), 3, 3))
    C[:, 0, 0] = M[:, 4] / n - c[:, 0] ** 2
    C[:, 0, 1] = C[:, 1, 0] = M[:, 5] / n - c[:, 0] * c[:, 1]
    C[:, 0, 2] = C[:, 2, 0] = M[:, 6] / n - c[:, 0] * c[:, 2]
    C[:, 1, 1] = M[:, 7] / n - c[:, 1] ** 2
    C[:, 1, 2] = C[:, 2, 1] = M[:, 8] / n - c[:, 1] * c[:, 2]
    C[:, 2, 2] = M[:, 9] / n - c[:, 2] ** 2
    w, v = np.linalg.eigh(C)
    return c, np.maximum(w, 0.0), v, C


def _fit_planes(store, nbr):
    """One plane per patch, from the patch with its neighbours, or from its own points where the
    neighbourhood is not flat. The normal points to the side the patch was seen from."""
    M = store.view()["M"]
    Mn = np.zeros((len(M), 10))
    for r in nbr.T:
        ok = r >= 0
        Mn[ok] += M[r[ok], :10]
    c_own, w_own, v_own, C_own = _plane(M)
    c_nb, w_nb, v_nb, _ = _plane(Mn)
    n = M[:, 0]
    use_nb = (np.sqrt(w_nb[:, 0]) < PLANE_SIGMA) & (np.sqrt(w_nb[:, 1]) > 0.05)
    use_own = ~use_nb & (n >= 20) & (np.sqrt(w_own[:, 0]) < PLANE_SIGMA) & (np.sqrt(w_own[:, 1]) > 0.02)
    normal = np.where(use_own[:, None], v_own[:, :, 0], v_nb[:, :, 0])
    flip = np.einsum("ni,ni->n", normal, M[:, 10:13]) > 0
    normal = np.where(flip[:, None], -normal, normal)
    return dict(n=n, centroid=c_own, cov=C_own, normal=normal, on_plane=np.where(use_own[:, None], c_own, c_nb),
                planar=use_nb | use_own, dom=np.argmax(np.abs(normal), axis=1),
                valid=(n >= MIN_POINTS) & (Mn[:, 0] >= MIN_POINTS_NB))


def _observed_free(G, P, d):
    """Where the points P (n, nb, nb, 3) on patches with dominant axis d lie in space a ray went
    through. The plane estimate can sit a centimetre inside the free cell in front of the wall, so
    "free" also requires no occupied cell one step either way along the dominant axis."""
    L = G["L"]
    c = np.floor(P / G["res"]).astype(np.int64) - G["gl"]
    sh = np.array(L.shape)
    inside = ((c >= 0) & (c < sh)).all(-1) & (c[..., d] >= 1) & (c[..., d] < sh[d] - 1)
    ci = c[inside]
    step = np.zeros(3, np.int64); step[d] = 1
    free = np.zeros(inside.shape, bool)
    free[inside] = (L[tuple(ci.T)] == 0) & (L[tuple((ci - step).T)] != 1) & (L[tuple((ci + step).T)] != 1)
    return free


def _expected_and_hit(store, nbr, P, G):
    """(E, H), each (patches, nb, nb): sub-cells the plane passes through, sub-cells that hold a point."""
    V, g, nb = store.view(), store.g, store.nb
    ijk, mask, dom = V["ijk"], V["mask"], P["dom"]
    E = np.zeros((len(ijk), nb, nb), bool)
    H, free = E.copy(), E.copy()
    sub = (np.arange(nb) + 0.5) / nb
    for d, (a, b) in PLANE_AXES.items():
        m = dom == d
        if not m.any():
            continue
        A = (ijk[m, a][:, None] + sub[None, :]) * g               # (n, nb): sub-cell centres
        B = (ijk[m, b][:, None] + sub[None, :]) * g
        A, B = A[:, :, None], B[:, None, :]
        nrm, pc = P["normal"][m][:, :, None, None], P["on_plane"][m][:, :, None, None]
        h = pc[:, d] - (nrm[:, a] * (A - pc[:, a]) + nrm[:, b] * (B - pc[:, b])) / nrm[:, d]     # height of the plane there
        lo = (ijk[m, d] * g)[:, None, None]
        E[m] = (h >= lo - 1e-6) & (h < lo + g - 1e-6)
        if G is not None:
            X = np.empty(h.shape + (3,))
            X[..., d], X[..., a], X[..., b] = h, A, B
            free[m] = _observed_free(G, X, d)
        hit = mask[m, d].copy()
        for s in (-1, 1):
            r = beside(nbr, d, s)[m]
            ok = r >= 0
            hit[ok] |= mask[r[ok], d]
        H[m] = hit.reshape(-1, nb, nb)
    if G is not None:
        # A sub-cell in observed free space has no surface in it: the surface ends there. Not a gap.
        # Only where the surrounding 10 cm have no point at all, though: OctoMap turns cells of a
        # surface seen at a grazing angle "free" (more rays pass than end there), and those cells
        # do hold points, so they stay expected.
        k = max(1, int(round(0.10 / (g / nb))))
        E &= ~free | ndimage.maximum_filter(H, size=(1, k, k))
    return E, H


def _views(vr, normal, max_inc_deg):
    """Closest range within the incidence limit, and whether the patch was seen from both sides."""
    cosv = -(DIRS @ normal.T).T                                   # (N, ND): > 0 seen from the front
    seen = np.isfinite(vr)
    good = seen & (np.abs(cosv) >= np.cos(np.radians(max_inc_deg)))
    return dict(r_best=np.where(good, vr, np.inf).min(1),
                two_sided=(seen & (cosv > 0.3)).any(1) & (seen & (cosv < -0.3)).any(1))


def _count_once(nbr, P, E, r_best, g):
    """Two patches one behind the other along the dominant axis can claim the same sub-cells of one
    surface (slightly different plane fits). The one with more points keeps them, and the closer
    view of the two. Changes E and r_best in place."""
    n, dom, normal, c, valid = (P[k] for k in ("n", "dom", "normal", "centroid", "valid"))
    for d in range(3):
        r = beside(nbr, d, 1)
        u = np.flatnonzero(valid & (dom == d) & (r >= 0))
        v = r[u]
        same = (valid[v] & (dom[v] == d) & (np.einsum("ni,ni->n", normal[u], normal[v]) >= SAME_DOT)
                & (np.abs(c[u, d] - c[v, d]) <= min(0.06, 0.35 * g)))
        u, v = u[same], v[same]
        win, lose = np.where(n[u] >= n[v], u, v), np.where(n[u] >= n[v], v, u)
        both = (E[win] & E[lose]).any((1, 2))
        win, lose = win[both], lose[both]
        E[lose] &= ~E[win]
        np.minimum.at(r_best, win, r_best[lose])


def cells(store, max_inc_deg=60.0, G=None):
    """What there is to grade, per row of the store: the plane of each patch (_fit_planes), its
    expected (E) and hit (H) sub-cells, its views (_views) and neighbours (nbr)."""
    nbr = store.neighbours(OFFS27)
    P = _fit_planes(store, nbr)
    E, H = _expected_and_hit(store, nbr, P, G)
    P.update(_views(store.view()["vr"], P["normal"], max_inc_deg))
    _count_once(nbr, P, E, P["r_best"], store.g)
    return dict(P, E=E, H=H, nbr=nbr)


def grade(store, C, fill_ok=FILL_OK):
    """Fill per level and achieved spacing of the patches in C (from cells). Returns a dict of
    arrays over the patches kept; Q["row"] is their row in the store."""
    g, nb, E, H = store.g, store.nb, C["E"], C["H"]
    N = len(E)

    def pool(X, k):
        return X.reshape(N, nb // k, k, nb // k, k).any(axis=(2, 4)).reshape(N, -1)
    fills = np.zeros((N, 4))
    n_exp_lv = np.zeros((N, 4), np.int32)                         # expected cells per level (for diagnostics)
    ks = [k for k in (1, 2, 4, 8) if nb % k == 0]
    for i, k in enumerate(ks):
        # H is pooled BEFORE it is cut to the expected cells, so that hits in a neighbouring sub-cell
        # of the same cell (across a patch boundary, on a tilted plane) are not dropped
        Ek = pool(E, k)
        n_exp_lv[:, i] = Ek.sum(1)
        fills[:, i] = (pool(H, k) & Ek).sum(1) / np.maximum(n_exp_lv[:, i], 1)
    levels = np.array([g * k / nb for k in ks])
    ok = fills[:, :len(ks)] >= fill_ok - 1e-9
    n, normal, rows = C["n"], C["normal"], np.arange(N)
    n_exp = E.reshape(N, -1).sum(1)
    area = n_exp * (g / nb) ** 2 / np.maximum(np.abs(normal[rows, C["dom"]]), 0.5)
    sigma = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", normal, C["cov"], normal), 0.0))
    Q = dict(row=rows, ijk=store.view()["ijk"], n=n, centre=np.where((n >= 1)[:, None], C["centroid"], C["on_plane"]),
             normal=normal, planar=C["planar"], dom=C["dom"], n_exp=n_exp, fills=fills, n_exp_lv=n_exp_lv, hitmask=H,
             achieved=np.where(ok.any(1), levels[np.argmax(ok, axis=1)], np.inf), area=area,
             sigma=np.where(n >= 10, sigma, np.nan), two_sided=C["two_sided"], r_best=C["r_best"],
             density=n / np.maximum(area, 1e-9))
    keep = C["valid"] & (n_exp >= MIN_EXPECTED)
    return dict({k: v[keep] for k, v in Q.items()}, levels=levels)


def evaluate(store, max_inc_deg=60.0, G=None, fill_ok=FILL_OK):
    """Per-patch quality: a dict of arrays over the patches kept.
    G: dense occupancy labels (grid.dense); if given, expected sub-cells that lie in
    observed free space are dropped, so the end of a surface is not counted as a gap."""
    return grade(store, cells(store, max_inc_deg, G), fill_ok)


def deficient(Q, s_req):
    """Patches that do not reach the required spacing."""
    return Q["achieved"] > s_req + 1e-9
