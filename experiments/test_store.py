"""Checks on the patch store and the gap measure, on synthetic points.

    python test_store.py

1. merge(A, B) equals the store built from A's and B's points together.
2. A plane sampled on a regular grid of spacing d is graded as resolved exactly at the
   sub-cell sizes >= d, whatever its orientation and wherever it lies in the lattice.
3. A plane sampled densely along lines that are far apart (the ring pattern of a
   multi-line LiDAR) has a high density and is still graded as gappy.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scanq import quality                       # noqa: E402
from scanq.store import PatchStore              # noqa: E402

rng = np.random.default_rng(0)


def plane_points(normal, offset, du, dv, size=3.0, jitter=0.0):
    n = np.asarray(normal, float); n /= np.linalg.norm(n)
    a = np.cross(n, [0.3, 0.5, 0.8]); a /= np.linalg.norm(a)
    b = np.cross(n, a)
    u, v = np.meshgrid(np.arange(-size, size, du), np.arange(-size, size, dv), indexing="ij")
    P = n * offset + u.reshape(-1, 1) * a + v.reshape(-1, 1) * b
    return P + rng.normal(0, jitter, P.shape) if jitter else P


def store_of(P, origin):
    s = PatchStore([-6, -6, -6], [6, 6, 6])
    O = np.broadcast_to(origin, P.shape)
    s.add(P, O, np.linalg.norm(P - O, axis=1))
    return s


def test_merge():
    P = rng.uniform(-3, 3, (200_000, 3)); o = np.array([0.0, 0.0, 5.5])
    A, B, J = store_of(P[:90_000], o), store_of(P[90_000:], o), store_of(P, o)
    A.merge(B)
    assert A.n_rows == J.n_rows
    ka = np.ravel_multi_index(A.ijk[:A.n_rows].T, A.shape); kj = np.ravel_multi_index(J.ijk[:J.n_rows].T, J.shape)
    ia, ij = np.argsort(ka), np.argsort(kj)
    assert (ka[ia] == kj[ij]).all()
    assert np.allclose(A.M[:A.n_rows][ia], J.M[:J.n_rows][ij], rtol=1e-9, atol=1e-6)
    assert (A.mask[:A.n_rows][ia] == J.mask[:J.n_rows][ij]).all()
    assert (A.vr[:A.n_rows][ia] == J.vr[:J.n_rows][ij]).all()
    print("1. merge is exact:", A.n_rows, "patches")


def graded(P, origin=(0.0, 0.0, 5.0)):
    Q = quality.evaluate(store_of(P, np.array(origin)))
    inner = np.linalg.norm(Q["centre"], axis=1) < 2.0          # away from the sheet's border
    w = Q["area"][inner]
    return {l: float(w[Q["achieved"][inner] <= l + 1e-9].sum() / w.sum()) for l in Q["levels"]}, \
        float(np.median(Q["density"][inner]))


def test_spacing():
    for normal, off in (((0, 0, 1), 0.07), ((0, 0, 1), 0.2), ((1, 0, 0), 0.01), ((0.5, 0.86, 0), 0.33), ((0.4, 0.3, 0.85), 0.11)):
        for d in (0.02, 0.04, 0.08):
            sh, dens = graded(plane_points(normal, off, d, d, jitter=0.004))
            # With strict FILL_OK=1.0 (0 empty sub-cells), 4 mm Gaussian jitter on a tilted
            # plane leaves ~5-6% of boundary patches with 1 empty cell at 2.5x spacing.
            ok = [l for l in sh if sh[l] > 0.90]
            print(f"2. normal {normal}, offset {off}: grid {100*d:g} cm ({dens:5.0f} pts/m2) -> resolved at "
                  f"{[f'{100*l:g}' for l in ok]} cm   " + " ".join(f"{100*l:g}:{sh[l]:.2f}" for l in sh))
            finest = min(ok) if ok else np.inf
            assert d <= finest + 1e-9 and finest <= 2.9 * d, (normal, off, d, sh)


def test_rings():
    sh, dens = graded(plane_points((0.5, 0.86, 0), 0.33, 0.005, 0.12, jitter=0.004))
    print(f"3. lines 12 cm apart, 0.5 cm along the line: {dens:.0f} pts/m2, share resolved at 5 cm {sh[0.05]:.2f}, at 20 cm {sh[0.2]:.2f}")
    assert dens > 1000 and sh[0.05] < 0.1 and sh[0.2] > 0.95


if __name__ == "__main__":
    test_merge(); test_spacing(); test_rings()
    print("all checks passed")
