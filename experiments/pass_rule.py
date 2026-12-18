"""Can the pass rule fail less good surface and keep the same worst-case gap?

    python pass_rule.py          # virtual office and institute, about 3 min -> pass_rule.json

The numbers behind the question to Stefan in the mail of 14.12. Two rules for a patch:
  strict   (the tool) every expected cell of s = 5 cm holds a point;
  3x3      every expected cell of h = s/2 = 2.5 cm holds a point, or one of its 8 neighbours
           on the same plane does.

Both keep every surface point within sqrt(2) * s = 7.1 cm of a sample, linear in s:
  strict   the sample lies in the same s-cell, at most its diagonal away;
  3x3      a cell and its neighbour fit into a block of 2h x 2h, whose diagonal is
           sqrt(2) * 2h = sqrt(2) * s.
(In the plane of the cells; on a tilted surface both grow by 1 / |n_dom|.) Whatever passes
strict also passes 3x3, because the four h-cells of an s-cell are neighbours of each other.

What differs is how much good surface fails:
  virtual office  after the first walk, against the true distance to the nearest point;
  institute       what the tool would show if it used the 3x3 rule.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from scanq import assess as A, quality, session   # noqa: E402

S_REQ = 0.05
SAME_DOT = 0.90      # same plane: the normals agree this well, and
SAME_TOL = 0.06      # m, the neighbour's points lie this close to it (values of quality.evaluate)
EVALUATE = quality.evaluate

# first walk of the virtual office, as in export_sim_3d.py: (x, y[, pause in s])
WALK_1 = [
    (1.4, 6.0, 1.0), (2.75, 6.0),
    (2.75, 8.2), (1.8, 8.8), (1.8, 9.5), (3.8, 9.5), (4.6, 8.5), (2.75, 8.2), (2.75, 6.0),
    (2.75, 3.8), (1.8, 3.2), (1.8, 2.6), (2.6, 2.2), (2.75, 3.8), (2.75, 6.0),
    (6.0, 6.0), (8.75, 6.0), (8.75, 8.0, 1.0), (8.75, 6.0), (12.0, 6.0, 1.0),
    (8.75, 6.0), (3.0, 6.0),
]


def passes_3x3(v):
    """Per patch: does every expected h-cell have a point in its 3 x 3 neighbourhood?
    v: the arrays of quality.evaluate (H hits and E expected cells, both per h-cell)."""
    H, E, nbr, nb = v["H"], v["E"], v["nbr"], v["nb"]
    dom, normal, on_plane, centre, mask = v["dom"], v["normal"], v["pc"], v["c_own"], v["V"]["mask"]
    P = np.zeros((len(H), nb + 2, nb + 2), bool)          # each patch with a rim of one cell
    P[:, 1:-1, 1:-1] = H
    # step to the neighbour: (which of its cells, where they go in the rim)
    edge = {-1: (slice(-1, None), slice(0, 1)), 0: (slice(None), slice(1, -1)), 1: (slice(0, 1), slice(-1, None))}
    for d, (a, b) in quality.PLANE_AXES.items():
        for da, db, dd in itertools.product((-1, 0, 1), repeat=3):
            if da == 0 and db == 0:
                continue                                  # in front and behind: already in H
            off = [0, 0, 0]; off[a], off[b], off[d] = da, db, dd
            r = nbr[:, quality.OFFS27.index(tuple(off))]
            i = np.flatnonzero((dom == d) & (r >= 0)); r = r[i]
            same = ((dom[r] == d) & (np.einsum("ni,ni->n", normal[i], normal[r]) >= SAME_DOT)
                    & (np.abs(np.einsum("ni,ni->n", normal[i], centre[r] - on_plane[i])) <= SAME_TOL))
            i, r = i[same], r[same]
            (from_a, to_a), (from_b, to_b) = edge[da], edge[db]
            P[i, to_a, to_b] |= mask[r, d].reshape(-1, nb, nb)[:, from_a, from_b]
    near = ndimage.maximum_filter(P, size=(1, 3, 3))[:, 1:-1, 1:-1]
    return (near | ~E).reshape(len(E), -1).all(1)


def evaluate_3x3(store, **kw):
    """quality.evaluate under the 3x3 rule: a patch that only this rule passes gets spacing s.
    The expected cells are read from quality.evaluate as it returns, so both rules judge the
    same cells and the tool stays as it is."""
    assert abs(store.g / store.nb - S_REQ / 2) < 1e-9, "the store must hold cells of s/2"
    v = {}

    def on_return(frame, event, _):
        if event == "return" and frame.f_code is EVALUATE.__code__:
            v.update(frame.f_locals)

    sys.setprofile(on_return)
    try:
        Q = EVALUATE(store, **kw)
    finally:
        sys.setprofile(None)
    strict = Q["achieved"] <= S_REQ + 1e-9
    ok = passes_3x3(v)[Q["row"]]
    assert ok[strict].all(), "whatever passes strict must pass 3x3"
    Q["achieved"] = np.where(ok & ~strict, S_REQ, Q["achieved"])
    return Q


def both_rules(B):
    """The tool's assessment as it is, and with the 3x3 rule in its place."""
    R = A.assess(B, s_req=S_REQ, log=lambda *a: None)
    quality.evaluate = evaluate_3x3
    try:
        R3 = A.assess(B, s_req=S_REQ, log=lambda *a: None)
    finally:
        quality.evaluate = EVALUATE
    return R, R3


def office():
    import open3d as o3d
    from experiments import sim_scan as SS
    mesh, V, T, L, boxes = SS.build_office_complex()
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    t, p, rot = SS.waypoints_to_traj(WALK_1, speed=0.85, hz=10.0)
    sweeps, pts, tids = SS.simulate_walk(rc, t, p, rot)
    R, R3 = both_rules(SS.build_scanq_state("virtual_office", sweeps, t, p))
    page = json.loads((ROOT / "out" / "virtual_office" / "scanq" / "quality.json").read_text(encoding="utf-8"))["summary"]
    assert all(R["summary"][k] == page[k] for k in ("met_pct", "surface_m2")), "not the scan on the virtual office page"
    gt, _, _, gt_nrm = SS.sample_gt_building(V, T, L, spacing=SS.GT_LATTICE_M, boxes=boxes, lattice=True)
    hits = SS.filter_building_scan_pts(pts, tids, L)
    out = {}
    for rule, Q in (("strict", R["Q"]), ("3x3", R3["Q"])):          # both on the surface the tool grades
        a = SS.patch_validation(dict(R, Q=Q), gt, gt_nrm, hits, rc, L, s_req=S_REQ)
        x = a["sqrt2_s"]
        out[rule] = dict(compared_m2=a["matched_building_m2"], pass_pct=x["scanq_pass_pct"], true_pct=x["gt_pass_pct"],
                         wrong_pass_pct=x["false_pass_pct"], wrong_pass_m2=x["fp_m2"], wrong_fail_m2=x["fn_m2"])
    return out


def building(scan="institutGesamt"):
    R, R3 = both_rules(session.load_or_build(scan))
    graded = R["graded"] & ~R["outside"]
    area = R["Q"]["area"][graded]
    out = {}
    for rule, r in (("strict", R), ("3x3", R3)):
        s = r["summary"]
        ok = r["Q"]["achieved"][graded] <= S_REQ + 1e-9
        out[rule] = dict(pass_pct=s["met_pct"], surface_m2=s["surface_m2"], priority_places=s["priority_actions"],
                         pass_pct_same_surface=round(100 * float(area[ok].sum() / area.sum()), 1))
    return out


if __name__ == "__main__":
    res = dict(s_m=S_REQ, bound_cm=round(100 * 2 ** 0.5 * S_REQ, 1), virtual_office_first_walk=office(), institutGesamt=building())
    o, b = res["virtual_office_first_walk"], res["institutGesamt"]
    print(f"Virtual office after the first walk, on the {o['strict']['compared_m2']} m2 that can be compared with the truth")
    for rule, x in o.items():
        print(f"  {rule:7s} passes {x['pass_pct']:.1f} %, truly within {res['bound_cm']} cm: {x['true_pct']:.1f} %"
              f" | wrong passes {x['wrong_pass_pct']:.2f} % | good surface that fails {x['wrong_fail_m2']:.1f} m2")
    print("Institute")
    for rule, x in b.items():
        print(f"  {rule:7s} passes {x['pass_pct']:.1f} % of {x['surface_m2']:.1f} m2, {x['priority_places']} priority places"
              f" | on the surface graded today: {x['pass_pct_same_surface']:.1f} %")
    (HERE / "pass_rule.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
