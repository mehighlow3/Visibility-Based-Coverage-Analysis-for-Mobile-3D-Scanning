"""A second session closes what the first one left: test with two real scans.

    python two_sessions.py [first] [second]      -> two_sessions.json

The first scan is assessed on its own: deficient patches, and for each the floor cells
a scan from there is predicted to fix it. The second scan (another day, same building)
is registered to the first, its sweeps are added to the same octree, and its patch
store is MERGED into the first one (no points are kept from either session).

Prediction test: the second walk was not planned with the action list. For the
deficient patches of session 1:
   predicted   some cell within NEAR m of the second walk is in the patch's standpoint set
   outcome     the patch meets the requirement after the merge
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scanq import assess as A, build, grid, io, plan, session   # noqa: E402
from scanq.store import Lookup                                   # noqa: E402

NEAR = 1.0
S_REQ = 0.05


def register(src_pcd, dst_pcd, seeds=3, log=print):
    """Rigid transform src -> dst from the vendor's registered clouds (the same frame as
    the trajectories): FPFH + RANSAC at 0.4 m, then point-to-plane ICP at 0.1 m.
    Both frames are gravity-aligned, so a correct result is a rotation about the
    vertical; the tilt of the result is returned as a check."""
    import open3d as o3d
    reg = o3d.pipelines.registration

    def load(p):
        pc = o3d.io.read_point_cloud(str(p))
        out = []
        for v in (0.4, 0.1):
            q = pc.voxel_down_sample(v)
            q.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=v * 4, max_nn=30))
            out.append(q)
        return out
    s4, s1 = load(src_pcd); d4, d1 = load(dst_pcd)
    fs = reg.compute_fpfh_feature(s4, o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=100))
    fd = reg.compute_fpfh_feature(d4, o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=100))
    best = None
    for seed in range(seeds):
        o3d.utility.random.seed(seed)
        g = reg.registration_ransac_based_on_feature_matching(
            s4, d4, fs, fd, True, 0.6, reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(0.6)],
            reg.RANSACConvergenceCriteria(200_000, 0.999))
        T = g.transformation
        for thr in (0.4, 0.2, 0.1):
            r = reg.registration_icp(s1, d1, thr, T, reg.TransformationEstimationPointToPlane(),
                                     reg.ICPConvergenceCriteria(max_iteration=60))
            T = r.transformation
        tilt = float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))
        log(f"    registration seed {seed}: fitness {r.fitness:.3f}, rmse {r.inlier_rmse*100:.1f} cm, "
            f"tilt {tilt:.2f} deg, dz {T[2,3]:+.2f} m")
        if best is None or r.fitness > best[1]:
            best = (np.asarray(T), float(r.fitness), float(r.inlier_rmse), tilt)
    return best


def registration(first, second, seeds=3):
    """The transform second -> first, from the file of an earlier run or registered now, with its
    quality: (T, dict(fitness, rmse_cm, tilt_deg, rotation_deg, shift_m))."""
    f = HERE / f"two_sessions_T_{second}.npz"
    if f.exists():
        z = np.load(f); T, fit, rmse, tilt = z["T"], float(z["fit"]), float(z["rmse"]), float(z["tilt"])
    else:
        T, fit, rmse, tilt = register(*(io.SCANS / s / "recalculate_result.pcd" for s in (second, first)), seeds=seeds)
        np.savez(f, T=T, fit=fit, rmse=rmse, tilt=tilt)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
    q = dict(fitness=round(fit, 3), rmse_cm=round(rmse * 100, 1), tilt_deg=round(tilt, 2),
             rotation_deg=round(ang, 1), shift_m=round(float(np.linalg.norm(T[:3, 3])), 2))
    print(f"  {second} -> {first}: fitness {q['fitness']}, rmse {q['rmse_cm']} cm, rotation {q['rotation_deg']} deg "
          f"(tilt {q['tilt_deg']} deg), shift {q['shift_m']} m, dz {T[2, 3]:+.2f} m", flush=True)
    return T, q


def main(first, second):
    T, reg = registration(first, second)
    if reg["tilt_deg"] > 3.0 or reg["fitness"] < 0.6:
        print("  registration fails the checks (tilt > 3 deg or fitness < 0.6): not running the test")
        return
    B1 = session.load_or_build(first)
    R1 = A.assess(B1, s_req=S_REQ)
    Q1, idx, F = R1["Q"], R1["idx"], R1["F"]
    area, centre = Q1["area"][idx], Q1["centre"][idx, :2]

    B2 = build.build(second, T=T, into=(B1["tree"], B1["store"]))
    B1["tree"].updateInnerOccupancy()
    n_before = B1["store"].n_rows
    B1["store"].merge(B2["store"])
    Rm = A.assess(dict(B1, traj=np.vstack([B1["traj"], B2["traj"]]), el_hist=B1["el_hist"] + B2["el_hist"]),
                  s_req=S_REQ, lattice_traj=B1["traj_full"])
    row = Lookup(Rm["Q"]["ijk"])(Q1["ijk"][idx])
    fixed = (row >= 0) & (Rm["Q"]["achieved"][row] <= S_REQ + 1e-9)

    p2 = B2["traj"][:, :2]
    walk2 = cKDTree(p2)
    pred = plan.viewed_from(R1["V"], np.flatnonzero(walk2.query(plan.centres(R1["S"]))[0] <= NEAR))
    near = walk2.query(centre)[0] <= 6.0                           # comparison set: same neighbourhood

    def share(m):
        return dict(fixed_share=round(float(area[m & fixed].sum()) / max(float(area[m].sum()), 1e-9), 3),
                    area_m2=round(float(area[m].sum()), 1))
    ij, ok = grid.cells(p2, F)
    ij = ij[ok]
    rows = [dict(id=a["id"], kind=a["kind"], xy=a["xy"], gain_m2=a["gain_m2"], fixed_share=share(R1["covered"] == i)["fixed_share"])
            for i, a in enumerate(R1["actions"]) if walk2.query(a["xy"])[0] <= 1.5]
    res = dict(first=first, second=second, registration=reg,
               second_path_m=round(float(np.linalg.norm(np.diff(p2, axis=0), axis=1).sum()), 1),
               second_path_on_first_floor={k: round(float(F[k][ij[:, 0], ij[:, 1]].mean()), 2) for k in ("reach", "cut", "unknown")},
               store=dict(patches_first=int(n_before), patches_second=int(B2["store"].n_rows), patches_merged=int(B1["store"].n_rows)),
               before=R1["summary"], after=Rm["summary"],
               predicted_fixable=share(pred),
               not_predicted_within_6m=share(~pred & near),
               not_predicted_elsewhere=share(~pred & ~near),
               predicted_by_kind={n: share(pred & (R1["kind"] == k)) for k, n in enumerate(plan.KIND_NAMES)},
               actions_on_second_path=rows)
    json.dump(res, open(HERE / "two_sessions.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("before", "after")}, indent=1))
    print("  met before", R1["summary"]["met_pct"], "% -> after", Rm["summary"]["met_pct"], "%")


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) > 2 else ("institutGesamt", "20260827172211")))
