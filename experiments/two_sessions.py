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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scanq import assess as A, build, session            # noqa: E402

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


def key(ijk):
    q = ijk + (1 << 19)
    return (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2]


def main(first, second):
    from scipy.spatial import cKDTree
    out = HERE.parent / "out"
    tf = HERE / f"two_sessions_T_{second}.npz"
    if tf.exists():
        z = np.load(tf); T, fit, rmse, tilt = z["T"], float(z["fit"]), float(z["rmse"]), float(z["tilt"])
    else:
        from scanq import io
        T, fit, rmse, tilt = register(io.SCANS / second / "recalculate_result.pcd",
                                      io.SCANS / first / "recalculate_result.pcd")
        np.savez(tf, T=T, fit=fit, rmse=rmse, tilt=tilt)
    ang = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
    print(f"  {second} -> {first}: fitness {fit:.3f}, rmse {rmse*100:.1f} cm, rotation {ang:.1f} deg "
          f"(tilt {tilt:.2f} deg), shift {np.linalg.norm(T[:3,3]):.2f} m, dz {T[2,3]:+.2f} m", flush=True)
    if tilt > 3.0 or fit < 0.6:
        print("  registration fails the checks (tilt > 3 deg or fitness < 0.6): not running the test")
        return

    B1 = session.load_or_build(first)
    R1 = A.assess(B1, s_req=S_REQ)
    Q1, idx = R1["Q"], R1["idx"]
    k1 = key(Q1["ijk"][idx]); area = Q1["area"][idx]; kind = R1["kind"]

    B2 = build.build(second, T=T, into=(B1["tree"], B1["store"]))
    B1["tree"].updateInnerOccupancy()
    n_before = B1["store"].n_rows
    B1["store"].merge(B2["store"])
    Bm = dict(B1, traj=np.vstack([B1["traj"], B2["traj"]]), el_hist=B1["el_hist"] + B2["el_hist"])
    Rm = A.assess(Bm, s_req=S_REQ, lattice_traj=B1["traj_full"])
    Qm = Rm["Q"]
    km = key(Qm["ijk"]); o = np.argsort(km); pos = np.clip(np.searchsorted(km[o], k1), 0, len(km) - 1)
    hit = km[o][pos] == k1
    met2 = np.zeros(len(k1), bool)
    met2[hit] = Qm["achieved"][o[pos[hit]]] <= S_REQ + 1e-9

    S, V = R1["S"], R1["V"]
    sh = S["cls"].shape
    ci, cj = np.meshgrid(np.arange(sh[0]), np.arange(sh[1]), indexing="ij")
    cxy = np.column_stack([S["origin"][0] + (ci.ravel() + 0.5) * S["cell"], S["origin"][1] + (cj.ravel() + 0.5) * S["cell"]])
    p2 = B2["traj"][:, :2]
    on = cKDTree(p2).query(cxy)[0] <= NEAR
    pred = np.asarray(V[np.flatnonzero(on)].sum(0)).ravel() > 0
    near = cKDTree(p2).query(Q1["centre"][idx, :2])[0] <= 6.0      # comparison set: same neighbourhood
    def share(m):
        return round(float(area[m & met2].sum()) / max(float(area[m].sum()), 1e-9), 3), round(float(area[m].sum()), 1)
    F = R1["F"]
    ij = np.floor(p2 / F["res"]).astype(int) - F["gl"]
    ij = ij[((ij >= 0) & (ij < np.array(F["reach"].shape))).all(1)]
    acts = R1["actions"]
    axy = np.array([a["xy"] for a in acts]).reshape(-1, 2)
    aon = cKDTree(p2).query(axy)[0] <= 1.5
    rows = []
    for i, a in enumerate(acts):
        if aon[i]:
            m = R1["covered"] == i
            rows.append(dict(id=a["id"], kind=a["kind"], xy=a["xy"], gain_m2=a["gain_m2"], fixed_share=share(m)[0]))
    res = dict(first=first, second=second, registration=dict(fitness=round(fit, 3), rmse_cm=round(rmse * 100, 1), tilt_deg=round(tilt, 2),
                                                             rotation_deg=round(float(ang), 1), shift_m=round(float(np.linalg.norm(T[:3, 3])), 2)),
               second_path_m=round(float(np.linalg.norm(np.diff(p2, axis=0), axis=1).sum()), 1),
               second_path_on_first_floor=dict(reach=round(float(F["reach"][ij[:, 0], ij[:, 1]].mean()), 2),
                                               cut=round(float(F["cut"][ij[:, 0], ij[:, 1]].mean()), 2),
                                               unknown=round(float(F["unknown"][ij[:, 0], ij[:, 1]].mean()), 2)),
               store=dict(patches_first=int(n_before), patches_second=int(B2["store"].n_rows), patches_merged=int(B1["store"].n_rows)),
               before=R1["summary"], after=Rm["summary"],
               predicted_fixable=dict(zip(("fixed_share", "area_m2"), share(pred))),
               not_predicted_within_6m=dict(zip(("fixed_share", "area_m2"), share(~pred & near))),
               not_predicted_elsewhere=dict(zip(("fixed_share", "area_m2"), share(~pred & ~near))),
               predicted_by_kind={n: dict(zip(("fixed_share", "area_m2"), share(pred & (kind == k)))) for k, n in enumerate(A.KIND_NAMES)},
               actions_on_second_path=rows)
    json.dump(res, open(HERE / "two_sessions.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("before", "after")}, indent=1))
    print("  met before", R1["summary"]["met_pct"], "% -> after", Rm["summary"]["met_pct"], "%")


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) > 2 else ("institutGesamt", "20260827172211")))
