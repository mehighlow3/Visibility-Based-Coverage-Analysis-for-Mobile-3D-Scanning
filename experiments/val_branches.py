"""Skip a room on purpose: delete whole out-and-back branches of the walk, reassess.

    python val_branches.py build  [scan] [workers]   # one rebuild per branch (parallel, cached)
    python val_branches.py score  [scan]             # -> val_branches_<scan>.json

For each deleted branch the full scan is the ground truth, exactly:
  damage      patches that met the requirement in the full scan and no longer do
              (still sampled, worse) or have no points at all any more (unseen).
Questions, all with parameters fixed beforehand (s = 5 cm, R from the office scan):
  recall      how much of the damaged, still-sampled area does the standpoint model
              say can be fixed from the deleted path? how much do the listed actions cover?
  precision   of the area the model says a scan from the deleted path would fix,
              how much did the real walk along that path fix? (against the base rate:
              how much of ALL deficient area the full scan fixed)
  ranking     where in the action list do the standpoints on the deleted path come?
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scanq import assess as A, session            # noqa: E402

BRANCHES = {"institutGesamt": [(13, 91), (103, 143), (263, 291), (367, 516), (535, 680),
                               (680, 757), (790, 897), (939, 1088), (1097, 1220), (1234, 1356)],
            "20260827172211": [(20, 50), (60, 90), (100, 130), (140, 170)]}
S_REQ = 0.05
NEAR = 1.0          # m: a standpoint cell "on the deleted path"


def _build(args):
    scan, a, b = args
    session.load_or_build(scan, tag=f"skip_{a}_{b}", drop=[(a, b)], log=lambda s: print(f"[{a}-{b}] {s}", flush=True))
    return a, b


def key(ijk):
    q = ijk + (1 << 19)
    return (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2]


def score(scan):
    from scipy.spatial import cKDTree
    Bf = session.load_or_build(scan)
    Rf = A.assess(Bf, s_req=S_REQ)
    Qf = Rf["Q"]
    kf = key(Qf["ijk"]); of = np.argsort(kf); kfs = kf[of]
    met_f = (Qf["achieved"] <= S_REQ + 1e-9) & Rf["graded"]
    tt, tx = Bf["traj_t"], Bf["traj"]
    rows = []
    for a, b in BRANCHES[scan]:
        Ba = session.load_or_build(scan, tag=f"skip_{a}_{b}", drop=[(a, b)])
        Ra = A.assess(Ba, s_req=S_REQ, lattice_traj=Bf["traj_full"])
        Qa = Ra["Q"]
        ka = key(Qa["ijk"])
        # full-scan patches -> row in the ablated scan (or -1)
        oa = np.argsort(ka); pos = np.clip(np.searchsorted(ka[oa], kf), 0, len(ka) - 1)
        ia = np.where(ka[oa][pos] == kf, oa[pos], -1)
        present = ia >= 0
        still_met = np.zeros(len(kf), bool)
        still_met[present] = Qa["achieved"][ia[present]] <= S_REQ + 1e-9
        dmg = met_f & ~still_met
        dmg_seen = dmg & present
        area_f = Qf["area"]
        # standpoint cells on the deleted path
        S, V = Ra["S"], Ra["V"]
        sh = S["cls"].shape
        del_xy = tx[(tt >= a) & (tt < b), :2]
        path_len = float(np.linalg.norm(np.diff(del_xy, axis=0), axis=1).sum())
        ci, cj = np.meshgrid(np.arange(sh[0]), np.arange(sh[1]), indexing="ij")
        cxy = np.column_stack([S["origin"][0] + (ci.ravel() + 0.5) * S["cell"], S["origin"][1] + (cj.ravel() + 0.5) * S["cell"]])
        on_path = cKDTree(del_xy).query(cxy)[0] <= NEAR
        cls_path = S["cls"].ravel()[on_path]
        # targets of the ablated scan (deficient there)
        tgt = Ra["idx"]                                   # rows of Qa
        vis_path = np.asarray(V[np.flatnonzero(on_path)].sum(0)).ravel() > 0
        area_t = Qa["area"][tgt]
        # was each target met in the full scan?
        pos = np.clip(np.searchsorted(kfs, ka[tgt]), 0, len(kfs) - 1)
        jf = np.where(kfs[pos] == ka[tgt], of[pos], -1)
        t_met_full = np.zeros(len(tgt), bool)
        t_met_full[jf >= 0] = met_f[jf[jf >= 0]]
        # damaged-and-seen patches as targets
        t_is_dmg = np.zeros(len(tgt), bool)
        t_is_dmg[jf >= 0] = dmg_seen[jf[jf >= 0]]
        ad = float(area_t[t_is_dmg].sum())
        acts = Ra["actions"]
        act_xy = np.array([x["xy"] for x in acts]).reshape(-1, 2)
        act_on = cKDTree(del_xy).query(act_xy)[0] <= 1.5 if len(acts) else np.zeros(0, bool)
        cov = Ra["covered"]
        cov_on = np.isin(cov, np.flatnonzero(act_on))
        kinds = {n: round(float(area_t[t_is_dmg & (Ra["kind"] == k)].sum()), 1) for k, n in enumerate(A.KIND_NAMES)}
        F = Ra["F"]
        ij = np.floor(del_xy / F["res"]).astype(int) - F["gl"]
        ij = ij[((ij >= 0) & (ij < np.array(F["reach"].shape))).all(1)]
        fo = np.array([o["xy"] for o in Rf["F"]["openings"]]).reshape(-1, 2)
        new_op = [o for o in F["openings"] if not len(fo) or np.linalg.norm(fo - o["xy"], axis=1).min() > 1.0]
        new_op_on = [o for o in new_op if np.linalg.norm(del_xy - o["xy"], axis=1).min() <= 3.0]
        rows.append(dict(
            branch=[a, b], path_m=round(path_len, 1),
            damage_m2=round(float(area_f[dmg].sum()), 1),
            damage_seen_m2=round(float(area_f[dmg_seen].sum()), 1),
            damage_unseen_m2=round(float(area_f[dmg & ~present].sum()), 1),
            damage_seen_by_kind=kinds,
            recall_model=round(float(area_t[t_is_dmg & vis_path].sum()) / max(ad, 1e-9), 3),
            recall_actions=round(float(area_t[t_is_dmg & (cov >= 0)].sum()) / max(ad, 1e-9), 3),
            recall_actions_on_path=round(float(area_t[t_is_dmg & cov_on].sum()) / max(ad, 1e-9), 3),
            precision_model=round(float(area_t[vis_path & t_met_full].sum()) / max(float(area_t[vis_path].sum()), 1e-9), 3),
            predicted_from_path_m2=round(float(area_t[vis_path].sum()), 1),
            base_rate=round(float(area_t[t_met_full].sum()) / max(float(area_t.sum()), 1e-9), 3),
            n_actions=len(acts), n_actions_on_path=int(act_on.sum()),
            ranks_on_path=[int(i) + 1 for i in np.flatnonzero(act_on)][:10],
            gain_on_path_m2=round(float(sum(x["gain_m2"] for x, o in zip(acts, act_on) if o)), 1),
            gain_elsewhere_m2=round(float(sum(x["gain_m2"] for x, o in zip(acts, act_on) if not o)), 1),
            kinds_on_path=[x["kind"] for x, o in zip(acts, act_on) if o][:10],
            path_cells=dict(reach=round(float((cls_path == 1).mean()), 2), cut=round(float((cls_path == 2).mean()), 2),
                            unknown=round(float((cls_path == 3).mean()), 2)),
            path_floor=dict(reach=round(float(F["reach"][ij[:, 0], ij[:, 1]].mean()), 2),
                            cut=round(float(F["cut"][ij[:, 0], ij[:, 1]].mean()), 2),
                            unknown=round(float(F["unknown"][ij[:, 0], ij[:, 1]].mean()), 2)),
            new_openings=len(new_op), new_openings_near_path=len(new_op_on),
            summary=Ra["summary"]))
        r = rows[-1]
        print(f"  {a}-{b}s: path {r['path_m']} m, damage {r['damage_m2']} m2 (seen {r['damage_seen_m2']}, unseen {r['damage_unseen_m2']}); "
              f"recall model {r['recall_model']}, actions {r['recall_actions']} (on path {r['recall_actions_on_path']}); "
              f"precision {r['precision_model']} vs base {r['base_rate']}; actions on path {r['n_actions_on_path']}/{r['n_actions']} ranks {r['ranks_on_path'][:5]}",
              flush=True)
    out = Path(__file__).resolve().parent / f"val_branches_{scan}.json"
    json.dump(dict(scan=scan, s_req=S_REQ, near_m=NEAR, full=Rf["summary"], branches=rows), open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    mode = sys.argv[1]
    scan = sys.argv[2] if len(sys.argv) > 2 else "institutGesamt"
    if mode == "build":
        from multiprocessing import Pool
        with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 5) as p:
            for a, b in p.imap_unordered(_build, [(scan, a, b) for a, b in BRANCHES[scan]]):
                print("done", a, b, flush=True)
    else:
        score(scan)
