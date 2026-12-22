"""Skip a room on purpose: delete whole out-and-back branches of the walk, reassess.

    python val_branches.py build  [scan] [workers]   # one rebuild per branch (parallel, cached)
    python val_branches.py score  [scan] [workers]   # -> val_branches_<scan>.json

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
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scanq import assess as A, grid, plan, session   # noqa: E402
from scanq.store import Lookup                       # noqa: E402

BRANCHES = {"institutGesamt": [(13, 91), (103, 143), (263, 291), (367, 516), (535, 680),
                               (680, 757), (790, 897), (939, 1088), (1097, 1220), (1234, 1356)],
            "20260827172211": [(20, 50), (60, 90), (100, 130), (140, 170)]}
S_REQ = 0.05
NEAR = 1.0          # m: a standpoint cell "on the deleted path"


def _build(args):
    scan, a, b = args
    session.load_or_build(scan, tag=f"skip_{a}_{b}", drop=[(a, b)], log=lambda s: print(f"[{a}-{b}] {s}", flush=True))
    return a, b


W = {}               # what a worker needs from the full scan


def _init(w):
    W.update(w)


def _branch(args):
    """One deleted branch, scored against the full scan."""
    scan, a, b = args
    ijk_f, met_f, area_f, tt, tx = (W[k] for k in ("ijk", "met", "area", "traj_t", "traj"))
    Ba = session.load_or_build(scan, tag=f"skip_{a}_{b}", drop=[(a, b)], log=lambda s: None)
    Ra = A.assess(Ba, s_req=S_REQ, lattice_traj=W["traj_full"], log=lambda s: None)
    Qa, S, F, acts, cov = (Ra[k] for k in ("Q", "S", "F", "actions", "covered"))

    # damage: patches of the full scan that met the requirement and no longer do
    ia = Lookup(Qa["ijk"])(ijk_f)                     # full-scan patches -> row in the ablated scan (or -1)
    present = ia >= 0
    dmg = met_f & ~(present & (Qa["achieved"][ia] <= S_REQ + 1e-9))
    dmg_seen = dmg & present

    # targets: deficient in the ablated scan. Met in the full scan? Damaged by the deletion?
    tgt = Ra["idx"]
    area_t = Qa["area"][tgt]
    jf = Lookup(ijk_f)(Qa["ijk"][tgt])
    t_met_full = (jf >= 0) & met_f[jf]
    t_is_dmg = (jf >= 0) & dmg_seen[jf]
    ad = float(area_t[t_is_dmg].sum())

    # what the model sees from the deleted path, and which listed places lie on it
    del_xy = tx[(tt >= a) & (tt < b), :2]
    path = cKDTree(del_xy)
    on_path = path.query(plan.centres(S))[0] <= NEAR
    cls_path = S["cls"].ravel()[on_path]
    vis_path = plan.viewed_from(Ra["V"], np.flatnonzero(on_path))
    act_on = path.query(np.array([x["xy"] for x in acts]).reshape(-1, 2))[0] <= 1.5
    cov_on = np.isin(cov, np.flatnonzero(act_on))
    ij, ok = grid.cells(del_xy, F)
    ij = ij[ok]
    fo = W["openings"]
    new_op = [o for o in F["openings"] if not len(fo) or np.linalg.norm(fo - o["xy"], axis=1).min() > 1.0]
    r = dict(
        branch=[a, b], path_m=round(float(np.linalg.norm(np.diff(del_xy, axis=0), axis=1).sum()), 1),
        damage_m2=round(float(area_f[dmg].sum()), 1),
        damage_seen_m2=round(float(area_f[dmg_seen].sum()), 1),
        damage_unseen_m2=round(float(area_f[dmg & ~present].sum()), 1),
        damage_seen_by_kind={n: round(float(area_t[t_is_dmg & (Ra["kind"] == k)].sum()), 1) for k, n in enumerate(plan.KIND_NAMES)},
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
        path_cells={n: round(float((cls_path == c).mean()), 2) for n, c in (("reach", plan.REACH), ("cut", plan.CUT), ("unknown", plan.UNK))},
        path_floor={k: round(float(F[k][ij[:, 0], ij[:, 1]].mean()), 2) for k in ("reach", "cut", "unknown")},
        new_openings=len(new_op), new_openings_near_path=sum(bool(path.query(o["xy"])[0] <= 3.0) for o in new_op),
        summary=Ra["summary"])
    print(f"  {a}-{b}s: path {r['path_m']} m, damage {r['damage_m2']} m2 (seen {r['damage_seen_m2']}, unseen {r['damage_unseen_m2']}); "
          f"recall model {r['recall_model']}, actions {r['recall_actions']} (on path {r['recall_actions_on_path']}); "
          f"precision {r['precision_model']} vs base {r['base_rate']}; actions on path {r['n_actions_on_path']}/{r['n_actions']} ranks {r['ranks_on_path'][:5]}",
          flush=True)
    return r


def score(scan, workers=5):
    from multiprocessing import Pool
    Bf = session.load_or_build(scan)
    Rf = A.assess(Bf, s_req=S_REQ)
    Qf = Rf["Q"]
    w = dict(ijk=Qf["ijk"], met=(Qf["achieved"] <= S_REQ + 1e-9) & Rf["graded"] & ~Rf["outside"],
             area=Qf["area"], traj_t=Bf["traj_t"], traj=Bf["traj"], traj_full=Bf["traj_full"],
             openings=np.array([o["xy"] for o in Rf["F"]["openings"]]).reshape(-1, 2))
    with Pool(workers, initializer=_init, initargs=(w,)) as p:
        rows = p.map(_branch, [(scan, a, b) for a, b in BRANCHES[scan]], chunksize=1)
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
        score(scan, int(sys.argv[3]) if len(sys.argv) > 3 else 5)
