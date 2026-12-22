"""Build one unified, offline interactive HTML deliverable for the Virtual 3D Office
ground-truth evaluation across Pass 1 -> Pass 2 -> Pass 3:

    python experiments/export_sim_3d.py

Combines:
  - Pass switcher (Pass 1 / Pass 2 / Pass 3)
  - 2D interactive scanq floor plan (pan/zoom, decluttered markers, yellow target patches, legend)
  - 3D interactive WebGL ground-truth dollhouse (synced to active pass, ceiling cutaway, GT classes)
  - Exact 3D Mesh Ground-Truth CDF chart (all 3 passes vs the 706.7 m2 accessible building GT)
  - Per-class Ground-Truth vs scanq table, Presumed Wall accuracy, and 3D Collision Check

The page itself is sim_page.html.

Writes:
  - out/virtual_office/virtual_office_eval.html  (unified deliverable!)
  - out/virtual_office_pass3/scanq/{quality.json, scan_check.html}
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from scanq import assess as A, report  # noqa: E402
from experiments.sim_scan import (  # noqa: E402
    GT_CEILING, GT_NAMES, WALK_1, Office, build_scanq_state, check_feasibility, legacy_feasibility,
    plan_virtual_rescan_waypoints, save_check,
)

# output folder, title, noise seed of the walk, most stops on it
PASSES = (("virtual_office", "Pass 1", 42, None),
          ("virtual_office_pass2", "After Pass 2", 99, 10),
          ("virtual_office_pass3", "After Pass 3 (exhaustive)", 199, 15))
CDF_CM = np.linspace(0.0, 20.0, 41)


def _assess_walks(name, walks):
    """The assessment after several walks, one after the other."""
    t, pos = walks[0][:2]
    for t2, pos2, *_ in walks[1:]:
        t, pos = np.concatenate([t, t[-1] + 1.0 + t2]), np.vstack([pos, pos2])
    return A.assess(build_scanq_state(name, [s for w in walks for s in w[2]], t, pos), log=lambda *a: None)


def _all_places(R):
    """Every reachable place still listed (minor ones too) and every opening, as stops of the last walk."""
    stops = [dict(a, priority="high") for a in R["actions"] if a["kind"] == "closer"]
    stops += [dict(id=f"O{i}", kind="closer", priority="high", xy=o["xy"], gain_m2=0.0) for i, o in enumerate(R["F"]["openings"], 1)]
    return dict(R, actions=stops)


def _pack_pass(R, gt, agreement, dist, area, idx, visited, t, pos):
    """All the page shows of one pass: plan, walk, places, and scanq against the ground truth."""
    s, whole = R["summary"], gt["all_building"]
    px = report._px(R["F"])
    return dict(
        report.plan_data(R, compact=True),
        idx=idx,
        stops_taken=len(visited),
        duration_s=round(float(t[-1]), 1),
        walk_m=round(float(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1).sum()), 1),
        floor_png=report._png(report.floor_image(R, scale=2)),
        path_d="M" + " L".join("%.0f,%.0f" % px(p) for p in R["B"]["traj"][::5]),
        scanq=dict(
            {k: s[k] for k in ("met_pct", "surface_m2", "met_m2", "deficit_m2", "range_m", "range_source", "deficit_by_kind", "outside_m2")},
            prio_actions=s["priority_actions"], total_actions=s["actions"],
            prio_gain_m2=s["priority_gain_m2"], prio_gain_pct=s["priority_gain_pct"],
            presumed_wall_m2=s["presumed"]["presumed_wall_m2"]),
        patch_agr=agreement,
        gt=dict(
            total_m2=whole["area_m2"], pct5=whole["within_s_pct"], pct71=whole["within_sqrt2_s_pct"],
            cov5_m2=round(whole["within_s_pct"] / 100.0 * whole["area_m2"], 1),
            cdf_x=[round(float(x), 1) for x in CDF_CM],
            cdf_y=[round(100.0 * float(area[dist <= x / 100.0].sum()) / float(area.sum()), 2) for x in CDF_CM],
            rows=[dict(key=key, name=label, true_m2=gt[key]["area_m2"], gt5=gt[key]["within_s_pct"], gt71=gt[key]["within_sqrt2_s_pct"],
                       scanq_pct=s["by_class"][cls]["met_pct"], scanq_m2=s["by_class"][cls]["m2"])
                  for key, label, cls in (("wall", "Walls", "wall"), ("floor", "Floor", "floor"), ("ceiling", "Ceiling", "ceiling"),
                                          ("tilted", "Sloped soffits", "other_flat"))]))


def _flat(x):
    return np.round(np.reshape(x, -1), 3).tolist()


def _pack_3d(office, walks, visited):
    """The office for the 3D view: triangles per kind, and points on the true surface with the pass that covered them."""
    def triangles(code):
        p = office.V[office.T[office.L == code]]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return [_flat(p), _flat(np.repeat(n[:, None, :], 3, axis=1))]
    pts, lbl, _, nrm = office.samples(0.09)
    near = [cKDTree(np.vstack([w[3] for w in walks[:i]])).query(pts, workers=-1)[0] <= 0.05 for i in range(1, len(walks) + 1)]
    return dict(
        mesh={name: triangles(code) for code, name in enumerate(GT_NAMES)},
        pts=_flat(pts + nrm * 0.015),
        st=(~np.array(near)).sum(0).tolist(),                 # 0..2: covered in that pass (from 0), 3: still missed
        cl=lbl.astype(int).tolist(),
        ic=(lbl == GT_CEILING).astype(int).tolist(),
        **{f"tr{i}": _flat(w[1][::3]) for i, w in enumerate(walks, 1)},
        **{f"stops{i}": [[round(float(a["xy"][0]), 2), round(float(a["xy"][1]), 2), 1.55] for a in v] for i, v in enumerate(visited, 1) if i > 1})


def main():
    print("1. Building furnished 3D office complex & running Pass 1 -> Pass 2 -> Pass 3...")
    office = Office()
    walks, visited, runs, passes = [], [], [], []
    for i, (name, title, seed, max_stops) in enumerate(PASSES, 1):
        waypoints, stops = WALK_1, []
        if runs:            # follow the priority places; on the last walk everything that is left
            R = runs[-1]
            waypoints, stops = plan_virtual_rescan_waypoints(_all_places(R) if i == len(PASSES) else R, max_stops)
        walks.append(office.walk(waypoints, seed))
        visited.append(stops)
        hits = np.vstack([w[3] for w in walks])
        R = _assess_walks(name, walks)
        gt, dist = office.coverage(hits)
        passes.append(_pack_pass(R, gt, office.agreement(R, office.lattice_dist(hits)), dist, office.gt[2], i, stops, *walks[-1][:2]))
        if not runs:
            feas_new, feas_leg = check_feasibility(R, office.boxes), legacy_feasibility(R, office.boxes)
            presumed = office.presumed_wall(dist)
        runs.append(R)
        save_check(R, name, f"Virtual Office — {title}")
        print(f"Pass {i}: GT={gt['all_building']['within_s_pct']}% | scanq={R['summary']['met_pct']}% | prio={R['summary']['priority_actions']}")
    lengths = [float(np.linalg.norm(np.diff(w[1][:, :2], axis=0), axis=1).sum()) for w in walks]
    for P, total in zip(passes, np.cumsum(lengths)):
        P["walk_cum_m"] = round(float(total), 1)

    # Exact interior surface area of Closed Room S3 (x in [12.0, 17.8], y in [0.2, 4.6], z in [0, 3.0])
    s3_m2 = round(2 * (5.8 * 4.4) + 2 * (5.8 * 3.0) + 2 * (4.4 * 3.0), 1)
    obs_m2 = passes[0]["gt"]["total_m2"]
    full_m2 = round(obs_m2 + s3_m2, 1)
    payload = dict(
        passes=passes, **report.style(),
        closed_room=dict(area_m2=s3_m2, obs_m2=obs_m2, full_m2=full_m2, pct_of_full=round(100.0 * s3_m2 / full_m2, 1)),
        feas=dict(
            new_ok=feas_new["standpoints_ok"], new_n=feas_new["n_closer"], new_p=feas_new["paths_ok"], new_pb=feas_new["paths_ok_band"],
            new_pen=max([d["max_pen_in_band_cm"] for d in feas_new["details"]] or [0.0]),
            leg_ok=feas_leg["standpoints_ok"], leg_n=feas_leg["n_closer"], leg_p=feas_leg["paths_ok"],
            leg_okb=feas_leg["standpoints_ok_band"], leg_pb=feas_leg["paths_ok_band"]),
        presumed=dict(scanq_m2=runs[0]["summary"]["presumed"]["presumed_wall_m2"], gt_m2=presumed["gt_wall_occluded_by_furniture_m2"]),
        v3d=_pack_3d(office, walks, visited))

    out_path = ROOT / "out" / "virtual_office" / "virtual_office_eval.html"
    page = (HERE / "sim_page.html").read_text(encoding="utf-8")
    out_path.write_text(page.replace("__DATA__", json.dumps(payload, separators=(",", ":"))), encoding="utf-8")
    print(f"Wrote unified deliverable: {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
