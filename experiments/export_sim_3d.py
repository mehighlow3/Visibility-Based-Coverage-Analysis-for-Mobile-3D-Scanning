"""Build one unified, offline interactive HTML deliverable for the Virtual 3D Office
ground-truth evaluation across Pass 1 -> Pass 2 -> Pass 3:

    python experiments/export_sim_3d.py

Combines:
  - Pass switcher (Pass 1 / Pass 2 / Pass 3)
  - 2D interactive scanq floor plan (pan/zoom, decluttered markers, yellow target patches, legend)
  - 3D interactive WebGL ground-truth dollhouse (synced to active pass, ceiling cutaway, GT classes)
  - Exact 3D Mesh Ground-Truth CDF chart (all 3 passes vs the 706.7 m2 accessible building GT)
  - Per-class Ground-Truth vs scanq table, Presumed Wall accuracy, and 3D Collision Check

Writes:
  - out/virtual_office/virtual_office_eval.html  (unified deliverable!)
  - out/virtual_office_pass3/scanq/{quality.json, scan_check.html}
"""
import json
from pathlib import Path
import sys

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from scanq import assess as A, grid, plan, report, sensor  # noqa: E402
from experiments.sim_scan import (  # noqa: E402
    GT_CEILING, GT_CLOSED, GT_FLOOR, GT_FURNITURE, GT_OUTSIDE, GT_TILTED, GT_WALL,
    build_office_complex, build_scanq_state, check_feasibility, eval_gt_coverage,
    GT_LATTICE_M, eval_presumed_wall_gt, filter_building_scan_pts, patch_validation,
    plan_virtual_rescan_waypoints, sample_gt_building, simulate_walk, waypoints_to_traj,
)


def _pack_2d_pass(R, gt_stats, patch_agr, dist_dense, area_dense, pass_idx, stops_visited, duration_s):
    """Pack 2D floorplan PNG, trajectory SVG path, actions, and GT metrics for one pass."""
    F = R["F"]
    s = R["summary"]
    scale = 2
    H = F["reach"].shape[1] * scale
    W = F["reach"].shape[0] * scale
    x0, y0 = F["gl"] * F["res"]

    def px(xy):
        return ((xy[0] - x0) / F["res"] * scale, H - (xy[1] - y0) / F["res"] * scale)

    tr = R["B"]["traj"][::5]
    path_d = "M" + " L".join(f"{px(p)[0]:.0f},{px(p)[1]:.0f}" for p in tr)
    g = R["B"]["store"].g
    cpx = g / F["res"] * scale

    def cells(a):
        c = R["Q"]["centre"][R["idx"][a["t"]], :2]
        q = np.unique(np.floor(c / g).astype(int), axis=0)
        return np.column_stack([
            (q[:, 0] * g - x0) / F["res"] * scale,
            H - ((q[:, 1] + 1) * g - y0) / F["res"] * scale,
        ]).round().astype(int).ravel().tolist()

    items = []
    for a in R["actions"]:
        items.append(dict(
            id=a["id"], kind=a["kind"], prio=a.get("priority", "high"),
            x=round(float(px(a["xy"])[0]), 1), y=round(float(px(a["xy"])[1]), 1),
            tx=round(float(px(a["target"])[0]), 1), ty=round(float(px(a["target"])[1]), 1),
            gain=a["gain_m2"], gain_pct=a.get("gain_pct", 0.0), roi=a.get("roi"),
            clr=a.get("clearance_m"), walk=a["walk_m"],
            z=a["target_z"], floor=s["floor_z"], area=a["area_m2"],
            new=a["new_m2"], closer=a["closer_m2"], same=a["same_m2"],
            types=sorted([[report.TYPE_TEXT[k], v] for k, v in a["types"].items() if v >= 0.05], key=lambda t: -t[1]),
            pts=cells(a),
        ))

    for i, o in enumerate(F["openings"], 1):
        items.append(dict(
            id=f"O{i}", kind="explore", prio="high",
            x=round(float(px(o["xy"])[0]), 1), y=round(float(px(o["xy"])[1]), 1),
            tx=None, ty=None, gain=None, gain_pct=0.0, roi=None, clr=None,
            walk=o["walk_m"], opening=o["width_m"], beyond=o["beyond_m2"], types=[], pts=[],
        ))

    # CDF curve sampled on 0..20 cm (41 points, 0.5 cm steps) against 100% true building mesh
    xs_cm = np.linspace(0.0, 20.0, 41)
    tot_a = float(area_dense.sum())
    ys_pct = [round(100.0 * float(area_dense[dist_dense <= x / 100.0].sum()) / tot_a, 2) for x in xs_cm]

    # Per-class GT vs scanq table
    cls_rows = []
    for key, label, sc_k in (("wall", "Walls", "wall"), ("floor", "Floor", "floor"),
                             ("ceiling", "Ceiling", "ceiling"), ("tilted", "Sloped soffits", "other_flat")):
        cls_rows.append(dict(
            key=key, name=label, true_m2=gt_stats[key]["area_m2"],
            gt5=gt_stats[key]["within_s_pct"], gt71=gt_stats[key]["within_sqrt2_s_pct"],
            scanq_pct=s["by_class"][sc_k]["met_pct"], scanq_m2=s["by_class"][sc_k]["m2"],
        ))

    return dict(
        idx=pass_idx,
        stops_taken=len(stops_visited),
        duration_s=round(float(duration_s), 1),
        W=int(W), H=int(H), cpx=round(float(cpx), 2),
        rpx=round(float(s["range_m"] / F["res"] * scale), 1),
        upm=round(float(scale / F["res"]), 2),
        floor_png=report._png(report.floor_image(R, scale=2)),
        path_d=path_d,
        items=items,
        scanq=dict(
            met_pct=s["met_pct"], surface_m2=s["surface_m2"], met_m2=s["met_m2"],
            deficit_m2=s["deficit_m2"], range_m=s["range_m"], range_source=s["range_source"],
            prio_actions=s["priority_actions"], total_actions=s["actions"],
            prio_gain_m2=s["priority_gain_m2"], prio_gain_pct=s["priority_gain_pct"],
            deficit_by_kind=s["deficit_by_kind"], outside_m2=s["outside_m2"],
            presumed_wall_m2=s["presumed"]["presumed_wall_m2"],
        ),
        patch_agr=patch_agr,
        gt=dict(
            total_m2=gt_stats["all_building"]["area_m2"],
            pct5=gt_stats["all_building"]["within_s_pct"],
            pct71=gt_stats["all_building"]["within_sqrt2_s_pct"],
            cov5_m2=round(gt_stats["all_building"]["within_s_pct"] / 100.0 * gt_stats["all_building"]["area_m2"], 1),
            cdf_x=[round(float(x), 1) for x in xs_cm],
            cdf_y=ys_pct,
            rows=cls_rows,
        ),
    )


def main():
    print("1. Building furnished 3D office complex & running Pass 1 -> Pass 2 -> Pass 3...")
    mesh, V, T, L, boxes = build_office_complex()
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    # Dense 4 cm exact GT (matches sim_scan.py) + 9 cm WebGL viewer GT (~85k points), strictly exposed interior
    gt_dense_pts, gt_dense_lbl, gt_dense_area, gt_dense_nrm = sample_gt_building(V, T, L, spacing=0.04, boxes=boxes)
    gt_pts, gt_lbl, gt_area, gt_nrm = sample_gt_building(V, T, L, spacing=0.09, boxes=boxes)
    # 1 cm GT lattice for per-patch worst-case distances (random 4 cm samples would hide holes)
    gtf_pts, _, _, gtf_nrm = sample_gt_building(V, T, L, spacing=GT_LATTICE_M, boxes=boxes, lattice=True)

    # --- Pass 1 ---
    wp1 = [
        (1.4, 6.0, 1.0), (2.75, 6.0),
        (2.75, 8.2), (1.8, 8.8), (1.8, 9.5), (3.8, 9.5), (4.6, 8.5), (2.75, 8.2), (2.75, 6.0),
        (2.75, 3.8), (1.8, 3.2), (1.8, 2.6), (2.6, 2.2), (2.75, 3.8), (2.75, 6.0),
        (6.0, 6.0), (8.75, 6.0), (8.75, 8.0, 1.0), (8.75, 6.0), (12.0, 6.0, 1.0),
        (8.75, 6.0), (3.0, 6.0),
    ]
    t1, p1, R1_rot = waypoints_to_traj(wp1, speed=0.85, hz=10.0)
    sweeps1, pts1, tids1 = simulate_walk(rc, t1, p1, R1_rot)
    bpts1 = filter_building_scan_pts(pts1, tids1, L)
    B1 = build_scanq_state("virtual_office", sweeps1, t1, p1)
    R1 = A.assess(B1, s_req=0.05, log=lambda *a: None)

    # 3D collision feasibility comparison (Phase 1 vs Legacy, identical R, r_min, 0.50 m body) & Presumed-wall GT
    feas_new = check_feasibility(R1, boxes, legacy_mode=False)
    old_band = grid.BAND
    grid.BAND = (0.60, 2.0)
    F_leg = grid.floor_map(R1["G"], R1["summary"]["floor_z"], B1["traj"][:, :2], 8.0)
    grid.BAND = old_band
    F_leg_open = dict(F_leg, stand_reach=F_leg["reach"], stand_cut=F_leg["cut"],
                      dist=grid.geodesic(F_leg["reach"], F_leg["seed"], F_leg["res"]))
    S_leg, V_leg = plan.standpoints(R1["Q"], R1["idx"], F_leg_open, R1["G"], R1["summary"]["range_m"], 60.0,
                                    R1["summary"]["elevation_deg"], R1["summary"]["sensor_height_m"], 0.20,
                                    r_min=sensor.RAVEN.r_min)
    k_leg = plan.classify(S_leg, V_leg)
    a_leg, _ = plan.actions(S_leg, V_leg, R1["Q"]["area"][R1["idx"]] * A.P_FIX_CLASS[R1["cls"][R1["idx"]]],
                            k_leg, R1["Q"]["centre"][R1["idx"]], 1.0, same_frac=A.PLAN_SAME_FRAC, d_stop=5.0)
    for i, a in enumerate(a_leg):
        a["id"] = i + 1; a["priority"] = "high"
    feas_leg = check_feasibility(dict(F=F_leg_open, actions=a_leg), boxes, legacy_mode=True)
    gt1, d1_dense = eval_gt_coverage(gt_dense_pts, gt_dense_lbl, gt_dense_area, bpts1, gt_nrm=gt_dense_nrm)
    pa1 = patch_validation(R1, gtf_pts, gtf_nrm, bpts1, rc, L)
    pw1 = eval_presumed_wall_gt(gt_dense_pts, gt_dense_lbl, gt_dense_area, gt_dense_nrm, boxes, d1_dense)

    # --- Pass 2: follow Pass 1 priority stops ---
    wp2, visited2 = plan_virtual_rescan_waypoints(R1, max_stops=10)
    t2, p2, R2_rot = waypoints_to_traj(wp2, speed=0.85, hz=10.0)
    sweeps2, pts2, tids2 = simulate_walk(rc, t2, p2, R2_rot, seed=99)
    bpts2 = filter_building_scan_pts(pts2, tids2, L)
    t12 = np.concatenate([t1, t1[-1] + 1.0 + t2])
    p12 = np.vstack([p1, p2])
    bpts12 = np.vstack([bpts1, bpts2])
    B2 = build_scanq_state("virtual_office_pass2", sweeps1 + sweeps2, t12, p12)
    R2 = A.assess(B2, s_req=0.05, log=lambda *a: None)
    gt2, d2_dense = eval_gt_coverage(gt_dense_pts, gt_dense_lbl, gt_dense_area, bpts12, gt_nrm=gt_dense_nrm)
    pa2 = patch_validation(R2, gtf_pts, gtf_nrm, bpts12, rc, L)

    # --- Pass 3 (exhaustive): follow ALL remaining Pass 2 reachable stops (incl. minors) + flagged openings ---
    stops3_all = [dict(a, priority="high") for a in R2["actions"] if a["kind"] == "closer"]
    for i, o in enumerate(R2["F"]["openings"], 1):
        stops3_all.append(dict(id=f"O{i}", kind="closer", priority="high", xy=o["xy"], gain_m2=0.0))
    R2_all = dict(R2, actions=stops3_all)
    wp3, visited3 = plan_virtual_rescan_waypoints(R2_all, max_stops=15)
    t3, p3, R3_rot = waypoints_to_traj(wp3, speed=0.85, hz=10.0)
    sweeps3, pts3, tids3 = simulate_walk(rc, t3, p3, R3_rot, seed=199)
    bpts3 = filter_building_scan_pts(pts3, tids3, L)
    t123 = np.concatenate([t12, t12[-1] + 1.0 + t3])
    p123 = np.vstack([p12, p3])
    bpts123 = np.vstack([bpts12, bpts3])
    B3 = build_scanq_state("virtual_office_pass3", sweeps1 + sweeps2 + sweeps3, t123, p123)
    R3 = A.assess(B3, s_req=0.05, log=lambda *a: None)
    gt3, d3_dense = eval_gt_coverage(gt_dense_pts, gt_dense_lbl, gt_dense_area, bpts123, gt_nrm=gt_dense_nrm)
    pa3 = patch_validation(R3, gtf_pts, gtf_nrm, bpts123, rc, L)

    # Keep Pass 1, 2, 3 standalone scan_check.html & quality.json in sync
    for sub_name, R_out, title in (
        ("virtual_office", R1, "Virtual Office — Pass 1"),
        ("virtual_office_pass2", R2, "Virtual Office — After Pass 2"),
        ("virtual_office_pass3", R3, "Virtual Office — After Pass 3 (exhaustive)"),
    ):
        out_d = ROOT / "out" / sub_name / "scanq"
        out_d.mkdir(parents=True, exist_ok=True)
        report.to_json(R_out, out_d / "quality.json")
        report.to_html(R_out, out_d / "scan_check.html", title=title)

    # --- Pack 3D viewer geometry & per-pass GT point statuses (building hits only) ---
    d1, _ = cKDTree(bpts1).query(gt_pts, workers=-1)
    d2, _ = cKDTree(bpts12).query(gt_pts, workers=-1)
    d3, _ = cKDTree(bpts123).query(gt_pts, workers=-1)
    cov1 = d1 <= 0.05
    cov2 = d2 <= 0.05
    cov3 = d3 <= 0.05
    # 0=Pass1, 1=fixed in Pass2, 2=fixed in Pass3, 3=still missed after Pass3
    status = np.where(cov1, 0, np.where(cov2, 1, np.where(cov3, 2, 3))).astype(np.uint8)

    def pack_tris(lbl_set):
        m = np.isin(L, list(lbl_set))
        p = V[T[m]]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        n_rep = np.repeat(n[:, None, :], 3, axis=1)
        return [np.round(p.reshape(-1), 3).tolist(), np.round(n_rep.reshape(-1), 3).tolist()]

    gt_off = gt_pts + gt_nrm * 0.015
    is_ceil = (gt_lbl == GT_CEILING).astype(np.uint8)

    passes = [
        _pack_2d_pass(R1, gt1, pa1, d1_dense, gt_dense_area, 1, [], t1[-1]),
        _pack_2d_pass(R2, gt2, pa2, d2_dense, gt_dense_area, 2, visited2, t2[-1]),
        _pack_2d_pass(R3, gt3, pa3, d3_dense, gt_dense_area, 3, visited3, t3[-1]),
    ]

    # Walked length of each pass (horizontal, along the simulated trajectory) and running total
    cum = 0.0
    for P_, tr in zip(passes, (p1, p2, p3)):
        L_ = float(np.linalg.norm(np.diff(tr[:, :2], axis=0), axis=1).sum())
        cum += L_
        P_["walk_m"] = round(L_, 1)
        P_["walk_cum_m"] = round(cum, 1)

    # Exact interior surface area of Closed Room S3 (x in [12.0, 17.8], y in [0.2, 4.6], z in [0, 3.0])
    s3_m2 = round(2 * (5.8 * 4.4) + 2 * (5.8 * 3.0) + 2 * (4.4 * 3.0), 1)
    obs_m2 = gt1["all_building"]["area_m2"]
    full_m2 = round(obs_m2 + s3_m2, 1)

    payload = dict(
        passes=passes,
        col=dict({k: "rgb(%d,%d,%d)" % v for k, v in report.KIND_RGB.items()}),
        leg=report.plan_legend(), walkcol=report.WALK_CSS, tgcol=report.TARGET_CSS,
        text=report.KIND_TEXT,
        closed_room=dict(
            area_m2=s3_m2,
            obs_m2=obs_m2,
            full_m2=full_m2,
            pct_of_full=round(100.0 * s3_m2 / full_m2, 1),
        ),
        feas=dict(
            new_ok=feas_new["standpoints_ok"], new_n=feas_new["n_closer"], new_p=feas_new["paths_ok"],
            new_pb=feas_new["paths_ok_band"],
            new_pen=max([d["max_pen_in_band_cm"] for d in feas_new["details"]] or [0.0]),
            leg_ok=feas_leg["standpoints_ok"], leg_n=feas_leg["n_closer"], leg_p=feas_leg["paths_ok"],
            leg_okb=feas_leg["standpoints_ok_band"], leg_pb=feas_leg["paths_ok_band"],
        ),
        presumed=dict(
            scanq_m2=R1["summary"]["presumed"]["presumed_wall_m2"],
            gt_m2=pw1["gt_wall_occluded_by_furniture_m2"],
        ),
        v3d=dict(
            mesh=dict(
                wall=pack_tris({GT_WALL}), floor=pack_tris({GT_FLOOR}),
                ceiling=pack_tris({GT_CEILING}), tilted=pack_tris({GT_TILTED}),
                furniture=pack_tris({GT_FURNITURE}), closed=pack_tris({GT_CLOSED}),
                outside=pack_tris({GT_OUTSIDE}),
            ),
            pts=np.round(gt_off.reshape(-1), 3).tolist(),
            st=status.tolist(),
            cl=gt_lbl.astype(int).tolist(),
            ic=is_ceil.tolist(),
            tr1=np.round(p1[::3].reshape(-1), 3).tolist(),
            tr2=np.round(p2[::3].reshape(-1), 3).tolist(),
            tr3=np.round(p3[::3].reshape(-1), 3).tolist(),
            stops2=[[round(float(a["xy"][0]), 2), round(float(a["xy"][1]), 2), 1.55] for a in visited2],
            stops3=[[round(float(a["xy"][0]), 2), round(float(a["xy"][1]), 2), 1.55] for a in visited3],
        ),
    )

    out_path = ROOT / "out" / "virtual_office" / "virtual_office_eval.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html = _TEMPLATE.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    out_path.write_text(html, encoding="utf-8")
    print(f"Pass 1: GT={gt1['all_building']['within_s_pct']}% | scanq={R1['summary']['met_pct']}% | prio={R1['summary']['priority_actions']}")
    print(f"Pass 2: GT={gt2['all_building']['within_s_pct']}% | scanq={R2['summary']['met_pct']}% | prio={R2['summary']['priority_actions']}")
    print(f"Pass 3: GT={gt3['all_building']['within_s_pct']}% | scanq={R3['summary']['met_pct']}% | prio={R3['summary']['priority_actions']}")
    print(f"Wrote unified deliverable: {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Virtual 3D Office — Ground-Truth Evaluation (Pass 1 → 2 → 3)</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f9;--card:#fff;--ink:#16181d;--mute:#5b6578;--line:#e2e6ee;--acc:#1d4ed8;--acc-bg:#2563eb;--p1:#e67310;--p2:#2563eb;--p3:#9333ea}
@media (prefers-color-scheme:dark){:root{--bg:#0e1117;--card:#161b24;--ink:#eef2f7;--mute:#9fb0c7;--line:#273041;--acc:#60a5fa;--acc-bg:#2563eb;--p1:#fb923c;--p2:#38bdf8;--p3:#c084fc}}
*{box-sizing:border-box;min-width:0}
.panel{scrollbar-width:thin;scrollbar-color:var(--line) transparent}
html,body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif;overflow-x:clip}
header{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px 16px;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--card)}
.ttl h1{font-size:16px;margin:0 0 2px;letter-spacing:-.01em}.sub{color:var(--mute);font-size:12px}
.passbar{display:flex;gap:6px;flex-wrap:wrap}
.passbar button{min-height:36px;padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);font:inherit;font-size:12.5px;font-weight:500;cursor:pointer;display:flex;align-items:center;gap:6px;white-space:nowrap;transition:border-color .15s,background .15s}
.passbar button:hover{border-color:color-mix(in srgb,var(--pc,var(--acc)) 55%,var(--line))}
.passbar button .dot{width:8px;height:8px;border-radius:50%;display:inline-block}
.passbar button.on{border-color:var(--pc,var(--acc));background:color-mix(in srgb,var(--pc,var(--acc)) 16%,var(--card));color:var(--ink);font-weight:700;box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--pc,var(--acc)) 30%,transparent)}
.main{display:grid;grid-template-columns:1fr}
.viewpane{position:relative;container-type:inline-size;height:52vh;min-height:320px;background:#f8fafc;border-bottom:1px solid var(--line);overflow:hidden}
.viewsw{position:absolute;top:10px;left:50%;transform:translateX(-50%);z-index:10;display:inline-flex;background:rgba(255,255,255,.94);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border:1px solid #cbd5e1;border-radius:9px;padding:3px;box-shadow:0 2px 10px rgba(15,23,42,.15);transition:background .15s,border-color .15s}
.viewsw button{border:0;background:none;color:#334155;padding:5px 12px;border-radius:6px;font:600 12px/1.2 system-ui,sans-serif;cursor:pointer;white-space:nowrap}
.viewsw button:hover{color:#0f172a}
.viewsw button.on{background:#2563eb;color:#fff}
.viewsw.dark{background:rgba(18,22,30,.92);border-color:#2d3546;box-shadow:0 4px 16px rgba(0,0,0,.4)}
.viewsw.dark button{color:#cbd5e1}.viewsw.dark button:hover{color:#fff}
.viewsw.dark button.on{background:#2563eb;color:#fff}
#v2d,#v3d{position:absolute;inset:0;width:100%;height:100%}
#v2d{touch-action:none;cursor:grab;user-select:none;-webkit-user-select:none}
#v2d.drag{cursor:grabbing}
#svg{position:absolute;inset:0;width:100%;height:100%;display:block}
#gl{position:absolute;inset:0;width:100%;height:100%;display:block;cursor:grab;background:#0f1218}
#gl.drag{cursor:grabbing}
.ctl{position:absolute;right:10px;top:10px;display:flex;flex-direction:column;gap:6px;z-index:8}
.ctl button{width:38px;height:38px;border-radius:9px;border:1px solid #cbd5e1;background:rgba(255,255,255,.94);color:#161c2a;font:600 18px/1 system-ui,sans-serif;box-shadow:0 2px 6px rgba(15,23,42,.14);cursor:pointer;padding:0}
.ctl button:hover{background:#f1f5f9}
.mapleg{position:absolute;left:10px;top:10px;z-index:8;max-width:274px;background:rgba(255,255,255,.94);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border:1px solid #cbd5e1;border-radius:10px;box-shadow:0 3px 12px rgba(15,23,42,.13);color:#161c2a;font-size:10.8px;line-height:1.25;overflow:hidden}
.mapleg .mlhd{display:flex;align-items:center;justify-content:space-between;gap:8px;width:100%;border:0;background:none;color:#161c2a;font:700 10.5px/1 system-ui,sans-serif;text-transform:uppercase;letter-spacing:.05em;padding:7px 10px;cursor:pointer}
.mapleg .mlhd:hover{background:rgba(15,23,42,.04)}
.mapleg .mlbody{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 8px;padding:6px 10px 8px;border-top:1px solid rgba(15,23,42,.08)}
.mapleg.col .mlbody{display:none}
.mapleg .mlsep{grid-column:1/-1;height:1px;background:rgba(15,23,42,.09);margin:2px 0}
.mapleg span{display:flex;align-items:center;gap:5px;white-space:nowrap}
.mapleg i{flex:none;width:9px;height:9px;border-radius:2px;border:1px solid rgba(15,23,42,.22)}
.mapleg .dot{border-radius:50%}.mapleg .sq{border-radius:3px}
.mapleg .hx{border:0;width:10px;height:10px;clip-path:polygon(50% 0%,95% 25%,95% 75%,50% 100%,5% 75%,5% 25%)}
.mapleg .ln{height:4px;width:13px;border:0;box-shadow:0 0 0 1.4px #fff,0 0 0 2.2px rgba(15,23,42,.2)}
.mapleg .tg{border-color:#713f12}.mapleg .rg{background:none!important;border:1.8px dashed #e67310;border-radius:50%}
.scale{position:absolute;left:10px;bottom:10px;font:600 12px/1.2 system-ui,sans-serif;color:#161c2a;background:rgba(255,255,255,.94);padding:4px 9px 5px;border-radius:6px;border:1px solid #cbd5e1;box-shadow:0 1px 4px rgba(15,23,42,.1);pointer-events:none;z-index:6}
.scale i{display:block;height:6px;border:2px solid #161c2a;border-top:0;margin-top:2px}
#ruler3{position:absolute;inset:0;pointer-events:none;z-index:7;overflow:hidden}
#ruler3 span{position:absolute;transform:translate(-50%,-50%);font:600 11px/1 system-ui,sans-serif;color:#e2e8f0;background:rgba(15,18,24,.82);border:1px solid rgba(148,163,184,.35);padding:2.5px 5px;border-radius:4px;white-space:nowrap;box-shadow:0 1px 4px rgba(0,0,0,.35)}
.hint{position:absolute;right:10px;bottom:10px;font-size:11px;color:#475569;background:rgba(255,255,255,.92);border:1px solid #e2e8f0;padding:3px 8px;border-radius:5px;pointer-events:none;z-index:6}
.hud3{position:absolute;left:10px;top:10px;z-index:8;width:224px;background:rgba(18,22,30,.92);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border:1px solid #2d3546;border-radius:10px;color:#eceff4;font-size:11px;overflow:hidden;box-shadow:0 4px 18px rgba(0,0,0,.4)}
.hud3.col{width:auto}
.hud3 .h3hd{display:flex;align-items:center;justify-content:space-between;gap:10px;width:100%;border:0;background:none;color:#eceff4;font:700 10.5px/1 system-ui,sans-serif;text-transform:uppercase;letter-spacing:.05em;padding:7px 10px;cursor:pointer}
.hud3 .h3hd:hover{background:rgba(255,255,255,.06)}
.hud3 .h3body{padding:2px 10px 9px;border-top:1px solid #293040}
.hud3.col .h3body{display:none}
.hud3 .sec{font-size:9.5px;text-transform:uppercase;letter-spacing:.05em;color:#94a3b8;font-weight:700;margin:6px 0 4px}
.hud3 .mseg{display:grid;grid-template-columns:repeat(3,1fr);gap:4px}
.hud3 .h3body button{border:1px solid #323a4c;background:#1a202c;color:#dbe2ee;border-radius:6px;padding:4.5px 5px;font:inherit;font-size:10.8px;cursor:pointer;white-space:nowrap;transition:background .12s,border-color .12s}
.hud3 .h3body button:hover{border-color:#4b5874;background:#232b3b}
.hud3 .h3body button.on{background:#2563eb;border-color:#2563eb;color:#fff;font-weight:600}
.hud3 .camrow{display:grid;grid-template-columns:repeat(4,auto);gap:3px}
.hud3 label{display:flex;align-items:center;gap:6px;margin:2.5px 0;cursor:pointer;color:#e2e8f0}
.hud3 input{accent-color:#3b82f6;margin:0}
@container (max-width:860px){.mapleg,.ctl,.hud3{top:54px}.mapleg,.hud3{max-height:calc(100% - 64px);overflow-y:auto}}
.leg3{margin-top:6px;padding-top:6px;border-top:1px solid #293040;display:grid;gap:3px;font-size:10.8px;color:#dbe2ee}
.leg3 div{display:flex;align-items:center;gap:6px}.leg3 i{width:9px;height:9px;border-radius:2px;flex:none}
.leg3 .gridic{width:11px;height:11px;border:1px solid #94a3b8;border-radius:1.5px;background:linear-gradient(90deg,transparent 45%,rgba(148,163,184,.7) 45%,rgba(148,163,184,.7) 55%,transparent 55%),linear-gradient(0deg,transparent 45%,rgba(148,163,184,.7) 45%,rgba(148,163,184,.7) 55%,transparent 55%)}
.panel{padding:10px 14px 18px;display:grid;gap:10px;align-content:start}
.tiles{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 10px}
.tile b{display:block;font-size:20px;font-variant-numeric:tabular-nums}.tile span{font-size:11.5px;color:var(--mute)}
.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.box h3{margin:0 0 6px;font-size:11.5px;color:var(--mute);font-weight:600;text-transform:uppercase;letter-spacing:.04em;display:flex;justify-content:space-between;align-items:center}
#cdf{width:100%;height:auto;display:block}
.cdfleg{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:11.5px;color:var(--mute);margin-top:4px}
.cdfleg span{display:flex;align-items:center;gap:5px}.cdfleg i{width:14px;height:3px;border-radius:2px;display:inline-block}
.gtbl{width:100%;border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums}
.gtbl th{text-align:right;font-size:10.5px;text-transform:uppercase;letter-spacing:.03em;color:var(--mute);font-weight:600;padding:0 4px 5px;border-bottom:1px solid var(--line)}
.gtbl th:first-child,.gtbl td:first-child{text-align:left;padding-left:0}
.gtbl td{text-align:right;padding:5px 4px;border-bottom:1px solid var(--line)}
.gtbl tr:last-child td{border-bottom:0}
.gtbl .hi{font-weight:700;color:var(--ink)}
.gtbl th:last-child,.gtbl td:last-child{border-left:1px solid var(--line);padding-left:10px;color:var(--mute)}
.gtbl td:last-child small{display:block;font-weight:400;font-size:10.5px;white-space:nowrap}
.gtbl caption{caption-side:bottom;text-align:left;padding-top:6px;font-size:11px;line-height:1.35;color:var(--mute)}
.facts{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:8px;padding-top:8px;border-top:1px solid var(--line);font-size:11.5px;color:var(--mute)}
.facts b{color:var(--ink);display:block;font-size:12.5px}
.closedbox{margin-top:8px;padding:7px 9px;border-radius:8px;background:color-mix(in srgb,#f59e0b 11%,var(--bg));border:1px solid color-mix(in srgb,#f59e0b 35%,var(--line));font-size:11.5px;color:var(--mute);line-height:1.4}
.closedbox b{color:var(--ink)}
.gtnote{margin-top:6px;font-size:11px;color:var(--mute);line-height:1.35}
.list{display:grid;gap:7px}
.act{display:grid;grid-template-columns:32px 1fr auto;gap:8px;align-items:center;background:var(--bg);border:1px solid var(--line);border-radius:9px;padding:8px 10px;cursor:pointer}
.act:hover{border-color:color-mix(in srgb,var(--acc) 45%,var(--line))}
.act.sel{border-color:var(--acc);box-shadow:0 0 0 2px color-mix(in srgb,var(--acc) 30%,transparent)}
.act.minor{opacity:.76;border-style:dashed}
.num{width:30px;height:30px;border-radius:15px;color:#fff;display:grid;place-items:center;font-weight:700;font-size:12px}
.num.sq{border-radius:7px}.num.hx{border-radius:0;clip-path:polygon(50% 0%,95% 25%,95% 75%,50% 100%,5% 75%,5% 25%)}
.what{font-weight:600;font-size:13px}.meta{font-size:11.5px;color:var(--mute)}.gain{font-weight:700;font-size:13px;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.gain small{display:block;font-weight:400;color:var(--mute);font-size:11px}
.why{grid-column:1/-1;font-size:12px;color:var(--mute);border-top:1px solid var(--line);padding-top:6px;line-height:1.4}.why b{color:var(--ink)}
.doneban{background:color-mix(in srgb,#16a34a 14%,var(--card));border:1px solid color-mix(in srgb,#16a34a 45%,var(--line));border-radius:9px;padding:10px 12px;font-size:12.5px}
.doneban b{color:#16a34a;display:block;margin-bottom:2px}
@media (prefers-color-scheme:dark){.doneban b{color:#4ade80}}
@media (min-width:960px){
 body{height:100vh;display:flex;flex-direction:column;overflow:hidden}
 .main{flex:1;min-height:0;grid-template-columns:minmax(0,1fr) 460px;grid-template-rows:minmax(0,1fr)}
 .viewpane{height:auto;min-height:0;border-bottom:0;border-right:1px solid var(--line)}
 .panel{overflow-y:auto}
}
</style></head><body>
<header>
<div class="ttl">
<h1>Virtual 3D Office — Ground-Truth Benchmark</h1>
<div class="sub" id="sub">Virtual 3D Office Ground-Truth Evaluation</div>
</div>
<div class="passbar" id="passbar"></div>
</header>
<div class="main">
<div class="viewpane">
<div class="viewsw" id="viewsw"><button data-v="2d" class="on">2D Floor Plan (scanq)</button><button data-v="3d">3D Ground Truth (WebGL)</button></div>
<div id="v2d">
<svg id="svg" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid meet">
<image id="img0"/>
<path id="walkc" fill="none" stroke="#fff" stroke-width="6.4" opacity=".95" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
<path id="walk" fill="none" stroke="#111827" stroke-width="3.2" opacity=".96" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
<g id="hl" style="pointer-events:none"></g><g id="leaders" style="pointer-events:none"></g><g id="marks"></g>
</svg>
<div class="mapleg" id="mapleg"><button type="button" class="mlhd" id="mltog"><span>Legend</span><span id="mlarr">▾</span></button><div class="mlbody" id="mlbody"></div></div>
<div class="ctl"><button id="zi" title="Zoom in">+</button><button id="zo" title="Zoom out">−</button><button id="zf" title="Reset view">⤢</button></div>
<div class="scale" id="scale"></div>
<div class="hint">drag to move · scroll to zoom · click stop to inspect</div>
</div>
<div id="v3d" style="display:none">
<canvas id="gl"></canvas><div id="ruler3"></div>
<div class="hud3" id="hud3">
<button type="button" class="h3hd" id="h3tog"><span>3D Controls</span><span id="h3arr">▾</span></button>
<div class="h3body">
<div class="sec">3D Color Mode</div>
<div class="mseg" id="m3"><button data-m="diff" class="on">Diff</button><button data-m="bin">≤5 cm</button><button data-m="gt">100% GT</button></div>
<div class="sec">Layers</div>
<label><input type="checkbox" id="tCeil"> Show ceiling (cutaway off)</label>
<label><input type="checkbox" id="tFurn" checked> Furniture &amp; low obstacles</label>
<label><input type="checkbox" id="tTr" checked> Walked paths &amp; stops</label>
<label><input type="checkbox" id="tClosed"> Closed room S3 (locked)</label>
<label><input type="checkbox" id="tOut"> Exterior facades</label>
<div class="sec">Camera</div>
<div class="camrow" id="camrow"><button id="cIso" class="on">Dollhouse</button><button id="cTop">Top</button><button id="cCor">Corridor</button><button id="cSoff">Soffits</button></div>
<div class="leg3" id="leg3"></div>
</div>
</div>
<div class="hint" style="background:rgba(18,22,30,.88);color:#cbd5e1;border:1px solid #2d3546">Left-drag: orbit · Right/Shift-drag: pan · Scroll: zoom</div>
</div>
</div>
<div class="panel">
<div class="tiles" id="tiles"></div>
<div class="box"><h3>Exact 3D Mesh Ground-Truth CDF (vs. 100% True Building)<span id="cdfnote"></span></h3><svg id="cdf" viewBox="0 0 430 195"></svg><div class="cdfleg" id="cdfleg"></div></div>
<div class="box"><h3><span>Per-Surface Coverage</span><span id="tblpass"></span></h3><table class="gtbl" id="gtbl"></table><div class="facts" id="facts"></div><div class="closedbox" id="closedbox"></div><div class="gtnote" id="gtnote"></div></div>
<div class="box"><h3 id="acthd">Recommended stops</h3><div class="list" id="actlist"></div></div>
</div>
</div>
<script>
const D=__DATA__, NS='http://www.w3.org/2000/svg';
const $=id=>document.getElementById(id);
let curPass=0, curView='2d', sel=null, legOpen=window.innerWidth>=1180, legPinned=false, glReady=false;

// ---------- Pass switcher ----------
const PCOLS=['var(--p1)','var(--p2)','var(--p3)'];
const PCOLS_HEX=['#e67310','#2563eb','#9333ea'];
const PLBLS=D.passes.map((p,i)=>i===0?'Pass 1 · Initial':(i===1?`Pass 2 · +${p.stops_taken} priority`:`Pass 3 · exhaustive (+${p.stops_taken})`));
$('passbar').innerHTML=D.passes.map((p,i)=>
 `<button data-p="${i}" style="--pc:${PCOLS[i]}" class="${i===0?'on':''}" title="Walked ${p.walk_m} m in this pass, ${p.walk_cum_m} m in all"><i class="dot" style="background:${PCOLS[i]}"></i>${PLBLS[i]} · ${p.walk_m} m walk (${p.gt.pct5}% GT)</button>`
).join('');
$('passbar').onclick=e=>{const b=e.target.closest('[data-p]'); if(b) setPass(+b.dataset.p);};

// ---------- Legend ----------
$('mlbody').innerHTML=D.leg.map(([bg,lbl,c])=>(c==='ln'?'<div class="mlsep"></div>':'')+`<span><i class="${c}" style="background:${bg}"></i>${lbl}</span>`).join('');
const syncLeg=()=>{$('mapleg').classList.toggle('col',!legOpen); $('mlarr').textContent=legOpen?'▾':'▸';};
$('mltog').onclick=e=>{e.stopPropagation(); legOpen=!legOpen; legPinned=true; syncLeg();};
syncLeg();
let hud3Open=window.innerWidth>=960;
const syncH3=()=>{$('hud3').classList.toggle('col',!hud3Open); $('h3arr').textContent=hud3Open?'▾':'▸'; if(glReady&&curView==='3d') render3D();};
$('h3tog').onclick=e=>{e.stopPropagation(); hud3Open=!hud3Open; syncH3();};
syncH3();

// ---------- 2D pan & zoom ----------
const wrap=$('v2d'), svg=$('svg'), marks=$('marks'), leaders=$('leaders'), hl=$('hl');
let vb={x:0,y:0,w:100,h:100}, anim=0, last=null;
const CW=()=>wrap.clientWidth||1, CH=()=>wrap.clientHeight||1;
const P=()=>D.passes[curPass];
const kFit=()=>Math.max(P().W/CW(),P().H/CH())*1.06;
const clampK=k=>Math.min(kFit()*1.6,Math.max(0.05,k));
const cur=()=>({cx:vb.x+vb.w/2,cy:vb.y+vb.h/2,k:vb.w/CW()});
function setView(cx,cy,k){
 k=clampK(k); cx=Math.min(P().W,Math.max(0,cx)); cy=Math.min(P().H,Math.max(0,cy));
 vb={x:cx-k*CW()/2,y:cy-k*CH()/2,w:k*CW(),h:k*CH()}; last={cx,cy,k};
 svg.setAttribute('viewBox',`${vb.x} ${vb.y} ${vb.w} ${vb.h}`); onView(k);
}
const fitView=()=>({cx:P().W/2,cy:P().H/2,k:kFit()});
function animTo(t,ms=260){
 cancelAnimationFrame(anim); const a=cur(), t0=performance.now(), l0=Math.log(a.k), l1=Math.log(clampK(t.k));
 const step=now=>{let u=Math.min(1,(now-t0)/ms); u=1-Math.pow(1-u,3);
  setView(a.cx+(t.cx-a.cx)*u,a.cy+(t.cy-a.cy)*u,Math.exp(l0+(l1-l0)*u)); if(u<1) anim=requestAnimationFrame(step);};
 anim=requestAnimationFrame(step);
}
function zoomTarget(px,py,f){const c=cur(), k2=clampK(c.k/f), ux=vb.x+px*c.k, uy=vb.y+py*c.k;
 return {cx:ux-px*k2+k2*CW()/2,cy:uy-py*k2+k2*CH()/2,k:k2};}
const local=e=>{const r=wrap.getBoundingClientRect(); return [e.clientX-r.left,e.clientY-r.top];};

function onView(k){
 const pins=[];
 for(const g of marks.children) if(g.dataset&&g.dataset.x){
  const x=+g.dataset.x, y=+g.dataset.y, r=+(g.dataset.r||13), fix=g.dataset.sel==='1';
  pins.push({g,x,y,sx:x/k,sy:y/k,ox:x/k,oy:y/k,r,fix,col:g.dataset.col||'#333'});
 }
 for(let it=0;it<6;it++){
  for(let i=0;i<pins.length;i++) for(let j=i+1;j<pins.length;j++){
   const a=pins[i], b=pins[j], minD=a.r+b.r+3;
   let dx=b.sx-a.sx, dy=b.sy-a.sy, d=Math.hypot(dx,dy);
   if(d<minD){if(d<0.01){dx=1;dy=0;d=1;} const push=(minD-d)*0.55, ux=dx/d, uy=dy/d;
    const wa=a.fix?0:(b.fix?1:0.5), wb=b.fix?0:(a.fix?1:0.5);
    a.sx-=ux*push*wa; a.sy-=uy*push*wa; b.sx+=ux*push*wb; b.sy+=uy*push*wb;}
  }
 }
 let lhtml='';
 for(const p of pins){
  const wx=p.sx*k, wy=p.sy*k, dd=Math.hypot(p.sx-p.ox,p.sy-p.oy);
  p.g.setAttribute('transform',`translate(${wx} ${wy}) scale(${k})`);
  if(dd>3) lhtml+=`<line x1="${p.x}" y1="${p.y}" x2="${wx}" y2="${wy}" stroke="${p.col}" stroke-width="1.5" opacity=".7" vector-effect="non-scaling-stroke"/>`+
   `<circle cx="${p.x}" cy="${p.y}" r="${2.5*k}" fill="${p.col}" stroke="#fff" stroke-width="${1.2*k}"/>`;
 }
 leaders.innerHTML=lhtml;
 const mpp=k/P().upm, want=90*mpp, nice=[0.5,1,2,5,10,20].filter(v=>v<=want).pop()||0.5;
 $('scale').innerHTML=`${nice} m<i style="width:${Math.round(nice/mpp)}px"></i>`;
}

let d2=null, mv2=false;
wrap.addEventListener('pointerdown',e=>{
 if(e.button!==0||e.target.closest('.ctl,.mapleg')) return;
 cancelAnimationFrame(anim); d2={x:e.clientX,y:e.clientY,vx:vb.x,vy:vb.y,id:e.pointerId}; mv2=false;
});
wrap.addEventListener('pointermove',e=>{
 if(!d2||e.pointerId!==d2.id) return;
 const dx=e.clientX-d2.x, dy=e.clientY-d2.y;
 if(!mv2&&Math.hypot(dx,dy)>4){mv2=true; wrap.classList.add('drag'); try{wrap.setPointerCapture(e.pointerId)}catch(_){}}
 if(mv2){const k=cur().k; setView(d2.vx-dx*k+vb.w/2,d2.vy-dy*k+vb.h/2,k);}
});
wrap.addEventListener('pointerup',()=>{d2=null; wrap.classList.remove('drag');});
wrap.addEventListener('wheel',e=>{e.preventDefault(); cancelAnimationFrame(anim); const [x,y]=local(e);
 const t=zoomTarget(x,y,Math.exp(-Math.max(-300,Math.min(300,e.deltaY))*0.0022)); setView(t.cx,t.cy,t.k);},{passive:false});
$('zi').onclick=()=>animTo(zoomTarget(CW()/2,CH()/2,1.7));
$('zo').onclick=()=>animTo(zoomTarget(CW()/2,CH()/2,1/1.7));
$('zf').onclick=()=>animTo(fitView());

// ---------- CDF SVG Chart (All 3 Passes vs 100% True Mesh) ----------
function drawCDF(){
 const W=430, H=200, L=42, R=12, T=22, B=30, pw=W-L-R, ph=H-T-B;
 const X=cm=>L+(cm/20)*pw, Y=pct=>T+(1-(pct-40)/60)*ph;
 let s=`<defs><clipPath id="cdfclip"><rect x="${L}" y="${T}" width="${pw}" height="${ph}"/></clipPath></defs>`;
 // Gridlines
 for(const y of [40,50,60,70,80,90,100]){
  const yy=Y(y);
  s+=`<line x1="${L}" y1="${yy}" x2="${W-R}" y2="${yy}" stroke="currentColor" opacity="${y===100?.28:.12}"/>`;
  s+=`<text x="${L-6}" y="${yy+3.5}" text-anchor="end" font-size="10" fill="currentColor" opacity=".68">${y}%</text>`;
 }
 for(const x of [0,5,10,15,20]){
  const xx=X(x);
  s+=`<line x1="${xx}" y1="${T}" x2="${xx}" y2="${H-B}" stroke="currentColor" opacity=".1"/>`;
  s+=`<text x="${xx}" y="${H-B+14}" text-anchor="middle" font-size="10" fill="currentColor" opacity=".68">${x} cm</text>`;
 }
 // Threshold lines: s = 5.0 cm and sqrt(2)*s = 7.07 cm — labels placed cleanly above the 100% gridline
 const x5=X(5.0), x71=X(7.071);
 s+=`<line x1="${x5}" y1="${T}" x2="${x5}" y2="${H-B}" stroke="currentColor" stroke-dasharray="5 3" opacity=".55"/>`;
 s+=`<line x1="${x71}" y1="${T}" x2="${x71}" y2="${H-B}" stroke="currentColor" stroke-dasharray="2 3" opacity=".42"/>`;
 s+=`<text x="${x5}" y="${T-6}" text-anchor="middle" font-size="9.5" font-weight="600" fill="currentColor" opacity=".78">5 cm</text>`;
 s+=`<text x="${x71+24}" y="${T-6}" text-anchor="middle" font-size="9" fill="currentColor" opacity=".68">√2·s (7.1)</text>`;

 // Curves (clipped cleanly to plot box; inactive dimmed, active bold on top)
 const drawOrder=[0,1,2].sort((a,b)=>(a===curPass)-(b===curPass));
 for(const i of drawOrder){
  const p=D.passes[i], on=i===curPass, col=PCOLS[i];
  const pts=p.gt.cdf_x.map((x,j)=>`${X(x).toFixed(1)},${Y(p.gt.cdf_y[j]).toFixed(1)}`).join(' ');
  s+=`<polyline clip-path="url(#cdfclip)" points="${pts}" fill="none" stroke="${col}" stroke-width="${on?3:1.7}" opacity="${on?1:.42}" stroke-linejoin="round"/>`;
  const cy5=Y(p.gt.pct5), cy71=Y(p.gt.pct71);
  s+=`<circle cx="${x5}" cy="${cy5}" r="${on?4.5:2.8}" fill="${col}" stroke="var(--card)" stroke-width="${on?1.6:0.9}"/>`;
  if(on){
   s+=`<circle cx="${x71}" cy="${cy71}" r="3.5" fill="${col}" stroke="var(--card)" stroke-width="1.3"/>`;
   const ly=i===2?cy71+17:(i===1?cy71+16:cy71+17);
   const lx=x71+10, txt=`Pass ${i+1}: ${p.gt.pct5}% (≤5 cm)`;
   s+=`<rect x="${lx-4}" y="${ly-11}" width="${txt.length*6.3+8}" height="15" rx="3.5" fill="var(--card)" fill-opacity=".86"/>`;
   s+=`<text x="${lx}" y="${ly}" font-size="11" font-weight="700" fill="${col}">${txt}</text>`;
  }
 }
 s+=`<text x="${L+pw/2}" y="${H-3}" text-anchor="middle" font-size="10" fill="currentColor" opacity=".68">Distance from 100% true building mesh to nearest building LiDAR point</text>`;
 $('cdf').setAttribute('viewBox',`0 0 ${W} ${H}`);
 $('cdf').innerHTML=s;
 $('cdfnote').textContent=`Pass ${curPass+1}: ${P().gt.pct5}% at ≤5 cm · ${P().gt.pct71}% at ≤7.1 cm`;
 $('cdfleg').innerHTML=D.passes.map((p,i)=>
  `<span style="${i===curPass?'font-weight:700;color:var(--ink)':''}"><i style="background:${PCOLS[i]};height:${i===curPass?4:2}px"></i>Pass ${i+1}: ${p.gt.pct5}%</span>`
 ).join('');
}

// ---------- Render active pass (2D + panel) ----------
function renderPass(){
 const p=P(), sc=p.scanq, gt=p.gt, pa=p.patch_agr||{};
 for(const b of $('passbar').children) b.classList.toggle('on',+b.dataset.p===curPass);
 const pa71=pa.sqrt2_s||{}, pa5=pa.s||{};
 $('tiles').innerHTML=
  `<div class="tile"><b style="color:${PCOLS[curPass]}">${gt.pct5.toFixed(1)}%</b><span>true coverage of the whole office: surface within 5 cm of a point (${gt.cov5_m2} / ${gt.total_m2} m²)</span></div>`+
  (pa71.underreport_pp!=null?
   `<div class="tile"><b>${pa71.scanq_pass_pct.toFixed(1)} vs ${pa71.gt_pass_pct.toFixed(1)}%</b><span>scanq pass vs truly covered (within 7.1 cm), on the same ${pa.matched_building_m2} m². scanq's headline ${sc.met_pct.toFixed(1)}% is a share of the ${sc.surface_m2} m² scanned, not of the office.</span></div>`:
   `<div class="tile"><b>${sc.met_pct.toFixed(1)}%</b><span>scanq: share of the ${sc.surface_m2} m² scanned, not of the office</span></div>`)+
  `<div class="tile"><b>${p.walk_m} m</b><span>walked in Pass ${p.idx} (${p.duration_s} s)${p.idx>1?` · ${p.walk_cum_m} m in all passes`:''}</span></div>`+
  `<div class="tile"><b>${sc.prio_actions}</b><span>${sc.prio_actions===0?'remaining · converged!':`priority (${sc.total_actions} total · +${sc.prio_gain_m2} m²)`}</span></div>`;

 drawCDF();

 $('tblpass').textContent=`Pass ${p.idx}`;
 $('gtbl').innerHTML=`<caption>The two true columns are shares of all surface in the office. The last one is scanq's share of only what was scanned, so the two do not compare.</caption><thead><tr><th>Surface</th><th>All m²</th><th>True ≤5 cm</th><th>True ≤7.1 cm</th><th>scanq, of scanned</th></tr></thead><tbody>`+
  gt.rows.map(r=>`<tr><td>${r.name}</td><td>${Number(r.true_m2).toFixed(1)}</td><td class="hi">${r.gt5.toFixed(1)}%</td><td>${r.gt71.toFixed(1)}%</td><td>${r.scanq_pct.toFixed(1)}%<small>of ${Number(r.scanq_m2).toFixed(1)} m²</small></td></tr>`).join('')+
  `<tr><td class="hi">All observable</td><td class="hi">${gt.total_m2}</td><td class="hi">${gt.pct5.toFixed(1)}%</td><td class="hi">${gt.pct71.toFixed(1)}%</td><td class="hi">${sc.met_pct.toFixed(1)}%<small>of ${sc.surface_m2} m²</small></td></tr></tbody>`;

 $('sub').textContent=`18 × 12 × 3.0 m office · ${D.closed_room.obs_m2} m² accessible GT (100%) + ${D.closed_room.area_m2} m² locked room S3 (${D.closed_room.pct_of_full}% of ${D.closed_room.full_m2} m² full building) · strict 0-gap s = 5 cm (≤ √2·s = 7.1 cm bound)`;
 $('facts').innerHTML=
  `<div><b>${D.feas.new_ok}/${D.feas.new_n} standpoints &amp; ${D.feas.new_p}/${D.feas.new_n} paths collision-free</b>0.50 m body; ${D.feas.new_p<D.feas.new_n?`${D.feas.new_pb}/${D.feas.new_n} paths if only obstacles in the 0.30–2.0 m band count (max ${D.feas.new_pen} cm).`:'contact within 1 mm is not a collision.'} Legacy: ${D.feas.leg_ok}/${D.feas.leg_n} standpoints, ${D.feas.leg_p}/${D.feas.leg_n} paths</div>`+
  `<div><b>${pa71.agree_pct!=null?`${pa71.agree_pct}% agree · ${pa71.false_pass_pct}% false pass · ${pa71.false_fail_pct}% false fail`:'–'}</b>Per patch vs GT ≤ 7.1 cm (√2·s) on ${pa.matched_building_m2||'–'} m² matched; at ≤ 5 cm: ${pa5.agree_pct??'–'}% / ${pa5.false_pass_pct??'–'}% / ${pa5.false_fail_pct??'–'}%</div>`+
  `<div><b>${D.presumed.scanq_m2} m² vs. ${D.presumed.gt_m2} m² true</b>Presumed wall behind furniture (Pass 1)</div>`+
  `<div><b>${pa.unmatched_non_gt_m2!=null?pa.unmatched_non_gt_m2+' m²':'–'}</b>scanq surface with no GT counterpart${pa.unmatched_by_mesh_label_m2?': nearest mesh '+Object.entries(pa.unmatched_by_mesh_label_m2).map(([k,v])=>`${k} ${v}`).join(', ')+' m²':''}</div>`;
 const fullPct=(100*gt.cov5_m2/D.closed_room.full_m2).toFixed(1);
 $('closedbox').innerHTML=
  `<b>Closed room S3 (locked door): ${D.closed_room.area_m2} m² (${D.closed_room.pct_of_full}% of ${D.closed_room.full_m2} m² full building)</b> — 0% scanned, excluded from accessible GT above. Including S3, Pass ${p.idx} covers <b>${fullPct}%</b> of the entire building (${gt.cov5_m2} / ${D.closed_room.full_m2} m²).`;
 $('gtnote').innerHTML=
  `<b>Note on metrics &amp; denominators:</b> Full-building GT measures per-point distance to the nearest building hit on the same side of the surface over all ${gt.total_m2} m² of exposed building surfaces (including unvisited rooms). ` +
  `scanq grades only the ${sc.surface_m2} m² actually scanned (all-or-nothing per 20 cm patch), ${pa.unmatched_non_gt_m2||'–'} m² of which has no GT counterpart. ` +
  `Per-patch validation on the ${pa.matched_building_m2||'–'} m² matched building patches (GT worst-case distance from a ${pa.gt_lattice_cm||'–'} cm lattice): ` +
  `scanq passes ${pa71.scanq_pass_pct??'–'}% while ${pa71.gt_pass_pct??'–'}% truly meets ≤ 7.1 cm and ${pa5.gt_pass_pct??'–'}% meets ≤ 5 cm. ` +
  `A scanq pass is almost always right (${pa71.false_pass_pct??'–'}% false pass at ≤ 7.1 cm, ${pa5.false_pass_pct??'–'}% at ≤ 5 cm), but ${pa71.false_fail_pct??'–'}% of the area it fails truly meets ≤ 7.1 cm ` +
  `(${pa5.false_fail_pct??'–'}% even meets ≤ 5 cm): the strict rule is conservative and under-reports by ${pa71.underreport_pp??'–'} pp.`;

 // 2D floorplan
 const im=$('img0');
 im.setAttribute('href','data:image/png;base64,'+p.floor_png);
 im.setAttribute('width',p.W); im.setAttribute('height',p.H);
 im.setAttribute('preserveAspectRatio','none'); im.style.imageRendering='pixelated';
 $('walk').setAttribute('d',p.path_d); $('walkc').setAttribute('d',p.path_d);

 draw2DMarksAndList();
 setView(p.W/2,p.H/2,kFit());
 if(glReady){update3DColors(); render3D();}
}

function draw2DMarksAndList(){
 const p=P();
 marks.innerHTML=''; hl.innerHTML=''; $('actlist').innerHTML='';
 const cs=p.items.find(i=>i.id===sel);
 if(cs&&cs.pts){
  let d=''; const q=p.cpx;
  for(let i=0;i<cs.pts.length;i+=2) d+=`M${cs.pts[i]} ${cs.pts[i+1]}h${q}v${q}h${-q}z`;
  hl.innerHTML=`<circle cx="${cs.x}" cy="${cs.y}" r="${p.rpx}" fill="none" stroke="${D.col[cs.kind]}" stroke-width="2.2" stroke-dasharray="7 5" vector-effect="non-scaling-stroke" opacity=".9"/>`+
   `<path d="${d}" fill="${D.tgcol}" fill-opacity=".88" stroke="#713f12" stroke-width=".85" vector-effect="non-scaling-stroke"/>`;
 }
 for(const a of p.items) if(a.tx!=null&&sel!==a.id){
  const l=document.createElementNS(NS,'line');
  for(const [n,v] of [['x1',a.x],['y1',a.y],['x2',a.tx],['y2',a.ty],['stroke',D.col[a.kind]],['stroke-width',a.prio==='minor'?1.5:2.4],['stroke-dasharray','5 4'],['vector-effect','non-scaling-stroke'],['opacity',a.prio==='minor'?.5:.85]]) l.setAttribute(n,v);
  l.style.pointerEvents='none'; marks.appendChild(l);
 }
 const hexPts=r=>{const a=[]; for(let i=0;i<6;i++){const th=-Math.PI/2+i*Math.PI/3; a.push(`${(r*Math.cos(th)).toFixed(1)},${(r*Math.sin(th)).toFixed(1)}`);} return a.join(' ');};
 const mkShape=(kind,r,fill,sw,op)=>{
  if(kind==='enter'){const d=r*1.86; return `<rect x="${(-d/2).toFixed(1)}" y="${(-d/2).toFixed(1)}" width="${d.toFixed(1)}" height="${d.toFixed(1)}" rx="5" fill="${fill}" stroke="#fff" stroke-width="${sw}" opacity="${op}"/>`;}
  if(kind==='explore') return `<polygon points="${hexPts(r*1.12)}" fill="${fill}" stroke="#fff" stroke-width="${sw}" stroke-linejoin="round" opacity="${op}"/>`;
  return `<circle r="${r}" fill="${fill}" stroke="#fff" stroke-width="${sw}" opacity="${op}"/>`;
 };
 const mkHalo=(kind,r)=>{
  if(kind==='enter'){const d=(r+4)*1.86; return `<rect x="${(-d/2).toFixed(1)}" y="${(-d/2).toFixed(1)}" width="${d.toFixed(1)}" height="${d.toFixed(1)}" rx="7" fill="none" stroke="#0f172a" stroke-width="2.6" opacity=".88"/>`;}
  if(kind==='explore') return `<polygon points="${hexPts((r+4)*1.12)}" fill="none" stroke="#0f172a" stroke-width="2.6" stroke-linejoin="round" opacity=".88"/>`;
  return `<circle r="${r+4}" fill="none" stroke="#0f172a" stroke-width="2.6" opacity=".88"/>`;
 };
 const order=p.items.slice().reverse().sort((a,b)=>(a.id===sel)-(b.id===sel));
 for(const a of order){
  const c=D.col[a.kind], g=document.createElementNS(NS,'g'), isS=sel===a.id, r=isS?16:(a.prio==='minor'?10:13);
  g.dataset.x=a.x; g.dataset.y=a.y; g.dataset.r=r; g.dataset.col=c; g.dataset.sel=isS?'1':'0'; g.style.cursor='pointer';
  const op=a.prio==='minor'?.78:1, sw=isS?3.2:2.2;
  g.innerHTML=(isS?mkHalo(a.kind,r):'')+mkShape(a.kind,r,c,sw,op)+
   `<text y="4" text-anchor="middle" font-size="${a.prio==='minor'?9:12}" font-weight="700" fill="#fff" font-family="system-ui,sans-serif">${a.id}</text>`;
  g.addEventListener('click',e=>{e.stopPropagation(); pick(a.id);});
  marks.appendChild(g);
 }

 const nOp=p.items.filter(a=>a.opening).length, nMin=p.items.filter(a=>!a.opening&&a.prio==='minor').length, nPr=p.items.length-nOp-nMin;
 $('acthd').textContent=p.items.length?`Recommended stops after Pass ${p.idx} (${nPr} priority, ${nMin} minor${nOp?`, ${nOp} opening${nOp>1?'s':''}`:''})`:`After Pass ${p.idx} — Converged`;
 if(!p.items.length){
  $('actlist').innerHTML=`<div class="doneban"><b>✓ 0 remaining stops — all reachable rooms covered</b>Exact 3D mesh coverage reached <b>${p.gt.pct5}%</b> (≤5 cm) and <b>${p.gt.pct71}%</b> (≤7.1 cm), while scanq grades <b>${p.scanq.met_pct}%</b> of ${p.scanq.surface_m2} m² scanned. The remaining ${(100-p.gt.pct5).toFixed(1)}% is physically unreachable without moving furniture or changing hardware (narrow 0.65 m nook, walls behind furniture, and vertical sensor blind cone).</div>`;
 } else {
  for(const a of p.items){
   const el=document.createElement('div');
   el.className='act'+(sel===a.id?' sel':'')+(a.prio==='minor'?' minor':'');
   const tp=(a.types||[]).slice(0,2).map(t=>t[0]).join(' & ');
   const what=a.opening?`Opening not walked into`:[D.text[a.kind],a.walk!=null?a.walk+' m walk':''].filter(Boolean).join(' · ')+(a.prio==='minor'?' (minor)':'');
   const meta=a.opening?`${a.opening} m wide · ${a.beyond} m² unseen behind`:`${tp?`mostly ${tp} · `:''}${a.clr!=null?a.clr.toFixed(2)+' m clr':''}${a.roi!=null?' · ROI '+a.roi.toFixed(2):''}`;
   const gain=a.gain!=null?`+${Number(a.gain).toFixed(1)} m²<small>+${a.gain_pct.toFixed(1)}%</small>`:'';
   const numCls=a.kind==='enter'?'num sq':(a.kind==='explore'?'num hx':'num');
   const why=(sel===a.id&&a.area!=null)?`<div class="why"><b>${Number(a.area).toFixed(1)} m²</b> failing surface in view (yellow on plan): ${Number(a.new).toFixed(1)} m² never seen within ${p.scanq.range_m} m${a.closer>0?`, ${Number(a.closer).toFixed(1)} m² seen further away`:''}. ${a.types.map(t=>`${t[0]} ${Number(t[1]).toFixed(1)}`).join(' · ')} m²</div>`:'';
   el.innerHTML=`<div class="${numCls}" style="background:${D.col[a.kind]}">${a.id}</div>`+
    `<div><div class="what">${what}</div><div class="meta">${meta}</div></div>`+
    `<div class="gain">${gain}</div>${why}`;
   el.onclick=()=>pick(a.id);
   $('actlist').appendChild(el);
  }
 }
 onView(cur().k);
}

function pick(id){
 sel=sel===id?null:id;
 if(curView!=='2d') setViewMode('2d');
 draw2DMarksAndList();
 if(sel!=null){const a=P().items.find(i=>i.id===sel); if(a) animTo({cx:a.x,cy:a.y,k:Math.min(cur().k,2.4*P().rpx/Math.min(CW(),CH()))});}
}
function setPass(i){curPass=i; sel=null; renderPass();}

// ---------- View switch (2D / 3D) ----------
function setViewMode(m){
 curView=m;
 $('viewsw').classList.toggle('dark',m==='3d');
 for(const b of $('viewsw').children) b.classList.toggle('on',b.dataset.v===m);
 $('v2d').style.display=m==='2d'?'':'none';
 $('v3d').style.display=m==='3d'?'':'none';
 if(m==='3d'){init3D(); update3DColors(); render3D();} else setView(P().W/2,P().H/2,kFit());
}
$('viewsw').onclick=e=>{const b=e.target.closest('[data-v]'); if(b) setViewMode(b.dataset.v);};

// ---------- 3D WebGL Viewer (lazy-init on first 3D view) ----------
let gl, pMesh, pPt, pLn, meshes={}, trBufs=[], stBufs=[], ptMain, ptCeil, mode3='diff', grid3=null;
let cam={tx:7.2,ty:5.8,tz:0.65,yaw:-0.62,pitch:0.78,dist:26.5};

function init3D(){
 if(glReady) return;
 const canvas=$('gl'); gl=canvas.getContext('webgl',{antialias:true,alpha:false});
 if(!gl) return;
 glReady=true;
 const mkP=(vs,fs)=>{const p=gl.createProgram(); for(const [t,s] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
  const sh=gl.createShader(t); gl.shaderSource(sh,s); gl.compileShader(sh); gl.attachShader(p,sh);} gl.linkProgram(p); return p;};
 pMesh=mkP(`attribute vec3 aPos,aNrm; uniform mat4 uMVP; varying vec3 vNrm; void main(){gl_Position=uMVP*vec4(aPos,1.0); vNrm=aNrm;}`,
  `precision mediump float; varying vec3 vNrm; uniform vec4 uCol; void main(){float d=abs(dot(normalize(vNrm),normalize(vec3(0.45,0.65,0.85)))); gl_FragColor=vec4(uCol.rgb*(0.45+0.55*d),uCol.a);}`);
 pPt=mkP(`attribute vec3 aPos,aCol; uniform mat4 uMVP; uniform float uSize; varying vec3 vCol; void main(){gl_Position=uMVP*vec4(aPos,1.0); gl_PointSize=uSize; vCol=aCol;}`,
  `precision mediump float; varying vec3 vCol; void main(){vec2 c=gl_PointCoord-0.5; if(dot(c,c)>0.25) discard; gl_FragColor=vec4(vCol,1.0);}`);
 pLn=mkP(`attribute vec3 aPos; uniform mat4 uMVP; void main(){gl_Position=uMVP*vec4(aPos,1.0);}`,
  `precision mediump float; uniform vec4 uCol; void main(){gl_FragColor=uCol;}`);
 const mkB=a=>{const b=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,b); gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(a),gl.STATIC_DRAW); return b;};
 const V=D.v3d;
 for(const [k,[pos,nrm]] of Object.entries(V.mesh)) meshes[k]={pos:mkB(pos),nrm:mkB(nrm),count:pos.length/3};
 // 3D cross-ribbon trajectories (horizontal + vertical triangle strips so walks stay thick & clear from every angle)
 const mkRib=(arr,hw)=>{const v=[];
  for(let i=0;i+5<arr.length;i+=3){
   const x0=arr[i],y0=arr[i+1],z0=arr[i+2],x1=arr[i+3],y1=arr[i+4],z1=arr[i+5];
   const dx=x1-x0,dy=y1-y0,dl=Math.hypot(dx,dy); if(dl<1e-4) continue;
   const rx=-dy/dl*hw, ry=dx/dl*hw;
   v.push(x0-rx,y0-ry,z0, x0+rx,y0+ry,z0, x1+rx,y1+ry,z1, x0-rx,y0-ry,z0, x1+rx,y1+ry,z1, x1-rx,y1-ry,z1);
   v.push(x0,y0,z0-hw, x0,y0,z0+hw, x1,y1,z1+hw, x0,y0,z0-hw, x1,y1,z1+hw, x1,y1,z1-hw);
  } return {buf:mkB(v),count:v.length/3,tris:true};};
 trBufs=[
  {wide:mkRib(V.tr1,0.06),thin:mkRib(V.tr1,0.032)},
  {wide:mkRib(V.tr2,0.06),thin:mkRib(V.tr2,0.032)},
  {wide:mkRib(V.tr3,0.06),thin:mkRib(V.tr3,0.032)},
 ];
 const mkS=(list,rgb)=>{const p=new Float32Array(list.length*3),c=new Float32Array(list.length*3),dk=new Float32Array(list.length*3);
  for(let i=0;i<list.length;i++){p[i*3]=list[i][0];p[i*3+1]=list[i][1];p[i*3+2]=list[i][2]+0.04;c[i*3]=rgb[0];c[i*3+1]=rgb[1];c[i*3+2]=rgb[2];dk[i*3]=0.06;dk[i*3+1]=0.09;dk[i*3+2]=0.14;}
  return {pos:mkB(p),col:mkB(c),dk:mkB(dk),count:list.length};};
 stBufs=[null,mkS(V.stops2,[0.99,0.88,0.28]),mkS(V.stops3,[0.99,0.88,0.28])];
 // 1 m floor grid over the floor's extent, bold every 5 m
 {const fp=V.mesh.floor[0]; let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9,z0=-1e9;
  for(let i=0;i<fp.length;i+=3){x0=Math.min(x0,fp[i]);x1=Math.max(x1,fp[i]);y0=Math.min(y0,fp[i+1]);y1=Math.max(y1,fp[i+1]);z0=Math.max(z0,fp[i+2]);}
  x0=Math.floor(x0); y0=Math.floor(y0); x1=Math.ceil(x1); y1=Math.ceil(y1); const z=z0+0.025, thin=[], bold=[];   // on top of the walking surface, just above the GT points
  for(let x=x0;x<=x1;x++) ((x-x0)%5===0?bold:thin).push(x,y0,z,x,y1,z);
  for(let y=y0;y<=y1;y++) ((y-y0)%5===0?bold:thin).push(x0,y,z,x1,y,z);
  grid3={thin:{buf:mkB(thin),count:thin.length/3},bold:{buf:mkB(bold),count:bold.length/3},x0,x1,y0,y1,z};}

 const idxM=[], idxC=[];
 for(let i=0;i<V.st.length;i++) (V.ic[i]?idxC:idxM).push(i);
 const mkSub=idxs=>{const p=new Float32Array(idxs.length*3);
  for(let j=0;j<idxs.length;j++){const i=idxs[j]; p[j*3]=V.pts[i*3]; p[j*3+1]=V.pts[i*3+1]; p[j*3+2]=V.pts[i*3+2];}
  return {idxs,posBuf:mkB(p),colBuf:gl.createBuffer(),count:idxs.length};};
 ptMain=mkSub(idxM); ptCeil=mkSub(idxC);

 $('m3').onclick=e=>{const b=e.target.closest('[data-m]'); if(!b) return; mode3=b.dataset.m;
  for(const x of $('m3').children) x.classList.toggle('on',x.dataset.m===mode3); update3DColors(); render3D();};
 for(const id of ['tCeil','tFurn','tTr','tClosed','tOut']) $(id).onchange=render3D;
 const setCamBtn=id=>{for(const b of $('camrow').children) b.classList.toggle('on',b.id===id);};
 const sc=(id,tx,ty,tz,yaw,pitch,dist)=>{cam={tx,ty,tz,yaw,pitch,dist}; setCamBtn(id); render3D();};
 $('cIso').onclick=()=>sc('cIso',7.2,5.8,0.65,-0.62,0.78,26.5); $('cTop').onclick=()=>sc('cTop',8.2,6.0,1.0,0,1.52,27);
 $('cCor').onclick=()=>sc('cCor',9,6,1.4,-1.57,0.22,12); $('cSoff').onclick=()=>sc('cSoff',16.2,6,2.2,-2.2,0.35,7.5);

 let dg=null;
 canvas.addEventListener('contextmenu',e=>e.preventDefault());
 canvas.addEventListener('pointerdown',e=>{dg={x:e.clientX,y:e.clientY,pan:e.button===2||e.shiftKey,cam:{...cam}}; canvas.classList.add('drag'); canvas.setPointerCapture(e.pointerId);});
 canvas.addEventListener('pointermove',e=>{
  if(!dg) return; const dx=e.clientX-dg.x, dy=e.clientY-dg.y;
  if(Math.hypot(dx,dy)>3) setCamBtn('');
  if(dg.pan){const s=dg.cam.dist*0.0018, cy=Math.cos(dg.cam.yaw), sy=Math.sin(dg.cam.yaw);
   cam.tx=dg.cam.tx+(dx*sy-dy*cy)*s; cam.ty=dg.cam.ty+(-dx*cy-dy*sy)*s;}
  else{cam.yaw=dg.cam.yaw-dx*0.007; cam.pitch=Math.max(0.06,Math.min(1.54,dg.cam.pitch+dy*0.007));}
  render3D();
 });
 canvas.addEventListener('pointerup',()=>{dg=null; canvas.classList.remove('drag');});
 canvas.addEventListener('wheel',e=>{e.preventDefault(); cam.dist=Math.max(3,Math.min(60,cam.dist*Math.exp(e.deltaY*0.0012))); render3D();},{passive:false});
}

// Colour-blind-safe Okabe-Ito teal-green / sky / lavender for covered, vermilion-red for missed; bold gold & silver walks
const C3={0:[0.08,0.72,0.65],1:[0.22,0.74,0.97],2:[0.75,0.52,0.99],miss:[0.94,0.27,0.14]};
const css3=c=>`rgb(${c.map(v=>Math.round(255*v)).join(',')})`;
function update3DColors(){
 if(!glReady) return;
 const V=D.v3d;
 for(const sub of [ptMain,ptCeil]){
  const col=new Float32Array(sub.count*3);
  for(let j=0;j<sub.count;j++){
   const st=V.st[sub.idxs[j]]; let c;
   if(mode3==='diff'){
    if(st<=curPass) c=C3[st];
    else c=C3.miss;
   } else {
    c=st<=curPass?C3[0]:C3.miss;
   }
   col[j*3]=c[0]; col[j*3+1]=c[1]; col[j*3+2]=c[2];
  }
  gl.bindBuffer(gl.ARRAY_BUFFER,sub.colBuf); gl.bufferData(gl.ARRAY_BUFFER,col,gl.STATIC_DRAW);
 }
 const p=P();
 if(mode3==='gt') $('leg3').innerHTML=
  `<div><i style="background:#94add1"></i>Walls · <i style="background:#738599"></i>Floor</div>`+
  `<div><i style="background:#f59e1f"></i>Sloped soffits · <i style="background:#c4a87c"></i>Furniture</div>`;
 else if(mode3==='bin') $('leg3').innerHTML=
  `<div><i style="background:${css3(C3[0])}"></i>Covered ≤5 cm (${p.gt.pct5}%)</div>`+
  `<div><i style="background:${css3(C3.miss)}"></i>Missed >5 cm (${(100-p.gt.pct5).toFixed(1)}%)</div>`;
 else $('leg3').innerHTML=
  `<div><i style="background:${css3(C3[0])}"></i>Pass 1 covered (${D.passes[0].gt.pct5}%)</div>`+
  (curPass>=1?`<div><i style="background:${css3(C3[1])}"></i>Fixed in Pass 2 (→ ${D.passes[1].gt.pct5}%)</div>`:'')+
  (curPass>=2?`<div><i style="background:${css3(C3[2])}"></i>Fixed in Pass 3 (→ ${D.passes[2].gt.pct5}%)</div>`:'')+
  `<div><i style="background:${css3(C3.miss)}"></i>Still missed after Pass ${curPass+1}</div>`;
 $('leg3').innerHTML+=
  `<div><i style="background:#fde047;height:4px"></i>Walk, Pass ${curPass+1}: ${p.walk_m} m${curPass?` (${p.walk_cum_m} m in all)`:''}</div>`+
  (curPass?`<div><i style="background:#cbd5e1;height:3px"></i>Earlier walks</div><div><i style="background:#fde047;border-radius:50%;border:1.5px solid #0f172a"></i>Stops of Pass ${curPass+1}</div>`:'')+
  `<div><i class="gridic"></i>Floor grid: 1 m, bold every 5 m</div>`;
}

function mul4(a,b){const o=new Float32Array(16); for(let i=0;i<4;i++) for(let j=0;j<4;j++){let s=0; for(let k=0;k<4;k++) s+=a[k*4+j]*b[i*4+k]; o[i*4+j]=s;} return o;}
function persp(fov,asp,n,f){const t=1/Math.tan(fov/2), o=new Float32Array(16); o[0]=t/asp; o[5]=t; o[10]=(f+n)/(n-f); o[11]=-1; o[14]=2*f*n/(n-f); return o;}
function lookAt(ex,ey,ez,tx,ty,tz){
 let fx=tx-ex,fy=ty-ey,fz=tz-ez, fl=Math.hypot(fx,fy,fz)||1; fx/=fl; fy/=fl; fz/=fl;
 let rx=fy, ry=-fx, rl=Math.hypot(rx,ry)||1; rx/=rl; ry/=rl;
 let ux=ry*fz, uy=-rx*fz, uz=rx*fy-ry*fx;
 return new Float32Array([rx,ux,-fx,0, ry,uy,-fy,0, 0,uz,-fz,0, -(rx*ex+ry*ey),-(ux*ex+uy*ey+uz*ez),fx*ex+fy*ey+fz*ez,1]);
}
function render3D(){
 if(!glReady||curView!=='3d') return;
 const canvas=$('gl'), dpr=Math.min(window.devicePixelRatio||1,2);
 const w=Math.floor(canvas.clientWidth*dpr), h=Math.floor(canvas.clientHeight*dpr);
 if(canvas.width!==w||canvas.height!==h){canvas.width=w; canvas.height=h;}
 gl.viewport(0,0,w,h); gl.clearColor(0.06,0.075,0.10,1); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
 const ex=cam.tx+cam.dist*Math.cos(cam.pitch)*Math.cos(cam.yaw), ey=cam.ty+cam.dist*Math.cos(cam.pitch)*Math.sin(cam.yaw), ez=cam.tz+cam.dist*Math.sin(cam.pitch);
 const mvp=mul4(persp(0.75,w/Math.max(h,1),0.2,120), lookAt(ex,ey,ez,cam.tx,cam.ty,cam.tz));
 const dm=(m,col)=>{gl.useProgram(pMesh); gl.uniformMatrix4fv(gl.getUniformLocation(pMesh,'uMVP'),false,mvp); gl.uniform4fv(gl.getUniformLocation(pMesh,'uCol'),col);
  const ap=gl.getAttribLocation(pMesh,'aPos'), an=gl.getAttribLocation(pMesh,'aNrm');
  gl.bindBuffer(gl.ARRAY_BUFFER,m.pos); gl.enableVertexAttribArray(ap); gl.vertexAttribPointer(ap,3,gl.FLOAT,false,0,0);
  gl.bindBuffer(gl.ARRAY_BUFFER,m.nrm); gl.enableVertexAttribArray(an); gl.vertexAttribPointer(an,3,gl.FLOAT,false,0,0);
  gl.drawArrays(gl.TRIANGLES,0,m.count);};
 const dp=(sub,sz)=>{gl.useProgram(pPt); gl.uniformMatrix4fv(gl.getUniformLocation(pPt,'uMVP'),false,mvp); gl.uniform1f(gl.getUniformLocation(pPt,'uSize'),sz);
  const ap=gl.getAttribLocation(pPt,'aPos'), ac=gl.getAttribLocation(pPt,'aCol');
  gl.bindBuffer(gl.ARRAY_BUFFER,sub.posBuf||sub.pos); gl.enableVertexAttribArray(ap); gl.vertexAttribPointer(ap,3,gl.FLOAT,false,0,0);
  gl.bindBuffer(gl.ARRAY_BUFFER,sub.colBuf||sub.col); gl.enableVertexAttribArray(ac); gl.vertexAttribPointer(ac,3,gl.FLOAT,false,0,0);
  gl.drawArrays(gl.POINTS,0,sub.count);};
 const dl=(b,col)=>{gl.useProgram(pLn); gl.uniformMatrix4fv(gl.getUniformLocation(pLn,'uMVP'),false,mvp); gl.uniform4fv(gl.getUniformLocation(pLn,'uCol'),col);
  const ap=gl.getAttribLocation(pLn,'aPos'); gl.bindBuffer(gl.ARRAY_BUFFER,b.buf); gl.enableVertexAttribArray(ap); gl.vertexAttribPointer(ap,3,gl.FLOAT,false,0,0);
  gl.drawArrays(b.tris?gl.TRIANGLES:(b.lines?gl.LINES:gl.LINE_STRIP),0,b.count);};

 const dim=mode3==='gt'?1.0:0.42;
 dm(meshes.floor,[0.24*dim+0.12,0.27*dim+0.13,0.32*dim+0.15,1]);
 dm(meshes.wall,[0.35*dim+0.15,0.39*dim+0.16,0.46*dim+0.18,1]);
 dm(meshes.tilted,mode3==='gt'?[0.95,0.62,0.12,1]:[0.52,0.44,0.30,1]);
 if($('tCeil').checked) dm(meshes.ceiling,[0.36,0.36,0.44,0.85]);
 if($('tFurn').checked) dm(meshes.furniture,[0.74,0.62,0.44,0.92]);
 if($('tClosed').checked) dm(meshes.closed,[0.25,0.22,0.28,0.55]);
 if($('tOut').checked) dm(meshes.outside,[0.28,0.38,0.42,0.45]);
 dl({...grid3.thin,lines:true},[0.55,0.60,0.68,0.35]); dl({...grid3.bold,lines:true},[0.75,0.80,0.88,0.75]);
 if(mode3!=='gt'){const psz=Math.max(2.5,Math.min(7,75/cam.dist))*dpr; dp(ptMain,psz); if($('tCeil').checked) dp(ptCeil,psz);}
 if($('tTr').checked){
  const WC=[0.99,0.88,0.28,1], GC=[0.80,0.84,0.90,0.85];
  for(let i=0;i<curPass;i++) dl(trBufs[i].thin,GC);
  dl(trBufs[curPass].wide,WC);
  if(curPass>=1){
   const sb=stBufs[curPass];
   gl.depthMask(false); dp({pos:sb.pos,col:sb.dk,count:sb.count},15*dpr); gl.depthMask(true);
   dp({pos:sb.pos,col:sb.col,count:sb.count},10.5*dpr);
  }
 }
 // metre labels along two edges of the floor grid (kept clear of edges and open HUD)
 let rh=''; const cw=canvas.clientWidth, ch=canvas.clientHeight, G=grid3;
 const hr=$('hud3').getBoundingClientRect(), cr=canvas.getBoundingClientRect();
 const hx1=hr.right-cr.left+8, hy1=hr.bottom-cr.top+8;
 const proj=(x,y,z)=>{const m=mvp; const cx=m[0]*x+m[4]*y+m[8]*z+m[12], cy=m[1]*x+m[5]*y+m[9]*z+m[13], cw4=m[3]*x+m[7]*y+m[11]*z+m[15];
  if(cw4<=0.05) return null; return [(cx/cw4+1)/2*cw,(1-cy/cw4)/2*ch];};
 const put=(x,y,t)=>{const q=proj(x,y,G.z); if(!q) return;
  if(q[0]<20||q[0]>cw-22||q[1]<48||q[1]>ch-24) return;
  if(hud3Open&&q[0]<hx1&&q[1]<hy1) return;
  rh+=`<span style="left:${q[0].toFixed(0)}px;top:${q[1].toFixed(0)}px">${t}</span>`;};
 for(let x=G.x0;x<=G.x1;x+=5) put(x,G.y0-0.65,`${x-G.x0} m`);
 for(let y=G.y0+5;y<=G.y1;y+=5) put(G.x1+0.75,y,`${y-G.y0} m`);
 $('ruler3').innerHTML=rh;
}

window.addEventListener('resize',()=>{
 if(!legPinned){const want=window.innerWidth>=1180; if(want!==legOpen){legOpen=want; syncLeg();}}
 if(curView==='2d'&&last) setView(last.cx,last.cy,last.k); else render3D();
});
renderPass();
</script></body></html>
"""


if __name__ == "__main__":
    main()
