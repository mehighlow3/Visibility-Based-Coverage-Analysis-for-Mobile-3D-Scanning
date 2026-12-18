"""Build one unified, standalone offline 3-tab HTML deliverable combining the full
interactive scan_check.html workflow with the real-world Before -> After rescan
evaluation (e.g., institutGesamt + 20261214181715):

    python experiments/export_rescan_eval.py [first] [second]

Tabs in the unified HTML:
  1. Where to go      - Full scan_check.html operator UI (pan/zoom/pinch/keyboard map,
                        priority vs. minor touch-ups, ROI / Largest m2 sort, Status &
                        Skip chips, live projected % exclusion math, + Add a place,
                        Save labels JSON, recommendations) with Pass switcher (Initial
                        vs. After rescan).
  2. Surface quality  - Full scan_check.html quality analyzer (interactive 0/1/2/3 gap
                        tolerance slider, per-class count & map switches, presumed wall,
                        presumed floor, unseen wall & obstacle overlays) for both passes.
  3. Rescans          - Clean Before -> After improvement evaluation: 2D Diff map (fixed
                        sky-blue / newly revealed lavender), 2D Floor Plan, 3D WebGL
                        building & furniture patch viewer (Diff / <=5 cm / Spacing modes,
                        ceiling cutaway, gold/silver 3D ribbon walks, 1 m / 5 m floor grid),
                        auto-detected target stop validation & selectivity chart, Spacing
                        CDF curves, per-surface class delta table, and ICP/PatchStore facts.

Writes:
  - out/<first>_rescan/<first>_scan_check.html          (unified 3-tab offline deliverable)
  - out/<first>_rescan/scanq/quality.json               (merged assessment JSON)
  - out/<first>_rescan/scanq/rescan_summary.json        (Before -> After metrics JSON)
  - out/<first>_rescan/scanq/scan_check.html            (lightweight merged single-session check)
"""
import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from experiments.two_sessions import key, register  # noqa: E402
from scanq import assess as A, build, io, quality, report, session  # noqa: E402

FIRST_DEFAULT = "institutGesamt"
SECOND_DEFAULT = "20261214181715"
S_REQ = 0.05
STOP_VISIT_RADIUS_M = 1.5
SAME_PLACE_M = 1.0      # a place this close to an old one after the rescan is the same place


def _walk_len_m(traj):
    p = np.asarray(traj, float)[:, :2]
    if len(p) < 2:
        return 0.0
    d = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    return float(d[d <= 0.8].sum())


def _keep_place_numbers(before, after):
    """Places still on the list after the rescan keep the number they had before it, and new
    ones continue after the highest old number. Renumbering from 1 would put a new #1 and #6
    right below the line "Rescan cleared #1 & #6"."""
    pairs = sorted((float(np.hypot(a["xy"][0] - b["xy"][0], a["xy"][1] - b["xy"][1])), i, b["id"])
                   for i, a in enumerate(after) for b in before)
    number = {}
    for d, i, old in pairs:
        if d <= SAME_PLACE_M and i not in number and old not in number.values():
            number[i] = old
    new = max((b["id"] for b in before), default=0)
    for i, a in enumerate(after):
        if i not in number:
            new += 1
            number[i] = new
        a["id"] = number[i]


def _surface_offset(Q1, Q2):
    """How far apart the two aligned sessions put the same surface: distance between their
    planes, along the normal, on flat patches both saw well. ICP's inlier RMSE does not say
    this: it is a point-to-point distance between clouds thinned to 10 cm."""
    _, i1, i2 = np.intersect1d(key(Q1["ijk"]), key(Q2["ijk"]), assume_unique=True, return_indices=True)
    n1 = Q1["normal"][i1]
    ok = ((np.einsum("ni,ni->n", n1, Q2["normal"][i2]) > 0.97)
          & (np.minimum(Q1["n"][i1], Q2["n"][i2]) >= 30)
          & (np.maximum(Q1["sigma"][i1], Q2["sigma"][i2]) < 0.02))
    d = np.abs(np.einsum("ni,ni->n", n1, Q2["centre"][i2] - Q1["centre"][i1]))[ok]
    if not len(d):
        return dict(n_patches=0, median_cm=None, p90_cm=None)
    return dict(n_patches=int(len(d)), median_cm=round(100 * float(np.median(d)), 1),
                p90_cm=round(100 * float(np.percentile(d, 90)), 1))


def _spacing_code(ach, levels):
    """Map achieved spacing [m] to 0..len(levels): 0=2.5cm, 1=5cm, 2=10cm, 3=20cm, 4=worse."""
    code = np.full(len(ach), len(levels), np.uint8)
    for idx in range(len(levels) - 1, -1, -1):
        code[ach <= levels[idx] + 1e-9] = idx
    return code


def _cdf_levels(ach, area, levels):
    """Cumulative % of area meeting <= each spacing level [2.5, 5, 10, 20 cm]."""
    tot = max(float(area.sum()), 1e-9)
    return [round(100.0 * float(area[ach <= lv + 1e-9].sum()) / tot, 2) for lv in levels]


def _diff_image(Rm, Qm, st_bldg, m_bldg, scale=2):
    """Top-view 2D Before->After Diff image:
    neutral plan + Pass 1 covered (soft teal) + still failing (vermilion) +
    newly revealed & passing (lavender) + FIXED by rescan (sky-blue, all heights)."""
    F = Rm["F"]
    sh = F["reach"].shape
    img = np.full(sh + (3,), 255, np.uint8)
    img[F["unknown"]] = (232, 235, 240)
    img[F["open"]] = (246, 248, 251)
    img[F["nofloor"]] = (228, 239, 243)
    img[F["blocked"]] = (182, 187, 196)
    img[Rm["thing_cols"]] = (226, 218, 206)

    c = Qm["centre"][m_bldg]
    ij = np.floor(c[:, :2] / F["res"]).astype(np.int64) - F["gl"]
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < sh[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < sh[1])
    in_band = report._band(c[:, 2], F)

    layers = (
        (ok & in_band & (st_bldg == 0), (76, 186, 172)),
        (ok & in_band & ((st_bldg == 3) | (st_bldg == 4)), (224, 58, 38)),
        (ok & (st_bldg == 2), (168, 85, 247)),
        (ok & (st_bldg == 1), (14, 165, 233)),
    )
    g = Rm["B"]["store"].g
    n = max(1, int(round(g / F["res"])))
    for mask, rgb in layers:
        if not mask.any():
            continue
        c0 = np.unique(np.floor(c[mask, :2] / g).astype(np.int64), axis=0)
        base = np.round(c0 * g / F["res"]).astype(np.int64) - F["gl"][:2]
        for a in range(n):
            for b in range(n):
                ii, jj = base[:, 0] + a, base[:, 1] + b
                inb = (ii >= 0) & (ii < sh[0]) & (jj >= 0) & (jj < sh[1])
                img[ii[inb], jj[inb]] = rgb

    return report._up(np.ascontiguousarray(img.transpose(1, 0, 2)[::-1]), scale)


def _pack_pass(R, tr1, tr2, spacing_png_b64, pass_idx, walk_m, walk_cum_m, duration_s,
               focus_world, targeted_ids=(), is_diff_img=False):
    """Pack full scan_check.html + rescan data for one session pass."""
    F = R["F"]
    s = R["summary"]
    scale = 2
    H = F["reach"].shape[1] * scale
    W = F["reach"].shape[0] * scale
    x0, y0 = F["gl"] * F["res"]

    def px(xy):
        return ((xy[0] - x0) / F["res"] * scale, H - (xy[1] - y0) / F["res"] * scale)

    def w(xy):
        return [round(float(xy[0]), 2), round(float(xy[1]), 2)]

    path1 = report._traj_svg_path(tr1, px, step=8)
    path2 = report._traj_svg_path(tr2, px, step=4) if tr2 is not None and len(tr2) else ""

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
            w=w(a["xy"]), tw=w(a["target"]),
            gain=a["gain_m2"], gain_pct=a.get("gain_pct", 0.0), roi=a.get("roi"),
            clr=a.get("clearance_m"), walk=a["walk_m"],
            z=a["target_z"], floor=s["floor_z"],
            area=a["area_m2"], uarea=a.get("unique_area_m2", a["area_m2"]),
            new=a["new_m2"], closer=a["closer_m2"], same=a["same_m2"],
            types=sorted([[report.TYPE_TEXT[k], v] for k, v in a["types"].items() if v >= 0.05], key=lambda t: -t[1]),
            pts=cells(a),
        ))

    for i, o in enumerate(F["openings"], 1):
        items.append(dict(
            id=f"O{i}", kind="explore", prio="high",
            x=round(float(px(o["xy"])[0]), 1), y=round(float(px(o["xy"])[1]), 1),
            tx=None, ty=None, w=w(o["xy"]), tw=None,
            gain=None, gain_pct=0.0, roi=None, clr=None,
            walk=o["walk_m"], opening=o["width_m"], beyond=o["beyond_m2"], types=[], pts=[],
        ))

    fx, fy = px(focus_world)

    return dict(
        idx=pass_idx,
        walk_m=round(float(walk_m), 1),
        walk_cum_m=round(float(walk_cum_m), 1),
        duration_s=round(float(duration_s), 1),
        W=int(W), H=int(H),
        fr=dict(x0=float(x0), y0=float(y0), m=float(F["res"]) / scale),
        cpx=round(float(cpx), 2),
        rpx=round(float(s["range_m"] / F["res"] * scale), 1),
        upm=round(float(scale / F["res"]), 2),
        focus_xy=[round(float(fx), 1), round(float(fy), 1)],
        floor_png=report._png(report.floor_image(R, scale=2)),
        base_png=report._png(report.base_image(R)),
        space_png=spacing_png_b64,
        is_diff_img=is_diff_img,
        path1=path1,
        path2=path2,
        items=items,
        targeted_ids=list(targeted_ids),
        s=s,
        qa=report.analysis(R),
    )


def _format_stop_list(ids):
    if not ids:
        return "rescan zone"
    if len(ids) == 1:
        return f"#{ids[0]}"
    if len(ids) == 2:
        return f"#{ids[0]} & #{ids[1]}"
    return ", ".join(f"#{i}" for i in ids[:-1]) + f" & #{ids[-1]}"


def _format_stop_short(ids):
    if not ids or len(ids) > 3:
        return "Zone"
    return "#" + "/".join(str(i) for i in ids)


def main(first=FIRST_DEFAULT, second=SECOND_DEFAULT):
    print(f"=== Exporting unified scan check + rescan evaluation: {first} + {second} ===", flush=True)

    # 1. Load verified registration transform
    tf = HERE / f"two_sessions_T_{second}.npz"
    if tf.exists():
        z = np.load(tf)
        T, fit, rmse, tilt = z["T"], float(z["fit"]), float(z["rmse"]), float(z["tilt"])
        print(f"  Loaded transform {tf.name}: fitness={fit:.3f}, rmse={rmse*100:.1f} cm, tilt={tilt:.2f} deg", flush=True)
    else:
        T, fit, rmse, tilt = register(
            io.SCANS / second / "recalculate_result.pcd",
            io.SCANS / first / "recalculate_result.pcd",
            seeds=5,
        )
        np.savez(tf, T=T, fit=fit, rmse=rmse, tilt=tilt)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
    shift = float(np.linalg.norm(T[:3, 3]))

    # 2. Load Session 1 and assess Before
    B1 = session.load_or_build(first)
    dur1_s = float(B1["traj_t"][-1] - B1["traj_t"][0])
    walk1_m = _walk_len_m(B1["traj"])
    R1 = A.assess(B1, s_req=S_REQ)
    Q1, idx1 = R1["Q"], R1["idx"]
    k1_all = key(Q1["ijk"])
    k1_def = key(Q1["ijk"][idx1])
    area1_def = Q1["area"][idx1]

    # 3. Build Session 2 on Session 1's lattice & merge
    t_traj2, _, _ = io.trajectory(second)
    dur2_s = float(t_traj2[-1] - t_traj2[0])
    n_patches_1 = int(B1["store"].n_rows)
    B2 = build.build(second, T=T, into=(B1["tree"], B1["store"]))
    B1["tree"].updateInnerOccupancy()
    n_patches_2 = int(B2["store"].n_rows)
    Q2 = quality.evaluate(B2["store"])
    offset = _surface_offset(Q1, Q2)
    print(f"  Surfaces of the two sessions: {offset['median_cm']} cm apart (median), 90% within "
          f"{offset['p90_cm']} cm, on {offset['n_patches']:,} flat patches", flush=True)
    B1["store"].merge(B2["store"])
    n_patches_m = int(B1["store"].n_rows)
    walk2_m = _walk_len_m(B2["traj"])

    Bm = dict(
        B1,
        scan=f"{first}+{second}",
        traj=np.vstack([B1["traj"], B2["traj"]]),
        trajs=[B1["traj"], B2["traj"]],
        el_hist=B1["el_hist"] + B2["el_hist"],
    )
    # Keep Session 1's normal walking sensor_h so crouching/tilting in a lower-Z stairwell
    # during a short targeted rescan does not shift raycasting eye height in untouched rooms.
    Rm = A.assess(Bm, s_req=S_REQ, lattice_traj=B1["traj_full"],
                  sensor_h=R1["summary"]["sensor_height_m"])
    _keep_place_numbers(R1["actions"], Rm["actions"])
    Qm = Rm["Q"]
    km_all = key(Qm["ijk"])

    out_root = ROOT / "out" / f"{first}_rescan"
    scanq_dir = out_root / "scanq"
    scanq_dir.mkdir(parents=True, exist_ok=True)
    report.to_json(Rm, scanq_dir / "quality.json")
    report.to_html(Rm, scanq_dir / "scan_check.html", title=f"Scan check: {first} + rescan ({second})")

    # 4. Exact per-patch Before vs After matching (lattice integer keys)
    om = np.argsort(km_all)
    km_s = km_all[om]

    def match_into_m(k_query):
        pos = np.clip(np.searchsorted(km_s, k_query), 0, len(km_s) - 1)
        hit = km_s[pos] == k_query
        return hit, om[pos]

    hit_def, pos_def = match_into_m(k1_def)
    met2_def = np.zeros(len(k1_def), bool)
    met2_def[hit_def] = Qm["achieved"][pos_def[hit_def]] <= S_REQ + 1e-9
    # ... and which of them pass from the rescan's points alone, whatever the alignment
    alone_def = np.isin(k1_def, key(Q2["ijk"][Q2["achieved"] <= S_REQ + 1e-9]))

    def share(mask):
        tot = float(area1_def[mask].sum())
        fix = float(area1_def[mask & met2_def].sum())
        return dict(pct=round(100.0 * fix / max(tot, 1e-9), 1), fixed_m2=round(fix, 2), area_m2=round(tot, 2))

    # Model prediction selectivity along rescan walk
    S1, V1 = R1["S"], R1["V"]
    sh1 = S1["cls"].shape
    ci, cj = np.meshgrid(np.arange(sh1[0]), np.arange(sh1[1]), indexing="ij")
    cxy = np.column_stack([
        S1["origin"][0] + (ci.ravel() + 0.5) * S1["cell"],
        S1["origin"][1] + (cj.ravel() + 0.5) * S1["cell"],
    ])
    p2 = B2["traj"][:, :2]
    tr2_kd = cKDTree(p2)
    on_walk = tr2_kd.query(cxy)[0] <= 1.0
    pred_mask = np.asarray(V1[np.flatnonzero(on_walk)].sum(0)).ravel() > 0
    near_mask = tr2_kd.query(Q1["centre"][idx1, :2])[0] <= 6.0

    sel_pred = share(pred_mask)
    sel_near = share(~pred_mask & near_mask)
    sel_far = share(~pred_mask & ~near_mask)

    # Auto-detect baseline stops visited by the rescan walk (<= STOP_VISIT_RADIUS_M)
    visited = []
    for i, a in enumerate(R1["actions"]):
        dmin = float(tr2_kd.query(a["xy"])[0])
        if dmin <= STOP_VISIT_RADIUS_M:
            visited.append((i, a, dmin))
    prio_visited = [x for x in visited if x[1].get("priority", "high") == "high"]
    chosen = prio_visited if prio_visited else visited

    kind_color_name = {"closer": "Orange", "enter": "Blue", "explore": "Purple"}
    act_rows = []
    target_union = np.zeros(len(k1_def), bool)
    stop_coords_3d = []
    cls_def = R1["cls"][idx1]
    for i, a, dmin in chosen:
        m = R1["covered"] == i
        target_union |= m
        st = share(m)
        by_cls = {}
        for cname, cid in (("wall", 0), ("floor", 1), ("ceiling", 2), ("edge", 4)):
            mc = m & (cls_def == cid)
            if mc.any():
                by_cls[cname] = share(mc)
        act_rows.append(dict(
            id=a["id"],
            kind=a["kind"],
            label=f"{kind_color_name.get(a['kind'], 'Stop')} #{a['id']}",
            xy=[round(float(v), 2) for v in a["xy"]],
            min_dist_m=round(dmin, 2),
            predicted_gain_m2=a["gain_m2"],
            target_area_m2=st["area_m2"],
            fixed_m2=st["fixed_m2"],
            fixed_pct=st["pct"],
            by_class=by_cls,
        ))
        stop_coords_3d.append([
            round(float(a["xy"][0]), 2),
            round(float(a["xy"][1]), 2),
            round(float(R1["summary"]["floor_z"] + R1["summary"]["sensor_height_m"]), 2),
        ])

    target_ids = [r["id"] for r in act_rows]
    target_label = _format_stop_list(target_ids)
    target_short = _format_stop_short(target_ids)
    comb_targeted = share(target_union) if target_union.any() else sel_pred
    comb_alone_m2 = round(float(area1_def[(target_union if target_union.any() else pred_mask) & met2_def & alone_def].sum()), 1)
    pred_targeted_gain = round(sum(r["predicted_gain_m2"] for r in act_rows), 1)
    focus_world = (
        tuple(float(v) for v in np.mean([r["xy"] for r in act_rows], axis=0))
        if act_rows else tuple(float(v) for v in np.median(p2, axis=0))
    )
    end_world = (
        (float(act_rows[0]["xy"][0]), float(act_rows[0]["xy"][1]) - 0.2)
        if act_rows else focus_world
    )

    # Spacing CDF curves (levels: 2.5, 5, 10, 20 cm)
    levels = Q1["levels"]
    m1_bldg = R1["graded"] & ~R1["outside"]
    mm_bldg = Rm["graded"] & ~Rm["outside"]

    t_idx = idx1[target_union] if target_union.any() else idx1[pred_mask]
    t_area = Q1["area"][t_idx]
    t_ach1 = Q1["achieved"][t_idx]
    t_hit, t_pos = match_into_m(key(Q1["ijk"][t_idx]))
    t_ach2 = np.where(t_hit, Qm["achieved"][t_pos], np.inf)

    z1_mask = m1_bldg & (tr2_kd.query(Q1["centre"][:, :2])[0] <= 6.0)
    z2_mask = mm_bldg & (tr2_kd.query(Qm["centre"][:, :2])[0] <= 6.0)

    cdfs = dict(
        levels_cm=[round(100.0 * float(lv), 1) for lv in levels],
        targeted=dict(
            label=f"Targeted {target_label} patches" if target_ids else "Predicted fixable patches",
            before_m2=round(float(t_area.sum()), 1),
            after_m2=round(float(t_area.sum()), 1),
            before=_cdf_levels(t_ach1, t_area, levels),
            after=_cdf_levels(t_ach2, t_area, levels),
        ),
        zone=dict(
            label="Rescan zone (≤6 m of walk)",
            before_m2=round(float(Q1["area"][z1_mask].sum()), 1),
            after_m2=round(float(Qm["area"][z2_mask].sum()), 1),
            before=_cdf_levels(Q1["achieved"][z1_mask], Q1["area"][z1_mask], levels),
            after=_cdf_levels(Qm["achieved"][z2_mask], Qm["area"][z2_mask], levels),
        ),
        full=dict(
            label=f"Full building ({first})",
            before_m2=round(float(Q1["area"][m1_bldg].sum()), 1),
            after_m2=round(float(Qm["area"][mm_bldg].sum()), 1),
            before=_cdf_levels(Q1["achieved"][m1_bldg], Q1["area"][m1_bldg], levels),
            after=_cdf_levels(Qm["achieved"][mm_bldg], Qm["area"][mm_bldg], levels),
        ),
    )

    # 5. Classify every interior building patch in Rm into exact Before->After status codes:
    #   0 = Pass 1 covered (<= 5 cm in R1)
    #   1 = Failed in Pass 1 -> FIXED by Rescan (<= 5 cm in Rm)
    #   2 = Newly revealed by Rescan & covered (<= 5 cm in Rm)
    #   3 = Failed in Pass 1 -> Still failing (> 5 cm in Rm)
    #   4 = Newly revealed by Rescan & still failing (> 5 cm in Rm)
    o1 = np.argsort(k1_all)
    k1_s = k1_all[o1]
    km_bldg = km_all[mm_bldg]
    pos1 = np.clip(np.searchsorted(k1_s, km_bldg), 0, len(k1_s) - 1)
    in1_any = k1_s[pos1] == km_bldg
    idx1_matched = o1[pos1]
    in1_bldg = in1_any & m1_bldg[idx1_matched]

    met1 = np.zeros(len(km_bldg), bool)
    met1[in1_bldg] = Q1["achieved"][idx1_matched[in1_bldg]] <= S_REQ + 1e-9
    metm = Qm["achieved"][mm_bldg] <= S_REQ + 1e-9

    st_bldg = np.where(
        in1_bldg & met1, 0,
        np.where(
            in1_bldg & ~met1 & metm, 1,
            np.where(
                ~in1_bldg & metm, 2,
                np.where(in1_bldg & ~metm, 3, 4),
            ),
        ),
    ).astype(np.uint8)

    sp1_bldg = np.full(len(km_bldg), 255, np.uint8)
    sp1_bldg[in1_bldg] = _spacing_code(Q1["achieved"][idx1_matched[in1_bldg]], levels)
    sp2_bldg = _spacing_code(Qm["achieved"][mm_bldg], levels)
    cls_bldg = Rm["cls"][mm_bldg].astype(np.uint8)
    area_bldg = Qm["area"][mm_bldg]

    diff_breakdown = dict(
        pass1_met_m2=round(float(area_bldg[st_bldg == 0].sum()), 1),
        fixed_by_rescan_m2=round(float(area_bldg[st_bldg == 1].sum()), 1),
        new_met_m2=round(float(area_bldg[st_bldg == 2].sum()), 1),
        still_fail_old_m2=round(float(area_bldg[st_bldg == 3].sum()), 1),
        new_fail_m2=round(float(area_bldg[st_bldg == 4].sum()), 1),
    )
    print("  Diff breakdown (m2):", diff_breakdown, flush=True)

    # 6. Pack compact zlib-compressed 3D building + furniture patch cloud for offline WebGL
    m_things = Rm["indom"] & ~Rm["outside"] & ~Rm["graded"]
    pts_b = Qm["centre"][mm_bldg]
    pts_t = Qm["centre"][m_things]
    pts_all = np.vstack([pts_b, pts_t]) if len(pts_t) else pts_b
    origin_3d = pts_all.min(0)
    scale_3d = 0.002
    q_b = np.clip(np.round((pts_b - origin_3d) / scale_3d), 0, 65535).astype("<u2")
    q_t = np.clip(np.round((pts_t - origin_3d) / scale_3d), 0, 65535).astype("<u2") if len(pts_t) else np.zeros((0, 3), "<u2")

    raw3d = (
        np.ascontiguousarray(q_b).tobytes()
        + np.ascontiguousarray(st_bldg).tobytes()
        + np.ascontiguousarray(cls_bldg).tobytes()
        + np.ascontiguousarray(sp1_bldg).tobytes()
        + np.ascontiguousarray(sp2_bldg).tobytes()
        + np.ascontiguousarray(q_t).tobytes()
    )
    z3d = zlib.compress(raw3d, 9)
    print(f"  3D payload: {len(pts_b):,} building + {len(pts_t):,} furniture patches -> {len(z3d)/1024:.0f} KB compressed", flush=True)

    floor_mask = cls_bldg == 1
    fp = pts_b[floor_mask] if floor_mask.any() else pts_b
    grid_bounds = dict(
        x0=int(np.floor(fp[:, 0].min())), x1=int(np.ceil(fp[:, 0].max())),
        y0=int(np.floor(fp[:, 1].min())), y1=int(np.ceil(fp[:, 1].max())),
        z=round(float(Rm["summary"]["floor_z"] + 0.03), 3),
    )

    # 7. Build 2D spacing (Before) and 2D Diff (After) images
    space_before_b64 = report._png(report.quality_image(R1, scale=2))
    diff_after_b64 = report._png(_diff_image(Rm, Qm, st_bldg, mm_bldg, scale=2))

    # 8. Pack passes with complete scan_check.html functionality for BOTH passes
    passes = [
        _pack_pass(R1, B1["traj"], None, space_before_b64, 0, walk1_m, walk1_m, dur1_s,
                   focus_world, targeted_ids=target_ids, is_diff_img=False),
        _pack_pass(Rm, B1["traj"], B2["traj"], diff_after_b64, 1, walk2_m, walk1_m + walk2_m, dur2_s,
                   focus_world, targeted_ids=(), is_diff_img=True),
    ]

    # Per-class comparison table rows
    cls_rows = []
    for k_cls, label in (("wall", "Walls"), ("floor", "Floor"), ("ceiling", "Ceiling"), ("edge", "Edges & corners")):
        b_c = R1["summary"]["by_class"][k_cls]
        a_c = Rm["summary"]["by_class"][k_cls]
        b_met = round(b_c["m2"] * b_c["met_pct"] / 100.0, 1)
        a_met = round(a_c["m2"] * a_c["met_pct"] / 100.0, 1)
        cls_rows.append(dict(
            key=k_cls, name=label,
            b_m2=b_c["m2"], b_pct=b_c["met_pct"], b_met=b_met,
            a_m2=a_c["m2"], a_pct=a_c["met_pct"], a_met=a_met,
            d_met=round(a_met - b_met, 1), d_pct=round(a_c["met_pct"] - b_c["met_pct"], 1),
        ))

    targeted_doc = dict(
        stop_ids=target_ids,
        label=target_label,
        short=target_short,
        combined=comb_targeted,
        rescan_alone_m2=comb_alone_m2,
        predicted_gain_m2=pred_targeted_gain,
        achieved_vs_predicted_pct=round(100.0 * comb_targeted["fixed_m2"] / max(pred_targeted_gain, 1e-9), 1) if pred_targeted_gain > 0 else 0.0,
        actions=act_rows,
    )

    summary_doc = dict(
        first=first, second=second,
        registration=dict(
            fitness=round(fit, 3), rmse_cm=round(rmse * 100, 1), tilt_deg=round(tilt, 2),
            rotation_deg=round(ang, 1), shift_m=round(shift, 2), dz_m=round(float(T[2, 3]), 2),
            surface_offset=offset,
        ),
        walk=dict(
            pass1_m=round(walk1_m, 1), pass1_s=round(dur1_s, 1),
            rescan_m=round(walk2_m, 1), rescan_s=round(dur2_s, 1),
            total_m=round(walk1_m + walk2_m, 1),
        ),
        store=dict(patches_first=n_patches_1, patches_second=n_patches_2, patches_merged=n_patches_m),
        before=R1["summary"],
        after=Rm["summary"],
        diff_breakdown=diff_breakdown,
        targeted=targeted_doc,
        targeted_1_6=targeted_doc,
        selectivity=dict(predicted=sel_pred, not_predicted_6m=sel_near, elsewhere=sel_far),
        cdfs=cdfs,
        by_class_compare=cls_rows,
    )
    (scanq_dir / "rescan_summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    # 9. Pack unified HTML payload
    payload = dict(
        first=first, second=second,
        passes=passes,
        col=dict({k: "rgb(%d,%d,%d)" % v for k, v in report.KIND_RGB.items()}, added="rgb(71,85,105)"),
        text=dict(report.KIND_TEXT, added="Added by you: the list missed this"),
        leg=report.plan_legend(),
        metcol=report._css(report.MET_RGB),
        walkcol=report.WALK_CSS,
        tgcol=report.TARGET_CSS,
        hidcol=dict(
            things=list(report.THING_RGB),
            under=[120, 100, 75],
            behind=list(report.PRESUMED_RGB),
            unseen=list(report.UNOBS_RGB),
            open=[13, 148, 136],
        ),
        lcol=["rgb(%d,%d,%d)" % c for c in report.LEVEL_RGB],
        llab=["2.5 cm", "5 cm", "10 cm", "20 cm", ">20 cm"],
        reg=summary_doc["registration"],
        store=summary_doc["store"],
        diff=diff_breakdown,
        targeted=targeted_doc,
        sel=summary_doc["selectivity"],
        cdfs=cdfs,
        cls_rows=cls_rows,
        v3d=dict(
            b64=base64.b64encode(z3d).decode(),
            nb=int(len(pts_b)),
            nt=int(len(pts_t)),
            o=[round(float(v), 4) for v in origin_3d],
            sc=scale_3d,
            grid=grid_bounds,
            tr1=np.round(B1["traj"][::5].reshape(-1), 3).tolist(),
            tr2=np.round(B2["traj"][::3].reshape(-1), 3).tolist(),
            stops=stop_coords_3d,
            center=[round(float(v), 2) for v in pts_b.mean(0)],
            corridor=[round(float(focus_world[0]), 2), round(float(focus_world[1]), 2),
                      round(float(Rm["summary"]["floor_z"] + 1.2), 2)],
            end_focus=[round(float(end_world[0]), 2), round(float(end_world[1]), 2),
                       round(float(Rm["summary"]["floor_z"] + 1.3), 2)],
        ),
    )

    out_html = out_root / f"{first}_scan_check.html"
    title = f"Scan check: {first} (+ Rescan)"
    html = _TEMPLATE.replace("__TITLE__", title).replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    out_html.write_text(html, encoding="utf-8")

    # Remove old superseded filename if present so only one clear deliverable sits in out/<first>_rescan/
    legacy_html = out_root / f"{first}_rescan_eval.html"
    if legacy_html.exists():
        legacy_html.unlink()

    print(f"  Before: {R1['summary']['met_pct']}% of {R1['summary']['surface_m2']} m2 | prio={R1['summary']['priority_actions']}", flush=True)
    print(f"  After:  {Rm['summary']['met_pct']}% of {Rm['summary']['surface_m2']} m2 | prio={Rm['summary']['priority_actions']}", flush=True)
    for r in act_rows:
        print(f"  {r['label']}: {r['fixed_m2']} / {r['target_area_m2']} m2 ({r['fixed_pct']}%, pred {r['predicted_gain_m2']} m2, dist {r['min_dist_m']} m)", flush=True)
    print(f"  Wrote unified 3-tab deliverable: {out_html} ({out_html.stat().st_size / 1024:.0f} KB)", flush=True)
    print(f"  Updated standalone merged check: {scanq_dir / 'scan_check.html'}", flush=True)


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f9;--card:#fff;--ink:#16181d;--mute:#5b6578;--line:#e2e6ee;--acc:#1d4ed8;--acc-bg:#2563eb;--p1:#e67310;--p2:#0284c7;--ok:#0d9488;--bad:#e03422}
@media (prefers-color-scheme:dark){:root{--bg:#0e1117;--card:#161b24;--ink:#eef2f7;--mute:#9fb0c7;--line:#273041;--acc:#60a5fa;--acc-bg:#2563eb;--p1:#fb923c;--p2:#38bdf8;--ok:#2dd4bf;--bad:#f87171}}
*{box-sizing:border-box;min-width:0}
html,body{margin:0;max-width:100vw;overflow-x:clip;background:var(--bg);color:var(--ink);font:14.5px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
.panel{scrollbar-width:thin;scrollbar-color:var(--line) transparent}

/* Header: title + main 3 tabs + session pass switcher */
header{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px 14px;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--card)}
header .ttl{flex:1 1 280px}
.ttlrow{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
h1{font-size:16.5px;margin:0;letter-spacing:-.01em}
.sub{color:var(--mute);font-size:12px;margin-top:2px}
.hdr-r{display:flex;flex-wrap:wrap;align-items:center;gap:8px 10px}
.tabs{display:inline-flex;gap:5px;flex-wrap:nowrap}
.tabs button{min-height:36px;padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);font:500 13.5px/1.2 inherit;cursor:pointer;white-space:nowrap;display:inline-flex;align-items:center;gap:6px;transition:border-color .15s,background .15s}
.tabs button:hover{border-color:color-mix(in srgb,var(--acc) 55%,var(--line))}
.tabs button.on{border-color:var(--acc);background:color-mix(in srgb,var(--acc) 13%,var(--card));color:var(--acc);font-weight:600}
.tbadge{font-size:10.5px;font-weight:700;padding:1.5px 5.5px;border-radius:99px;background:color-mix(in srgb,var(--ok) 18%,var(--card));color:var(--ok);letter-spacing:-.01em}
.tabs button.on .tbadge{background:var(--ok);color:#fff}
.passbar{display:inline-flex;gap:3px;padding:3px;border-radius:9px;border:1px solid var(--line);background:var(--bg)}
.passbar button{min-height:30px;padding:4px 9px;border-radius:6px;border:1px solid transparent;background:none;color:var(--mute);font:500 12px/1.2 inherit;cursor:pointer;display:inline-flex;align-items:center;gap:5px;white-space:nowrap;transition:background .15s,color .15s,border-color .15s}
.passbar button:hover{color:var(--ink)}
.passbar button .dot{width:7px;height:7px;border-radius:50%;display:inline-block}
.passbar button.on{border-color:color-mix(in srgb,var(--pc,var(--acc)) 55%,var(--line));background:var(--card);color:var(--ink);font-weight:700;box-shadow:0 1px 3px rgba(15,23,42,.08)}

/* Main split layout */
.main{display:grid;grid-template-columns:1fr}
.viewpane{position:relative;container-type:inline-size;height:52vh;min-height:280px;background:#f8fafc;border-bottom:1px solid var(--line);overflow:hidden}
#v2d,#v3d{position:absolute;inset:0;width:100%;height:100%}
#v2d{touch-action:none;cursor:grab;outline:none;user-select:none;-webkit-user-select:none}
#v2d:focus-visible{box-shadow:inset 0 0 0 2px var(--acc)}
#v2d.drag{cursor:grabbing}
#v2d.adding{cursor:crosshair}
#svg{position:absolute;inset:0;width:100%;height:100%;display:block}
#gl{position:absolute;inset:0;width:100%;height:100%;display:block;cursor:grab;background:#0f1218}
#gl.drag{cursor:grabbing}

/* Floating view switcher (visible on Rescans tab) */
.viewsw{position:absolute;top:10px;left:50%;transform:translateX(-50%);z-index:10;display:none;background:rgba(255,255,255,.94);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border:1px solid #cbd5e1;border-radius:9px;padding:3px;box-shadow:0 2px 10px rgba(15,23,42,.15);transition:background .15s,border-color .15s}
.viewsw.show{display:inline-flex}
.viewsw button{border:0;background:none;color:#334155;padding:5px 11px;border-radius:6px;font:600 12px/1.2 system-ui,sans-serif;cursor:pointer;white-space:nowrap}
.viewsw button:hover{color:#0f172a}
.viewsw button.on{background:#2563eb;color:#fff}
.viewsw.dark{background:rgba(18,22,30,.92);border-color:#2d3546;box-shadow:0 4px 16px rgba(0,0,0,.4)}
.viewsw.dark button{color:#cbd5e1}.viewsw.dark button:hover{color:#fff}
.viewsw.dark button.on{background:#2563eb;color:#fff}

/* 2D map controls, legend, scale bar, hints */
.ctl{position:absolute;right:10px;top:10px;display:flex;flex-direction:column;gap:6px;z-index:8}
.ctl button{width:38px;height:38px;border-radius:9px;border:1px solid #cbd5e1;background:rgba(255,255,255,.94);color:#161c2a;font:600 17px/1 system-ui,sans-serif;box-shadow:0 2px 6px rgba(15,23,42,.14);cursor:pointer;padding:0}
.ctl button:hover{background:#f1f5f9}
.ctl button.txt{font-size:11px;font-weight:700;letter-spacing:-.02em;color:#0284c7;border-color:#7dd3fc}
.mapleg{position:absolute;left:10px;top:10px;z-index:8;max-width:284px;background:rgba(255,255,255,.94);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border:1px solid #cbd5e1;border-radius:10px;box-shadow:0 3px 12px rgba(15,23,42,.13);color:#161c2a;font-size:10.8px;line-height:1.25;overflow:hidden}
.mapleg .mlhd{display:flex;align-items:center;justify-content:space-between;gap:8px;width:100%;border:0;background:none;color:#161c2a;font:700 10.5px/1 system-ui,sans-serif;text-transform:uppercase;letter-spacing:.05em;padding:7px 10px;cursor:pointer}
.mapleg .mlhd:hover{background:rgba(15,23,42,.04)}
.mapleg .mlbody{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 9px;padding:6px 10px 8px;border-top:1px solid rgba(15,23,42,.08)}
.mapleg.single .mlbody{grid-template-columns:1fr}
.mapleg.col .mlbody{display:none}
.mapleg .mlsep{grid-column:1/-1;height:1px;background:rgba(15,23,42,.09);margin:2px 0}
.mapleg span{display:flex;align-items:center;gap:5px;white-space:nowrap}
.mapleg i{flex:none;display:inline-block;width:10px;height:10px;border-radius:2px;border:1px solid rgba(15,23,42,.22)}
.mapleg .dot{border-radius:50%;border-color:rgba(15,23,42,.2)}.mapleg .sq{border-radius:3px;border-color:rgba(15,23,42,.2)}
.mapleg .hx{border:0;width:11px;height:11px;clip-path:polygon(50% 0%,95% 25%,95% 75%,50% 100%,5% 75%,5% 25%)}
.mapleg .ln{height:4px;width:14px;border-radius:2px;border:0;box-shadow:0 0 0 1.4px #fff,0 0 0 2.2px rgba(15,23,42,.2)}
.mapleg .ln2{height:4px;width:14px;border-radius:2px;border:0;background:#facc15;box-shadow:0 0 0 1.6px #0f172a}
.mapleg .tg{border-color:#713f12}.mapleg .rg{background:none!important;border:1.8px dashed #e67310;border-radius:50%}
.mapleg.qmode{max-width:268px}
.scale{position:absolute;left:10px;bottom:10px;font:600 12px/1.2 system-ui,sans-serif;color:#161c2a;background:rgba(255,255,255,.94);padding:4px 9px 5px;border-radius:6px;border:1px solid #cbd5e1;box-shadow:0 1px 4px rgba(15,23,42,.1);pointer-events:none;z-index:6}
.scale i{display:block;height:6px;border:2px solid #161c2a;border-top:0;margin-top:2px}
.hint{position:absolute;right:10px;bottom:10px;font-size:11px;color:#475569;background:rgba(255,255,255,.92);border:1px solid #e2e8f0;padding:3px 8px;border-radius:5px;pointer-events:none;z-index:6}
.hint .tch{display:none}
@media (pointer:coarse),(max-width:959px){.hint .dsk{display:none}.hint .tch{display:inline}}

/* 3D HUD & floor metre labels */
#ruler3{position:absolute;inset:0;pointer-events:none;z-index:7;overflow:hidden}
#ruler3 span{position:absolute;transform:translate(-50%,-50%);font:600 11px/1 system-ui,sans-serif;color:#e2e8f0;background:rgba(15,18,24,.82);border:1px solid rgba(148,163,184,.35);padding:2.5px 5px;border-radius:4px;white-space:nowrap;box-shadow:0 1px 4px rgba(0,0,0,.35)}
.hud3{position:absolute;left:10px;top:10px;z-index:8;width:234px;background:rgba(18,22,30,.92);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border:1px solid #2d3546;border-radius:10px;color:#eceff4;font-size:11px;overflow:hidden;box-shadow:0 4px 18px rgba(0,0,0,.4)}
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
.hud3 .camrow{display:grid;grid-template-columns:repeat(2,1fr);gap:4px}
.hud3 label{display:flex;align-items:center;gap:6px;margin:2.5px 0;cursor:pointer;color:#e2e8f0}
.hud3 input{accent-color:#3b82f6;margin:0}
.leg3{margin-top:6px;padding-top:6px;border-top:1px solid #293040;display:grid;gap:3px;font-size:10.8px;color:#dbe2ee}
.leg3 div{display:flex;align-items:center;gap:6px}.leg3 i{width:9px;height:9px;border-radius:2px;flex:none}
@container (max-width:860px){.viewsw.show~div .mapleg,.viewsw.show~div .ctl,.viewsw.show~div .hud3{top:54px}
 .viewsw.show~div .mapleg,.viewsw.show~div .hud3{max-height:calc(100% - 64px);overflow-y:auto}}
.leg3 .gridic{width:11px;height:11px;border:1px solid #94a3b8;border-radius:1.5px;background:linear-gradient(90deg,transparent 45%,rgba(148,163,184,.7) 45%,rgba(148,163,184,.7) 55%,transparent 55%),linear-gradient(0deg,transparent 45%,rgba(148,163,184,.7) 45%,rgba(148,163,184,.7) 55%,transparent 55%)}

/* Right panel: shared + Tab 0 (Where to go) + Tab 1 (Surface quality) + Tab 2 (Rescans) */
.panel{padding:4px 0 0}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:8px 16px 6px}
.tiles2{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 10px}
.tile b{display:block;font-size:19px;font-variant-numeric:tabular-nums}.tile span{font-size:11.5px;color:var(--mute)}
.bar{display:flex;height:8px;border-radius:4px;overflow:hidden;margin:2px 16px 0;background:var(--line)}
.bkd{margin:4px 16px 2px;font-size:12px;color:var(--mute)}
.bkd summary{cursor:pointer;list-style:none;display:flex;align-items:center;justify-content:space-between;padding:2px 0;color:var(--mute);font-weight:500}
.bkd summary::-webkit-details-marker{display:none}
.bkd summary b{color:var(--acc);font-weight:600;font-size:11.5px}
.legend{display:flex;flex-wrap:wrap;gap:3px 10px;padding:4px 0 2px;font-size:11.5px;color:var(--mute)}
.legend i,.lgd i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px;border:1px solid rgba(128,128,128,.25)}
.ctrlrow{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;padding:6px 16px 0}
.recs{margin:6px 16px 12px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px;font-size:13px}
.recs summary{cursor:pointer;font-weight:600;color:var(--ink);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.recs ul{margin:6px 0 2px;padding-left:18px;color:var(--mute)}.recs li{margin:4px 0}
.act.minor{opacity:.78;border-style:dashed}
h2{font-size:12.5px;margin:10px 16px 6px;color:var(--mute);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.list{padding:0 16px 12px;display:grid;gap:8px}
.act{display:grid;grid-template-columns:36px 1fr auto;gap:8px 10px;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:9px 10px;cursor:pointer}
.act:hover{border-color:color-mix(in srgb,var(--acc) 45%,var(--line))}
.act.sel{border-color:var(--acc);box-shadow:0 0 0 2px color-mix(in srgb,var(--acc) 30%,transparent)}
.num{width:34px;height:34px;border-radius:17px;color:#fff;display:grid;place-items:center;font-weight:700;font-size:13px}
.num.sq{border-radius:8px}.num.hx{border-radius:0;clip-path:polygon(50% 0%,95% 25%,95% 75%,50% 100%,5% 75%,5% 25%)}
.whatrow{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 6px}
.what{font-weight:600}.walkb{font-size:12.5px;color:var(--mute);font-weight:500;white-space:nowrap}
.starbadge{font-size:11px;font-weight:600;color:var(--ok);background:color-mix(in srgb,var(--ok) 14%,var(--card));border:1px solid color-mix(in srgb,var(--ok) 35%,var(--line));padding:1px 6px;border-radius:99px;white-space:nowrap}
.act small{color:var(--mute);display:block}.gain{font-variant-numeric:tabular-nums;font-weight:600;white-space:nowrap;text-align:right}
.gain small{font-weight:400;text-align:right}
.meta{display:flex;flex-wrap:wrap;gap:2px 6px;font-size:12px;color:var(--mute);margin-top:2px}.meta .q{opacity:.9}
.why{grid-column:1/-1;font-size:13px;color:var(--mute);border-top:1px solid var(--line);padding-top:8px}.why b{color:var(--ink)}
.done{opacity:.55}.done .what{text-decoration:line-through}
.chips{grid-column:1/-1;display:grid;gap:7px;padding-top:4px}
.chipgrp{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
.clbl{font-size:10.5px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;color:var(--mute);min-width:44px}
.chips button{min-height:36px;padding:6px 11px;border-radius:18px;border:1px solid var(--line);background:var(--bg);color:var(--ink);font:inherit;font-size:12.5px;cursor:pointer}
.chips button.on,.tools button.on{background:var(--acc-bg);border-color:var(--acc-bg);color:#fff}
.chips button.ok{border-color:color-mix(in srgb,#009473 55%,var(--line));color:#008265;font-weight:600}
@media (prefers-color-scheme:dark){.chips button.ok{color:#34d399;border-color:color-mix(in srgb,#34d399 45%,var(--line))}}
.chips button.ok.on{background:#008265;border-color:#008265;color:#fff}
.act small.tag{color:var(--acc);font-weight:600}
.toolfoot{position:sticky;bottom:0;z-index:12;background:var(--bg);border-top:1px solid var(--line);padding:8px 16px 10px}
.tools{display:flex;gap:8px}.tools button{flex:1;min-height:40px;padding:8px 10px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);font:inherit;font-size:13px;font-weight:500;cursor:pointer}
.tools button.haslbl{border-color:var(--acc);color:var(--acc);font-weight:600}
.pillbtn{min-height:36px;padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--acc);font:inherit;font-size:12.5px;font-weight:600;cursor:pointer}
.pillbtn:hover{border-color:var(--acc)}
.note{padding:4px 0 0;color:var(--mute);font-size:11.5px}
.note:empty{display:none}
.foot{padding:0 16px 16px;color:var(--mute);font-size:12px}
.resban{margin:6px 16px 2px;background:color-mix(in srgb,#0d9488 12%,var(--card));border:1px solid color-mix(in srgb,#0d9488 42%,var(--line));border-radius:10px;padding:8px 11px;font-size:12.2px;display:flex;align-items:center;justify-content:space-between;gap:10px;line-height:1.35}
.resban b{color:var(--ok);display:block;font-size:12.5px}
.resban button{flex:none;border:1px solid color-mix(in srgb,#0d9488 55%,var(--line));background:var(--card);color:var(--ok);border-radius:7px;padding:5px 10px;font:600 12px/1.2 inherit;cursor:pointer;white-space:nowrap}
.resban button:hover{background:var(--ok);color:#fff;border-color:var(--ok)}

/* Tab 1: Surface quality */
.box{margin:10px 16px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.box h3{margin:0 0 6px;font-size:11.5px;color:var(--mute);font-weight:600;text-transform:uppercase;letter-spacing:.04em;display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap}
.big{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}.big b{font-size:30px;font-variant-numeric:tabular-nums}
.mut{color:var(--mute);font-size:13px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;vertical-align:middle}
.seg button{min-height:36px;border:0;border-right:1px solid var(--line);background:var(--card);color:var(--ink);padding:6px 13px;font:500 13px/1.2 inherit;cursor:pointer}
.seg button:last-child{border-right:0}.seg button.on{background:var(--acc-bg);color:#fff;font-weight:600}
.tolrow{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:10px;font-size:13px}
.tolx{display:flex;gap:10px;align-items:center;margin-top:8px}
.cells{display:grid;grid-template-columns:repeat(4,9px);gap:2px;flex:none}
.cells i{width:9px;height:9px;border-radius:2px;background:var(--mute)}.cells i.e{background:none;box-shadow:inset 0 0 0 1.5px var(--acc)}
.cr{display:grid;grid-template-columns:38px 1fr 56px 50px 42px;gap:3px 8px;align-items:center;padding:7px 0 6px;border-top:1px solid var(--line)}
.cr.hd{border-top:0;font-size:11px;color:var(--mute);padding:0 0 3px}.cr.hd span:last-child{text-align:center}
.cr .n{font-size:14px}.cr .v{text-align:right;font-variant-numeric:tabular-nums;font-size:13px}
.cr .lv{grid-column:2/5;display:flex;height:7px;border-radius:4px;overflow:hidden;background:var(--line)}
.cr.off .n,.cr.off .v{color:var(--mute)}.cr.off .lv{opacity:.45}.cr.zero{opacity:.48}
.cr.tot{border-top:2px solid var(--line)}.cr.tot .n,.cr.tot .v{font-weight:700}
.grp{font-size:11px;color:var(--mute);padding:8px 0 3px;text-transform:uppercase;letter-spacing:.04em;border-top:1px solid var(--line)}
.sw{position:relative;display:inline-block;width:34px;height:20px;flex:none;justify-self:center}
.sw input{opacity:0;width:0;height:0;position:absolute}
.sw span{position:absolute;inset:0;background:#6b7688;border-radius:10px;transition:.15s;cursor:pointer}
.sw span:before{content:"";position:absolute;width:16px;height:16px;left:2px;top:2px;background:#fff;border-radius:50%;transition:.15s;box-shadow:0 1px 2px rgba(0,0,0,.3)}
.sw input:checked+span{background:var(--acc-bg)}.sw input:checked+span:before{transform:translateX(14px)}
.sw input:focus-visible+span{outline:2px solid var(--acc);outline-offset:2px}
.hr{display:grid;grid-template-columns:12px 1fr auto 38px;gap:8px;align-items:center;padding:7px 0;border-top:1px solid var(--line);font-size:13.5px}
.hr:first-of-type{border-top:0}.hr i{width:12px;height:12px;border-radius:3px;display:block}.hr .v{font-variant-numeric:tabular-nums;font-size:13px;color:var(--mute)}
.linkbtn{border:0;background:none;color:var(--acc);font:inherit;cursor:pointer;padding:0;text-decoration:underline}
#pQ details{margin:10px 16px 20px;font-size:13px;color:var(--mute)}
#pQ details summary{cursor:pointer;color:var(--ink);font-weight:600}
#pQ details p{margin:6px 0}
#qnote{margin:0 16px}

/* Tab 2: Rescans evaluation panel */
#pR{padding:10px 16px 20px;display:grid;gap:10px;align-content:start}
#pR .box{margin:0}
.pills{display:inline-flex;gap:3px;background:var(--bg);border:1px solid var(--line);border-radius:7px;padding:2px}
.pills button{border:0;background:none;color:var(--mute);font:600 10.5px/1.2 system-ui,sans-serif;padding:3px 7px;border-radius:5px;cursor:pointer}
.pills button.on{background:var(--acc-bg);color:#fff}
#cdf,#valsvg{width:100%;height:auto;display:block}
.cdfleg{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:11.5px;color:var(--mute);margin-top:4px}
.cdfleg span{display:flex;align-items:center;gap:5px}.cdfleg i{width:14px;height:3px;border-radius:2px;display:inline-block}
.gtbl{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
.gtbl th{text-align:right;font-size:10px;text-transform:uppercase;letter-spacing:.03em;color:var(--mute);font-weight:600;padding:0 4px 5px;border-bottom:1px solid var(--line)}
.gtbl th:first-child,.gtbl td:first-child{text-align:left;padding-left:0}
.gtbl td{text-align:right;padding:5px 4px;border-bottom:1px solid var(--line)}
.gtbl tr:last-child td{border-bottom:0}
.gtbl .hi{font-weight:700;color:var(--ink)}
.gtbl .pos{color:var(--ok);font-weight:700}
.gtbl .mut td{color:var(--mute);font-size:11.5px}
.facts{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:8px;padding-top:8px;border-top:1px solid var(--line);font-size:11.5px;color:var(--mute)}
.facts b{color:var(--ink);display:block;font-size:12px}
.closedbox{margin-top:8px;padding:7px 9px;border-radius:8px;background:color-mix(in srgb,#f59e0b 11%,var(--bg));border:1px solid color-mix(in srgb,#f59e0b 35%,var(--line));font-size:11.5px;color:var(--mute);line-height:1.4}
.closedbox b{color:var(--ink)}
.gtnote{margin-top:6px;font-size:11px;color:var(--mute);line-height:1.35}
.doneban{background:color-mix(in srgb,#0d9488 12%,var(--card));border:1px solid color-mix(in srgb,#0d9488 42%,var(--line));border-radius:10px;padding:9px 11px;font-size:12.2px;line-height:1.4}
.doneban b{color:var(--ok);display:block;margin-bottom:2px}
.qacts{display:flex;flex-wrap:wrap;gap:6px;margin-top:7px}
.qacts button{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:7px;padding:4px 9px;font:600 11.5px/1.2 inherit;cursor:pointer}
.qacts button:hover{border-color:var(--acc);color:var(--acc)}

@media (max-width:959px){
 .viewpane{position:sticky;top:0;z-index:20;height:44vh;min-height:240px}
 .mapleg{max-width:calc(100% - 68px)}
 .act{scroll-margin-top:46vh}
}
@media (min-width:960px){
 body{height:100vh;display:flex;flex-direction:column;overflow:hidden}
 .main{flex:1;min-height:0;grid-template-columns:minmax(0,1fr) 468px;grid-template-rows:minmax(0,1fr)}
 .viewpane{height:auto;min-height:0;border-bottom:0;border-right:1px solid var(--line)}
 .panel{overflow-y:auto;padding:0}
}
</style></head><body>
<header>
<div class="ttl">
<div class="ttlrow"><h1 id="hdrttl">__TITLE__</h1></div>
<div class="sub" id="sub"></div>
</div>
<div class="hdr-r">
<div class="tabs" id="tabs">
<button id="t0" class="on">Where to go</button>
<button id="t1">Surface quality</button>
<button id="t2">Rescans <span class="tbadge" id="rbadge"></span></button>
</div>
<div class="passbar" id="passbar" title="Switch between Initial scan and After rescan across all tabs"></div>
</div>
</header>

<div class="main">
<div class="viewpane">
<div class="viewsw" id="viewsw">
<button data-v="diff" class="on">2D Diff</button>
<button data-v="plan">2D Floor Plan</button>
<button data-v="3d">3D Building (WebGL)</button>
</div>
<div id="v2d" tabindex="0" aria-label="Map. Drag to move, scroll or plus and minus to zoom, arrow keys to move, 0 for the whole map.">
<svg id="svg" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid meet">
<image id="img0"/>
<g id="qg" style="display:none"><image id="imgb"/><image id="imgq"/></g>
<path id="walk1c" fill="none" stroke="#fff" stroke-width="6.4" opacity=".95" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
<path id="walk1" fill="none" stroke="#111827" stroke-width="3.2" opacity=".96" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
<path id="walk2c" fill="none" stroke="#0f172a" stroke-width="7.2" opacity=".95" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
<path id="walk2" fill="none" stroke="#facc15" stroke-width="3.4" opacity="1" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
<g id="hl" style="pointer-events:none"></g><g id="leaders" style="pointer-events:none"></g><g id="marks"></g>
</svg>
<div class="mapleg" id="mapleg"><button type="button" class="mlhd" id="mltog" aria-expanded="true"><span>Legend</span><span id="mlarr">▾</span></button><div class="mlbody" id="mlbody"></div></div>
<div class="ctl">
<button id="zi" title="Zoom in (+)" aria-label="Zoom in">+</button>
<button id="zo" title="Zoom out (−)" aria-label="Zoom out">−</button>
<button id="zf" title="Whole map (0)" aria-label="Whole map">⤢</button>
<button id="zres" class="txt" title="Zoom to rescanned area"></button>
</div>
<div class="scale" id="scale"></div>
<div class="hint"><span class="dsk">drag to move · scroll to zoom · arrows, + − 0</span><span class="tch">drag to pan · pinch to zoom</span></div>
</div>

<div id="v3d" style="display:none">
<canvas id="gl"></canvas><div id="ruler3"></div>
<div class="hud3" id="hud3">
<button type="button" class="h3hd" id="h3tog"><span>3D Controls</span><span id="h3arr">▾</span></button>
<div class="h3body">
<div class="sec">3D Color Mode</div>
<div class="mseg" id="m3"><button data-m="diff" class="on">Diff</button><button data-m="bin">≤5 cm</button><button data-m="sp">Spacing</button></div>
<div class="sec">Layers</div>
<label><input type="checkbox" id="tCeil"> Show ceiling (cutaway off)</label>
<label><input type="checkbox" id="tFurn" checked> Furniture &amp; clutter (excluded)</label>
<label><input type="checkbox" id="tTr" checked> Walked paths &amp; rescan targets</label>
<div class="sec">Camera</div>
<div class="camrow" id="camrow">
<button id="cCor" class="on">Rescan Zone</button>
<button id="cIso">Full Building</button>
<button id="cTop">Top View</button>
<button id="cEnd">Top Stop</button>
</div>
<div class="leg3" id="leg3"></div>
</div>
</div>
<div class="hint" style="background:rgba(18,22,30,.88);color:#cbd5e1;border:1px solid #2d3546">Left-drag: orbit · Right/Shift-drag: pan · Scroll: zoom</div>
</div>
</div>

<div class="panel" id="panel">
<div id="pP">
<div class="tiles" id="tiles"></div>
<div id="resban"></div>
<div class="bar" id="bar"></div>
<details class="bkd" id="bkd"><summary id="bkdsum"></summary><div class="legend" id="legend"></div></details>
<div class="ctrlrow"><span class="seg" id="sortbar"><button data-sort="roi" class="on">Best ROI</button><button data-sort="gain">Largest m²</button></span><button id="tminor" class="pillbtn"></button></div>
<h2 id="listhd">Priority places to go</h2><div class="list" id="list"></div>
<details class="recs" id="recs"></details>
<div class="foot" id="foot"></div>
<div class="toolfoot"><div class="tools"><button id="add">+ Add a place</button><button id="save">Save labels</button></div><div class="note" id="saved"></div></div>
</div>

<div id="pQ" style="display:none"></div>

<div id="pR" style="display:none">
<div class="tiles2" id="rtiles"></div>
<div id="rdone"></div>
<div class="box">
<h3><span id="valhd">Real-World Action Validation &amp; Selectivity</span><span id="valnote"></span></h3>
<svg id="valsvg" viewBox="0 0 440 166"></svg>
</div>
<div class="box">
<h3><span>Achieved Spacing Curve (Before → After)</span>
<span class="pills" id="cdfscope"><button data-s="targeted" class="on" id="cdfp0"></button><button data-s="zone">Zone ≤6 m</button><button data-s="full">Full Building</button></span></h3>
<svg id="cdf" viewBox="0 0 440 184"></svg>
<div class="cdfleg" id="cdfleg"></div>
</div>
<div class="box">
<h3><span>Per-Surface Building Coverage (Strict 0-gap ≤ 5 cm)</span><span id="tblpass"></span></h3>
<table class="gtbl" id="gtbl"></table>
<div class="facts" id="facts"></div>
<div class="closedbox" id="closedbox"></div>
<div class="gtnote" id="gtnote"></div>
</div>
</div>
</div>
</div>

<script>
const D=__DATA__, NS='http://www.w3.org/2000/svg';
const $=id=>document.getElementById(id);
const svg=$('svg'), wrap=$('v2d'), marks=$('marks'), leaders=$('leaders'), hl=$('hl'), list=$('list');
const fmt=v=>v>=100?Math.round(v).toLocaleString('en'):v.toFixed(1);

let tab=0, curPass=1, resView='diff', cdfScope='targeted';
let sel=null, showMinor=false, sortMode='roi', adding=false;
let legOpen=window.innerWidth>=1040, legPinned=false, didAutoFocusRescan=false;
let glReady=false, glData=null, glBusy=false;
const P=()=>D.passes[curPass], S=()=>P().s, QA=()=>P().qa;
const PCOLS=['var(--p1)','var(--p2)'];

const dPctTot=(D.passes[1].s.met_pct-D.passes[0].s.met_pct).toFixed(1);
$('rbadge').textContent=`+${dPctTot} pp`;
$('zres').textContent=D.targeted.short;
$('zres').title=`Zoom to rescanned area (${D.targeted.label})`;
$('cdfp0').textContent=D.targeted.stop_ids.length?D.targeted.label:'Predicted';
if(D.targeted.stop_ids.length) $('cEnd').textContent=`Stop #${D.targeted.stop_ids[0]}`;

// ---------- Pass Switcher ----------
const PLBLS=[
 `Initial · ${D.passes[0].s.met_pct.toFixed(1)}%`,
 `+Rescan · ${D.passes[1].s.met_pct.toFixed(1)}%`
];
$('passbar').innerHTML=D.passes.map((p,i)=>
 `<button data-p="${i}" style="--pc:${PCOLS[i]}" class="${i===curPass?'on':''}" title="${i===0?`Initial walk (${p.walk_m} m, ${(p.duration_s/60).toFixed(1)} min)`:`Initial + targeted rescan ${D.targeted.label} (+${p.walk_m} m, ${(p.duration_s/60).toFixed(1)} min)`}"><i class="dot" style="background:${PCOLS[i]}"></i>${PLBLS[i]}</button>`
).join('');
$('passbar').onclick=e=>{const b=e.target.closest('[data-p]'); if(b) setPass(+b.dataset.p);};

function updateHeader(){
 const p=P(), s=p.s, qa=p.qa;
 const ms=(s.sensor&&s.sensor.min_space)||{r_min_m:s.r_min_m||0.5,min_one_wall_width_m:0.75,min_both_walls_width_m:1.0};
 const tolLbl=qa.tool_tol===0?'0 gaps':`${qa.tool_tol} empty cell${qa.tool_tol>1?'s':''} allowed`;
 const exParts=[];
 if(s.outside_m2>0) exParts.push(`${Math.round(s.outside_m2)} m² outside`);
 if(!s.things_counted) exParts.push(`${Math.round(s.things_m2)} m² furniture`);
 const sessNote=curPass===0
  ?`Initial walk (${p.walk_m} m, ${(p.duration_s/60).toFixed(1)} min)`
  :`Merged with rescan ${D.second} (${D.targeted.label}, +${p.walk_m} m / ${(p.duration_s/60).toFixed(1)} min)`;
 $('hdrttl').textContent=`Scan check: ${D.first}`;
 $('sub').textContent=`${+(s.s_req_m*100).toFixed(1)} cm (${tolLbl}) · range ${ms.r_min_m}–${s.range_m} m · min width ${ms.min_one_wall_width_m}–${ms.min_both_walls_width_m} m`+
  (exParts.length?` · ${exParts.join(' & ')} excluded`:'')+` · ${sessNote}`;
 for(const b of $('passbar').children) b.classList.toggle('on',+b.dataset.p===curPass);
}

// ---------- 2D Map Pan / Zoom / Pinch / Keyboard ----------
let vb={x:0,y:0,w:100,h:100}, anim=0, last=null;
const CW=()=>wrap.clientWidth||1, CH=()=>wrap.clientHeight||1;
const kFit=()=>Math.max(P().W/CW(),P().H/CH())*1.04;
const clampK=k=>Math.min(kFit()*1.6,Math.max(0.04,k));
const cur=()=>({cx:vb.x+vb.w/2,cy:vb.y+vb.h/2,k:vb.w/CW()});
function setView(cx,cy,k){
 k=clampK(k); cx=Math.min(P().W,Math.max(0,cx)); cy=Math.min(P().H,Math.max(0,cy));
 vb={x:cx-k*CW()/2,y:cy-k*CH()/2,w:k*CW(),h:k*CH()}; last={cx,cy,k};
 svg.setAttribute('viewBox',`${vb.x} ${vb.y} ${vb.w} ${vb.h}`); onView(k);
}
const fitView=()=>({cx:P().W/2,cy:P().H/2,k:kFit()});
const focusRescanView=()=>({cx:P().focus_xy[0],cy:P().focus_xy[1],k:Math.min(kFit(),4.2*P().rpx/Math.min(CW(),CH()))});
function animTo(t,ms=280){
 cancelAnimationFrame(anim); const a=cur(), t0=performance.now(), l0=Math.log(a.k), l1=Math.log(clampK(t.k));
 const step=now=>{let u=Math.min(1,(now-t0)/ms); u=1-Math.pow(1-u,3);
  setView(a.cx+(t.cx-a.cx)*u,a.cy+(t.cy-a.cy)*u,Math.exp(l0+(l1-l0)*u)); if(u<1) anim=requestAnimationFrame(step);};
 anim=requestAnimationFrame(step);
}
function zoomTarget(px,py,f){const c=cur(), k2=clampK(c.k/f), ux=vb.x+px*c.k, uy=vb.y+py*c.k;
 return {cx:ux-px*k2+k2*CW()/2,cy:uy-py*k2+k2*CH()/2,k:k2};}
const zoomAt=(px,py,f)=>{const t=zoomTarget(px,py,f); setView(t.cx,t.cy,t.k);};
const local=e=>{const r=wrap.getBoundingClientRect(); return [e.clientX-r.left,e.clientY-r.top];};

function onView(k){
 const pins=[];
 for(const g of marks.children) if(g.dataset&&g.dataset.x){
  const x=+g.dataset.x, y=+g.dataset.y, r=+(g.dataset.r||13), fix=g.dataset.sel==='1';
  pins.push({g,x,y,sx:x/k,sy:y/k,ox:x/k,oy:y/k,r,fix,col:g.dataset.col||'#333'});
 }
 for(let it=0;it<7;it++){
  for(let i=0;i<pins.length;i++) for(let j=i+1;j<pins.length;j++){
   const a=pins[i], b=pins[j], minD=a.r+b.r+3;
   let dx=b.sx-a.sx, dy=b.sy-a.sy, d=Math.hypot(dx,dy);
   if(d<minD){
    if(d<0.01){const ang=(i*2.399+j*1.1); dx=Math.cos(ang); dy=Math.sin(ang); d=1;}
    const push=(minD-d)*0.55, ux=dx/d, uy=dy/d;
    const wa=a.fix?0:(b.fix?1:0.5), wb=b.fix?0:(a.fix?1:0.5);
    a.sx-=ux*push*wa; a.sy-=uy*push*wa; b.sx+=ux*push*wb; b.sy+=uy*push*wb;
   }
  }
  for(const p of pins){
   if(p.fix){p.sx=p.ox; p.sy=p.oy; continue;}
   const ddx=p.sx-p.ox, ddy=p.sy-p.oy, dd=Math.hypot(ddx,ddy);
   if(dd>28){p.sx=p.ox+ddx*28/dd; p.sy=p.oy+ddy*28/dd;}
  }
 }
 let lhtml='';
 for(const p of pins){
  const wx=p.sx*k, wy=p.sy*k, dd=Math.hypot(p.sx-p.ox,p.sy-p.oy);
  p.g.setAttribute('transform',`translate(${wx} ${wy}) scale(${k})`);
  if(dd>3){
   lhtml+=`<line x1="${p.x}" y1="${p.y}" x2="${wx}" y2="${wy}" stroke="${p.col}" stroke-width="1.5" opacity=".7" vector-effect="non-scaling-stroke"/>`+
    `<circle cx="${p.x}" cy="${p.y}" r="${2.6*k}" fill="${p.col}" stroke="#fff" stroke-width="${1.2*k}"/>`;
  }
 }
 leaders.innerHTML=lhtml;
 const mpp=k/P().upm, want=105*mpp, nice=[0.5,1,2,5,10,20,50,100,200].filter(v=>v<=want).pop()||0.5;
 $('scale').innerHTML=`${nice} m<i style="width:${Math.round(nice/mpp)}px"></i>`;
}

const pts=new Map(); let drag=null, moved=false, pinch=null, hover=false;
wrap.addEventListener('pointerdown',e=>{
 if(e.pointerType==='mouse'&&e.button!==0) return;
 if(e.target.closest('.ctl,.mapleg')) return;
 cancelAnimationFrame(anim); pts.set(e.pointerId,{x:e.clientX,y:e.clientY});
 if(pts.size===1){drag={x:e.clientX,y:e.clientY,vx:vb.x,vy:vb.y,id:e.pointerId}; moved=false;}
 else if(pts.size===2){const [a,b]=[...pts.values()]; pinch={d:Math.hypot(a.x-b.x,a.y-b.y),m:{x:(a.x+b.x)/2,y:(a.y+b.y)/2}}; moved=true;
  for(const id of pts.keys()) try{wrap.setPointerCapture(id)}catch(_){}}
});
wrap.addEventListener('pointermove',e=>{
 if(!pts.has(e.pointerId)) return; pts.set(e.pointerId,{x:e.clientX,y:e.clientY});
 if(pts.size>=2&&pinch){
  const [a,b]=[...pts.values()], d=Math.hypot(a.x-b.x,a.y-b.y), m={x:(a.x+b.x)/2,y:(a.y+b.y)/2}, r=wrap.getBoundingClientRect(), c=cur();
  setView(c.cx-(m.x-pinch.m.x)*c.k,c.cy-(m.y-pinch.m.y)*c.k,c.k); zoomAt(m.x-r.left,m.y-r.top,d/Math.max(pinch.d,1)); pinch={d,m}; return;
 }
 if(drag&&e.pointerId===drag.id){
  const dx=e.clientX-drag.x, dy=e.clientY-drag.y;
  if(!moved&&Math.hypot(dx,dy)>4){moved=true; wrap.classList.add('drag'); try{wrap.setPointerCapture(e.pointerId)}catch(_){}}
  if(moved){const k=cur().k; setView(drag.vx-dx*k+vb.w/2,drag.vy-dy*k+vb.h/2,k);}
 }
});
const ptrUp=e=>{pts.delete(e.pointerId); if(pts.size<2) pinch=null;
 if(!pts.size){wrap.classList.remove('drag'); drag=null;}
 else{const [id,p]=[...pts.entries()][0]; drag={x:p.x,y:p.y,vx:vb.x,vy:vb.y,id};}};
wrap.addEventListener('pointerup',ptrUp); wrap.addEventListener('pointercancel',ptrUp);
wrap.addEventListener('click',e=>{if(moved){e.stopPropagation(); e.preventDefault(); moved=false;}},true);
wrap.addEventListener('wheel',e=>{e.preventDefault(); cancelAnimationFrame(anim); const [x,y]=local(e), dy=e.deltaMode===1?e.deltaY*33:e.deltaMode===2?e.deltaY*400:e.deltaY;
 zoomAt(x,y,Math.exp(-Math.max(-300,Math.min(300,dy))*0.0022));},{passive:false});
wrap.addEventListener('dblclick',e=>{if(e.target.closest('.ctl,.mapleg,#marks')) return; const [x,y]=local(e); animTo(zoomTarget(x,y,e.shiftKey?0.5:2),250);});
wrap.addEventListener('mouseenter',()=>hover=true); wrap.addEventListener('mouseleave',()=>hover=false);
document.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.metaKey||e.altKey) return;
 if(tab===2&&resView==='3d') return;
 const inMap=document.activeElement===wrap||(hover&&!(e.target.closest&&e.target.closest('input,button,select,textarea')));
 if(!inMap) return;
 const c=cur(), st=0.3; let t=null;
 switch(e.key){
  case 'ArrowLeft': t={cx:c.cx-vb.w*st,cy:c.cy,k:c.k}; break; case 'ArrowRight': t={cx:c.cx+vb.w*st,cy:c.cy,k:c.k}; break;
  case 'ArrowUp': t={cx:c.cx,cy:c.cy-vb.h*st,k:c.k}; break; case 'ArrowDown': t={cx:c.cx,cy:c.cy+vb.h*st,k:c.k}; break;
  case '+': case '=': t=zoomTarget(CW()/2,CH()/2,1.8); break; case '-': case '_': t=zoomTarget(CW()/2,CH()/2,1/1.8); break;
  case '0': case 'Home': t=fitView(); break;
  case 'Escape': if(adding) setadd(false); else if(sel!=null){sel=null; drawPlan();} e.preventDefault(); return;
  default: return;
 }
 e.preventDefault(); animTo(t,180);
});
$('zi').onclick=()=>animTo(zoomTarget(CW()/2,CH()/2,1.8));
$('zo').onclick=()=>animTo(zoomTarget(CW()/2,CH()/2,1/1.8));
$('zf').onclick=()=>animTo(fitView());
$('zres').onclick=()=>animTo(focusRescanView());

const reflow=()=>{
 if(tab===2&&resView==='3d'){if(glReady) render3D(); return;}
 if(!wrap.clientWidth||!wrap.clientHeight) return;
 if(!last){const f=fitView(); setView(f.cx,f.cy,f.k);} else setView(last.cx,last.cy,last.k);
};
if(window.ResizeObserver) new ResizeObserver(reflow).observe(wrap); else window.addEventListener('resize',reflow);

// ---------- Shared 2D Image & Walk Path Updater ----------
function sync2DMapLayers(){
 const p=P();
 for(const id of ['img0','imgb','imgq']){
  const e=$(id); e.setAttribute('width',p.W); e.setAttribute('height',p.H);
  e.setAttribute('preserveAspectRatio','none'); e.style.imageRendering='pixelated';
 }
 const showDiff=(tab===2&&resView==='diff');
 $('img0').setAttribute('href','data:image/png;base64,'+(showDiff?p.space_png:p.floor_png));
 $('imgb').setAttribute('href','data:image/png;base64,'+p.base_png);
 $('img0').style.display=(tab===1)?'none':'';
 $('qg').style.display=(tab===1)?'':'none';

 const showPins=(tab===0||(tab===2&&resView==='plan'));
 marks.style.display=showPins?'':'none';
 leaders.style.display=showPins?'':'none';
 hl.style.display=showPins?'':'none';

 $('walk1').setAttribute('d',p.path1); $('walk1c').setAttribute('d',p.path1);
 $('walk1').setAttribute('stroke',curPass?'#64748b':'#111827');
 $('walk1').setAttribute('stroke-width',curPass?'2.4':'3.2');
 $('walk1').setAttribute('opacity',curPass?'.78':(tab===1?'.98':'.96'));
 $('walk1c').setAttribute('stroke-width',curPass?'5.0':(tab===1?'6.6':'6.4'));

 $('walk2').setAttribute('d',p.path2); $('walk2c').setAttribute('d',p.path2);
 const showWalk=!(tab===1&&!V.walk);
 for(const id of ['walk1','walk1c']) $(id).style.display=showWalk?'':'none';
 for(const id of ['walk2','walk2c']) $(id).style.display=(showWalk&&p.path2)?'':'none';
}

// ---------- Floating 2D Legend ----------
function renderLeg(){
 const ml=$('mapleg'), qa=QA();
 ml.classList.toggle('col',!legOpen);
 ml.classList.toggle('qmode',tab===1);
 ml.classList.toggle('single',tab===2&&resView==='diff');
 $('mltog').setAttribute('aria-expanded',String(legOpen));
 $('mlarr').textContent=legOpen?'▾':'▸';
 if(tab===1){
  $('mlbody').innerHTML=qa.lab.map((l,i)=>`<span><i style="background:${qa.lcol[i]}"></i>${l}</span>`).join('')+
   `<div class="mlsep"></div>`+
   `<span><i style="background:rgb(${D.hidcol.unseen.join(',')})"></i>Unobserved wall</span>`+
   `<span><i style="background:rgb(${D.hidcol.behind.join(',')})"></i>Presumed wall</span>`+
   `<span><i style="background:rgb(${D.hidcol.things.join(',')})"></i>Furniture</span>`+
   `<span><i style="background:rgb(228,239,243)"></i>Window / no floor</span>`+
   `<span><i class="ln" style="background:${curPass?'#64748b':D.walkcol}"></i>${curPass?'Pass 1 walk':'Your walk'}</span>`+
   (curPass?`<span><i class="ln2"></i>Rescan walk</span>`:'');
 } else if(tab===2&&resView==='diff'){
  if(curPass===0){
   $('mlbody').innerHTML=D.llab.map((lb,i)=>`<span><i style="background:${D.lcol[i]}"></i>${lb}${i<=1?' (meets ≤5 cm)':' (fails)'}</span>`).join('')+
    `<div class="mlsep"></div><span><i class="ln" style="background:#111827"></i>Pass 1 walk (${D.passes[0].walk_m} m)</span>`;
  } else {
   $('mlbody').innerHTML=
    `<span><i style="background:#0ea5e9"></i>Fixed by rescan (${D.diff.fixed_by_rescan_m2} m²)</span>`+
    `<span><i style="background:#a855f7"></i>Newly revealed &amp; covered (${D.diff.new_met_m2} m²)</span>`+
    `<span><i style="background:#4cbaac"></i>Already covered in Pass 1 (${D.diff.pass1_met_m2} m²)</span>`+
    `<span><i style="background:#e03a26"></i>Still failing &gt;5 cm (${(D.diff.still_fail_old_m2+D.diff.new_fail_m2).toFixed(1)} m²)</span>`+
    `<div class="mlsep"></div>`+
    `<span><i class="ln2"></i>Rescan walk (+${D.passes[1].walk_m} m)</span>`+
    `<span><i class="ln" style="background:#64748b"></i>Pass 1 walk (${D.passes[0].walk_m} m)</span>`;
  }
 } else {
  let html=D.leg.map(([bg,lbl,c])=>(c==='ln'?'<div class="mlsep"></div>':'')+`<span><i class="${c}" style="background:${bg}"></i>${c==='ln'?(curPass?'Pass 1 walk':'Your walk'):lbl}</span>`).join('');
  if(curPass===1) html+=`<span><i class="ln2"></i>Rescan walk (${D.targeted.short})</span>`;
  $('mlbody').innerHTML=html;
 }
}
$('mltog').onclick=e=>{e.stopPropagation(); legOpen=!legOpen; legPinned=true; renderLeg();};
window.addEventListener('resize',()=>{
 if(!legPinned){const want=window.innerWidth>=1040; if(want!==legOpen){legOpen=want; renderLeg();}}
});

// ---------- Tab 0: Where to go (Full scan_check.html functionality) ----------
const LAB=[['missed','Missed'],['done','Rescanned'],['outside','Outside'],['glass','Behind glass'],['closed','No access'],['unwanted','Not wanted'],['wrong','Nothing there']];
const LABN=Object.fromEntries(LAB);
const stCache={};
function labelKey(p){const s=p.s; return `labels-${s.scan}-s${Math.round(s.s_req_m*1000)}mm-${s.things_counted?'things':'building'}-fill${s.fill_ok??1}`;}
function getSt(){
 const p=P(), key=labelKey(p);
 if(stCache[key]) return stCache[key];
 let st={labels:{},added:[]};
 try{const o=JSON.parse(localStorage.getItem(key)||localStorage.getItem('labels-'+p.s.scan)||'null'); if(o&&o.labels&&o.added) st=o;}catch(e){}
 const relabeled={};
 for(const [id,l] of Object.entries(st.labels)){
  const pool=p.items.concat(st.added);
  let a=pool.find(i=>String(i.id)===id&&Math.hypot(i.w[0]-l.xy[0],i.w[1]-l.xy[1])<=0.5);
  if(!a){let best=0.5; for(const i of pool){const d=Math.hypot(i.w[0]-l.xy[0],i.w[1]-l.xy[1]); if(d<=best){best=d; a=i;}}}
  if(a) relabeled[String(a.id)]={xy:a.w,l:l.l};
 }
 st.labels=relabeled;
 stCache[key]=st;
 return st;
}
const keepSt=()=>{try{localStorage.setItem(labelKey(P()),JSON.stringify(getSt()));}catch(e){}};
const allItems=()=>P().items.concat(getSt().added);
const lab=a=>(getSt().labels[a.id]||{l:[]}).l;
const off=a=>lab(a).some(k=>k!=='missed');
const isDone=a=>lab(a).includes('done');
const isExcl=a=>lab(a).some(k=>k!=='missed'&&k!=='done');
const isMinor=a=>a.prio==='minor';
const hReach=a=>{const s=S(); if(!a||!a.z) return s.range_m; const sh=a.floor+s.sensor_height_m;
 const dz=Math.max(Math.abs(a.z[0]-sh),Math.abs(a.z[1]-sh)); return Math.sqrt(Math.max(0,s.range_m*s.range_m-dz*dz));};

function tog(a,k){
 const st=getSt(), e=st.labels[a.id]||(st.labels[a.id]={xy:a.w,l:[]}), i=e.l.indexOf(k);
 i<0?e.l.push(k):e.l.splice(i,1);
 if(!e.l.length) delete st.labels[a.id];
 keepSt(); drawPlan();
}

function visibleItems(){
 const base=allItems().filter(a=>showMinor||!isMinor(a)||a.id===sel);
 const kindOrd={closer:0,enter:1,explore:2,added:3};
 return base.slice().sort((a,b)=>{
  const pm=(isMinor(a)?1:0)-(isMinor(b)?1:0); if(pm) return pm;
  if(sortMode==='roi'){const ko=(kindOrd[a.kind]??9)-(kindOrd[b.kind]??9); if(ko) return ko;
   const ra=a.roi??-1, rb=b.roi??-1; if(ra!==rb) return rb-ra;}
  return (b.gain??-1)-(a.gain??-1);
 });
}

function renderPlanStatic(){
 const p=P(), s=p.s, qa=p.qa, k=s.deficit_by_kind;
 const parts=[['met',s.met_m2,D.metcol,'meets requirement'],['closer',k.closer,D.col.closer,'stand closer'],['enter',k.enter,D.col.enter,'enter a space'],
  ['explore',k.explore,D.col.explore,'not seen yet'],['blocked',k.blocked,D.col.blocked,'view blocked'],['beyond',k.beyond,D.col.beyond,'out of reach'],
  ...(k.again?[['again',k.again,'#d9c88e','seen before, no spot '+Math.round(100*(1-s.closer_frac))+'% closer']]:[]),
  ['limit',k.limit,'#b9a26a','seen from within '+(s.range_m/2).toFixed(1)+' m, still gappy']];
 $('bar').innerHTML=parts.map(x=>`<div style="flex:${x[1]};background:${x[2]}"></div>`).join('');
 $('bkdsum').innerHTML=`<span>${fmt(s.met_m2)} m² met · ${fmt(s.deficit_m2)} m² failing</span><b>Breakdown ▾</b>`;
 $('legend').innerHTML=parts.map(x=>`<span><i style="background:${x[2]}"></i>${x[3]} ${fmt(x[1])} m²</span>`).join('');

 if(curPass===1){
  const T=D.targeted;
  $('resban').innerHTML=`<div class="resban"><div><b>✓ Rescan cleared ${T.label} (+${dPctTot} pp)</b>Fixed ${T.combined.fixed_m2.toFixed(1)} / ${T.combined.area_m2.toFixed(1)} m² (${T.combined.pct}%) + ${D.diff.new_met_m2} m² newly revealed.</div><button id="goRes">View improvements →</button></div>`;
  $('goRes').onclick=()=>setTab(2);
 } else {
  $('resban').innerHTML=`<div class="resban"><div><b>Viewing Initial scan (before rescan)</b>Stops marked ★ were cleared in the ${(D.passes[1].duration_s/60).toFixed(1)} min rescan (${D.targeted.label}).</div><button id="goAfter">Switch to After →</button></div>`;
  $('goAfter').onclick=()=>setPass(1);
 }

 const recs=s.recommendations||[];
 if(recs.length){$('recs').style.display=''; $('recs').innerHTML=`<summary>General scanning recommendations (${recs.length})</summary><ul>`+recs.map(r=>`<li>${r}</li>`).join('')+`</ul>`;}
 else $('recs').style.display='none';

 const ms=(s.sensor&&s.sensor.min_space)||{r_min_m:s.r_min_m||0.5};
 const nCells=(qa.n_side||4)*(qa.n_side||4), gCm=qa.g_cm||+(400*s.s_req_m).toFixed(1), sCm=+(100*s.s_req_m).toFixed(1);
 $('foot').textContent=`A ${gCm} cm patch meets ${sCm} cm when `+
  (qa.tool_tol===0?`every one of its ${nCells} ${sCm} cm cells holds a point (0 gaps allowed). `:
   `at most ${qa.tool_tol} of its ${nCells} ${sCm} cm cells has no point. `)+
  `A place is credited with the failing patches it views from ${ms.r_min_m}–${s.range_m} m (${s.range_source||'spec'}), under ${s.max_incidence_deg}°, with a free line of sight; reachable stops and paths stay clear of mapped ${s.floor.band?s.floor.band.join('–'):'0.3–2.0'} m obstacles. `+
  `Expected gain counts ${Math.round(100*s.p_fix.flat)}% of the failing flat area a place sees within range for the first time, or from at least ${Math.round(100*(1-s.closer_frac))}% closer than before (${Math.round(100*s.p_fix.edge)}% for edges; rates measured on one building). `+
  (s.second_look?`A second look from the same distance counts for ${Math.round(100*s.same_frac)}% of that. `:
   `A second look from the same distance is not counted${s.deficit_by_kind.again>0?`: ${fmt(s.deficit_by_kind.again)} m² seen before with no closer spot is left off the list`:''}. `)+
  (s.things_counted?'':`Building only: walls, floor, ceiling and edges; furniture and clutter (brown) are excluded. `)+
  (s.closer_not_listed_m2>0?`${fmt(s.closer_not_listed_m2)} m² more lies in scattered bits too small to list. `:'')+
  `Tap a place to inspect its target patches or dismiss it with a label. Sensor ${s.sensor_height_m} m above floor; ${s.floor.reachable_m2} m² reachable (${s.floor.standable_m2||s.floor.reachable_m2} m² C-space), ${s.floor.cut_off_m2} m² cut off.`+
  ((s.warnings&&s.warnings.length)?` Note: ${s.warnings.join(' ')}`:'');
}

function drawPlan(){
 const p=P(), s=p.s, st=getSt();
 marks.innerHTML=''; hl.innerHTML=''; list.innerHTML='';
 const vis=visibleItems();
 const itemsAll=allItems();
 const actScope=itemsAll.filter(a=>(showMinor||!isMinor(a))&&!off(a));
 const nMinor=itemsAll.filter(a=>isMinor(a)).length;
 const nPrioOpen=itemsAll.filter(a=>!isMinor(a)&&!off(a)).length;
 const nOpenings=itemsAll.filter(a=>a.opening&&!off(a)).length;
 const nPrioStops=nPrioOpen-nOpenings;
 const exclArea=itemsAll.filter(a=>isExcl(a)&&a.uarea!=null).reduce((u,a)=>u+a.uarea,0);
 const doneGain=itemsAll.filter(a=>isDone(a)&&!isExcl(a)&&a.gain!=null).reduce((u,a)=>u+a.gain,0);
 const effTot=Math.max(s.surface_m2-exclArea, s.met_m2, 1e-6);
 const curMet=Math.min(effTot, s.met_m2+doneGain);
 const curPct=100*curMet/effTot;
 const visGain=actScope.reduce((u,a)=>u+(a.gain||0),0);
 const visPct=effTot>0?100*visGain/effTot:0;
 const projPct=Math.min(100,curPct+visPct);
 const t1Sub=exclArea>0||doneGain>0
  ?`of ${fmt(effTot)} m² in-scope`+(exclArea>0?` (${fmt(exclArea)} m² excluded)`:'')+(doneGain>0?` (incl. +${fmt(doneGain)} m² expected from marked rescanned)`:'')
  :`of ${fmt(s.surface_m2)} m² ${s.things_counted?'surface':'building surface'} meets it`;
 const openNote=nOpenings>0?` · ${nPrioStops} stops, ${nOpenings} openings`:'';
 $('tiles').innerHTML=
  `<div class="tile"><b style="color:${PCOLS[curPass]}">${curPct.toFixed(1)}%</b><span>${t1Sub}</span></div>`+
  `<div class="tile"><b>+${visPct.toFixed(1)}%</b><span>→ ${projPct.toFixed(1)}% (+${fmt(visGain)} m² expected)</span></div>`+
  `<div class="tile"><b id="ntogo">${actScope.length}</b><span>${showMinor?'total places':`priority${nOpenings>0?` (${nPrioStops} stops, ${nOpenings} openings)`:''}`+(nMinor?` · ${nMinor} minor hidden`:'')}</span></div>`;
 $('tminor').style.display=nMinor?'':'none';
 $('tminor').textContent=showMinor?`Hide minor touch-ups (${nMinor})`:`Show minor touch-ups (${nMinor})`;
 $('listhd').textContent=showMinor?`All places to go · ${nPrioOpen} priority, ${nMinor} minor`:`Priority places to go${openNote||` (${nPrioOpen})`}`;
 for(const b of $('sortbar').children) b.className=b.dataset.sort===sortMode?'on':'';

 const cs=itemsAll.find(i=>i.id===sel);
 if(cs&&cs.pts&&cs.pts.length){
  let d=''; const q=p.cpx;
  for(let i=0;i<cs.pts.length;i+=2) d+=`M${cs.pts[i]} ${cs.pts[i+1]}h${q}v${q}h${-q}z`;
  const rh=hReach(cs), rhpx=p.rpx*rh/s.range_m;
  hl.innerHTML=`<circle cx="${cs.x}" cy="${cs.y}" r="${p.rpx}" fill="none" stroke="${D.col[cs.kind]}" stroke-width="2.2" stroke-dasharray="7 5" vector-effect="non-scaling-stroke" opacity=".9"><title>${s.range_m} m range (3D), for surfaces at sensor height</title></circle>`+
   (rh<0.95*s.range_m?`<circle cx="${cs.x}" cy="${cs.y}" r="${rhpx}" fill="none" stroke="${D.col[cs.kind]}" stroke-width="1.6" stroke-dasharray="2 4" vector-effect="non-scaling-stroke" opacity=".88"><title>${rh.toFixed(1)} m horizontal reach for this place's highest/lowest targets</title></circle>`:'')+
   `<path d="${d}" fill="${D.tgcol}" fill-opacity=".88" stroke="#713f12" stroke-width=".85" vector-effect="non-scaling-stroke"/>`;
 }
 for(const a of vis) if(a.tx!=null&&sel!==a.id){
  const l=document.createElementNS(NS,'line');
  for(const [n,v] of [['x1',a.x],['y1',a.y],['x2',a.tx],['y2',a.ty],['stroke',D.col[a.kind]],['stroke-width',isMinor(a)?1.5:2.5],['stroke-dasharray','6 5'],['vector-effect','non-scaling-stroke'],['opacity',off(a)?.25:isMinor(a)?.5:.9]]) l.setAttribute(n,v);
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
 const order=vis.slice().reverse().sort((a,b)=>(a.id===sel)-(b.id===sel));
 for(const a of order){
  const c=D.col[a.kind], g=document.createElementNS(NS,'g'), isS=sel===a.id, r=isS?16.5:(isMinor(a)?10:13);
  g.dataset.x=a.x; g.dataset.y=a.y; g.dataset.r=r; g.dataset.col=c; g.dataset.sel=isS?'1':'0'; g.style.cursor='pointer';
  const op=off(a)?.35:isMinor(a)?.75:1, sw=isS?3.2:(isMinor(a)?1.8:2.4);
  g.innerHTML=(isS?mkHalo(a.kind,r):'')+mkShape(a.kind,r,c,sw,op)+
   `<text y="4" text-anchor="middle" font-size="${isMinor(a)?9:(String(a.id).length>2?10:12)}" font-weight="700" fill="#fff" font-family="system-ui,sans-serif">${a.id}</text>`;
  const t=document.createElementNS(NS,'title'); t.textContent=`${a.id}: ${a.opening?'Opening not walked into':D.text[a.kind]}${a.gain!=null?', +'+fmt(a.gain)+' m² (+'+a.gain_pct.toFixed(2)+'%)':''}`; g.appendChild(t);
  g.addEventListener('click',e=>{e.stopPropagation(); pick(a.id,true);});
  marks.appendChild(g);
 }

 const tset=new Set(p.targeted_ids||[]);
 for(const a of vis){
  const c=D.col[a.kind], L=lab(a), el=document.createElement('div');
  el.className='act'+(sel===a.id?' sel':'')+(off(a)?' done':'')+(isMinor(a)?' minor':''); el.id='a'+a.id;
  let what=D.text[a.kind], more=[], quiet=[];
  if(a.opening){what='Opening not walked into'; more.push(`${a.opening} m wide, ${fmt(a.beyond)} m² unseen behind`);}
  if(isMinor(a)) quiet.push('minor');
  if(a.types&&a.types.length) more.push('mostly '+a.types.slice(0,2).map(t=>t[0]).join(' and '));
  if(a.z){const lo=a.z[0]-a.floor, hi=a.z[1]-a.floor, rh=hReach(a); more.push(`${Math.max(0,lo).toFixed(1)}–${hi.toFixed(1)} m high`+(rh<0.95*s.range_m?` (in range within ${rh.toFixed(1)} m horizontally)`:''));}
  if(a.clr!=null) quiet.push(`${a.clr.toFixed(2)} m clr`);
  if(a.roi!=null) quiet.push(`ROI ${a.roi.toFixed(2)}`);
  const walkHtml=a.walk!=null?`<span class="walkb">· ${a.walk} m walk</span>`:'';
  const starHtml=tset.has(a.id)?`<span class="starbadge">★ cleared in rescan</span>`:'';
  const numCls=a.kind==='enter'?'num sq':(a.kind==='explore'?'num hx':'num');
  el.innerHTML=`<div class="${numCls}" style="background:${c}">${a.id}</div><div><div class="whatrow"><span class="what">${what}</span>${walkHtml}${starHtml}</div>`+
   `<div class="meta">${more.map(x=>`<span>${x}</span>`).join('')}${quiet.length?`<span class="q">${quiet.join(' · ')}</span>`:''}</div>`+
   (L.length?`<small class="tag">${L.map(k=>LABN[k]).join(' · ')}</small>`:'')+`</div>`+
   `<div class="gain">${a.gain!=null?'+'+fmt(a.gain)+' m²<small>+'+a.gain_pct.toFixed(2)+'%</small>':''}</div>`;
  el.onclick=()=>pick(a.id,false);
  if(sel===a.id&&a.area!=null){
   const d=document.createElement('div'); d.className='why';
   d.innerHTML=`<b>${fmt(a.area)} m²</b> in view from here fails the requirement (yellow on the map; adds <b>+${a.gain_pct.toFixed(2)}%</b> overall):`+
    `<br>${fmt(a.new)} m² was never seen from within ${s.range_m} m`+
    (a.closer>0?`; ${fmt(a.closer)} m² was, but from further away than from here`:'')+
    (a.same>0?`; ${fmt(a.same)} m² was already seen from as close, so a second pass counts for ${Math.round(100*s.same_frac)}%`:'')+`.`+
    `<br>${a.types.map(t=>`${t[0]} ${fmt(t[1])}`).join(' · ')} m²`;
   el.appendChild(d);
  }
  if(sel===a.id){
   const box=document.createElement('div'); box.className='chips';
   const mkRow=lbl=>{const r=document.createElement('div'); r.className='chipgrp'; r.innerHTML=`<span class="clbl">${lbl}</span>`; box.appendChild(r); return r;};
   const chip=(row,txt,on,f,cls='')=>{const b=document.createElement('button'); b.textContent=txt; if(cls) b.classList.add(cls); if(on) b.classList.add('on'); b.onclick=e=>{e.stopPropagation(); f();}; row.appendChild(b);};
   const r1=mkRow('Status'), r2=mkRow('Skip');
   chip(r1,'✓ Rescanned',L.includes('done'),()=>tog(a,'done'),'ok');
   chip(r1,'Missed',L.includes('missed'),()=>tog(a,'missed'));
   for(const [k,txt] of LAB) if(k!=='done'&&k!=='missed'&&!(a.kind==='added'&&k==='wrong')) chip(r2,txt,L.includes(k),()=>tog(a,k));
   if(a.kind==='added') chip(r2,'Remove',false,()=>{st.added=st.added.filter(i=>i.id!==a.id); delete st.labels[a.id]; sel=null; keepSt(); drawPlan();});
   el.appendChild(box);
  }
  list.appendChild(el);
 }
 const nLbl=Object.keys(st.labels).length;
 $('save').textContent=nLbl?`Save labels (${nLbl})`:'Save labels';
 $('save').classList.toggle('haslbl',nLbl>0);
 onView(cur().k);
}

$('tminor').onclick=()=>{showMinor=!showMinor; drawPlan();};
$('sortbar').onclick=e=>{const b=e.target.closest('[data-sort]'); if(b){sortMode=b.dataset.sort; drawPlan();}};
function pick(id,fromMap){
 sel=sel===id?null:id; drawPlan();
 if(sel==null) return;
 const a=allItems().find(i=>i.id===id);
 if(!a) return;
 if(fromMap&&tab===0){const el=$('a'+id); if(el) el.scrollIntoView({behavior:'smooth',block:'nearest'});}
 else animTo({cx:a.x,cy:a.y,k:Math.min(cur().k,2.6*P().rpx/Math.min(CW(),CH()))});
}
const addb=$('add');
const setadd=v=>{adding=v; addb.className=v?'on':''; wrap.classList.toggle('adding',v); addb.textContent=v?'Tap the map (Esc: cancel)':'+ Add a place';};
addb.onclick=()=>setadd(!adding);
svg.addEventListener('click',e=>{
 if(!adding||tab!==0||e.target.closest('#marks')) return;
 const p=P(), st=getSt(), [lx,ly]=local(e), kk=cur().k, x=vb.x+lx*kk, y=vb.y+ly*kk;
 let n=1; while(st.added.some(i=>i.id==='M'+n)) n++;
 const a={id:'M'+n,kind:'added',x:Math.round(x),y:Math.round(y),tx:null,ty:null,gain:null,walk:null,
  w:[+(p.fr.x0+x*p.fr.m).toFixed(2),+(p.fr.y0+(p.H-y)*p.fr.m).toFixed(2)],tw:null};
 st.added.push(a); st.labels[a.id]={xy:a.w,l:['missed']}; setadd(false); sel=a.id; keepSt(); drawPlan();
 const el=$('a'+a.id); if(el) el.scrollIntoView({behavior:'smooth',block:'nearest'});
});
$('save').onclick=()=>{
 const p=P(), s=p.s, st=getSt();
 const out={scan:s.scan,saved:new Date().toISOString(),s_req_m:s.s_req_m,range_m:s.range_m,
  places:p.items.map(a=>({id:a.id,kind:a.opening?'opening':a.kind,xy:a.w,target:a.tw,gain_m2:a.gain,labels:lab(a)})),
  added:st.added.map(a=>({id:a.id,xy:a.w,labels:lab(a)}))};
 const u=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'})), l=document.createElement('a');
 l.href=u; l.download='labels_'+s.scan+'.json'; document.body.appendChild(l); l.click(); l.remove(); setTimeout(()=>URL.revokeObjectURL(u),2000);
 const n=out.places.filter(x=>x.labels.length).length;
 $('saved').textContent=`Saved labels_${s.scan}.json: ${n} of ${out.places.length} places labelled, ${out.added.length} added. Keep it with the scan's results; assess.py does not read it back yet, so dismissals change this page only.`;
};

// ---------- Tab 1: Surface quality (Full scan_check.html functionality for both passes) ----------
const DEF0=(()=>{const qa0=D.passes[0].qa, s0=D.passes[0].s;
 const d={tol:qa0.tool_tol,count:{},show:{},ov:{things:true,under:false,behind:true,unseen:true,open:false},walk:true};
 for(const r of qa0.rows){d.count[r.key]=r.group==='building'||(r.group==='things'&&!!s0.things_counted); d.show[r.key]=['wall','floor','other_flat','edge'].includes(r.key);}
 return d;
})();
const VK='view-unified-v1-'+D.first;
let V=JSON.parse(JSON.stringify(DEF0));
try{const o=JSON.parse(localStorage.getItem(VK)||'null'); if(o&&o.count&&o.show&&o.ov) V=Object.assign(V,o);}catch(e){}
const keepV=()=>{try{localStorage.setItem(VK,JSON.stringify(V));}catch(e){}};
const HC=D.hidcol, rgb=c=>`rgb(${c.join(',')})`;
const HID=[
 ['things',rgb(HC.things),'Obstacles (furniture, plants, clutter): floor footprint'],
 ['under',rgb(HC.under),'Presumed floor under obstacles (no floor seen)'],
 ['behind',rgb(HC.behind),'Presumed wall behind obstacles (no points; may be wall, window or recess)'],
 ['unseen',rgb(HC.unseen),'Wall not observed (no obstacle in front)'],
 ['open',rgb(HC.open),'Openings in walls: doors, windows, glass']
];
const GRP={building:'Building',things:'Furniture and clutter',outside:'Outside'};
const QLCache={}, QBusy={}; let qerr=null;

function buildQ(){
 const s=S(), qa=QA();
 const tolLbl=qa.tool_tol===0?'0 gaps':`${qa.tool_tol} empty cell${qa.tool_tol>1?'s':''} allowed`;
 const nCells=(qa.n_side||4)*(qa.n_side||4), gCm=qa.g_cm||+(400*s.s_req_m).toFixed(1), sCm=+(100*s.s_req_m).toFixed(1);
 let rows='', g0=null;
 for(const r of qa.rows){
  if(r.group!==g0){rows+=`<div class="grp">${GRP[r.group]}</div>`; g0=r.group;}
  rows+=`<div class="cr" id="r-${r.key}"><label class="sw" title="Count it in the share above"><input type="checkbox" data-c="${r.key}"><span></span></label>`+
   `<span class="n">${r.name}</span><span class="v" id="m-${r.key}"></span><span class="v" id="p-${r.key}"></span>`+
   `<label class="sw" title="Show it on the map"><input type="checkbox" data-s="${r.key}"><span></span></label><div class="lv" id="b-${r.key}"></div></div>`;
 }
 const hid=HID.map(h=>`<div class="hr"><i style="background:${h[1]}"></i><span>${h[2]}</span><span class="v">${fmt(qa.hid[h[0]])} m²</span>`+
  `<label class="sw" title="Show it on the map"><input type="checkbox" data-o="${h[0]}"><span></span></label></div>`).join('')+
  `<div class="hr"><i style="background:${D.walkcol};box-shadow:0 0 0 1.5px rgba(255,255,255,.72)"></i><span>Walked path${curPass?'s':''}</span><span class="v"></span><label class="sw"><input type="checkbox" data-w="1"><span></span></label></div>`;
 const kd=s.deficit_by_kind;
 $('pQ').innerHTML=
  `<div class="box"><div class="big"><b id="qpct"></b><span class="mut" id="qof"></span></div><div class="mut" id="qtool"></div>`+
  `<div class="tolrow"><b>Gaps allowed in a patch</b>`+
  `<span class="seg" id="tol">${[0,1,2,3].map(t=>`<button data-t="${t}" title="${t===qa.tool_tol?'Used by the tool':''}">${t}</button>`).join('')}</span></div>`+
  `<div class="tolx"><span class="cells" id="tolgrid"></span><span class="mut" id="toltxt"></span></div></div>`+
  `<div class="box"><h3>What was scanned, and how well</h3>`+
  `<div class="cr hd"><span>count</span><span>surface</span><span class="v">m²</span><span class="v">meets</span><span>map</span></div>${rows}`+
  `<div class="cr tot"><span></span><span class="n">Counted</span><span class="v" id="m-tot"></span><span class="v" id="p-tot"></span><span></span></div>`+
  `<div class="mut" style="margin-top:6px">The map shows the worst patch at each spot among the surfaces switched on. Floor and ceiling lie on top of each other; show one at a time.</div></div>`+
  `<div class="box"><h3>Why the building fails (tool's setting)</h3><div class="mut">`+
  `${fmt(s.deficit_m2)} m² fails: ${fmt(s.deficit_never_seen_close_m2)} m² was never seen from within ${s.range_m} m, ${fmt(s.deficit_seen_close_m2)} m² was and fails all the same.<br>`+
  `Stand closer ${fmt(kd.closer)} · enter a space ${fmt(kd.enter)} · not seen yet ${fmt(kd.explore)}`+
  (kd.again?` · seen before and no spot views it ${Math.round(100*(1-s.closer_frac))}% closer ${fmt(kd.again)}`:'')+` · view blocked ${fmt(kd.blocked)} · out of reach from the floor ${fmt(kd.beyond)} · seen from within ${(s.range_m/2).toFixed(1)} m and still gappy ${fmt(kd.limit)} m². `+
  `The places on "Where to go" deal with the first three.</div></div>`+
  `<div class="box"><h3>Not in the numbers: presumed &amp; unseen</h3>${hid}`+
  `<div class="mut" style="margin-top:6px">Wall cells without points between the floor and the top of the wall seen above them. "Presumed wall": an obstacle stands within 1 m in front (could also hide a window or recess). Openings: a ray passed through.</div></div>`+
  `<div class="note" id="qnote">The switches change this tab only. The places on "Where to go" use the tool's setting: ${s.things_counted?'everything inside':'building only'}, ${tolLbl}.</div>`+
  `<details><summary>How surfaces are sorted</summary>`+
  `<p>Every ${gCm} cm patch gets a plane from its points and its neighbours, its signed normal, its height above the local floor, and its neighbours' classes.</p>`+
  `<p><b>Walls</b>: flat and vertical (a cupboard front counts as wall). <b>Floor</b>: flat, upward-facing, within 0.3 m of local floor. <b>Ceiling</b>: flat, downward-facing, above sensor height. <b>Tilted</b>: coherent indoor tilted sheets (≥ 1 m²). <b>Edges and corners</b>: wall–floor, wall–ceiling, or wall–wall junctions.</p>`+
  `<p><b>Table tops and shelves</b>: flat horizontal surfaces at mid-height. <b>Clutter</b>: not flat and not an edge (chairs, plants, cables, lamps).</p>`+
  `<p><b>Outside</b>: failing surface only viewable from outdoor/window space (no floor or no overhead ceiling on indoor scans).</p>`+
  `<p>A patch meets ${sCm} cm when at most the chosen fraction of its ${nCells} ${sCm} cm cells has no point. The same rule decides the finer and coarser levels in the legend.</p></details>`;
}

// Delegated listeners attached ONCE on #pQ so switching passes never duplicates them
$('pQ').addEventListener('change',e=>{const t=e.target, d=t.dataset;
 if(d.c) V.count[d.c]=t.checked; else if(d.s) V.show[d.s]=t.checked; else if(d.o) V.ov[d.o]=t.checked; else if(d.w) V.walk=t.checked;
 keepV(); sync2DMapLayers(); renderQ();});
$('pQ').addEventListener('click',e=>{const b=e.target.closest('[data-t]'); if(b){V.tol=+b.dataset.t; keepV(); renderQ();}
 if(e.target.id==='qreset'){V.tol=DEF0.tol; V.count=Object.assign({},DEF0.count); keepV(); renderQ();}});

function statsQ(){
 const s=S(), qa=QA(), t=V.tol, ks=qa.ks;
 const tolLbl=qa.tool_tol===0?'0 gaps':`${qa.tool_tol} empty cell${qa.tool_tol>1?'s':''} allowed`;
 const nCells=(qa.n_side||4)*(qa.n_side||4), gCm=qa.g_cm||+(400*s.s_req_m).toFixed(1), sCm=+(100*s.s_req_m).toFixed(1);
 let A=0, M=0;
 for(const r of qa.rows){
  const lv=r.lv[t], met=lv.slice(0,ks+1).reduce((a,b)=>a+b,0);
  $('m-'+r.key).textContent=fmt(r.m2); $('p-'+r.key).textContent=r.m2>0?Math.round(100*met/r.m2)+'%':'–';
  $('b-'+r.key).innerHTML=lv.map((v,i)=>`<div style="flex:${v};background:${qa.lcol[i]}" title="${qa.lab[i]}: ${fmt(v)} m²"></div>`).join('');
  $('r-'+r.key).classList.toggle('off',!V.count[r.key]); $('r-'+r.key).classList.toggle('zero',r.m2===0);
  if(V.count[r.key]){A+=r.m2; M+=met;}
 }
 $('m-tot').textContent=fmt(A); $('p-tot').textContent=A>0?Math.round(100*M/A)+'%':'–';
 $('qpct').textContent=A>0?(100*M/A).toFixed(1)+'%':'–';
 $('qof').textContent=`of ${fmt(A)} m² counted surface meets ${sCm} cm`;
 const same=V.tol===DEF0.tol&&qa.rows.every(r=>V.count[r.key]===DEF0.count[r.key]);
 $('qtool').innerHTML=same?`The tool's setting: ${s.things_counted?'everything inside':'building only'}, ${tolLbl}.`:
  `The tool's setting gives ${(+s.met_pct).toFixed(1)}%. <button class="linkbtn" id="qreset">Back to it</button>`;
 for(const b of $('tol').children) b.className=+b.dataset.t===t?'on':'';
 const E=[5,14,2].slice(0,t), tt=qa.tool_tol;
 $('tolgrid').innerHTML=[...Array(16).keys()].map(i=>`<i class="${E.includes(i)?'e':''}"></i>`).join('');
 $('toltxt').innerHTML=(t===0?`A ${gCm} cm patch meets ${sCm} cm only when every one of its ${nCells} ${sCm} cm cells holds a point (0 gaps, guaranteeing every point is within ${(sCm*Math.SQRT2).toFixed(1)} cm of a sample).`:
  `A ${gCm} cm patch meets ${sCm} cm when at most ${t} of ${nCells} (or equivalent fill share) ${sCm} cm cells ${t===1?'has':'have'} no point.`)+
  ` ${t===tt?'This is the tool’s setting.':t<tt?`Stricter than the tool, which allows ${tt}.`:`More lenient than the tool, which allows ${tt}.`}`+
  ` It changes the shares above and below and the colours on the map.`;
 for(const i of $('pQ').querySelectorAll('input')){const d=i.dataset; i.checked=d.c?!!V.count[d.c]:d.s?!!V.show[d.s]:d.o?!!V.ov[d.o]:!!V.walk;}
}

async function ensureQ(){
 const idx=curPass;
 if(QLCache[idx]||qerr||QBusy[idx]) return renderQ();
 QBusy[idx]=true;
 try{
  const qa=D.passes[idx].qa;
  const bin=Uint8Array.from(atob(qa.b64),c=>c.charCodeAt(0));
  const buf=await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer();
  const n=qa.w*qa.h, R=qa.rows.length;
  QLCache[idx]={lay:new Uint16Array(buf,0,R*n),ov:new Uint8Array(buf,R*n*2,n)};
 }catch(e){qerr=e; if($('qnote')) $('qnote').textContent='This browser cannot draw the quality layers (it lacks DecompressionStream); the numbers are still right.';}
 QBusy[idx]=false; renderQ();
}

const OVB={things:1,under:2,behind:4,unseen:8,open:16}, OVC=D.hidcol;
function renderQ(){
 statsQ();
 const QL=QLCache[curPass], qa=QA();
 if(!QL) return;
 const w=qa.w, h=qa.h, n=w*h, R=qa.rows.length, sh=3*V.tol, on=qa.rows.map(r=>!!V.show[r.key]), L=qa.lrgb;
 const under=['things','under'].filter(k=>V.ov[k]), over=['open','unseen','behind'].filter(k=>V.ov[k]);
 const cv=document.createElement('canvas'); cv.width=w; cv.height=h;
 const ctx=cv.getContext('2d'), im=ctx.createImageData(w,h), p=im.data;
 for(let i=0;i<n;i++){
  let c=0; for(let r=0;r<R;r++) if(on[r]){const v=(QL.lay[r*n+i]>>sh)&7; if(v>c) c=v;}
  let col=c?L[c-1]:null; const o=QL.ov[i];
  if(o){if(!c) for(const k of under) if(o&OVB[k]) col=OVC[k]; for(const k of over) if(o&OVB[k]) col=OVC[k];}
  if(col){const j=i<<2; p[j]=col[0]; p[j+1]=col[1]; p[j+2]=col[2]; p[j+3]=255;}
 }
 ctx.putImageData(im,0,0); $('imgq').setAttribute('href',cv.toDataURL());
}

// ---------- Tab 2: Rescans Evaluation Panel ----------
function drawValChart(){
 const T=D.targeted, Sv=D.sel;
 const rows=T.actions.map(a=>({
  lbl:a.label,
  pct:a.fixed_pct,
  sub:`${a.fixed_m2.toFixed(1)} / ${a.target_area_m2.toFixed(1)} m²`,
  col:'#0284c7',
  predPct:100*a.predicted_gain_m2/Math.max(a.target_area_m2,1e-9),
 }));
 const nAct=rows.length;
 rows.push(
  {lbl:'Predicted fixable (along walk)', pct:Sv.predicted.pct, sub:`${Sv.predicted.fixed_m2.toFixed(1)} / ${Sv.predicted.area_m2.toFixed(1)} m²`, col:'#0d9488'},
  {lbl:'Not predicted (within 6 m)', pct:Sv.not_predicted_6m.pct, sub:`${Sv.not_predicted_6m.fixed_m2.toFixed(1)} / ${Sv.not_predicted_6m.area_m2.toFixed(1)} m²`, col:'#94a3b8'},
  {lbl:'Elsewhere in building', pct:Sv.elsewhere.pct, sub:`${Sv.elsewhere.fixed_m2.toFixed(1)} / ${Sv.elsewhere.area_m2.toFixed(1)} m²`, col:'#cbd5e1'},
 );
 const W=440, L=168, R=106, top=8, rh=29, bw=W-L-R;
 let s='';
 for(const g of [0,25,50,75,100]){
  const x=L+(g/100)*bw;
  s+=`<line x1="${x}" y1="${top}" x2="${x}" y2="${top+rows.length*rh-4}" stroke="currentColor" opacity="${g===0?.24:.1}"/>`;
  s+=`<text x="${x}" y="${top+rows.length*rh+10}" text-anchor="middle" font-size="9.5" fill="currentColor" opacity=".6">${g}%</text>`;
 }
 rows.forEach((r,i)=>{
  const y=top+i*rh, w=Math.max(1.5,(r.pct/100)*bw), hi=i<=nAct;
  if(i===nAct&&nAct>0) s+=`<line x1="0" y1="${y-3}" x2="${W}" y2="${y-3}" stroke="currentColor" opacity=".12" stroke-dasharray="3 3"/>`;
  s+=`<text x="${L-6}" y="${y+13}" text-anchor="end" font-size="10.8" font-weight="${hi?600:400}" fill="currentColor" opacity="${hi?.92:.7}">${r.lbl}</text>`;
  s+=`<rect x="${L}" y="${y+3}" width="${bw}" height="14" rx="3" fill="currentColor" opacity=".07"/>`;
  s+=`<rect x="${L}" y="${y+3}" width="${w.toFixed(1)}" height="14" rx="3" fill="${r.col}" opacity="${curPass===1?1:.38}"/>`;
  if(r.predPct!=null){
   const px=L+(Math.min(100,r.predPct)/100)*bw;
   s+=`<line x1="${px.toFixed(1)}" y1="${y+1}" x2="${px.toFixed(1)}" y2="${y+19}" stroke="#e67310" stroke-width="2"/>`;
  }
  s+=`<text x="${L+bw+6}" y="${y+13.5}" font-size="10.5" font-weight="${hi?700:500}" fill="currentColor" opacity="${hi?.95:.72}">${r.pct.toFixed(1)}% <tspan font-weight="400" opacity=".7">(${r.sub.split(' ')[0]} m²)</tspan></text>`;
 });
 $('valsvg').setAttribute('viewBox',`0 0 ${W} ${top+rows.length*rh+16}`);
 $('valsvg').innerHTML=s;
 $('valhd').textContent=T.stop_ids.length?`Action Validation (${T.label}) & Selectivity`:'Rescan Selectivity';
 $('valnote').textContent=`${T.combined.fixed_m2.toFixed(1)} / ${T.combined.area_m2.toFixed(1)} m² fixed (${T.combined.pct}%)${nAct?' · orange ticks = predicted':''}`;
}

function drawCDF(){
 const sc=D.cdfs[cdfScope], xs=D.cdfs.levels_cm;
 const W=440, H=184, L=40, R=18, top=22, B=28, pw=W-L-R, ph=H-top-B;
 const X=cm=>L+(cm/20)*pw, Y=pct=>top+(1-pct/100)*ph;
 let s=`<defs><clipPath id="cdfclip"><rect x="${L}" y="${top}" width="${pw}" height="${ph}"/></clipPath></defs>`;
 for(const y of [0,20,40,60,80,100]){
  const yy=Y(y);
  s+=`<line x1="${L}" y1="${yy}" x2="${W-R}" y2="${yy}" stroke="currentColor" opacity="${y===100?.26:.11}"/>`;
  s+=`<text x="${L-6}" y="${yy+3.5}" text-anchor="end" font-size="9.5" fill="currentColor" opacity=".66">${y}%</text>`;
 }
 for(const x of [0,2.5,5,10,15,20]){
  const xx=X(x);
  s+=`<line x1="${xx}" y1="${top}" x2="${xx}" y2="${H-B}" stroke="currentColor" opacity=".09"/>`;
  s+=`<text x="${xx}" y="${H-B+13}" text-anchor="middle" font-size="9.5" fill="currentColor" opacity=".66">${x}</text>`;
 }
 const x5=X(5);
 s+=`<line x1="${x5}" y1="${top}" x2="${x5}" y2="${H-B}" stroke="currentColor" stroke-dasharray="5 3" opacity=".55"/>`;
 s+=`<text x="${x5}" y="${top-6}" text-anchor="middle" font-size="9.5" font-weight="700" fill="currentColor" opacity=".82">5 cm req (0-gap)</text>`;

 const curves=[
  {arr:sc.before, col:'var(--p1)', on:curPass===0},
  {arr:sc.after,  col:'var(--p2)', on:curPass===1},
 ];
 const polyPts=[...xs.map((x,i)=>`${X(x).toFixed(1)},${Y(sc.after[i]).toFixed(1)}`),
  ...xs.slice().reverse().map((x,i)=>`${X(x).toFixed(1)},${Y(sc.before[xs.length-1-i]).toFixed(1)}`)].join(' ');
 s+=`<polygon clip-path="url(#cdfclip)" points="${polyPts}" fill="var(--p2)" opacity=".12"/>`;

 const order=[0,1].sort((a,b)=>(curves[a].on)-(curves[b].on));
 for(const ci of order){
  const c=curves[ci];
  const pts=xs.map((x,i)=>`${X(x).toFixed(1)},${Y(c.arr[i]).toFixed(1)}`).join(' ');
  s+=`<polyline clip-path="url(#cdfclip)" points="${pts}" fill="none" stroke="${c.col}" stroke-width="${c.on?3:1.8}" stroke-dasharray="${ci===0&&!c.on?'4 3':'none'}" opacity="${c.on?1:.65}" stroke-linejoin="round"/>`;
  xs.forEach((x,i)=>{
   const r=(x===5)?(c.on?4.8:3.4):(c.on?3.2:2.3);
   s+=`<circle cx="${X(x).toFixed(1)}" cy="${Y(c.arr[i]).toFixed(1)}" r="${r}" fill="${c.col}" stroke="var(--card)" stroke-width="1.4"/>`;
  });
 }
 const b5=sc.before[1], a5=sc.after[1], d5=(a5-b5).toFixed(1);
 const bx=X(10.8), by=Y(58), bw2=W-R-bx-4, bh2=46;
 s+=`<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw2.toFixed(1)}" height="${bh2}" rx="5" fill="var(--card)" fill-opacity=".92" stroke="var(--line)" stroke-width="1"/>`;
 s+=`<text x="${(bx+8).toFixed(1)}" y="${(by+13).toFixed(1)}" font-size="9.2" font-weight="600" fill="currentColor" opacity=".68">At 5 cm requirement:</text>`;
 s+=`<text x="${(bx+8).toFixed(1)}" y="${(by+27).toFixed(1)}" font-size="10.8" font-weight="700" fill="var(--p2)">After: ${a5.toFixed(1)}% (+${d5} pp)</text>`;
 s+=`<text x="${(bx+8).toFixed(1)}" y="${(by+40).toFixed(1)}" font-size="10.2" font-weight="600" fill="var(--p1)">Before: ${b5.toFixed(1)}%</text>`;
 s+=`<text x="${L+pw/2}" y="${H-2}" text-anchor="middle" font-size="9.5" fill="currentColor" opacity=".66">Strict 0-gap spacing achieved [cm] · ${sc.label} (${sc.after_m2} m²)</text>`;
 $('cdf').setAttribute('viewBox',`0 0 ${W} ${H}`);
 $('cdf').innerHTML=s;
 $('cdfleg').innerHTML=
  `<span style="${curPass===0?'font-weight:700;color:var(--ink)':''}"><i style="background:var(--p1);height:${curPass===0?4:2}px"></i>Before: ${b5.toFixed(1)}% ≤5 cm (${sc.before[0].toFixed(1)}% ≤2.5 cm)</span>`+
  `<span style="${curPass===1?'font-weight:700;color:var(--ink)':''}"><i style="background:var(--p2);height:${curPass===1?4:2}px"></i>After: ${a5.toFixed(1)}% ≤5 cm (${sc.after[0].toFixed(1)}% ≤2.5 cm)</span>`;
}
$('cdfscope').onclick=e=>{
 const b=e.target.closest('[data-s]'); if(!b) return;
 cdfScope=b.dataset.s;
 for(const x of $('cdfscope').children) x.classList.toggle('on',x.dataset.s===cdfScope);
 drawCDF();
};

function renderRescanPanel(){
 const p=P(), p0=D.passes[0], p1=D.passes[1], sc=p.s, T=D.targeted;
 const dPct=(p1.s.met_pct-p0.s.met_pct).toFixed(1);
 const dMet=(p1.s.met_m2-p0.s.met_m2).toFixed(1);
 $('rtiles').innerHTML=
  `<div class="tile"><b style="color:${PCOLS[curPass]}">${sc.met_pct.toFixed(1)}%</b><span>Building ≤5 cm (${sc.met_m2} / ${sc.surface_m2} m²)${curPass?` · <strong style="color:var(--ok)">+${dPct} pp / +${dMet} m²</strong>`:''}</span></div>`+
  `<div class="tile"><b>${curPass?`${T.combined.pct}% fixed`:`+${T.predicted_gain_m2} m²`}</b><span>${curPass?`${T.label}: ${T.combined.fixed_m2.toFixed(1)} / ${T.combined.area_m2.toFixed(1)} m² (${T.achieved_vs_predicted_pct}% of pred)`:`predicted on ${T.label} (${T.combined.area_m2.toFixed(1)} m² target)`}</span></div>`+
  `<div class="tile"><b>${curPass?`+${p.walk_m} m`:`${p.walk_m} m`}</b><span>${curPass?`rescan (${(p.duration_s/60).toFixed(1)} min) · ${p.walk_cum_m} m total`:`initial walk (${(p.duration_s/60).toFixed(1)} min)`}</span></div>`+
  `<div class="tile"><b>${sc.priority_actions}</b><span>${curPass?`priority left (${T.label} cleared; ${sc.actions} total)`:`priority stops (${sc.actions} total · +${sc.priority_gain_m2} m²)`}</span></div>`;

 const actSummary=T.actions.map(a=>`#${a.id}: ${a.fixed_pct}%`).join(', ');
 $('rdone').innerHTML=
  `<div class="doneban"><b>✓ Baseline ${T.label} cleared by the ${(p1.duration_s/60).toFixed(1)} min rescan (${D.second})</b>`+
  `Fixed <strong>${T.combined.fixed_m2.toFixed(1)} of ${T.combined.area_m2.toFixed(1)} m²</strong> (${T.combined.pct}%${actSummary?`; ${actSummary}`:''}) and revealed <strong>+${D.diff.new_met_m2} m²</strong> of new passing stairwell surface.`+
  `<div class="qacts"><button id="qaDiff">2D Diff (Corridor)</button><button id="qa3D">Open 3D Diff</button><button id="qaPlan">Go to Where to go →</button></div></div>`;
 $('qaDiff').onclick=()=>{setPass(1); setResView('diff'); animTo(focusRescanView());};
 $('qa3D').onclick=()=>{setPass(1); setResView('3d');};
 $('qaPlan').onclick=()=>{setPass(1); setTab(0);};

 drawValChart();
 drawCDF();

 $('tblpass').textContent=curPass?'Before → After (+Rescan)':'Initial scan (Before)';
 $('gtbl').innerHTML=`<thead><tr><th>Building surface</th><th>Before</th><th>After</th><th>Δ Passing</th></tr></thead><tbody>`+
  D.cls_rows.map(r=>`<tr><td>${r.name}</td><td>${r.b_pct.toFixed(1)}% <span style="opacity:.65">(${r.b_m2})</span></td>`+
   `<td class="hi">${r.a_pct.toFixed(1)}% <span style="opacity:.65;font-weight:400">(${r.a_m2})</span></td>`+
   `<td class="${r.d_met>0?'pos':''}">${r.d_met>=0?'+':''}${r.d_met.toFixed(1)} m²</td></tr>`).join('')+
  `<tr><td class="hi">All building</td><td class="hi">${p0.s.met_pct.toFixed(1)}% (${p0.s.surface_m2})</td>`+
   `<td class="hi">${p1.s.met_pct.toFixed(1)}% (${p1.s.surface_m2})</td>`+
   `<td class="pos">+${dMet} m²</td></tr>`+
  `<tr class="mut"><td>Furniture &amp; clutter (excl.)</td><td>${p0.s.things_met_pct.toFixed(1)}% (${p0.s.things_m2})</td>`+
   `<td>${p1.s.things_met_pct.toFixed(1)}% (${p1.s.things_m2})</td>`+
   `<td>+${(p1.s.things_m2*p1.s.things_met_pct/100 - p0.s.things_m2*p0.s.things_met_pct/100).toFixed(1)} m²</td></tr></tbody>`;

 const rate=x=>x.fixed_m2/Math.max(x.area_m2,1e-9), so=D.reg.surface_offset;
 const ratio=(rate(D.sel.predicted)/Math.max(rate(D.sel.not_predicted_6m),1e-4)).toFixed(0);
 $('facts').innerHTML=
  `<div><b>${so.n_patches?`Both scans agree to ${so.median_cm} cm (median)`:`ICP fitness ${D.reg.fitness}`}</b>`+
   (so.n_patches?`90% within ${so.p90_cm} cm, on ${so.n_patches.toLocaleString()} flat patches seen well in both. ICP fitness ${D.reg.fitness}; `:'')+
   `RMSE ${D.reg.rmse_cm} cm between clouds thinned to 10 cm · tilt ${D.reg.tilt_deg}° · ${D.reg.rotation_deg}° yaw · ${D.reg.shift_m} m shift · dz ${D.reg.dz_m>=0?'+':''}${D.reg.dz_m} m</div>`+
  `<div><b>${D.sel.predicted.pct}% vs. ${D.sel.not_predicted_6m.pct}% nearby (${ratio}×)</b>Predicted fixable vs. non-predicted within 6 m (${D.sel.elsewhere.pct}% elsewhere)</div>`+
  `<div><b>${D.store.patches_first.toLocaleString()} + ${D.store.patches_second.toLocaleString()} → ${D.store.patches_merged.toLocaleString()}</b>Zero-point-retention PatchStore merge</div>`+
  `<div><b>${D.diff.fixed_by_rescan_m2} m² fixed + ${D.diff.new_met_m2} m² newly revealed</b>"Stand closer" deficit ${p0.s.deficit_by_kind.closer} → ${p1.s.deficit_by_kind.closer} m² (−${(p0.s.deficit_by_kind.closer-p1.s.deficit_by_kind.closer).toFixed(1)} m²)</div>`;

 const clsTxt=a=>Object.entries(a.by_class||{}).map(([k,v])=>`${k} ${v.fixed_m2.toFixed(1)}/${v.area_m2.toFixed(1)} m² (${v.pct}%)`).join(' · ');
 $('closedbox').innerHTML=
  `<b>Rescan scope (locked rooms):</b> Only the accessible stairwell corridor around <b>${T.label}</b> was rescanned (${p1.walk_m} m, ${(p1.duration_s/60).toFixed(1)} min) because room keys were unavailable; remaining priority spots inside locked rooms and the out-of-scope glass-door hallway were not entered.`;
 $('gtnote').innerHTML=
  (T.actions.length?`<b>Per-class capture on ${T.label}:</b> `+T.actions.map(a=>`#${a.id} fixed ${clsTxt(a)}`).join('; ')+'. '+
   `${T.rescan_alone_m2} of the ${T.combined.fixed_m2.toFixed(1)} m² fixed pass from the rescan's points alone. `:'')+
  `Total passing building surface rose by <b>+${dMet} m²</b> (+${D.diff.new_met_m2} m² newly revealed and passing, +${D.diff.fixed_by_rescan_m2} m² failing before and fixed, ${(dMet-D.diff.new_met_m2-D.diff.fixed_by_rescan_m2).toFixed(1).replace('-','−')} m² lost in the merge; total deficit ${p0.s.deficit_m2} → ${p1.s.deficit_m2} m²).`;
}

// ---------- Rescan Viewport Switch (2D Diff / 2D Plan / 3D WebGL) ----------
function setResView(m){
 resView=m;
 $('viewsw').classList.toggle('dark',m==='3d');
 for(const b of $('viewsw').children) b.classList.toggle('on',b.dataset.v===m);
 const is3=(tab===2&&m==='3d');
 $('v2d').style.display=is3?'none':'';
 $('v3d').style.display=is3?'':'none';
 if(is3){init3D();}
 else {sync2DMapLayers(); renderLeg(); drawPlan(); reflow();}
}
$('viewsw').onclick=e=>{const b=e.target.closest('[data-v]'); if(b) setResView(b.dataset.v);};

// ---------- 3D WebGL Viewer (Real building patches + separate ribbon walks) ----------
let gl, pPt, pLn, trBufs=[], stBuf=null, ptMain, ptCeil, ptFurn, mode3='diff', grid3=null;
const C0=D.v3d.corridor, B0=D.v3d.center, E0=D.v3d.end_focus;
let cam={tx:C0[0],ty:C0[1]-1.5,tz:C0[2],yaw:-0.55,pitch:0.68,dist:18.0};
let hud3Open=window.innerWidth>=960;
const syncH3=()=>{$('hud3').classList.toggle('col',!hud3Open); $('h3arr').textContent=hud3Open?'▾':'▸'; if(glReady&&tab===2&&resView==='3d') render3D();};
$('h3tog').onclick=e=>{e.stopPropagation(); hud3Open=!hud3Open; syncH3();};
syncH3();

async function decode3D(){
 if(glData) return glData;
 const V3=D.v3d;
 const bin=Uint8Array.from(atob(V3.b64),c=>c.charCodeAt(0));
 const buf=await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer();
 const nb=V3.nb, nt=V3.nt, o=V3.o, sc=V3.sc;
 let off=0;
 const qb=new Uint16Array(buf,off,nb*3); off+=nb*6;
 const st=new Uint8Array(buf,off,nb); off+=nb;
 const cls=new Uint8Array(buf,off,nb); off+=nb;
 const sp1=new Uint8Array(buf,off,nb); off+=nb;
 const sp2=new Uint8Array(buf,off,nb); off+=nb;
 const qt=new Uint16Array(buf,off,nt*3);
 const pb=new Float32Array(nb*3);
 for(let i=0;i<nb;i++){pb[i*3]=o[0]+qb[i*3]*sc; pb[i*3+1]=o[1]+qb[i*3+1]*sc; pb[i*3+2]=o[2]+qb[i*3+2]*sc;}
 const pt=new Float32Array(nt*3);
 for(let i=0;i<nt;i++){pt[i*3]=o[0]+qt[i*3]*sc; pt[i*3+1]=o[1]+qt[i*3+1]*sc; pt[i*3+2]=o[2]+qt[i*3+2]*sc;}
 glData={pb,st,cls,sp1,sp2,pt,nb,nt};
 return glData;
}

async function init3D(){
 if(glReady){update3DColors(); render3D(); return;}
 if(glBusy) return;
 glBusy=true;
 const G=await decode3D();
 const canvas=$('gl'); gl=canvas.getContext('webgl',{antialias:true,alpha:false});
 if(!gl){glBusy=false; return;}
 const mkP=(vs,fs)=>{const p=gl.createProgram(); for(const [t,s] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
  const sh=gl.createShader(t); gl.shaderSource(sh,s); gl.compileShader(sh); gl.attachShader(p,sh);} gl.linkProgram(p); return p;};
 pPt=mkP(`attribute vec3 aPos,aCol; uniform mat4 uMVP; uniform float uSize; varying vec3 vCol; void main(){if(aCol.r<0.0){gl_Position=vec4(2.0,2.0,2.0,1.0); gl_PointSize=0.0; return;} gl_Position=uMVP*vec4(aPos,1.0); gl_PointSize=uSize; vCol=aCol;}`,
  `precision mediump float; varying vec3 vCol; void main(){vec2 c=gl_PointCoord-0.5; if(dot(c,c)>0.25) discard; gl_FragColor=vec4(vCol,1.0);}`);
 pLn=mkP(`attribute vec3 aPos; uniform mat4 uMVP; void main(){gl_Position=uMVP*vec4(aPos,1.0);}`,
  `precision mediump float; uniform vec4 uCol; void main(){gl_FragColor=uCol;}`);
 const mkB=a=>{const b=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,b); gl.bufferData(gl.ARRAY_BUFFER,a instanceof Float32Array?a:new Float32Array(a),gl.STATIC_DRAW); return b;};

 const idxM=[], idxC=[];
 for(let i=0;i<G.nb;i++) (G.cls[i]===2?idxC:idxM).push(i);
 const mkSub=idxs=>{const p=new Float32Array(idxs.length*3);
  for(let j=0;j<idxs.length;j++){const i=idxs[j]; p[j*3]=G.pb[i*3]; p[j*3+1]=G.pb[i*3+1]; p[j*3+2]=G.pb[i*3+2];}
  return {idxs,posBuf:mkB(p),colBuf:gl.createBuffer(),count:idxs.length};};
 ptMain=mkSub(idxM); ptCeil=mkSub(idxC);
 const fc=new Float32Array(G.nt*3);
 for(let i=0;i<G.nt;i++){fc[i*3]=0.62; fc[i*3+1]=0.54; fc[i*3+2]=0.44;}
 ptFurn={posBuf:mkB(G.pt),colBuf:mkB(fc),count:G.nt};

 const V3=D.v3d;
 const mkRib=(arr,hw)=>{const v=[];
  for(let i=0;i+5<arr.length;i+=3){
   const x0=arr[i],y0=arr[i+1],z0=arr[i+2],x1=arr[i+3],y1=arr[i+4],z1=arr[i+5];
   const dx=x1-x0,dy=y1-y0,dl=Math.hypot(dx,dy); if(dl<1e-4||dl>1.5) continue;
   const rx=-dy/dl*hw, ry=dx/dl*hw;
   v.push(x0-rx,y0-ry,z0, x0+rx,y0+ry,z0, x1+rx,y1+ry,z1, x0-rx,y0-ry,z0, x1+rx,y1+ry,z1, x1-rx,y1-ry,z1);
   v.push(x0,y0,z0-hw, x0,y0,z0+hw, x1,y1,z1+hw, x0,y0,z0-hw, x1,y1,z1+hw, x1,y1,z1-hw);
  } return {buf:mkB(v),count:v.length/3,tris:true};};
 trBufs=[
  {wide:mkRib(V3.tr1,0.08), thin:mkRib(V3.tr1,0.042)},
  {wide:mkRib(V3.tr2,0.09), thin:mkRib(V3.tr2,0.048)},
 ];
 {const sl=V3.stops, p=new Float32Array(sl.length*3), c=new Float32Array(sl.length*3), dk=new Float32Array(sl.length*3);
  for(let i=0;i<sl.length;i++){p[i*3]=sl[i][0]; p[i*3+1]=sl[i][1]; p[i*3+2]=sl[i][2]+0.08;
   c[i*3]=0.99; c[i*3+1]=0.88; c[i*3+2]=0.28; dk[i*3]=0.06; dk[i*3+1]=0.09; dk[i*3+2]=0.14;}
  stBuf={pos:mkB(p),col:mkB(c),dk:mkB(dk),count:sl.length};}

 {const g=V3.grid, thin=[], bold=[];
  for(let x=g.x0;x<=g.x1;x++) ((x-g.x0)%5===0?bold:thin).push(x,g.y0,g.z,x,g.y1,g.z);
  for(let y=g.y0;y<=g.y1;y++) ((y-g.y0)%5===0?bold:thin).push(g.x0,y,g.z,g.x1,y,g.z);
  grid3={thin:{buf:mkB(thin),count:thin.length/3},bold:{buf:mkB(bold),count:bold.length/3},...g};}

 $('m3').onclick=e=>{const b=e.target.closest('[data-m]'); if(!b) return; mode3=b.dataset.m;
  for(const x of $('m3').children) x.classList.toggle('on',x.dataset.m===mode3); update3DColors(); render3D();};
 for(const id of ['tCeil','tFurn','tTr']) $(id).onchange=render3D;
 const setCamBtn=id=>{for(const b of $('camrow').children) b.classList.toggle('on',b.id===id);};
 const scCam=(id,tx,ty,tz,yaw,pitch,dist)=>{cam={tx,ty,tz,yaw,pitch,dist}; setCamBtn(id); render3D();};
 $('cCor').onclick=()=>scCam('cCor',C0[0],C0[1]-1.5,C0[2],-0.55,0.68,18.0);
 $('cIso').onclick=()=>scCam('cIso',B0[0],B0[1],B0[2]-0.5,-0.52,0.78,52.0);
 $('cTop').onclick=()=>scCam('cTop',B0[0],B0[1],B0[2],0,1.52,58.0);
 $('cEnd').onclick=()=>scCam('cEnd',E0[0],E0[1],E0[2],-2.25,0.42,10.5);

 let dg=null;
 canvas.addEventListener('contextmenu',e=>e.preventDefault());
 canvas.addEventListener('pointerdown',e=>{dg={x:e.clientX,y:e.clientY,pan:e.button===2||e.shiftKey,cam:{...cam}}; canvas.classList.add('drag'); canvas.setPointerCapture(e.pointerId);});
 canvas.addEventListener('pointermove',e=>{
  if(!dg) return; const dx=e.clientX-dg.x, dy=e.clientY-dg.y;
  if(Math.hypot(dx,dy)>3) setCamBtn('');
  if(dg.pan){const sc=dg.cam.dist*0.0018, cy=Math.cos(dg.cam.yaw), sy=Math.sin(dg.cam.yaw);
   cam.tx=dg.cam.tx+(dx*sy-dy*cy)*sc; cam.ty=dg.cam.ty+(-dx*cy-dy*sy)*sc;}
  else{cam.yaw=dg.cam.yaw-dx*0.007; cam.pitch=Math.max(0.06,Math.min(1.54,dg.cam.pitch+dy*0.007));}
  render3D();
 });
 canvas.addEventListener('pointerup',()=>{dg=null; canvas.classList.remove('drag');});
 canvas.addEventListener('wheel',e=>{e.preventDefault(); cam.dist=Math.max(3,Math.min(110,cam.dist*Math.exp(e.deltaY*0.0012))); render3D();},{passive:false});

 glReady=true; glBusy=false;
 update3DColors(); render3D();
}

const C3={0:[0.08,0.72,0.65], 1:[0.22,0.74,0.97], 2:[0.75,0.52,0.99], miss:[0.94,0.27,0.14]};
const SP3=[[0.055,0.455,0.565],[0.078,0.722,0.651],[0.973,0.792,0.212],[0.941,0.486,0.094],[0.839,0.188,0.118]];
const css3=c=>`rgb(${c.map(v=>Math.round(255*v)).join(',')})`;

function update3DColors(){
 if(!glReady||!glData) return;
 const G=glData;
 for(const sub of [ptMain,ptCeil]){
  const col=new Float32Array(sub.count*3);
  for(let j=0;j<sub.count;j++){
   const i=sub.idxs[j], st=G.st[i];
   let c=null;
   if(curPass===0 && (st===2||st===4)){
    col[j*3]=-1; col[j*3+1]=-1; col[j*3+2]=-1; continue;
   }
   if(mode3==='sp'){const sp=curPass===0?G.sp1[i]:G.sp2[i]; c=SP3[Math.min(4,sp)];}
   else if(mode3==='bin'){const met=curPass===0?(st===0):(st<=2); c=met?C3[0]:C3.miss;}
   else {if(curPass===0) c=(st===0)?C3[0]:C3.miss; else c=(st===0)?C3[0]:(st===1?C3[1]:(st===2?C3[2]:C3.miss));}
   const sh=G.cls[i]===1?0.84:(G.cls[i]===4?1.08:1.0);
   col[j*3]=Math.min(1,c[0]*sh); col[j*3+1]=Math.min(1,c[1]*sh); col[j*3+2]=Math.min(1,c[2]*sh);
  }
  gl.bindBuffer(gl.ARRAY_BUFFER,sub.colBuf); gl.bufferData(gl.ARRAY_BUFFER,col,gl.STATIC_DRAW);
 }
 const p=P();
 if(mode3==='sp'){
  $('leg3').innerHTML=D.llab.map((lb,i)=>`<div><i style="background:${D.lcol[i]}"></i>${lb}${i<=1?' (meets ≤5 cm)':' (fails)'}</div>`).join('');
 } else if(mode3==='bin'){
  $('leg3').innerHTML=
   `<div><i style="background:${css3(C3[0])}"></i>Meets ≤5 cm (${p.s.met_pct}%)</div>`+
   `<div><i style="background:${css3(C3.miss)}"></i>Fails &gt;5 cm (${(100-p.s.met_pct).toFixed(1)}%)</div>`;
 } else {
  $('leg3').innerHTML=
   `<div><i style="background:${css3(C3[0])}"></i>Pass 1 covered (${D.diff.pass1_met_m2} m²)</div>`+
   (curPass?`<div><i style="background:${css3(C3[1])}"></i>Fixed by rescan (${D.diff.fixed_by_rescan_m2} m²)</div>`+
    `<div><i style="background:${css3(C3[2])}"></i>Newly revealed &amp; covered (${D.diff.new_met_m2} m²)</div>`:'')+
   `<div><i style="background:${css3(C3.miss)}"></i>Failing &gt;5 cm</div>`;
 }
 $('leg3').innerHTML+=
  `<div><i style="background:#fde047;height:4px"></i>${curPass?`Rescan walk: +${p.walk_m} m`:`Pass 1 walk: ${p.walk_m} m`}</div>`+
  (curPass?`<div><i style="background:#cbd5e1;height:3px"></i>Earlier Pass 1 walk (${D.passes[0].walk_m} m)</div>`:'')+
  (D.v3d.stops.length?`<div><i style="background:#fde047;border-radius:50%;border:1.5px solid #0f172a"></i>Targeted stops (${D.targeted.label})</div>`:'')+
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
 if(!glReady||tab!==2||resView!=='3d') return;
 const canvas=$('gl'), dpr=Math.min(window.devicePixelRatio||1,2);
 const w=Math.floor(canvas.clientWidth*dpr), h=Math.floor(canvas.clientHeight*dpr);
 if(!w||!h) return;
 if(canvas.width!==w||canvas.height!==h){canvas.width=w; canvas.height=h;}
 gl.viewport(0,0,w,h); gl.clearColor(0.06,0.075,0.10,1); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
 const ex=cam.tx+cam.dist*Math.cos(cam.pitch)*Math.cos(cam.yaw), ey=cam.ty+cam.dist*Math.cos(cam.pitch)*Math.sin(cam.yaw), ez=cam.tz+cam.dist*Math.sin(cam.pitch);
 const mvp=mul4(persp(0.75,w/Math.max(h,1),0.2,180), lookAt(ex,ey,ez,cam.tx,cam.ty,cam.tz));
 const dp=(sub,sz)=>{gl.useProgram(pPt); gl.uniformMatrix4fv(gl.getUniformLocation(pPt,'uMVP'),false,mvp); gl.uniform1f(gl.getUniformLocation(pPt,'uSize'),sz);
  const ap=gl.getAttribLocation(pPt,'aPos'), ac=gl.getAttribLocation(pPt,'aCol');
  gl.bindBuffer(gl.ARRAY_BUFFER,sub.posBuf||sub.pos); gl.enableVertexAttribArray(ap); gl.vertexAttribPointer(ap,3,gl.FLOAT,false,0,0);
  gl.bindBuffer(gl.ARRAY_BUFFER,sub.colBuf||sub.col); gl.enableVertexAttribArray(ac); gl.vertexAttribPointer(ac,3,gl.FLOAT,false,0,0);
  gl.drawArrays(gl.POINTS,0,sub.count);};
 const dl=(b,col)=>{gl.useProgram(pLn); gl.uniformMatrix4fv(gl.getUniformLocation(pLn,'uMVP'),false,mvp); gl.uniform4fv(gl.getUniformLocation(pLn,'uCol'),col);
  const ap=gl.getAttribLocation(pLn,'aPos'); gl.bindBuffer(gl.ARRAY_BUFFER,b.buf); gl.enableVertexAttribArray(ap); gl.vertexAttribPointer(ap,3,gl.FLOAT,false,0,0);
  gl.drawArrays(b.tris?gl.TRIANGLES:(b.lines?gl.LINES:gl.LINE_STRIP),0,b.count);};

 dl({...grid3.thin,lines:true},[0.55,0.60,0.68,0.22]); dl({...grid3.bold,lines:true},[0.75,0.80,0.88,0.52]);
 const psz=Math.max(2.4,Math.min(8.5,115/cam.dist))*dpr;
 dp(ptMain,psz);
 if($('tCeil').checked) dp(ptCeil,psz);
 if($('tFurn').checked&&ptFurn.count) dp(ptFurn,psz*0.85);
 if($('tTr').checked){
  const WC=[0.99,0.88,0.28,1], GC=[0.80,0.84,0.90,0.75];
  if(curPass===0){dl(trBufs[0].wide,WC);}
  else{dl(trBufs[0].thin,GC); dl(trBufs[1].wide,WC);}
  if(stBuf&&stBuf.count){
   gl.depthMask(false); dp({pos:stBuf.pos,col:stBuf.dk,count:stBuf.count},16*dpr); gl.depthMask(true);
   dp({pos:stBuf.pos,col:stBuf.col,count:stBuf.count},11*dpr);
  }
 }
 let rh=''; const cw=canvas.clientWidth, ch=canvas.clientHeight, G=grid3;
 const hr=$('hud3').getBoundingClientRect(), cr=canvas.getBoundingClientRect();
 const hx1=hr.right-cr.left+8, hy1=hr.bottom-cr.top+8;
 const proj=(x,y,z)=>{const m=mvp; const cx=m[0]*x+m[4]*y+m[8]*z+m[12], cy=m[1]*x+m[5]*y+m[9]*z+m[13], cw4=m[3]*x+m[7]*y+m[11]*z+m[15];
  if(cw4<=0.05) return null; return [(cx/cw4+1)/2*cw,(1-cy/cw4)/2*ch];};
 const put=(x,y,t)=>{const q=proj(x,y,G.z); if(!q) return;
  if(q[0]<22||q[0]>cw-24||q[1]<48||q[1]>ch-24) return;
  if(hud3Open&&q[0]<hx1&&q[1]<hy1) return;
  rh+=`<span style="left:${q[0].toFixed(0)}px;top:${q[1].toFixed(0)}px">${t}</span>`;};
 for(let x=G.x0;x<=G.x1;x+=10) put(x,G.y0-0.8,`${x-G.x0} m`);
 for(let y=G.y0+10;y<=G.y1;y+=10) put(G.x1+1.0,y,`${y-G.y0} m`);
 $('ruler3').innerHTML=rh;
}

// ---------- Top-Level Pass & Tab Orchestration ----------
function setPass(i){
 if(i===curPass) return;
 curPass=i; sel=null;
 if(adding) setadd(false);
 $('saved').textContent='';
 updateHeader();
 renderPlanStatic();
 drawPlan();
 buildQ();
 renderRescanPanel();
 sync2DMapLayers();
 renderLeg();
 if(tab===1) ensureQ();
 if(tab===2&&resView==='3d'){if(glReady){update3DColors(); render3D();} else init3D();}
 else reflow();
}

function setTab(i){
 tab=i;
 for(let k=0;k<3;k++) $('t'+k).classList.toggle('on',k===i);
 $('pP').style.display=i===0?'':'none';
 $('pQ').style.display=i===1?'':'none';
 $('pR').style.display=i===2?'':'none';
 $('viewsw').classList.toggle('show',i===2);
 const show3=(i===2&&resView==='3d');
 $('v2d').style.display=show3?'none':'';
 $('v3d').style.display=show3?'':'none';
 $('viewsw').classList.toggle('dark',show3);
 if(adding&&i!==0) setadd(false);
 sync2DMapLayers();
 renderLeg();
 const pn=$('panel'); if(pn.scrollHeight>pn.clientHeight) pn.scrollTop=0;
 if(i===1) ensureQ();
 if(i===2){
  renderRescanPanel();
  if(resView==='3d'){init3D();}
  else if(!didAutoFocusRescan){didAutoFocusRescan=true; reflow(); setTimeout(()=>animTo(focusRescanView(),340),60);}
  else reflow();
 } else {
  reflow();
 }
}
$('t0').onclick=()=>setTab(0);
$('t1').onclick=()=>setTab(1);
$('t2').onclick=()=>setTab(2);

// Initial render: Tab 0 (Where to go) on latest merged pass (+Rescan)
updateHeader();
renderPlanStatic();
drawPlan();
buildQ();
renderRescanPanel();
sync2DMapLayers();
renderLeg();
reflow();
</script></body></html>
"""


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) > 2 else (FIRST_DEFAULT, SECOND_DEFAULT)))
