"""Build one unified, standalone offline 3-tab HTML deliverable combining the full
interactive scan_check.html workflow with multi-pass real-world Before -> After
rescan evaluations (e.g., institutGesamt + 20261214181715 + 20261218172122):

    python experiments/export_rescan_eval.py [first] [rescan1] [rescan2 ...]

Tabs in the unified HTML:
  1. Where to go      - Full scan_check.html operator UI (pan/zoom/pinch/keyboard map,
                        priority vs. minor touch-ups, ROI / Largest m2 sort, Status &
                        Skip chips, live projected % exclusion math, + Add a place,
                        Save labels JSON, recommendations) with Pass switcher (Initial,
                        +Rescan 1, +Rescan 2, ...).
  2. Surface quality  - Full scan_check.html quality analyzer (interactive 0/1/2/3 gap
                        tolerance slider, per-class count & map switches, presumed wall,
                        presumed floor, unseen wall & obstacle overlays) for every pass.
  3. Rescans          - Per-rescan & cumulative Before -> After evaluation: 2D Diff map
                        (fixed sky-blue / newly counted lavender), 2D Floor Plan, 3D
                        WebGL building & furniture patch viewer (Diff / <=5 cm / Spacing
                        modes, ceiling cutaway, multi-pass 3D ribbon walks, 1 m / 5 m
                        floor grid), auto-detected target stop validation & selectivity
                        chart, multi-pass Spacing CDF curves, per-surface class progress
                        table across all passes, and ICP/PatchStore facts.

The page itself is rescan_page.html.

Writes:
  - out/<first>_rescan/<first>_scan_check.html          (unified 3-tab offline deliverable)
  - out/<first>_rescan/scanq/quality.json               (final merged assessment JSON)
  - out/<first>_rescan/scanq/rescan_summary.json        (multi-pass Before -> After JSON)
  - out/<first>_rescan/scanq/scan_check.html            (lightweight merged single-session check)
"""
import base64
from collections import Counter
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from experiments.two_sessions import NEAR, registration  # noqa: E402
from scanq import assess as A, build, grid, io, plan, quality, report, session, shell  # noqa: E402
from scanq.store import Lookup  # noqa: E402

FIRST_DEFAULT = "institutGesamt"
RESCANS_DEFAULT = ("20261214181715", "20261218172122")
S_REQ = 0.05
STOP_VISIT_RADIUS_M = 1.5
SAME_PLACE_M = 1.0      # a place this close to an old one after the rescan is the same place
ZONE_M = 6.0            # neighbourhood of a rescan's walk
SURFACES = (("wall", "Walls"), ("floor", "Floor"), ("ceiling", "Ceiling"), ("edge", "Edges & corners"))
SPOT_NAME = {"closer": "Orange", "enter": "Blue", "explore": "Purple"}


def _m2(area):
    return round(float(area.sum()), 1)


def _world(xy):
    return [round(float(v), 2) for v in xy]


def _walk_len_m(traj):
    d = np.hypot(*np.diff(traj[:, :2], axis=0).T)
    return float(d[d <= 0.8].sum())


def _building(R):
    """The patches the numbers count."""
    return R["graded"] & ~R["outside"]


def _met(Q):
    return Q["achieved"] <= S_REQ + 1e-9


def _met_at(Q, cells):
    """Per lattice cell: is there a patch in Q, and does it meet the requirement?"""
    row = Lookup(Q["ijk"])(cells)
    return (row >= 0) & _met(Q)[row]


# ---------------------------------------------------------------- comparing before and after
def _keep_place_numbers(before, after, max_used_id=0):
    """Places still on the list after a rescan keep the number they had before it, and new
    ones continue after the highest ID ever used across all earlier passes. Renumbering
    from 1 would put a new #1 and #6 right below the line "Rescan cleared #1 & #6"."""
    pairs = sorted((float(np.hypot(a["xy"][0] - b["xy"][0], a["xy"][1] - b["xy"][1])), i, b["id"])
                   for i, a in enumerate(after) for b in before)
    number = {}
    for d, i, old in pairs:
        if d <= SAME_PLACE_M and i not in number and old not in number.values():
            number[i] = old
    new = max(max_used_id, max((b["id"] for b in before), default=0))
    for i, a in enumerate(after):
        if i not in number:
            new += 1
            number[i] = new
        a["id"] = number[i]
    return max(new, max((a["id"] for a in after), default=0))


def _surface_offset(Q1, Q2):
    """How far apart the two aligned sessions put the same surface: distance between their
    planes, along the normal, on flat patches both saw well. ICP's inlier RMSE does not say
    this: it is a point-to-point distance between clouds thinned to 10 cm."""
    i2 = Lookup(Q2["ijk"])(Q1["ijk"])
    i1 = np.flatnonzero(i2 >= 0)
    i2, n1 = i2[i1], Q1["normal"][i1]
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


def _balance(Q0, in0, Q1, in1):
    """Where the change of the counted building surface comes from [m2]. "New" patches are not all new
    surface: a merge also moves patches to the next lattice layer and changes their class."""
    find = Lookup(Q0["ijk"])                             # row in the earlier scan, -1: no patch there
    a0, a1, i = Q0["area"], Q1["area"], find(Q1["ijk"])
    was = (i >= 0) & in0[i]
    layer = np.zeros(len(a1), bool)                      # same spot, counted before one layer up or down
    for ax in range(3):
        oth = [x for x in range(3) if x != ax]
        for step in (-1, 1):
            j = find(Q1["ijk"] + step * np.eye(3, dtype=int)[ax])
            d = np.abs(Q0["centre"][j] - Q1["centre"])
            layer |= (j >= 0) & in0[j] & (d[:, oth].max(1) < 0.06) & (d[:, ax] < 0.12)
    m = in1 & was
    r = dict(new_spot_m2=a1[in1 & (i < 0) & ~layer].sum(), next_layer_m2=a1[in1 & (i < 0) & layer].sum(),
             was_not_counted_m2=a1[in1 & (i >= 0) & ~was].sum(),
             filled_in_m2=a1[m].sum() - a0[i[m]].sum())
    r["no_longer_counted_m2"] = a0[in0].sum() - a0[i[m]].sum()
    r["change_m2"] = a1[in1].sum() - a0[in0].sum()
    return {k: round(float(v), 1) for k, v in r.items()}


def _status(Q0, in0, Q1, in1):
    """What a rescan did to each building patch counted after it: 0 was fine before, 1 failed and is
    fixed, 2 newly counted and fine, 3 failed and still fails, 4 newly counted and fails."""
    i = Lookup(Q0["ijk"])(Q1["ijk"][in1])
    counted, now = (i >= 0) & in0[i], _met(Q1)[in1]
    return np.select([counted & _met(Q0)[i], counted & now, now, counted], [0, 1, 2, 3], 4).astype(np.uint8)


def _diff(R0, R1, status):
    in1, Q1 = _building(R1), R1["Q"]
    names = ("pass1_met_m2", "fixed_by_rescan_m2", "new_met_m2", "still_fail_old_m2", "new_fail_m2")
    area = Q1["area"][in1]
    return dict({n: _m2(area[status == k]) for k, n in enumerate(names)}, balance=_balance(R0["Q"], _building(R0), Q1, in1))


def _visited_places(R0, R1, path, share):
    """The listed places the rescan walked to, and how much of their surface it fixed:
    (rows of the priority places, their patches), (rows of the minor ones, their patches).
    Without a priority place on the walk, the minor ones are the target."""
    left = {a["id"]: a["priority"] for a in R1["actions"]}
    cls = R0["cls"][R0["idx"]]

    def row(i, a, dist):
        m = R0["covered"] == i
        st = share(m)
        by_class = {n: m & (cls == shell.CLASS_NAMES.index(n)) for n, _ in SURFACES}
        return dict(id=a["id"], kind=a["kind"], priority=a["priority"],
                    cleared=left.get(a["id"]) != "high" if a["priority"] == "high" else a["id"] not in left,
                    label=f"{SPOT_NAME[a['kind']]} #{a['id']}", xy=_world(a["xy"]), min_dist_m=round(dist, 2),
                    predicted_gain_m2=a["gain_m2"], target_area_m2=st["area_m2"], fixed_m2=st["fixed_m2"], fixed_pct=st["pct"],
                    by_class={n: share(mc) for n, mc in by_class.items() if mc.any()})
    visited = [(i, a, float(path.query(a["xy"])[0])) for i, a in enumerate(R0["actions"])]
    visited = [x for x in visited if x[2] <= STOP_VISIT_RADIUS_M]
    high = [x for x in visited if x[1]["priority"] == "high"]
    minor = [x for x in visited if x[1]["priority"] != "high"] if high else []
    return [([row(*x) for x in xs], np.isin(R0["covered"], [x[0] for x in xs])) for xs in (high or visited, minor)]


def _spacing_curves(R0, R1, path, aim, aim_label, num, first):
    """Share of the surface that reaches each spacing, before and after: targets, zone, whole building."""
    Q0, Q1, levels = R0["Q"], R1["Q"], R0["Q"]["levels"]

    def curve(label, before, after):
        return dict(label=label, before_m2=_m2(before[1]), after_m2=_m2(after[1]),
                    before=_cdf_levels(*before, levels), after=_cdf_levels(*after, levels))

    def whole(R):
        m = _building(R)
        return R["Q"]["achieved"][m], R["Q"]["area"][m]

    def zone(R):
        m = _building(R) & (path.query(R["Q"]["centre"][:, :2])[0] <= ZONE_M)
        return R["Q"]["achieved"][m], R["Q"]["area"][m]
    t = R0["idx"][aim]
    row = Lookup(Q1["ijk"])(Q0["ijk"][t])
    after = np.where(row >= 0, Q1["achieved"][row], np.inf)
    return dict(levels_cm=[round(100.0 * float(lv), 1) for lv in levels],
                targeted=curve(aim_label, (Q0["achieved"][t], Q0["area"][t]), (after, Q0["area"][t])),
                zone=curve(f"Rescan {num} zone (≤6 m of walk)", zone(R0), zone(R1)),
                full=curve(f"Full building ({first})", whole(R0), whole(R1)))


def _evaluate(R0, R1, Q2, walk, num, first):
    """What rescan number num did for the list before it. R0, R1: the assessments before and after
    it, Q2: the patches of the rescan alone, walk: its trajectory."""
    Q0, idx = R0["Q"], R0["idx"]
    cells, area = Q0["ijk"][idx], Q0["area"][idx]
    fixed, alone = _met_at(R1["Q"], cells), _met_at(Q2, cells)
    path = cKDTree(walk[:, :2])

    def share(m):
        tot, fix = float(area[m].sum()), float(area[m & fixed].sum())
        return dict(pct=round(100.0 * fix / max(tot, 1e-9), 1), fixed_m2=round(fix, 2), area_m2=round(tot, 2))
    # what the model says this walk can fix, against the surface it says it cannot
    pred = plan.viewed_from(R0["V"], np.flatnonzero(path.query(plan.centres(R0["S"]))[0] <= NEAR))
    near = path.query(Q0["centre"][idx, :2])[0] <= ZONE_M

    (rows, targets), (minor, minor_targets) = _visited_places(R0, R1, path, share)
    ids = [r["id"] for r in rows]
    aim = targets if targets.any() else pred
    combined, gain = share(aim), round(sum(r["predicted_gain_m2"] for r in rows), 1)
    minor_combined = share(minor_targets) if minor_targets.any() else None
    note = ""
    if minor_combined:
        note = (f" Also visited {len(minor)} minor touch-ups ({_format_stop_list([r['id'] for r in minor])}): "
                f"{minor_combined['fixed_m2']:.1f} / {minor_combined['area_m2']:.1f} m² fixed ({minor_combined['pct']}%).")
    label = _format_stop_list(ids)
    left = Counter(a["kind"] for a in R1["actions"] if a["priority"] == "high")
    return dict(
        targeted=dict(
            stop_ids=ids, cleared_ids=[r["id"] for r in rows if r["cleared"]], label=label, short=_format_stop_short(ids, num),
            combined=combined, rescan_alone_m2=_m2(area[aim & fixed & alone]), predicted_gain_m2=gain,
            achieved_vs_predicted_pct=round(100.0 * combined["fixed_m2"] / gain, 1) if gain > 0 else 0.0,
            actions=rows, minor_actions=minor, minor_combined=minor_combined, minor_note=note),
        sel=dict(predicted=share(pred), not_predicted_6m=share(~pred & near), elsewhere=share(~pred & ~near)),
        cdfs=_spacing_curves(R0, R1, path, aim, f"Targeted {label} patches" if ids else "Predicted fixable patches", num, first),
        rem_prio_by_kind=dict(left), rem_prio_total=sum(left.values()))


# ---------------------------------------------------------------- texts, pictures, packing
def _format_stop_list(ids):
    if not ids:
        return "rescan zone"
    *head, last = [f"#{i}" for i in ids]
    return f"{', '.join(head)} & {last}" if head else last


def _format_stop_short(ids, rescan_num=1):
    if not ids:
        return f"R{rescan_num}"
    if len(ids) <= 3:
        return "#" + "/".join(str(i) for i in ids)
    if ids == list(range(ids[0], ids[0] + len(ids))):
        return f"#{ids[0]}–#{ids[-1]}"
    return f"R{rescan_num}"


def _diff_image(R, status):
    """Top view of what a rescan changed: covered before (soft teal), still failing (vermilion),
    newly counted and fine (lavender), fixed (sky blue; the last two at all heights)."""
    F = R["F"]
    img = np.full(F["reach"].shape + (3,), 255, np.uint8)
    img[F["unknown"]] = (232, 235, 240)
    img[F["open"]] = (246, 248, 251)
    img[F["nofloor"] | F.get("behind", False)] = (228, 239, 243)
    img[F["blocked"]] = (182, 187, 196)
    img[R["thing_cols"]] = (226, 218, 206)
    if "window_line" in F:
        img[F["window_line"]] = report.WINLINE_RGB
    c = R["Q"]["centre"][_building(R)]
    ok = grid.cells(c, F)[1]
    low = ok & report._band(c[:, 2], F)
    for m, rgb in ((low & (status == 0), (76, 186, 172)), (low & (status >= 3), (224, 58, 38)),
                   (ok & (status == 2), (168, 85, 247)), (ok & (status == 1), (14, 165, 233))):
        report._paint(img, c[m], R["B"]["store"].g, F, rgb)
    return report._up(report._orient(img), 2)


def _pack_pass(R, scan, walks, seconds, focus, picture):
    """All the page shows of one pass: scan_check's data, and the walks up to this one."""
    F, (tr0, *between), last = R["F"], walks[:-1] or walks, walks[-1]
    lengths = [_walk_len_m(w) for w in walks]
    return dict(
        report.plan_data(R, compact=True), s=R["summary"], qa=report.analysis(R),
        idx=len(walks) - 1, scan_name=scan, duration_s=round(float(seconds), 1),
        walk_m=round(lengths[-1], 1), walk_cum_m=round(sum(lengths), 1),
        focus_xy=[round(float(v), 1) for v in report._px(F)(focus)],
        floor_png=report._png(report.floor_image(R, scale=2)), base_png=report._png(report.base_image(R)),
        space_png=report._png(picture), is_diff_img=len(walks) > 1,
        path1=report.walk_path(tr0, F, step=8), path_mid=report.walk_path(between, F, step=4),
        path2=report.walk_path(last, F, step=4) if len(walks) > 1 else "",
        targeted_ids=[], cleared_by={})


def _mark_visited(passes, num, targeted):
    """Badges on the places of the earlier passes that rescan num walked to."""
    for P in passes:
        listed = {it["id"] for it in P["items"]}
        for r in targeted["actions"] + targeted["minor_actions"]:
            if r["id"] in listed and str(r["id"]) not in P["cleared_by"]:
                P["cleared_by"][str(r["id"])] = dict(r=num, cleared=r["cleared"])
                if r["id"] in targeted["stop_ids"]:
                    P["targeted_ids"].append(r["id"])


def _pack_3d(runs, walks, marks):
    """The final patches for the 3D view, compressed: 16-bit positions, class, spacing code per pass
    (255: not there yet), then the furniture."""
    R, Q = runs[-1], runs[-1]["Q"]
    in_b = _building(R)
    pts, things = Q["centre"][in_b], Q["centre"][R["indom"] & ~R["outside"] & ~R["graded"]]
    cls = R["cls"][in_b].astype(np.uint8)
    origin, step = np.vstack([pts, things]).min(0), 0.002

    def packed(xyz):
        return np.clip(np.round((xyz - origin) / step), 0, 65535).astype("<u2").tobytes()

    def codes(Rk):
        m, Qk = _building(Rk), Rk["Q"]
        row = Lookup(Qk["ijk"][m])(Q["ijk"][in_b])
        return np.where(row >= 0, _spacing_code(Qk["achieved"][m], Qk["levels"])[row], 255).astype(np.uint8).tobytes()
    z = zlib.compress(packed(pts) + cls.tobytes() + b"".join(codes(Rk) for Rk in runs) + packed(things), 9)
    print(f"\n  3D payload ({len(runs)} passes): {len(pts):,} building + {len(things):,} furniture patches -> {len(z) / 1024:.0f} KB compressed", flush=True)
    floor = pts[cls == shell.FLOOR] if (cls == shell.FLOOR).any() else pts
    (x0, y0), (x1, y1) = np.floor(floor[:, :2].min(0)), np.ceil(floor[:, :2].max(0))
    return dict(b64=base64.b64encode(z).decode(), nb=len(pts), nt=len(things), n_passes=len(runs),
                o=[round(float(v), 4) for v in origin], sc=step,
                grid=dict(x0=int(x0), x1=int(x1), y0=int(y0), y1=int(y1), z=round(float(R["summary"]["floor_z"] + 0.03), 3)),
                trs=[np.round(w[::5 if i == 0 else 3].reshape(-1), 3).tolist() for i, w in enumerate(walks)],
                rescans=marks, center=_world(pts.mean(0)))


def _class_table(runs):
    rows = []
    for key, name in SURFACES:
        by = [R["summary"]["by_class"][key] for R in runs]
        p = [dict(m2=c["m2"], pct=c["met_pct"], met=round(c["m2"] * c["met_pct"] / 100.0, 1)) for c in by]
        rows.append(dict(key=key, name=name, passes=p, **{f"b_{k}": v for k, v in p[0].items()}, **{f"a_{k}": v for k, v in p[-1].items()},
                         d_met=round(p[-1]["met"] - p[0]["met"], 1), d_pct=round(p[-1]["pct"] - p[0]["pct"], 1)))
    return rows


# ---------------------------------------------------------------- the whole run
def main(first, rescans):
    print(f"=== Exporting unified scan check + multi-rescan evaluation: {first} + {' + '.join(rescans)} ===", flush=True)
    B = session.load_or_build(first)
    R = A.assess(B, s_req=S_REQ)
    lattice, sensor_h = B["traj_full"], R["summary"]["sensor_height_m"]
    walks, runs, max_id = [B["traj"]], [R], max((a["id"] for a in R["actions"]), default=0)
    seconds0 = float(B["traj_t"][-1] - B["traj_t"][0])
    passes, evals, marks = [_pack_pass(R, first, walks, seconds0, (0, 0), report.quality_image(R, scale=2))], [], []

    for num, sec in enumerate(rescans, 1):
        print(f"\n--- Rescan {num}: {sec} ---", flush=True)
        T, reg = registration(first, sec, seeds=8)
        t = io.trajectory(sec)[0]
        n_before = int(B["store"].n_rows)
        new = build.build(sec, T=T, into=(B["tree"], B["store"]))
        B["tree"].updateInnerOccupancy()
        Q2 = quality.evaluate(new["store"])
        offset = _surface_offset(runs[0]["Q"], Q2)
        print(f"  Surfaces ({sec} vs {first}): {offset['median_cm']} cm apart (median), 90% within "
              f"{offset['p90_cm']} cm, on {offset['n_patches']:,} flat patches", flush=True)
        B["store"].merge(new["store"])
        walks.append(new["traj"])
        B = dict(B, scan=f"{B['scan']}+{sec}", traj=np.vstack(walks), trajs=list(walks), el_hist=B["el_hist"] + new["el_hist"])

        # The sensor height stays that of the first scan: crouching or tilting during a short
        # rescan must not shift the eye height in rooms it did not touch.
        R0, R = R, A.assess(B, s_req=S_REQ, lattice_traj=lattice, sensor_h=sensor_h)
        max_id = _keep_place_numbers(R0["actions"], R["actions"], max_id)
        runs.append(R)
        ev = _evaluate(R0, R, Q2, walks[-1], num, first)
        rows = ev["targeted"]["actions"]
        _mark_visited(passes, num, ev["targeted"])
        status = _status(R0["Q"], _building(R0), R["Q"], _building(R))
        diff = _diff(R0, R, status)
        print(f"  Diff breakdown R{num} (m2):", diff, flush=True)

        focus = np.mean([r["xy"] for r in rows], axis=0) if rows else np.median(walks[-1][:, :2], axis=0)
        end = (rows[0]["xy"][0], rows[0]["xy"][1] - 0.2) if rows else focus
        if num == 1:            # the first pass opens where the first rescan went
            passes[0]["focus_xy"] = [round(float(v), 1) for v in report._px(R0["F"])(focus)]
        passes.append(_pack_pass(R, sec, walks, t[-1] - t[0], focus, _diff_image(R, status)))
        P, z = passes[-1], R["summary"]["floor_z"]
        evals.append(dict(
            num=num, pass_idx=num, scan=sec, date_lbl=f"{sec[6:8]}.{sec[4:6]}" if sec[:8].isdigit() else sec,
            walk_m=P["walk_m"], duration_s=P["duration_s"], walk_cum_m=P["walk_cum_m"],
            reg=dict(reg, dz_m=round(float(T[2, 3]), 2), surface_offset=offset),
            store=dict(patches_before=n_before, patches_new=int(new["store"].n_rows), patches_merged=int(B["store"].n_rows)),
            diff=diff, **ev))
        eye = R0["summary"]["floor_z"] + R0["summary"]["sensor_height_m"]
        marks.append(dict(num=num, label=ev["targeted"]["label"], short=ev["targeted"]["short"], top_stop_id=rows[0]["id"] if rows else None,
                          stops=[_world((*r["xy"], eye)) for r in rows], corridor=_world((*focus, z + 1.2)), end_focus=_world((*end, z + 1.3))))
        print(f"  After R{num} ({sec}): {R['summary']['met_pct']}% of {R['summary']['surface_m2']} m2 | prio={R['summary']['priority_actions']}", flush=True)
        for r in rows + ev["targeted"]["minor_actions"]:
            print(f"    {r['label']} ({r['priority']}): {r['fixed_m2']} / {r['target_area_m2']} m2 ({r['fixed_pct']}%, pred {r['predicted_gain_m2']} m2, "
                  f"dist {r['min_dist_m']} m, cleared={r['cleared']})", flush=True)

    out = ROOT / "out" / f"{first}_rescan"
    (out / "scanq").mkdir(parents=True, exist_ok=True)
    report.to_json(R, out / "scanq" / "quality.json")
    report.to_html(R, out / "scanq" / "scan_check.html", title=f"Scan check: {first} + {' + '.join(rescans)}")

    curves = [_cdf_levels(Rk["Q"]["achieved"][m], Rk["Q"]["area"][m], Rk["Q"]["levels"]) for Rk in runs for m in [_building(Rk)]]
    table, last = _class_table(runs), evals[-1]
    summary = dict(
        first=first, second=rescans[-1], rescans=list(rescans), passes_summary=[Rk["summary"] for Rk in runs],
        rescans_eval=evals, cdf_full_by_pass=curves, registration=last["reg"],
        walk=dict(pass1_m=passes[0]["walk_m"], pass1_s=passes[0]["duration_s"],
                  rescans=[{k: e[k] for k in ("scan", "walk_m", "duration_s")} for e in evals], total_m=passes[-1]["walk_cum_m"]),
        store=last["store"], before=runs[0]["summary"], after=R["summary"], diff_breakdown=last["diff"],
        targeted=last["targeted"], selectivity=last["sel"], cdfs=last["cdfs"], by_class_compare=table)
    (out / "scanq" / "rescan_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    payload = dict(first=first, rescans_names=list(rescans), passes=passes, rescans=evals, cdf_full_by_pass=curves, **report.style(),
                   lcol=[report._css(c) for c in report.LEVEL_RGB], llab=["2.5 cm", "5 cm", "10 cm", "20 cm", ">20 cm"],
                   cls_rows=table, v3d=_pack_3d(runs, walks, marks))
    page = (HERE / "rescan_page.html").read_text(encoding="utf-8")
    page = page.replace("__TITLE__", f"Scan check: {first} (+{len(rescans)} Rescan{'s' if len(rescans) != 1 else ''})")
    out_html = out / f"{first}_scan_check.html"
    out_html.write_text(page.replace("__DATA__", json.dumps(payload, separators=(",", ":"))), encoding="utf-8")

    print()
    for name, Rk in zip((first, *rescans), runs):
        print(f"  {name}: {Rk['summary']['met_pct']}% of {Rk['summary']['surface_m2']} m2 | prio={Rk['summary']['priority_actions']}")
    print(f"  Wrote {out_html} ({out_html.stat().st_size / 1024:.0f} KB) and {out / 'scanq'}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else FIRST_DEFAULT, tuple(sys.argv[2:]) or RESCANS_DEFAULT)
