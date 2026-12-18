"""The whole assessment on a built scan: quality -> floor map -> standpoints -> actions."""
import time

import numpy as np
from scipy import ndimage

from . import grid, plan, quality, shell
from .sensor import RAVEN, SensorSpec, calibrate_range

KIND_NAMES = ("closer", "enter", "explore", "no_floor", "blocked", "beyond", "again")   # index = plan code

# Backward-compatible lookup (now derived from RAVEN.effective_range(s) by default).
R_OF_S = {s: RAVEN.effective_range(s) for s in (0.025, 0.05, 0.10)}
LIMIT_FRAC = 0.5
# What a view of a failing patch is worth: the share expected to meet the requirement
# afterwards. Measured on institutGesamt under the strict rule at the tool's R = 3.44 m
# (experiments/gain.py fit -> gain_institutGesamt.json), rounded to 0.05: a first view within R
# fixes 93.8 % of flat building surface, 80.2 % of edges, 77.3 % of table tops, 53.1 % of clutter.
# A second view from the same range that doubles the points fixes 65.3 % of flat surface,
# 0.70 of a first view (SAME_FRAC). Not measured on other buildings.
CLOSER_FRAC = 0.75
P_FIX = dict(flat=0.95, edge=0.8, top=0.8, clutter=0.55)
P_FIX_CLASS = np.array([P_FIX["flat"]] * 4 + [P_FIX["edge"], P_FIX["top"], P_FIX["clutter"]])   # by shell class
SAME_FRAC = 0.7
# Second looks are not planned (P1 decision, 07.12). A failing patch already seen within R is
# planned only from floor that views it closer than before; with none it is reported as "again".
# Why: SAME_FRAC was measured only on patches whose points a later pass doubled, nothing makes a
# stop double them, and without a memory of earlier looks the credit kept sending the operator
# back to spots already walked (virtual office, after Pass 3: a stop at exactly the spot visited
# in Pass 3, aimed at the same surface). P2: count earlier passes per patch, credit a second look
# once, and set SECOND_LOOK = True to plan them again (the code path in plan.actions is kept).
SECOND_LOOK = False
PLAN_SAME_FRAC = SAME_FRAC if SECOND_LOOK else 0.0
TYPE_NAMES = shell.CLASS_NAMES      # wall, floor, ceiling, other_flat, edge | top, clutter (things)


def el_range(el_hist, p=(0.02, 0.98)):
    c = np.cumsum(el_hist) / max(el_hist.sum(), 1)
    return float(np.searchsorted(c, p[0]) - 90), float(np.searchsorted(c, p[1]) - 90)


def _recommendations(s_req, R, spec, summary, acts, by_class):
    """Auto-derived general scanning recommendations from sensor specs and deficit causes."""
    recs = []
    ms = spec.min_space()
    recs.append(
        f"Keep within {R:g} m of target surfaces for {100*s_req:g} cm spacing (no gaps), "
        f"and stay at least {ms['r_min_m']:g} m away (sensor blind zone; spaces narrower than "
        f"{ms['min_one_wall_width_m']:g}–{ms['min_both_walls_width_m']:g} m cannot be scanned cleanly)."
    )
    defi = max(summary["deficit_m2"], 1e-9)
    never_share = summary["deficit_never_seen_close_m2"] / defi
    seen_share = summary["deficit_seen_close_m2"] / defi
    if never_share >= 0.35:
        recs.append(
            f"{round(100*never_share)}% of failing area was never approached within {R:g} m: "
            f"walk into room corners and all the way to corridor ends instead of scanning from doorways."
        )
    if seen_share >= 0.35:
        # rates measured on institutGesamt (experiments/gain_institutGesamt.json, "building, stale")
        recs.append(
            f"{round(100*seen_share)}% of failing area was already seen within {R:g} m and still has gaps: "
            f"next time come at least a quarter closer, or pass it twice. On the test building a closer "
            f"view fixed 88% of such surface, and a second pass 65% where it doubled the points."
        )
    ceil_def = by_class["ceiling"]["m2"] * (1.0 - by_class["ceiling"]["met_pct"] / 100.0)
    if ceil_def / defi >= 0.20:
        recs.append(
            f"Ceilings account for ~{round(100*ceil_def/defi)}% of the deficit: "
            f"in tall rooms and wide corridors, tilt the scanner up so the ceiling stays in view."
        )
    edge_def = by_class["edge"]["m2"] * (1.0 - by_class["edge"]["met_pct"] / 100.0)
    if edge_def / defi >= 0.10:
        recs.append(
            f"Wall/ceiling/floor corners account for ~{round(100*edge_def/defi)}% of the deficit: "
            f"turn the scanner towards them as you pass."
        )
    if summary["floor"]["openings"] > 0 or summary["floor"]["cut_off_m2"] >= 5.0:
        recs.append(
            "Check cut-off spaces and openings on the map before leaving the site—dismiss out-of-scope "
            "hallways or locked rooms so only real omissions stay on the list."
        )
    return recs


def assess(B, s_req=0.05, R="auto", max_inc_deg=None, radius=8.0, cell=0.20, min_gain=1.0,
           lattice_traj=None, log=print, things=False, spec: SensorSpec = RAVEN,
           fill_ok=quality.FILL_OK, d_stop=5.0, sensor_h=None):
    """B: dict from build/session. lattice_traj: trajectory that fixes the analysis box and
    domain (pass the FULL walk when assessing a scan with part of the walk deleted).
    things: if False (default) the requirement is asked of the building only; furniture
    and clutter (scanq.shell) are left out of the total, the deficit and the places.
    spec: SensorSpec supplying analytical R(s), r_min, body_m, max_inc_deg.
    R: 'auto' (Level-2 self-calibration from planar patches with spec.effective_range fallback),
       None (pure analytical spec.effective_range), or an explicit float [m].
    fill_ok: required sub-cell fill fraction (default 1.0: no empty sub-cells allowed).
    d_stop: stop overhead [m equivalent] for ROI efficiency ranking on reachable cells."""
    t0 = time.time()
    max_inc_deg = spec.max_inc_deg if max_inc_deg is None else max_inc_deg
    Q = quality.evaluate(B["store"], max_inc_deg=max_inc_deg, fill_ok=fill_ok)      # planes only, for floor/ceiling
    tq = time.time() - t0
    ltraj = B["traj_full"] if lattice_traj is None else lattice_traj
    floor_z = grid.floor_height(Q, B["traj"][:, 2])
    ceil_z = grid.ceiling_height(Q, B["traj"][:, 2], floor_z)
    sensor_h = float(np.median(B["traj"][:, 2]) - floor_z) if sensor_h is None else float(sensor_h)
    # Dynamic Z bounds: avoids clipping tall halls (> 6 m) AND skips empty air above normal ceilings (~35% faster dense_grid!)
    z_lo = min(floor_z - 0.4, float(ltraj[:, 2].min()) - max(sensor_h, 1.0) - 0.4)
    p99_z = float(np.percentile(Q["centre"][:, 2], 99)) if len(Q["centre"]) else floor_z + 3.5
    z_top = max(float(ltraj[:, 2].max()) + 2.2, (ceil_z + 0.5) if ceil_z is not None else p99_z + 0.5, p99_z + 0.4)
    z_hi = float(np.clip(z_top, floor_z + 3.2, floor_z + 15.0))
    lo = np.array([ltraj[:, 0].min() - radius - 1, ltraj[:, 1].min() - radius - 1, z_lo])
    hi = np.array([ltraj[:, 0].max() + radius + 1, ltraj[:, 1].max() + radius + 1, z_hi])
    t1 = time.time()
    G = grid.dense(B["tree"], lo, hi, B["res"])
    tg = time.time() - t1
    t1 = time.time()
    Q = quality.evaluate(B["store"], max_inc_deg=max_inc_deg, G=G, fill_ok=fill_ok)
    tq += time.time() - t1
    F = grid.floor_map(G, floor_z, B["traj"], radius, body_m=spec.body_m, ceil_z=ceil_z)
    # analysis domain: patches within `radius` of the walk (of the lattice trajectory)
    Fd = F["domain"] if lattice_traj is None else grid.floor_map(G, floor_z, ltraj, radius, body_m=spec.body_m, ceil_z=ceil_z)["domain"]
    ij = np.floor(Q["centre"][:, :2] / G["res"]).astype(np.int64) - G["gl"][:2]
    ok = ((ij >= 0) & (ij < np.array(Fd.shape))).all(1)
    indom = np.zeros(len(ij), bool)
    indom[ok] = Fd[ij[ok, 0], ij[ok, 1]]
    indom &= (Q["centre"][:, 2] > lo[2]) & (Q["centre"][:, 2] < hi[2])
    if R == "auto":
        R, range_source = calibrate_range(Q, indom, s_req, spec)
    elif R is None:
        R, range_source = spec.effective_range(s_req), "spec-analytical"
    else:
        R, range_source = float(R), "user-override"
    cls = shell.classify(Q, floor_z, sensor_h=sensor_h, F=F)
    thing = shell.is_thing(cls)
    graded = indom if things else indom & ~thing          # what the requirement is asked of
    defi = quality.deficient(Q, s_req) & graded
    # already seen from well inside the viewing condition and still not resolved:
    # another visit is not expected to help (material, clutter, thin or moving things)
    limit = defi & (Q["r_best"] <= LIMIT_FRAC * R)
    idx = np.flatnonzero(defi & ~limit)
    # new: never seen under the viewing condition. Seen before: only a closer view counts.
    new = ~(Q["r_best"][idx] <= R)
    Rt = np.where(new, R, CLOSER_FRAC * np.where(new, R, Q["r_best"][idx]))
    el = el_range(B["el_hist"])
    t2 = time.time()
    S, V = plan.standpoints(Q, idx, F, G, R, max_inc_deg, el, sensor_h, cell, Rt=Rt, r_min=spec.r_min)
    kind = plan.classify(S, V)          # best floor with any view within R (also decides outside)
    if not SECOND_LOOK:
        # plan a seen patch only from floor that views it closer than before (S["Vc"]); with no
        # such floor it is AGAIN: seen as close, only a repeat look is left (reported, not planned)
        planned = (plan.CLOSER, plan.ENTER, plan.EXPLORE)
        kind_c = plan.classify(S, S["Vc"])
        pl, use = np.isin(kind, planned), np.isin(kind_c, planned)
        kind = np.where(pl & use, kind_c, kind).astype(np.int8)
        kind[pl & ~use] = plan.AGAIN
    area = Q["area"]
    p_fix = P_FIX_CLASS[cls[idx]]
    acts, covered = plan.actions(S, V, area[idx] * p_fix, kind, Q["centre"][idx], min_gain,
                                 same_frac=PLAN_SAME_FRAC, d_stop=d_stop)
    tp = time.time() - t2
    # Outside: deficient surfaces whose only viewing positions within R have no floor under
    # them (the next building seen through a window). Not part of the scan's job: taken out of
    # the surface total and the deficit, reported on their own. This depends on R, so it holds
    # only while R stays at one stop's reach (calibrate_range caps it at the spec prior):
    # anything outside that is closer than R to indoor floor still counts as building.
    outside = np.zeros(len(area), bool)
    outside[idx[kind == plan.NO_FLOOR]] = True
    if not things:
        # the things left out are classified too, only to tell which of them are outside
        # (trees and cars seen through a window are not furniture)
        ix = np.flatnonzero(quality.deficient(Q, s_req) & indom & thing & ~(Q["r_best"] <= LIMIT_FRAC * R))
        if len(ix):
            S2, V2 = plan.standpoints(Q, ix, F, G, R, max_inc_deg, el, sensor_h, cell, r_min=spec.r_min)
            outside[ix[plan.classify(S2, V2) == plan.NO_FLOOR]] = True
    out_m2 = float(area[outside & graded].sum())
    tot = float(area[graded].sum()) - out_m2
    inside = graded & ~outside
    typ = cls[idx]
    clear = ndimage.distance_transform_edt(~F["blocked"]) * F["res"]     # m to the nearest obstacle (0.30-band_hi)
    for i, a in enumerate(acts):
        t, full = a["t"], a["t_full"]
        ar = area[idx][t]
        ci, cj = np.clip(np.floor(np.array(a["xy"]) / F["res"]).astype(int) - F["gl"], 0, np.array(clear.shape) - 1)
        new_m2 = float(ar[new[t]].sum())
        gpct = 100.0 * a["gain_m2"] / max(tot, 1e-9)
        # Priority: unentered/unseen spaces with meaningful area (>= 3 m2 or >= 0.25%),
        # or reachable stops that add meaningful quality (>= 6 m2 expected gain, or >= 5 m2
        # unseen-close surface, or >= 0.25% & >= 3 m2).
        if a["kind"] != "closer":
            prio = "high" if (a["gain_m2"] >= 3.0 or gpct >= 0.25) else "minor"
        else:
            prio = "high" if (a["gain_m2"] >= 6.0 or (gpct >= 0.25 and a["gain_m2"] >= 3.0) or new_m2 >= 5.0) else "minor"
        a.update(clearance_m=round(float(clear[ci, cj]), 2), area_m2=round(float(ar.sum()), 1),
                 gain_pct=round(gpct, 2), priority=prio,
                 new_m2=round(new_m2, 1), closer_m2=round(float(ar[~new[t] & full].sum()), 1),
                 same_m2=round(float(ar[~full].sum()), 1),
                 types={n: round(float(ar[typ[t] == k].sum()), 1) for k, n in enumerate(TYPE_NAMES)
                        if things or k < shell.N_BUILDING})
    # Order priority actions cleanly first (1..N_prio), then minor touch-ups, preserving kind & ROI order
    order = sorted(range(len(acts)), key=lambda i: (0 if acts[i]["priority"] == "high" else 1, i))
    new_pos = np.empty(len(acts), np.int32); new_pos[order] = np.arange(len(acts))
    covered[covered >= 0] = new_pos[covered[covered >= 0]]
    acts = [acts[i] for i in order]
    for i, a in enumerate(acts):
        a["id"] = i + 1
        # Disjoint owned target area (each target counted at most once, for safe UI exclusion math)
        a["unique_area_m2"] = round(float(area[idx][covered == i].sum()), 1)
    flat = Q["planar"]
    din = indom & ~outside                                # everything inside, things too
    def share(m):
        return round(100 * float(area[m & ~quality.deficient(Q, s_req)].sum()) / max(float(area[m].sum()), 1e-9), 1)
    Hd = shell.hidden(Q, cls, G, F, B["store"].g, use=din)
    listed = np.zeros(len(idx), bool); listed[covered >= 0] = True
    by_class = {n: dict(m2=round(float(area[din & (cls == k)].sum()), 1), met_pct=share(din & (cls == k)))
                for k, n in enumerate(shell.CLASS_NAMES)}
    prio_acts = [a for a in acts if a["priority"] == "high"]
    prio_gain = round(sum(a["gain_m2"] for a in prio_acts), 1)
    warnings = []
    traj_z_span = float(np.percentile(B["traj"][:, 2], 98) - np.percentile(B["traj"][:, 2], 2)) if len(B["traj"]) > 1 else 0.0
    if traj_z_span > 2.2:
        warnings.append(f"Trajectory spans {traj_z_span:.1f} m vertically (possible multi-storey overlap): split by storey for exact floor maps.")
    if range_source == "auto-calibrated" and abs(R - spec.effective_range(s_req)) >= 0.7:
        warnings.append(f"Self-calibrated range R={R:g} m differs from nominal handheld spec {spec.effective_range(s_req):g} m (different speed, tilt, or sensor).")
    if abs(s_req - 0.05) > 1e-6:
        warnings.append(f"R = {R:g} m for {100*s_req:g} cm is extrapolated: the walking/tilt gain (x{spec.motion_gain:g}) was measured at 5 cm only.")
    summary = dict(
        scan=B["scan"], s_req_m=s_req, fill_ok=fill_ok, range_m=R, range_source=range_source, r_min_m=spec.r_min,
        max_incidence_deg=max_inc_deg, d_stop_m=d_stop, sensor=spec.to_dict(),
        elevation_deg=list(el), floor_z=round(floor_z, 2),
        ceil_z=round(ceil_z, 2) if ceil_z is not None else None,
        sensor_height_m=round(sensor_h, 2), warnings=warnings,
        surface_m2=round(tot, 1), met_m2=round(float(area[graded & ~defi].sum()), 1),
        met_pct=round(100 * float(area[graded & ~defi].sum()) / max(tot, 1e-9), 1),
        deficit_m2=round(float(area[defi].sum()) - out_m2, 1),
        deficit_by_kind=dict({n: round(float(area[idx][kind == k].sum()), 1) for k, n in enumerate(KIND_NAMES)
                              if n != "no_floor"}, limit=round(float(area[limit].sum()), 1)),
        # the same deficit, split by whether the viewing condition was ever met for the patch
        deficit_never_seen_close_m2=round(float(area[defi & inside & ~(Q["r_best"] <= R)].sum()), 1),
        deficit_seen_close_m2=round(float(area[defi & inside & (Q["r_best"] <= R)].sum()), 1),
        closer_not_listed_m2=round(float(area[idx][(kind == plan.CLOSER) & ~listed].sum()), 1),
        met_pct_flat=round(100 * float(area[inside & flat & ~defi].sum()) / max(float(area[inside & flat].sum()), 1e-9), 1),
        # building and things: area and share meeting the requirement per class, whether
        # counted or not; things_counted says if the numbers above include the things
        things_counted=bool(things),
        by_class=by_class,
        things_m2=round(float(area[din & thing].sum()), 1), things_met_pct=share(din & thing),
        building_m2=round(float(area[din & ~thing].sum()), 1), building_met_pct=share(din & ~thing),
        # presumed building surface with no points on it (occluded by obstacles; not in surface_m2)
        hidden=dict(floor_under_things_m2=round(Hd["floor_under_things_m2"], 1),
                    wall_behind_things_m2=round(Hd["wall_behind_things_m2"], 1),
                    wall_not_seen_m2=round(Hd["wall_not_seen_m2"], 1),
                    things_footprint_m2=round(Hd["things_footprint_m2"], 1)),
        presumed=dict(presumed_wall_m2=round(Hd["wall_behind_things_m2"], 1),
                      presumed_floor_m2=round(Hd["floor_under_things_m2"], 1),
                      unseen_wall_m2=round(Hd["wall_not_seen_m2"], 1)),
        p_fix=P_FIX, closer_frac=CLOSER_FRAC, same_frac=PLAN_SAME_FRAC, second_look=SECOND_LOOK,
        outside_m2=round(out_m2, 1),
        achieved_pct={f"{int(round(100 * l * 10)) / 10:g} cm": round(100 * float(area[inside & (Q['achieved'] == l)].sum()) / max(tot, 1e-9), 1)
                      for l in Q["levels"]},
        floor=dict(reachable_m2=round(float(F["reach"].sum()) * G["res"] ** 2, 1),
                   standable_m2=round(float(F["stand_reach"].sum()) * G["res"] ** 2, 1),
                   cut_off_m2=round(float(F["cut"].sum()) * G["res"] ** 2, 1),
                   no_floor_m2=round(float(F["nofloor"].sum()) * G["res"] ** 2, 1),
                   floor_seen_share={k: round(v, 2) for k, v in F["floor_seen_share"].items()},
                   ceil_seen_share={k: round(v, 2) for k, v in F["ceil_seen_share"].items()},
                   local_floor=bool(F["local_floor"]), band=list(F["band"]),
                   openings=len(F["openings"]), traj_on_walk=round(F["traj_on_walk"], 3),
                   traj_on_stand=round(F["traj_on_stand"], 3)),
        actions=len(acts), actions_gain_m2=round(sum(a["gain_m2"] for a in acts), 1),
        actions_gain_pct=round(100 * sum(a["gain_m2"] for a in acts) / max(tot, 1e-9), 2),
        priority_actions=len(prio_acts), priority_gain_m2=prio_gain,
        priority_gain_pct=round(100 * prio_gain / max(tot, 1e-9), 2),
        time_s=dict(quality=round(tq, 2), dense_grid=round(tg, 1), plan=round(tp, 1),
                    total=round(time.time() - t0, 1)))
    summary["recommendations"] = _recommendations(s_req, R, spec, summary, acts, by_class)
    log(f"    assess {B['scan']}: {summary['met_pct']} % of {summary['surface_m2']} m2 {'surface' if things else 'building surface'} meets {100*s_req:g} cm "
        f"(fill>={fill_ok:g}, R={R:g} m); deficit {summary['deficit_m2']} m2 {summary['deficit_by_kind']}; "
        f"outside {summary['outside_m2']} m2; {len(acts)} actions ({len(prio_acts)} priority, +{prio_gain} m2 / +{summary['priority_gain_pct']}%) "
        f"({summary['time_s']['total']} s)")
    return dict(Q=Q, G=G, F=F, S=S, V=V, idx=idx, kind=kind, new=new, indom=indom, graded=graded, cls=cls,
                thing_cols=Hd["thing_cols"], hidden_cells=Hd.get("wall_cells", np.zeros((0, 4))), deficient=defi, limit=limit, outside=outside,
                actions=acts, covered=covered, summary=summary, B=B)
