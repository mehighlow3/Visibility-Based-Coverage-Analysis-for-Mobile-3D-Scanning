"""The whole assessment on a built scan: quality -> floor map -> standpoints -> actions."""
import time

import numpy as np
from scipy import ndimage

from . import glass, grid, plan, quality, shell
from .sensor import RAVEN, SensorSpec, calibrate_range

# Seen from within this share of R and still failing: another visit is not expected to help
# (material, clutter, thin or moving things)
LIMIT_FRAC = 0.5
# What a view of a failing patch is worth: the share expected to meet the requirement
# afterwards. Measured on institutGesamt under the strict rule at the tool's R = 3.44 m
# (experiments/gain.py fit -> gain_institutGesamt.json), rounded to 0.05: a first view within R
# fixes 93.8 % of flat building surface, 80.2 % of edges, 77.3 % of table tops, 53.1 % of clutter.
# A second view from the same range that doubles the points fixes 65.3 % of flat surface,
# 0.70 of a first view (SAME_FRAC). Not measured on other buildings.
P_FIX = dict(flat=0.95, edge=0.8, top=0.8, clutter=0.55)
P_FIX_CLASS = np.array([P_FIX["flat"]] * 4 + [P_FIX["edge"], P_FIX["top"], P_FIX["clutter"]])   # by shell class
SAME_FRAC = 0.7
CLOSER_FRAC = 0.75          # a view counts as closer than the earlier ones from this share of their range
# Second looks are not planned (P1 decision, 07.12). A failing patch already seen within R is
# planned only from floor that views it closer than before; with none it is reported as "again".
# Why: SAME_FRAC was measured only on patches whose points a later pass doubled, nothing makes a
# stop double them, and without a memory of earlier looks the credit kept sending the operator
# back to spots already walked (virtual office, after Pass 3: a stop at exactly the spot visited
# in Pass 3, aimed at the same surface). P2: count earlier passes per patch, credit a second look
# once, and set SECOND_LOOK = True to plan them again (the code path in plan.actions is kept).
SECOND_LOOK = False
PLAN_SAME_FRAC = SAME_FRAC if SECOND_LOOK else 0.0


def el_range(el_hist):
    """Elevations [deg] between which 96 % of the rays lie."""
    c = np.cumsum(el_hist) / max(el_hist.sum(), 1)
    return float(np.searchsorted(c, 0.02) - 90), float(np.searchsorted(c, 0.98) - 90)


def _box(Q, traj, floor_z, ceil_z, sensor_h, radius):
    """Bounds of the analysis grid. In height: no tall hall (> 6 m) is clipped, and the empty air above
    a normal ceiling is left out."""
    p99_z = float(np.percentile(Q["centre"][:, 2], 99)) if len(Q["centre"]) else floor_z + 3.5
    z_top = max(float(traj[:, 2].max()) + 2.2, (ceil_z if ceil_z is not None else p99_z) + 0.5, p99_z + 0.4)
    z_lo = min(floor_z - 0.4, float(traj[:, 2].min()) - max(sensor_h, 1.0) - 0.4)
    z_hi = float(np.clip(z_top, floor_z + 3.2, floor_z + 15.0))
    return np.append(traj[:, :2].min(0) - radius - 1, z_lo), np.append(traj[:, :2].max(0) + radius + 1, z_hi)


def _priority(kind, gain, gain_pct, new_m2):
    """Priority: unentered/unseen spaces with meaningful area (>= 3 m2 or >= 0.25%), or reachable
    stops that add meaningful quality (>= 6 m2 expected gain, or >= 5 m2 unseen-close surface, or
    >= 0.25% & >= 3 m2)."""
    if kind == "closer":
        high = gain >= 6.0 or new_m2 >= 5.0 or (gain_pct >= 0.25 and gain >= 3.0)
    else:
        high = gain >= 3.0 or gain_pct >= 0.25
    return "high" if high else "minor"


def _describe(acts, covered, area, cls, new, total_m2, F, things):
    """Add to each action what it is about, put the priority ones first (kind and ROI order stay
    within both groups) and number them. area, cls, new: of the targets."""
    clear = ndimage.distance_transform_edt(~F["blocked"]) * F["res"]     # m to the nearest obstacle in the body band
    for a in acts:
        t, full = a["t"], a["t_full"]
        ar = area[t]
        i, j = np.clip(grid.cells([a["xy"]], F)[0][0], 0, np.array(clear.shape) - 1)
        new_m2 = float(ar[new[t]].sum())
        gain_pct = 100.0 * a["gain_m2"] / max(total_m2, 1e-9)
        a.update(clearance_m=round(float(clear[i, j]), 2), area_m2=round(float(ar.sum()), 1), gain_pct=round(gain_pct, 2),
                 priority=_priority(a["kind"], a["gain_m2"], gain_pct, new_m2), new_m2=round(new_m2, 1),
                 closer_m2=round(float(ar[~new[t] & full].sum()), 1), same_m2=round(float(ar[~full].sum()), 1),
                 types={n: round(float(ar[cls[t] == k].sum()), 1) for k, n in enumerate(shell.CLASS_NAMES)
                        if things or k < shell.N_BUILDING})
    acts, covered = plan.reorder(acts, covered, lambda a: a["priority"] != "high")
    for i, a in enumerate(acts):
        a["id"] = i + 1
        # Disjoint owned target area (each target counted at most once, for safe UI exclusion math)
        a["unique_area_m2"] = round(float(area[covered == i].sum()), 1)
    return acts, covered


def _warnings(B, s_req, R, range_source, spec):
    out = []
    z = B["traj"][:, 2]
    span = float(np.percentile(z, 98) - np.percentile(z, 2)) if len(z) > 1 else 0.0
    if span > 2.2:
        out.append(f"Trajectory spans {span:.1f} m vertically (possible multi-storey overlap): split by storey for exact floor maps.")
    if range_source == "auto-calibrated" and abs(R - spec.effective_range(s_req)) >= 0.7:
        out.append(f"Self-calibrated range R={R:g} m differs from nominal handheld spec {spec.effective_range(s_req):g} m (different speed, tilt, or sensor).")
    if abs(s_req - 0.05) > 1e-6:
        out.append(f"R = {R:g} m for {100*s_req:g} cm is extrapolated: the walking/tilt gain (x{spec.motion_gain:g}) was measured at 5 cm only.")
    return out


def _floor_summary(F):
    def m2(layer):
        return round(float(F[layer].sum()) * F["res"] ** 2, 1)
    return dict(reachable_m2=m2("reach"), standable_m2=m2("stand_reach"), cut_off_m2=m2("cut"), no_floor_m2=m2("nofloor"),
                floor_seen_share={k: round(v, 2) for k, v in F["floor_seen_share"].items()},
                ceil_seen_share={k: round(v, 2) for k, v in F["ceil_seen_share"].items()},
                local_floor=bool(F["local_floor"]), band=list(F["band"]),
                openings=len(F["openings"]), traj_on_walk=round(F["traj_on_walk"], 3),
                traj_on_stand=round(F["traj_on_stand"], 3))


def _recommendations(s_req, R, spec, summary):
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
    by_class = summary["by_class"]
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
    traj = B["traj"]
    ltraj = B["traj_full"] if lattice_traj is None else lattice_traj

    # 1. Floor map and quality of every patch
    Q = quality.evaluate(B["store"], max_inc_deg, fill_ok=fill_ok)            # planes only, for floor and ceiling
    floor_z = grid.floor_height(Q, traj[:, 2])
    ceil_z = grid.ceiling_height(Q, traj[:, 2], floor_z)
    sensor_h = float(np.median(traj[:, 2]) - floor_z) if sensor_h is None else float(sensor_h)
    lo, hi = _box(Q, ltraj, floor_z, ceil_z, sensor_h, radius)
    t1 = time.time()
    G = grid.dense(B["tree"], lo, hi, B["res"])
    t2 = time.time()
    Q = quality.evaluate(B["store"], max_inc_deg, G, fill_ok)
    t3 = time.time()
    F = grid.floor_map(G, floor_z, traj, radius, spec.body_m, ceil_z)
    area, r_best = Q["area"], Q["r_best"]

    # 2. What is graded: patches within `radius` of the walk (of the lattice trajectory), on this side
    # of the window lines. What lies behind the outer panes is the room mirrored in the glass, or the
    # real outside: not building, whether it passes or not, and no place to stand or to enter.
    domain = F["domain"] if lattice_traj is None else grid.floor_map(G, floor_z, ltraj, radius, spec.body_m, ceil_z)["domain"]
    indom = grid.sample(domain, Q["centre"], F, False) & (Q["centre"][:, 2] > lo[2]) & (Q["centre"][:, 2] < hi[2])
    lines = glass.window_lines(Q, indom, F, spec.effective_range(s_req), floor_z)
    beyond = indom & glass.beyond(Q["centre"][:, :2], lines)
    if lines:
        F = glass.close(F, lines)
    if R == "auto":
        R, range_source = calibrate_range(Q, indom & ~beyond, s_req, spec)
    elif R is None:
        R, range_source = spec.effective_range(s_req), "spec-analytical"
    else:
        R, range_source = float(R), "user-override"
    cls = shell.classify(Q, floor_z, sensor_h, F)
    thing = shell.is_thing(cls)
    graded = indom if things else indom & ~thing          # what the requirement is asked of
    fails = quality.deficient(Q, s_req)
    defi = fails & graded & ~beyond
    limit = defi & (r_best <= LIMIT_FRAC * R)

    # 3. Where to stand for the rest. New: never seen under the viewing condition. Seen before: only a
    # closer view counts (Rt: the range from which a view helps).
    idx = np.flatnonzero(defi & ~limit)
    new = ~(r_best[idx] <= R)
    Rt = np.where(new, R, CLOSER_FRAC * np.where(new, R, r_best[idx]))
    el = el_range(B["el_hist"])
    t4 = time.time()
    view = dict(R=R, max_inc_deg=max_inc_deg, el=el, sensor_h=sensor_h, cell=cell, r_min=spec.r_min)
    S, V = plan.standpoints(Q, idx, F, G, Rt=Rt, **view)
    kind = plan.classify(S, V)          # best floor with any view within R (also decides outside)
    if not SECOND_LOOK:
        # plan a seen patch only from floor that views it closer than before (S["Vc"]); with no
        # such floor it is AGAIN: seen as close, only a repeat look is left (reported, not planned)
        kind_c = plan.classify(S, S["Vc"])
        kind = np.where(kind > plan.EXPLORE, kind, np.where(kind_c <= plan.EXPLORE, kind_c, plan.AGAIN)).astype(np.int8)
    acts, covered = plan.actions(S, V, area[idx] * P_FIX_CLASS[cls[idx]], kind, Q["centre"][idx], min_gain,
                                 same_frac=PLAN_SAME_FRAC, d_stop=d_stop)
    t5 = time.time()

    # 4. Outside: surfaces behind a window line, and surfaces whose only viewing positions within R
    # have no floor under them (the next building seen through a window). Not part of the scan's
    # job: taken out of the surface total and the deficit, reported on their own. The second test
    # depends on R, so it holds only while R stays at one stop's reach (calibrate_range caps it at
    # the spec prior): without a window line, anything outside that is closer than R to indoor
    # floor still counts as building.
    outside = beyond.copy()
    outside[idx[kind == plan.NO_FLOOR]] = True
    # The same test for what the planner did not look at: things that fail (trees and cars seen
    # through a window are not furniture), and everything that passes without having been seen
    # from within R (what was seen from within R was seen from inside).
    rest = np.flatnonzero(indom & ~outside & np.where(fails, ~graded & ~(r_best <= LIMIT_FRAC * R), ~(r_best <= R)))
    if len(rest):
        outside[rest[plan.classify(*plan.standpoints(Q, rest, F, G, **view)) == plan.NO_FLOOR]] = True
    inside = graded & ~outside                            # the surface the result is about
    din = indom & ~outside                                # everything inside, things too
    total_m2 = float(area[inside].sum())
    acts, covered = _describe(acts, covered, area[idx], cls[idx], new, total_m2, F, things)
    hid = shell.hidden(Q, cls, G, F, B["store"].g, din)

    # 5. The numbers
    def m2(m):
        return round(float(area[m].sum()), 1)

    def met(m):
        return round(100 * float(area[m & ~fails].sum()) / max(float(area[m].sum()), 1e-9), 1)

    def of_total(x):
        return 100 * x / max(total_m2, 1e-9)
    hid_m2 = {k: round(hid[k], 1) for k in ("floor_under_things_m2", "wall_behind_things_m2", "wall_not_seen_m2", "things_footprint_m2")}
    prio = [a for a in acts if a["priority"] == "high"]
    gain, prio_gain = sum(a["gain_m2"] for a in acts), round(sum(a["gain_m2"] for a in prio), 1)
    summary = dict(
        scan=B["scan"], s_req_m=s_req, fill_ok=fill_ok, range_m=R, range_source=range_source, r_min_m=spec.r_min,
        max_incidence_deg=max_inc_deg, d_stop_m=d_stop, sensor=spec.to_dict(),
        elevation_deg=list(el), floor_z=round(floor_z, 2),
        ceil_z=round(ceil_z, 2) if ceil_z is not None else None,
        sensor_height_m=round(sensor_h, 2), warnings=_warnings(B, s_req, R, range_source, spec),
        surface_m2=round(total_m2, 1), met_m2=m2(inside & ~fails), met_pct=met(inside),
        deficit_m2=m2(inside & fails),
        deficit_by_kind=dict({n: m2(idx[kind == k]) for k, n in enumerate(plan.KIND_NAMES) if n != "no_floor"}, limit=m2(limit)),
        # the same deficit, split by whether the viewing condition was ever met for the patch
        deficit_never_seen_close_m2=m2(inside & fails & ~(r_best <= R)),
        deficit_seen_close_m2=m2(inside & fails & (r_best <= R)),
        closer_not_listed_m2=m2(idx[(kind == plan.CLOSER) & (covered < 0)]),
        met_pct_flat=met(inside & Q["planar"]),
        # building and things: area and share meeting the requirement per class, whether
        # counted or not; things_counted says if the numbers above include the things
        things_counted=bool(things),
        by_class={n: dict(m2=m2(din & (cls == k)), met_pct=met(din & (cls == k))) for k, n in enumerate(shell.CLASS_NAMES)},
        things_m2=m2(din & thing), things_met_pct=met(din & thing),
        building_m2=m2(din & ~thing), building_met_pct=met(din & ~thing),
        # presumed building surface with no points on it (occluded by obstacles; not in surface_m2)
        hidden=hid_m2,
        presumed=dict(presumed_wall_m2=hid_m2["wall_behind_things_m2"], presumed_floor_m2=hid_m2["floor_under_things_m2"],
                      unseen_wall_m2=hid_m2["wall_not_seen_m2"]),
        p_fix=P_FIX, closer_frac=CLOSER_FRAC, same_frac=PLAN_SAME_FRAC, second_look=SECOND_LOOK,
        outside_m2=m2(outside & graded), outside_behind_line_m2=m2(beyond & graded),
        window_lines=[dict(dir_deg=round(float(np.degrees(np.arctan2(w["e"][1], w["e"][0]))), 1), offset_m=round(w["off"], 2),
                           mirrored_pct=round(100 * w["share"], 1), wall_m2=round(w["wall_m2"], 1),
                           surfaces_mirrored=int(w["planes"])) for w in lines],
        achieved_pct={f"{int(round(100 * l * 10)) / 10:g} cm": round(of_total(float(area[inside & (Q["achieved"] == l)].sum())), 1)
                      for l in Q["levels"]},
        floor=_floor_summary(F),
        actions=len(acts), actions_gain_m2=round(gain, 1), actions_gain_pct=round(of_total(gain), 2),
        priority_actions=len(prio), priority_gain_m2=prio_gain, priority_gain_pct=round(of_total(prio_gain), 2),
        time_s=dict(quality=round(t1 - t0 + t3 - t2, 2), dense_grid=round(t2 - t1, 1), plan=round(t5 - t4, 1),
                    total=round(time.time() - t0, 1)))
    summary["recommendations"] = _recommendations(s_req, R, spec, summary)
    log(f"    assess {B['scan']}: {summary['met_pct']} % of {summary['surface_m2']} m2 {'surface' if things else 'building surface'} meets {100*s_req:g} cm "
        f"(fill>={fill_ok:g}, R={R:g} m); deficit {summary['deficit_m2']} m2 {summary['deficit_by_kind']}; "
        f"outside {summary['outside_m2']} m2; {len(acts)} actions ({len(prio)} priority, +{prio_gain} m2 / +{summary['priority_gain_pct']}%) "
        f"({summary['time_s']['total']} s)")
    return dict(Q=Q, G=G, F=F, S=S, V=V, idx=idx, kind=kind, new=new, indom=indom, graded=graded, cls=cls,
                thing_cols=hid["thing_cols"], hidden_cells=hid["wall_cells"], deficient=defi, limit=limit, outside=outside,
                actions=acts, covered=covered, summary=summary, B=B)
