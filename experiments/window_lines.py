"""Is what lies behind the windows really the room, mirrored in the glass?

    python window_lines.py [scan]    # -> window_lines_<scan>.json, figures/window_lines_<scan>.png   (~1 min)

Checks scanq.glass.window_lines on a scan:
  lines        the lines the assessment uses
  control      the same fold on real rooms: the rooms on one side of the corridor folded onto the rooms
               on the other side, about the best line inside the corridor. Real rooms of one building
               share its grid but are not mirror images, so this is what "not a mirror" looks like.
  sensitivity  every constant of the rule changed on its own: which lines are left?
  branches     the same on the scans of the deletion test (val_branches.py), where parts of the walk are missing
The figure shows the rooms along each window line and what lies behind the line, folded back.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scanq import assess as A, glass, session            # noqa: E402
from val_branches import BRANCHES                        # noqa: E402

S_REQ = 0.05
VARY = dict(MIN_SHARE=(0.3, 0.4, 0.6), MIN_WALL_M2=(5.0, 10.0, 40.0), MIN_PLANES=(4, 6, 7, 8), FOLD_TOL=(0.10, 0.15, 0.30))


class _Got(Exception):
    pass


def inputs(scan, stop=False, build={}, **kw):
    """What window_lines is given in the assessment. stop: do not finish the assessment (no summary)."""
    got, rule = {}, glass.window_lines

    def keep(Q, indom, F, R, floor_z):
        got.update(Q=Q, indom=indom, F=F, R=R, floor_z=floor_z)
        if stop:
            raise _Got
        return rule(Q, indom, F, R, floor_z)

    glass.window_lines = keep
    try:
        summary = A.assess(session.load_or_build(scan, **build), s_req=S_REQ, **kw)["summary"]
    except _Got:
        summary = None
    finally:
        glass.window_lines = rule
    return got, summary


def show(lines):
    return [dict(offset_m=round(w["off"], 2), share_pct=round(100 * w["share"], 1), surfaces=int(w["planes"])) for w in lines]


def sweep(args):
    """Every constant on its own -> {"MIN_SHARE=0.3": lines, ...}"""
    out = {}
    for name, values in VARY.items():
        default = getattr(glass, name)
        for v in values:
            setattr(glass, name, v)
            out[f"{name}={v:g}"] = show(glass.window_lines(*args))
            setattr(glass, name, default)
    return out


def branch(job):
    scan, a, b, traj = job
    g, _ = inputs(scan, stop=True, build=dict(tag=f"skip_{a}_{b}", drop=[(a, b)], log=lambda s: None), lattice_traj=traj, log=lambda s: None)
    args = (g["Q"], g["indom"], g["F"], g["R"], g["floor_z"])
    return dict(branch=[a, b], lines=show(glass.window_lines(*args)), sensitivity=sweep(args))


def fold_share(c, n, a, src, dst, e, off):
    """Share of the area of src that lands on dst when folded across the plane; and which patches do."""
    hit = glass.folds(c[src], n[src], cKDTree(c[dst]), n[dst], off, e)
    return float(a[src][hit].sum() / a[src].sum()), hit


def main(scan):
    g, summary = inputs(scan)
    Q, F = g["Q"], g["F"]
    c, n, a = Q["centre"], Q["normal"], Q["area"]
    wall = g["indom"] & Q["planar"].astype(bool) & (np.abs(n[:, 2]) < 0.3)
    args = (Q, g["indom"], F, g["R"], g["floor_z"])
    lines = glass.window_lines(*args)
    res = dict(scan=scan, lines=summary["window_lines"], sensitivity=sweep(args), control=[], branches=[])
    print("lines:", show(lines))
    for k, L in res["sensitivity"].items():
        print(f"  {k}: {len(L)} lines {[w['offset_m'] for w in L]}")

    if scan in BRANCHES and lines:
        traj = session.load_or_build(scan)["traj_full"]
        with Pool(5) as p:
            res["branches"] = p.map(branch, [(scan, a, b, traj) for a, b in BRANCHES[scan]], chunksize=1)
        for r in res["branches"]:
            odd = {k: [w["offset_m"] for w in L] for k, L in r["sensitivity"].items() if len(L) != len(r["lines"])}
            print(f"  without {r['branch'][0]}-{r['branch'][1]} s: {[tuple(w.values()) for w in r['lines']]}; other number of lines with: {odd or 'none'}")

    # control: the corridor is the longest stretch of walked floor parallel to the windows, so take the
    # depth behind each line where the most reachable floor lies, and fold the near rooms over it
    floor = (np.argwhere(F["reach"]) + F["gl"] + 0.5) * F["res"]
    for w in lines:
        depth = w["off"] - floor @ w["e"]
        h = np.convolve(np.bincount(np.clip((depth / 0.1).astype(int), 0, None)), np.ones(15), "same")
        mid = (np.argmax(h) + 0.5) * 0.1
        u = w["off"] - c[:, :2] @ w["e"]                         # depth of each patch behind the line, inwards
        near, far = wall & (u > 0.3) & (u < mid - 1.5), wall & (u > mid + 1.5)
        best = max((fold_share(c, n, a, near, far, -w["e"], -(w["off"] - m))[0], m) for m in np.arange(mid - 0.75, mid + 0.76, 0.05))
        res["control"].append(dict(corridor_depth_m=round(float(mid), 1), share_pct=round(100 * best[0], 1), wall_m2=round(float(a[near].sum()), 1)))
        print(f"  control: rooms at the line {w['off']:.2f} folded across the corridor ({mid:.1f} m inside): {100 * best[0]:.1f} % of {a[near].sum():.0f} m2")
    json.dump(res, open(HERE / f"window_lines_{scan}.json", "w"), indent=1)

    if not lines:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(lines), 1, figsize=(13, 3.6 * len(lines)), squeeze=False)
    for ax, w in zip(axs[:, 0], lines):
        e, along = w["e"], np.array([-w["e"][1], w["e"][0]])
        u, s = c[:, :2] @ e - w["off"], c[:, :2] @ along
        ins, out = wall & (u < 0) & (u > -9), wall & (u > 0.4)      # 0.4: pane and frame left out, as in the rule
        shown, hit = fold_share(c, n, a, out, ins, e, w["off"])
        print(f"  figure, line {w['off']:.2f}: {100 * shown:.0f} % of the {a[out].sum():.0f} m2 shown fold back (rule: {100 * w['share']:.0f} % of {w['wall_m2']:.0f} m2)")
        ax.plot(s[ins], -u[ins], ",", color="0.45")
        ax.plot(s[out][hit], u[out][hit], ".", ms=2.5, color="#0f766e", label="behind the glass, folds onto a real wall")
        ax.plot(s[out][~hit], u[out][~hit], ".", ms=2.5, color="#d95f02", label="behind the glass, no real wall there")
        ax.axhline(0, color="#1e3a8a", ls="--", lw=1.2)
        ax.set(aspect="equal", ylim=(-0.6, 9), xlabel="along the window line [m]", ylabel="distance from the window line [m]",
               title=f"{100 * w['share']:.0f} % of the {w['wall_m2']:.0f} m² of wall seen behind the glass folds back onto the rooms (grey), on {w['planes']} separate surfaces")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2, fontsize=8, markerscale=3, frameon=False)
    fig.tight_layout()
    fig.savefig(HERE.parent / "figures" / f"window_lines_{scan}.png", dpi=130)
    print(f"  wrote window_lines_{scan}.json and figures/window_lines_{scan}.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "institutGesamt")
