"""Outputs of an assessment: JSON for a program, a phone page for the operator (page.html)."""
import base64
import io
import json
import zlib
from pathlib import Path

import numpy as np

from . import grid, plan, shell

# Colour-blind-safe architectural palette (Okabe-Ito teal/vermilion): intuitive green-teal vs vermilion-red
# with verified deuteranopia/protanopia separation, calm slate-hatched unobserved space (no pink halo), bold walk.
KIND_RGB = {"closer": (232, 120, 20), "enter": (0, 114, 178), "explore": (124, 58, 210),
            "no_floor": (122, 150, 168), "blocked": (130, 136, 148), "beyond": (98, 104, 152)}
KIND_TEXT = {"closer": "Stand here", "enter": "Get into this space", "explore": "Not seen yet: go and look"}
TYPE_TEXT = {"wall": "walls", "floor": "floor", "ceiling": "ceiling", "other_flat": "tilted flat surfaces",
             "edge": "edges and corners", "top": "table tops and shelves", "clutter": "clutter"}
NOFLOOR_RGB = (234, 240, 244)        # window / no floor: pale cool ice-mist, distinct from walkable floor
WINLINE_RGB = (30, 58, 138)          # window line: navy dashes, nothing behind it is counted
THING_RGB = (150, 134, 112)          # furniture footprint: warm mid-brown taupe, far darker than unvisited floor
REACH_RGB = (174, 210, 240)          # walkable floor connected to the walk
CUT_RGB = (254, 238, 152)            # floor seen but not connected to the walk ("unvisited")
WALL_RGB = (44, 48, 56)
UNOBS_RGB = (224, 52, 34)            # wall not observed: vivid vermilion-red vertical markers (no green on plan)
UNOBS_BG = (224, 228, 236)           # unobserved space: calm architectural slate-grey tint
UNOBS_HATCH = (156, 166, 184)        # crisp architectural diagonal hatch lines (clear without neon pink halo)
PRESUMED_RGB = (196, 102, 168)       # presumed wall: no points, an obstacle stands in front
MET_RGB = (20, 184, 166)             # cyan-teal (#14b8a6): green-teal feel, colorblind-safe vs vermilion
WALK_CSS = "#111827"
TARGET_CSS = "#fde047"
SCALE = 2                            # page units per map cell (0.1 m)
HATCH = 4                            # hatch period at scale=1 (at scale=2, crisp thin lines every 6 sub-pixels)


def _css(c):
    return "rgb(%d,%d,%d)" % tuple(c)


def plan_legend():
    """Legend of the 'Where to go' plan, shared by scan_check.html and the virtual office page:
    [css background, label, swatch kind ('' square, 'ln' line, 'dot' circle, 'sq' rounded square, 'hx' hex, 'tg' target, 'rg' range)]."""
    hatch = f"repeating-linear-gradient(45deg,{_css(UNOBS_HATCH)} 0 1.4px,{_css(UNOBS_BG)} 1.4px 4.6px)"
    return [[_css(REACH_RGB), "Walkable floor", ""], [_css(CUT_RGB), "Unvisited floor", ""],
            [hatch, "Not observed", ""], [_css(UNOBS_RGB), "Unobserved wall", ""],
            [_css(PRESUMED_RGB), "Presumed wall", ""], [_css(THING_RGB), "Furniture", ""],
            [_css(WALL_RGB), "Walls / obstacles", ""], [_css(NOFLOOR_RGB), "Outside / no floor", ""],
            [f"repeating-linear-gradient(90deg,{_css(WINLINE_RGB)} 0 4px,#fff 4px 6px)", "Window line", ""],
            [_css(KIND_RGB["closer"]), "Failing: closer", ""], [_css(KIND_RGB["enter"]), "Failing: enter", ""],
            [_css(KIND_RGB["explore"]), "Failing: go &amp; look", ""], [_css(KIND_RGB["no_floor"]), "Failing: outside", ""],
            [_css(KIND_RGB["blocked"]), "View blocked", ""], [_css(KIND_RGB["beyond"]), "Out of reach", ""],
            [WALK_CSS, "Your walk", "ln"], [TARGET_CSS, "Selected: targets", "tg"],
            [_css(KIND_RGB["closer"]), "Stand here", "dot"], [_css(KIND_RGB["enter"]), "Enter space", "sq"],
            [_css(KIND_RGB["explore"]), "Go &amp; look", "hx"], [_css(KIND_RGB["closer"]), "Selected: range", "rg"]]


def _png(rgb):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "PNG", optimize=True)
    return base64.b64encode(b.getvalue()).decode()


def _orient(a):
    """grid (x, y, ...) -> image (row from the top, column)"""
    return np.ascontiguousarray(np.swapaxes(a, 0, 1)[::-1])


def _up(a, k):
    return np.repeat(np.repeat(a, k, 0), k, 1)


def _paint(img, xy, g, F, rgb):
    """Colour the lattice cells (g wide) that hold these positions."""
    c = np.unique(np.floor(xy[:, :2] / g).astype(np.int64), axis=0)
    base = np.round(c * g / F["res"]).astype(np.int64) - F["gl"]
    n = max(1, int(round(g / F["res"])))
    for step in np.ndindex(n, n):
        ij = base + step
        ij = ij[((ij >= 0) & (ij < np.array(img.shape[:2]))).all(1)]
        img[ij[:, 0], ij[:, 1]] = rgb


def _band(z, F, lo=0.3, hi=2.3):
    """Patches drawn on the map: the wall band above the floor (floor and ceiling
    patches are counted in the numbers but would hide the plan)."""
    return (z > F["floor_z"] + lo) & (z < F["floor_z"] + hi)


def floor_image(A, scale=1):
    """RGB top view: floor classes, deficient patches by action kind, in image orientation."""
    F = A["F"]
    sh = F["reach"].shape
    img = np.full(sh + (3,), 255, np.uint8)
    unk = F["unknown"]
    img[unk] = UNOBS_BG
    if scale <= 1:
        ii, jj = np.indices(sh)
        img[unk & ((ii - jj) % HATCH == 0)] = UNOBS_HATCH
    img[F["open"]] = (240, 244, 249)
    img[F["nofloor"] | F.get("behind", False)] = NOFLOOR_RGB
    img[F["cut"]] = CUT_RGB
    img[F["reach"]] = REACH_RGB
    img[F["blocked"]] = WALL_RGB
    if not A["summary"]["things_counted"]:
        img[A["thing_cols"]] = THING_RGB          # furniture: not asked for, the floor is taken to go on under it
    P = A["hidden_cells"]                         # wall cells with no points
    for code, rgb in ((shell.BEHIND_THING, PRESUMED_RGB), (shell.NOT_SEEN, UNOBS_RGB)):
        _paint(img, P[P[:, 3] == code], A["B"]["store"].g, F, rgb)
    c = A["Q"]["centre"][A["idx"]]
    ij, ok = grid.cells(c, F)
    ok &= _band(c[:, 2], F)
    for k in (plan.BEYOND, plan.BLOCKED, plan.NO_FLOOR, plan.EXPLORE, plan.ENTER, plan.CLOSER):
        m = ok & (A["kind"] == k)
        img[ij[m, 0], ij[m, 1]] = KIND_RGB[plan.KIND_NAMES[k]]
    img[F["opening"]] = KIND_RGB["explore"]
    if "window_line" in F:
        img[F["window_line"]] = WINLINE_RGB
    out = _up(_orient(img), scale)
    if scale > 1:
        # Apply crisp 1-px diagonal hatch at upscaled resolution on pixels that stayed pure UNOBS_BG
        # (never overwrites walls, hidden wall markers, or failing patches).
        ri, ci = np.indices(out.shape[:2])
        out[(out == UNOBS_BG).all(2) & ((ri + ci) % (3 * scale) == 0)] = UNOBS_HATCH
    return out


def quality_image(A, scale=1):
    """RGB top view: finest spacing reached, worst patch per column."""
    F, Q = A["F"], A["Q"]
    worst = np.zeros(F["reach"].shape)
    ij, ok = grid.cells(Q["centre"], F)
    m = ok & A["graded"] & ~A["outside"] & _band(Q["centre"][:, 2], F)
    np.maximum.at(worst, tuple(ij[m].T), np.where(np.isfinite(Q["achieved"][m]), Q["achieved"][m], 0.4))
    img = np.full(worst.shape + (3,), 255, np.uint8)
    img[F["open"]] = (240, 243, 247)
    if not A["summary"]["things_counted"]:
        img[A["thing_cols"]] = (236, 228, 214)
    for lv, col in zip((0.025, 0.05, 0.1, 0.2, 0.4), LEVEL_RGB):
        img[np.isclose(worst, lv)] = col
    return _up(_orient(img), scale)


def to_json(A, path=None):
    F = A["F"]
    doc = dict(summary=A["summary"],
               actions=[{k: v for k, v in a.items() if k not in ("t", "t_full")} for a in A["actions"]],
               openings=F["openings"],
               frame=dict(origin_xy=[float(v) for v in F["gl"] * F["res"]], res_m=F["res"],
                          shape=list(F["reach"].shape)))
    if path:
        with open(path, "w") as f:
            json.dump(doc, f, indent=1)
    return doc


# cyan-teal meets, golden yellow -> orange -> vermilion-red fails (Okabe-Ito colorblind-safe green-red feel)
LEVEL_RGB = ((14, 116, 144), (20, 184, 166), (248, 202, 54), (240, 124, 24), (214, 48, 30))
# fill threshold for 0 (the tool's rule, FILL_OK = 1.0), 1, 2 and 3 empty s cells of the sixteen in a g = 4s patch
TOLS = (1.0, 0.9, 0.85, 0.8)
ROWS = (("wall", "Walls", "building", 0), ("floor", "Floor", "building", 1), ("ceiling", "Ceiling", "building", 2),
        ("other_flat", "Tilted flat surfaces", "building", 3), ("edge", "Edges and corners", "building", 4),
        ("top", "Table tops and shelves", "things", 5), ("clutter", "Clutter", "things", 6),
        ("outside", "Surface outside the windows (building and things)", "outside", None))
OV_BITS = dict(things=1, under=2, behind=4, unseen=8, open=16)


def base_image(A):
    """Neutral plan under the quality layers."""
    F = A["F"]
    img = np.full(F["reach"].shape + (3,), 255, np.uint8)
    img[F["unknown"]] = (230, 231, 235)
    img[F["open"]] = (247, 248, 250)
    img[F["nofloor"] | F.get("behind", False)] = (228, 239, 243)
    img[F["blocked"]] = (178, 181, 189)
    if "window_line" in F:
        img[F["window_line"]] = WINLINE_RGB
    return _orient(img)


def _stamp(ufunc, lay, lo, g, F, val):
    """lay = ufunc(lay, val) on every map cell that a g x g square with lower corner lo touches, for any g."""
    p0 = np.floor(lo / F["res"]).astype(np.int64) - F["gl"]
    p1 = np.maximum(np.ceil((lo + g) / F["res"]).astype(np.int64) - F["gl"], p0 + 1)
    val = np.broadcast_to(val, len(lo))
    for step in np.ndindex(*(p1 - p0).max(0, initial=0)):
        ij = p0 + step
        ok = ((ij < p1) & (ij >= 0) & (ij < np.array(lay.shape))).all(1)
        ufunc.at(lay, tuple(ij[ok].T), val[ok])


def analysis(A):
    """For the 'Surface quality' tab: area per surface class by the finest spacing reached, at
    four tolerances, and the same as map layers (worst patch per 10 cm spot), plus the
    estimated hidden surfaces. Layers are packed 3 bits per tolerance and zlib-compressed."""
    Q, F, s, g = A["Q"], A["F"], A["summary"], A["B"]["store"].g
    levels = Q["levels"]
    nl = len(levels)
    pass_at = [Q["fills"][:, :nl] >= t - 1e-9 for t in TOLS]
    codes = np.array([np.where(ok.any(1), np.argmax(ok, 1) + 1, nl + 1) for ok in pass_at], np.uint8)     # 1 finest ... nl + 1: worse
    corner = Q["ijk"][:, :2].astype(np.float64) * g
    sh = F["reach"].shape
    packed = np.zeros((len(ROWS),) + sh, np.uint16)
    rows = []
    for r, (key, name, group, k) in enumerate(ROWS):
        ix = np.flatnonzero(A["indom"] & (A["outside"] if k is None else ~A["outside"] & (A["cls"] == k)))
        for t in range(len(TOLS)):
            lay = np.zeros(sh, np.uint16)
            _stamp(np.maximum, lay, corner[ix], g, F, codes[t, ix])
            packed[r] |= lay << (3 * t)
        a = Q["area"][ix]
        rows.append(dict(key=key, name=name, group=group, m2=round(float(a.sum()), 1),
                         lv=[[round(float(a[codes[t, ix] == c].sum()), 2) for c in range(1, nl + 2)]
                             for t in range(len(TOLS))]))
    ov = np.zeros(sh, np.uint8)
    ov[A["thing_cols"]] |= OV_BITS["things"]
    ov[A["thing_cols"] & ~F["floor_seen"]] |= OV_BITS["under"]
    P = A["hidden_cells"]
    for code, key in ((shell.BEHIND_THING, "behind"), (shell.NOT_SEEN, "unseen"), (shell.OPENING, "open")):
        _stamp(np.bitwise_or, ov, np.floor(P[P[:, 3] == code, :2] / g) * g, g, F, np.uint8(OV_BITS[key]))
    hs = s["hidden"]
    hid = dict(things=hs["things_footprint_m2"], under=hs["floor_under_things_m2"], behind=hs["wall_behind_things_m2"],
               unseen=hs["wall_not_seen_m2"], open=round(float((P[:, 3] == shell.OPENING).sum()) * g * g, 1))
    buf = np.stack([_orient(p) for p in packed]).astype("<u2").tobytes() + _orient(ov).tobytes()
    return dict(w=int(sh[0]), h=int(sh[1]), b64=base64.b64encode(zlib.compress(buf, 9)).decode(),
                rows=rows, lab=[f"{100 * l:g} cm" for l in levels] + ["worse"],
                ks=int(np.argmin(np.abs(levels - s["s_req_m"]))), tool_tol=int(np.argmin(np.abs(np.array(TOLS) - s["fill_ok"]))),
                g_cm=round(100 * g, 1), n_side=max(1, int(round(g / max(s["s_req_m"], 1e-6)))),
                lcol=[_css(c) for c in LEVEL_RGB], lrgb=[list(c) for c in LEVEL_RGB], hid=hid)


def _px(F):
    """World xy -> page units: SCALE per map cell, y down."""
    x0, y0 = F["gl"] * F["res"]
    H = F["reach"].shape[1] * SCALE
    return lambda xy: ((xy[0] - x0) / F["res"] * SCALE, H - (xy[1] - y0) / F["res"] * SCALE)


def plan_data(A, compact=False):
    """What every page draws on the plan: its size, and the places and openings with all the page says
    about them. x, y, tx, ty, pts are in page units, w and tw in scan coordinates.
    compact: rounded page units, for the pages that hold several passes."""
    F, s, g, px = A["F"], A["summary"], A["B"]["store"].g, _px(A["F"])

    def num(v, digits=1):
        return round(float(v), digits) if compact else float(v)

    def world(xy):
        return [round(float(xy[0]), 2), round(float(xy[1]), 2)]

    def squares(a):
        """Top-view squares (upper-left corners) of the patches action a is about."""
        q = np.unique(np.floor(A["Q"]["centre"][A["idx"][a["t"]], :2] / g).astype(int), axis=0)
        return np.column_stack(px((q[:, 0] * g, (q[:, 1] + 1) * g))).round().astype(int).ravel().tolist()
    items = []
    for a in A["actions"]:
        (x, y), (tx, ty) = px(a["xy"]), px(a["target"])
        items.append(dict(
            id=a["id"], kind=a["kind"], prio=a["priority"], x=num(x), y=num(y), tx=num(tx), ty=num(ty),
            w=world(a["xy"]), tw=world(a["target"]), gain=a["gain_m2"], gain_pct=a["gain_pct"], roi=a["roi"],
            clr=a["clearance_m"], walk=a["walk_m"], z=a["target_z"], floor=s["floor_z"], area=a["area_m2"],
            uarea=a["unique_area_m2"], new=a["new_m2"], closer=a["closer_m2"], same=a["same_m2"],
            types=sorted([[TYPE_TEXT[k], v] for k, v in a["types"].items() if v >= 0.05], key=lambda t: -t[1]),
            pts=squares(a)))
    for i, o in enumerate(F["openings"], 1):
        x, y = px(o["xy"])
        items.append(dict(id=f"O{i}", kind="explore", prio="high", x=num(x), y=num(y), tx=None, ty=None, w=world(o["xy"]), tw=None,
                          gain=None, gain_pct=0.0, roi=None, clr=None, walk=o["walk_m"], opening=o["width_m"],
                          beyond=o["beyond_m2"], types=[], pts=[]))
    x0, y0 = F["gl"] * F["res"]
    W, H = (n * SCALE for n in F["reach"].shape)
    # fr: page unit -> scan coordinates, for places the operator adds on the map
    return dict(W=W, H=H, fr=dict(x0=float(x0), y0=float(y0), m=float(F["res"]) / SCALE), cpx=num(g / F["res"] * SCALE, 2),
                rpx=num(s["range_m"] / F["res"] * SCALE), upm=num(SCALE / F["res"], 2), items=items)


def style():
    """Words and colours shared by the pages."""
    return dict(text=dict(KIND_TEXT, added="Added by you: the list missed this"),
                col=dict({k: _css(v) for k, v in KIND_RGB.items()}, added="rgb(71,85,105)"),
                leg=plan_legend(), metcol=_css(MET_RGB), walkcol=WALK_CSS, tgcol=TARGET_CSS,
                hidcol=dict(things=list(THING_RGB), under=[120, 100, 75], behind=list(PRESUMED_RGB),
                            unseen=list(UNOBS_RGB), open=[13, 148, 136]))


def walk_path(walks, F, step=10, jump_m=0.8):
    """The walk as an SVG path in page units; walks: one trajectory or a list of them.
    Split at NaNs and at jumps (> jump_m at native sample rate) before subsampling, so that
    separate walks or dropped segments never connect straight through walls."""
    px, parts = _px(F), []
    for tr in walks if isinstance(walks, (list, tuple)) else [walks]:
        xy = np.asarray(tr, float)[:, :2]
        bad = ~np.isfinite(xy).all(1)
        cut = bad[1:] | bad[:-1] | (np.hypot(*np.diff(xy, axis=0).T) > jump_m)
        for chunk in np.split(xy, np.flatnonzero(cut) + 1):
            chunk = chunk[np.isfinite(chunk).all(1)]
            if not len(chunk):
                continue
            keep = np.arange(0, len(chunk), step)
            if keep[-1] != len(chunk) - 1:
                keep = np.append(keep, len(chunk) - 1)
            parts.append("M" + " L".join("%.1f,%.1f" % px(p) for p in chunk[keep]))
    return " ".join(parts)


def to_html(A, path, title=None):
    F, s = A["F"], A["summary"]
    data = dict(plan_data(A), s=s, qa=analysis(A), **style())
    html = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")
    for name, value in (("TITLE", title or f"Scan check: {s['scan']}"), ("FLOOR", _png(floor_image(A, SCALE))),
                        ("BASE", _png(base_image(A))), ("PATH", walk_path(A["B"].get("trajs") or A["B"]["traj"], F)),
                        ("DATA", json.dumps(data))):
        html = html.replace(f"__{name}__", value)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
