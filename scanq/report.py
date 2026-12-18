"""Outputs of an assessment: JSON for a program, a phone page for the operator."""
import base64
import io as _io
import json
import zlib

import numpy as np

# Colour-blind-safe architectural palette (Okabe-Ito teal/vermilion): intuitive green-teal vs vermilion-red
# with verified deuteranopia/protanopia separation, calm slate-hatched unobserved space (no pink halo), bold walk.
KIND_RGB = {"closer": (232, 120, 20), "enter": (0, 114, 178), "explore": (124, 58, 210),
            "no_floor": (122, 150, 168), "blocked": (130, 136, 148), "beyond": (98, 104, 152)}
KIND_TEXT = {"closer": "Stand here", "enter": "Get into this space", "explore": "Not seen yet: go and look"}
KIND_NAMES = ("closer", "enter", "explore", "no_floor", "blocked", "beyond")
TYPE_TEXT = {"wall": "walls", "floor": "floor", "ceiling": "ceiling", "other_flat": "tilted flat surfaces",
             "edge": "edges and corners", "top": "table tops and shelves", "clutter": "clutter"}
NOFLOOR_RGB = (234, 240, 244)        # window / no floor: pale cool ice-mist, distinct from walkable floor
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
            [_css(WALL_RGB), "Walls / obstacles", ""], [_css(NOFLOOR_RGB), "Window / no floor", ""],
            [_css(KIND_RGB["closer"]), "Failing: closer", ""], [_css(KIND_RGB["enter"]), "Failing: enter", ""],
            [_css(KIND_RGB["explore"]), "Failing: go &amp; look", ""], [_css(KIND_RGB["no_floor"]), "Failing: outside", ""],
            [_css(KIND_RGB["blocked"]), "View blocked", ""], [_css(KIND_RGB["beyond"]), "Out of reach", ""],
            [WALK_CSS, "Your walk", "ln"], [TARGET_CSS, "Selected: targets", "tg"],
            [_css(KIND_RGB["closer"]), "Stand here", "dot"], [_css(KIND_RGB["enter"]), "Enter space", "sq"],
            [_css(KIND_RGB["explore"]), "Go &amp; look", "hx"], [_css(KIND_RGB["closer"]), "Selected: range", "rg"]]


def _png(rgb):
    from PIL import Image
    b = _io.BytesIO()
    Image.fromarray(rgb).save(b, "PNG", optimize=True)
    return base64.b64encode(b.getvalue()).decode()


def _up(a, k):
    return np.repeat(np.repeat(a, k, 0), k, 1)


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
    img[F["nofloor"]] = NOFLOOR_RGB
    img[F["cut"]] = CUT_RGB
    img[F["reach"]] = REACH_RGB
    img[F["blocked"]] = WALL_RGB
    if not A["summary"]["things_counted"]:
        img[A["thing_cols"]] = THING_RGB          # furniture: not asked for, the floor is taken to go on under it
    P = A.get("hidden_cells")                     # wall cells with no points: (x, y, z, code), code 2 behind an obstacle, 3 not seen
    if P is not None and len(P):
        g = A["B"]["store"].g
        n = max(1, int(round(g / F["res"])))
        for code, col in ((2, PRESUMED_RGB), (3, UNOBS_RGB)):
            q = P[P[:, 3] == code]
            if not len(q):
                continue
            c0 = np.unique(np.floor(q[:, :2] / g).astype(np.int64), axis=0)
            base = np.round(c0 * g / F["res"]).astype(np.int64) - F["gl"][:2]
            for a in range(n):
                for b in range(n):
                    i, j = base[:, 0] + a, base[:, 1] + b
                    ok = (i >= 0) & (i < sh[0]) & (j >= 0) & (j < sh[1])
                    img[i[ok], j[ok]] = col
    Q, idx = A["Q"], A["idx"]
    ij = np.floor(Q["centre"][idx, :2] / F["res"]).astype(int) - F["gl"]
    ok = ((ij >= 0) & (ij < np.array(F["reach"].shape))).all(1) & _band(Q["centre"][idx, 2], F)
    for k in (5, 4, 3, 2, 1, 0):
        m = ok & (A["kind"] == k)
        img[ij[m, 0], ij[m, 1]] = KIND_RGB[KIND_NAMES[k]]
    img[F["opening"]] = KIND_RGB["explore"]
    out = _up(np.ascontiguousarray(img.transpose(1, 0, 2)[::-1]), scale)
    if scale > 1:
        # Apply crisp 1-px diagonal hatch at upscaled resolution on pixels that stayed pure UNOBS_BG
        # (never overwrites walls, hidden wall markers, or failing patches).
        is_unk = (out[:, :, 0] == UNOBS_BG[0]) & (out[:, :, 1] == UNOBS_BG[1]) & (out[:, :, 2] == UNOBS_BG[2])
        ri, ci = np.indices(out.shape[:2])
        out[is_unk & ((ri + ci) % (3 * scale) == 0)] = UNOBS_HATCH
    return out


def quality_image(A, scale=1):
    """RGB top view: finest spacing reached, worst patch per column."""
    F, Q = A["F"], A["Q"]
    sh = F["reach"].shape
    worst = np.zeros(sh)
    m = A["graded"] & _band(Q["centre"][:, 2], F)
    ij = np.floor(Q["centre"][m, :2] / F["res"]).astype(int) - F["gl"]
    ok = ((ij >= 0) & (ij < np.array(sh))).all(1)
    ach = np.where(np.isfinite(Q["achieved"][m]), Q["achieved"][m], 0.4)
    np.maximum.at(worst, (ij[ok, 0], ij[ok, 1]), ach[ok])
    img = np.full(sh + (3,), 255, np.uint8)
    img[F["open"]] = (240, 243, 247)
    if not A["summary"]["things_counted"]:
        img[A["thing_cols"]] = (236, 228, 214)
    for lv, col in zip((0.025, 0.05, 0.1, 0.2, 0.4), LEVEL_RGB):
        img[np.isclose(worst, lv)] = col
    return _up(np.ascontiguousarray(img.transpose(1, 0, 2)[::-1]), scale)


def to_json(A, path=None):
    F = A["F"]
    doc = dict(summary=A["summary"],
               actions=[{k: v for k, v in a.items() if k not in ("cell", "t", "t_full")} for a in A["actions"]],
               openings=[{k: v for k, v in o.items() if not k.startswith("_")} for o in F["openings"]],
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
        ("outside", "Failing surface outside the windows (building and things)", "outside", None))
OV_BITS = dict(things=1, under=2, behind=4, unseen=8, open=16)


def _orient(a):
    """grid (x, y, ...) -> image (row from the top, column)"""
    return np.ascontiguousarray(np.swapaxes(a, 0, 1)[::-1])


def base_image(A):
    """Neutral plan under the quality layers."""
    F = A["F"]
    img = np.full(F["reach"].shape + (3,), 255, np.uint8)
    img[F["unknown"]] = (230, 231, 235)
    img[F["open"]] = (247, 248, 250)
    img[F["nofloor"]] = (228, 239, 243)
    img[F["blocked"]] = (178, 181, 189)
    return _orient(img)


def analysis(A):
    """For the 'Surface quality' tab: area per surface class by the finest spacing reached, at
    four tolerances, and the same as map layers (worst patch per 10 cm spot), plus the
    estimated hidden surfaces. Layers are packed 3 bits per tolerance and zlib-compressed."""
    Q, F, s = A["Q"], A["F"], A["summary"]
    levels = Q["levels"]
    nl = len(levels)
    ks = int(np.argmin(np.abs(levels - s["s_req_m"])))
    f = Q["fills"][:, :nl]
    codes = np.array([np.where(ok.any(1), np.argmax(ok, 1) + 1, nl + 1) for ok in (f >= t - 1e-9 for t in TOLS)], np.uint8)
    cls, area = A["cls"], Q["area"]
    out = A["outside"] & A["indom"]
    din = A["indom"] & ~A["outside"]
    sh = F["reach"].shape
    g = A["B"]["store"].g
    res = F["res"]
    gl = F["gl"]

    def bounds(xy_lo, xy_hi):
        """Exact grid pixel bounds [p0, p1) from world coordinates (works for ANY custom patch size g)."""
        p0 = np.floor(xy_lo / res).astype(np.int64) - gl
        p1 = np.ceil(xy_hi / res).astype(np.int64) - gl
        p1 = np.maximum(p1, p0 + 1)
        return p0, p1

    def paint(lay, xy_lo, xy_hi, val, op):
        if not len(xy_lo):
            return
        p0, p1 = bounds(xy_lo, xy_hi)
        mw = int((p1[:, 0] - p0[:, 0]).max())
        mh = int((p1[:, 1] - p0[:, 1]).max())
        is_arr = np.ndim(val) > 0
        for a in range(mw):
            for b in range(mh):
                ii, jj = p0[:, 0] + a, p0[:, 1] + b
                ok = (ii < p1[:, 0]) & (jj < p1[:, 1]) & (ii >= 0) & (ii < sh[0]) & (jj >= 0) & (jj < sh[1])
                if ok.any():
                    op(lay, ii[ok], jj[ok], val[ok] if is_arr else val)

    def vmax(lay, i, j, v):
        np.maximum.at(lay, (i, j), v)

    def vor(lay, i, j, v):
        lay[i, j] |= v

    patch_lo = Q["ijk"][:, :2].astype(np.float64) * g
    patch_hi = patch_lo + g
    packed = np.zeros((len(ROWS),) + sh, np.uint16)
    rows = []
    for r, (key, name, group, k) in enumerate(ROWS):
        ix = np.flatnonzero(out if k is None else din & (cls == k))
        for t in range(len(TOLS)):
            lay = np.zeros(sh, np.uint8)
            paint(lay, patch_lo[ix], patch_hi[ix], codes[t, ix], vmax)
            packed[r] |= lay.astype(np.uint16) << (3 * t)
        a = area[ix]
        rows.append(dict(key=key, name=name, group=group, m2=round(float(a.sum()), 1),
                         lv=[[round(float(a[codes[t, ix] == c].sum()), 2) for c in range(1, nl + 2)]
                             for t in range(len(TOLS))]))
    ov = np.zeros(sh, np.uint8)
    ov[A["thing_cols"]] |= OV_BITS["things"]
    ov[A["thing_cols"] & ~F["floor_seen"]] |= OV_BITS["under"]
    hs = s["hidden"]
    hid = dict(things=hs["things_footprint_m2"], under=hs["floor_under_things_m2"],
               behind=hs["wall_behind_things_m2"], unseen=hs["wall_not_seen_m2"], open=0.0)
    P = A.get("hidden_cells")
    if P is not None and len(P):
        for code, key in ((2, "behind"), (3, "unseen"), (0, "open")):
            q = P[P[:, 3] == code]
            q0 = np.floor(q[:, :2] / g) * g
            paint(ov, q0, q0 + g, np.uint8(OV_BITS[key]), vor)
        hid["open"] = round(float((P[:, 3] == 0).sum()) * g * g, 1)
    buf = np.ascontiguousarray(packed.transpose(0, 2, 1)[:, ::-1, :]).astype("<u2").tobytes() + _orient(ov).tobytes()
    tool_tol = int(np.argmin(np.abs(np.array(TOLS) - s.get("fill_ok", 1.0))))
    n_side = max(1, int(round(g / max(s["s_req_m"], 1e-6))))
    return dict(w=int(sh[0]), h=int(sh[1]), b64=base64.b64encode(zlib.compress(buf, 9)).decode(),
                rows=rows, lab=[f"{100 * l:g} cm" for l in levels] + ["worse"], ks=ks, tool_tol=tool_tol,
                g_cm=round(100 * g, 1), n_side=n_side,
                lcol=["rgb(%d,%d,%d)" % c for c in LEVEL_RGB], lrgb=[list(c) for c in LEVEL_RGB], hid=hid)


def _traj_svg_path(tr, px, step=10, jump_m=0.8):
    """Build an SVG path for one trajectory or a list of session trajectories.
    Splits on NaNs or spatial jumps (> jump_m at native sample rate) before subsampling
    so separate walks or dropped segments never connect straight through walls."""
    segs = tr if isinstance(tr, (list, tuple)) else [tr]
    parts = []
    for seg in segs:
        seg = np.asarray(seg, float)
        if len(seg) == 0:
            continue
        valid = np.isfinite(seg[:, :2]).all(1)
        if not valid.any():
            continue
        # Split into continuous chunks at invalid rows or jumps > jump_m
        breaks = np.zeros(len(seg), bool)
        breaks[0] = True
        breaks[1:] = ~valid[1:] | ~valid[:-1] | (np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1])) > jump_m)
        starts = np.flatnonzero(breaks)
        ends = np.append(starts[1:], len(seg))
        for a, b in zip(starts, ends):
            chunk = seg[a:b]
            chunk = chunk[np.isfinite(chunk[:, :2]).all(1)]
            if len(chunk) == 0:
                continue
            sub = chunk[::step]
            if len(chunk) > 1 and (len(chunk) - 1) % step != 0:
                sub = np.vstack([sub, chunk[-1:]])
            pts = [px(p) for p in sub]
            parts.append("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts))
    return " ".join(parts)


def to_html(A, path, title=None):
    F = A["F"]; s = A["summary"]
    scale = 2                                   # page units per grid cell (0.1 m)
    H = F["reach"].shape[1] * scale; W = F["reach"].shape[0] * scale
    x0, y0 = F["gl"] * F["res"]

    def px(xy):
        return ((xy[0] - x0) / F["res"] * scale, H - (xy[1] - y0) / F["res"] * scale)
    tr_src = A["B"].get("trajs") or A["B"]["traj"]
    path_d = _traj_svg_path(tr_src, px, step=10)

    def w(xy):
        return [round(float(xy[0]), 2), round(float(xy[1]), 2)]
    g = A["B"]["store"].g                       # patch size, m
    cpx = g / F["res"] * scale                  # ... in page units

    def cells(a):
        """Top-view squares (upper-left corners) of the patches action a is about."""
        c = A["Q"]["centre"][A["idx"][a["t"]], :2]
        q = np.unique(np.floor(c / g).astype(int), axis=0)
        return np.column_stack([(q[:, 0] * g - x0) / F["res"] * scale,
                                H - ((q[:, 1] + 1) * g - y0) / F["res"] * scale]).round().astype(int).ravel().tolist()
    items = [dict(id=a["id"], kind=a["kind"], x=px(a["xy"])[0], y=px(a["xy"])[1],
                  tx=px(a["target"])[0], ty=px(a["target"])[1], gain=a["gain_m2"], gain_pct=a.get("gain_pct", 0.0),
                  roi=a.get("roi"), prio=a.get("priority", "high"), clr=a.get("clearance_m"),
                  walk=a["walk_m"], z=a["target_z"], floor=s["floor_z"], w=w(a["xy"]), tw=w(a["target"]),
                  area=a["area_m2"], uarea=a.get("unique_area_m2", a["area_m2"]),
                  new=a["new_m2"], closer=a["closer_m2"], same=a["same_m2"],
                  types=sorted([[TYPE_TEXT[k], v] for k, v in a["types"].items() if v >= 0.05], key=lambda t: -t[1]),
                  pts=cells(a)) for a in A["actions"]]
    for i, o in enumerate(F["openings"], 1):
        items.append(dict(id=f"O{i}", kind="explore", prio="high", x=px(o["xy"])[0], y=px(o["xy"])[1], tx=None, ty=None,
                          gain=None, gain_pct=0.0, roi=None, walk=o["walk_m"], opening=o["width_m"], beyond=o["beyond_m2"],
                          w=w(o["xy"]), tw=None))
    # fr: page unit -> scan coordinates, for places the operator adds on the map
    data = dict(items=items, W=W, H=H, s=s, text=dict(KIND_TEXT, added="Added by you: the list missed this"),
                col=dict({k: "rgb(%d,%d,%d)" % v for k, v in KIND_RGB.items()}, added="rgb(71,85,105)"),
                leg=plan_legend(), metcol=_css(MET_RGB), walkcol=WALK_CSS, tgcol=TARGET_CSS,
                hidcol=dict(things=list(THING_RGB), under=[120, 100, 75], behind=list(PRESUMED_RGB),
                            unseen=list(UNOBS_RGB), open=[13, 148, 136]),
                fr=dict(x0=float(x0), y0=float(y0), m=float(F["res"]) / scale),
                cpx=cpx, rpx=s["range_m"] / F["res"] * scale, upm=scale / F["res"], qa=analysis(A))
    html = _PAGE.replace("__TITLE__", title or f"Scan check: {s['scan']}") \
        .replace("__FLOOR__", _png(floor_image(A, scale=2))).replace("__BASE__", _png(base_image(A))) \
        .replace("__PATH__", path_d).replace("__DATA__", json.dumps(data))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f9;--card:#fff;--ink:#16181d;--mute:#5b6578;--line:#e2e6ee;--acc:#1d4ed8;--acc-bg:#2563eb}
@media (prefers-color-scheme:dark){:root{--bg:#0e1117;--card:#161b24;--ink:#eef2f7;--mute:#9fb0c7;--line:#273041;--acc:#60a5fa;--acc-bg:#2563eb}}
*{box-sizing:border-box;min-width:0}html,body{max-width:100vw;overflow-x:clip}
.panel{scrollbar-width:thin;scrollbar-color:var(--line) transparent}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
header{display:flex;flex-wrap:wrap;align-items:center;gap:8px 16px;padding:11px 16px 10px}
header .ttl{flex:1 1 320px}h1{font-size:17px;margin:0 0 2px;letter-spacing:-.01em}.sub{color:var(--mute);font-size:12.5px}
.tabs{display:flex;gap:6px;flex:0 1 340px;min-width:240px}
.tabs button{flex:1;padding:8px 10px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);font:500 14px/1.2 inherit;cursor:pointer;transition:border-color .15s,background .15s}
.tabs button:hover{border-color:color-mix(in srgb,var(--acc) 55%,var(--line))}
.tabs button.on{border-color:var(--acc);background:color-mix(in srgb,var(--acc) 12%,var(--card));color:var(--acc);font-weight:600}
.mapwrap{position:relative;margin:0 16px;height:62vh;min-height:300px;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#f8fafc;touch-action:none;cursor:grab;outline:none;user-select:none;-webkit-user-select:none}
.mapwrap:focus-visible{box-shadow:0 0 0 2px var(--acc)}.mapwrap.drag{cursor:grabbing}.mapwrap.adding{cursor:crosshair}
#svg{position:absolute;inset:0;width:100%;height:100%;display:block}
.ctl{position:absolute;right:10px;top:10px;display:flex;flex-direction:column;gap:6px;z-index:5}
.ctl button{width:40px;height:40px;border-radius:10px;border:1px solid #cbd5e1;background:rgba(255,255,255,.94);color:#161c2a;font:600 18px/1 system-ui,sans-serif;box-shadow:0 2px 6px rgba(15,23,42,.14);cursor:pointer;padding:0}
.ctl button:hover{background:#f1f5f9}
.mapleg{position:absolute;left:10px;top:10px;z-index:5;max-width:286px;background:rgba(255,255,255,.94);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border:1px solid #cbd5e1;border-radius:10px;box-shadow:0 3px 12px rgba(15,23,42,.13);color:#161c2a;font-size:11px;line-height:1.25;overflow:hidden}
.mapleg .mlhd{display:flex;align-items:center;justify-content:space-between;gap:8px;width:100%;border:0;background:none;color:#161c2a;font:700 10.5px/1 system-ui,sans-serif;text-transform:uppercase;letter-spacing:.05em;padding:7px 10px;cursor:pointer}
.mapleg .mlhd:hover{background:rgba(15,23,42,.04)}
.mapleg .mlbody{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 10px;padding:6px 10px 8px;border-top:1px solid rgba(15,23,42,.08)}
.mapleg.col .mlbody{display:none}
.mapleg .mlsep{grid-column:1/-1;height:1px;background:rgba(15,23,42,.09);margin:2px 0}
.mapleg span{display:flex;align-items:center;gap:5px;white-space:nowrap}
.mapleg i{flex:none;display:inline-block;width:10px;height:10px;border-radius:2px;border:1px solid rgba(15,23,42,.22)}
.mapleg .dot{border-radius:50%;border-color:rgba(15,23,42,.2)}.mapleg .sq{border-radius:3px;border-color:rgba(15,23,42,.2)}
.mapleg .hx{border:0;width:11px;height:11px;clip-path:polygon(50% 0%,95% 25%,95% 75%,50% 100%,5% 75%,5% 25%)}
.mapleg .ln{height:4px;width:14px;border-radius:2px;border:0;box-shadow:0 0 0 1.5px #fff,0 0 0 2.3px rgba(15,23,42,.2)}
.mapleg .tg{border-color:#713f12}.mapleg .rg{background:none!important;border:1.8px dashed #e67310;border-radius:50%}
.mapleg.qmode{max-width:268px}
.scale{position:absolute;left:10px;bottom:10px;font:600 12px/1.2 system-ui,sans-serif;color:#161c2a;background:rgba(255,255,255,.94);padding:4px 9px 5px;border-radius:6px;border:1px solid #cbd5e1;box-shadow:0 1px 4px rgba(15,23,42,.1);pointer-events:none;z-index:4}
.scale i{display:block;height:6px;border:2px solid #161c2a;border-top:0;margin-top:2px}
.hint{position:absolute;right:10px;bottom:10px;font-size:11px;color:#475569;background:rgba(255,255,255,.92);border:1px solid #e2e8f0;padding:3px 8px;border-radius:5px;pointer-events:none;z-index:4}
.hint .tch{display:none}
@media (pointer:coarse),(max-width:899px){.hint .dsk{display:none}.hint .tch{display:inline}}
.panel{padding:4px 0 0}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:8px 16px 6px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 10px}
.tile b{display:block;font-size:19px;font-variant-numeric:tabular-nums}.tile span{font-size:12px;color:var(--mute)}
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
.box{margin:10px 16px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.box h3{margin:0 0 6px;font-size:12px;color:var(--mute);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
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
.hr{display:grid;grid-template-columns:12px 1fr auto 38px;gap:8px;align-items:center;padding:7px 0;border-top:1px solid var(--line);font-size:14px}
.hr:first-of-type{border-top:0}.hr i{width:12px;height:12px;border-radius:3px;display:block}.hr .v{font-variant-numeric:tabular-nums;font-size:13px;color:var(--mute)}
.lgd{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:12px;color:var(--mute);margin-top:8px}
.linkbtn{border:0;background:none;color:var(--acc);font:inherit;cursor:pointer;padding:0;text-decoration:underline}
details{margin:10px 16px 20px;font-size:13px;color:var(--mute)}summary{cursor:pointer;color:var(--ink);font-weight:600}details p{margin:6px 0}
@media (max-width:899px){
 .mapwrap{position:sticky;top:0;z-index:20;height:42vh;min-height:240px;margin:0;border-radius:0;border-left:0;border-right:0}
 .mapleg{max-width:calc(100% - 68px)}
 .act{scroll-margin-top:44vh}
}
@media (min-width:900px){
 body{height:100vh;display:flex;flex-direction:column;overflow:hidden}
 .main{flex:1;min-height:0;display:grid;grid-template-columns:minmax(0,1fr) 440px;grid-template-rows:minmax(0,1fr)}
 .mapwrap{height:auto;min-height:0;margin:0 0 16px 16px}
 .panel{overflow-y:auto;padding:0}
}
</style></head><body>
<header><div class="ttl"><h1>__TITLE__</h1><div class="sub" id="sub"></div></div>
<div class="tabs"><button id="t0" class="on">Where to go</button><button id="t1">Surface quality</button></div></header>
<div class="main">
<div class="mapwrap" id="map" tabindex="0" aria-label="Map. Drag to move, scroll or plus and minus to zoom, arrow keys to move, 0 for the whole map.">
<svg id="svg" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid meet">
<image id="img0" href="data:image/png;base64,__FLOOR__"/>
<g id="qg" style="display:none"><image id="imgb" href="data:image/png;base64,__BASE__"/><image id="imgq"/></g>
<path id="walkc" d="__PATH__" fill="none" stroke="#fff" stroke-width="6.4" opacity=".95" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
<path id="walk" d="__PATH__" fill="none" stroke="#111827" stroke-width="3.2" opacity=".96" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
<g id="hl" style="pointer-events:none"></g><g id="leaders" style="pointer-events:none"></g><g id="marks"></g></svg>
<div class="mapleg" id="mapleg"><button type="button" class="mlhd" id="mltog" aria-expanded="true"><span>Legend</span><span id="mlarr">▾</span></button><div class="mlbody" id="mlbody"></div></div>
<div class="ctl"><button id="zi" title="Zoom in (+)" aria-label="Zoom in">+</button><button id="zo" title="Zoom out (−)" aria-label="Zoom out">−</button><button id="zf" title="Whole map (0)" aria-label="Whole map">⤢</button></div>
<div class="scale" id="scale"></div>
<div class="hint"><span class="dsk">drag to move · scroll to zoom · arrows, + − 0</span><span class="tch">drag to pan · pinch to zoom</span></div>
</div>
<div class="panel" id="panel">
<div id="pP">
<div class="tiles" id="tiles"></div>
<div class="bar" id="bar"></div>
<details class="bkd" id="bkd"><summary id="bkdsum"></summary><div class="legend" id="legend"></div></details>
<div class="ctrlrow"><span class="seg" id="sortbar"><button data-sort="roi" class="on">Best ROI</button><button data-sort="gain">Largest m²</button></span><button id="tminor" class="pillbtn"></button></div>
<h2 id="listhd">Priority places to go</h2><div class="list" id="list"></div>
<details class="recs" id="recs"></details>
<div class="foot" id="foot"></div>
<div class="toolfoot"><div class="tools"><button id="add">+ Add a place</button><button id="save">Save labels</button></div><div class="note" id="saved"></div></div>
</div>
<div id="pQ" style="display:none"></div>
</div></div>
<script>
const D=__DATA__, s=D.s, QA=D.qa, NS='http://www.w3.org/2000/svg';
const $=id=>document.getElementById(id), svg=$('svg'), wrap=$('map'), marks=$('marks'), leaders=$('leaders'), hl=$('hl'), list=$('list');
const fmt=v=>v>=100?Math.round(v).toLocaleString('en'):v.toFixed(1);
// R is a 3D (slant) range: a target dz above/below the sensor is in range within sqrt(R^2 - dz^2) horizontally
const hReach=a=>{if(!a||!a.z) return s.range_m; const sh=a.floor+s.sensor_height_m;
 const dz=Math.max(Math.abs(a.z[0]-sh),Math.abs(a.z[1]-sh)); return Math.sqrt(Math.max(0,s.range_m*s.range_m-dz*dz));};
for(const i of ['img0','imgb','imgq']){const e=$(i);e.setAttribute('width',D.W);e.setAttribute('height',D.H);e.setAttribute('preserveAspectRatio','none');e.style.imageRendering='pixelated';}
const ms=(s.sensor&&s.sensor.min_space)||{r_min_m:s.r_min_m||0.5,min_one_wall_width_m:0.75,min_both_walls_width_m:1.0};
const tolLbl=QA.tool_tol===0?'0 gaps':`${QA.tool_tol} empty cell${QA.tool_tol>1?'s':''} allowed`;
const exParts=[]; if(s.outside_m2>0) exParts.push(`${Math.round(s.outside_m2)} m² outside`);
if(!s.things_counted) exParts.push(`${Math.round(s.things_m2)} m² furniture`);
$('sub').textContent=`${+(s.s_req_m*100).toFixed(1)} cm spacing (${tolLbl}) · range ${ms.r_min_m}–${s.range_m} m · min width ${ms.min_one_wall_width_m}–${ms.min_both_walls_width_m} m`+
 (s.things_counted?(exParts.length?` · ${exParts.join(' & ')} excluded`:'')+' · furniture counted':(exParts.length?` · ${exParts.join(' & ')} excluded`:''));

// ---------- map: pan and zoom like a web map ----------
let vb={x:0,y:0,w:D.W,h:D.H}, anim=0, last=null;
const CW=()=>wrap.clientWidth||1, CH=()=>wrap.clientHeight||1;
const kFit=()=>Math.max(D.W/CW(),D.H/CH())*1.04, clampK=k=>Math.min(kFit()*1.6,Math.max(0.04,k));
const cur=()=>({cx:vb.x+vb.w/2,cy:vb.y+vb.h/2,k:vb.w/CW()});
function setView(cx,cy,k){k=clampK(k); cx=Math.min(D.W,Math.max(0,cx)); cy=Math.min(D.H,Math.max(0,cy));
 vb={x:cx-k*CW()/2,y:cy-k*CH()/2,w:k*CW(),h:k*CH()}; last={cx,cy,k}; svg.setAttribute('viewBox',`${vb.x} ${vb.y} ${vb.w} ${vb.h}`); onView(k);}
const fitView=()=>({cx:D.W/2,cy:D.H/2,k:kFit()});
function animTo(t,ms=280){cancelAnimationFrame(anim); const a=cur(),t0=performance.now(),l0=Math.log(a.k),l1=Math.log(clampK(t.k));
 const step=now=>{let u=Math.min(1,(now-t0)/ms); u=1-Math.pow(1-u,3);
  setView(a.cx+(t.cx-a.cx)*u,a.cy+(t.cy-a.cy)*u,Math.exp(l0+(l1-l0)*u)); if(u<1) anim=requestAnimationFrame(step);};
 anim=requestAnimationFrame(step);}
function zoomTarget(px,py,f){const c=cur(),k2=clampK(c.k/f),ux=vb.x+px*c.k,uy=vb.y+py*c.k;
 return {cx:ux-px*k2+k2*CW()/2,cy:uy-py*k2+k2*CH()/2,k:k2};}
const zoomAt=(px,py,f)=>{const t=zoomTarget(px,py,f); setView(t.cx,t.cy,t.k);};
const local=e=>{const r=wrap.getBoundingClientRect(); return [e.clientX-r.left,e.clientY-r.top];};
function onView(k){
 const pins=[];
 for(const g of marks.children) if(g.dataset&&g.dataset.x){
  const x=+g.dataset.x, y=+g.dataset.y, r=+(g.dataset.r||13), fix=g.dataset.sel==='1';
  pins.push({g,x,y,sx:x/k,sy:y/k,ox:x/k,oy:y/k,r,fix,col:g.dataset.col||'#333'});
 }
 // Soft screen-space repulsion so nearby markers never bury each other at overview zoom;
 // disappears smoothly to 0 px offset as you zoom in.
 for(let it=0;it<7;it++){
  for(let i=0;i<pins.length;i++){
   for(let j=i+1;j<pins.length;j++){
    const a=pins[i], b=pins[j], minD=a.r+b.r+3;
    let dx=b.sx-a.sx, dy=b.sy-a.sy, d=Math.hypot(dx,dy);
    if(d<minD){
     if(d<0.01){const ang=(i*2.399+j*1.1); dx=Math.cos(ang); dy=Math.sin(ang); d=1;}
     const push=(minD-d)*0.55, ux=dx/d, uy=dy/d;
     const wa=a.fix?0:(b.fix?1:0.5), wb=b.fix?0:(a.fix?1:0.5);
     a.sx-=ux*push*wa; a.sy-=uy*push*wa; b.sx+=ux*push*wb; b.sy+=uy*push*wb;
    }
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
 const mpp=k/D.upm, want=110*mpp, nice=[0.5,1,2,5,10,20,50,100,200].filter(v=>v<=want).pop()||0.5;
 $('scale').innerHTML=`${nice} m<i style="width:${Math.round(nice/mpp)}px"></i>`;}
const pts=new Map(); let drag=null, moved=false, pinch=null, hover=false;
wrap.addEventListener('pointerdown',e=>{
 if(e.pointerType==='mouse'&&e.button!==0) return;
 if(e.target.closest('.ctl,.mapleg')) return;
 cancelAnimationFrame(anim); pts.set(e.pointerId,{x:e.clientX,y:e.clientY});
 if(pts.size===1){drag={x:e.clientX,y:e.clientY,vx:vb.x,vy:vb.y,id:e.pointerId}; moved=false;}
 else if(pts.size===2){const [a,b]=[...pts.values()]; pinch={d:Math.hypot(a.x-b.x,a.y-b.y),m:{x:(a.x+b.x)/2,y:(a.y+b.y)/2}}; moved=true;
  for(const id of pts.keys()) try{wrap.setPointerCapture(id)}catch(_){}}});
wrap.addEventListener('pointermove',e=>{ if(!pts.has(e.pointerId)) return; pts.set(e.pointerId,{x:e.clientX,y:e.clientY});
 if(pts.size>=2&&pinch){const [a,b]=[...pts.values()], d=Math.hypot(a.x-b.x,a.y-b.y), m={x:(a.x+b.x)/2,y:(a.y+b.y)/2}, r=wrap.getBoundingClientRect(), c=cur();
  setView(c.cx-(m.x-pinch.m.x)*c.k,c.cy-(m.y-pinch.m.y)*c.k,c.k); zoomAt(m.x-r.left,m.y-r.top,d/Math.max(pinch.d,1)); pinch={d,m}; return;}
 if(drag&&e.pointerId===drag.id){const dx=e.clientX-drag.x, dy=e.clientY-drag.y;
  if(!moved&&Math.hypot(dx,dy)>4){moved=true; wrap.classList.add('drag'); try{wrap.setPointerCapture(e.pointerId)}catch(_){}}
  if(moved){const k=cur().k; setView(drag.vx-dx*k+vb.w/2,drag.vy-dy*k+vb.h/2,k);}}});
const up=e=>{pts.delete(e.pointerId); if(pts.size<2) pinch=null;
 if(!pts.size){wrap.classList.remove('drag'); drag=null;}
 else{const [id,p]=[...pts.entries()][0]; drag={x:p.x,y:p.y,vx:vb.x,vy:vb.y,id};}};
wrap.addEventListener('pointerup',up); wrap.addEventListener('pointercancel',up);
wrap.addEventListener('click',e=>{if(moved){e.stopPropagation(); e.preventDefault(); moved=false;}},true);
wrap.addEventListener('wheel',e=>{e.preventDefault(); cancelAnimationFrame(anim); const [x,y]=local(e), dy=e.deltaMode===1?e.deltaY*33:e.deltaMode===2?e.deltaY*400:e.deltaY;
 zoomAt(x,y,Math.exp(-Math.max(-300,Math.min(300,dy))*0.0022));},{passive:false});
wrap.addEventListener('dblclick',e=>{if(e.target.closest('.ctl,.mapleg,#marks')) return; const [x,y]=local(e); animTo(zoomTarget(x,y,e.shiftKey?0.5:2),250);});
wrap.addEventListener('mouseenter',()=>hover=true); wrap.addEventListener('mouseleave',()=>hover=false);
document.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.metaKey||e.altKey) return;
 const inMap=document.activeElement===wrap||(hover&&!(e.target.closest&&e.target.closest('input,button,select,textarea')));
 if(!inMap) return;
 const c=cur(), st=0.3; let t=null;
 switch(e.key){
  case 'ArrowLeft': t={cx:c.cx-vb.w*st,cy:c.cy,k:c.k}; break; case 'ArrowRight': t={cx:c.cx+vb.w*st,cy:c.cy,k:c.k}; break;
  case 'ArrowUp': t={cx:c.cx,cy:c.cy-vb.h*st,k:c.k}; break; case 'ArrowDown': t={cx:c.cx,cy:c.cy+vb.h*st,k:c.k}; break;
  case '+': case '=': t=zoomTarget(CW()/2,CH()/2,1.8); break; case '-': case '_': t=zoomTarget(CW()/2,CH()/2,1/1.8); break;
  case '0': case 'Home': t=fitView(); break;
  case 'Escape': if(adding) setadd(false); else if(sel!=null){sel=null; draw();} e.preventDefault(); return;
  default: return;}
 e.preventDefault(); animTo(t,180);});
$('zi').onclick=()=>animTo(zoomTarget(CW()/2,CH()/2,1.8)); $('zo').onclick=()=>animTo(zoomTarget(CW()/2,CH()/2,1/1.8)); $('zf').onclick=()=>animTo(fitView());
const reflow=()=>{if(!wrap.clientWidth||!wrap.clientHeight) return; if(!last){const f=fitView(); setView(f.cx,f.cy,f.k);} else setView(last.cx,last.cy,last.k);};
if(window.ResizeObserver) new ResizeObserver(reflow).observe(wrap); else window.addEventListener('resize',reflow);

// ---------- tab 1: where to go ----------
const k=s.deficit_by_kind;
const parts=[['met',s.met_m2,D.metcol,'meets requirement'],['closer',k.closer,D.col.closer,'stand closer'],['enter',k.enter,D.col.enter,'enter a space'],
 ['explore',k.explore,D.col.explore,'not seen yet'],['blocked',k.blocked,D.col.blocked,'view blocked'],['beyond',k.beyond,D.col.beyond,'out of reach'],
 ...(k.again?[['again',k.again,'#d9c88e','seen before, no spot '+Math.round(100*(1-s.closer_frac))+'% closer']]:[]),
 ['limit',k.limit,'#b9a26a','seen from within '+(s.range_m/2).toFixed(1)+' m, still gappy']];
$('bar').innerHTML=parts.map(p=>`<div style="flex:${p[1]};background:${p[2]}"></div>`).join('');
$('bkdsum').innerHTML=`<span>${fmt(s.met_m2)} m² met · ${fmt(s.deficit_m2)} m² failing</span><b>Breakdown ▾</b>`;
$('legend').innerHTML=parts.map(p=>`<span><i style="background:${p[2]}"></i>${p[3]} ${fmt(p[1])} m²</span>`).join('');
const LEG_PLAN=D.leg.map(([bg,lbl,c])=>(c==='ln'?'<div class="mlsep"></div>':'')+`<span><i class="${c}" style="background:${bg}"></i>${lbl}</span>`).join('');
const LEG_QUAL=QA.lab.map((l,i)=>`<span><i style="background:${QA.lcol[i]}"></i>${l}</span>`).join('')+
 `<div class="mlsep"></div>`+
 `<span><i style="background:rgb(${D.hidcol.unseen.join(',')})"></i>Unobserved wall</span>`+
 `<span><i style="background:rgb(${D.hidcol.behind.join(',')})"></i>Presumed wall</span>`+
 `<span><i style="background:rgb(${D.hidcol.things.join(',')})"></i>Furniture</span>`+
 `<span><i style="background:rgb(228,239,243)"></i>Window / no floor</span>`+
 `<span><i class="ln" style="background:${D.walkcol}"></i>Your walk</span>`;
let legOpen=window.innerWidth>=900, legPinned=false;
function renderLeg(){
 $('mapleg').classList.toggle('col',!legOpen);
 $('mapleg').classList.toggle('qmode',tab===1);
 $('mltog').setAttribute('aria-expanded',String(legOpen));
 $('mlarr').textContent=legOpen?'▾':'▸';
 $('mlbody').innerHTML=tab===1?LEG_QUAL:LEG_PLAN;
}
$('mltog').onclick=e=>{e.stopPropagation(); legOpen=!legOpen; legPinned=true; renderLeg();};
window.addEventListener('resize',()=>{if(!legPinned){const want=window.innerWidth>=900; if(want!==legOpen){legOpen=want; renderLeg();}}});
const recs=s.recommendations||[];
if(recs.length) $('recs').innerHTML=`<summary>General scanning recommendations (${recs.length})</summary><ul>`+recs.map(r=>`<li>${r}</li>`).join('')+`</ul>`;
else $('recs').style.display='none';
// Labels: what the operator says about each place. 'missed' confirms it; the others take it off the list.
// Kept in the browser, written to labels_<scan>.json with "Save labels". Positions are in scan coordinates,
// so a label still finds its place when the scan is assessed again and the numbering changes.
const LAB=[['missed','Missed'],['done','Rescanned'],['outside','Outside'],['glass','Behind glass'],['closed','No access'],['unwanted','Not wanted'],['wrong','Nothing there']];
const LABN=Object.fromEntries(LAB), KEY=`labels-${s.scan}-s${Math.round(s.s_req_m*1000)}mm-${s.things_counted?'things':'building'}-fill${s.fill_ok??1}`;
let st={labels:{},added:[]}; try{const o=JSON.parse(localStorage.getItem(KEY)||localStorage.getItem('labels-'+s.scan)||'null'); if(o&&o.labels&&o.added) st=o;}catch(e){}
const relabeled={};
for(const [id,l] of Object.entries(st.labels)){
 const pool=D.items.concat(st.added);
 let a=pool.find(i=>String(i.id)===id&&Math.hypot(i.w[0]-l.xy[0],i.w[1]-l.xy[1])<=0.5);
 if(!a){let best=0.5; for(const i of pool){const d=Math.hypot(i.w[0]-l.xy[0],i.w[1]-l.xy[1]); if(d<=best){best=d; a=i;}}}
 if(a) relabeled[String(a.id)]={xy:a.w,l:l.l};
}
st.labels=relabeled;
const keep=()=>{try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}};
const all=()=>D.items.concat(st.added), lab=a=>(st.labels[a.id]||{l:[]}).l, off=a=>lab(a).some(k=>k!=='missed');
const isDone=a=>lab(a).includes('done');
const isExcl=a=>lab(a).some(k=>k!=='missed'&&k!=='done');
const isMinor=a=>a.prio==='minor';
let showMinor=false, sortMode='roi';
function tog(a,k){const e=st.labels[a.id]||(st.labels[a.id]={xy:a.w,l:[]}), i=e.l.indexOf(k); i<0?e.l.push(k):e.l.splice(i,1);
 if(!e.l.length) delete st.labels[a.id]; keep(); draw();}
let sel=null;
function visibleItems(){
 const base=all().filter(a=>showMinor||!isMinor(a)||a.id===sel);
 const kindOrd={closer:0,enter:1,explore:2,added:3};
 return base.slice().sort((a,b)=>{
  const pm=(isMinor(a)?1:0)-(isMinor(b)?1:0); if(pm) return pm;
  // ROI exists only for reachable stops, so "Best ROI" groups by kind; "Largest m²" ranks all places by gain
  if(sortMode==='roi'){const ko=(kindOrd[a.kind]??9)-(kindOrd[b.kind]??9); if(ko) return ko;
   const ra=a.roi??-1, rb=b.roi??-1; if(ra!==rb) return rb-ra;}
  return (b.gain??-1)-(a.gain??-1);
 });
}
function draw(){
 marks.innerHTML=''; hl.innerHTML=''; list.innerHTML='';
 const vis=visibleItems();
 const actScope=all().filter(a=>(showMinor||!isMinor(a))&&!off(a));
 const nMinor=all().filter(a=>isMinor(a)).length;
 const nPrioOpen=all().filter(a=>!isMinor(a)&&!off(a)).length;
 const nOpenings=all().filter(a=>a.opening&&!off(a)).length;
 const nPrioStops=nPrioOpen-nOpenings;
 const exclArea=all().filter(a=>isExcl(a)&&a.uarea!=null).reduce((u,a)=>u+a.uarea,0);
 const doneGain=all().filter(a=>isDone(a)&&!isExcl(a)&&a.gain!=null).reduce((u,a)=>u+a.gain,0);
 const effTot=Math.max(s.surface_m2-exclArea, s.met_m2, 1e-6);
 const curMet=Math.min(effTot, s.met_m2+doneGain);
 const curPct=100*curMet/effTot;
 const visGain=actScope.reduce((u,a)=>u+(a.gain||0),0);
 const visPct=effTot>0?100*visGain/effTot:0;
 const projPct=Math.min(100,curPct+visPct);
 const t1Sub=exclArea>0||doneGain>0
  ?`of ${fmt(effTot)} m² in-scope`+(exclArea>0?` (${fmt(exclArea)} m² excluded)`:'')+(doneGain>0?` (incl. +${fmt(doneGain)} m² expected from places marked rescanned; reassess to measure)`:'')
  :`of ${fmt(s.surface_m2)} m² ${s.things_counted?'surface':'building surface'} meets it`;
 const openNote=nOpenings>0?` · ${nPrioStops} stops, ${nOpenings} openings`:'';
 $('tiles').innerHTML=
  `<div class="tile"><b>${curPct.toFixed(1)}%</b><span>${t1Sub}</span></div>`+
  `<div class="tile"><b>+${visPct.toFixed(1)}%</b><span>→ ${projPct.toFixed(1)}% (+${fmt(visGain)} m² expected)</span></div>`+
  `<div class="tile"><b id="ntogo">${actScope.length}</b><span>${showMinor?'total places':`priority${nOpenings>0?` (${nPrioStops} stops, ${nOpenings} openings)`:''}`+(nMinor?` · ${nMinor} minor hidden`:'')}</span></div>`;
 $('tminor').style.display=nMinor?'':'none';
 $('tminor').textContent=showMinor?`Hide minor touch-ups (${nMinor})`:`Show minor touch-ups (${nMinor})`;
 $('listhd').textContent=showMinor?`All places to go · ${nPrioOpen} priority, ${nMinor} minor`:`Priority places to go${openNote||` (${nPrioOpen})`}`;
 for(const b of $('sortbar').children) b.className=b.dataset.sort===sortMode?'on':'';
 const cs=all().find(i=>i.id===sel);
 if(cs&&cs.pts){let d=''; const q=D.cpx; for(let i=0;i<cs.pts.length;i+=2) d+=`M${cs.pts[i]} ${cs.pts[i+1]}h${q}v${q}h${-q}z`;
  const rh=hReach(cs), rhpx=D.rpx*rh/s.range_m;
  hl.innerHTML=`<circle cx="${cs.x}" cy="${cs.y}" r="${D.rpx}" fill="none" stroke="${D.col[cs.kind]}" stroke-width="2.2" stroke-dasharray="7 5" vector-effect="non-scaling-stroke" opacity=".9"><title>${s.range_m} m range (3D), for surfaces at sensor height</title></circle>`+
   (rh<0.95*s.range_m?`<circle cx="${cs.x}" cy="${cs.y}" r="${rhpx}" fill="none" stroke="${D.col[cs.kind]}" stroke-width="1.6" stroke-dasharray="2 4" vector-effect="non-scaling-stroke" opacity=".88"><title>${rh.toFixed(1)} m horizontal reach for this place's highest/lowest targets</title></circle>`:'')+
   `<path d="${d}" fill="${D.tgcol}" fill-opacity=".88" stroke="#713f12" stroke-width=".85" vector-effect="non-scaling-stroke"/>`;}
 for(const a of vis) if(a.tx!=null&&sel!==a.id){const l=document.createElementNS(NS,'line');
  for(const [n,v] of [['x1',a.x],['y1',a.y],['x2',a.tx],['y2',a.ty],['stroke',D.col[a.kind]],['stroke-width',isMinor(a)?1.5:2.5],['stroke-dasharray','6 5'],['vector-effect','non-scaling-stroke'],['opacity',off(a)?.25:isMinor(a)?.5:.9]]) l.setAttribute(n,v);
  l.style.pointerEvents='none'; marks.appendChild(l);}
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
  g.addEventListener('click',e=>{e.stopPropagation(); pick(a.id,true);}); marks.appendChild(g);}
 for(const a of vis){
  const c=D.col[a.kind], L=lab(a), el=document.createElement('div'); el.className='act'+(sel===a.id?' sel':'')+(off(a)?' done':'')+(isMinor(a)?' minor':''); el.id='a'+a.id;
  let what=D.text[a.kind], more=[], quiet=[];
  if(a.opening){what='Opening not walked into'; more.push(`${a.opening} m wide, ${fmt(a.beyond)} m² unseen behind`);}
  if(isMinor(a)) quiet.push('minor');
  if(a.types&&a.types.length) more.push('mostly '+a.types.slice(0,2).map(t=>t[0]).join(' and '));
  if(a.z){const lo=a.z[0]-a.floor, hi=a.z[1]-a.floor, rh=hReach(a); more.push(`${Math.max(0,lo).toFixed(1)}–${hi.toFixed(1)} m high`+(rh<0.95*s.range_m?` (in range within ${rh.toFixed(1)} m horizontally)`:''));}
  if(a.clr!=null) quiet.push(`${a.clr.toFixed(2)} m clr`);
  if(a.roi!=null) quiet.push(`ROI ${a.roi.toFixed(2)}`);
  const walkHtml=a.walk!=null?`<span class="walkb">· ${a.walk} m walk</span>`:'';
  const numCls=a.kind==='enter'?'num sq':(a.kind==='explore'?'num hx':'num');
  el.innerHTML=`<div class="${numCls}" style="background:${c}">${a.id}</div><div><div class="whatrow"><span class="what">${what}</span>${walkHtml}</div>`+
   `<div class="meta">${more.map(x=>`<span>${x}</span>`).join('')}${quiet.length?`<span class="q">${quiet.join(' · ')}</span>`:''}</div>`+
   (L.length?`<small class="tag">${L.map(k=>LABN[k]).join(' · ')}</small>`:'')+`</div>`+
   `<div class="gain">${a.gain!=null?'+'+fmt(a.gain)+' m²<small>+'+a.gain_pct.toFixed(2)+'%</small>':''}</div>`;
  el.onclick=()=>pick(a.id,false);
  if(sel===a.id&&a.area!=null){const d=document.createElement('div'); d.className='why';
   d.innerHTML=`<b>${fmt(a.area)} m²</b> in view from here fails the requirement (yellow on the map; adds <b>+${a.gain_pct.toFixed(2)}%</b> overall):`+
    `<br>${fmt(a.new)} m² was never seen from within ${s.range_m} m`+
    (a.closer>0?`; ${fmt(a.closer)} m² was, but from further away than from here`:'')+
    (a.same>0?`; ${fmt(a.same)} m² was already seen from as close, so a second pass counts for ${Math.round(100*s.same_frac)}%`:'')+`.`+
    `<br>${a.types.map(t=>`${t[0]} ${fmt(t[1])}`).join(' · ')} m²`;
   el.appendChild(d);}
  if(sel===a.id){const box=document.createElement('div'); box.className='chips';
   const mkRow=(lbl)=>{const r=document.createElement('div'); r.className='chipgrp'; r.innerHTML=`<span class="clbl">${lbl}</span>`; box.appendChild(r); return r;};
   const chip=(row,txt,on,f,cls='')=>{const b=document.createElement('button'); b.textContent=txt; if(cls) b.classList.add(cls); if(on) b.classList.add('on'); b.onclick=e=>{e.stopPropagation(); f();}; row.appendChild(b);};
   const r1=mkRow('Status'), r2=mkRow('Skip');
   chip(r1,'✓ Rescanned',L.includes('done'),()=>tog(a,'done'),'ok');
   chip(r1,'Missed',L.includes('missed'),()=>tog(a,'missed'));
   for(const [k,txt] of LAB) if(k!=='done'&&k!=='missed'&&!(a.kind==='added'&&k==='wrong')) chip(r2,txt,L.includes(k),()=>tog(a,k));
   if(a.kind==='added') chip(r2,'Remove',false,()=>{st.added=st.added.filter(i=>i.id!==a.id); delete st.labels[a.id]; sel=null; keep(); draw();});
   el.appendChild(box);}
  list.appendChild(el);}
 const nLbl=Object.keys(st.labels).length;
 $('save').textContent=nLbl?`Save labels (${nLbl})`:'Save labels';
 $('save').classList.toggle('haslbl',nLbl>0);
 onView(cur().k);}
$('tminor').onclick=()=>{showMinor=!showMinor; draw();};
$('sortbar').onclick=e=>{const b=e.target.closest('[data-sort]'); if(b){sortMode=b.dataset.sort; draw();}};
function pick(id,fromMap){sel=sel===id?null:id; draw(); if(sel==null) return;
 const a=all().find(i=>i.id===id);
 if(fromMap) $('a'+id).scrollIntoView({behavior:'smooth',block:'nearest'});
 else animTo({cx:a.x,cy:a.y,k:Math.min(cur().k,2.6*D.rpx/Math.min(CW(),CH()))});}
const addb=$('add'); let adding=false;
const setadd=v=>{adding=v; addb.className=v?'on':''; wrap.classList.toggle('adding',v); addb.textContent=v?'Tap the map (Esc: cancel)':'+ Add a place';};
addb.onclick=()=>setadd(!adding);
svg.addEventListener('click',e=>{ if(!adding||e.target.closest('#marks')) return;
 const [lx,ly]=local(e), kk=cur().k, x=vb.x+lx*kk, y=vb.y+ly*kk;
 let n=1; while(st.added.some(i=>i.id==='M'+n)) n++;
 const a={id:'M'+n,kind:'added',x:Math.round(x),y:Math.round(y),tx:null,ty:null,gain:null,walk:null,
  w:[+(D.fr.x0+x*D.fr.m).toFixed(2),+(D.fr.y0+(D.H-y)*D.fr.m).toFixed(2)],tw:null};
 st.added.push(a); st.labels[a.id]={xy:a.w,l:['missed']}; setadd(false); sel=a.id; keep(); draw();
 $('a'+a.id).scrollIntoView({behavior:'smooth',block:'nearest'});});
$('save').onclick=()=>{
 const out={scan:s.scan,saved:new Date().toISOString(),s_req_m:s.s_req_m,range_m:s.range_m,
  places:D.items.map(a=>({id:a.id,kind:a.opening?'opening':a.kind,xy:a.w,target:a.tw,gain_m2:a.gain,labels:lab(a)})),
  added:st.added.map(a=>({id:a.id,xy:a.w,labels:lab(a)}))};
 const u=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'})), l=document.createElement('a');
 l.href=u; l.download='labels_'+s.scan+'.json'; document.body.appendChild(l); l.click(); l.remove(); setTimeout(()=>URL.revokeObjectURL(u),2000);
 const n=out.places.filter(p=>p.labels.length).length;
 $('saved').textContent=`Saved labels_${s.scan}.json: ${n} of ${out.places.length} places labelled, ${out.added.length} added. Keep it with the scan's results; assess.py does not read it back yet, so dismissals change this page only.`;};
const nCells=(QA.n_side||4)*(QA.n_side||4), gCm=QA.g_cm||+(400*s.s_req_m).toFixed(1), sCm=+(100*s.s_req_m).toFixed(1);
$('foot').textContent=`A ${gCm} cm patch meets ${sCm} cm when `+
 (QA.tool_tol===0?`every one of its ${nCells} ${sCm} cm cells holds a point (0 gaps allowed). `:
  `at most ${QA.tool_tol} of its ${nCells} ${sCm} cm cells has no point. `)+
 `A place is credited with the failing patches it views from ${ms.r_min_m}–${s.range_m} m (${s.range_source||'spec'}), under ${s.max_incidence_deg}°, with a free line of sight; reachable stops and paths stay clear of mapped ${s.floor.band?s.floor.band.join('–'):'0.3–2.0'} m obstacles. `+
 `Expected gain counts ${Math.round(100*s.p_fix.flat)}% of the failing flat area a place sees within range for the first time, or from at least ${Math.round(100*(1-s.closer_frac))}% closer than before (${Math.round(100*s.p_fix.edge)}% for edges; rates measured on one building). `+
 (s.second_look?`A second look from the same distance counts for ${Math.round(100*s.same_frac)}% of that. `:
  `A second look from the same distance is not counted${s.deficit_by_kind.again>0?`: ${fmt(s.deficit_by_kind.again)} m² seen before with no closer spot is left off the list`:''}. `)+
 (s.things_counted?'':`Building only: walls, floor, ceiling and edges; furniture and clutter (brown) are excluded. `)+
 (s.closer_not_listed_m2>0?`${fmt(s.closer_not_listed_m2)} m² more lies in scattered bits too small to list. `:'')+
 `Tap a place to inspect its target patches or dismiss it with a label. Sensor ${s.sensor_height_m} m above floor; ${s.floor.reachable_m2} m² reachable (${s.floor.standable_m2||s.floor.reachable_m2} m² C-space), ${s.floor.cut_off_m2} m² cut off.`+
 ((s.warnings&&s.warnings.length)?` Note: ${s.warnings.join(' ')}`:'');

// ---------- tab 2: surface quality ----------
const DEF={tol:QA.tool_tol,count:{},show:{},ov:{things:true,under:false,behind:true,unseen:true,open:false},walk:true};
for(const r of QA.rows){DEF.count[r.key]=r.group==='building'||(r.group==='things'&&!!s.things_counted); DEF.show[r.key]=['wall','floor','other_flat','edge'].includes(r.key);}
const VK='view-v3-'+s.scan; let V=JSON.parse(JSON.stringify(DEF)), tab=0;
try{const o=JSON.parse(localStorage.getItem(VK)||'null'); if(o&&o.count&&o.show&&o.ov){V=Object.assign(V,o); if(o.tab) tab=o.tab;}}catch(e){}
const keepV=()=>{try{localStorage.setItem(VK,JSON.stringify(Object.assign({},V,{tab})))}catch(e){}};
const HC=D.hidcol, rgb=c=>`rgb(${c.join(',')})`;
const HID=[['things',rgb(HC.things),'Obstacles (furniture, plants, clutter): floor footprint'],['under',rgb(HC.under),'Presumed floor under obstacles (no floor seen)'],
 ['behind',rgb(HC.behind),'Presumed wall behind obstacles (no points; may be wall, window or recess)'],['unseen',rgb(HC.unseen),'Wall not observed (no obstacle in front)'],
 ['open',rgb(HC.open),'Openings in walls: doors, windows, glass']];
const GRP={building:'Building',things:'Furniture and clutter',outside:'Outside'};
function buildQ(){
 const lvl=QA.lab.map((l,i)=>`<span><i style="background:${QA.lcol[i]}"></i>${l}</span>`).join('');
 let rows='', g0=null;
 for(const r of QA.rows){ if(r.group!==g0){rows+=`<div class="grp">${GRP[r.group]}</div>`; g0=r.group;}
  rows+=`<div class="cr" id="r-${r.key}"><label class="sw" title="Count it in the share above"><input type="checkbox" data-c="${r.key}"><span></span></label>`+
   `<span class="n">${r.name}</span><span class="v" id="m-${r.key}"></span><span class="v" id="p-${r.key}"></span>`+
   `<label class="sw" title="Show it on the map"><input type="checkbox" data-s="${r.key}"><span></span></label><div class="lv" id="b-${r.key}"></div></div>`;}
 const hid=HID.map(h=>`<div class="hr"><i style="background:${h[1]}"></i><span>${h[2]}</span><span class="v">${fmt(QA.hid[h[0]])} m²</span>`+
  `<label class="sw" title="Show it on the map"><input type="checkbox" data-o="${h[0]}"><span></span></label></div>`).join('')+
  `<div class="hr"><i style="background:${D.walkcol};box-shadow:0 0 0 1.5px rgba(255,255,255,.72)"></i><span>Your walk</span><span class="v"></span><label class="sw"><input type="checkbox" data-w="1"><span></span></label></div>`;
 const kd=s.deficit_by_kind;
 $('pQ').innerHTML=
 `<div class="box"><div class="big"><b id="qpct"></b><span class="mut" id="qof"></span></div><div class="mut" id="qtool"></div>`+
 `<div class="tolrow"><b>Gaps allowed in a patch</b>`+
 `<span class="seg" id="tol">${[0,1,2,3].map(t=>`<button data-t="${t}" title="${t===QA.tool_tol?'Used by the tool':''}">${t}</button>`).join('')}</span></div>`+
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
 `<p><b>Walls</b>: flat and vertical (a cupboard front counts as wall). <b>Floor</b>: flat, upward-facing, within 0.3 m of local floor. <b>Ceiling</b>: flat, downward-facing, above sensor height (works for low and tall ceilings). <b>Tilted</b>: coherent indoor tilted sheets (≥ 1 m², e.g. sloped ceilings or ramps; corner seams become edges and scattered tilted scraps become clutter). <b>Edges and corners</b>: wall–floor, wall–ceiling, or wall–wall junctions.</p>`+
 `<p><b>Table tops and shelves</b>: flat horizontal surfaces at mid-height. <b>Clutter</b>: not flat and not an edge (chairs, plants, cables, lamps).</p>`+
 `<p><b>Outside</b>: failing surface only viewable from outdoor/window space (no floor or no overhead ceiling on indoor scans).</p>`+
 `<p>A patch meets ${sCm} cm when at most the chosen fraction of its ${nCells} ${sCm} cm cells has no point. The same rule decides the finer and coarser levels in the legend.</p></details>`;
 $('pQ').addEventListener('change',e=>{const t=e.target, d=t.dataset;
  if(d.c) V.count[d.c]=t.checked; else if(d.s) V.show[d.s]=t.checked; else if(d.o) V.ov[d.o]=t.checked; else if(d.w) V.walk=t.checked;
  keepV(); renderQ();});
 $('pQ').addEventListener('click',e=>{const b=e.target.closest('[data-t]'); if(b){V.tol=+b.dataset.t; keepV(); renderQ();}
  if(e.target.id==='qreset'){V.tol=DEF.tol; V.count=Object.assign({},DEF.count); keepV(); renderQ();}});}
function statsQ(){
 const t=V.tol, ks=QA.ks; let A=0,M=0;
 for(const r of QA.rows){const lv=r.lv[t], met=lv.slice(0,ks+1).reduce((a,b)=>a+b,0);
  $('m-'+r.key).textContent=fmt(r.m2); $('p-'+r.key).textContent=r.m2>0?Math.round(100*met/r.m2)+'%':'–';
  $('b-'+r.key).innerHTML=lv.map((v,i)=>`<div style="flex:${v};background:${QA.lcol[i]}" title="${QA.lab[i]}: ${fmt(v)} m²"></div>`).join('');
  $('r-'+r.key).classList.toggle('off',!V.count[r.key]); $('r-'+r.key).classList.toggle('zero',r.m2===0); if(V.count[r.key]){A+=r.m2; M+=met;}}
 $('m-tot').textContent=fmt(A); $('p-tot').textContent=A>0?Math.round(100*M/A)+'%':'–';
 $('qpct').textContent=A>0?(100*M/A).toFixed(1)+'%':'–';
 $('qof').textContent=`of ${fmt(A)} m² counted surface meets ${sCm} cm`;
 const same=V.tol===DEF.tol&&QA.rows.every(r=>V.count[r.key]===DEF.count[r.key]);
 $('qtool').innerHTML=same?`The tool's setting: ${s.things_counted?'everything inside':'building only'}, ${tolLbl}.`:
  `The tool's setting gives ${(+s.met_pct).toFixed(1)}%. <button class="linkbtn" id="qreset">Back to it</button>`;
 for(const b of $('tol').children) b.className=+b.dataset.t===t?'on':'';
 const E=[5,14,2].slice(0,t), cm=sCm, tt=QA.tool_tol;
 $('tolgrid').innerHTML=[...Array(16).keys()].map(i=>`<i class="${E.includes(i)?'e':''}"></i>`).join('');
 $('toltxt').innerHTML=(t===0?`A ${gCm} cm patch meets ${cm} cm only when every one of its ${nCells} ${cm} cm cells holds a point (0 gaps, guaranteeing every point is within ${(cm*Math.SQRT2).toFixed(1)} cm of a sample).`:
  `A ${gCm} cm patch meets ${cm} cm when at most ${t} of ${nCells} (or equivalent fill share) ${cm} cm cells ${t===1?'has':'have'} no point.`)+
  ` ${t===tt?'This is the tool’s setting.':t<tt?`Stricter than the tool, which allows ${tt}.`:`More lenient than the tool, which allows ${tt}.`}`+
  ` It changes the shares above and below and the colours on the map.`;
 for(const i of $('pQ').querySelectorAll('input')){const d=i.dataset; i.checked=d.c?!!V.count[d.c]:d.s?!!V.show[d.s]:d.o?!!V.ov[d.o]:!!V.walk;}
 for(const w of ['walk','walkc']) $(w).style.display=(tab===1&&!V.walk)?'none':'';}
let QL=null, qerr=null, qbusy=false;
async function ensureQ(){ if(QL||qerr||qbusy) return renderQ(); qbusy=true;
 try{const bin=Uint8Array.from(atob(QA.b64),c=>c.charCodeAt(0));
  const buf=await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer();
  const n=QA.w*QA.h, R=QA.rows.length; QL={lay:new Uint16Array(buf,0,R*n),ov:new Uint8Array(buf,R*n*2,n)};}
 catch(e){qerr=e; $('qnote').textContent='This browser cannot draw the quality layers (it lacks DecompressionStream); the numbers are still right.';}
 qbusy=false; renderQ();}
const OVB={things:1,under:2,behind:4,unseen:8,open:16}, OVC=D.hidcol;
function renderQ(){ statsQ(); if(!QL) return;
 const w=QA.w,h=QA.h,n=w*h,R=QA.rows.length,sh=3*V.tol,on=QA.rows.map(r=>!!V.show[r.key]),L=QA.lrgb;
 const under=['things','under'].filter(k=>V.ov[k]), over=['open','unseen','behind'].filter(k=>V.ov[k]);
 const cv=document.createElement('canvas'); cv.width=w; cv.height=h; const ctx=cv.getContext('2d'), im=ctx.createImageData(w,h), p=im.data;
 for(let i=0;i<n;i++){let c=0; for(let r=0;r<R;r++) if(on[r]){const v=(QL.lay[r*n+i]>>sh)&7; if(v>c) c=v;}
  let col=c?L[c-1]:null; const o=QL.ov[i];
  if(o){ if(!c) for(const k of under) if(o&OVB[k]) col=OVC[k]; for(const k of over) if(o&OVB[k]) col=OVC[k]; }
  if(col){const j=i<<2; p[j]=col[0]; p[j+1]=col[1]; p[j+2]=col[2]; p[j+3]=255;}}
 ctx.putImageData(im,0,0); $('imgq').setAttribute('href',cv.toDataURL());}
function setTab(i){tab=i; keepV();
 $('t0').className=i?'':'on'; $('t1').className=i?'on':'';
 $('img0').style.display=i?'none':''; $('qg').style.display=i?'':'none';
 marks.style.display=i?'none':''; leaders.style.display=i?'none':''; hl.style.display=i?'none':'';
 $('pP').style.display=i?'none':''; $('pQ').style.display=i?'':'none';
 for(const w of ['walk','walkc']) $(w).style.display=(i&&!V.walk)?'none':'';
 $('walkc').setAttribute('stroke-width',i?'6.6':'6.4'); $('walkc').setAttribute('opacity',i?.96:.95);
 $('walk').setAttribute('opacity',i?.98:.96);
 const pn=$('panel'); if(pn.scrollHeight>pn.clientHeight) pn.scrollTop=0;
 renderLeg();
 if(adding) setadd(false); if(i) ensureQ();}
$('t0').onclick=()=>setTab(0); $('t1').onclick=()=>setTab(1);
buildQ(); draw(); reflow(); setTab(tab);
</script></body></html>
"""
