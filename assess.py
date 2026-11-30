"""Scan check: surface quality against a requirement, and what to do about it.

    python assess.py --scan institutGesamt            # 5 cm requirement (strict 0-gap, spec-derived range)
    python assess.py --scan institutGesamt --s 0.08   # any custom spacing requirement [m]
    python assess.py --scan institutGesamt --things   # ask the requirement of furniture and clutter too

Writes out/<scan>/scanq/: quality.json (for a program), scan_check.html (for a phone).
The first run builds the octree and the patch store (minutes); later runs reuse them.
"""
import argparse

from scanq import assess as A, quality, report, session
from scanq.sensor import RAVEN, SensorSpec

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default="institutGesamt")
    ap.add_argument("--s", type=float, default=0.05, help="required point spacing [m], any positive value (default 0.05)")
    ap.add_argument("--range", default="auto",
                    help="effective range R(s) [m], 'auto' (self-calibrated with spec fallback), or 'spec' (analytical)")
    ap.add_argument("--r-min", type=float, default=RAVEN.r_min, help="minimum valid scanning range [m] (default 0.50)")
    ap.add_argument("--beam-deg", type=float, default=RAVEN.beam_deg, help="vertical LiDAR ring spacing [deg] (default 2.66)")
    ap.add_argument("--motion-gain", type=float, default=RAVEN.motion_gain, help="walking multi-sweep range multiplier (default 3.2)")
    ap.add_argument("--body-m", type=float, default=RAVEN.body_m, help="operator/robot body width [m] (default 0.50)")
    ap.add_argument("--fill-ok", type=float, default=quality.FILL_OK, help="required patch fill fraction (default 1.0: no empty cells)")
    ap.add_argument("--d-stop", type=float, default=5.0, help="stop overhead [m] for ROI efficiency ranking (default 5.0)")
    ap.add_argument("--min-gain", type=float, default=1.0, help="smallest action worth listing [m2]")
    ap.add_argument("--things", action="store_true",
                    help="count furniture and clutter (default: building only; they are left out)")
    a = ap.parse_args()
    spec = SensorSpec(beam_deg=a.beam_deg, r_min=a.r_min, motion_gain=a.motion_gain, body_m=a.body_m)
    # Reuse the default 0.20 m cache for {0.025, 0.05, 0.10, 0.20}; build a matched lattice for any other s.
    standard = any(abs(a.s - v) < 1e-6 for v in (0.025, 0.05, 0.10, 0.20))
    tag = "full" if standard else f"full_s{int(round(a.s * 1000))}mm"
    g = 0.20 if standard else spec.patch_size(a.s)
    B = session.load_or_build(a.scan, tag=tag, g=g)
    R_arg = "auto" if a.range == "auto" else (None if a.range == "spec" else float(a.range))
    R = A.assess(B, s_req=a.s, R=R_arg, min_gain=a.min_gain, things=a.things,
                 spec=spec, fill_ok=a.fill_ok, d_stop=a.d_stop)
    d = session.folder(a.scan, "full").parent
    report.to_json(R, d / "quality.json")
    report.to_html(R, d / "scan_check.html")
    print(f"    wrote {d / 'quality.json'} and {d / 'scan_check.html'}")
    for x in R["actions"][:15]:
        print(f"    {x['id']:3d} [{x['priority']:5s}] {x['kind']:7s} at ({x['xy'][0]:6.1f}, {x['xy'][1]:6.1f})  "
              f"+{x['gain_m2']:5.1f} m2 (+{x['gain_pct']:.2f}%)  walk {str(x['walk_m']):>4s}  clr {x['clearance_m']:.2f} m  roi {x['roi']}")
