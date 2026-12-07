"""Sensor specifications and Level-2 analytical viewing parameters.

Parameters are derived from the LiDAR datasheet and walking-calibration factor
rather than hardcoded per scan:
  - static_range(s)     = s / tan(beam_deg)   (single-sweep ring spacing = s)
  - effective_range(s)  = clamp(motion_gain * static_range(s), r_min, max_range)
  - min_space()         = minimum walkable / scannable space widths from body_m and r_min
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class SensorSpec:
    name: str = "3DMakerpro Raven (Vanjee WLR-722Z)"
    n_rings: int = 16
    beam_deg: float = 2.66          # vertical angular spacing between adjacent rings [deg]
    r_min: float = 0.50             # minimum valid scanning range [m] (official Raven spec)
    max_range: float = 15.0         # maximum range used in occupancy/quality analysis [m]
    max_inc_deg: float = 60.0       # maximum usable incidence angle [deg]
    motion_gain: float = 3.2        # multi-sweep walking/tilt gain over a single static sweep
    body_m: float = 0.50            # operator/robot footprint width [m]

    def static_range(self, s_req: float) -> float:
        """Max range at which adjacent laser rings are <= s_req apart in a single sweep."""
        return float(s_req) / math.tan(math.radians(self.beam_deg))

    def effective_range(self, s_req: float) -> float:
        """Max range for a moving/tilting scan to achieve spacing s_req without gaps."""
        r = self.motion_gain * self.static_range(s_req)
        return round(max(self.r_min, min(self.max_range, r)), 2)

    def patch_size(self, s_req: float) -> float:
        """Patch cell size g = 4 * s_req so every patch holds a 4x4 grid of s_req sub-cells."""
        return round(4.0 * float(s_req), 4)

    def min_space(self) -> dict:
        """Minimum physical space widths [m] the device can enter and scan."""
        return dict(
            r_min_m=round(self.r_min, 2),
            body_width_m=round(self.body_m, 2),
            min_one_wall_width_m=round(0.5 * self.body_m + self.r_min, 2),
            min_both_walls_width_m=round(2.0 * self.r_min, 2),
        )

    def to_dict(self) -> dict:
        return dict(
            name=self.name,
            n_rings=self.n_rings,
            beam_deg=self.beam_deg,
            r_min_m=self.r_min,
            max_range_m=self.max_range,
            max_inc_deg=self.max_inc_deg,
            motion_gain=self.motion_gain,
            body_m=self.body_m,
            min_space=self.min_space(),
        )


RAVEN = SensorSpec()


def calibrate_range(Q, indom, s_req: float, spec: SensorSpec = RAVEN,
                    share_ok: float = 0.80, min_bin_patches: int = 80):
    """Level-2 self-calibration of effective range R(s) from the scan's own planar patches.

    Bins planar patches by closest viewing range (0.5 m steps) and finds the largest range
    up to which the scan reliably achieves s_req (>= share_ok, requiring two consecutive
    failing bins or a clear tail drop so a single noisy bin does not trigger early).
    Falls back to spec.effective_range(s_req) if the scan lacks distant failing patches
    (e.g. a small room where every surface was close). The result is capped at that prior.
    Returns (R_m, source_str).
    """
    prior = spec.effective_range(s_req)
    m0 = indom & Q["planar"] & np.isfinite(Q["r_best"])
    if int(m0.sum()) < 3 * min_bin_patches:
        return prior, "spec-analytical"
    edges = [spec.r_min, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, spec.max_range]
    edges = [e for e in edges if e >= spec.r_min and e <= spec.max_range]
    bins = []
    rb = Q["r_best"][m0]
    ok_s = Q["achieved"][m0] <= s_req + 1e-9
    area = Q["area"][m0]
    for a, b in zip(edges[:-1], edges[1:]):
        mb = (rb >= a) & (rb < b)
        if int(mb.sum()) < min_bin_patches:
            continue
        w = area[mb]
        share = float(w[ok_s[mb]].sum() / max(float(w.sum()), 1e-9))
        bins.append((a, b, share))
    if len(bins) < 2:
        return prior, "spec-analytical"
    # Need evidence of range fall-off (at least one bin below share_ok); otherwise every wall
    # was close and we cannot observe the range limit from this scan alone.
    if all(sh >= share_ok for _, _, sh in bins):
        return prior, "spec-analytical"
    # Walk outward; stop at the first bin where the current AND next bin (or the final bin)
    # fall below share_ok, or where a bin falls steeply (< share_ok - 0.10).
    r_emp = None
    for idx, (a, b, sh) in enumerate(bins):
        nxt_fail = (idx + 1 == len(bins)) or (bins[idx + 1][2] < share_ok)
        if sh < share_ok - 0.10 or (sh < share_ok and nxt_fail):
            break
        r_emp = b
    if r_emp is None:
        # Even the closest bin failed (e.g. very fine s_req or ultra-fast motion): use static floor
        r_emp = max(spec.r_min, round(spec.static_range(s_req), 2))
    r_emp = round(max(spec.r_min, min(spec.max_range, float(r_emp))), 2)
    # Calibration may lower R below the spec prior (faster walk, sparser sensor) but never
    # raise it: repeated passes pile points onto distant surfaces, and a facade stared at
    # through a window counts too. That is what the whole walk achieved, not what one stop
    # delivers, and the planner uses R as one stop's reach.
    if r_emp > prior:
        return round(prior, 2), "auto-calibrated, capped at spec"
    return r_emp, "auto-calibrated"
