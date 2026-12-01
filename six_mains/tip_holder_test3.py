r"""
tip_holder_test3.py - the M08 -> M07 two-clamp experiment, continued in the TWO-RAIL TF7000 model (2026-11-11).

Changes from tip_holder_test2.py (A9 tilted carry, A10 tilted-then-levelled push - unchanged here):
  * machine: stringing_machine/tf7000_two_rails.py (one rail per clamp; dimensions estimated, rails placed from the
    user's TF8000 photo). Same joints, so the saved state after A11 loads unchanged.
  * step L, the loop feed: the fingers are turned to the direction the string really runs at the grasp point
    (heading and downward slope, at most MAX_GRASP_TILT), instead of level along the hole axis. In test 2 the level
    fingers closed on a piece leaving M08-throat 25 deg downward and levered it into the hole edge (0.83 mm).
  * the grasp point is searched from GRASP_SEARCH_START (finger half length 9 mm + 3 mm clear of the frame face),
    still the first point >= 13 mm from any other string (test 1/2 rule).
  * the 'tip beyond the tip holder's jaws' measurement now always uses M07's direction (test 2 logged it along M08).

Roles: model clamp B = the user's FIXED central clamp (end B on M09 at the head); model clamp A = the user's TIP HOLDER.
Unchanged: string, V-groove fingertips, 0.5 ms, the 0.625 mm string-frame limit, grip-crush check, robot contacts.

    .venv\Scripts\python.exe six_mains\tip_holder_test3.py                  (L .. A14 from test 2's after_A11)
"""
import argparse
import json
import math
import sys
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "stringing_machine"))
import tf7000_two_rails  # noqa: E402
tf7000_two_rails.enable()          # before any model is built

import numpy as np  # noqa: E402

import tip_holder_test as THT  # noqa: E402
import tip_holder_test2 as T2  # noqa: E402
from tip_holder_test import TM, T, CKPT  # noqa: E402
from ms_core import pinch_rot  # noqa: E402

OUT = CKPT / "tip_holder3"
TAG = "_tip_holder3"
GRASP_SEARCH_START = 0.012
MAX_GRASP_TILT = 40.0


class TipHolderRun3(T2.TipHolderRun2):
    grasp_log = None

    def tip_beyond_holder_mm(self):
        S = self.S
        a = S.active
        S.active = "A"
        try:
            return round(float((S.tip() - S.jaw_center()) @ self.h["M07-throat"]["dir"]) * 1000 - 3.0, 2)
        finally:
            S.active = a

    def snap(self):
        out = super().snap()
        out["tip_beyond_tip_holder_jaws_mm"] = self.tip_beyond_holder_mm()
        return out

    def grasp_target(self, hole):
        old = THT.GRASP_SEARCH
        THT.GRASP_SEARCH = (GRASP_SEARCH_START, old[1])
        try:
            return super().grasp_target(hole)
        finally:
            THT.GRASP_SEARCH = old

    def grasp_rot(self, hole, so):
        """Fingers along the string as it really lies at the grasp point (heading and slope)."""
        S = self.S
        g = self.grasp_target(hole)
        a_g = S.arc_from_tip(g)[0]
        out_p, in_p = S.point_at_distance_from_tip(a_g - 0.004), S.point_at_distance_from_tip(a_g + 0.004)
        t = out_p - in_p                                   # along the leg, pointing away from the hole
        t /= np.linalg.norm(t)
        horiz = np.array([t[0], t[1], 0.0])
        if np.linalg.norm(horiz) < 0.2:
            rot, tilt, head = pinch_rot(so), None, None
        else:
            horiz /= np.linalg.norm(horiz)
            tilt = float(np.clip(math.degrees(math.asin(np.clip(-t[2], -1, 1))), -MAX_GRASP_TILT, MAX_GRASP_TILT))
            rot, _ = T2.tilted_rot(horiz, tilt)
            head = round(math.degrees(math.acos(np.clip(horiz @ (so / np.linalg.norm(so)), -1, 1))), 1)
        if self.grasp_log is None:
            self.grasp_log = []
        self.grasp_log.append({"t": round(S.data.time, 2), "string_slope_down_deg": None if tilt is None else round(tilt, 1),
                               "heading_off_hole_axis_deg": head, **getattr(self, "last_grasp", {})})
        return rot

    def loop_feed(self):
        self.grasp_log = []
        try:
            return super().loop_feed()
        finally:
            self.partial["string_aligned_grasps"] = self.grasp_log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="L")
    ap.add_argument("--to", dest="stop", default="A14")
    ap.add_argument("--load-dir", default=str(T2.OUT))
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    t0 = time.time()
    run = TipHolderRun3(a.load_dir, OUT, a.tag)
    summary = run.run(a.start, a.stop, TM.START)
    print(json.dumps(summary, indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
