r"""
tip_holder_test4.py - step L (feed end A's remaining string through M08 while the TF7000 tip holder holds the tip),
second try in the two-rail model, with three changes (2026-11-11/12):

  1. pull along the string as the gripper holds it: fingers AND pull direction along the straight line from the
     M08-throat hole to the grasp point (test 3 gripped along the string but pulled along the hole axis and upward,
     i.e. across the V-grooves; the string slid out). The downward slope is limited to MAX_TILT and the stroke is
     shortened so that the hand never goes more than MAX_DROP below the hole.
  2. less friction on the supply side: the start guide on the tray drops (its walls rubbed the fed string, test 3)
     - but only after a check: drop it, watch the loose string for GUIDE_WATCH s, and stop if the string lands on the
     racket away from the holes, starts to tangle (more string-on-string contacts) or moves more than GUIDE_MOVE.
  3. a safety monitor after every TAIL_STEP of pulling: stop BEFORE anything slips if the pull force exceeds
     PULL_STOP_N, the string slips more than GRIP_SLIP_STOP in the fingers, or the tip moves more than
     TIP_SLIP_STOP in the tip holder (all since the start of step L).

Unchanged: string, V-groove fingertips, 0.5 ms, the 0.625 mm string-frame limit, grip-crush check, robot contacts.
Starts from test 2's after_A11 (tip held by model clamp A at M07-throat; model clamp B, the fixed central clamp,
holds end B on M09 at the head). Only step L is run.

    .venv\Scripts\python.exe six_mains\tip_holder_test4.py
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import tip_holder_test3 as T3          # enables the two-rail TF7000 model before anything is built
import numpy as np
from tip_holder_test3 import TM, T, CKPT, T2, THT
from scene_fc import hole_world

OUT = CKPT / "tip_holder4"
TAG = "_tip_holder4"
MAX_TILT = 30.0             # deg, downward slope of the grip / pull line
MAX_DROP = 0.040            # m below the hole the hand may go during a stroke
PULL_STEP = 0.005           # m per pull increment (the monitor runs after each)
PULL_STOP_N = 4.0           # N  (healthy feeding in test 3: 0.2-2.2 N; the tip slid in the clamp at 8-14 N)
GRIP_SLIP_STOP = 0.001      # m  string slip in the fingers during one stroke
TIP_SLIP_STOP = 0.0015      # m  tip movement in the tip holder since the start of step L
GUIDE_WATCH = 2.0           # s
GUIDE_MOVE = 0.030          # m  largest allowed movement of the loose head-side string after the guide drops
HOLES = [h["name"] for h in json.loads((Path(__file__).resolve().parent.parent / "racket" / "hole_data.json")
                                       .read_text())["holes"]]


class TipHolderRun4(T3.TipHolderRun3):
    tail_step = PULL_STEP

    # ---- 2. the guide check ------------------------------------------------------------------------------------
    def _string_state(self):
        S, m, d = self.S, self.S.model, self.S.data
        if not hasattr(self, "_hole_pts"):
            self._hole_pts = np.array([hole_world(n)["entry"] for n in HOLES])
            names = [m.geom(g).name for g in range(m.ngeom)]
            self._sid = np.array([int(n[8:]) if n.startswith("string_g") else -1 for n in names])
            self._rk = np.array([n.startswith("racket") for n in names])
        on_racket, self_touch = 0, 0
        for c in d.contact[:d.ncon]:
            a, b = self._sid[c.geom1], self._sid[c.geom2]
            if a >= 0 and b >= 0 and abs(a - b) > 3:
                self_touch += 1
            elif (a >= 0 and self._rk[c.geom2]) or (b >= 0 and self._rk[c.geom1]):
                if np.min(np.linalg.norm(self._hole_pts - c.pos, axis=1)) > 0.015:   # away from every hole
                    on_racket += 1
        return S.string_points("A").copy(), on_racket, self_touch

    def guide_check(self):
        S = self.S
        p0, r0, s0 = self._string_state()
        a_head = self.at_hole_from_A("M08-head")
        drop = self.g_drop_guide()
        S.wait(GUIDE_WATCH, "watch the loose string after the guide dropped")
        p1, r1, s1 = self._string_state()
        pts_A = S.string_points("A")                          # from end B to end A
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts_A, axis=0), axis=1))])
        total = arc[-1]
        head_side = (total - arc) > a_head + 0.02             # beyond M08-head toward end B (the loose reserve)
        moved = np.linalg.norm(p1 - p0, axis=1)
        res = {"guide": drop, "watch_s": GUIDE_WATCH,
               "loose_string_max_move_mm": round(float(moved[head_side].max()) * 1000, 1),
               "string_on_racket_away_from_holes_before_after": [r0, r1],
               "string_touching_itself_before_after": [s0, s1]}
        ok = r1 <= r0 and s1 <= s0 + 2 and moved[head_side].max() <= GUIDE_MOVE
        res["safe"] = bool(ok)
        if not ok:
            raise THT.Failure(f"guide drop not safe: {json.dumps(res)}")
        return res

    # ---- 1. grip and pull along the same line -------------------------------------------------------------------
    def grasp_rot(self, hole, so):
        S = self.S
        g = self.grasp_target(hole)
        chord = g - self.h[hole]["entry"]
        chord /= np.linalg.norm(chord)
        horiz = np.array([chord[0], chord[1], 0.0])
        horiz /= np.linalg.norm(horiz)
        tilt = float(np.clip(math.degrees(math.asin(np.clip(-chord[2], -1, 1))), -10.0, MAX_TILT))
        rot, x = T2.tilted_rot(horiz, tilt)
        self._pull_line = x
        self._tilt = tilt
        if self.grasp_log is None:
            self.grasp_log = []
        self.grasp_log.append({"t": round(S.data.time, 2), "grip_and_pull_slope_down_deg": round(tilt, 1),
                               "heading_off_hole_axis_deg": round(math.degrees(math.acos(np.clip(horiz @ (so / np.linalg.norm(so)), -1, 1))), 1),
                               **getattr(self, "last_grasp", {})})
        return rot

    def pull_dirs(self, hole, so, dup, stroke):
        x = self._pull_line
        if self._tilt > 0:
            stroke = min(stroke, MAX_DROP / math.sin(math.radians(self._tilt)))
        self.grasp_log[-1]["stroke_mm"] = round(stroke * 1000)
        return x, x, stroke

    # ---- 3. the safety monitor ---------------------------------------------------------------------------------
    def pull_guard(self, label, hole, force, arc0, rows):
        S, h = self.S, self.h[hole]
        S.arc_window = S.arc_from_tip(h["entry"])[0] + 0.03
        try:
            slip = abs(self.grip_point_arc() - arc0)
        finally:
            S.arc_window = None
        tip_moved = self._tip0 - self.tip_beyond_holder_mm() / 1000
        g = self.guard
        g["max_pull_force_N"] = max(g["max_pull_force_N"], round(force, 3))
        g["max_grip_slip_mm"] = max(g["max_grip_slip_mm"], round(slip * 1000, 2))
        g["max_tip_moved_in_holder_mm"] = max(g["max_tip_moved_in_holder_mm"], round(tip_moved * 1000, 2))
        g["increments"] += 1
        why = None
        if force > PULL_STOP_N:
            why = f"pull force {force:.2f} N > {PULL_STOP_N} N"
        elif slip > GRIP_SLIP_STOP:
            why = f"string slipped {slip * 1000:.2f} mm in the fingers (> {GRIP_SLIP_STOP * 1000:.1f} mm)"
        elif tip_moved > TIP_SLIP_STOP:
            why = f"tip moved {tip_moved * 1000:.2f} mm in the tip holder (> {TIP_SLIP_STOP * 1000:.1f} mm)"
        if why:
            g["stopped_because"] = why
            raise THT.Failure(f"{label}: safety stop before slipping: {why}")

    # ---- step L ---------------------------------------------------------------------------------------------------
    def loop_feed(self):
        r = self.partial
        self._tip0 = self.tip_beyond_holder_mm() / 1000
        self.guard = {"max_pull_force_N": 0.0, "max_grip_slip_mm": 0.0, "max_tip_moved_in_holder_mm": 0.0,
                      "increments": 0, "limits": {"pull_force_N": PULL_STOP_N, "grip_slip_mm": GRIP_SLIP_STOP * 1000,
                                                  "tip_moved_in_holder_mm": TIP_SLIP_STOP * 1000}}
        try:
            r["guide_check"] = self.guide_check()
            return super().loop_feed()
        finally:
            r["safety_monitor"] = self.guard
            r["tip_beyond_holder_jaws_now_mm"] = self.tip_beyond_holder_mm()
            r["string_fed_through_M08_mm"] = round(self.at_hole_from_A("M08-head") * 1000 - 630.3, 1)
            r["end_B_tip_to_fixed_clamp_now_mm"] = self.end_B_to_clamp_B_mm()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="L")
    ap.add_argument("--to", dest="stop", default="L")
    ap.add_argument("--load-dir", default=str(T2.OUT))
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    t0 = time.time()
    run = TipHolderRun4(a.load_dir, OUT, a.tag)
    summary = run.run(a.start, a.stop, TM.START)
    print(json.dumps(summary, indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
