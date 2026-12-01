r"""
tip_holder_test.py - one complete M08 -> M07 transition with the proposed two-clamp strategy (2026-11-11).

Roles (see tip_holder_feasibility.py for why they map this way in our model):
  fixed central clamp = model clamp B, on M09 at the head (holds end B since step B3); it never moves here.
  tip holder          = model clamp A, 11 mm inside M07-throat (its validated spot from run 11).

Sequence, from the saved state after A7 (end A threaded through M08, tip 22 mm out of M08-throat):
  A8   pull some slack out of M08-throat                                   (old step, unchanged)
  A9   carry the tip around the frame to M07-throat                          (old step, unchanged)
  A10  ONE push into M07-throat, past the tip holder's jaws                  (run 11 step, unchanged)
  A11  the tip holder closes on the tip, the Panda lets go                   (run 11 step, unchanged)
  L    NEW: with the tip held, the Panda feeds end A's remaining string through M08 (hand over hand, as A7T)
       until half of the string is on end A's side; the fed string forms a loop between M08-throat and the
       held tip in M07-throat
  A12  regrasp the tip 5.5 mm beyond the tip holder's jaws; the tip holder opens  (run 11 step, unchanged)
  A13  pull the tip along M07 (the string comes from the loop)                (run 11 step, unchanged)
  A14  push the tip out through M07-head                                     (old step, unchanged)

Only one implementation choice is new (step L): the hand grasps the M08 leg of the loop at the first point
that is >= FINGER_CLEAR from every other piece of string. The open fingers reach 11.1 mm to each side, and the
two legs of the loop leave M08-throat and M07-throat only 10.7 mm apart, so a grasp right at the hole would put
a finger onto the M07 leg. If no such point exists within GRASP_SEARCH of the hole, the step stops.

Unchanged: 0.5 ms time step, V-groove fingertips, 2.5 mm pieces at both ends, the 0.625 mm string-frame limit,
the grip-crush check (300 N), robot-contact checks.

    .venv\Scripts\python.exe six_mains\tip_holder_test.py                (A8 .. A14)
    .venv\Scripts\python.exe six_mains\tip_holder_test.py --from L --to L --load-dir six_mains\checkpoints\tip_holder
"""
import argparse
import json
import time

import numpy as np

import tail_method as TM          # sets the environment (V-groove, 0.5 ms, fine ends) and the 682-piece string
import six_run_fine as F
from six_run_fine import T
from six_run import CKPT
from ms_core import Failure

OUT = CKPT / "tip_holder"
TAG = "_tip_holder"
FINE = {s[0]: s for s in F.SixRunFine.STEPS}
FINGER_CLEAR = 0.013              # open finger reach 11.1 mm + string radius 0.6 mm + 1.3 mm margin
GRASP_SEARCH = (0.008, 0.150)     # m along the M08 leg, measured from the hole
OWN_ARC = 0.040                   # string within this arc of the grasp point is the grasped piece itself


class TipHolderRun(TM.TailRun):
    STEPS = ([TM._OLD[k] for k in ("B1", "B2", "B3", "A1", "A2", "A3", "G", "A4", "A5", "A6", "A7", "A8", "A9")] +
             [FINE["A10"], FINE["A11"],
              ("L", "loop: feed end A's remaining string through M08 while the tip holder holds the tip", "loop_feed"),
              FINE["A12"], FINE["A13"], TM._OLD["A14"]])
    MAIN_DONE = {"A14": "M07_transition"}
    path_clear = FINGER_CLEAR

    # ---- measurements ------------------------------------------------------------------------------------------
    def loop_mm(self):
        return round(abs(self.at_hole_from_A("M08-throat") - self.at_hole_from_A("M07-throat")) * 1000, 1)

    def end_B_to_clamp_B_mm(self):
        S = self.S
        a, e = S.active, S.end
        S.active, S.end = "B", "B"
        try:
            return round(S.arc_from_tip(S.jaw_center())[0] * 1000, 2)
        finally:
            S.active, S.end = a, e

    def snap(self):
        self.S.active = "A"
        return {"string_from_end_A_to_M08_head_mm": round(self.at_hole_from_A("M08-head") * 1000, 1),
                "loop_M08_M07_mm": self.loop_mm(), "tip_beyond_tip_holder_jaws_mm": round(self.beyond_jaws(), 2),
                "tip_holder_A": self.clamp_hold("A"), "fixed_clamp_B": self.clamp_hold("B"),
                "end_B_tip_to_fixed_clamp_mm": self.end_B_to_clamp_B_mm()}

    # ---- the grasp point on the M08 leg ---------------------------------------------------------------------------
    def _leg(self, hole):
        S, e = self.S, self.h[hole]["entry"]
        pts = S.string_points()[::-1]                                  # from end A's tip
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        S.arc_window = S.arc_from_tip(e)[0] + 0.03
        try:
            a_hole = S.arc_from_tip(e)[0]
        finally:
            S.arc_window = None
        return pts, arc, a_hole

    def grasp_target(self, hole):
        pts, arc, a_hole = self._leg(hole)
        best = None
        for s in np.arange(GRASP_SEARCH[0], GRASP_SEARCH[1], 0.004):
            p = self.S.point_at_distance_from_tip(a_hole - s)
            others = pts[np.abs(arc - (a_hole - s)) > OWN_ARC]
            dmin = float(np.min(np.linalg.norm(others - p, axis=1)))
            if dmin >= FINGER_CLEAR:
                best = (p, s, dmin)
                break
        if best is None:
            raise Failure(f"no point on the {hole[:3]} leg within {GRASP_SEARCH[1] * 1000:.0f} mm of the hole is "
                          f"{FINGER_CLEAR * 1000:.0f} mm clear of the other string (the open fingers would touch it)")
        self.last_grasp = {"along_leg_from_hole_mm": round(best[1] * 1000), "clearance_to_other_string_mm": round(best[2] * 1000, 1)}
        return best[0]

    def path_clearance(self, hole, dup):
        """As TailRun's, but from the chosen grasp point and ignoring the grasped piece itself."""
        S, h = self.S, self.h[hole]
        so = -h["dir"]
        g = self.grasp_target(hole)
        path = [g, g + so * 0.010, g + so * 0.010 + dup * TM.TAIL_STROKE]
        pts, arc, a_hole = self._leg(hole)
        a_g = S.arc_from_tip(g)[0]
        sel = (arc < a_hole) & (np.abs(arc - a_g) > OWN_ARC)
        if not sel.any():
            return {"min_mm": 1e3, "arc_from_hole_mm": 0.0}
        p = pts[sel]
        best = np.full(len(p), np.inf)
        for a, b in zip(path[:-1], path[1:]):
            ab = b - a
            u = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
            best = np.minimum(best, np.linalg.norm(a + u[:, None] * ab - p, axis=1))
        k = int(np.argmin(best))
        return {"min_mm": round(float(best[k]) * 1000, 1), "arc_from_hole_mm": round(float(a_hole - arc[sel][k]) * 1000, 0),
                **self.last_grasp}

    # ---- the new step -------------------------------------------------------------------------------------------
    def loop_feed(self):
        self.set_side("A")
        S = self.S
        target = S.length / 2 - TM.LINK_HALF
        r = self.partial
        r["target_string_from_end_A_to_M08_head_mm"] = round(target * 1000, 1)
        r["before"] = self.snap()

        def stop():
            a = self.at_hole_from_A("M08-head")
            return ("half the string is on end A's side" if a >= target else None,
                    {"end_A_to_M08_head_mm": round(a * 1000, 1), "loop_mm": self.loop_mm(),
                     "tip_beyond_jaws_mm": round(self.beyond_jaws(), 2)}, target - a < 0.03)
        self.pull_tail("M08-throat", "L", stop)
        self.release("release")
        self.lift_away(0.05)
        S.wait(2.0, "loop left alone")
        r["after"] = a = self.snap()
        b = r["before"]
        r["tip_moved_in_tip_holder_mm"] = round(a["tip_beyond_tip_holder_jaws_mm"] - b["tip_beyond_tip_holder_jaws_mm"], 2)
        r["end_B_moved_in_fixed_clamp_mm"] = round(a["end_B_tip_to_fixed_clamp_mm"] - b["end_B_tip_to_fixed_clamp_mm"], 2)
        r["string_fed_through_M08_mm"] = round(a["string_from_end_A_to_M08_head_mm"] - b["string_from_end_A_to_M08_head_mm"], 1)
        return r

    def a13_m07(self):
        """Run 11's A13, plus: did M08 (the previous main) move while the tip was pulled along M07?"""
        b = self.snap()
        r = super().a13_m07()
        a = self.snap()
        r["M08_string_moved_mm (head end, from end A)"] = round(a["string_from_end_A_to_M08_head_mm"] -
                                                               b["string_from_end_A_to_M08_head_mm"], 2)
        r["loop_before_after_mm"] = [b["loop_M08_M07_mm"], a["loop_M08_M07_mm"]]
        r["end_B_moved_in_fixed_clamp_mm"] = round(a["end_B_tip_to_fixed_clamp_mm"] - b["end_B_tip_to_fixed_clamp_mm"], 2)
        return r

    def finish(self):
        out = super().finish()
        out["strategy"] = "two TF7000 clamps: model clamp B fixed on M09 (head), model clamp A = tip holder at M07-throat"
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="A8")
    ap.add_argument("--to", dest="stop", default="A14")
    ap.add_argument("--load-dir", default=str(TM.OUT))
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    t0 = time.time()
    run = TipHolderRun(a.load_dir, OUT, a.tag)
    summary = run.run(a.start, a.stop, TM.START)
    print(json.dumps(summary, indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
