r"""
single_push_test.py - step A2 from the realistic hanging-string start as ONE continuous push (2026-11-12).

Why: from the hanging start the Panda held end A 15 mm from its tip. That is too short to reach the A2 target (tip
30 mm inside the racket) in one stroke, so A2 had to release and regrasp - and the regrasp point lies right above the
TF7000 head support posts, where the hanging string sags out of the fingers' reach (adaptive_regrasp_test.py).

Here the prepared start is rebuilt with the Panda holding end A further back (GRIP_FROM_TIP), so A2 is one push:
  prep   tail_method's state after B3 (end B clamped in M09-head, end A on the tray) -> A1 with the longer grip: the
         tray ends 37 mm behind the tip, so the robot grips at 15 mm, slides the string forward on the tray until the
         tip is PRE_GAP in front of M08-head, lets go and grips again GRIP_FROM_TIP behind the tip (past the tray
         edge) -> checkpoints/single_push/prep/after_A1.pkl
  settle hang_start_test.build_start on that state (tray and guide removed, same settling and the same checks)
         -> checkpoints/single_push/after_A1.pkl, results/single_push_settle.json
  A2     one push along the M08-head axis (same pad limit and speed as before), in PUSH_INC pieces; after each piece:
           buckling: the free string between the fingers and the hole bows sideways more than BUCKLE_STOP -> stop
           stall:    the tip moved less than STALL_RATIO of the hand's motion (string compressing / slipping) -> stop
           grip slip: the string slid more than GRIP_SLIP_STOP in the fingers -> stop
         robot collisions, the 0.625 mm string-frame limit and the 300 N grip-crush check run every physics step as
         before. No release, no regrasp: if the target is not reached at the pad limit, A2 fails.

Geometry: M08-head is 13.4 mm long, the target is the tip 30 mm past it (43.4 mm past the hole's outer end) and the
finger pad must stay 4 mm in front of the frame, so one stroke needs at least 47.4 mm between the pad and the tip.
GRIP_FROM_TIP = 50 mm (the "about 45 mm" asked for, rounded up to clear that minimum with 2.6 mm to spare).

Unchanged: string physics, V-groove fingertips, 0.5 ms, all collision / grip-force / string-frame limits.

    .venv\Scripts\python.exe six_mains\single_push_test.py --prep      (A1 with the longer grip)
    .venv\Scripts\python.exe six_mains\single_push_test.py --settle    (hang and check the start)
    .venv\Scripts\python.exe six_mains\single_push_test.py             (A2 only)
"""
import argparse
import json
import time

import numpy as np

import hang_start_test as Hs
from hang_start_test import TM, T, CKPT, THT
from main_string_run import APPROACH_SPEED, CLOSED_PLAN, OPEN, WALL_CLEAR, INSIDE_EXPOSED
import main_string_run as m1

OUT = CKPT / "single_push"
PREP = OUT / "prep"
TAG = "_single_push"
SETTLE_RESULT = TM.RESULTS / "single_push_settle.json"
GRIP_FROM_TIP = 0.050
PRE_GAP = 0.003
PUSH_INC = 0.002
BUCKLE_STOP = 0.002
STALL_RATIO = 0.5
GRIP_SLIP_STOP = 0.001


class PrepRun(TM.TailRun):
    """Original method (tray and guide present), only the A1 grip point is further from the tip."""

    def s1(self):
        """On the tray the string lies flat up to 37 mm behind the tip (the tray edge), so a 50 mm grip point is on the
        tray, under the fingertips. Setup, done physically: grip at 15 mm as before, slide the string forward on the
        tray until the tip is PRE_GAP in front of M08-head, let go (it lies on the tray and in the start guide), then
        grip it GRIP_FROM_TIP behind the tip - now past the tray edge."""
        S = self.S
        r = self.grasp_string_near(S.point_at_distance_from_tip(m1.FIRST_GRIP_FROM_TIP), "grasp outside (15 mm)")
        pad = S.pad() + self.fwd * (-PRE_GAP - self.tip_progress())
        self.line(pad, CLOSED_PLAN, "setup: slide the string forward on the tray", m1.PUSH_SPEED)
        r["tip_before_hole_after_slide_mm"] = round(-self.tip_progress() * 1000, 2)
        self.release("setup: release")
        self.line(S.pad() + [0, 0, 0.010], OPEN, "setup: lift", APPROACH_SPEED)
        g = self.grasp_string_near(S.point_at_distance_from_tip(GRIP_FROM_TIP), f"grasp outside ({GRIP_FROM_TIP * 1000:.0f} mm)")
        r["regrasp"] = g
        r["grip_point_from_tip_mm"] = round(self.grip_point_arc() * 1000, 1)
        r["tip_before_hole_mm"] = round(-self.tip_progress() * 1000, 2)
        return r


class SinglePushRun(Hs.HangRun):
    STEPS = [s if s[0] != "A2" else ("A2", "end A: insert the tip through hole M08-head in one push", "single_push")
             for s in Hs.HangRun.STEPS]

    def _free_span(self):
        """The string between the finger pad and the hole's outer end: largest sideways bow from the straight line."""
        S, h = self.S, self.head
        g = self.grip_point_arc()
        pts = np.array([S.point_at_distance_from_tip(s) for s in np.arange(0.0, g, 0.001)] + [S.pad()])
        out = pts[(pts - h["entry"]) @ h["dir"] < 0]                 # in front of the hole
        if len(out) < 3:
            return 0.0, 0.0
        a, b = out[0], out[-1]
        u = (b - a) / np.linalg.norm(b - a)
        d = (out - a) - np.outer((out - a) @ u, u)
        return float(np.linalg.norm(d, axis=1).max()), float(np.linalg.norm(b - a))

    def single_push(self):
        S = self.S
        r = self.partial
        pad_limit = self.head["entry"] - self.fwd * WALL_CLEAR
        pad_limit[2] = S.pad()[2]
        target = self.head["length"] + INSIDE_EXPOSED
        arc0, tip0, pad0 = self.grip_point_arc(), S.tip(), S.pad()
        r.update({"grip_from_tip_at_start_mm": round(arc0 * 1000, 2), "tip_before_hole_at_start_mm": round(-self.tip_progress() * 1000, 2),
                  "target_tip_past_hole_outside_mm": round(target * 1000, 1)})
        rows = r.setdefault("increments", [])
        S.mark("A2: one continuous push into M08-head")
        while self.tip_progress() < target - 0.001:
            left = float((pad_limit - S.pad()) @ self.fwd)
            if left < 0.0002:
                raise THT.Failure(f"A2: pad limit reached, tip only {self.tip_progress() * 1000:.1f} mm past the hole's outside "
                                  f"(target {target * 1000:.1f} mm)")
            p_b, t_b, a_b = S.pad(), self.tip_progress(), self.grip_point_arc()
            step = min(PUSH_INC, left)
            self.line(S.pad() + self.fwd * step, CLOSED_PLAN, "A2: one continuous push", m1.PUSH_SPEED)
            dp = float((S.pad() - p_b) @ self.fwd)
            dt = self.tip_progress() - t_b
            bow, span = self._free_span()
            row = {"t": round(S.data.time, 2), "hand_mm": round(dp * 1000, 2), "tip_mm": round(dt * 1000, 2),
                   "tip_past_hole_outside_mm": round(self.tip_progress() * 1000, 2), "free_span_mm": round(span * 1000, 1),
                   "bow_mm": round(bow * 1000, 2), "slip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                   "fingers_N": {k: round(v, 1) for k, v in S.finger_string_contacts().items()}}
            rows.append(row)
            print(f"      push {len(rows):2d}: {json.dumps(row)}", flush=True)
            if min(row["fingers_N"].values()) < m1.MIN_GRIP_N:
                raise THT.Failure(f"A2: lost the grip while pushing (finger forces {row['fingers_N']})")
            if bow > BUCKLE_STOP:
                raise THT.Failure(f"A2: the free string buckles (bows {bow * 1000:.2f} mm)")
            if dp > 0.0005 and dt < STALL_RATIO * dp:
                raise THT.Failure(f"A2: the tip stalls (hand {dp * 1000:.2f} mm, tip {dt * 1000:.2f} mm)")
            if abs(self.grip_point_arc() - arc0) > GRIP_SLIP_STOP:
                raise THT.Failure(f"A2: the string slides in the fingers ({abs(self.grip_point_arc() - arc0) * 1000:.2f} mm)")
        r.update({"pushes": 1, "releases": 0, "hand_moved_mm": round(float((S.pad() - pad0) @ self.fwd) * 1000, 2),
                  "tip_moved_mm": round(float((S.tip() - tip0) @ self.fwd) * 1000, 2),
                  "tip_inside_racket_mm": round((self.tip_progress() - self.head["length"]) * 1000, 1),
                  "slip_in_grip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                  "largest_bow_mm": max(x["bow_mm"] for x in rows), "max_bend_deg": S.max_bend_deg(),
                  "string_in_M08_head_max_offset_mm": self.through("M08-head")})
        return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--settle", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.prep:
        run = PrepRun(TM.OUT, PREP, "_single_push_prep")
        print(json.dumps(run.run("A1", "A1", TM.START), indent=1, default=float)[:3000])
    elif a.settle:
        run = SinglePushRun(OUT, OUT, TAG + "_settle")
        res = run.build_start(PREP / "after_A1.pkl", OUT, SETTLE_RESULT)
        print(json.dumps({k: v for k, v in res.items() if k != "removed_geoms"}, indent=1, default=float)[:6000])
    else:
        if not json.loads(SETTLE_RESULT.read_text()).get("valid"):
            raise SystemExit("the start state did not pass its checks - not running A2")
        run = SinglePushRun(OUT, OUT, TAG)
        print(json.dumps(run.run("A2", "A2", TM.START), indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
