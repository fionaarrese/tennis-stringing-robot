r"""
pull_through_test.py - step A2 from the realistic hanging-string start as PUSH THROUGH + PULL THROUGH (2026-11-12).

As a human stringer does it: push the tip just through M08-head, let go, take the tip on the inside and pull.
(Feasibility: pull_through_feasibility.py - the inside grasp is collision-free, far from the head support posts.)

  prep   tail_method's state after B3 (end B clamped in M09-head, end A on the tray, tray and guide present as in the
         original method) -> A1 grasps end A GRIP_FROM_TIP behind its tip (instead of 15 mm)
         -> checkpoints/pull_through/prep/after_A1.pkl
  settle hang_start_test.build_start on that state: tray and guide removed, the unused string hangs and settles,
         same checks as the validated hanging start -> checkpoints/pull_through/after_A1.pkl,
         results/pull_through_settle.json
  A2     1. push along the M08-head axis in PUSH_INC pieces until the tip is OUT_TARGET past the hole's inner end
            (same pad limit, 4 mm from the frame, and speed as before); after each piece: buckling (free string bows
            more than BUCKLE_STOP), stall (tip moves less than STALL_RATIO of the hand), grip slip (> GRIP_SLIP_STOP),
            lost grip -> stop
         2. release, lift the open fingers, watch the free string WATCH_S (does the tip stay in the hole?)
         3. move over the frame to the inside, come down open beside the exposed tip (pad centre WALL_CLEAR past the
            hole's inner end, on the string's actual position) and close
         4. pull along the hole axis in PULL_INC pieces, PULL_LEN in total; after each piece: pull force
            (> PULL_STOP_N), grip slip, lost grip -> stop; how much string came through the hole
         Robot collisions, the 0.625 mm string-frame limit and the 300 N grip-crush check run every physics step.
A3 .. A11 are not run (review first).

Unchanged: string physics, V-groove fingertips, 0.5 ms, all collision / penetration / grip-force limits.

    .venv\Scripts\python.exe six_mains\pull_through_test.py --prep
    .venv\Scripts\python.exe six_mains\pull_through_test.py --settle
    .venv\Scripts\python.exe six_mains\pull_through_test.py              (A2 only)
"""
import argparse
import json
import time

import numpy as np

import hang_start_test as Hs
import single_push_test as SP
from hang_start_test import TM, T, CKPT, THT
from main_string_run import APPROACH_SPEED, CLOSED_PLAN, OPEN, WALL_CLEAR
import main_string_run as m1

OUT = CKPT / "pull_through"
PREP = OUT / "prep"
TAG = "_pull_through"
SETTLE_RESULT = TM.RESULTS / "pull_through_settle.json"
GRIP_FROM_TIP = 0.030
OUT_TARGET = 0.012
PUSH_INC = 0.002
BUCKLE_STOP = SP.BUCKLE_STOP          # 2 mm
STALL_RATIO = SP.STALL_RATIO          # 0.5
GRIP_SLIP_STOP = SP.GRIP_SLIP_STOP    # 1 mm
LIFT = 0.040
WATCH_S = 1.0
PULL_INC = 0.002
PULL_LEN = 0.020
PULL_STOP_N = 4.0
# settling exactly as the validated hanging start (hang_start_test --settle --natural 0 --drag-keep 0.9995)
SETTLE_NATURAL_S, SETTLE_VEL_KEEP = 0.0, 0.9995


class PrepRun(TM.TailRun):
    def s1(self):
        r = self.grasp_string_near(self.S.point_at_distance_from_tip(GRIP_FROM_TIP), "grasp outside")
        r["grip_point_from_tip_mm"] = round(self.grip_point_arc() * 1000, 1)
        r["tip_before_hole_mm"] = round(-self.tip_progress() * 1000, 2)
        return r


class PullThroughRun(SP.SinglePushRun):
    STEPS = [s if s[0] != "A2" else ("A2", "end A: push the tip through M08-head, take it inside and pull it through",
                                     "pull_through") for s in SP.SinglePushRun.STEPS]

    def _past_exit(self):
        return float((self.S.tip() - self.head["exit"]) @ self.head["dir"])

    def _at_entry(self):
        """String length from the tip to the hole's outer end (grows when string is drawn through)."""
        return self.S.arc_from_tip(self.head["entry"])[0]

    def pull_through(self):
        S, h = self.S, self.head
        u = h["dir"]
        r = self.partial
        # ---- 1. push until the tip is OUT_TARGET past the inner end ----
        pad_limit = h["entry"] - self.fwd * WALL_CLEAR
        pad_limit[2] = S.pad()[2]
        arc0, tip0, pad0 = self.grip_point_arc(), S.tip(), S.pad()
        r["push"] = {"grip_from_tip_at_start_mm": round(arc0 * 1000, 2),
                     "tip_past_exit_at_start_mm": round(self._past_exit() * 1000, 2)}
        rows = r["push"]["increments"] = []
        S.mark("A2: push the tip through M08-head")
        while self._past_exit() < OUT_TARGET:
            left = float((pad_limit - S.pad()) @ self.fwd)
            if left < 0.0002:
                raise THT.Failure(f"A2: pad limit reached, tip only {self._past_exit() * 1000:.1f} mm past the inner end")
            p_b, t_b = S.pad(), self.tip_progress()
            self.line(S.pad() + self.fwd * min(PUSH_INC, left, OUT_TARGET - self._past_exit() + 0.0005),
                      CLOSED_PLAN, "A2: push the tip through", m1.PUSH_SPEED)
            dp, dt = float((S.pad() - p_b) @ self.fwd), self.tip_progress() - t_b
            bow, span = self._free_span()
            f = S.finger_string_contacts()
            row = {"t": round(S.data.time, 2), "hand_mm": round(dp * 1000, 2), "tip_mm": round(dt * 1000, 2),
                   "tip_past_exit_mm": round(self._past_exit() * 1000, 2), "free_span_mm": round(span * 1000, 1),
                   "bow_mm": round(bow * 1000, 2), "slip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                   "fingers_N": {k: round(v, 1) for k, v in f.items()}}
            rows.append(row)
            print(f"      push {len(rows):2d}: {json.dumps(row)}", flush=True)
            if min(f.values()) < m1.MIN_GRIP_N:
                raise THT.Failure(f"A2: lost the grip while pushing ({row['fingers_N']})")
            if bow > BUCKLE_STOP:
                raise THT.Failure(f"A2: the free string buckles (bows {bow * 1000:.2f} mm)")
            if dp > 0.0005 and dt < STALL_RATIO * dp:
                raise THT.Failure(f"A2: the tip stalls (hand {dp * 1000:.2f} mm, tip {dt * 1000:.2f} mm)")
            if abs(self.grip_point_arc() - arc0) > GRIP_SLIP_STOP:
                raise THT.Failure(f"A2: the string slides in the fingers ({abs(self.grip_point_arc() - arc0) * 1000:.2f} mm)")
        r["push"].update({"hand_moved_mm": round(float((S.pad() - pad0) @ self.fwd) * 1000, 2),
                          "tip_moved_mm": round(float((S.tip() - tip0) @ self.fwd) * 1000, 2),
                          "tip_past_exit_mm": round(self._past_exit() * 1000, 2),
                          "slip_in_grip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                          "largest_bow_mm": max(x["bow_mm"] for x in rows),
                          "pad_to_frame_mm": round(float((h["entry"] - S.pad()) @ self.fwd) * 1000, 2),
                          "string_in_M08_head_max_offset_mm": self.through("M08-head")})
        # ---- 2. release outside, lift, watch ----
        S.mark("A2: release outside")
        out0 = self._past_exit()
        self.release("A2: release outside")
        self.line(S.pad() + [0, 0, LIFT], OPEN, "A2: lift the open fingers", APPROACH_SPEED)
        S.wait(WATCH_S, "A2: the string is left alone (tip in the hole)")
        r["release"] = {"tip_past_exit_before_mm": round(out0 * 1000, 2),
                        "tip_past_exit_after_lift_and_watch_mm": round(self._past_exit() * 1000, 2),
                        "tip_moved_back_mm": round((out0 - self._past_exit()) * 1000, 2)}
        # ---- 3. grasp the exposed tip inside ----
        S.mark("A2: move inside, grasp the exposed tip")
        tip_in = S.tip().copy()
        g = self.grasp_string_near(h["exit"] + u * WALL_CLEAR, "A2: grasp the exposed tip inside")
        r["inside_grasp"] = {**g, "pad_past_exit_mm": round(float((S.pad() - h["exit"]) @ u) * 1000, 2),
                             "tip_ahead_of_pad_mm": round(self.grip_point_arc() * 1000, 2),
                             "tip_moved_by_the_approach_mm": round(float(np.linalg.norm(S.tip() - tip_in)) * 1000, 2)}
        # ---- 4. pull through ----
        S.mark("A2: pull the string through M08-head")
        arc1, ent1, pad1 = self.grip_point_arc(), self._at_entry(), S.pad()
        prow = r["pull"] = {"increments": []}
        while float((S.pad() - pad1) @ u) < PULL_LEN - 0.0002:
            a_b = self._at_entry()
            self.line(S.pad() + u * PULL_INC, CLOSED_PLAN, "A2: pull the string through", m1.PULL_SPEED)
            f = S.finger_string_contacts()
            force = float(S.grip_detail()["pull"] @ u)
            row = {"t": round(S.data.time, 2), "hand_mm": round(float((S.pad() - pad1) @ u) * 1000, 2),
                   "drawn_through_mm": round((self._at_entry() - ent1) * 1000, 2),
                   "pull_force_N": round(force, 3), "slip_mm": round(abs(self.grip_point_arc() - arc1) * 1000, 3),
                   "fingers_N": {k: round(v, 1) for k, v in f.items()}}
            prow["increments"].append(row)
            print(f"      pull {len(prow['increments']):2d}: {json.dumps(row)}", flush=True)
            if min(f.values()) < m1.MIN_GRIP_N:
                raise THT.Failure(f"A2: lost the grip while pulling ({row['fingers_N']})")
            if force > PULL_STOP_N:
                raise THT.Failure(f"A2: pull force {force:.2f} N above {PULL_STOP_N} N")
            if abs(self.grip_point_arc() - arc1) > GRIP_SLIP_STOP:
                raise THT.Failure(f"A2: the string slides in the fingers while pulling")
        prow.update({"hand_moved_mm": round(float((S.pad() - pad1) @ u) * 1000, 2),
                     "string_drawn_through_mm": round((self._at_entry() - ent1) * 1000, 2),
                     "max_pull_force_N": max(x["pull_force_N"] for x in prow["increments"]),
                     "slip_in_grip_mm": round(abs(self.grip_point_arc() - arc1) * 1000, 3)})
        r["result"] = {"tip_past_exit_mm": round(self._past_exit() * 1000, 1),
                       "tip_inside_racket_mm": round(self._past_exit() * 1000, 1),
                       "string_in_M08_head_max_offset_mm": self.through("M08-head"),
                       "max_bend_deg": S.max_bend_deg()}
        return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--settle", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.prep:
        run = PrepRun(TM.OUT, PREP, "_pull_through_prep")
        print(json.dumps(run.run("A1", "A1", TM.START), indent=1, default=float)[:3000])
    elif a.settle:
        Hs.NATURAL_S, Hs.VEL_KEEP = SETTLE_NATURAL_S, SETTLE_VEL_KEEP
        run = PullThroughRun(OUT, OUT, TAG + "_settle")
        res = run.build_start(PREP / "after_A1.pkl", OUT, SETTLE_RESULT)
        print(json.dumps({k: v for k, v in res.items() if k != "removed_geoms"}, indent=1, default=float)[:6000])
    else:
        if not json.loads(SETTLE_RESULT.read_text()).get("valid"):
            raise SystemExit("the start state did not pass its checks - not running A2")
        run = PullThroughRun(OUT, OUT, TAG)
        print(json.dumps(run.run("A2", "A2", TM.START), indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
