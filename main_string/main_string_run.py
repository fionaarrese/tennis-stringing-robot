"""
main_string_run.py - FIRST MILESTONE: one Panda with the slim gripper inserts one central main
string (M08) through both of its holes, in the MuJoCo physics simulation.

    .venv\\Scripts\\python.exe main_string\\main_string_run.py

The string is a separate physical object (56 pieces of 10 mm joined by bending springs) that lies in
the feeder tube. The robot can only move it through friction between its fingertips and the string:
nothing attaches the string to the hand and nothing is teleported. Each new grasp is planned from
where the string actually is in the simulation (an ideal camera; no vision system is modeled).

Sequence (racket flat on the turntable at 90 deg, empty: M08 is the first main to be strung):
  1. grasp the string outside the racket, 15 mm from its tip (fingers come down from above)
  2. push the tip through hole M08-head (repeated short pushes: grasp - push - release - slide back,
     with the fingers never more than about 20 mm from the hole so the string cannot buckle)
  3. release the string and lift the gripper
  4. regrasp the exposed tip from inside the racket
  5. pull the string across the racket head toward the throat (the rest of the string follows
     through the first hole and the feeder tube)
  6. push the tip through hole M08-throat (again with short pushes)
  7. release and lift; check the result

Every robot motion is planned with IK + collision checks (ms_core.Planner) and executed with the
Panda's motors, gravity and contacts (ms_core.Sim). Writes results/main_string_log.json and
results/main_string_recording.npz (the simulated states, for the video and screenshots).
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ms_core import Failure, Planner, Sim, pinch_rot  # noqa: E402
from scene_main import STRING_R, TURNTABLE_DEG, hole_world  # noqa: E402
from slim_gripper import GRASP_CMD  # noqa: E402

RESULTS = HERE / "results"
MAIN = 8
OPEN = STRING_R + 0.0015          # each finger 1.5 mm from the string
CLOSED_PLAN = 0.00045             # finger position used in planning when closed on the string
WALL_CLEAR = 0.004                # finger-pad center at least 4 mm from a frame surface (2.5 mm half width + 1.5 mm)
FIRST_GRIP_FROM_TIP = 0.015
SLIDE_BACK = 0.015
INSIDE_EXPOSED = 0.030            # push until 30 mm of string are inside the racket
OUTSIDE_TARGET = 0.015            # finish with the tip at least 15 mm out of the second hole
APPROACH_SPEED, PUSH_SPEED, PULL_SPEED, JOINT_SPEED = 0.020, 0.008, 0.020, 0.5
MIN_GRIP_N = 2.0                  # a grasp counts only if each finger presses at least this hard


class Run:
    def __init__(self):
        self.P, self.S = Planner(), Sim()
        self.head, self.throat = hole_world(f"M{MAIN:02d}-head"), hole_world(f"M{MAIN:02d}-throat")
        self.fwd = self.head["dir"]                      # from the head toward the throat
        self.rot = pinch_rot(self.fwd)
        self.log = []
        self.grasp_count = 0

    # ---- measurements ----------------------------------------------------------------------
    def tip_progress(self):
        """How far the string tip is past the OUTSIDE of the first hole, along the main (m)."""
        return float((self.S.tip() - self.head["entry"]) @ self.fwd)

    def tip_past_throat_outside(self):
        return float((self.S.tip() - self.throat["entry"]) @ self.fwd)

    def grip_point_arc(self):
        return self.S.arc_from_tip(self.S.pad())[0]

    def string_in_hole(self, h):
        """Does the string centerline run through the hole channel (entry -> exit)? Returns the
        largest distance of the string from the hole axis inside the channel (mm), or None."""
        pts = self.S.string_points()
        axis = h["exit"] - h["entry"]
        L = np.linalg.norm(axis)
        u = axis / L
        inside = []
        # sample the polyline finely
        for a, b in zip(pts[:-1], pts[1:]):
            for t in np.linspace(0, 1, 11):
                p = a + (b - a) * t
                s = (p - h["entry"]) @ u
                if 0 <= s <= L:
                    inside.append(np.linalg.norm(p - h["entry"] - u * s))
        if not inside:
            return None
        return round(max(inside) * 1000, 3)

    def max_bend_deg(self):
        pts = self.S.string_points()
        d = np.diff(pts, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        cos = np.clip(np.einsum("ij,ij->i", d[:-1], d[1:]), -1, 1)
        return round(float(np.degrees(np.arccos(cos)).max()), 2)

    # ---- motions ---------------------------------------------------------------------------
    def line(self, target, finger, label, speed):
        qs = self.P.line(self.S.q_cmd, target, self.rot, finger, label)
        L = float(np.linalg.norm(self.P.arm.fk(qs[-1])[0] - self.P.arm.fk(qs[0])[0]))
        self.S.run_path(qs, max(0.3, L / speed), label, settle=0.2)

    def goto(self, target, finger, label):
        for kind, qs in self.P.goto(self.S.q_cmd, target, self.rot, finger, label):
            if kind == "joint":
                dur = max(1.0, float(np.max(np.abs(np.array(qs[-1]) - np.array(qs[0])))) / JOINT_SPEED)
                self.S.run_path(qs, dur, label, settle=0.5)
            else:
                L = float(np.linalg.norm(self.P.arm.fk(qs[-1])[0] - self.P.arm.fk(qs[0])[0]))
                self.S.run_path(qs, max(0.3, L / APPROACH_SPEED), label, settle=0.2)

    def grasp(self, label):
        before = self.S.finger_string_contacts()
        self.S.fingers(GRASP_CMD, label, 0.5)
        f = self.S.finger_string_contacts()
        self.grasp_count += 1
        if min(f.values()) < MIN_GRIP_N:
            raise Failure(f"{label}: the fingers did not grip the string (finger forces {f})")
        return {"touched_string_before_closing": any(v > 0 for v in before.values()),
                "finger_force_N": {k: round(v, 1) for k, v in f.items()},
                "finger_opening_mm": round(self.S.finger_opening() * 1000, 3)}

    def release(self, label):
        self.S.fingers(OPEN, label, 0.4)

    def grasp_string_near(self, p_wanted, label):
        """Go above the string point closest to p_wanted, come down open, and grasp."""
        s, _ = self.S.arc_from_tip(p_wanted)
        g = self.S.point_at_distance_from_tip(s)
        self.goto(g + [0, 0, 0.06], OPEN, label + ": move above the string")
        self.line(g, OPEN, label + ": fingers down beside the string", APPROACH_SPEED)
        return self.grasp(label + ": close")

    def push_strokes(self, pad_limit, done, label, max_strokes=8):
        """Repeated grasp-push-release-slide-back strokes along the main until done() is true.
        The string is already grasped at the start."""
        strokes = []
        for k in range(max_strokes):
            arc0, tip0, pad0 = self.grip_point_arc(), self.S.tip(), self.S.pad()
            target = pad_limit
            self.S.mark(f"{label}: push {k + 1}")
            self.line(target, CLOSED_PLAN, f"{label}: push {k + 1}", PUSH_SPEED)
            pad_moved = float((self.S.pad() - pad0) @ self.fwd)
            tip_moved = float((self.S.tip() - tip0) @ self.fwd)
            strokes.append({"pad_moved_mm": round(pad_moved * 1000, 2), "tip_moved_mm": round(tip_moved * 1000, 2),
                            "slip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                            "max_bend_deg": self.max_bend_deg()})
            if done():
                return strokes
            self.release(f"{label}: release")
            back = self.S.pad() - self.fwd * SLIDE_BACK
            self.line(back, OPEN, f"{label}: slide back along the string (open)", APPROACH_SPEED)
            self.grasp(f"{label}: regrasp")
        raise Failure(f"{label}: target not reached after {max_strokes} pushes")

    # ---- the sequence ------------------------------------------------------------------------
    def step(self, number, name, fn):
        t0 = time.time()
        self.S.mark(f"STEP {number}: {name}")
        entry = {"step": number, "name": name, "t_start": round(self.S.data.time, 2)}
        try:
            entry.update(fn() or {})
            entry["ok"] = True
        except Failure as e:
            entry["ok"] = False
            entry["detail"] = str(e)
        entry["t_end"] = round(self.S.data.time, 2)
        entry["robot_contacts_so_far"] = len(self.S.robot_hits)
        entry["wall_seconds"] = round(time.time() - t0, 1)
        self.log.append(entry)
        print(f"  {'ok  ' if entry['ok'] else 'FAIL'} step {number}: {name}" +
              ("" if entry["ok"] else f"  -> {entry['detail']}"), flush=True)
        return entry["ok"]

    def run(self):
        S, P = self.S, self.P
        g0 = S.point_at_distance_from_tip(FIRST_GRIP_FROM_TIP)
        for seed in P.arm.seeds:                        # start pose: 15 cm above the first grasp point
            q, pe, ae = P.arm.solve(seed, g0 + [0, 0, 0.15], self.rot, iters=400)
            if P.arm.good(pe, ae) and P.collision(q, OPEN) is None:
                S.set_start(q)
                break
        S.fingers(OPEN, "open the gripper", 0.5)
        S.wait(1.0, "settle")

        def s1():
            r = self.grasp_string_near(S.point_at_distance_from_tip(FIRST_GRIP_FROM_TIP), "grasp outside")
            r["grip_point_from_tip_mm"] = round(self.grip_point_arc() * 1000, 1)
            return r

        def s2():
            pad_limit = self.head["entry"] - self.fwd * WALL_CLEAR
            pad_limit[2] = S.pad()[2]
            target = self.head["length"] + INSIDE_EXPOSED
            strokes = self.push_strokes(pad_limit, lambda: self.tip_progress() >= target - 0.001, "insert into M08-head")
            return {"strokes": strokes, "tip_inside_racket_mm": round((self.tip_progress() - self.head["length"]) * 1000, 1)}

        def s3():
            self.release("release")
            self.line(S.pad() + [0, 0, 0.05], OPEN, "lift", APPROACH_SPEED)
            t = S.tip()
            S.wait(1.0, "string left alone")
            return {"string_tip_moved_after_release_mm": round(float(np.linalg.norm(S.tip() - t)) * 1000, 3),
                    "string_in_first_hole_max_offset_mm": self.string_in_hole(self.head)}

        def s4():
            want = self.head["exit"] + self.fwd * WALL_CLEAR
            r = self.grasp_string_near(want, "regrasp inside")
            r["tip_ahead_of_fingers_mm"] = round(self.grip_point_arc() * 1000, 1)
            return r

        def s5():
            lead = self.grip_point_arc()
            stop = self.throat["exit"] - self.fwd * (lead + 0.003)     # tip stops 3 mm before the throat wall
            stop[2] = S.pad()[2]
            arc0, tip0 = self.grip_point_arc(), S.tip()
            chunks, regrasps = [], 0
            while float((stop - S.pad()) @ self.fwd) > 0.0005:
                nxt = S.pad() + self.fwd * min(0.05, float((stop - S.pad()) @ self.fwd))
                nxt[2] = stop[2]
                a0 = self.grip_point_arc()
                try:
                    self.line(nxt, CLOSED_PLAN, "pull across the racket", PULL_SPEED)
                except Failure as e:
                    # repeated grasp-pull-release: let go, find a new arm pose, grasp again here
                    regrasps += 1
                    if regrasps > 4:
                        raise
                    self.release("pull: release to change arm pose")
                    self.line(S.pad() + [0, 0, 0.05], OPEN, "pull: lift", APPROACH_SPEED)
                    self.grasp_string_near(S.pad() - [0, 0, 0.05], "pull: regrasp")
                    chunks.append({"regrasp_because": str(e)})
                    continue
                chunks.append({"slip_mm": round(abs(self.grip_point_arc() - a0) * 1000, 3)})
            return {"pull_length_mm": round(float((S.tip() - tip0) @ self.fwd) * 1000, 1), "regrasps": regrasps,
                    "total_slip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3), "chunks": chunks,
                    "string_through_first_hole_max_offset_mm": self.string_in_hole(self.head),
                    "max_bend_deg": self.max_bend_deg()}

        def s6():
            pad_limit = self.throat["exit"] - self.fwd * WALL_CLEAR
            pad_limit[2] = S.pad()[2]
            strokes = self.push_strokes(pad_limit, lambda: self.tip_past_throat_outside() >= OUTSIDE_TARGET,
                                        "insert into M08-throat")
            return {"strokes": strokes, "tip_out_of_second_hole_mm": round(self.tip_past_throat_outside() * 1000, 1)}

        def s7():
            self.release("final release")
            self.line(S.pad() + [0, 0, 0.08], OPEN, "lift away", APPROACH_SPEED)
            S.wait(1.5, "string left alone")
            return {"tip_out_of_second_hole_mm": round(self.tip_past_throat_outside() * 1000, 1),
                    "string_in_M08_head_max_offset_mm": self.string_in_hole(self.head),
                    "string_in_M08_throat_max_offset_mm": self.string_in_hole(self.throat)}

        steps = [("1", "grasp the string outside the racket, 15 mm from the tip", s1),
                 ("2", "insert the tip through hole M08-head", s2),
                 ("3", "release the string", s3),
                 ("4", "regrasp the exposed tip inside the racket", s4),
                 ("5", "pull the string across the racket head", s5),
                 ("6", "insert the tip through hole M08-throat", s6),
                 ("7", "release and check", s7)]
        for number, name, fn in steps:
            if not self.step(number, name, fn):
                break
        return self.finish()

    def finish(self):
        S = self.S
        final = self.log[-1]
        ok = all(e["ok"] for e in self.log) and len(self.log) == 7
        through_both = ok and final.get("string_in_M08_head_max_offset_mm") is not None and \
            final.get("string_in_M08_throat_max_offset_mm") is not None
        summary = {"milestone_complete": bool(through_both and not S.robot_hits),
                   "steps_ok": sum(e["ok"] for e in self.log), "steps_total": 7,
                   "robot_contacts_with_racket_or_feeder": S.robot_hits,
                   "number_of_grasps": self.grasp_count,
                   "simulated_seconds": round(S.data.time, 1),
                   "turntable_deg": TURNTABLE_DEG, "main": f"M{MAIN:02d}"}
        out = {"summary": summary, "steps": self.log, "events": S.events}
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "main_string_log.json").write_text(json.dumps(out, indent=1, default=float))
        np.savez_compressed(RESULTS / "main_string_recording.npz", qpos=np.array(S.frames),
                            t=np.array(S.frame_times),
                            marks_t=np.array([m[0] for m in S.phase_marks]),
                            marks_text=np.array([m[1] for m in S.phase_marks]))
        return summary


if __name__ == "__main__":
    t0 = time.time()
    summary = Run().run()
    print(json.dumps(summary, indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s")
