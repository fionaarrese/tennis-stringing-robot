"""
two_mains_run.py - MILESTONE 2: two consecutive mains, M08 then M07, with ONE continuous string.

    .venv\\Scripts\\python.exe two_mains\\two_mains_run.py              (whole sequence)
    .venv\\Scripts\\python.exe two_mains\\two_mains_run.py --from 8     (continue from the saved state after step 7)

Why M07 next: the Wilson Blade 98 16x19 is strung starting with the two centre mains at the head
(hole_data.json: "start mains at head"; centre mains are M08 = 1H/1T left and M09 = 1H/1T right).
One half of the string makes M08 and then continues outward on the SAME side: out of 1T, around the
outside of the throat bridge, into 2T (= M07-throat), up to 2H (= M07-head), and so on to the outer
mains. M09 is strung by the other half of the string (in this simulation that half is represented
by the feeder tube outside M08-head). So the next main for our string end is M07, entered from the
throat side.

Steps (racket flat on the turntable at 90 deg, empty racket; the same scene and gripper as milestone 1):
  M08 (exactly the milestone-1 method)
   1 grasp the string outside, 15 mm from the tip      5 pull it across the racket
   2 push it through M08-head (short strokes)          6 push it through M08-throat
   3 release                                           7 release and check M08
   4 regrasp the tip inside the racket
  Transition (new)
   8 pull more string out of M08-throat (slack for the loop around the frame)
   9 carry the tip around to the outside of M07-throat: the string bends around the outside of the
     throat bridge
  M07
  10 push the tip through M07-throat                  13 pull it across the racket toward the head
  11 release (does the string stay in place?)          14 push it through M07-head
  12 regrasp the tip inside the racket                 15 release and check both mains

The string is one continuous physical object all the time. Nothing attaches it to the hand, nothing
is teleported; each grasp is planned from where the string actually is (an ideal camera). Every robot
motion is planned with IK + collision checks and executed in physics.

After every step the complete physics state is saved (checkpoints/after_step<N>.pkl), so a later step
can be re-run from there. Restoring a saved state is exactly the same as continuing the simulation.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "main_string"))

import main_string_run as m1  # noqa: E402
from main_string_run import (APPROACH_SPEED, CLOSED_PLAN, FIRST_GRIP_FROM_TIP, INSIDE_EXPOSED,  # noqa: E402
                             JOINT_SPEED, OPEN, OUTSIDE_TARGET, PULL_SPEED, PUSH_SPEED, WALL_CLEAR)
from scene_main import hole_world  # noqa: E402
from scene_two import CLAMP_JAW, clamp_center  # noqa: E402
from tm_core import Failure, Planner, Sim, pinch_rot  # noqa: E402

RESULTS = HERE / "results"
CKPT = HERE / "checkpoints"

# transition and M07 parameters
PULL_OUT_FLAT = 0.060         # step 8: extra string pulled out of M08-throat (makes the loop): first straight
PULL_OUT_UP = 0.100           # ... then diagonally upward, out of the throat opening
PULL_OUT_UP_DEG = 35.0
M07_GRIP = 0.032              # step 8: regrip this far behind the tip, so that the first push into M07-throat
                              # carries the tip past the clamp jaws
PRE_GAP = 0.006               # tip this far in front of the hole before the push
STAY_WAIT = 2.0
MIN_LEAD = 0.012              # step 13 (only with regrip_mid): regrip when the tip is closer than this to the fingers ...
REGRIP_LEAD = 0.027           # ... at this distance behind the tip
# (STAY_WAIT: step 11 watches the released string this long)
M07H_STROKE = 0.010           # step 14: push strokes of 10 mm after the first (aimed) push
M07H_MAX_STROKES = 8
M07H_MAX_FREE = 0.034         # step 14 (v2): regrasp at most this far behind the end of the push
INSERT_SPEED = 0.003          # step 14 (v2): slow, controlled pushes (milestone 1: 8 mm/s)
SNUG_GRIP_FROM_WALL = 0.020   # step 15: grip M08 this far (+ WALL_CLEAR) inside the throat wall
SNUG_FORCE = 2.0              # step 15: stop drawing M08 back at this pull force (the grip holds ~6 N)
SNUG_SPEED = 0.005            # step 15: slow (the 20 mm/s pulls snagged at the hole edges)
FLAT_GRIP_OFFSET = 0.0015     # step 15: pad centre this far above the string (string on the flat pad face)
SNUG_FINE_BELOW = 70.0
RELAX_FORCE, RELAX_TIME = 0.5, 3.0   # step 15: controlled release (grip force down to 0.5 N over 3 s)        # step 15: 2 mm steps once the loop is shorter than this (mm)


class Run(m1.Run):
    """Milestone-1 helper methods (line, goto, grasp, release, grasp_string_near, step, ...)
    with the milestone-2 scene, and the names 'head'/'throat' meaning the first/second hole of the
    main currently being strung."""

    def __init__(self, grip=30.0, load_dir=CKPT, save_dir=CKPT, tag=""):
        self.P, self.S = Planner(), Sim()
        self.grip = grip                 # grip force (N per finger) used from step 13 on
        self.load_dir, self.save_dir, self.tag = Path(load_dir), Path(save_dir), tag
        # Releasing in the middle of the M07 pull to regrip farther back was tried and failed (the
        # released 27 cm span sags out of the open fingers, see README): off, the hand keeps its grip.
        self.regrip_mid = False
        self.pull_speed = PULL_SPEED     # step 13 pull speed (m/s); --pull-speed
        self.h = {n: hole_world(n) for n in ("M08-head", "M08-throat", "M07-throat", "M07-head")}
        self.use("M08-head", "M08-throat")
        self.log = []
        self.grasp_count = 0
        self.notes = {}
        self.use_clamp = False         # from step 10 on: the clamp holds M07 whenever the robot lets go
        self.keep_clamp = False        # step 15: the clamp stays closed on M07 while the robot works on M08

    # The stringing-machine clamp (added after the first attempt, see README): it closes before the
    # robot lets go of the string and opens again once the robot has a new grip.
    def release(self, label):
        if self.use_clamp and not self.S.clamp_closed:
            self.S.clamp(True, "clamp closes")
        super().release(label)

    def grasp(self, label):
        r = super().grasp(label)
        if self.use_clamp and self.S.clamp_closed and not self.keep_clamp:
            self.S.clamp(False, "clamp opens")
        return r

    def use(self, first, second):
        self.head, self.throat = self.h[first], self.h[second]
        self.fwd = self.head["dir"]                        # along the main, from its first hole to its second
        self.rot = pinch_rot(self.fwd)
        self.first, self.second = first, second

    # ---- measurements ------------------------------------------------------------------------
    def through(self, name):
        return self.S.string_through(self.h[name])

    def material_at(self, name):
        """Position along the string (from the tail) of the string point at the hole's outer end."""
        return self.S.material_at(self.h[name]["entry"])

    def hole_order(self):
        """Arc positions (from the tail) where the string passes the four holes, in mm, or None."""
        out = {}
        for n in ("M08-head", "M08-throat", "M07-throat", "M07-head"):
            h = self.h[n]
            s, dist = self.S.arc_from_tip((h["entry"] + h["exit"]) / 2)
            out[n] = round((self.S.length - s) * 1000, 1) if dist < 0.0025 else None
        return out

    def loop_info(self):
        """How the string goes from M08-throat to M07-throat outside the bridge."""
        pts = self.S.string_points()
        a8 = self.S.length - self.S.arc_from_tip(self.h["M08-throat"]["entry"])[0]
        a7 = self.S.length - self.S.arc_from_tip(self.h["M07-throat"]["entry"])[0]
        cum = np.concatenate([[0], np.cumsum(self.S.segs)])
        sel = pts[(cum >= min(a8, a7) - 1e-9) & (cum <= max(a8, a7) + 1e-9)]
        face_y = (self.h["M08-throat"]["entry"][1] + self.h["M07-throat"]["entry"][1]) / 2
        if len(sel) == 0:
            return {"loop_length_mm": round((a7 - a8) * 1000, 1)}
        return {"loop_length_mm": round((a7 - a8) * 1000, 1),
                "loop_reaches_out_mm": round(float(face_y - sel[:, 1].min()) * 1000, 1),
                "loop_highest_above_racket_plane_mm": round(float(sel[:, 2].max() - 0.55) * 1000, 1)}

    def inside_frame_samples(self):
        """String centerline samples inside solid frame material around the throat bridge (0.5 mm
        sampling): inside the bridge band but not inside one of the holes M09-M06 throat."""
        pts = self.S.string_points()
        holes = [hole_world(f"M{n:02d}-throat") for n in (6, 7, 8, 9, 10)]
        n_in = 0
        for a, b in zip(pts[:-1], pts[1:]):
            if max(a[1], b[1]) < -0.180 or min(a[1], b[1]) > -0.160 or min(abs(a[0]), abs(b[0])) > 0.04:
                continue
            for t in np.linspace(0, 1, 11):
                p = a + (b - a) * t
                lo = -0.1758 if abs(p[0]) < 0.011 else -0.1747
                hi = -0.1636 if abs(p[0]) < 0.011 else -0.1624
                if lo + 0.0003 < p[1] < hi - 0.0003 and abs(p[2] - 0.55) < 0.0103:
                    if not any(abs(p[0] - h["entry"][0]) < 0.002 and abs(p[2] - 0.55) < 0.002 for h in holes):
                        n_in += 1
        return n_in

    # ---- motions not in milestone 1 ----------------------------------------------------------
    def pose_path(self, waypoints, finger, label, speed):
        """Pad through a list of (position, rotation) poses, straight lines with the hand rotation
        turning smoothly (slerp) along each one; IK every 1 mm / 1 deg, collision checks."""
        P, S = self.P, self.S
        q = S.q_cmd.copy()
        p0, R0 = P.arm.fk(q)
        qs = [q]
        total = 0.0
        for p1, R1 in waypoints:
            q0r, q1r = np.zeros(4), np.zeros(4)
            mujoco.mju_mat2Quat(q0r, R0.flatten())
            mujoco.mju_mat2Quat(q1r, np.asarray(R1).flatten())
            if q0r @ q1r < 0:
                q1r = -q1r
            ang = 2 * math.acos(min(1.0, abs(float(q0r @ q1r))))
            dist = float(np.linalg.norm(p1 - p0))
            n = max(2, int(math.ceil(max(dist / 0.001, math.degrees(ang) / 1.0))) + 1)
            for i, u in enumerate(np.linspace(0, 1, n)[1:]):
                qu = _slerp(q0r, q1r, u)
                Ru = np.zeros(9)
                mujoco.mju_quat2Mat(Ru, qu)
                q, pe, ae = P.arm.solve(q, (1 - u) * p0 + u * p1, Ru.reshape(3, 3))
                if not P.arm.good(pe, ae):
                    raise Failure(f"{label}: IK cannot follow the path ({pe*1000:.1f} mm, {math.degrees(ae):.1f} deg)")
                if i % 2 == 0 or i == n - 2:
                    hit = P.collision(q, finger)
                    if hit:
                        raise Failure(f"{label}: {hit}")
                qs.append(q)
            total += max(dist, ang * 0.03)
            p0, R0 = p1, np.asarray(R1)
        S.run_path(qs, max(0.5, total / speed), label, settle=0.3)

    def push_until(self, pad_limit, done, label, slide_back, max_strokes=8):
        """Milestone-1 push strokes (grasp - push - release - slide back open - regrasp), with the
        slide-back length as a parameter, and the string's motion while it is not held measured."""
        strokes = self.partial.setdefault("strokes", [])      # kept in the log even if a stroke fails
        for k in range(max_strokes):
            arc0, tip0, pad0 = self.grip_point_arc(), self.S.tip(), self.S.pad()
            self.S.mark(f"{label}: push {k + 1}")
            self.line(pad_limit, CLOSED_PLAN, f"{label}: push {k + 1}", PUSH_SPEED)
            stroke = {"pad_moved_mm": round(float((self.S.pad() - pad0) @ self.fwd) * 1000, 2),
                      "tip_moved_mm": round(float((self.S.tip() - tip0) @ self.fwd) * 1000, 2),
                      "slip_in_grip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                      "max_bend_deg": self.S.max_bend_deg()}
            strokes.append(stroke)
            if done():
                return strokes
            tip_before = self.S.tip()
            self.release(f"{label}: release")
            back = self.S.pad() - self.fwd * slide_back
            self.line(back, OPEN, f"{label}: slide back along the string (open)", APPROACH_SPEED)
            g = self.grasp(f"{label}: regrasp")
            stroke["string_moved_while_not_held_mm"] = round(float((self.S.tip() - tip_before) @ self.fwd) * 1000, 2)
            stroke["regrasp_force_N"] = g["finger_force_N"]
        raise Failure(f"{label}: target not reached after {max_strokes} pushes")

    def pull_across(self, label):
        """Milestone-1 step 5: pull the string along the main until the tip is 3 mm before the
        second hole (continuous pulls of up to 50 mm; regrasp with a new arm pose if needed)."""
        S = self.S
        lead = self.grip_point_arc()
        stop = self.throat["exit"] - self.fwd * (lead + 0.003)
        stop[2] = S.pad()[2]
        arc0, tip0 = self.grip_point_arc(), S.tip()
        m08_0 = self.material_at("M08-head")
        chunks, regrasps, regrips = [], 0, 0
        self.partial["chunks"] = chunks            # kept in the log even if the pull fails
        while True:
            lead = self.grip_point_arc()
            if lead < MIN_LEAD and self.use_clamp and self.regrip_mid:
                # the string creeps slowly through the fingers (MuJoCo's soft friction): before the tip
                # reaches the fingers, let go (the clamp holds M07) and grip again farther behind the tip
                # (fingers stay open around the string while sliding back, so a sagging string cannot escape)
                self.release(f"{label}: release to regrip")
                self.line(S.pad() - self.fwd * (REGRIP_LEAD - lead), OPEN, f"{label}: slide back along the string (open)",
                          APPROACH_SPEED)
                self.grasp(f"{label}: regrip farther back")
                chunks.append({"regrip_lead_was_mm": round(lead * 1000, 1)})
                regrips += 1
                lead = self.grip_point_arc()
            if not 0.003 < lead < 0.080:
                raise Failure(f"{label}: the string is no longer in the fingers (tip {lead * 1000:.0f} mm ahead)")
            # the stop is recomputed from the measured lead before every 50 mm pull (the string creeps
            # back through the fingers, so a stop fixed at the start would drive the tip into the wall)
            stop = self.throat["exit"] - self.fwd * (lead + 0.003)
            stop[2] = self.throat["exit"][2]       # back up to the string plane (a released string sags)
            if float((stop - S.pad()) @ self.fwd) <= 0.0005:
                break
            if chunks and "slip_mm" in chunks[-1]:
                chunks[-1]["stop_recomputed_lead_mm"] = round(lead * 1000, 2)
            nxt = S.pad() + self.fwd * min(0.05, float((stop - S.pad()) @ self.fwd))
            nxt[2] = S.pad()[2] + (stop[2] - S.pad()[2]) * min(1.0, 0.05 / max(0.05, float((stop - S.pad()) @ self.fwd)))
            a0, p0 = self.grip_point_arc(), S.pad()
            try:
                self.line(nxt, CLOSED_PLAN, label, self.pull_speed if self.use_clamp else PULL_SPEED)
            except Failure as e:
                regrasps += 1
                if regrasps > 4:
                    raise
                self.release(f"{label}: release to change arm pose")
                self.line(S.pad() + [0, 0, 0.05], OPEN, f"{label}: lift", APPROACH_SPEED)
                self.grasp_string_near(S.pad() - [0, 0, 0.05], f"{label}: regrasp")
                chunks.append({"regrasp_because": str(e)})
                continue
            f = S.finger_string_contacts()
            if min(f.values()) < m1.MIN_GRIP_N:
                raise Failure(f"{label}: lost the grip while pulling (finger forces {f})")
            chunks.append({"slip_mm": round(abs(self.grip_point_arc() - a0) * 1000, 3),
                           "pad_moved_mm": round(float((S.pad() - p0) @ self.fwd) * 1000, 1),
                           "lead_after_mm": round(self.grip_point_arc() * 1000, 2),
                           "tip_to_inner_wall_of_{}_mm".format(self.second):
                               round(float((self.throat["exit"] - S.tip()) @ self.fwd) * 1000, 2),
                           "finger_force_N": {k: round(v, 1) for k, v in f.items()}})
        slips = [c["slip_mm"] for c in chunks if "slip_mm" in c]
        moved = sum(c["pad_moved_mm"] for c in chunks if "pad_moved_mm" in c)
        return {"pull_length_mm": round(float((S.tip() - tip0) @ self.fwd) * 1000, 1), "regrasps": regrasps,
                "lead_start_mm": round(arc0 * 1000, 2), "lead_end_mm": round(self.grip_point_arc() * 1000, 2),
                "slip_per_100_mm_pulled_mm": round(sum(slips) / max(moved, 1e-6) * 100, 3),
                "regrips_farther_back": regrips, "total_slip_in_grip_mm": round(sum(slips), 3), "chunks": chunks,
                "string_slid_into_M08_head_mm": round((self.material_at("M08-head") - m08_0) * 1000, 1),
                "max_bend_deg": S.max_bend_deg()}

    # ---- the steps ---------------------------------------------------------------------------
    def s1(self):
        r = self.grasp_string_near(self.S.point_at_distance_from_tip(FIRST_GRIP_FROM_TIP), "grasp outside")
        r["grip_point_from_tip_mm"] = round(self.grip_point_arc() * 1000, 1)
        return r

    def s2(self):
        pad_limit = self.head["entry"] - self.fwd * WALL_CLEAR
        pad_limit[2] = self.S.pad()[2]
        target = self.head["length"] + INSIDE_EXPOSED
        strokes = self.push_until(pad_limit, lambda: self.tip_progress() >= target - 0.001,
                                  f"insert into {self.first}", m1.SLIDE_BACK)
        return {"strokes": strokes, "tip_inside_racket_mm": round((self.tip_progress() - self.head["length"]) * 1000, 1)}

    def s3(self):
        self.release("release")
        self.line(self.S.pad() + [0, 0, 0.05], OPEN, "lift", APPROACH_SPEED)
        t = self.S.tip()
        self.S.wait(1.0, "string left alone")
        return {"string_tip_moved_after_release_mm": round(float(np.linalg.norm(self.S.tip() - t)) * 1000, 3),
                f"string_in_{self.first}_max_offset_mm": self.through(self.first)}

    def s4(self):
        r = self.grasp_string_near(self.head["exit"] + self.fwd * WALL_CLEAR, "regrasp inside")
        r["tip_ahead_of_fingers_mm"] = round(self.grip_point_arc() * 1000, 1)
        return r

    def s5(self):
        return self.pull_across(f"pull across {self.first[:3]}")

    def s6(self):
        pad_limit = self.throat["exit"] - self.fwd * WALL_CLEAR
        pad_limit[2] = self.S.pad()[2]
        strokes = self.push_until(pad_limit, lambda: self.tip_past_throat_outside() >= OUTSIDE_TARGET,
                                  f"insert into {self.second}", m1.SLIDE_BACK)
        return {"strokes": strokes, "tip_out_of_second_hole_mm": round(self.tip_past_throat_outside() * 1000, 1)}

    def s7(self):
        self.release("release")
        self.line(self.S.pad() + [0, 0, 0.08], OPEN, "lift away", APPROACH_SPEED)
        self.S.wait(1.5, "string left alone")
        return {"tip_out_of_second_hole_mm": round(self.tip_past_throat_outside() * 1000, 1),
                f"string_in_{self.first}_max_offset_mm": self.through(self.first),
                f"string_in_{self.second}_max_offset_mm": self.through(self.second)}

    def s8(self):
        """Pull extra string out of M08-throat: grasp the tip outside the throat bridge and pull it
        diagonally up and away (the rest follows through M08 from the feeder)."""
        S = self.S
        self.use("M08-head", "M08-throat")
        want = self.throat["entry"] + self.fwd * (WALL_CLEAR + 0.002)
        r = self.grasp_string_near(want, "grasp the tip outside the throat")
        m08_0, tip0 = self.material_at("M08-head"), S.tip()
        a0 = self.grip_point_arc()
        # (a) pull straight out along the main, staying inside the throat opening
        S.mark("pull string out of M08-throat")
        self.line(S.pad() + self.fwd * PULL_OUT_FLAT, CLOSED_PLAN, "pull string out of M08-throat", PULL_SPEED)
        slip_a = abs(self.grip_point_arc() - a0)
        # (b) regrip farther from the tip, for the long first push into M07-throat (the string is straight
        #     here and rests in the opening, so letting go is safe)
        self.release("release to regrip")
        self.line(S.pad() + [0, 0, 0.03], OPEN, "lift", APPROACH_SPEED)
        g = self.grasp_string_near(S.point_at_distance_from_tip(M07_GRIP), "regrip farther from the tip")
        # (c) pull more, diagonally up and away (out of the opening)
        up = math.radians(PULL_OUT_UP_DEG)
        d = self.fwd * math.cos(up) + np.array([0, 0, math.sin(up)])
        a1 = self.grip_point_arc()
        self.line(S.pad() + d * PULL_OUT_UP, CLOSED_PLAN, "pull string out of M08-throat (up)", PULL_SPEED)
        r.update({"grip_point_from_tip_mm": round(a0 * 1000, 1),
                  "pulled_mm": round(float(np.linalg.norm(S.tip() - tip0)) * 1000, 1),
                  "slip_in_grip_mm": round((slip_a + abs(self.grip_point_arc() - a1)) * 1000, 3),
                  "string_slid_into_M08_head_mm": round((self.material_at("M08-head") - m08_0) * 1000, 1),
                  "string_out_of_M08_throat_mm": round(S.arc_from_tip(self.throat["entry"])[0] * 1000, 1),
                  "max_bend_deg": S.max_bend_deg()})
        r["regrip_point_from_tip_mm"] = round(a1 * 1000, 1)
        r["regrip_force_N"] = g["finger_force_N"]
        return r

    def s9(self):
        """Carry the tip around (hand turns 180 deg) to just outside M07-throat, pointing into it."""
        S = self.S
        h7 = self.h["M07-throat"]
        fwd7 = h7["dir"]
        lead = self.grip_point_arc()
        pre = h7["entry"] - fwd7 * (lead + PRE_GAP)
        above = pre + np.array([0, 0, 0.05])
        S.mark("carry the tip around the frame")
        # The hand turns 180 deg: no continuous straight-line path exists within the wrist joint limits,
        # so this is a collision-checked joint-space move (the arm re-configures on the way).
        self.use("M07-throat", "M07-head")
        self.goto(above, CLOSED_PLAN, "carry the tip around (hand turns 180 deg)")
        self.line(pre, CLOSED_PLAN, "lower the tip in front of M07-throat", APPROACH_SPEED)
        S.wait(0.5, "hold in front of M07-throat")
        corrections = []
        for _ in range(2):        # aim: move the hand so the measured tip lies on the hole axis
            off = S.tip() - h7["entry"]
            off -= fwd7 * (off @ fwd7)
            corrections.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < 0.0003:
                break
            self.line(S.pad() - off, CLOSED_PLAN, "aim the tip at the hole", APPROACH_SPEED)
            S.wait(0.3, "hold in front of M07-throat")
        tip = S.tip()
        axis_off = tip - h7["entry"]
        axis_off -= fwd7 * (axis_off @ fwd7)
        return {"grip_point_from_tip_mm": round(lead * 1000, 1), "aim_offsets_before_correction_mm": corrections,
                "tip_in_front_of_hole_mm": round(float((h7["entry"] - tip) @ fwd7) * 1000, 1),
                "tip_off_hole_axis_mm": round(float(np.linalg.norm(axis_off)) * 1000, 2),
                "tip_direction_vs_hole_deg": round(math.degrees(math.acos(np.clip(S.tip_dir() @ fwd7, -1, 1))), 1),
                "loop": self.loop_info(), "max_bend_deg": S.max_bend_deg(),
                "string_inside_frame_samples": self.inside_frame_samples()}

    def s10(self):
        S = self.S
        self.use_clamp = True
        pad_limit = self.head["entry"] - self.fwd * WALL_CLEAR
        pad_limit[2] = S.pad()[2]
        target = self.head["length"] + INSIDE_EXPOSED
        strokes = self.push_until(pad_limit, lambda: self.tip_progress() >= target - 0.001,
                                  "insert into M07-throat", m1.SLIDE_BACK)
        return {"strokes": strokes, "tip_inside_racket_mm": round((self.tip_progress() - self.head["length"]) * 1000, 1),
                "loop": self.loop_info()}

    def s11(self):
        self.release("release")
        self.line(self.S.pad() + [0, 0, 0.05], OPEN, "lift", APPROACH_SPEED)
        p0 = self.tip_progress()
        self.S.wait(STAY_WAIT, "string left alone")
        return {"tip_moved_back_while_released_mm": round((p0 - self.tip_progress()) * 1000, 2),
                "clamp_squeeze_N": self.S.clamp_string_force(),
                "tip_inside_racket_mm": round((self.tip_progress() - self.head["length"]) * 1000, 1),
                "string_in_M07_throat_max_offset_mm": self.through("M07-throat"), "loop": self.loop_info()}

    def s12(self):
        c, d = clamp_center()
        r = self.grasp_string_near(c + d * (CLAMP_JAW[1] + 0.0055), "regrasp inside, beyond the clamp")
        r["tip_ahead_of_fingers_mm"] = round(self.grip_point_arc() * 1000, 1)
        return r

    def s13(self):
        S = self.S
        r = self.partial = {"grip_force_N": self.grip, "pull_speed_mm_s": round(self.pull_speed * 1000, 1)}
        if abs(getattr(S, "grip_force", 30.0) - self.grip) > 1e-6:
            S.set_grip_force(self.grip, f"grip force {getattr(S, 'grip_force', 30.0):.0f} -> {self.grip:.0f} N")
        S.start_grip_track(self.fwd)
        try:
            r.update(self.pull_across("pull across M07"))
        finally:
            r["grip_during_pull"] = S.stop_grip_track()
        r["loop"] = self.loop_info()
        r["string_inside_frame_samples"] = self.inside_frame_samples()
        return r

    def s14_short_strokes(self):
        """(Version 1, kept for comparison: aimed push + 5 short strokes.) Push the tip out through M07-head. First aim: the 12 mm stub ahead of the fingers hangs a few
        mm below the hole axis after the long pull, and pushed like that it hits the inner wall below
        the hole and buckles. Move the hand so the measured tip lies on the hole axis (the same
        correction as step 9). Then short push strokes (see below)."""
        S, h = self.S, self.throat
        u = h["dir"]
        corrections = []
        for _ in range(3):
            target = h["exit"] - u * 0.003                 # the axis point 3 mm in front of the hole
            off = S.tip() - target
            off -= u * (off @ u)
            corrections.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < 0.0003:
                break
            self.line(S.pad() - off, CLOSED_PLAN, f"aim the tip at {self.second}", APPROACH_SPEED)
            S.wait(0.3, f"hold in front of {self.second}")
        r = self.partial
        r.update({"aim_offsets_before_correction_mm": corrections,
             "tip_direction_vs_hole_deg": round(math.degrees(math.acos(np.clip(-(S.tip_dir() @ u), -1, 1))), 1),
             "tip_off_hole_axis_after_aim_mm": round(float(np.linalg.norm(
                 (S.tip() - h["exit"]) - u * ((S.tip() - h["exit"]) @ u))) * 1000, 2)})
        done = lambda: self.tip_past_throat_outside() >= OUTSIDE_TARGET  # noqa: E731
        label = f"insert into {self.second}"
        # push 1 (aimed): the tip goes into the hole
        r["push_1"] = self._one_push(f"{label}: push 1")
        # Then short strokes. Each regrasp is done as in steps 4 and 12 (lift, come down over the
        # measured string, close) only M07H_STROKE behind the end of the push, so that little free string
        # is left between the fingers and the hole: a 1.25 mm string pushed with ~30 mm free buckles.
        # (Sliding open fingers back along the string does not work here: the released ~30 cm span
        # between the clamp and the hole sags, and the fingers catch and drag it.)
        r["strokes"] = []
        for k in range(M07H_MAX_STROKES):
            if done():
                break
            self.release(f"{label}: release")
            tip_before = S.tip()
            self.line(S.pad() + [0, 0, 0.03], OPEN, f"{label}: lift", APPROACH_SPEED)
            want = self.throat["exit"] - self.fwd * (WALL_CLEAR + M07H_STROKE)
            g = self.grasp_string_near(want, f"{label}: regrasp")
            st = {"string_moved_while_not_held_mm": round(float((S.tip() - tip_before) @ self.fwd) * 1000, 2),
                  "grip_point_from_tip_mm": round(self.grip_point_arc() * 1000, 1), "finger_force_N": g["finger_force_N"]}
            st.update(self._one_push(f"{label}: push {k + 2}"))
            r["strokes"].append(st)
            if st["tip_moved_mm"] < 0.6 * st["pad_moved_mm"]:
                raise Failure(f"{label}: push {k + 2}: the string buckles (pad {st['pad_moved_mm']} mm, tip {st['tip_moved_mm']} mm)")
            if S.max_pen["value"] < -0.000625:
                raise Failure(f"{label}: push {k + 2}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm (more than the string radius)")
        r["tip_out_of_second_hole_mm"] = round(self.tip_past_throat_outside() * 1000, 1)
        if not done():
            raise Failure(f"{label}: target not reached after {M07H_MAX_STROKES + 1} pushes")
        return r

    def _pad_limit(self):
        p = self.throat["exit"] - self.fwd * WALL_CLEAR
        p[2] = self.S.pad()[2]
        return p

    def _one_push(self, label):
        S = self.S
        arc0, tip0, pad0 = self.grip_point_arc(), S.tip(), S.pad()
        S.mark(label)
        self.line(self._pad_limit(), CLOSED_PLAN, label, PUSH_SPEED)
        return {"pad_moved_mm": round(float((S.pad() - pad0) @ self.fwd) * 1000, 2),
                "tip_moved_mm": round(float((S.tip() - tip0) @ self.fwd) * 1000, 2),
                "slip_in_grip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                "tip_out_of_hole_mm": round(self.tip_past_throat_outside() * 1000, 1),
                "string_in_hole_max_offset_mm": self.through(self.second), "max_bend_deg": S.max_bend_deg()}

    # ---- version 2 of the end of milestone 2 -------------------------------------------------------
    def s14(self):
        """Push the tip out through M07-head with as few regrasps as possible:
          1. aim: move the hand so the measured tip is on the hole axis (the stub hangs ~4 mm low);
          2. push 1, slowly: the 12 mm stub goes ~7 mm into the hole (the hole now guides the tip);
          3. ONE regrasp, as far behind the tip as the remaining distance needs (at most M07H_MAX_FREE);
          4. lift the gripped string onto the hole axis, so the string between fingers and hole is
             straight (version 1 pushed a sagging, S-bent string, which buckled);
          5. push slowly in 5 mm increments, checking after each that the tip moves with the hand
             (buckling check); stop at once if it does not, or if the string presses into the frame."""
        S, h = self.S, self.throat
        u = h["dir"]
        r = self.partial
        label = f"insert into {self.second}"
        r["aim_offsets_before_correction_mm"] = self._aim_tip(h)
        r["tip_direction_vs_hole_deg"] = round(math.degrees(math.acos(np.clip(-(S.tip_dir() @ u), -1, 1))), 1)
        done = lambda: self.tip_past_throat_outside() >= OUTSIDE_TARGET  # noqa: E731
        r["pushes"] = [self._careful_push(f"{label}: push 1")]
        r["regrasps"] = []
        max_free = M07H_MAX_FREE
        while not done():
            if len(r["regrasps"]) >= 4:
                raise Failure(f"{label}: target not reached after {len(r['pushes'])} pushes")
            self.release(f"{label}: release")
            tip_before = S.tip()
            self.line(S.pad() + [0, 0, 0.03], OPEN, f"{label}: lift", APPROACH_SPEED)
            # the hand stops WALL_CLEAR before the inner wall: grip as far back as the rest of the push needs
            need = OUTSIDE_TARGET + 0.004 - self.tip_past_throat_outside()   # + slip and sag margin
            back = min(need, max_free)
            g = self.grasp_string_near(h["exit"] - self.fwd * (WALL_CLEAR + back), f"{label}: regrasp")
            rg = {"string_moved_while_not_held_mm": round(float((S.tip() - tip_before) @ self.fwd) * 1000, 2),
                  "push_still_needed_mm": round(need * 1000, 1),
                  "grip_point_from_tip_mm": round(self.grip_point_arc() * 1000, 1), "finger_force_N": g["finger_force_N"]}
            # put the gripped string on the hole axis (straight string between the fingers and the hole)
            p = S.pad()
            on_axis = h["exit"] + u * float((p - h["exit"]) @ u)
            rg["grip_off_hole_axis_before_mm"] = round(float(np.linalg.norm(p - on_axis)) * 1000, 2)
            self.line(on_axis, CLOSED_PLAN, f"{label}: lift the string onto the hole axis", APPROACH_SPEED / 2)
            r["regrasps"].append(rg)
            push = self._careful_push(f"{label}: push {len(r['pushes']) + 1}")
            r["pushes"].append(push)
            if push["buckling_stopped"]:
                max_free = max(0.010, max_free / 2)          # shorter free string next time
        r["tip_out_of_second_hole_mm"] = round(self.tip_past_throat_outside() * 1000, 1)
        r["number_of_pushes"], r["number_of_regrasps"] = len(r["pushes"]), len(r["regrasps"])
        return r

    def _aim_tip(self, h):
        S, u = self.S, h["dir"]
        corrections = []
        for _ in range(3):
            off = S.tip() - (h["exit"] - u * 0.003)
            off -= u * (off @ u)
            corrections.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < 0.0003:
                break
            self.line(S.pad() - off, CLOSED_PLAN, f"aim the tip at {self.second}", APPROACH_SPEED)
            S.wait(0.3, f"hold in front of {self.second}")
        return corrections

    def _careful_push(self, label):
        """Push toward the wall limit in 5 mm increments at INSERT_SPEED; stop if the tip lags the hand
        (the string starts to buckle) or the string presses into the frame."""
        S = self.S
        arc0, tip0, pad0 = self.grip_point_arc(), S.tip(), S.pad()
        S.mark(label)
        limit = self._pad_limit()
        out = {"buckling_stopped": False}
        while True:
            left = float((limit - S.pad()) @ self.fwd)
            if left <= 0.0005 or self.tip_past_throat_outside() >= OUTSIDE_TARGET:
                break
            a_tip, a_pad = S.tip(), S.pad()
            self.line(S.pad() + self.fwd * min(0.005, left), CLOSED_PLAN, label, INSERT_SPEED)
            dp = float((S.pad() - a_pad) @ self.fwd)
            dt = float((S.tip() - a_tip) @ self.fwd)
            if dp > 0.001 and dt < 0.6 * dp:
                out["buckling_stopped"] = True
                out["buckling_increment_mm"] = {"hand": round(dp * 1000, 2), "tip": round(dt * 1000, 2)}
                break
            if S.max_pen["value"] < -0.000625:
                raise Failure(f"{label}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm (more than the string radius)")
        out.update({"pad_moved_mm": round(float((S.pad() - pad0) @ self.fwd) * 1000, 2),
                    "tip_moved_mm": round(float((S.tip() - tip0) @ self.fwd) * 1000, 2),
                    "slip_in_grip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                    "tip_out_of_hole_mm": round(self.tip_past_throat_outside() * 1000, 1),
                    "string_in_hole_max_offset_mm": self.through(self.second), "max_bend_deg": S.max_bend_deg()})
        return out

    def s15(self):
        """Take the slack out of the loop outside the throat bridge. In real stringing M08 is already
        tensioned and clamped here; in this simulation its far end is free (feeder), so pulling M07 draws
        new string through M08 instead of shrinking the loop. So: the clamp holds M07 (closed), the robot
        grips M08 inside the racket near the throat and slowly draws it back toward M08-head. The loop
        string slides back through M08-throat; the excess leaves through M08-head into the feeder.
        Stop when the pull force reaches SNUG_FORCE (the loop is then as tight as that force can bend
        the string) or the loop stops getting shorter."""
        S = self.S
        r = self.partial
        self.release("release the M07 string (the clamp holds M07)")
        self.line(S.pad() + [0, 0, 0.05], OPEN, "lift", APPROACH_SPEED)
        r["loop_before"] = self.loop_info()
        r["tip_out_of_M07_head_after_release_mm"] = round(self.tip_past_throat_outside() * 1000, 1)
        self.keep_clamp = True
        self.use("M08-head", "M08-throat")
        back = -self.fwd                                    # from M08-throat toward M08-head
        self.rot = pinch_rot(back)
        # Grip on the flat part of the pad, 1.5 mm below the groove: in the contact model the square-edged
        # groove (0.8 mm wide) wedges the 10 mm pieces of the M08 side, with huge cancelling contact
        # forces (first try: 93 % of the pull). A real V-groove would not; the flat face grips as well.
        label = "grasp M08 inside, near the throat"
        s_g, _ = S.arc_from_tip(self.throat["exit"] + back * (WALL_CLEAR + SNUG_GRIP_FROM_WALL))
        gpt = S.point_at_distance_from_tip(s_g) + [0, 0, FLAT_GRIP_OFFSET]
        self.goto(gpt + [0, 0, 0.06], OPEN, label + ": move above the string")
        self.line(gpt, OPEN, label + ": fingers down beside the string", APPROACH_SPEED)
        g = self.grasp(label + ": close")
        r["grip_force_N"] = g["finger_force_N"]
        # the untensioned M08 string wanders a few mm off its line inside the racket: bring the gripped
        # string onto the M08 hole axis first, so it is drawn straight through M08-throat (pulled at an
        # angle it presses into the hole's inner edge)
        h8, p = self.throat, S.pad()
        on_axis = h8["exit"] + back * float((p - h8["exit"]) @ back) + [0, 0, FLAT_GRIP_OFFSET]
        r["grip_off_M08_axis_before_mm"] = round(float(np.linalg.norm(p - on_axis)) * 1000, 2)
        self.line(on_axis, CLOSED_PLAN, "bring the M08 string onto its hole axis", APPROACH_SPEED / 2)
        m8, pad0, arc0 = self.material_at("M08-throat"), S.pad(), self.grip_point_arc()
        S.start_grip_track(back)
        rows = []
        try:
            while True:
                li = self.loop_info()
                f = float(S.grip_detail()["pull"] @ back)
                rows.append({"pulled_mm": round(float((S.pad() - pad0) @ back) * 1000, 1), "pull_force_N": round(f, 2),
                             "loop_length_mm": li["loop_length_mm"], "loop_reaches_out_mm": li.get("loop_reaches_out_mm")})
                if f >= SNUG_FORCE:
                    r["stopped_because"] = f"pull force reached {SNUG_FORCE} N"
                    break
                if len(rows) > 4 and rows[-5]["loop_length_mm"] - li["loop_length_mm"] < 0.5:
                    r["stopped_because"] = "the loop stopped getting shorter"
                    break
                room = float((self.head["exit"] - S.pad()) @ back) - WALL_CLEAR - 0.02
                if room < 0.003:
                    raise Failure("snug the loop: the hand reached the far end of M08 before the loop was snug")
                stepl = 0.010 if li["loop_length_mm"] > SNUG_FINE_BELOW else 0.002
                self.line(S.pad() + back * min(stepl, room), CLOSED_PLAN, "draw M08 back: loop slack out", SNUG_SPEED)
                if min(S.finger_string_contacts().values()) < m1.MIN_GRIP_N:
                    raise Failure("snug the loop: lost the grip")
                if S.max_pen["value"] < -0.000625:
                    raise Failure(f"snug the loop: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
        finally:
            r["pull_log"] = rows[::max(1, len(rows) // 25)] + rows[-3:]
            r["grip_during_pull"] = S.stop_grip_track()
        r["string_drawn_back_through_M08_throat_mm"] = round((self.material_at("M08-throat") - m8) * 1000, 1)
        r["slip_in_grip_mm"] = round(abs(self.grip_point_arc() - arc0) * 1000, 2)
        r["loop_snug_held"] = self.loop_info()
        S.wait(1.0, "hold the snug loop")
        m8h, loop_h = self.material_at("M08-throat"), self.loop_info()
        # Controlled release: lower the grip force slowly (force-controlled gripper), so the loop relaxes
        # gently instead of springing back in 0.1 s (opening the fingers at once made the string snap back
        # and cut through the wall between the M08 and M09 throat holes in the contact model)
        S.set_grip_force(RELAX_FORCE, "relax the grip slowly", ramp=RELAX_TIME)
        S.wait(0.5, "relax the grip slowly")
        r["after_slow_relax"] = {"loop": self.loop_info(),
                                 "string_moved_toward_M08_head_mm": round((self.material_at("M08-throat") - m8h) * 1000, 1)}
        self.release("release M08")
        S.set_grip_force(self.grip, "fingers open", ramp=0.1)
        self.line(S.pad() + [0, 0, 0.05], OPEN, "lift away", APPROACH_SPEED)
        S.wait(2.0, "string left alone")
        after = self.loop_info()
        r["after_release"] = {"loop": after, "loop_grew_back_mm": round(after["loop_length_mm"] - loop_h["loop_length_mm"], 1),
                              # > 0: the string moved on toward M08-head (loop tighter); < 0: slipped back (looser)
                              "string_moved_toward_M08_head_after_release_mm": round((self.material_at("M08-throat") - m8h) * 1000, 1)}
        self.keep_clamp = False
        self.use("M07-throat", "M07-head")
        return r

    def s16(self):
        self.release("final release")
        self.line(self.S.pad() + [0, 0, 0.08], OPEN, "lift away", APPROACH_SPEED)
        self.S.wait(2.0, "string left alone")
        return {"tip_out_of_M07_head_mm": round(self.tip_past_throat_outside() * 1000, 1),
                "max_offset_from_hole_axis_mm": {n: self.through(n) for n in self.h},
                "hole_positions_along_string_from_tail_mm": self.hole_order(),
                "loop": self.loop_info(), "string_inside_frame_samples": self.inside_frame_samples(),
                "max_bend_deg": self.S.max_bend_deg(), "clamp_closed": self.S.clamp_closed,
                "clamp_squeeze_N": self.S.clamp_string_force()}

    STEPS = [("1", "grasp the string outside the racket, 15 mm from the tip", "s1"),
             ("2", "insert the tip through hole M08-head", "s2"),
             ("3", "release the string", "s3"),
             ("4", "regrasp the exposed tip inside the racket", "s4"),
             ("5", "pull the string across the racket (M08)", "s5"),
             ("6", "insert the tip through hole M08-throat", "s6"),
             ("7", "release and check M08", "s7"),
             ("8", "pull more string out of M08-throat (slack for the loop)", "s8"),
             ("9", "carry the tip around the frame to M07-throat", "s9"),
             ("10", "insert the tip through hole M07-throat", "s10"),
             ("11", "release the string (does it stay?)", "s11"),
             ("12", "regrasp the tip inside the racket (beyond the clamp)", "s12"),
             ("13", "pull the string across the racket (M07)", "s13"),
             ("14", "insert the tip through hole M07-head", "s14"),
             ("15", "take the slack out of the loop around the frame", "s15"),
             ("16", "release and check both mains", "s16")]

    def start_pose(self):
        S, P = self.S, self.P
        g0 = S.point_at_distance_from_tip(FIRST_GRIP_FROM_TIP)
        for seed in P.arm.seeds:
            q, pe, ae = P.arm.solve(seed, g0 + [0, 0, 0.15], self.rot, iters=400)
            if P.arm.good(pe, ae) and P.collision(q, OPEN) is None:
                S.set_start(q)
                break
        S.fingers(OPEN, "open the gripper", 0.5)
        S.wait(1.0, "settle")

    def step(self, number, name, fn):
        """Milestone-1 step bookkeeping; a failed step also keeps what it measured before failing."""
        self.partial = {}
        ok = super().step(number, name, fn)
        if not ok:
            for k, v in self.partial.items():
                self.log[-1].setdefault(k, v)
            if self.S.grip_track is not None:
                self.log[-1]["grip_during_pull"] = self.S.stop_grip_track()
        return ok

    def run(self, start=1, stop=15):
        if start == 1:
            self.start_pose()
        else:
            extra = self.S.load(self.load_dir / f"after_step{start - 1}.pkl")
            g = getattr(self.S, "grip_force", 30.0)
            self.S.model.actuator_forcerange[self.S.act[7]] = [-2 * g, 2 * g]
            self.log, self.grasp_count, self.notes = extra["log"], extra["grasp_count"], extra["notes"]
            if start >= 10:
                self.use("M07-throat", "M07-head")
                self.use_clamp = True
            print(f"continuing from the saved state after step {start - 1} (t = {self.S.data.time:.1f} s)", flush=True)
        for number, name, fn in self.STEPS:
            if not start <= int(number) <= stop:
                continue
            ok = self.step(number, name, getattr(self, fn))
            self.log[-1]["max_string_frame_overlap_mm_so_far"] = round(-self.S.max_pen["value"] * 1000, 3)
            print(f"        {json.dumps({k: v for k, v in self.log[-1].items() if k not in ('strokes', 'chunks')}, default=float)[:600]}", flush=True)
            if not ok:
                break
            self.save_dir.mkdir(parents=True, exist_ok=True)
            self.S.save(self.save_dir / f"after_step{number}.pkl",
                        extra={"log": self.log, "grasp_count": self.grasp_count, "notes": self.notes})
        return self.finish()

    def finish(self):
        S = self.S
        done = [e for e in self.log if e["ok"]]
        final = self.log[-1]
        holes_ok = final.get("hole_positions_along_string_from_tail_mm")
        order_ok = bool(holes_ok) and all(v is not None for v in holes_ok.values()) and \
            holes_ok["M08-head"] < holes_ok["M08-throat"] < holes_ok["M07-throat"] < holes_ok["M07-head"]
        n = len(self.STEPS)
        summary = {"milestone_complete": bool(len(done) == n and order_ok and not S.robot_hits and not S.unstable),
                   "steps_ok": len(done), "steps_total": n,
                   "string_runs_through_the_four_holes_in_order": order_ok,
                   "robot_contacts_with_racket_feeder_or_table": S.robot_hits,
                   "deepest_string_frame_overlap": {**S.max_pen, "value_mm": round(-S.max_pen["value"] * 1000, 3)},
                   "number_of_grasps": self.grasp_count,
                   "simulated_seconds": round(S.data.time, 1),
                   "string": {"pieces": S.n, "length_m": S.length,
                              "piece_lengths_mm": sorted({round(float(x) * 1000, 1) for x in S.segs})}}
        out = {"summary": summary, "steps": self.log, "events": S.events}
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"two_mains_log{self.tag}.json").write_text(json.dumps(out, indent=1, default=float))
        np.savez_compressed(RESULTS / f"two_mains_recording{self.tag}.npz", qpos=np.array(S.frames, np.float32),
                            t=np.array(S.frame_times), marks_t=np.array([m[0] for m in S.phase_marks]),
                            marks_text=np.array([m[1] for m in S.phase_marks]))
        return summary


def _slerp(q0, q1, u):
    c = float(np.clip(q0 @ q1, -1, 1))
    if c > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(c)
    return (math.sin((1 - u) * th) * q0 + math.sin(u * th) * q1) / math.sin(th)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--to", dest="stop", type=int, default=15)
    ap.add_argument("--grip", type=float, default=30.0, help="grip force per finger from step 13 on (N)")
    ap.add_argument("--pull-speed", type=float, default=PULL_SPEED * 1000, help="step 13 pull speed (mm/s)")
    ap.add_argument("--load-dir", default=str(CKPT))
    ap.add_argument("--save-dir", default=str(CKPT))
    ap.add_argument("--tag", default="", help="suffix for the log and recording file names")
    a = ap.parse_args()
    t0 = time.time()
    run = Run(a.grip, a.load_dir, a.save_dir, a.tag)
    run.pull_speed = a.pull_speed / 1000
    summary = run.run(a.start, a.stop)
    print(json.dumps(summary, indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s")
