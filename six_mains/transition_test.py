r"""
transition_test.py - from the pull-through A2 (pull_through_test.py, hanging-string start, two-rail TF7000) to the
M08 -> M07 transition with the two-clamp strategy (2026-11-12).

Compatibility of the old steps with the pull-through A2 (checked before running):
  The pull-through replaces the old A3 (release) and A4 (regrasp inside at M08-head + 4 mm). But after it the fingers
  hold end A only 9.2 mm behind the tip; the validated A4 held it 38.3 mm behind the tip. A5 keeps that distance,
  and A6 (insert into M08-throat) can push the tip at most (distance - 1 mm) - so with 9.2 mm the tip would only get
  ~4 mm into the 12.1 mm throat hole per stroke and A6 would need 2-3 release / slide-back / regrasp strokes. With
  >= 32 mm it is one push (tip >= 15 mm out of M08-throat) and A8 then takes the tip OUTSIDE the throat and pulls
  - i.e. the throat is already done the pull-through way.
  A4P: keep pulling with the A2 grip PULL_MORE (same monitor: pull force, slip, lost grip), release, lift, then the
       validated A4 grasp (M08-head inner end + 4 mm, string straight inside the racket, far from the head posts)
       -> ~40 mm behind the tip, as in the validated A5/A6.
  A5, A7, A8, A11, L: unchanged (old A5, A7, A8; A11 tip holder closes; tip_holder_test4 step L with aligned pull and
       the 4 N / 1 mm / 1.5 mm monitor; no guide - removed with the tray). A8 grasps with the level pinch again.
  A6 (first try failed: the free end sat 9.9 deg up in the level hand - the hanging string tilts it when the robot
       lets go next to M08-head - and the tip hit the frame 7.3 mm above M08-throat): AIMED push. The free end's
       actual position and direction in the hand are measured (pad -> tip chord), the hand turns in <= 2 deg steps
       until the free end lies on the hole axis with the tip PRE_GAP before the hole, small corrections of the
       remaining offset, then the validated push along the main.
  A9, A10: the validated tilted carry / two-phase push, but the tilt is applied to the measured free end instead of
       the hand (string_rot) - the same reusable alignment (grip_chord / string_rot / aim_string).
Checkpoints after every successful step: checkpoints/transition/after_<step>.pkl. Stops at the first failure.

Unchanged: string physics, V-groove fingertips, 0.5 ms, all collision / penetration / grip-force limits.

    .venv\Scripts\python.exe six_mains\transition_test.py                  (A4P .. L from pull_through/after_A2)
"""
import argparse
import json
import math
import time

import mujoco
import numpy as np

import pull_through_test as PT
import tip_holder_test2 as T2
import tip_holder_test4 as T4
import two_mains_run as tm
import six_run as SR
from hang_start_test import TM, T, CKPT, THT
from main_string_run import APPROACH_SPEED, CLOSED_PLAN, WALL_CLEAR, OPEN, STRING_R
import main_string_run as m1
import tf7000

OUT = CKPT / "transition"
TAG = "_transition"
PULL_MORE = 0.010
LIFT = 0.030
WATCH_S = 0.5
AIM_STEP_DEG = 2.0
AIM_TRIES = 3
AIM_TOL = 0.0003
PUSH_MARGIN = 0.003
# A8 / A9 (first A9 failed: the old carry first shortened the M08-M07 loop by ~13 mm, then lengthened it by ~80 mm;
# with the string hanging it no longer slid back through M08 and pressed into M08-throat's edge)
A8_PULL_UP_LONG = 0.210         # validated 0.125: string out of M08-throat ~196 -> ~280 mm (what the old carry ended with)
A8_PAD_BEFORE_DIAG = 0.035      # measured (A8, hanging run): pad 35 mm out of M08-throat before the diagonal pull
UP_ELEV_DEG = 60.0              # carry: swing the straight string up around M08-throat's outer end ...
UP_SLACK = 0.010                # ... at a radius this much shorter than the loop (nothing is pulled out) ...
AROUND_OUT, AROUND_UP = 0.060, 0.150      # ... then over the throat, hand half turned, then above M07-throat
CARRY_STEP, CARRY_TURN_DEG = 0.015, 3.0   # segments of at most 15 mm / 3 deg, monitored after each
CARRY_PULL_STOP_N = 4.0
# A9 aim, second version (first: corrections 5.7 -> 7.3 -> 12.4 mm while the long loop next to the hand swung)
STILL_DT, STILL_TOL, STILL_MAX_S = 0.5, 0.0002, 8.0   # still = tip moves < 0.2 mm in 0.5 s; give up after 8 s
AIM_TRIES_SETTLED = 6
AIM_MAX_CORR = 0.002            # one correction moves the hand at most 2 mm
AIM_ACCEPT = 0.0005             # A9 passes only with the tip within 0.5 mm of M07-throat's axis
CARRY_ENDING = "C"              # "old": over the throat (failed: loop flat and sideways); "C": down outside first
C_TURN_OUT, C_TURN_UP, C_LOW_UP = 0.110, 0.150, 0.025
AIM_ROUNDS = 6                  # A9 aim, third version: angle + position, re-measured every round ...
AIM_CONVERGE = 0.8              # ... and stopped when the offset has not dropped below 80 % of the best for 2 rounds
CARRY_TURN_SIDE = -1            # +1: the hand turns through 'string pointing to +x', as in the validated A9; -1: the other way
A10_END_CLEAR = 0.0066          # A10 (2026-11-13): the string-aware hand is pitched ~15 deg nose-down, so its last
                                # push stops 6.6 mm from the frame, not 4 (planner: the lower finger hits the frame
                                # below ~6.0 mm). A target, not a safety limit.
A11_SAMPLE_S = 0.01             # A11 monitor: sample every 10 ms (measurement only)
A11_LOOP_FORCE_N = 0.5          # A11 fails if clamp A presses on the loop harder than this (it must catch only end A)
END_PIECES = 40                 # clamp check: the last 40 pieces (~100 mm) are end A; the rest is the loop
REGRASP_PAD_BEYOND, REGRASP_PAD_HALF = 0.0055, 0.0025   # later regrasp beyond clamp A (six_run_fine A12)
TILTED_ROT = T2.tilted_rot             # the validated pinch pose (hand x along the wanted direction)


class TransitionRun(PT.PullThroughRun):
    STEPS = [s for s in PT.PullThroughRun.STEPS if s[0] not in ("A3", "A4")]
    STEPS.insert([s[0] for s in STEPS].index("A5"),
                 ("A4P", "end A: pull 10 mm more, release, regrasp inside 4 mm past M08-head (as the validated A4)", "a4p"))

    def a4p(self):
        S, h = self.S, self.head
        u = h["dir"]
        r = self.partial
        arc0, pad0, ent0 = self.grip_point_arc(), S.pad(), self._at_entry()
        rows = r["pull_more"] = []
        S.mark("A4P: pull more string through M08-head")
        while float((S.pad() - pad0) @ u) < PULL_MORE - 0.0002:
            self.line(S.pad() + u * PT.PULL_INC, CLOSED_PLAN, "A4P: pull more string through", m1.PULL_SPEED)
            f = S.finger_string_contacts()
            force = float(S.grip_detail()["pull"] @ u)
            row = {"hand_mm": round(float((S.pad() - pad0) @ u) * 1000, 2), "drawn_through_mm": round((self._at_entry() - ent0) * 1000, 2),
                   "pull_force_N": round(force, 3), "slip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3)}
            rows.append(row)
            if min(f.values()) < m1.MIN_GRIP_N:
                raise THT.Failure(f"A4P: lost the grip while pulling ({f})")
            if force > PT.PULL_STOP_N:
                raise THT.Failure(f"A4P: pull force {force:.2f} N")
            if abs(self.grip_point_arc() - arc0) > PT.GRIP_SLIP_STOP:
                raise THT.Failure("A4P: the string slides in the fingers")
        out0 = self._past_exit()
        self.release("A4P: release inside")
        self.line(S.pad() + [0, 0, LIFT], OPEN, "A4P: lift", APPROACH_SPEED)
        S.wait(WATCH_S, "A4P: string left alone")
        r["release"] = {"tip_past_exit_mm": round(out0 * 1000, 2), "tip_moved_back_mm": round((out0 - self._past_exit()) * 1000, 2)}
        g = self.grasp_string_near(h["exit"] + self.fwd * WALL_CLEAR, "A4P: regrasp inside")
        r.update({"regrasp": g, "tip_ahead_of_fingers_mm": round(self.grip_point_arc() * 1000, 1),
                  "tip_past_exit_mm": round(self._past_exit() * 1000, 1)})
        if self.grip_point_arc() < 0.032:
            raise THT.Failure(f"A4P: only {self.grip_point_arc() * 1000:.1f} mm behind the tip (A6 needs >= 32 mm for one push)")
        return r

    # ---- reusable alignment: aim the STRING (not the hand) at a hole -------------------------------------------
    # With the string hanging outside, the end held by the fingers can sit tilted in the grip (A6, first try: the free
    # end pointed 9.9 deg up while the hand was level). These methods measure how the free end really sits in the
    # hand and turn the hand so that the free end - not the hand - has the wanted direction.
    def grip_chord(self):
        """Pad -> tip, in the hand frame (measured in MuJoCo). The free end is straight (bow < 0.1 mm in A2/A6)."""
        S = self.S
        R = S.data.site_xmat[S.arm.site].reshape(3, 3)
        return R.T @ (S.tip() - S.pad())

    @staticmethod
    def chord_angles(c):
        """Free end vs the hand's x axis: (up, sideways) in degrees; hand z points down for a level pinch."""
        d = c / np.linalg.norm(c)
        return round(math.degrees(math.atan2(-d[2], d[0])), 2), round(math.degrees(math.atan2(d[1], d[0])), 2)

    def string_rot(self, forward, tilt_deg, c):
        """Hand orientation that makes the measured free end (hand-frame chord c) point along forward, tilt_deg below
        horizontal: tilted_rot (the validated pinch pose) turned by the smallest rotation that takes c onto x."""
        R0, x = TILTED_ROT(forward, tilt_deg)
        d = c / np.linalg.norm(c)
        ax = np.cross(d, [1.0, 0, 0])
        s, co = np.linalg.norm(ax), float(d[0])
        Q = np.eye(3)
        if s > 1e-9:
            k = ax / s
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            Q = np.eye(3) + s * K + (1 - co) * K @ K
        return R0 @ Q, x

    def aim_string(self, u, tip_goal, label, tilt_deg=0.0, c=None, settle=False):
        """Turn the hand (in steps of at most AIM_STEP_DEG, tip moving straight to tip_goal) so that the free end lies
        along u (tilted tilt_deg down) with its tip at tip_goal; then up to AIM_TRIES small corrections of the
        remaining offset from the line through tip_goal along u. Planner (IK + collisions) checks every move.
        settle=True (A9, long loop next to the hand): every measurement waits until the string end is still
        (wait_still), up to AIM_TRIES_SETTLED corrections of at most AIM_MAX_CORR each, made slowly."""
        S = self.S
        c = self.grip_chord() if c is None else c
        R0 = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
        R1, x = self.string_rot(u, tilt_deg, c)
        ang = math.degrees(math.acos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))
        n = max(1, int(math.ceil(ang / AIM_STEP_DEG)))
        q0, q1 = _quat(R0), _quat(R1)
        t0 = S.tip().copy()
        for k in range(1, n + 1):
            Rk = _mat(_slerp(q0, q1, k / n))
            self.rot = Rk
            self.line(t0 + (tip_goal - t0) * k / n - Rk @ c, CLOSED_PLAN, f"{label}: aim the string end", APPROACH_SPEED / 2)
        stills = []

        def hold():
            if settle:
                stills.append(self.wait_still(label))
            else:
                S.wait(0.3, f"{label}: hold")
        hold()
        corr = []
        for _ in range(AIM_TRIES_SETTLED if settle else AIM_TRIES):
            off = S.tip() - tip_goal
            off -= x * (off @ x)
            corr.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < AIM_TOL:
                break
            if settle and np.linalg.norm(off) > AIM_MAX_CORR:
                off = off * AIM_MAX_CORR / np.linalg.norm(off)
            self.line(S.pad() - off, CLOSED_PLAN, f"{label}: aim correction", APPROACH_SPEED / (4 if settle else 2))
            hold()
        up, side = self.chord_angles(c)
        return {"waits_until_still": stills, "free_end_in_hand_up_deg": up, "free_end_in_hand_sideways_deg": side, "hand_turned_deg": round(ang, 2),
                "turn_steps": n, "aim_offsets_mm": corr, "tip_off_line_mm": corr[-1],
                "free_end_vs_wanted_direction_deg": round(math.degrees(math.acos(np.clip(
                    (S.tip() - S.pad()) @ x / np.linalg.norm(S.tip() - S.pad()), -1, 1))), 2)}

    def aim_closed_loop(self, u, axis_pt, tip_goal, label, tilt_deg):
        """Aim, third version (A9): the string turns in the pinch when the loop next to the hand pushes on it, so every
        round (1) waits until the string end is still, (2) measures again where the free end is and which way it points
        in the hand, (3) moves the hand - angle AND position - so that this measured free end lies along u (tilted
        tilt_deg down) with its tip at tip_goal (turns in <= AIM_STEP_DEG, moves in <= AIM_MAX_CORR pieces).
        Converged: tip within AIM_ACCEPT of the hole axis. Not converging: the offset has not dropped below
        AIM_CONVERGE of the best so far for 2 rounds -> stop (no more corrections)."""
        S = self.S
        rounds, best, worse = [], None, 0
        for k in range(AIM_ROUNDS):
            st = self.wait_still(label)
            c = self.grip_chord()
            off = S.tip() - axis_pt
            off -= u * (off @ u)
            R0 = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
            R1, x = self.string_rot(u, tilt_deg, c)
            ang = math.degrees(math.acos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))
            up, side = self.chord_angles(c)
            row = {"round": k + 1, "tip_off_axis_mm": round(float(np.linalg.norm(off)) * 1000, 2),
                   "tip_off_side_up_mm": [round(float(off[0]) * 1000, 2), round(float(off[2]) * 1000, 2)],
                   "free_end_in_hand_up_deg": up, "free_end_in_hand_sideways_deg": side,
                   "hand_turn_needed_deg": round(ang, 2), "still_wait_s": st["waited_s"]}
            rounds.append(row)
            print(f"      aim round {k + 1}: {json.dumps(row)}", flush=True)
            e = float(np.linalg.norm(off))
            if e <= AIM_ACCEPT:
                return {"converged": True, "rounds": rounds}
            if best is None or e < best * AIM_CONVERGE:
                best, worse = e, 0
            else:
                worse += 1
                if worse >= 2:
                    return {"converged": False, "rounds": rounds, "why": "the offset stopped getting smaller"}
            # target pose for the measured free end; go there in small turns / moves
            pad_goal = tip_goal - R1 @ c
            n = max(1, int(math.ceil(max(ang / AIM_STEP_DEG, np.linalg.norm(pad_goal - S.pad()) / AIM_MAX_CORR))))
            q0, q1, p0 = _quat(R0), _quat(R1), S.pad().copy()
            for j in range(1, n + 1):
                self.rot = _mat(_slerp(q0, q1, j / n))
                self.line(p0 + (pad_goal - p0) * j / n, CLOSED_PLAN, f"{label}: aim (angle and position)", APPROACH_SPEED / 4)
        return {"converged": False, "rounds": rounds, "why": f"not within {AIM_ACCEPT * 1000:.1f} mm after {AIM_ROUNDS} rounds"}

    def wait_still(self, label):
        """Wait (unchanged physics) until the string end moves less than STILL_TOL in STILL_DT; fail after STILL_MAX_S."""
        S = self.S
        p, t0, mv = S.tip().copy(), S.data.time, None
        while S.data.time - t0 < STILL_MAX_S - 1e-9:
            S.wait(STILL_DT, f"{label}: wait until the string end is still")
            q = S.tip().copy()
            mv, p = float(np.linalg.norm(q - p)), q
            if mv < STILL_TOL:
                return {"waited_s": round(S.data.time - t0, 2), "last_move_mm": round(mv * 1000, 3)}
        raise THT.Failure(f"{label}: the string end is not still after {STILL_MAX_S:.0f} s "
                          f"(moves {mv * 1000:.2f} mm per {STILL_DT} s)")

    def _string_aware(self, fn, key):
        """Run a validated step that aims with tilted_rot (A9, A10) with the string-aware orientation instead."""
        c = self.grip_chord()
        self.partial[key] = dict(zip(("free_end_in_hand_up_deg", "free_end_in_hand_sideways_deg"), self.chord_angles(c)))
        T2.tilted_rot = lambda f, t: self.string_rot(f, t, c)
        try:
            return fn()
        finally:
            T2.tilted_rot = TILTED_ROT

    # ---- A6: aimed push into M08-throat ------------------------------------------------------------------------
    def s6(self):
        S, th = self.S, self.throat
        u = self.fwd                                         # along the main, toward the throat
        r = self.partial
        self._level_rot = self.rot.copy()
        tip_goal = th["exit"] - u * tm.PRE_GAP               # on the hole axis, PRE_GAP before its inner end
        S.mark("insert into M08-throat: aim the string end at the hole")
        r["aim"] = self.aim_string(u, tip_goal, "insert into M08-throat")
        # push only as far as needed (tip OUTSIDE_TARGET + PUSH_MARGIN out of the hole), never closer to the frame than
        # WALL_CLEAR: with the hand turned down, the full validated stroke (to 4 mm) would bring the left fingertip to the
        # frame (planner, A6 second try); 42 mm of free end reach the target ~10 mm before that
        full = float((th["exit"] - u * WALL_CLEAR - S.pad()) @ u)
        need = tm.OUTSIDE_TARGET - self.tip_past_throat_outside() + PUSH_MARGIN
        r["push_length_mm"] = {"needed": round(need * 1000, 1), "to_frame_clearance": round(full * 1000, 1)}
        pad_limit = S.pad() + u * min(full, need)
        strokes = self.push_until(pad_limit, lambda: self.tip_past_throat_outside() >= tm.OUTSIDE_TARGET,
                                  f"insert into {self.second}", m1.SLIDE_BACK)
        r.update({"strokes": strokes, "tip_out_of_second_hole_mm": round(self.tip_past_throat_outside() * 1000, 1),
                  "string_in_M08_throat_max_offset_mm": self.through("M08-throat")})
        if S.max_pen["value"] < -0.000625:
            raise THT.Failure(f"A6: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
        return r

    def s8(self):
        """A8 as validated (level pinch, regrip 47 mm behind the tip), but the diagonal pull is A8_PULL_UP_LONG so that
        the string between M08-throat and the fingers is already as long as the carry needs (~280 mm out of the throat)."""
        self.rot = self._level_rot if hasattr(self, "_level_rot") else self.rot
        old = SR.A8_PULL_OUT_UP
        SR.A8_PULL_OUT_UP = A8_PULL_UP_LONG
        try:
            r = super().s8()
        finally:
            SR.A8_PULL_OUT_UP = old
        r["loop_length_mm"] = round(self._loop() * 1000, 1)
        return r

    # ---- A9: carry UP and AROUND, never pulling string through M08 ---------------------------------------------
    def _loop(self):
        """String between M08-throat's outer end and the finger pad."""
        return self.S.arc_from_tip(self.h["M08-throat"]["entry"])[0] - self.grip_point_arc()

    def carry_waypoints(self, p0, R0, R1, pre, L, turn=CARRY_TURN_SIDE):
        """Pad positions and hand orientations: A8's end -> UP (radius L - UP_SLACK around M08-throat's outer end, so
        no string is pulled out) -> over the throat, hand half turned -> above M07-throat, hand turned. The pad's
        distance to M08-throat never grows, so the fixed loop never has to get longer."""
        E = self.h["M08-throat"]["entry"]
        out = -self.h["M08-throat"]["dir"]
        z = np.array([0, 0, 1.0])
        e = math.radians(UP_ELEV_DEG)
        w2 = E + out * AROUND_OUT + z * AROUND_UP + (pre - E) * np.array([1.0, 0, 0])
        w3 = pre + z * 0.05
        # the hand turns 180 deg about the vertical, through a quarter turn to the side `turn` (+1 / -1): explicit, so
        # the planner and the run use the same way round
        yaw = turn * math.pi / 2
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])
        Rm = Rz @ R0
        wps = []
        # 1. UP: the pad moves on the arc of radius L - UP_SLACK around M08-throat's outer end (string stays straight)
        r0 = float(np.linalg.norm(p0 - E))
        e0 = math.asin(np.clip((p0 - E)[2] / r0, -1, 1))
        n = max(1, int(math.ceil((L - UP_SLACK) * abs(e - e0) / CARRY_STEP)))
        for k in range(1, n + 1):
            ek = e0 + (e - e0) * k / n
            rk = r0 + (L - UP_SLACK - r0) * k / n
            wps.append((E + rk * (math.cos(ek) * out + math.sin(ek) * z), R0))
        keys = [(wps[-1][0], R0), (w2, Rm), (w3, R1)]
        for (pa, Ra), (pb, Rb) in zip(keys[:-1], keys[1:]):
            ang = math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))
            n = max(1, int(math.ceil(max(np.linalg.norm(pb - pa) / CARRY_STEP, ang / CARRY_TURN_DEG))))
            for k in range(1, n + 1):
                wps.append((pa + (pb - pa) * k / n, _mat(_slerp(_quat(Ra), _quat(Rb), k / n))))
        dist = [round(float(np.linalg.norm(p - E)) * 1000, 1) for p in [p0] + [w[0] for w in wps]]
        return wps, dist

    def carry_waypoints_C(self, p0, R0, R1, pre, L):
        """Ending C (a9_carry_feasibility.py): the same UP arc; then the hand turns (same side as before - the other
        side hits a wrist limit) while moving to C_TURN_OUT outside / C_TURN_UP high; then DOWN outside the frame to
        C_LOW_UP above the string plane (the loop can hang down outside); then IN at that height to the point above
        M07-throat; the final lowering to `pre` follows in s9."""
        E = self.h["M08-throat"]["entry"]
        out = -self.h["M08-throat"]["dir"]
        z = np.array([0, 0, 1.0])
        up_end, _ = self.carry_waypoints(p0, R0, R1, pre, L)
        n_up = next(i for i, (_, R) in enumerate(up_end) if not np.allclose(R, R0))      # the UP arc only
        wps = up_end[:n_up]
        xo = (pre - E) * np.array([1.0, 0, 0])
        pt = E + out * C_TURN_OUT + z * C_TURN_UP + xo
        a = math.radians(-90.0 if CARRY_TURN_SIDE < 0 else 90.0)
        Rm = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]]) @ R0
        keys = [(wps[-1][0], R0), ((wps[-1][0] + pt) / 2, Rm), (pt, R1), (E + out * C_TURN_OUT + z * C_LOW_UP + xo, R1),
                (pre + z * (C_LOW_UP - float((pre - E)[2])), R1)]
        for (pa, Ra), (pb, Rb) in zip(keys[:-1], keys[1:]):
            ang = math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))
            n = max(1, int(math.ceil(max(np.linalg.norm(pb - pa) / CARRY_STEP, ang / CARRY_TURN_DEG))))
            for k in range(1, n + 1):
                wps.append((pa + (pb - pa) * k / n, _mat(_slerp(_quat(Ra), _quat(Rb), k / n))))
        dist = [round(float(np.linalg.norm(p - E)) * 1000, 1) for p in [p0] + [w[0] for w in wps]]
        return wps, dist

    def loop_shape(self):
        """Measured: the loop between M08-throat and the fingers (extent relative to M08-throat's outer end, mm), the
        string just behind / in / ahead of the pinch and the free end, relative to the hand's axis (deg, + = up)."""
        S = self.S
        E = self.h["M08-throat"]["entry"]
        X = S.data.site_xmat[S.arm.site].reshape(3, 3)
        g, a8 = self.grip_point_arc(), S.arc_from_tip(E)[0]
        P = S.point_at_distance_from_tip
        pts = np.array([P(x) for x in np.arange(g, a8, 0.005)]) - E

        def up(v):
            h = X.T @ v
            return round(math.degrees(math.atan2(-h[2], h[0])), 1)
        return {"loop_mm": round((a8 - g) * 1000, 1),
                "x_mm": [round(float(pts[:, 0].min()) * 1000), round(float(pts[:, 0].max()) * 1000)],
                "y_out_mm": [round(float(pts[:, 1].min()) * 1000), round(float(pts[:, 1].max()) * 1000)],
                "z_mm": [round(float(pts[:, 2].min()) * 1000), round(float(pts[:, 2].max()) * 1000)],
                "behind_pinch_deg": up(P(g + 0.002) - P(g + 0.008)), "in_pinch_deg": up(P(g - 0.002) - P(g + 0.002)),
                "free_end_deg": up(S.tip() - S.pad())}

    def a9_targets(self, c):
        h7 = self.h["M07-throat"]
        u = h7["dir"]
        rot, x = self.string_rot(u, T2.TILT_DEG, c)
        tip_goal = h7["entry"] - u * tm.PRE_GAP
        return rot, x, tip_goal, tip_goal - x * float(np.linalg.norm(c))

    def s9(self):
        S = self.S
        r = self.partial
        h7 = self.h["M07-throat"]
        u = h7["dir"]
        c = self.grip_chord()
        r["free_end_in_hand_before_A9"] = dict(zip(("up_deg", "sideways_deg"), self.chord_angles(c)))
        rot, x, tip_goal, pre = self.a9_targets(c)
        L0, arc0 = self._loop(), self.grip_point_arc()
        way = self.carry_waypoints_C if CARRY_ENDING == "C" else self.carry_waypoints
        wps, dist = way(S.pad(), S.data.site_xmat[S.arm.site].reshape(3, 3).copy(), rot, pre, L0)
        r["carry"] = {"ending": CARRY_ENDING, "loop_length_mm": round(L0 * 1000, 1), "pad_to_M08_throat_mm": dist,
                      "segments": len(wps)}
        rows = r["carry"]["monitor"] = []
        self.use("M07-throat", "M07-head")
        S.mark("carry the tip up and around the frame (M08 loop kept)")
        for k, (p, R) in enumerate(wps):
            self.rot = R
            self.line(p, CLOSED_PLAN, "carry the tip up and around the frame", APPROACH_SPEED)
            f = S.finger_string_contacts()
            pull = float(np.linalg.norm(S.grip_detail()["pull"]))
            row = {"t": round(S.data.time, 2), "loop_change_mm": round((self._loop() - L0) * 1000, 2),
                   "pull_on_grip_N": round(pull, 3), "slip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                   "max_bend_deg": S.max_bend_deg()}
            rows.append(row)
            print(f"      carry {k + 1:2d}/{len(wps)}: {json.dumps(row)}", flush=True)
            if min(f.values()) < m1.MIN_GRIP_N:
                raise THT.Failure(f"A9 carry: lost the grip ({f})")
            if pull > CARRY_PULL_STOP_N:
                raise THT.Failure(f"A9 carry: string tension {pull:.2f} N on the grip")
            if abs(self.grip_point_arc() - arc0) > PT.GRIP_SLIP_STOP:
                raise THT.Failure("A9 carry: the string slides in the fingers")
        self.rot = rot
        self.line(pre, CLOSED_PLAN, "lower the tilted tip in front of M07-throat", APPROACH_SPEED)
        # aim (second version): wait until the string is still, measure again how the free end sits in the hand (the
        # loop next to the hand may have moved it during the carry), aim with corrections only while it is still
        r["still_before_aim"] = self.wait_still("A9: in front of M07-throat")
        r["loop_shape_before_aim"] = self.loop_shape()
        off0 = S.tip() - h7["entry"]
        off0 -= u * (off0 @ u)
        r["tip_off_axis_before_aim_mm"] = round(float(np.linalg.norm(off0)) * 1000, 2)
        print(f"      before aim: {json.dumps(r['loop_shape_before_aim'])}, tip off axis {r['tip_off_axis_before_aim_mm']} mm", flush=True)
        c2 = self.grip_chord()
        r["free_end_in_hand_after_carry"] = dict(zip(("up_deg", "sideways_deg"), self.chord_angles(c2)))
        rot, x, tip_goal, pre = self.a9_targets(c2)
        aim = self.aim_closed_loop(u, h7["entry"], tip_goal, "A9", T2.TILT_DEG)
        r["still_after_aim"] = self.wait_still("A9: final check")
        r["loop_shape_after_aim"] = self.loop_shape()
        off = S.tip() - h7["entry"]
        off -= u * (off @ u)
        if np.linalg.norm(off) > AIM_ACCEPT:
            r["aim"] = aim
            r["tip_off_hole_axis_mm"] = round(float(np.linalg.norm(off)) * 1000, 2)
            raise THT.Failure(f"A9: the tip is {np.linalg.norm(off) * 1000:.2f} mm off M07-throat's axis "
                              f"(limit {AIM_ACCEPT * 1000:.1f} mm)")
        r.update({"aim": aim, "tilt_deg": T2.TILT_DEG, "grip_point_from_tip_mm": round(self.grip_point_arc() * 1000, 1),
                  "tip_in_front_of_hole_mm": round(float((h7["entry"] - S.tip()) @ u) * 1000, 1),
                  "tip_off_hole_axis_mm": round(float(np.linalg.norm(off)) * 1000, 2),
                  "loop_change_whole_carry_mm": round((self._loop() - L0) * 1000, 2),
                  "max_pull_on_grip_N": max(x["pull_on_grip_N"] for x in rows),
                  "string_behind_fingers_on_the_frame": self.behind_contacts(), "max_bend_deg": S.max_bend_deg()})
        return r

    def validate_carry(self, chord_up_deg, turn=1):
        """Planner only (no physics), from after_A7: A8's longer diagonal pull and the new A9 carry."""
        S, P = self.S, self.P
        S.load(self.load_dir / "after_A7.pkl")
        self.set_side("A")
        S.active = "A"
        P.sync(S)
        E = self.h["M08-throat"]["entry"]
        out = -self.h["M08-throat"]["dir"]
        R0 = TILTED_ROT(out, 0.0)[0]                                 # A8's level pinch, string along the main
        up = math.radians(tm.PULL_OUT_UP_DEG)
        d35 = out * math.cos(up) + np.array([0, 0, math.sin(up)])
        p_start = E + out * A8_PAD_BEFORE_DIAG + np.array([0, 0, -0.0017])
        p_end = p_start + d35 * A8_PULL_UP_LONG
        res = {"A8_diagonal_pull_mm": A8_PULL_UP_LONG * 1000,
               "A8_end_pad_minus_M08_throat_mm": [round(float(v) * 1000) for v in p_end - E]}
        q = None
        for seed in [S.q_cmd] + P.arm.seeds:
            q, pe, ae = P.arm.solve(seed, p_start, R0, iters=400)
            if P.arm.good(pe, ae) and P.collision(q, CLOSED_PLAN) is None:
                break
        try:
            q = P.line(q, p_end, R0, CLOSED_PLAN, "A8 diagonal pull")[-1]
            res["A8_reachable_collision_free"] = True
        except THT.Failure as e:
            res["A8_reachable_collision_free"] = str(e)
            return res
        a = math.radians(chord_up_deg)
        c = 0.047 * np.array([math.cos(a), 0, -math.sin(a)])
        L = float(np.linalg.norm(p_end - E))        # the diagonal string from M08-throat to the pad is straight
        rot, x, tip_goal, pre = self.a9_targets(c)
        wps, dist = self.carry_waypoints(p_end, R0, rot, pre, L, turn)
        res["turn_side"] = turn
        res.update({"loop_length_mm": round(L * 1000, 1), "pad_to_M08_throat_mm": dist,
                    "distance_never_grows": bool(all(b <= a_ + 0.5 for a_, b in zip(dist[:-1], dist[1:]))),
                    "final_pad_to_M08_throat_mm": round(float(np.linalg.norm(pre - E)) * 1000, 1),
                    "waypoints": len(wps)})
        try:
            for k, (p, R) in enumerate(wps):
                q = P.line(q, p, R, CLOSED_PLAN, f"carry waypoint {k + 1}")[-1]
            P.line(q, pre, rot, CLOSED_PLAN, "lower in front of M07-throat")
            res["A9_carry_reachable_collision_free"] = True
        except THT.Failure as e:
            res["A9_carry_reachable_collision_free"] = str(e)
        return res

    def s10(self):
        """The validated A10 (tip_holder_test2: aim, tilted push IN_HOLE into M07-throat, then push on while levelling
        in LEVEL_STEPS segments to WALL_CLEAR from the frame), string-aware (the measured free end, not the hand, gets
        the tilt). Same motion; after every segment the free end's angle in the hand, slip, grip and overlap are
        measured, and the push stops at slip > 1 mm or a lost grip."""
        S, h = self.S, self.head
        u = h["dir"]
        r = self.partial
        c = self.grip_chord()
        r["free_end_in_hand_before_A10"] = dict(zip(("up_deg", "sideways_deg"), self.chord_angles(c)))
        rot_of = lambda tilt: self.string_rot(u, tilt, c)  # noqa: E731
        rows = r["monitor"] = []
        arc_start = self.grip_point_arc()

        def watch(label):
            f = S.finger_string_contacts()
            a = self.chord_angles(self.grip_chord())
            row = {"segment": label, "t": round(S.data.time, 2),
                   "free_end_in_hand_up_deg": a[0], "free_end_in_hand_sideways_deg": a[1],
                   "change_since_start_deg": round(a[0] - r["free_end_in_hand_before_A10"]["up_deg"], 2),
                   "slip_mm": round(abs(self.grip_point_arc() - arc_start) * 1000, 3),
                   "min_finger_force_N": round(min(f.values()), 1),
                   "tip_past_hole_entry_mm": round(float((S.tip() - h["entry"]) @ u) * 1000, 1),
                   "overlap_so_far_mm": round(max(0.0, -S.max_pen["value"]) * 1000, 3)}
            rows.append(row)
            if min(f.values()) < m1.MIN_GRIP_N:
                raise THT.Failure(f"A10 {label}: lost the grip ({f})")
            if abs(self.grip_point_arc() - arc_start) > PT.GRIP_SLIP_STOP:
                raise THT.Failure(f"A10 {label}: the string slides in the fingers ({row['slip_mm']} mm)")
            if S.max_pen["value"] < -0.000625:
                raise THT.Failure(f"A10 {label}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")

        self.rot, x = rot_of(T2.TILT_DEG)
        corr = []
        for _ in range(3):                                       # the validated aim (tip already 0.22 mm off after A9)
            off = S.tip() - h["entry"]
            off -= u * (off @ u)
            corr.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < 0.0003:
                break
            self.line(S.pad() - off, CLOSED_PLAN, "insert into M07-throat: aim the end at the hole", APPROACH_SPEED / 2)
            S.wait(0.3, "hold")
        watch("after aim")
        arc0, tip0, pad0 = self.grip_point_arc(), S.tip(), S.pad()
        ahead = float((h["entry"] - tip0) @ u)
        s1 = (ahead + T2.IN_HOLE) / float(x @ u)
        S.mark("insert into M07-throat: push 1 (tilted, then levelled)")
        self.line(pad0 + x * s1, CLOSED_PLAN, "insert into M07-throat: push 1, tilted into the hole", THT.F.m1.PUSH_SPEED)
        tip_in_hole_tilted = round(float((S.tip() - h["entry"]) @ u) * 1000, 1)
        watch("tilted push")
        p1, pf = S.pad(), h["entry"] - u * THT.F.WALL_CLEAR
        for k in range(1, T2.LEVEL_STEPS + 1):
            self.rot, _ = rot_of(T2.TILT_DEG * (1 - k / T2.LEVEL_STEPS))
            p = p1 + (pf - p1) * k / T2.LEVEL_STEPS
            if k == T2.LEVEL_STEPS:                  # last segment: stop A10_END_CLEAR from the frame (see A10_END_CLEAR)
                p = S.pad() + (pf - S.pad()) * (float((h["entry"] - S.pad()) @ u) - A10_END_CLEAR) / \
                    float((pf - S.pad()) @ u)
            self.line(p, CLOSED_PLAN, "insert into M07-throat: push 1, levelling", THT.F.m1.PUSH_SPEED)
            watch(f"levelling {k}/{T2.LEVEL_STEPS}")
        S.wait(0.5, "A10: hold, string still in the fingers")
        watch("hold 0.5 s")
        r.update({"tilt_deg": T2.TILT_DEG, "aim_offsets_mm": corr, "tilted_push_mm": round(s1 * 1000, 1),
                  "tip_in_hole_after_tilted_push_mm": tip_in_hole_tilted, "levelling_steps": T2.LEVEL_STEPS,
                  "pad_moved_mm": round(float((S.pad() - pad0) @ u) * 1000, 2),
                  "tip_moved_mm": round(float((S.tip() - tip0) @ u) * 1000, 2),
                  "slip_in_grip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3), "max_bend_deg": S.max_bend_deg(),
                  "grip_point_from_tip_mm": round(self.grip_point_arc() * 1000, 1),
                  "tip_inside_racket_mm": round((self.tip_progress() - h["length"]) * 1000, 1),
                  "tip_below_string_plane_mm": round(float(h["entry"][2] - S.tip()[2]) * 1000, 1),
                  "end_beyond_clamp_jaws_mm": round(self.beyond_jaws(), 1),
                  "loop_M08_to_fingers_mm": round(self._loop() * 1000, 1),
                  "free_end_in_hand_after_A10": dict(zip(("up_deg", "sideways_deg"), self.chord_angles(self.grip_chord()))),
                  "string_behind_fingers_on_the_frame": self.behind_contacts(),
                  "pad_to_frame_at_end_mm": round(float((h["entry"] - S.pad()) @ u) * 1000, 2),
                  "clamp_and_regrasp_check": self.clamp_check()})
        if r["tip_moved_mm"] < 0.6 * r["pad_moved_mm"]:
            raise THT.Failure("push 1: the string does not follow the hand")
        if self.beyond_jaws() < 0:
            raise THT.Failure("push 1: the end has not passed clamp A's jaws")
        return r

    def s11(self):
        """The validated A11 (clamp A closes, fingers open, hand back 10 mm, open wide, lift, 2 s alone), unchanged.
        Measured every A11_SAMPLE_S by a hook on the physics step (no change to the motion): which string pieces
        touch clamp A (end A = last END_PIECES pieces, or the loop) and how hard, the loop's distance to the jaws,
        string sliding through the jaws (arc from the tip to the jaw centre) and the end's length beyond the jaws."""
        S, m, d = self.S, self.S.model, self.S.data
        idx = {m.geom(f"string_g{i}").id: i for i in range(len(S.string_points("A")) - 1)}
        n = len(idx)
        clampA = {g for g in range(m.ngeom) if "clampA" in m.body(m.geom_bodyid[g]).name or "clampA" in m.geom(g).name}
        jc0 = S.jaw_center().copy()
        near_loop = [g for g, i in idx.items() if i < n - END_PIECES and np.linalg.norm(d.geom_xpos[g] - jc0) < 0.030]
        before = self.clamp_check()
        arc_jaw0, beyond0 = S.arc_from_tip(jc0)[0], self.beyond_jaws()
        rows, f6, ft = [], np.zeros(6), np.zeros(6)
        step0, last = S.step, [-1.0]

        def sample(label):
            touch = {}
            for k, c in enumerate(d.contact[:d.ncon]):
                for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                    if a in idx and b in clampA:
                        mujoco.mj_contactForce(m, d, k, f6)
                        t = touch.setdefault("end A" if idx[a] >= n - END_PIECES else "loop",
                                             {"pieces": set(), "force_N": 0.0, "parts": set()})
                        t["pieces"].add(idx[a])
                        t["force_N"] += abs(float(f6[0]))
                        t["parts"].add(m.geom(b).name)
            gap = min(mujoco.mj_geomDistance(m, d, g1, g2, 0.10, ft) for g1 in near_loop for g2 in S.jaw_geoms) \
                if near_loop else None
            rows.append({"t": round(d.time, 3), "label": label,
                         "loop_to_jaw_mm": None if gap is None else round(gap * 1000, 3),
                         "string_through_jaws_mm": round((S.arc_from_tip(S.jaw_center())[0] - arc_jaw0) * 1000, 3),
                         "end_beyond_jaws_mm": round(self.beyond_jaws(), 2),
                         "clamp_touch": {g: {"pieces": sorted(v["pieces"]), "force_N": round(v["force_N"], 2),
                                             "parts": sorted(v["parts"])} for g, v in touch.items()}})

        def step(label):
            step0(label)
            if d.time - last[0] >= A11_SAMPLE_S - 1e-9:
                last[0] = d.time
                sample(label)
        S.step = step
        try:
            r = super().s11()
        finally:
            S.step = step0
        loop_rows = [x for x in rows if "loop" in x["clamp_touch"]]
        gaps = [x["loop_to_jaw_mm"] for x in rows if x["loop_to_jaw_mm"] is not None]
        slide = [abs(x["string_through_jaws_mm"]) for x in rows]
        r.update({"before_closing": before, "after": self.clamp_check(),
                  "samples": len(rows), "sample_every_s": A11_SAMPLE_S,
                  "loop_touched_clamp_A": bool(loop_rows),
                  "loop_touch_first": loop_rows[0] if loop_rows else None,
                  "loop_touch_max_force_N": max((x["clamp_touch"]["loop"]["force_N"] for x in loop_rows), default=0.0),
                  "loop_to_jaw_min_mm": min(gaps) if gaps else None,
                  "loop_to_jaw_end_mm": gaps[-1] if gaps else None,
                  "end_A_pieces_held": rows[-1]["clamp_touch"].get("end A", {}).get("pieces"),
                  "end_A_clamp_force_end_N": rows[-1]["clamp_touch"].get("end A", {}).get("force_N"),
                  "string_slid_through_jaws_max_mm": round(max(slide), 3),
                  "string_slid_through_jaws_end_mm": rows[-1]["string_through_jaws_mm"],
                  "end_beyond_jaws_before_after_mm": [round(beyond0, 2), round(self.beyond_jaws(), 2)],
                  "monitor": rows[::5]})
        self.partial.update(r)
        if loop_rows and r["loop_touch_max_force_N"] > A11_LOOP_FORCE_N:
            raise THT.Failure(f"A11: clamp A presses on the loop ({r['loop_touch_max_force_N']:.2f} N)")
        if max(slide) > T4.TIP_SLIP_STOP * 1000:          # slide is in mm, TIP_SLIP_STOP in m
            raise THT.Failure(f"A11: the string slides through clamp A ({max(slide):.2f} mm)")
        if not r["end_A_pieces_held"]:
            raise THT.Failure("A11: clamp A does not hold end A")
        return r

    def clamp_check(self):
        """Measured (no motion): does the string lie between clamp A's open jaws over their whole length, how much
        string is beyond them for a later regrasp (six_run_fine A12: pad centre 5.5 mm beyond the jaws, pad 5 mm
        long, >= 1 mm ahead -> >= 9.0 mm), and how close are the Panda's fingers to clamp A."""
        S, m, d = self.S, self.S.model, self.S.data
        u = self.head["dir"]
        j0, j1 = (d.xpos[b].copy() for b in S.jaw_bodies)
        jc, jx = (j0 + j1) / 2, (j1 - j0) / np.linalg.norm(j1 - j0)
        free = float(np.linalg.norm(j1 - j0)) / 2 - tf7000.JAW[0] - STRING_R     # string centre to each open jaw face
        pts = S.string_points("A")
        along = (pts - jc) @ u
        end = np.arange(len(pts)) >= len(pts) - END_PIECES               # end A only (pts end at the tip)
        inside = pts[end & (np.abs(along) <= tf7000.JAW[1])]
        side = (inside - jc) @ jx
        vert = (inside - jc)[:, 2]
        fingers = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in ("left_finger", "right_finger")
                   and m.geom_contype[g] | m.geom_conaffinity[g]]
        ft, near = np.zeros(6), 1.0
        for g2 in S.jaw_geoms | {g for g in range(m.ngeom) if "clampA" in m.body(m.geom_bodyid[g]).name}:
            for g1 in fingers:
                near = min(near, mujoco.mj_geomDistance(m, d, g1, g2, 0.10, ft))
        sg = [m.geom(f"string_g{i}").id for i in range(len(pts) - END_PIECES)
              if np.linalg.norm(d.geom_xpos[m.geom(f"string_g{i}").id] - jc) < 0.030]   # the rest (loop) near clamp A
        loop_gap = 1.0
        for g1 in sg:
            for g2 in S.jaw_geoms:
                loop_gap = min(loop_gap, mujoco.mj_geomDistance(m, d, g1, g2, 0.10, ft))
        beyond = self.beyond_jaws()
        need = REGRASP_PAD_BEYOND * 1000 + REGRASP_PAD_HALF * 1000 + 1.0
        return {"string_pieces_between_jaws": int(len(inside)),
                "jaw_axis_vs_string_deg": round(math.degrees(math.acos(min(1.0, abs(float(jx @ u))))), 1),
                "string_off_jaw_centre_sideways_mm": [round(float(side.min()) * 1000, 2), round(float(side.max()) * 1000, 2)],
                "string_off_jaw_centre_vertical_mm": [round(float(vert.min()) * 1000, 2), round(float(vert.max()) * 1000, 2)],
                "open_jaw_free_space_each_side_mm": round(free * 1000, 2),
                "jaw_half_height_mm": tf7000.JAW[2] * 1000,
                "string_fully_between_open_jaws": bool(len(inside) > 0 and np.abs(side).max() < free
                                                       and np.abs(vert).max() < tf7000.JAW[2]),
                "end_beyond_jaws_mm": round(beyond, 2),
                "regrasp_needs_beyond_jaws_mm": need, "regrasp_space_ok": bool(beyond >= need),
                "regrasp_margin_mm": round(beyond - need, 2),
                "panda_fingers_to_clamp_A_mm": round(near * 1000, 1),
                "other_string_pieces_within_30mm_of_jaws": len(sg),
                "nearest_other_string_to_a_jaw_mm": None if not sg else round(loop_gap * 1000, 2)}


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


def _mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def _slerp(a, b, t):
    if a @ b < 0:
        b = -b
    d = float(np.clip(a @ b, -1, 1))
    if d > 0.9995:
        q = a + (b - a) * t
    else:
        w = math.acos(d)
        q = (math.sin((1 - t) * w) * a + math.sin(t * w) * b) / math.sin(w)
    return q / np.linalg.norm(q)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="A4P")
    ap.add_argument("--to", dest="stop", default="L")
    ap.add_argument("--load-dir", default=str(PT.OUT))
    ap.add_argument("--validate-carry", action="store_true", help="planner-only check of the new A8 / A9 (no physics)")
    a = ap.parse_args()
    t0 = time.time()
    run = TransitionRun(a.load_dir, OUT, TAG)
    if a.validate_carry:
        res = {f"free_end_up_{u}deg_turn{t:+d}": run.validate_carry(u, t) for u in (-2.1, 0.0) for t in (1, -1)}
        (TM.RESULTS / "transition_carry_validation.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps(res, indent=1, default=float))
        raise SystemExit
    print(json.dumps(run.run(a.start, a.stop, TM.START), indent=1, default=float)[:20000])
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
