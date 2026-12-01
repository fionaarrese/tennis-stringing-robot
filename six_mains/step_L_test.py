r"""
step_L_test.py - Tests 1 and 2 before the full step L (2026-11-13), from checkpoints/transition/after_A11.pkl.

Plan (user, 2026-11-13): divide the string before the central clamp closes. Clamp B has held end B's tip in M09-head
since step B3; it becomes the fixed central clamp on M08 (30 mm inside the head) and closes only when step L has fed
end A's half through M08 (the point 1635 mm from end A at M08-head). Planner checks: step_L_feasibility.py,
clamp_B_transfer_feasibility.py.

Test 1 (end B handoff, clamp B transfer):
  K1A  the Panda grasps end B's string 24 mm outside M09-head (the first reachable point >= 13 mm from any other
       string), while clamp B still holds end B
  K1B  clamp B opens and lowers under the string plane; the Panda draws end B 80 mm back out of M09-head, lowers it
       150 mm beside the head, lets go and moves away; end B is watched 2 s
  K1C  clamp B (open, lowered) moves under M08, 30 mm inside the head, and waits there
Test 2 (step L, two strokes only):
  L2   the existing step L pull (tail_method.pull_tail with tip_holder_test3/4: grasp the loop's M08 leg outside
       M08-throat, grip and pull along the same line, 150 mm, lay the pulled string aside, release, lift, watch 2 s;
       safety monitor 4 N / 1 mm slip / 1.5 mm tip movement in clamp A; the released-string checks) - stopped after two
       grips. Clamp A stays CLOSED on the tip the whole time (keep_clamp).

Measured every SAMPLE_S by a hook on the physics step (measurement only): string material at M08-head (string moving
through M08, sliding back while not held), end A's tip beyond clamp A's jaws, end B's position, finger forces, every
contact of clamp A / clamp B with the string (end A / end B / middle), the robot and the racket, and (every
DIST_EVERY_S) clamp B's distance to the nearest string. Stops at once if a clamp touches the frame or the robot, clamp B
touches the string after it opened, or the tip moves more than 1.5 mm in clamp A.

Unchanged: string physics, V-groove fingertips, 0.5 ms, 0.625 mm string-frame limit, grip-crush check, robot contacts.

    .venv\Scripts\python.exe six_mains\step_L_test.py                    (K1A .. L2 from transition/after_A11)
    .venv\Scripts\python.exe six_mains\step_L_test.py --from L4 --to LC --load-dir six_mains\checkpoints\step_L --tag _stepL_A
                                                                         (rest of step L from after_L3)

Finger-string contact (user-approved 2026-11-16): Setting A - finger solref (0.002 s, dampratio 2.0), solimp unchanged,
priority 1 - from L4 on only (StepLRun.step / _apply_finger_contact; recorded in notes["finger_string_contact"] and
every step log). Steps before L4 and their checkpoints keep the model default (0.002 s, dampratio 1.0).

Retreat after the release (user-approved Option 1, 2026-11-16): from L6 on, after the wide release and the 50 mm lift
the open hand moves straight up and back over M08-throat (plan_retreat / retreat: planned first with IK, the string as
obstacle, the loop's predicted swing and the next approach; no safe retreat = stop). Check:
diagnostics/retreat_plan_check.py.
Wider release (user-approved 2026-11-19): from L6 on the fingers open 15 mm each on release (release_width, planner-checked).
Pre-settling (user-approved Option 1, 2026-11-19): from L7 on, wait (robot still) until the loop's RMS speed <= 5 mm/s twice, max 30 s, before the unchanged 10 s settling check.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

import transition_test as TT
from transition_test import TM, T, THT, CKPT, CLOSED_PLAN, OPEN, APPROACH_SPEED, END_PIECES, m1
import tip_holder_test as THT0
import tip_holder_test4 as T4
from ms_core import Failure
from step_L_feasibility import place_strings
import fc_run
import tail_method
import validation as V

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "four_mains"))
import scene_fc  # noqa: E402

OUT = CKPT / "step_L"
TAG = "_stepL"
CLAMP_B_DEPTH = 0.030           # clamp B's jaw centre on M08, from M08-head's inner end
PULL_OUT = 0.080                # end B is 55 mm in M09-head: draw it this far back out
LOWER = 0.150                   # (first two tries: lowered it this far beside the head - the hand came down onto the
                                #  hanging middle of the string; now end B is let go right where the draw-out ends)
LIFT_UP = 0.050                 # K1B: after letting go, the wide-open hand lifts this far (as A11)
HELD_MARGIN = 0.040             # string-aware planning while holding: the held section starts this far behind the grip
SETTLE_DT = 1.0                 # K1S: check every 1 s of simulated time ...
SETTLE_MOVE = 0.001             # ... settled when none of end B's END_B_PIECES moved more than 1 mm in SETTLE_DT ...
SETTLE_CHECKS = 2               # ... in this many checks in a row ...
SETTLE_MAX_S = 60.0             # ... else stop after this long (hang start: natural speed halving time 2.6 s)
TANGLE_MAX_NEW = 2              # K1B watch: more new string-on-string contacts than this = tangling (as test 4)
END_B_PIECES = 60               # K1B watch: end B's own pieces (~250 mm) that must stay clear of supports / frame
WATCH = 2.0                     # s, watch after letting go of end B
SAMPLE_S = 0.02
DIST_EVERY_S = 0.1
GRIPS = 2
EXIT_SLOW_FROM = -0.015         # K1B: slow down when end B is this close to leaving M09-head (m, along the hole) ...
EXIT_SLOW_TO = 0.010            # ... until it is this far out; increments 2 mm at SLOW_SPEED (else 5 mm at PULL_SPEED)
SLOW_SPEED = 0.005              # m/s (two_mains_run.SNUG_SPEED)
TURN_STOP_DEG = 10.0            # K1B: stop if the hand turns more than this from its gripping orientation
CLAMP_B_TOUCH_N = 0.5           # open clamp B may touch end B only this lightly (as A11's loop limit); nothing else
TIP_STOP_MM = T4.TIP_SLIP_STOP * 1000
tail_method.TAIL_REST_MAX = V.OVERLAP_LIMIT     # released tail on the frame: the general 0.625 mm limit (was 0.5 mm)
ROT_STEP_DEG = 2.0              # string-tracking stroke: the wrist turns at most this much per move (as A9's AIM_STEP_DEG)
LEG_OFF = 0.008                 # finger-vs-string angle: the string from this far beyond the grip point to the hole


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def angle_deg(a, b):
    return math.degrees(math.acos(float(np.clip(unit(a) @ unit(b), -1.0, 1.0))))


def line_dir(axis, rise_deg):
    """Unit direction with the heading of `axis` (horizontal part) rising rise_deg above horizontal."""
    hz = unit([axis[0], axis[1], 0.0])
    r = math.radians(rise_deg)
    return hz * math.cos(r) + np.array([0, 0, math.sin(r)])


def rot_along(v):
    """Hand orientation with the fingers' V-groove line (hand x) along v (as tip_holder_test4.grasp_rot)."""
    v = unit(v)
    return TT.T2.tilted_rot([v[0], v[1], 0.0], -math.degrees(math.asin(float(np.clip(v[2], -1, 1)))))[0]


class StepLRun(TT.TransitionRun):
    aware_log = []
    # (K1H, the whole hanging half settling, is no longer a step: replaced by validation.py's local settling at the
    #  start of L2; k1h() is kept for the record - it stopped at 1.06 mm/s after 60 s)
    STEPS = TT.TransitionRun.STEPS[:[s[0] for s in TT.TransitionRun.STEPS].index("A11") + 1] + [
        ("K1A", "end B: the Panda grasps it outside M09-head (clamp B still holds it)", "k1a"),
        ("K1B", "clamp B opens and lowers; end B drawn out of M09-head, lowered, let go", "k1b"),
        ("K1S", "end B settles by itself (unchanged physics, no added damping)", "k1s"),
        ("K1C", "clamp B (open, lowered) moves under M08, 30 mm inside the head", "k1c"),
        ("L2", "step L, two 150 mm pulls (clamp A holds the tip)", "l2")] + [
        (f"L{n}", f"step L, stroke {n} (string-tracking; the last one stops at the division point, still holding)",
         f"l{n}") for n in range(3, 9)] + [
        ("LC", "clamp B closes on M08 while the Panda holds the string; the Panda lets go; division held?", "lc")]

    # ---- finger-string contact configuration switch (user-approved 2026-11-16) ---------------------------------
    # Steps before L4 ran (and their checkpoints, up to after_L3.pkl, were made) with the model's own fingertip
    # contact: solref (0.002 s, dampratio 1.0). From L4 on the Panda's finger geoms use Setting A: solref
    # (0.002 s, dampratio 2.0), solimp unchanged, geom priority 1 (so finger-string contacts take the finger's
    # parameters). Applied in memory to this process's model only - the shared slim_gripper model and every earlier
    # checkpoint are unchanged. Checkpoints hold only the state, so the switch is re-applied at every step from L4 on
    # (also after loading after_L4 or later) and recorded in notes["finger_string_contact"] and in each step's log.
    # Validation: diagnostics/settingA/ (settingA_validation.py).
    FINGER_CONTACT_FROM = "L4"
    FINGER_CONTACT_A = {"solref": (0.002, 2.0), "geom_priority": 1}

    def _finger_contact_now(self):
        S, m = self.S, self.S.model
        fg = sorted(S.finger_geoms["left"] | S.finger_geoms["right"])
        return {"finger_geoms": len(fg), "solref": [round(float(v), 6) for v in m.geom_solref[fg[0]]],
                "solimp": [round(float(v), 6) for v in m.geom_solimp[fg[0]]], "geom_priority": int(m.geom_priority[fg[0]]),
                "uniform": bool(all(np.allclose(m.geom_solref[g], m.geom_solref[fg[0]]) and
                                    m.geom_priority[g] == m.geom_priority[fg[0]] for g in fg))}

    def _apply_finger_contact(self, number):
        S, m = self.S, self.S.model
        fg = sorted(S.finger_geoms["left"] | S.finger_geoms["right"])
        before = self._finger_contact_now()
        for g in fg:
            m.geom_priority[g] = self.FINGER_CONTACT_A["geom_priority"]
            m.geom_solref[g] = self.FINGER_CONTACT_A["solref"]
        after = self._finger_contact_now()
        n = self.notes
        if "finger_string_contact" not in n:
            n["finger_string_contact"] = {
                "setting": "A", "approved": "user, 2026-11-16 (validated in isolation: diagnostics/settingA/)",
                "from_step": self.FINGER_CONTACT_FROM,
                "steps_before": f"model default: solref {before['solref']}, solimp {before['solimp']}, priority "
                                f"{before['geom_priority']} (checkpoints up to after_L3.pkl)",
                "from_step_on": f"solref {after['solref']} (time constant 0.002 s, dampratio 2.0), solimp unchanged "
                                f"{after['solimp']}, geom priority {after['geom_priority']}",
                "how": "in memory, the Panda's finger geoms only; the shared slim_gripper model is unchanged",
                "switched_at": {"step": number, "t": round(S.data.time, 4),
                                "loaded_checkpoint": str(self.load_dir / "after_L3.pkl") if number == self.FINGER_CONTACT_FROM else None},
                "re_applied": []}
        else:
            n["finger_string_contact"]["re_applied"].append({"step": number, "t": round(S.data.time, 4),
                                                             "loaded_from": str(self.load_dir)})
        print(f"    finger-string contact: Setting A from {self.FINGER_CONTACT_FROM} applied at {number} "
              f"(t {S.data.time:.3f}): {before['solref']} -> {after['solref']}, priority {after['geom_priority']}, "
              f"{after['finger_geoms']} finger geoms", flush=True)
        self._fc_applied = True

    _fc_applied = False

    def step(self, number, name, fn):
        ids = [s[0] for s in self.STEPS]
        setting_A = (self.FINGER_CONTACT_FROM in ids and number in ids and
                     ids.index(number) >= ids.index(self.FINGER_CONTACT_FROM))
        if setting_A and not self._fc_applied:
            self._apply_finger_contact(number)
        if not setting_A and "finger_string_contact" in self.notes:
            raise Failure(f"{number}: this state was made with Setting A, but {number} is before "
                          f"{self.FINGER_CONTACT_FROM}")
        ok = super().step(number, name, fn)
        self.log[-1]["finger_string_contact"] = {"setting": "A" if setting_A else "model default (before L4)",
                                                 **self._finger_contact_now()}
        return ok

    # ---- string-aware planning while the fingers hold the string ----------------------------------------------
    _aware_closed = False

    def _sync(self, target, finger):
        """Open fingers: as before (string as obstacle except near start and target). Closed fingers, when
        _aware_closed: the string where it is now as an obstacle, except the held section - from HELD_MARGIN behind
        the grip toward the end being handled (it moves with the hand)."""
        if finger >= OPEN - 1e-9 or not self._aware_closed:
            return super()._sync(target, finger)
        S = self.S
        a_g = S.arc_from_A(S.pad())[0]
        self._last_aware = {"t": round(S.data.time, 3), "held_from_end_A_mm": round((a_g - HELD_MARGIN) * 1000, 1),
                            "obstacle_capsules": place_strings(self, lambda s_: s_ >= a_g - HELD_MARGIN)}
        self.aware_log.append(self._last_aware)

    # ---- the measurement hook ----------------------------------------------------------------------------------
    def _watch_setup(self):
        S, m = self.S, self.S.model
        self._sidx = {m.geom(f"string_g{i}").id: i for i in range(len(S.string_points("A")) - 1)}
        cg = lambda k: {g for g in range(m.ngeom) if f"clamp{k}" in m.body(m.geom_bodyid[g]).name  # noqa: E731
                        and (m.geom_contype[g] | m.geom_conaffinity[g])}
        self._cg = {"A": cg("A"), "B": cg("B")}
        self._robot = {g for g in range(m.ngeom) if m.geom_bodyid[g] in S.robot}
        self._racket = {g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col_")}

    def _contacts(self):
        S, m, d = self.S, self.S.model, self.S.data
        n, f6 = len(self._sidx), np.zeros(6)
        out = {"A": {}, "B": {}}
        for k, c in enumerate(d.contact[:d.ncon]):
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                key = "A" if b in self._cg["A"] else "B" if b in self._cg["B"] else None
                if key is None or a in self._cg["A"] or a in self._cg["B"]:
                    continue
                if a in self._sidx:
                    i = self._sidx[a]
                    grp = "end A" if i >= n - END_PIECES else "end B" if i < END_PIECES else "middle"
                elif a in self._robot:
                    grp = "robot"
                elif a in self._racket:
                    grp = "racket"
                else:
                    continue
                mujoco.mj_contactForce(m, d, k, f6)
                e = out[key].setdefault(grp, {"force_N": 0.0, "pieces": set()})
                e["force_N"] += abs(float(f6[0]))
                if a in self._sidx:
                    e["pieces"].add(self._sidx[a])
        return {k: {g: {"force_N": round(v["force_N"], 2), "pieces": sorted(v["pieces"])[:6]} for g, v in o.items()}
                for k, o in out.items()}

    def _string_contacts_state(self):
        """String-on-string contacts (pieces > 3 apart) and which non-string parts end B's own pieces touch."""
        S, m, d = self.S, self.S.model, self.S.data
        selfc, touch = 0, set()
        for c in d.contact[:d.ncon]:
            a, b = self._sidx.get(c.geom1), self._sidx.get(c.geom2)
            if a is not None and b is not None:
                selfc += abs(a - b) > 3
                continue
            for i, other in ((a, c.geom2), (b, c.geom1)):
                if i is not None and i < END_B_PIECES and other not in self._robot:
                    nm = m.geom(other).name
                    touch.add(nm.split("_0")[0] if nm.startswith("racket_col_") else nm)
        return {"self": int(selfc), "end_B_touch": sorted(touch)}

    def _clamp_B_string_gap(self):
        S, m, d = self.S, self.S.model, self.S.data
        jc = (d.xpos[S.jaw_body_ids["B"][0]] + d.xpos[S.jaw_body_ids["B"][1]]) / 2
        near = [g for g in self._sidx if np.linalg.norm(d.geom_xpos[g] - jc) < 0.06]
        ft, best = np.zeros(6), 0.06
        for a in self._cg["B"]:
            for b in near:
                best = min(best, mujoco.mj_geomDistance(m, d, a, b, 0.06, ft))
        return round(best * 1000, 2)

    def _tipA(self):
        """End A's tip beyond clamp A's jaws (mm), whichever end is active."""
        S = self.S
        a, e = S.active, S.end
        S.active, S.end = "A", "A"
        try:
            return self.tip_beyond_holder_mm()
        finally:
            S.active, S.end = a, e

    def _sample(self, label):
        S, d = self.S, self.S.data
        beyond = self._tipA()
        pB = S.string_points("A")[0]
        h9 = self.h["M09-head"]
        row = {"t": round(d.time, 3), "label": label,
               "end_A_to_M08_head_mm": round(self.at_hole_from_A("M08-head") * 1000, 2),
               "tip_beyond_clamp_A_jaws_mm": beyond,
               "end_B_out_of_M09_head_mm": round(float((pB - h9["entry"]) @ -h9["dir"]) * 1000, 1),
               "end_B_xyz_mm": [round(float(v) * 1000, 1) for v in pB],
               "fingers_N": {k: round(v, 1) for k, v in S.finger_string_contacts().items()},
               "clamp_contacts": self._contacts(),
               "clampB_lift_mm": round(float(d.qpos[S.model.jnt_qposadr[S.model.joint("tf7000_clampB_lift").id]]) * 1000, 1),
               "overlap_so_far_mm": round(max(0.0, -S.max_pen["value"]) * 1000, 3),
               "arm_joint_speed_max_rad_s": round(float(np.max(np.abs(d.qvel[S.arm.dadr]))), 3),
               "wrist_joint7_speed_rad_s": round(float(d.qvel[S.arm.dadr[6]]), 3),
               "robot_string_touches": len(S.string_hits)}
        if self._R_hold is not None:
            R = d.site_xmat[S.arm.site].reshape(3, 3)
            row["hand_turn_since_grasp_deg"] = round(math.degrees(math.acos(np.clip((np.trace(self._R_hold.T @ R) - 1) / 2, -1, 1))), 2)
        if d.time - self._last_dist >= DIST_EVERY_S - 1e-9:
            self._last_dist = d.time
            row["clamp_B_to_string_mm"] = self._clamp_B_string_gap()
        self._rows.append(row)
        # immediate stops
        for k in ("A", "B"):
            for grp in ("racket", "robot"):
                if grp in row["clamp_contacts"][k] and grp not in self._allowed[k]:
                    raise Failure(f"{label}: clamp {k} touches the {grp} ({row['clamp_contacts'][k][grp]})")
        # (2026-11-13, validation.py: an open clamp touching the string and the robot brushing loose string are minor
        #  contacts - logged, a stop only past 2 N / 1 N / 10 mm drag; before, any touch stopped the step)
        if self._R_hold is not None and row["hand_turn_since_grasp_deg"] > TURN_STOP_DEG:
            raise Failure(f"{label}: the hand turned {row['hand_turn_since_grasp_deg']} deg from its gripping orientation")
        if len(S.robot_hits) > self._robot_hits0:
            raise Failure(f"{label}: robot collision: {S.robot_hits[-1]['what']}")
        if self._rel is not None:
            self._release_watch_sample()
        pts = S.string_points("A")
        if self._reach is not None:
            self._reach.sample(d.time, pts)
        grip, active = self._grip_and_active(pts)
        fails = self._val.scan(d, d.time, SAMPLE_S, dict(S.closed), grip, active, pts)
        if fails:
            raise Failure(f"{label}: {fails[0]}")
        if abs(beyond - self._tip_ref) > TIP_STOP_MM:
            raise Failure(f"{label}: the tip moved {beyond - self._tip_ref:+.2f} mm in clamp A (> {TIP_STOP_MM} mm)")

    _R_hold = None
    _touch_stop = False
    _active_hole = None        # L2: the string between the grip and this hole is the section being worked

    def _grip_and_active(self, pts):
        """(piece at the fingers or None, active(i) or None): the grip = the piece nearest the pad if within 10 mm (as
        fc_run's robot-string bookkeeping); active = the pieces between the grip and _active_hole's outer end."""
        S = self.S
        n = len(pts) - 1
        dist = np.linalg.norm(pts[:n] - S.pad(), axis=1)
        k = int(np.argmin(dist))
        if dist[k] > 0.010:
            return None, None
        if self._active_hole is None:
            return k, None
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])   # from end B
        kh = int(np.clip(np.searchsorted(arc, arc[-1] - self.at_hole_from_A(self._active_hole)) - 1, 0, n - 1))
        lo, hi = min(k, kh), max(k, kh)
        return k, (lambda i: lo <= i <= hi)

    # ---- validation.py's rule changes inside the step L pull (tail_method.pull_tail) ---------------------------
    path_clear = 0.0           # loose string near the next pull path: logged per grip; the string-aware planner decides
    #                            (a stop only if it finds no path; before: a stop under 13 mm)

    def watch_tail(self, hole, label):
        """As before, but a released tail lying on the throat strip is a minor contact (logged, not a stop); its frame
        overlap is held to the general 0.625 mm limit (tail_method.TAIL_REST_MAX, set at the top)."""
        w = super().watch_tail(hole, label)
        w["on_the_throat_logged"] = w["on_the_throat"]
        w["on_the_throat"] = False
        return w

    # ---- Option 1 (user, 2026-11-13): no lay-aside in step L - release in place, wide open, lift 50 mm ---------
    # (first L2 run: the lay-aside, made for a free string end, carried the hand over the loop's return leg, which is
    #  anchored at clamp A, and pressed it into the throat)
    _option1 = False
    _skip_next_lift = False
    _rel = None

    def lay_tail_aside(self, hole, label):
        if not self._option1:
            return super().lay_tail_aside(hole, label)
        return "skipped (Option 1: released in place)"

    def release(self, label):
        if not (self._option1 and label.endswith("release to grasp again")):
            return super().release(label)
        S = self.S
        pts, lo, hi = self._loop_pieces()
        self._rel = {"t_release": round(S.data.time, 3), "lo": lo, "hi": hi, "z0": pts[lo:hi + 1, 2].copy(),
                     "z0_max_mm": round(float(pts[lo:hi + 1, 2].max()) * 1000, 1), "max_rise_mm": 0.0,
                     "max_z_mm": round(float(pts[lo:hi + 1, 2].max()) * 1000, 1), "hits0": len(S.string_hits)}
        super().release(label)
        wide = self.release_width(label) if self._retreat_active() else fc_run.WIDE_OPEN
        S.fingers(wide, f"{label}: open the fingers wide", 0.4)
        self.line(S.pad() + [0, 0, LIFT_UP], wide, f"{label}: lift the wide-open hand 50 mm straight up",
                  APPROACH_SPEED)
        S.fingers(OPEN, f"{label}: fingers back to the normal opening", 0.3)
        if self._retreat_active():
            self._rel["retreat"] = self.retreat(label)
        self._skip_next_lift = True             # pull_tail's own 30 mm lift that follows is replaced by the 50 mm above

    # ---- wider release (user-approved 2026-11-19, from L6 on) ------------------------------------------------------
    # L6 attempt 3 stopped in the release: the freed string recoiled into the open finger slot and 4.5 mm of the recoil
    # went across the 5.6 mm (fc_run.WIDE_OPEN) gap onto the right finger (5.09 N > 1 N). From L6 on the fingers open
    # RELEASE_WIDE (15 mm each) - planner-checked first (the arm pose is unchanged; the wide fingers must be
    # collision-free with the frame, the robot and the string, the string within 20 mm of the grip excepted), else the
    # next narrower width; none = stop. Analysis: diagnostics/release_L6/release_options.json (room 9.8 mm at 15 mm).
    RELEASE_WIDE = (0.015, 0.012, 0.010)

    def release_width(self, label):
        S, P = self.S, self.P
        q = S.data.qpos[S.arm.qadr].copy()
        P.sync(S, [S.pad()])
        tried = []
        for w in self.RELEASE_WIDE:
            hit = P.collision(q, w)
            tried.append({"width_per_finger_mm": round(w * 1000, 1), "planner": hit or "ok"})
            if hit is None:
                rec = {"t": round(S.data.time, 3), "chosen_mm": round(w * 1000, 1), "tried": tried}
                self.notes.setdefault("release_widths", []).append(rec)
                if self._rel is not None:
                    self._rel["release_width"] = rec
                print(f"    {label}: wide release {json.dumps(rec)}", flush=True)
                return w
        raise Failure(f"{label}: no collision-free wide release opening ({tried})")

    def line(self, target, finger, label, speed):
        if self._skip_next_lift and label.endswith(": lift"):
            self._skip_next_lift = False
            return None
        pulling = label.endswith("pull the tail out of M08-throat")
        if pulling and self._tracking():
            # string-tracking stroke: the same pad target, split so the wrist turns <= ROT_STEP_DEG per move and
            # the fingers end each move along the leg M08-throat entry -> pad
            res = None
            for p, rot in self.tracking_steps(self.S.pad(), np.asarray(target, float), self.rot[:, 0],
                                              self.h["M08-throat"]["entry"]):
                self.rot = rot
                res = super().line(p, finger, label, speed)
        else:
            res = super().line(target, finger, label, speed)
        if pulling and self._align_log is not None:
            self._stroke_monitor()
        return res

    # ---- stroke 2 (user, 2026-11-14): 0 deg heading / 20 deg rise, string-tracking fingers --------------------------
    STROKE2_RISE_DEG = 20.0
    _stroke2_tracking = False
    _cur_grip = 0
    _align_log = None

    def _tracking(self):
        return self._stroke2_tracking and self._cur_grip >= 2

    def grasp_rot(self, hole, so):
        rot = super().grasp_rot(hole, so)                  # tip_holder_test4's rule (logs the grasp)
        if not self._tracking():
            return rot
        chord = self.grasp_target(hole) - self.h[hole]["entry"]
        ch = self._chosen_line                              # picked by the reach check just before (reach_rules)
        if ch is None:
            ch = {"label": "hole axis (0 deg), rise 20 deg", "dir": line_dir(so, self.STROKE2_RISE_DEG)}
        self._pull_line = ch["dir"]
        self._tilt = -math.degrees(math.asin(float(ch["dir"][2])))
        self.grasp_log[-1]["stroke2"] = {
            "rule": "string-tracking: fingers along the string at the grasp, then along the leg hole -> hand",
            "fingers_rise_deg_at_grasp": round(math.degrees(math.asin(unit(chord)[2])), 1),
            "fingers_heading_off_hole_axis_deg_at_grasp": round(angle_deg([chord[0], chord[1], 0], [so[0], so[1], 0]), 1),
            "pull_line": ch["label"]}
        return rot_along(chord)

    STROKE_LINES = ((0.0, 20.0), (0.0, 30.0), (0.5, 20.0), (0.5, 30.0), (0.0, 10.0), (1.0, 20.0), (1.0, 30.0),
                    (-0.5, 20.0), (-0.5, 30.0), (0.0, 40.0))
    """Pull lines tried in this order (2026-11-14): (heading weight w, rise deg) - the heading is the hole axis turned
    toward the string at the grasp by w (0 = hole axis, 1 = the string's own heading, -0.5 = away from it)."""

    def stroke_candidates(self, so, chord):
        so_h, ch_h = unit([so[0], so[1], 0.0]), unit([chord[0], chord[1], 0.0])
        out = []
        for w, rise in self.STROKE_LINES:
            hz = unit((1 - w) * so_h + w * ch_h)
            out.append({"label": f"heading {math.degrees(math.atan2(np.cross(so_h, hz)[2], so_h @ hz)):+.0f} deg from the "
                                 f"hole axis, rise {rise:.0f} deg", "dir": line_dir(hz, rise)})
        if getattr(self, "_step_tag", "") in ("L2", "L3", "L4", "L5"):
            return out                                   # (validated strokes: unchanged candidate list)
        _, _, w_m07 = self._throat_frame()
        side = []
        for a, rise in self.SIDE_LINES:
            c, s_ = math.cos(math.radians(a)), math.sin(math.radians(a))
            hz = np.array([c * so_h[0] - s_ * so_h[1], s_ * so_h[0] + c * so_h[1], 0.0])
            d_ = line_dir(hz, rise)
            bend = angle_deg(d_, [so[0], so[1], so[2]])
            away = bool(hz @ w_m07 < 0)
            side.append((round(bend, 1), not away, {"label": f"sideways: heading {a:+d} deg ({'away from' if away else 'toward'} "
                                                             f"M07), rise {rise} deg", "dir": d_, "bend_at_M08_deg": round(bend, 1)}))
        side.sort(key=lambda x: (x[0], x[1]))
        return out + [x[2] for x in side]

    SIDE_LINES = [(a, r) for a in (-20, 20, -30, 30) for r in (20, 30, 40)]
    """Fixed sideways pull lines (user-approved 2026-11-16, from L6 on), tried after STROKE_LINES: heading a deg off the
    hole axis, rise r deg; ordered by the string's bend at M08-throat (pull line vs the hole axis), the side away from
    M07 (the loop's other leg) first. L6 stopped because the loop stands in the hole axis' vertical plane and every
    STROKE_LINES candidate came out at heading 0 deg."""

    def pull_guard(self, label, hole, force, arc0, rows):
        """tip_holder_test4's monitor (4 N / 1 mm slip / 1.5 mm tip, unchanged), then validation.feed_failure: the
        string must advance through M08 with the hand (jam / buckling), from this stroke's own rows."""
        super().pull_guard(label, hole, force, arc0, rows)
        mine = [x for x in rows if x["grip"] == rows[-1]["grip"] and "end_A_to_M08_head_mm" in x]
        if len(mine) >= 2:
            fed = (mine[-1]["end_A_to_M08_head_mm"] - mine[0]["end_A_to_M08_head_mm"]) / 1000
            why = V.feed_failure(mine[-1]["pulled_mm"] / 1000, fed)
            if why:
                self.guard["stopped_because"] = why
                raise Failure(f"{label}: {why}")

    def pull_dirs(self, hole, so, dup, stroke):
        if not self._tracking():
            return super().pull_dirs(hole, so, dup, stroke)
        x = self._pull_line
        self.grasp_log[-1]["stroke_mm"] = round(stroke * 1000)
        return x, x, stroke

    def _frame_gap(self):
        """Closest hand / finger to the racket frame now (m), physics model."""
        S, m, d = self.S, self.S.model, self.S.data
        if not hasattr(self, "_fg_geoms"):
            hb = {m.body(n).id for n in ("hand", "left_finger", "right_finger")}
            self._fg_geoms = ([g for g in range(m.ngeom) if m.geom_bodyid[g] in hb and (m.geom_contype[g] | m.geom_conaffinity[g])],
                              [g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col_")])
            self._fg_ft = np.zeros(6)
        best = 0.1
        for a in self._fg_geoms[0]:
            for b in self._fg_geoms[1]:
                if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) < 0.12:
                    best = min(best, mujoco.mj_geomDistance(m, d, a, b, 0.1, self._fg_ft))
        return best

    def _stroke_monitor(self):
        """After every pull move (measurement only): finger-vs-string angle, hand/finger-frame gap."""
        S = self.S
        ang = self.finger_string_angle()
        self._align_log.append({"grip": self._cur_grip, "t": round(S.data.time, 3),
                                "finger_vs_string_deg": None if ang is None else round(ang, 1),
                                "frame_gap_mm": round(self._frame_gap() * 1000, 2),
                                "end_A_to_M08_head_mm": round(self.at_hole_from_A("M08-head") * 1000, 1)})

    def _stroke_summary(self):
        out = {}
        for gi in sorted({x["grip"] for x in self._align_log or []}):
            rows = [x for x in self._align_log if x["grip"] == gi]
            angs = [x["finger_vs_string_deg"] for x in rows if x["finger_vs_string_deg"] is not None]
            out[f"grip {gi}"] = {"moves": len(rows), "finger_vs_string_deg_first": angs[:4],
                                 "finger_vs_string_deg_max": max(angs) if angs else None,
                                 "finger_vs_string_deg_median": float(np.median(angs)) if angs else None,
                                 "closest_hand_or_finger_to_frame_mm": min(x["frame_gap_mm"] for x in rows),
                                 "fed_through_M08_mm": round(rows[-1]["end_A_to_M08_head_mm"] - rows[0]["end_A_to_M08_head_mm"], 1)}
        return out

    def _loop_pieces(self):
        """String points (from end B) and the piece range of the loop outside the throat (M07-throat .. M08-throat)."""
        pts = self.S.string_points("A")
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        L = arc[-1]
        i8 = int(np.argmin(abs(arc - (L - self.at_hole_from_A("M08-throat")))))
        i7 = int(np.argmin(abs(arc - (L - self.at_hole_from_A("M07-throat")))))
        return pts, min(i7, i8), max(i7, i8)

    def _release_watch_sample(self):
        """Called from the monitor while a released loop is watched: how far the loop rises above where it was."""
        rel = self._rel
        z = self.S.string_points("A")[rel["lo"]:rel["hi"] + 1, 2]
        rel["max_rise_mm"] = round(max(rel["max_rise_mm"], float((z - rel["z0"]).max()) * 1000), 1)
        rel["max_z_mm"] = round(max(rel["max_z_mm"], float(z.max()) * 1000), 1)

    def _close_release_watch(self):
        rel, self._rel = self._rel, None
        if rel is None:
            return None
        return {k: v for k, v in rel.items() if k not in ("z0", "lo", "hi", "hits0")} | {
            "robot_string_touches_since_release": len(self.S.string_hits) - rel["hits0"],
            "watched_until_t": round(self.S.data.time, 3)}

    def _leg_separation(self):
        """Nearest other loop string to points 12-80 mm along the M08 leg from M08-throat (mm) - fingers need >= 13."""
        pts = self.S.string_points("A")[::-1]                       # from end A
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        a7, a8 = self.at_hole_from_A("M07-throat"), self.at_hole_from_A("M08-throat")
        sel = (arc > a7) & (arc < a8)
        loop, la = pts[sel], arc[sel]
        out = {}
        for s_ in (0.012, 0.020, 0.030, 0.040, 0.060, 0.080):
            p8 = pts[int(np.argmin(abs(arc - (a8 - s_))))]
            other = loop[la < a8 - s_ - 0.05]
            out[f"{round(s_ * 1000)}mm"] = round(float(np.min(np.linalg.norm(other - p8, axis=1))) * 1000, 1) if len(other) else None
        return {"loop_mm": round((a8 - a7) * 1000, 1), "M08_leg_to_other_loop_string_mm": out}

    def _between_grips(self, r):
        """pull_tail's hook before every grasp: reach-based settling for the grasp (validation.ReachSettle), the
        release watch (kept running through the settling), the legs' separation near M08-throat. The record is in
        _grip_log from the start and filled in finally, so it is kept if the settling check stops the run."""
        gi = self._grip_base + len(self._grip_log)              # strokes before this one (all of step L)
        self._cur_grip = gi + 1
        rec = {"grip": gi + 1, "t": round(self.S.data.time, 3)}
        self._grip_log.append(rec)
        tag = self._step_tag
        try:
            if self._retreat_active() and self.notes.get("hand_retreat_pending", True):
                rec["retreat"] = self.retreat(f"{tag} before {'re' if gi else ''}grasp {gi + 1}")
            if self._presettle_active():
                rec["presettle"] = self.presettle(f"{tag} before {'re' if gi else ''}grasp {gi + 1}")
            rec["settle"] = self.settle_reach(f"{tag} before {'re' if gi else ''}grasp {gi + 1}", rec)
        finally:
            rec["released_loop"] = self._close_release_watch()
            rec["legs"] = self._leg_separation()
            print(f"    {tag} before grasp {gi + 1}: {json.dumps({k: v for k, v in rec.items() if k not in ('settle', 'settle_rows')}, default=float)}",
                  flush=True)

    _grip_base = 0
    _step_tag = "L2"
    _chosen_line = None

    # ---- reach-based settling (user, 2026-11-13): judge what the next grasp and stroke need ----------------------
    _reach = None

    # ---- retreat away from the released loop (user-approved Option 1, 2026-11-16) ----------------------------------
    # L6 (after_L5) stopped before its grasp: after the wide release and the 50 mm lift the open hand was parked inside
    # the 1041 mm loop, the loop sprang up (92 mm) and came to rest against the fingers, and its swing range covered the
    # hand's own approach and every stroke. From RETREAT_FROM on, after the lift the open hand moves farther up and back
    # over M08-throat, out of the loop's lobe, before the reach-based settling; the next approach then comes down onto
    # the M08 leg from above. Planned before any motion (IK + collision with the string as obstacle, the loop's
    # predicted swing, and the next grasp's approach from the retreat pose); no safe candidate = stop.
    RETREAT_FROM = 6
    RETREAT_TARGETS = [(u, w, z) for z in (0.25, 0.23, 0.21, 0.27) for u in (0.06, 0.03, 0.10, 0.0)
                       for w in (0.0, -0.05, 0.05)]
    """Retreat pad positions in the M08-throat frame (m): u outward along the hole axis (the loop's lobe is at u 0.01 ..
    0.42 m), w toward M07-throat (the loop's other leg), z above M08-throat's entry (the loop swung up to 0.18 m in L5;
    the Panda reaches about 0.25-0.27 m above M08-throat here)."""
    RISE_ALLOW_MIN = 0.12        # predicted swing of the released loop: up to the larger of this and 1.3 x the last
    RISE_FACTOR = 1.3            # ... observed rise (L3 48, L4 40, L5 92 mm) above where each loop point is now
    SWEEP_CLEAR = 0.02           # the hand at the retreat pose stays this far from that predicted swing (exact geometry)

    # ---- pre-settling: let the released loop's large motion subside first (user-approved Option 1, 2026-11-19) -------
    # L7 (after_L6) stopped at the reach-based settling check: the 1,192 mm loop was still swinging after the 10 s window
    # (near grasp 5.43 mm/s > 5) - it had decayed 35 -> 9 mm/s RMS in 16 s and was re-excited by a frame contact. From
    # PRESETTLE_FROM on (not LC), after the retreat the robot holds still while the loop's motion is watched; the
    # unchanged settle_reach (5 mm/s near the grasp, PATH_MARGIN clearances, SETTLE_MAX_S 10 s) starts once the loop
    # pieces' RMS speed (worst 0.25 s interval of each 1 s) is <= V.ZONE_SPEED in PRESETTLE_CHECKS checks in a row, or
    # after PRESETTLE_MAX_S at the latest (bounded - the 10 s check then decides; a failure there stops the run).
    PRESETTLE_FROM = 7
    PRESETTLE_SUB = 0.25
    PRESETTLE_CHECKS = 2
    PRESETTLE_MAX_S = 30.0

    def _presettle_active(self):
        tag = getattr(self, "_step_tag", "L2")
        return tag.startswith("L") and tag[1:].isdigit() and int(tag[1:]) >= self.PRESETTLE_FROM

    def _loop_mask(self, pts):
        arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        arcA = arcB[-1] - arcB
        return (arcA > self.at_hole_from_A("M07-throat") + 0.02) & (arcA < self.at_hole_from_A("M08-throat") - 0.02)

    def presettle(self, label):
        S = self.S
        t0 = S.data.time
        S.mark(f"{label}: pre-settling - robot still, waiting for the loop's large motion to subside")
        rows, okrun = [], 0
        prev = S.string_points("A").copy()
        while True:
            worst, fastest = 0.0, 0.0
            for _ in range(int(round(1.0 / self.PRESETTLE_SUB))):
                S.wait(self.PRESETTLE_SUB, f"{label}: pre-settling")
                p = S.string_points("A").copy()
                lm = self._loop_mask(p)
                sp = np.linalg.norm(p - prev, axis=1) / self.PRESETTLE_SUB
                worst = max(worst, float(np.sqrt((sp[lm] ** 2).mean())))
                fastest = max(fastest, float(sp[lm].max()))
                prev = p
            okrun = okrun + 1 if worst <= V.ZONE_SPEED else 0
            row = {"t": round(S.data.time, 3), "loop_rms_mm_s": round(worst * 1000, 2),
                   "loop_fastest_mm_s": round(fastest * 1000, 1), "ok": worst <= V.ZONE_SPEED}
            rows.append(row)
            print(f"    {label} pre-settle t={row['t']}: loop RMS {row['loop_rms_mm_s']} mm/s, fastest "
                  f"{row['loop_fastest_mm_s']} mm/s{'' if row['ok'] else ' (still moving)'}", flush=True)
            if okrun >= self.PRESETTLE_CHECKS:
                out = {"waited_s": round(S.data.time - t0, 2), "ended": "loop motion subsided", "rows": rows}
                break
            if S.data.time - t0 >= self.PRESETTLE_MAX_S - 1e-9:
                out = {"waited_s": round(S.data.time - t0, 2),
                       "ended": f"cap {self.PRESETTLE_MAX_S:.0f} s reached - the 10 s check decides", "rows": rows}
                break
        short = {k: v for k, v in out.items() if k != "rows"}
        print(f"    {label}: pre-settle done {json.dumps(short)}", flush=True)
        self.notes.setdefault("presettle", []).append({"label": label, "t0": round(t0, 3)} | short)
        return out

    def _retreat_active(self):
        tag = getattr(self, "_step_tag", "L2")
        return tag.startswith("L") and tag[1:].isdigit() and int(tag[1:]) >= self.RETREAT_FROM

    def _throat_frame(self):
        h8, h7 = self.h["M08-throat"], self.h["M07-throat"]
        e8, so = h8["entry"], -h8["dir"]
        u = unit([so[0], so[1], 0.0])
        w = np.cross([0, 0, 1.0], u)
        if (h7["entry"] - e8) @ w < 0:
            w = -w
        return e8, u, w

    def _loop_rise(self):
        last = 0.0
        for e in reversed(self.log):
            r = e.get("option1_last_release") or {}
            if r.get("max_rise_mm") is not None:
                last = r["max_rise_mm"] / 1000
                break
        if self._rel and self._rel.get("max_rise_mm"):
            last = max(last, self._rel["max_rise_mm"] / 1000)
        return max(self.RISE_ALLOW_MIN, self.RISE_FACTOR * last)

    def _swing_gap(self, qs, rise):
        """Smallest gap (m, exact robot collision geometry along qs) to the loop raised by every 10 mm from 0 to rise
        above where it is now (the loop's predicted swing), and where."""
        pts, lo, hi = self._loop_pieces()
        sel = np.zeros(len(pts), bool)
        sel[lo:hi + 1] = True
        best, where = 1.0, None
        for dz in np.arange(0.0, rise + 1e-9, 0.01):
            gap, wh = self._envelope_gap(qs, OPEN, pts + [0, 0, dz], np.zeros(len(pts)), sel)
            if gap is not None and gap < best:
                best, where = gap, (wh, round(dz * 1000))
        return best, where

    def plan_retreat(self):
        """Planner only (nothing moves). The first RETREAT_TARGETS candidate for which: the two moves (straight up
        from the parked pad, then straight to the target, the hand's orientation kept) are IK-feasible and
        collision-free with the string as it is now; the second move keeps PATH_MARGIN from the whole string as it is
        now; the retreat pose clears the loop's predicted swing by SWEEP_CLEAR; and from the retreat pose the next
        grasp's approach and a stroke are planned, the approach keeping PATH_MARGIN from the string as it is now."""
        S, P = self.S, self.P
        q0 = S.data.qpos[S.arm.qadr].copy()
        p0 = S.pad()
        rot = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
        e8, u, w = self._throat_frame()
        rise = self._loop_rise()
        pts = S.string_points("A")
        everything = np.ones(len(pts), bool)
        tried = []
        for du, dw, dz in self.RETREAT_TARGETS:
            tgt = e8 + u * du + w * dw + np.array([0, 0, dz])
            row = {"target_mm (u, w, z from M08-throat)": [round(du * 1000), round(dw * 1000), round(dz * 1000)]}
            tried.append(row)
            up = np.array([p0[0], p0[1], max(p0[2], tgt[2])])
            try:
                P.sync(S, [p0])
                qs1 = P.line(q0, up, rot, OPEN, "retreat check: straight up")
                P.sync(S, [p0])
                qs2 = P.line(qs1[-1], tgt, rot, OPEN, "retreat check: over M08-throat")
            except Failure as e:
                row["planner"] = str(e)
                continue
            row["planner"] = "ok"
            g2, w2 = self._envelope_gap(qs2, OPEN, pts, np.zeros(len(pts)), everything)
            row["move2_gap_to_string_now_mm"], row["move2_nearest"] = round(g2 * 1000, 1), w2
            if g2 < V.PATH_MARGIN:
                continue
            gs, ws = self._swing_gap(qs2[-1:], rise)
            row["pose_gap_to_predicted_swing_mm"], row["pose_nearest (geom, piece), rise mm"] = round(gs * 1000, 1), ws
            if gs < self.SWEEP_CLEAR:
                continue
            g1, w1 = self._envelope_gap(qs1, OPEN, pts, np.zeros(len(pts)), everything)
            row["move1_gap_to_string_now_mm"] = round(g1 * 1000, 1)
            saved = (len(self.grasp_log or []), self._chosen_line)
            try:
                plan = self._next_grasp_plan(q_from=qs2[-1])
            except Failure as e:
                row["reapproach"] = f"not planned: {e}"
                continue
            finally:
                if self.grasp_log is not None:
                    del self.grasp_log[saved[0]:]
                self._chosen_line = saved[1]
            g = plan["g"]
            free = np.linalg.norm(pts - g, axis=1) > V.GRASP_R
            gap, where = self._envelope_gap(plan["approach"], OPEN, pts, np.zeros(len(pts)), free)
            row["reapproach_gap_to_string_now_mm"] = None if gap is None else round(gap * 1000, 1)
            row["reapproach_nearest"] = where
            row["stroke_planned"] = plan["pull"] is not None
            if (gap is not None and gap < V.PATH_MARGIN) or plan["pull"] is None:
                continue
            row["chosen"] = True
            return {"ok": True, "rot": rot, "targets": [up, tgt], "rise_allowed_mm": round(rise * 1000),
                    "chosen": row, "tried": tried}
        return {"ok": False, "rise_allowed_mm": round(rise * 1000), "tried": tried}

    def retreat(self, label):
        """Plan the retreat (plan_retreat), then execute it at APPROACH_SPEED (re-planned by the run's own line(),
        string as obstacle); stop if there is no safe retreat."""
        S = self.S
        t0, hits0 = S.data.time, len(S.string_hits)
        plan = self.plan_retreat()
        rec = {"t": round(t0, 3), "pad_before_mm": [round(float(v) * 1000, 1) for v in S.pad()],
               "rise_allowed_mm": plan["rise_allowed_mm"], "candidates_tried": len(plan["tried"]),
               "chosen": plan.get("chosen")}
        print(f"    {label}: retreat plan {json.dumps(rec, default=float)}", flush=True)
        if not plan["ok"]:
            rec["tried"] = plan["tried"]
            self.notes.setdefault("retreats", []).append(rec)
            raise Failure(f"{label}: no safe retreat from the released loop ({len(plan['tried'])} candidates tried; "
                          f"first: {plan['tried'][:2]})")
        self.rot = plan["rot"]
        up, tgt = plan["targets"]
        S.mark(f"{label}: retreat - up and back over M08-throat, away from the loop")
        if up[2] > S.pad()[2] + 1e-4:
            self.line(up, OPEN, f"{label}: retreat - straight up out of the loop", APPROACH_SPEED)
        self.line(tgt, OPEN, f"{label}: retreat - over M08-throat", APPROACH_SPEED)
        rec["pad_after_mm"] = [round(float(v) * 1000, 1) for v in S.pad()]
        rec["robot_string_touches_during_retreat"] = S.string_hits[hits0:]
        rec["s"] = round(S.data.time - t0, 2)
        print(f"    {label}: retreat done {json.dumps({k: rec[k] for k in ('pad_after_mm', 'robot_string_touches_during_retreat', 's')}, default=float)}",
              flush=True)
        self.notes["hand_retreat_pending"] = False
        self.notes.setdefault("retreats", []).append(rec)
        return rec

    def _next_grasp_plan(self, hole="M08-throat", q_from=None):
        """The hand's planned way for the next grasp and stroke from the string as it is NOW, with the calls
        pull_tail makes (grasp_rot, grasp_target in the arc window, grasp_string_near's 60 mm approach, pull_dirs;
        the planner's goto/line with the string as obstacle as the run plans them). Nothing is executed; the grasp
        logs these calls write are restored."""
        S, P, h = self.S, self.P, self.h[hole]
        so = -h["dir"]
        up = math.radians(tail_method.TAIL_UP_DEG)
        dup = so * math.cos(up) + np.array([0, 0, math.sin(up)])
        saved = (len(self.grasp_log or []), getattr(self, "_pull_line", None), getattr(self, "_tilt", None),
                 dict(getattr(self, "last_grasp", {}) or {}))
        try:
            rot = self.grasp_rot(hole, so)
            S.arc_window = S.arc_from_tip(h["entry"])[0] + 0.03
            try:
                g = self.grasp_target(hole)
                g = S.point_at_distance_from_tip(S.arc_from_tip(g)[0])
            finally:
                S.arc_window = None
            info = dict(getattr(self, "last_grasp", {}) or {})
            tail0 = S.arc_from_tip(h["entry"])[0]
            stroke = tail_method.FIRST_STROKE if tail0 < tail_method.FIRST_TAIL else tail_method.TAIL_STROKE
            _, pd, stroke = self.pull_dirs(hole, so, dup, stroke)
        finally:
            if self.grasp_log is not None:
                del self.grasp_log[saved[0]:]
            self._pull_line, self._tilt, self.last_grasp = saved[1], saved[2], saved[3]
        q0 = S.data.qpos[S.arm.qadr].copy() if q_from is None else np.asarray(q_from, float).copy()
        above = g + [0, 0, 0.06]
        P.sync(S, [S.pad() if q_from is None else P.arm.fk(q0)[0], above])
        p1 = [q for _, qs in P.goto(q0, above, rot, OPEN, "check: to above the grasp") for q in qs]
        P.sync(S, [above, g])
        p2 = P.line(p1[-1], g, rot, OPEN, "check: down beside the string")
        a_g = S.arc_from_A(g)[0]
        place_strings(self, lambda s_: s_ >= a_g - HELD_MARGIN)            # as the string-aware plan while holding
        cands = []
        if self._tracking():
            # every candidate pull line, string-tracking fingers; reach_rules picks the first that is planned AND
            # keeps the moving string's range PATH_MARGIN away (2026-11-14: try alternatives before stopping)
            for c in self.stroke_candidates(so, g - h["entry"]):
                place_strings(self, lambda s_: s_ >= a_g - HELD_MARGIN)
                try:
                    c["path"] = self.plan_tracking_stroke(p2[-1], g, h["entry"], c["dir"], stroke, CLOSED_PLAN,
                                                          "check: the stroke")
                    c["problem"] = None
                except Failure as e:
                    c["path"], c["problem"] = None, str(e)
                cands.append(c)
                if c["path"] is not None:
                    if self._cand_accept is None:
                        break
                    c["gap"] = self._cand_accept(c["path"], g, a_g)
                    if c["gap"][0] is None or c["gap"][0] >= V.PATH_MARGIN:
                        break
            first = next((c for c in cands if c["path"] is not None), cands[0])
            p3, problem, pd = first["path"], first["problem"], first["dir"]
        else:
            try:
                p3 = P.line(p2[-1], g + pd * stroke, rot, CLOSED_PLAN, "check: the stroke")
                problem = None
            except Failure as e:
                p3, problem = None, str(e)
        return {"g": g, "a_g": a_g, "stroke": stroke, "pull_dir": pd, "approach": [q0] + p1 + p2, "pull": p3,
                "pull_problem": problem, "grasp": info, "candidates": cands}

    _cand_accept = None          # set by reach_rules: path, g, a_g -> (gap to the moving string's range, nearest)

    # ---- string-tracking stroke (2026-11-14): pad on a straight line, the fingers follow the leg hole -> hand ----
    def tracking_steps(self, p_from, p_to, x_from, entry):
        """Pad targets and hand orientations from p_from to p_to: each <= tail_step long and <= ROT_STEP_DEG of
        wrist turn; the fingers end each move along the leg entry -> pad."""
        out, p, x = [], np.asarray(p_from, float), unit(x_from)
        while True:
            rest = p_to - p
            n = float(np.linalg.norm(rest))
            if n < 1e-6:
                return out
            stepl = min(self.tail_step, n)
            while True:
                qp = p + rest / n * stepl
                xq = unit(qp - entry)
                if angle_deg(x, xq) <= ROT_STEP_DEG + 1e-9 or stepl <= 2e-4:
                    break
                stepl /= 2
            out.append((qp, rot_along(xq)))
            p, x = qp, xq

    def plan_tracking_stroke(self, q_start, g, entry, dirn, stroke, finger, label):
        """Planner joint path for a string-tracking stroke from the grasp at g (nothing executed)."""
        path, qc = [], q_start
        for p, rot in self.tracking_steps(g, g + dirn * stroke, g - entry, entry):
            qs = self.P.line(qc, p, rot, finger, label)
            path += qs
            qc = qs[-1]
        return path

    def finger_string_angle(self, hole="M08-throat"):
        """Angle (deg) between the fingers' V-groove line (hand x) and the string leaving the grip toward the hole
        (from LEG_OFF beyond the grip point to the hole); None if less than 2 x LEG_OFF of string is out."""
        S = self.S
        pts = S.string_points("A")[::-1]                     # from end A
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        a_g = S.arc_from_A(S.pad())[0]
        a_h = self.at_hole_from_A(hole)
        if a_h - a_g < 2 * LEG_OFF:
            return None
        at = lambda a: np.array([np.interp(a, arc, pts[:, i]) for i in range(3)])   # noqa: E731
        x = S.data.site_xmat[S.arm.site].reshape(3, 3)[:, 0]
        return angle_deg(x, at(a_g + LEG_OFF) - at(a_h))

    @staticmethod
    def _dense(path, step=0.004):
        """Joint path refined to <= step rad per joint between checked poses (the planner's step with string)."""
        out = [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            n = max(1, int(math.ceil(np.max(np.abs(b - a)) / step)))
            out += [a + (b - a) * u for u in np.linspace(0, 1, n + 1)[1:]]
        return out

    def _envelope_gap(self, path, finger, centre, rad, sel):
        """Smallest gap (m) between the robot's collision geometry along `path` and the observed range of the
        selected moving string (piece pairs: capsules through the range centres, radius string + range), and
        where. The planner model's string capsules are borrowed and restored."""
        P = self.P
        m, cd = P.model, P.cdata
        a, b = centre[0:-2:2], centre[2::2]
        rr = np.maximum(np.maximum(rad[0:-2:2], rad[1:-1:2]), rad[2::2])
        pairs = np.nonzero(sel[0:-2:2] | sel[1:-1:2] | sel[2::2])[0]
        if not len(pairs):
            return None, None
        if not hasattr(self, "_robot_cg"):
            self._robot_cg = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot
                                       and (m.geom_contype[g] | m.geom_conaffinity[g])])
        caps = P.caps[:len(pairs)]
        keep = (m.geom_pos[caps].copy(), m.geom_quat[caps].copy(), m.geom_size[caps].copy(), m.geom_rbound[caps].copy())
        P.sync(self.S)                                                      # no string capsules in the way
        try:
            for g, k in zip(caps, pairs):
                v = b[k] - a[k]
                L = float(np.linalg.norm(v))
                m.geom_pos[g] = (a[k] + b[k]) / 2
                qq = np.zeros(4)
                mujoco.mju_quatZ2Vec(qq, v / L if L > 1e-9 else np.array([0, 0, 1.0]))
                m.geom_quat[g] = qq
                m.geom_size[g][:2] = [scene_fc.STRING_R + rr[k], max(L / 2, 1e-4)]
                m.geom_rbound[g] = m.geom_size[g][0] + m.geom_size[g][1]
            cc, crb = m.geom_pos[caps], m.geom_rbound[caps]
            best, where, ft = 1.0, None, np.zeros(6)
            for q in self._dense(path):
                cd.qpos[:] = P.template
                cd.qpos[P.arm.qadr] = q
                cd.qpos[P.arm.fadr] = finger
                mujoco.mj_kinematics(m, cd)
                gx, grb = cd.geom_xpos[self._robot_cg], m.geom_rbound[self._robot_cg]
                near = np.linalg.norm(gx[:, None] - cc[None], axis=2) - grb[:, None] - crb[None] < best
                for i, j in zip(*np.nonzero(near)):
                    dist = mujoco.mj_geomDistance(m, cd, int(self._robot_cg[i]), int(caps[j]), best, ft)
                    if dist < best:
                        best, where = dist, (m.body(m.geom_bodyid[self._robot_cg[i]]).name, int(2 * pairs[j]))
            return best, where
        finally:
            m.geom_pos[caps], m.geom_quat[caps], m.geom_size[caps], m.geom_rbound[caps] = keep
            P.strings_on = 0

    def reach_rules(self, rs):
        """One reach-based settling check (validation.ReachSettle) on the state now."""
        S, d = self.S, self.S.data
        row = {"t": round(d.time, 3)} | rs.energy(d, d.time)
        centre, rad, vmax, vrec = rs.envelope()
        pts = S.string_points("A")

        def accept(path, g_, a_g_):
            ng = np.linalg.norm(pts - g_, axis=1) <= V.GRASP_R
            mv = (vmax >= V.ZONE_SPEED) & ~ng
            aB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            aA = aB[-1] - aB
            hd = (aA >= a_g_ - HELD_MARGIN) & (aA <= self.at_hole_from_A("M08-throat") + 0.005)
            return self._envelope_gap(path, CLOSED_PLAN, centre, rad, mv & ~hd)

        self._cand_accept = accept
        try:
            plan = self._next_grasp_plan()
        except Failure as e:
            row.update(ok=False, why=f"no plan for the next grasp now: {e}")
            return row
        finally:
            self._cand_accept = None
        g = plan["g"]
        near_g = np.linalg.norm(pts - g, axis=1) <= V.GRASP_R
        gz = float(vrec[near_g].max()) if near_g.any() else 0.0
        moving = (vmax >= V.ZONE_SPEED) & ~near_g
        arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        arcA = arcB[-1] - arcB
        # moves with the hand during the stroke: the grasped leg from HELD_MARGIN behind the grip to M08-throat
        held = (arcA >= plan["a_g"] - HELD_MARGIN) & (arcA <= self.at_hole_from_A("M08-throat") + 0.005)
        gap1, w1 = self._envelope_gap(plan["approach"], OPEN, centre, rad, moving)
        gap2, w2 = (None, None) if plan["pull"] is None else \
            self._envelope_gap(plan["pull"], CLOSED_PLAN, centre, rad, moving & ~held)
        if plan.get("candidates"):
            # the first candidate the planner accepts whose stroke keeps the moving string's range PATH_MARGIN away
            tried, chosen = [], None
            for c in plan["candidates"]:
                if c["path"] is None:
                    tried.append({"line": c["label"], "planner": c["problem"]})
                    continue
                gc, wc = c.get("gap") or self._envelope_gap(c["path"], CLOSED_PLAN, centre, rad, moving & ~held)
                tried.append({"line": c["label"], "planner": "accepted",
                              "stroke_gap_to_moving_range_mm": None if gc is None else round(gc * 1000, 1)})
                if gc is None or gc >= V.PATH_MARGIN:
                    chosen, gap2, w2 = c, gc, wc
                    break
            row["pull_line_candidates_tried"] = tried
            if chosen is not None:
                plan["pull"], plan["pull_problem"], plan["pull_dir"] = chosen["path"], None, chosen["dir"]
                self._chosen_line = {"label": chosen["label"], "dir": chosen["dir"]}
                row["pull_line_chosen"] = chosen["label"]
            elif all(c["path"] is None for c in plan["candidates"]):
                plan["pull_problem"] = f"no candidate pull line accepted ({len(tried)} tried)"
        row.update({
            "grasp_point_mm": [round(float(x) * 1000, 1) for x in g], "grasp": plan["grasp"],
            "stroke_mm": round(plan["stroke"] * 1000), "pull_dir": [round(float(x), 3) for x in plan["pull_dir"]],
            "near_grasp_points": int(near_g.sum()), "near_grasp_max_mm_s": round(gz * 1000, 2),
            "near_grasp_ok": gz < V.ZONE_SPEED,
            "moving_points_elsewhere": int(moving.sum()),
            "moving_max_range_mm": round(float(rad[moving].max()) * 2000, 1) if moving.any() else 0.0,
            "fastest_elsewhere_mm_s": round(float(vmax[~near_g].max()) * 1000, 2),
            "approach_gap_to_moving_range_mm": None if gap1 is None else round(gap1 * 1000, 1), "approach_nearest": w1,
            "stroke_gap_to_moving_range_mm": None if gap2 is None else round(gap2 * 1000, 1), "stroke_nearest": w2,
            "window_s": round(rs.t[-1] - rs.t[0], 2) if rs.t else 0.0})
        path_ok = all(x is None or x >= V.PATH_MARGIN for x in (gap1, gap2))
        row["path_ok"] = path_ok
        row["stroke_planner_problem"] = plan["pull_problem"]
        row["ok"] = bool(row["near_grasp_ok"] and path_ok and plan["pull_problem"] is None)
        if not row["ok"]:
            row["why"] = (f"the planner refuses the next stroke: {plan['pull_problem']}" if plan["pull_problem"] else
                          "string near the grasp point moving " + f"{gz * 1000:.2f} mm/s" if not row["near_grasp_ok"] else
                          f"moving string's range within {min(x for x in (gap1, gap2) if x is not None) * 1000:.1f} mm of "
                          f"the planned hand path (needs {V.PATH_MARGIN * 1000:.0f} mm)")
        return row

    def settle_reach(self, label, rec=None):
        """Wait SETTLE_DT at a time until reach_rules passes SETTLE_CHECKS times in a row (and >= SETTLE_MIN_S); stop at
        SETTLE_MAX_S or on a kinetic-energy jump. The rows go into rec['settle_rows'] as they come (kept on a stop)."""
        S = self.S
        rs = V.ReachSettle(self._val)
        rows = rec.setdefault("settle_rows", []) if rec is not None else []
        t0, okrun = S.data.time, 0
        rs.energy(S.data, t0)
        rs.sample(t0, S.string_points("A"))
        S.mark(f"{label}: reach-based settling check")
        self._reach = rs
        try:
            while True:
                S.wait(V.SETTLE_DT, f"{label}: settling")
                row = self.reach_rules(rs)
                rows.append(row)
                print(f"    {label} settle t={row['t']}: near grasp {row.get('near_grasp_max_mm_s')} mm/s "
                      f"({row.get('near_grasp_points')} pts), moving elsewhere {row.get('moving_points_elsewhere')} pts "
                      f"(range up to {row.get('moving_max_range_mm')} mm), gap approach {row.get('approach_gap_to_moving_range_mm')} "
                      f"/ stroke {row.get('stroke_gap_to_moving_range_mm')} mm, KE ratio {row['kinetic_vs_previous_3s_max']}"
                      f"{'' if row['ok'] else '  NOT OK: ' + row['why']}", flush=True)
                if row["energy_rising"]:
                    raise Failure(f"{label}: kinetic energy jumped {row['kinetic_vs_previous_3s_max']}x with nothing driving "
                                  f"the string (numerical?)")
                okrun = okrun + 1 if row["ok"] else 0
                if okrun >= V.SETTLE_CHECKS and S.data.time - t0 >= V.SETTLE_MIN_S - 1e-9:
                    return {"settled_after_s": round(S.data.time - t0, 1), "last": row}
                if S.data.time - t0 >= V.SETTLE_MAX_S - 1e-9:
                    raise Failure(f"{label}: not ready for the next grasp after {V.SETTLE_MAX_S:.0f} s ({row['why']})")
        finally:
            self._reach = None

    def L2_zones(self):
        """validation.py's active zone for step L's pulls: M08-throat and M08-head (string drawn through both), the
        hand's way from where it is to M08-throat, the strokes (10 mm along the hole, then TAIL_UP_DEG up), the
        lay-aside."""
        h = self.h
        ht, hh = h["M08-throat"], h["M08-head"]
        so = -ht["dir"]
        up = math.radians(tail_method.TAIL_UP_DEG)
        dup = so * math.cos(up) + np.array([0, 0, math.sin(up)])
        lay = tail_method.LAY_DIR[0] * np.array([1.0, 0, 0]) + tail_method.LAY_DIR[1] * so + np.array([0, 0, tail_method.LAY_DIR[2]])
        lay /= np.linalg.norm(lay)
        g = ht["entry"] + so * 0.024
        return [(ht["entry"], ht["entry"], V.ZONE_R), (hh["entry"], hh["entry"], V.ZONE_R),
                (self.S.pad().copy(), ht["entry"] + [0, 0, 0.06], V.ZONE_R),
                (g, g + so * 0.010 + dup * GRIPS * tail_method.TAIL_STROKE, V.ZONE_R),
                (ht["entry"], ht["entry"] + lay * 0.35, V.ZONE_R)]

    def settle_local(self, label, zones):
        """validation.py's local settling: wait SETTLE_DT at a time until the active zone is quiet SETTLE_CHECKS times
        in a row (and >= SETTLE_MIN_S); stop at SETTLE_MAX_S or on a kinetic-energy jump."""
        S = self.S
        st = V.LocalSettle(self._val, zones)
        t0, okrun, rows = S.data.time, 0, []
        st.check(S.data, S.data.time, S.string_points("A"))
        S.mark(f"{label}: local settling check")
        while True:
            S.wait(V.SETTLE_DT, f"{label}: local settling")
            row = st.check(S.data, S.data.time, S.string_points("A"))
            rows.append(row)
            print(f"    {label} settle t={row['t']}: zone {row['zone_max_mm_s']} mm/s ({row['zone_pieces']} pieces), "
                  f"elsewhere {row['elsewhere_max_mm_s']} mm/s, moving string to robot {row['moving_string_to_robot_min_mm']} mm, "
                  f"KE ratio {row['kinetic_vs_previous_3s_max']}", flush=True)
            if row["energy_rising"]:
                self.partial["local_settle"] = {"rows": rows}
                raise Failure(f"{label}: kinetic energy jumped {row['kinetic_vs_previous_3s_max']}x with nothing driving "
                              f"the string (numerical?)")
            okrun = okrun + 1 if row["zone_ok"] and row["robot_ok"] else 0
            if okrun >= V.SETTLE_CHECKS and S.data.time - t0 >= V.SETTLE_MIN_S - 1e-9:
                return {"settled_after_s": round(S.data.time - t0, 1), "rows": rows}
            if S.data.time - t0 >= V.SETTLE_MAX_S - 1e-9:
                self.partial["local_settle"] = {"rows": rows}
                raise Failure(f"{label}: the active zone is not quiet after {V.SETTLE_MAX_S:.0f} s "
                              f"(zone {row['zone_max_mm_s']} mm/s, limit {V.ZONE_SPEED * 1000:.0f} mm/s)")

    def _watched(self, fn, clamp_B_free):
        S = self.S
        if not hasattr(self, "_sidx"):
            self._watch_setup()
        self._touches0 = len(S.string_hits)
        self._robot_hits0 = len(S.robot_hits)
        self._val = V.Validator(S.model, S.robot, S.finger_geoms["left"] | S.finger_geoms["right"], getattr(S, "base", None))
        self._rows, self._last_dist = [], -1.0
        self._clamp_B_free = clamp_B_free
        self._tip_ref = self._tipA()
        c0 = self._contacts()
        self._allowed = {k: set(c0[k]) & {"racket", "robot"} for k in ("A", "B")}   # resting contacts at the start
        step0, last = S.step, [-1.0]

        def step(label):
            step0(label)
            if S.data.time - last[0] >= SAMPLE_S - 1e-9:
                last[0] = S.data.time
                self._sample(label)
        S.step = step
        try:
            return fn()
        finally:
            S.step = step0
            rows = self._rows
            r = self.partial
            r["validation"] = self._val.summary()
            r["monitor_every_s"] = SAMPLE_S
            r["monitor"] = rows[::5] + rows[-1:]
            if rows:
                r["monitor_summary"] = {
                    "samples": len(rows),
                    "end_A_to_M08_head_mm_first_last": [rows[0]["end_A_to_M08_head_mm"], rows[-1]["end_A_to_M08_head_mm"]],
                    "tip_beyond_clamp_A_jaws_mm_min_max": [min(x["tip_beyond_clamp_A_jaws_mm"] for x in rows),
                                                          max(x["tip_beyond_clamp_A_jaws_mm"] for x in rows)],
                    "clamp_A_touched": sorted({g for x in rows for g in x["clamp_contacts"]["A"]}),
                    "clamp_B_touched": sorted({g for x in rows for g in x["clamp_contacts"]["B"]}),
                    "clamp_B_to_string_min_mm": min((x["clamp_B_to_string_mm"] for x in rows if "clamp_B_to_string_mm" in x),
                                                    default=None),
                    "overlap_max_mm": max(x["overlap_so_far_mm"] for x in rows),
                    "arm_joint_speed_max_rad_s": max(x["arm_joint_speed_max_rad_s"] for x in rows),
                    "wrist_joint7_speed_max_abs_rad_s": max(abs(x["wrist_joint7_speed_rad_s"]) for x in rows),
                    "hand_turn_since_grasp_max_deg": max((x.get("hand_turn_since_grasp_deg", 0.0) for x in rows), default=None),
                    "robot_string_touches_first_last": [rows[0]["robot_string_touches"], rows[-1]["robot_string_touches"]]}

    # ---- Test 1 ---------------------------------------------------------------------------------------------------
    def _end_B_grasp(self):
        """First point on end B's string outside M09-head, >= 13 mm from other string, that the planner reaches."""
        S, P = self.S, self.P
        h9 = self.h["M09-head"]
        out = -h9["dir"]
        pts = S.string_points("A")                                       # from end B
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        refused = []
        for s in np.arange(0.060, 0.400, 0.004):
            i = int(np.argmin(abs(arc - s)))
            p = pts[i]
            if float((p - h9["entry"]) @ out) < 0.008:
                continue
            dmin = float(np.min(np.linalg.norm(pts[np.abs(arc - s) > THT0.OWN_ARC] - p, axis=1)))
            if dmin < THT0.FINGER_CLEAR:
                continue
            t = pts[min(i + 2, len(pts) - 1)] - pts[max(i - 2, 0)]
            t /= np.linalg.norm(t)
            hz = np.array([t[0], t[1], 0.0])
            hz = hz / np.linalg.norm(hz) if np.linalg.norm(hz) > 0.2 else out.copy()
            slope = math.degrees(math.asin(np.clip(-t[2], -1, 1)))
            rot = TT.T2.tilted_rot(hz, float(np.clip(slope, -40.0, 40.0)))[0]
            try:
                P.sync(S, [S.pad(), p + [0, 0, 0.06]])
                q = [q for _, qs in P.goto(S.q_cmd, p + [0, 0, 0.06], rot, OPEN, "probe") for q in qs][-1]
                P.sync(S, [S.pad(), p])
                P.line(q, p, rot, OPEN, "probe")
            except Failure as e:
                refused.append(f"{round(s * 1000)} mm from end B: {e}")
                continue
            return p, rot, {"grasp_from_end_B_mm": round(s * 1000), "outside_M09_head_mm": round(float((p - h9["entry"]) @ out) * 1000, 1),
                            "clearance_to_other_string_mm": round(dmin * 1000, 1), "string_slope_down_deg": round(slope, 1),
                            "closer_points_refused_by_the_planner": refused}
        raise Failure(f"no reachable grasp point on end B outside M09-head ({refused[-3:]})")

    def k1a(self):
        S = self.S
        self.set_side("B")
        self.use_clamp, self.keep_clamp = False, True         # no automatic clamp actions; clamp B stays closed
        r = self.partial

        def go():
            r["clamp_B_before"] = self.clamp_hold("B")
            r["end_B_tip_to_clamp_B_before_mm"] = self.end_B_to_clamp_B_mm()
            p, rot, info = self._end_B_grasp()
            r.update(info)
            self.rot = rot
            S.mark("K1A: the Panda grasps end B outside M09-head")
            self.goto(p + [0, 0, 0.06], OPEN, "end B: above its string outside M09-head")
            self.line(p, OPEN, "end B: fingers down beside the string", APPROACH_SPEED)
            r["grasp"] = self.grasp("end B: grasp (clamp B still closed)")
            r["grip_point_from_end_B_mm"] = round(self.grip_point_arc() * 1000, 1)
            r["end_B_tip_to_clamp_B_after_mm"] = self.end_B_to_clamp_B_mm()
            r["clamp_B_after"] = self.clamp_hold("B")
            return r
        return self._watched(go, clamp_B_free=False)

    def k1b(self):
        S = self.S
        self.set_side("B")
        self.use_clamp, self.keep_clamp = False, False
        h9 = self.h["M09-head"]
        out = -h9["dir"]
        r = self.partial

        # keep the hand exactly as it grips end B (set_side() above reset self.rot to the level M09 pose: first try,
        # the draw-out then turned the wrist ~160 deg while holding the string)
        self.rot = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
        self._R_hold, self._touch_stop = self.rot.copy(), True
        self._aware_closed = True

        def go():
            S.active = "B"
            arc0 = self.grip_point_arc()
            S.mark("K1B: clamp B opens and lowers (the Panda holds end B)")
            S.clamp(False, "clamp B opens (the Panda holds end B)")
            r["after_clamp_B_opened"] = {"fingers_N": S.finger_string_contacts(), "clamp_B_squeeze_N": S.clamp_string_force(),
                                        "slip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3)}
            self._clamp_B_free = True
            S.move_joint("tf7000_clampB_lift", scene_fc.LIFT_DOWN, 0.8, "clamp B: lower under the string plane")
            S.mark("K1B: end B drawn back out of M09-head")
            p_start = S.pad().copy()
            exit_rows = r["draw_out_increments"] = []
            while float((S.pad() - p_start) @ out) < PULL_OUT - 1e-4:
                e_out = float((S.string_points("A")[0] - h9["entry"]) @ out)
                slow = EXIT_SLOW_FROM <= e_out < EXIT_SLOW_TO
                inc = min(0.002 if slow else 0.005, PULL_OUT - float((S.pad() - p_start) @ out))
                self.line(S.pad() + out * inc, CLOSED_PLAN, "end B: draw it back out of M09-head" + (" (slow, end B leaving)" if slow else ""),
                          SLOW_SPEED if slow else m1.PULL_SPEED)
                exit_rows.append({"t": round(S.data.time, 3), "hand_mm": round(float((S.pad() - p_start) @ out) * 1000, 1),
                                  "end_B_out_mm": round(float((S.string_points("A")[0] - h9["entry"]) @ out) * 1000, 1),
                                  "slow": slow, "slip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                                  "fingers_N": {k: round(v, 1) for k, v in S.finger_string_contacts().items()}})
                if min(S.finger_string_contacts().values()) < m1.MIN_GRIP_N:
                    raise Failure(f"K1B: lost the grip on end B ({exit_rows[-1]})")
                if abs(self.grip_point_arc() - arc0) > TT.PT.GRIP_SLIP_STOP:
                    raise Failure(f"K1B: end B slid in the fingers ({exit_rows[-1]['slip_mm']} mm)")
            pB = S.string_points("A")[0]
            r["after_draw_out"] = {"end_B_out_of_M09_head_mm": round(float((pB - h9["entry"]) @ out) * 1000, 1),
                                   "slip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                                   "fingers_N": {k: round(v, 1) for k, v in S.finger_string_contacts().items()}}
            if r["after_draw_out"]["end_B_out_of_M09_head_mm"] < 5.0:
                raise Failure(f"K1B: end B is not out of M09-head ({r['after_draw_out']})")
            if abs(self.grip_point_arc() - arc0) > TT.PT.GRIP_SLIP_STOP:
                raise Failure(f"K1B: end B slid in the fingers ({r['after_draw_out']['slip_mm']} mm)")
            r["before_letting_go"] = {"slip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                                      "end_B_xyz_mm": [round(float(v) * 1000, 1) for v in S.string_points("A")[0]]}
            st0 = self._string_contacts_state()
            pB_go, hits_go = S.string_points("A")[0].copy(), len(S.string_hits)
            S.mark("K1B: let go of end B (where the draw-out ended)")
            self._R_hold, self._touch_stop = None, False        # opening the fingers: the string may touch them
            self._aware_closed = False
            # the validated wide release (fc_run._release_wide_and_lift, A11): third try lifted with the fingers only
            # 1.5 mm from the string and dragged end B ~40 mm up with the hand
            self.release("end B: let go")
            S.fingers(fc_run.WIDE_OPEN, "end B: open the fingers wide", 0.4)
            self.line(S.pad() + [0, 0, LIFT_UP], fc_run.WIDE_OPEN, "lift the wide-open hand straight up", APPROACH_SPEED)
            S.fingers(OPEN, "fingers back to the normal opening", 0.3)
            r["after_wide_release_and_lift"] = {
                "end_B_out_of_M09_head_mm": round(float((S.string_points("A")[0] - h9["entry"]) @ out) * 1000, 1),
                "end_B_xyz_mm": [round(float(v) * 1000, 1) for v in S.string_points("A")[0]],
                "end_B_moved_since_letting_go_mm": round(float(np.linalg.norm(S.string_points("A")[0] - pB_go)) * 1000, 1),
                "robot_string_touches_since_letting_go": len(S.string_hits) - hits_go}
            p0 = S.string_points("A")[0].copy()
            S.wait(WATCH, "end B left alone")
            p1 = S.string_points("A")[0]
            st1 = self._string_contacts_state()
            r["end_B_after_watch"] = {"xyz_mm": [round(float(v) * 1000, 1) for v in p1],
                                      "moved_while_watched_mm": round(float(np.linalg.norm(p1 - p0)) * 1000, 1),
                                      "out_of_M09_head_mm": round(float((p1 - h9["entry"]) @ out) * 1000, 1),
                                      "string_on_string_contacts_before_after": [st0["self"], st1["self"]],
                                      "end_B_pieces_touching_before": st0["end_B_touch"],
                                      "end_B_pieces_touching_after": st1["end_B_touch"]}
            w = r["end_B_after_watch"]
            if w["out_of_M09_head_mm"] < 2.0:
                raise Failure(f"K1B: end B sprang back toward / into M09-head ({w['out_of_M09_head_mm']} mm out)")
            if st1["self"] > st0["self"] + TANGLE_MAX_NEW:
                raise Failure(f"K1B: the string tangles after letting go of end B ({st0['self']} -> {st1['self']} "
                              f"string-on-string contacts)")
            new = sorted(set(st1["end_B_touch"]) - set(st0["end_B_touch"]))
            if new:
                raise Failure(f"K1B: end B now touches {new} after it was let go")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._R_hold, self._touch_stop, self._aware_closed = None, False, False
            r["string_aware_plans"] = self.aware_log[-6:]

    def _touch_report(self, first, last):
        """What string pieces first..last-1 touch: grouped (floor, TF7000 part, racket support, racket frame, robot,
        other string sections) with the deepest overlap per group."""
        S, m, d = self.S, self.S.model, self.S.data
        out = {}
        for c in d.contact[:d.ncon]:
            for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                i = self._sidx.get(g)
                if i is None or not first <= i < last:
                    continue
                j = self._sidx.get(o)
                if j is not None:
                    if abs(i - j) <= 3:
                        continue
                    grp = f"string piece {j} ({'end B half' if j < self._n_mid else 'end A half'})"
                elif o in self._robot:
                    grp = "robot"
                else:
                    nm = m.geom(o).name
                    grp = ("floor" if o == m.geom("floor").id else
                           "racket frame" if nm.startswith("racket_col_") else
                           "TF7000 racket support" if nm.startswith(("tf7000_pad_", "tf7000_lip_", "tf7000_post_")) else
                           f"TF7000 {nm[7:]}" if nm.startswith("tf7000_") else nm)
                e = out.setdefault(grp, {"contacts": 0, "deepest_overlap_mm": 0.0})
                e["contacts"] += 1
                e["deepest_overlap_mm"] = max(e["deepest_overlap_mm"], round(max(0.0, -float(c.dist)) * 1000, 3))
        return out

    def k1s(self):
        """Wait (robot still, clamps as they are, unchanged physics) until end B stops moving or SETTLE_MAX_S."""
        S = self.S
        r = self.partial
        h9 = self.h["M09-head"]
        out = -h9["dir"]

        def go():
            if not hasattr(self, "_sidx"):
                self._watch_setup()
            n = len(self._sidx)
            self._n_mid = int(n / 2)
            a8 = self.at_hole_from_A("M08-head")
            pts = S.string_points("A")                          # from end B
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            b_half = int(np.searchsorted(arc, arc[-1] - a8))     # pieces from end B up to M08-head
            S.mark("K1S: end B settles")
            rows, still, t0 = [], 0, S.data.time
            p_prev = S.string_points("A")[:END_B_PIECES + 1].copy()
            half_prev = S.string_points("A")[:b_half].copy()
            while True:
                S.wait(SETTLE_DT, "end B settles (robot still)")
                p = S.string_points("A")
                mv = float(np.max(np.linalg.norm(p[:END_B_PIECES + 1] - p_prev, axis=1)))
                mv_half = float(np.max(np.linalg.norm(p[:b_half] - half_prev, axis=1)))
                p_prev, half_prev = p[:END_B_PIECES + 1].copy(), p[:b_half].copy()
                row = {"t": round(S.data.time, 2), "end_B_xyz_mm": [round(float(v) * 1000, 1) for v in p[0]],
                       "end_B_pieces_max_move_mm_per_s": round(mv / SETTLE_DT * 1000, 2),
                       "whole_end_B_half_max_move_mm_per_s": round(mv_half / SETTLE_DT * 1000, 2),
                       "end_B_touches": self._touch_report(0, END_B_PIECES),
                       "overlap_so_far_mm": round(max(0.0, -S.max_pen["value"]) * 1000, 3)}
                rows.append(row)
                print(f"    K1S t={row['t']}: end B moves {row['end_B_pieces_max_move_mm_per_s']} mm/s, "
                      f"half {row['whole_end_B_half_max_move_mm_per_s']} mm/s, touches {list(row['end_B_touches'])}", flush=True)
                if "robot" in row["end_B_touches"]:
                    raise Failure(f"K1S: end B touches the robot ({row['end_B_touches']['robot']})")
                still = still + 1 if mv < SETTLE_MOVE else 0
                if still >= SETTLE_CHECKS:
                    break
                if S.data.time - t0 >= SETTLE_MAX_S - 1e-9:
                    r["settle_samples"] = rows
                    raise Failure(f"K1S: end B still moves {row['end_B_pieces_max_move_mm_per_s']} mm/s after "
                                  f"{SETTLE_MAX_S:.0f} s (settled = < {SETTLE_MOVE * 1000:.0f} mm per {SETTLE_DT:.0f} s)")
            p = S.string_points("A")
            r.update({"settled_after_s": round(S.data.time - t0, 1), "settle_samples": rows,
                      "end_B_final_xyz_mm": [round(float(v) * 1000, 1) for v in p[0]],
                      "end_B_out_of_M09_head_mm": round(float((p[0] - h9["entry"]) @ out) * 1000, 1),
                      "end_B_below_string_plane_mm": round(float(h9["entry"][2] - p[0][2]) * 1000, 1),
                      "end_B_pieces_touch": self._touch_report(0, END_B_PIECES),
                      "whole_end_B_half_touch": self._touch_report(0, b_half),
                      "end_B_half_pieces": b_half,
                      "end_B_half_lowest_z_mm": round(float(p[:b_half, 2].min()) * 1000, 1),
                      "end_B_half_x_range_mm": [round(float(p[:b_half, 0].min()) * 1000), round(float(p[:b_half, 0].max()) * 1000)],
                      "end_B_half_y_range_mm": [round(float(p[:b_half, 1].min()) * 1000), round(float(p[:b_half, 1].max()) * 1000)],
                      "pad_xyz_mm": [round(float(v) * 1000, 1) for v in S.pad()]})
            return r
        return self._watched(go, clamp_B_free=True)

    def k1h(self):
        """Wait (robot still, clamps as they are, unchanged physics) until every piece of the end-B half (end B up to
        M08-head, hanging part included) moves < SETTLE_MOVE per SETTLE_DT, SETTLE_CHECKS times in a row, or
        SETTLE_MAX_S. End A's side is watched too (reported, not part of the rule)."""
        S = self.S
        r = self.partial

        def go():
            if not hasattr(self, "_sidx"):
                self._watch_setup()
            self._n_mid = int(len(self._sidx) / 2)
            a8 = self.at_hole_from_A("M08-head")
            pts = S.string_points("A")                          # from end B
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            b_half = int(np.searchsorted(arc, arc[-1] - a8))
            hang = np.where(pts[:b_half, 2] > 0.005)[0]           # off the floor at the start
            r.update({"end_B_half_pieces": b_half, "end_A_to_M08_head_start_mm": round(a8 * 1000, 2),
                      "tipA_start_mm": round(self._tipA(), 2)})
            S.mark("K1H: whole end-B half settles")
            rows, still, t0 = [], 0, S.data.time
            prev = pts.copy()
            while True:
                S.wait(SETTLE_DT, "end-B half settles (robot still)")
                p = S.string_points("A")
                d = np.linalg.norm(p - prev, axis=1) / SETTLE_DT
                prev = p.copy()
                k = int(np.argmax(d[:b_half]))
                st = self._string_contacts_state()
                row = {"t": round(S.data.time, 2),
                       "end_B_half_max_mm_per_s": round(float(d[:b_half].max()) * 1000, 2),
                       "fastest_piece_from_end_B_mm": round(float(arc[k]) * 1000),
                       "fastest_piece_xyz_mm": [round(float(v) * 1000) for v in p[k]],
                       "end_B_last_250mm_max_mm_per_s": round(float(d[:END_B_PIECES + 1].max()) * 1000, 2),
                       "end_A_side_max_mm_per_s": round(float(d[b_half:].max()) * 1000, 2),
                       "string_on_string": st["self"],
                       "overlap_so_far_mm": round(max(0.0, -S.max_pen["value"]) * 1000, 3)}
                touch = self._touch_report(0, len(p) - 1)
                row["robot_touch"] = touch.get("robot")
                rows.append(row)
                print(f"    K1H t={row['t']}: B half {row['end_B_half_max_mm_per_s']} mm/s (at {row['fastest_piece_from_end_B_mm']} mm "
                      f"from end B, z {row['fastest_piece_xyz_mm'][2]}), A side {row['end_A_side_max_mm_per_s']} mm/s, "
                      f"self {st['self']}", flush=True)
                if row["robot_touch"]:
                    r["settle_samples"] = rows
                    raise Failure(f"K1H: the string touches the robot ({row['robot_touch']})")
                still = still + 1 if d[:b_half].max() * SETTLE_DT < SETTLE_MOVE else 0
                if still >= SETTLE_CHECKS:
                    break
                if S.data.time - t0 >= SETTLE_MAX_S - 1e-9:
                    r["settle_samples"] = rows
                    r["final_touch"] = self._touch_report(0, len(p) - 1)
                    raise Failure(f"K1H: the end-B half still moves {row['end_B_half_max_mm_per_s']} mm/s after "
                                  f"{SETTLE_MAX_S:.0f} s (settled = < {SETTLE_MOVE * 1000:.0f} mm per {SETTLE_DT:.0f} s)")
            p = S.string_points("A")
            r.update({"settled_after_s": round(S.data.time - t0, 1), "settle_samples": rows,
                      "end_B_final_xyz_mm": [round(float(v) * 1000, 1) for v in p[0]],
                      "end_B_half_touch": self._touch_report(0, b_half),
                      "end_A_side_touch": self._touch_report(b_half, len(p) - 1),
                      "end_B_half_off_floor_pieces": int((p[:b_half, 2] > 0.005).sum()),
                      "end_A_to_M08_head_end_mm": round(self.at_hole_from_A("M08-head") * 1000, 2),
                      "tipA_end_mm": round(self._tipA(), 2),
                      "clamp_B_string_gap_mm": self._clamp_B_string_gap(),
                      "pad_xyz_mm": [round(float(v) * 1000, 1) for v in S.pad()]})
            return r
        return self._watched(go, clamp_B_free=True)

    def k1c(self):
        S = self.S
        S.active = "B"
        r = self.partial
        x, y = scene_fc._clamp_spot("M08-head", CLAMP_B_DEPTH)

        def go():
            S.mark("K1C: clamp B moves under M08 (open, lowered)")
            S.move_joint("tf7000_clampB_cross", y, 1.5, "clamp B: across to M08 (lowered)")
            S.move_joint("tf7000_clampB_rail", x, 2.0, "clamp B: along M08, 30 mm inside the head (lowered)")
            S.wait(0.5, "clamp B waits under M08")
            jc = S.jaw_center()
            h = self.h["M08-head"]
            off = jc - h["exit"]
            r.update({"clamp_B_jaw_centre_from_M08_head_inner_end_mm": round(float(off @ h["dir"]) * 1000, 1),
                      "clamp_B_jaw_centre_off_M08_axis_sideways_mm": round(float(off[0]) * 1000, 2),
                      "clamp_B_jaw_centre_below_string_plane_mm": round(float(-off[2]) * 1000, 1),
                      "clamp_B_to_string_now_mm": self._clamp_B_string_gap()})
            return r
        return self._watched(go, clamp_B_free=True)

    # ---- Test 2 ---------------------------------------------------------------------------------------------------
    def l2(self):
        S = self.S
        self.set_side("A")
        S.active = "A"
        self.use_clamp, self.keep_clamp = True, True          # clamp A stays CLOSED on the tip throughout
        r = self.partial
        self.grasp_log = []
        self._tip0 = self.tip_beyond_holder_mm() / 1000
        self.guard = {"max_pull_force_N": 0.0, "max_grip_slip_mm": 0.0, "max_tip_moved_in_holder_mm": 0.0,
                      "increments": 0, "limits": {"pull_force_N": T4.PULL_STOP_N, "grip_slip_mm": T4.GRIP_SLIP_STOP * 1000,
                                                  "tip_moved_in_holder_mm": T4.TIP_SLIP_STOP * 1000}}
        a0 = self.at_hole_from_A("M08-head")
        r["end_A_to_M08_head_before_mm"] = round(a0 * 1000, 1)

        def stop():
            a = self.at_hole_from_A("M08-head")
            return (None, {"end_A_to_M08_head_mm": round(a * 1000, 1), "fed_mm": round((a - a0) * 1000, 1),
                           "loop_mm": self.loop_mm(), "tip_beyond_jaws_mm": self.tip_beyond_holder_mm()}, False)

        self._aware_closed = True
        self._option1, self._grip_log, self._rel = True, [], None
        self._stroke2_tracking, self._cur_grip, self._align_log = True, 0, []

        def go():
            # (settling before every grasp, the first included, is reach-based now: _between_grips -> settle_reach)
            self._active_hole = "M08-throat"
            S.mark("L2: step L, two pulls (Option 1: release in place, wide open, lift 50 mm)")
            try:
                self.pull_tail("M08-throat", "L", stop, max_grips=GRIPS, between=self._between_grips)
            except Failure as e:
                if f"not finished after {GRIPS} grips" not in str(e):
                    raise
            S.active = "A"
            return r
        try:
            return self._watched(go, clamp_B_free=True)
        finally:
            self._aware_closed = False
            self._active_hole = None
            self._option1 = False
            r["strokes_alignment_and_frame_gap"] = self._stroke_summary()
            r["stroke_monitor_rows"] = self._align_log
            self._stroke2_tracking, self._align_log = False, None
            r["option1_per_grip"] = self._grip_log
            r["option1_last_release"] = self._close_release_watch()
            r["legs_at_end"] = self._leg_separation()
            r["string_aware_plans"] = {"count": len(self.aware_log), "last": self.aware_log[-3:]}
            r["safety_monitor"] = self.guard
            r["string_aligned_grasps"] = self.grasp_log
            a1 = self.at_hole_from_A("M08-head")
            r["end_A_to_M08_head_after_mm"] = round(a1 * 1000, 1)
            r["fed_through_M08_mm"] = round((a1 - a0) * 1000, 1)
            r["tip_beyond_clamp_A_jaws_now_mm"] = self.tip_beyond_holder_mm()
            r["clamp_A"] = self.clamp_hold("A")
            r["slide_back_while_not_held"] = self._slide_back()

    # ---- the rest of step L (user, 2026-11-14): one stroke per step, checkpoint after each ------------------------
    DONE_TOL = 0.001            # the division point counts as at M08-head when it is within this (m) ...
    FINE_FROM = 0.015           # ... and the last FINE_FROM is pulled in 2 mm increments at the slow speed

    def division_target(self):
        return self.S.length / 2 - tail_method.LINK_HALF          # 1.635 m from end A at M08-head (as A7T)

    def _L_refs(self):
        """References for the whole of step L: the tip in clamp A at the start of L2 and end B at the start of L3."""
        n = self.notes
        if "L_tip0_mm" not in n:
            l2 = next(e for e in self.log if e["step"] == "L2")
            n["L_tip0_mm"] = l2["monitor"][0]["tip_beyond_clamp_A_jaws_mm"]
        if "L_end_B_ref_mm" not in n:
            n["L_end_B_ref_mm"] = [round(float(v) * 1000, 1) for v in self.S.string_points("A")[0]]
            n["L_end_B_ref_t"] = round(self.S.data.time, 3)
        return n["L_tip0_mm"], np.array(n["L_end_B_ref_mm"]) / 1000

    def _stroke_step(self, n):
        S = self.S
        self.set_side("A")
        S.active = "A"
        self.use_clamp, self.keep_clamp = True, True
        r = self.partial
        target = self.division_target()
        a0 = self.at_hole_from_A("M08-head")
        r["end_A_to_M08_head_before_mm"] = round(a0 * 1000, 1)
        r["division_target_from_end_A_mm"] = round(target * 1000, 1)
        if target - a0 <= self.DONE_TOL:
            r["skipped"] = "the division point is already at M08-head - no stroke needed"
            return r
        if min(S.finger_string_contacts().values()) >= m1.MIN_GRIP_N:
            raise Failure(f"L{n}: the hand still holds the string at the start of a stroke step")
        tip0, _ = self._L_refs()
        self._tip0 = tip0 / 1000
        self.grasp_log = []
        self.guard = {"max_pull_force_N": 0.0, "max_grip_slip_mm": 0.0, "max_tip_moved_in_holder_mm": 0.0,
                      "increments": 0, "limits": {"pull_force_N": T4.PULL_STOP_N, "grip_slip_mm": T4.GRIP_SLIP_STOP * 1000,
                                                  "tip_moved_in_holder_mm": T4.TIP_SLIP_STOP * 1000,
                                                  "feed_ratio_min": V.FEED_MIN_RATIO}}

        def stop():
            a = self.at_hole_from_A("M08-head")
            left = target - a
            done = (f"division point at M08-head ({left * 1000:+.1f} mm to go)" if left <= self.DONE_TOL else None)
            return (done, {"end_A_to_M08_head_mm": round(a * 1000, 1), "fed_mm": round((a - a0) * 1000, 1),
                           "to_go_mm": round(left * 1000, 1), "loop_mm": self.loop_mm(),
                           "tip_beyond_jaws_mm": self.tip_beyond_holder_mm()}, left < self.FINE_FROM)

        self._aware_closed = True
        self._option1, self._grip_log, self._rel = True, [], None
        self._stroke2_tracking, self._cur_grip, self._align_log, self._chosen_line = True, 0, [], None
        self._grip_base, self._step_tag = n - 1, f"L{n}"

        def go():
            self._active_hole = "M08-throat"
            S.mark(f"L{n}: stroke {n} (string-tracking; release in place unless the division point is reached)")
            try:
                self.pull_tail("M08-throat", "L", stop, max_grips=1, between=self._between_grips)
            except Failure as e:
                if "not finished after 1 grips" not in str(e):
                    raise
            S.active = "A"
            return r
        try:
            return self._watched(go, clamp_B_free=True)
        finally:
            self._aware_closed = False
            self._active_hole = None
            self._option1 = False
            a1 = self.at_hole_from_A("M08-head")
            held = min(S.finger_string_contacts().values()) >= m1.MIN_GRIP_N
            g = (r.get("grips") or [{}])[-1]
            sg = (self.grasp_log or [{}])[-1]
            r["stroke"] = {
                "stroke": n, "fed_through_M08_mm": round((a1 - a0) * 1000, 1), "hand_travel_mm": g.get("pulled_mm"),
                "max_pull_force_N": g.get("max_pull_force_N"), "slip_in_grip_mm": g.get("slip_in_grip_mm"),
                "grip_force_N": g.get("grip_force_N"), "pull_line": (sg.get("stroke2") or {}).get("pull_line"),
                "fingers_at_grasp": {k: v for k, v in (sg.get("stroke2") or {}).items() if k.startswith("fingers")},
                "alignment_and_frame_gap": self._stroke_summary().get(f"grip {n}"),
                "tip_moved_in_clamp_A_since_L2_start_mm": round(tip0 - self.tip_beyond_holder_mm(), 2),
                "end_A_to_M08_head_after_mm": round(a1 * 1000, 1), "to_go_mm": round((target - a1) * 1000, 1),
                "division_point_reached": bool(target - a1 <= self.DONE_TOL), "still_holding": bool(held),
                "planning": [{k: x.get(k) for k in ("t", "pull_line_chosen", "pull_line_candidates_tried")}
                             for x in ((self._grip_log or [{}])[-1].get("settle_rows") or [])][-2:]}
            r["stroke_monitor_rows"] = self._align_log
            self._stroke2_tracking, self._align_log = False, None
            r["option1_per_grip"] = self._grip_log
            r["option1_last_release"] = self._close_release_watch()
            r["legs_at_end"] = self._leg_separation()
            r["safety_monitor"] = self.guard
            r["string_aligned_grasps"] = self.grasp_log
            r["clamp_A"] = self.clamp_hold("A")
            r["slide_back_while_not_held"] = self._slide_back()
            if g.get("pulled_mm") is not None:
                self.notes["L_strokes_done"] = n
            print(f"    L{n} stroke: {json.dumps({k: v for k, v in r['stroke'].items() if k != 'planning'}, default=float)}",
                  flush=True)

    def l3(self):
        return self._stroke_step(3)

    def l4(self):
        return self._stroke_step(4)

    def l5(self):
        return self._stroke_step(5)

    def l6(self):
        return self._stroke_step(6)

    def l7(self):
        return self._stroke_step(7)

    def l8(self):
        return self._stroke_step(8)

    # ---- LC: clamp B secures the division ------------------------------------------------------------------------
    CLAMP_WATCH = 3.0           # s, watch after the Panda lets go
    HOLD_DRIFT = 0.001          # m, the division (string at M08-head / at clamp B's jaws) may move at most this

    def _clamp_B_probe(self, cross_shift):
        """Kinematics + collision query only (a copy of the data, nothing stepped): clamp B raised to the string
        plane (lift 0) with `cross_shift` applied - its contacts / distance to the frame, the robot and the string."""
        S, m = self.S, self.S.model
        d2 = mujoco.MjData(m)
        d2.qpos[:] = S.data.qpos
        for jn, val in (("tf7000_clampB_lift", 0.0),
                        ("tf7000_clampB_cross", S.data.qpos[m.jnt_qposadr[m.joint("tf7000_clampB_cross").id]] + cross_shift)):
            d2.qpos[m.jnt_qposadr[m.joint(jn).id]] = val
        mujoco.mj_forward(m, d2)
        cg = self._cg["B"]
        ft = np.zeros(6)
        best = {"racket": 1.0, "robot": 1.0, "string": 1.0}
        for a in cg:
            for b in range(m.ngeom):
                grp = ("racket" if b in self._racket else "robot" if b in self._robot else
                       "string" if b in self._sidx else None)
                if grp is None or np.linalg.norm(d2.geom_xpos[a] - d2.geom_xpos[b]) > 0.08:
                    continue
                best[grp] = min(best[grp], mujoco.mj_geomDistance(m, d2, a, b, 0.05, ft))
        jc = (d2.xpos[S.jaw_body_ids["B"][0]] + d2.xpos[S.jaw_body_ids["B"][1]]) / 2
        return {k: round(v * 1000, 2) for k, v in best.items()}, jc

    def lc(self):
        S = self.S
        self._step_tag = "LC"                  # (no retreat in LC: its release keeps the validated wide-open + lift)
        self.set_side("A")
        S.active = "A"
        r = self.partial
        target = self.division_target()
        a8 = self.at_hole_from_A("M08-head")
        held = min(S.finger_string_contacts().values()) >= m1.MIN_GRIP_N
        r["before"] = {"end_A_to_M08_head_mm": round(a8 * 1000, 1), "division_target_mm": round(target * 1000, 1),
                       "off_target_mm": round((a8 - target) * 1000, 1), "panda_holds_the_string": bool(held),
                       "fingers_N": S.finger_string_contacts()}
        if target - a8 > self.DONE_TOL:
            raise Failure(f"LC: the division point is not at M08-head yet ({(target - a8) * 1000:.1f} mm to go)")
        if not held:
            raise Failure("LC: the Panda does not hold the string (clamp B must close while it does)")
        tip0, endB0 = self._L_refs()
        m, d = S.model, S.data
        h = self.h["M08-head"]

        def go():
            S.mark("LC: clamp B secures the division on M08")
            # 1. alignment and clearance with the string as it lies now (no motion yet)
            S.active = "B"
            jc = S.jaw_center()
            pts = S.string_points("A")
            near = pts[int(np.argmin(np.linalg.norm(pts[:, :2] - jc[:2], axis=1)))]
            j = m.joint("tf7000_clampB_cross")
            axis = d.xmat[m.jnt_bodyid[j.id]].reshape(3, 3) @ m.jnt_axis[j.id]
            shift = float((near - jc)[:2] @ axis[:2])
            gaps0, jc0 = self._clamp_B_probe(0.0)
            gaps1, jc1 = self._clamp_B_probe(shift)
            off = jc1 - h["exit"]
            r["clamp_B_check"] = {
                "string_at_clamp_B_mm": [round(float(v) * 1000, 1) for v in near],
                "centre_on_string_shift_mm": round(shift * 1000, 2),
                "raised_jaw_centre_vs_string_mm": [round(float(v) * 1000, 2) for v in (jc1 - near)],
                "raised_jaw_centre_from_M08_head_inner_end_mm": round(float(off @ h["dir"]) * 1000, 1),
                "raised_jaw_centre_off_M08_axis_mm": round(float(np.linalg.norm(off - h["dir"] * (off @ h["dir"]))) * 1000, 2),
                "raised_without_shift_gaps_mm": gaps0, "raised_and_centred_gaps_mm": gaps1,
                "clamp_B_to_string_now_mm": self._clamp_B_string_gap()}
            print(f"    LC clamp B check: {json.dumps(r['clamp_B_check'], default=float)}", flush=True)
            if gaps1["racket"] <= 0 or gaps1["robot"] <= 0:
                raise Failure(f"LC: clamp B raised around the string would touch the "
                              f"{'racket' if gaps1['racket'] <= 0 else 'robot'} ({gaps1})")
            # 2. centre on the string, raise around it (open), close while the Panda holds
            S.move_joint("tf7000_clampB_cross", d.qpos[m.jnt_qposadr[j.id]] + shift, 0.5, "clamp B: centre on the string under M08")
            S.move_joint("tf7000_clampB_lift", 0.0, 0.8, "clamp B: raise around the M08 string (open)")
            S.wait(0.3, "clamp B raised, open")
            r["clamp_B_raised"] = {"contacts": self._contacts()["B"], "end_A_to_M08_head_mm": round(self.at_hole_from_A("M08-head") * 1000, 2)}
            S.closed["B"] = True                     # from here the jaws are commanded shut on the string they hold
            S.clamp(True, "clamp B closes on M08 (the Panda still holds the string)")
            S.wait(0.5, "clamp B closed, the Panda still holds")
            a_closed = self.at_hole_from_A("M08-head")
            hold0 = self.clamp_hold("B")
            r["clamp_B_closed"] = {**hold0, "end_A_to_M08_head_mm": round(a_closed * 1000, 2)}
            print(f"    LC clamp B closed: {json.dumps(r['clamp_B_closed'], default=float)}", flush=True)
            if hold0["squeeze_N"] <= 0:
                raise Failure("LC: clamp B closed but does not squeeze the string")
            # 3. the Panda lets go (wide open, lift 50 mm, as every validated release) and the division must hold
            S.active = "A"
            self._option1 = True
            self.release("LC: release to grasp again")
            self._option1, self._skip_next_lift = False, False    # (no pull_tail lift follows here)
            S.wait(self.CLAMP_WATCH, "watch: clamp B alone holds the division")
            a_end = self.at_hole_from_A("M08-head")
            hold1 = self.clamp_hold("B")
            drift_head = a_end - a_closed
            drift_jaws = (hold1["string_at_jaws_from_end_A_mm"] - hold0["string_at_jaws_from_end_A_mm"]) / 1000
            r["after_release"] = {**hold1, "end_A_to_M08_head_mm": round(a_end * 1000, 2),
                                  "division_moved_at_M08_head_mm": round(drift_head * 1000, 2),
                                  "string_moved_in_clamp_B_jaws_mm": round(drift_jaws * 1000, 2),
                                  "watched_s": self.CLAMP_WATCH, "released_loop": self._close_release_watch()}
            print(f"    LC after the Panda let go: {json.dumps(r['after_release'], default=float)}", flush=True)
            if abs(drift_head) > self.HOLD_DRIFT or abs(drift_jaws) > self.HOLD_DRIFT:
                raise Failure(f"LC: the division is not held: moved {drift_head * 1000:+.2f} mm at M08-head, "
                              f"{drift_jaws * 1000:+.2f} mm in clamp B's jaws (limit {self.HOLD_DRIFT * 1000:.0f} mm)")
            if hold1["squeeze_N"] <= 0:
                raise Failure("LC: clamp B lost its squeeze after the Panda let go")
            # 4. the two working lengths and the string ends
            L = S.length
            pB = S.string_points("A")[0]
            r["division"] = {
                "end_A_side_mm (end A -> M08-head)": round(a_end * 1000, 1),
                "end_B_side_mm (M08-head -> end B)": round((L - a_end) * 1000, 1),
                "end_A_side_to_clamp_B_jaws_mm": hold1["string_at_jaws_from_end_A_mm"],
                "target_end_A_side_mm": round(target * 1000, 1), "off_target_mm": round((a_end - target) * 1000, 1),
                "string_length_mm": round(L * 1000, 1),
                "tip_in_clamp_A_moved_since_L2_start_mm": round(tip0 - self.tip_beyond_holder_mm(), 2),
                "clamp_A": self.clamp_hold("A"),
                "end_B_xyz_mm": [round(float(v) * 1000, 1) for v in pB],
                "end_B_moved_since_L3_start_mm": round(float(np.linalg.norm(pB - endB0)) * 1000, 1),
                "end_B_height_mm": round(float(pB[2]) * 1000, 1),
                "end_B_to_robot_base_mm": round(float(np.linalg.norm(pB - d.xpos[m.body("link0").id])) * 1000, 1)}
            print(f"    LC division: {json.dumps(r['division'], default=float)}", flush=True)
            S.active = "A"
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._option1 = False
            S.active = "A"

    def _slide_back(self):
        """From the monitor: string material at M08-head when the fingers opened vs. just before the next grasp
        closed (or at the end): positive = string slid back toward end B's side while nothing held it."""
        rows = self._rows
        out = []
        for i, x in enumerate(rows):
            if x["label"] == "L: release to grasp again" and (i == 0 or rows[i - 1]["label"] != x["label"]):
                j = next((k for k in range(i, len(rows)) if "grasp the string outside" in rows[k]["label"]
                          and rows[k]["label"].endswith("close")), len(rows) - 1)
                out.append({"released_at_t": x["t"], "at_release_mm": x["end_A_to_M08_head_mm"],
                            "before_next_grip_mm": rows[j]["end_A_to_M08_head_mm"], "t": rows[j]["t"],
                            "slid_back_mm": round(x["end_A_to_M08_head_mm"] - rows[j]["end_A_to_M08_head_mm"], 2)})
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="K1A")
    ap.add_argument("--to", dest="stop", default="L2")
    ap.add_argument("--load-dir", default=str(TT.OUT))
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    t0 = time.time()
    run = StepLRun(a.load_dir, OUT, a.tag)
    print(json.dumps(run.run(a.start, a.stop, TM.START), indent=1, default=float)[:20000])
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
