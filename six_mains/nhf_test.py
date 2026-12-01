r"""
nhf_test.py - next-hole-first for M07 -> M06 (2026-11-22). Physics from the validated checkpoints/m07/after_M5a.pkl
(read only); everything new goes to checkpoints/nhf/ (tag _nhf). Planner study first:
diagnostics/next_hole_first/nhf_feasibility.json.

Why after_M5a and not after_M5b: next-hole-first starts by grasping end A near its tip. At after_M5a the 215 mm tail lies
still (tip moved 4.0 mm in the last recorded second); at after_M5b the 360 mm tail swings undamped (21.7 mm in the last
second, 90 s copy without decay), so a tip grasp there cannot pass the 5 mm/s settling rule.

Steps (validated primitive in brackets; clamp B stays closed on M08 throughout, nothing commands it):
  N1 grasp end A 47 mm behind its tip, string settled (< 5 mm/s within 30 mm); clamp A stays closed on M07  [A8 regrip]
  N2 carry the end around to M06-head, hand turned 180 deg, end aimed at the hole                        [A9 carry_to]
  N3 pushes into M06-head with normal-opening slide-backs and regrasps until the end is 12 mm past clamp A's
     future jaws on M06 (67.5 mm inside M06-head: the shallowest spot >= 3 mm from clamp B, planner);
     clamp A keeps holding M07, so the string is held at every regrasp                                     [A10 s10]
  N4 the Panda holds; clamp A opens on M07, lowers, moves to M06 (67.5 mm), centres on the string, rises, closes
                                                                                                           [move_clamp]
  N5 the Panda lets go (narrow planner-checked opening at the wall), lifts; clamp A holds end A in M06       [A11]
  N6a.. hand over hand at M07-head on the new loop M07-head -> M06-head; clamp A keeps the tip (as step L kept it
     in M07 while the loop was pulled at M08-throat); the loop is released in place, wide open, lift 50 mm
     (step L Option 1), pre-settle + reach-based settling before every grasp                                [L2-L7 / M5]
  N7 final snug at M07-head, force-limited 1 N                                                             [A15 / M6]
  N8 the Panda lets go, 3 s watch; M07 complete -> after_M07.pkl                                           [M7]
Stops (on top of the step-L / M07 monitors: overlap, slip, force, KE jump, robot contacts, division at M08 / clamp B):
end A moving > 1.5 mm in clamp A once clamp A holds it (loss of the tip), clamp A not squeezing, a clamp slide moving
when nothing commands it.

    .venv\Scripts\python.exe six_mains\nhf_test.py --from P1 --to N8 --load-dir six_mains\checkpoints\m07
    (resume: --from N<k> --load-dir six_mains\checkpoints\nhf)
"""
import argparse
from pathlib import Path
import json
import math
import shutil
import time

import numpy as np

import m07_test as M
from m07_test import (SL, TT, T, CLOSED_PLAN, OPEN, APPROACH_SPEED, Failure, V, fc_run, scene_fc, THT0, T4, tm, place_strings,
                      unit, line_dir, angle_deg, _cross_xy, _hole)
import six_run
import reserve_loop as RL
from tf7000 import JAW

OUT = SL.CKPT / "nhf"
TAG = "_nhf"
NEXT = "M06-head"
CLAMP_A_DEPTH = 0.0675        # m inside M06-head's inner end (planner: 4.7 mm from clamp B; 65 mm: 2.2 mm; 62.5: touch)
PAST_JAWS = 0.012             # end beyond clamp A's jaws on M06 (after_LC had 13.7 mm on M07)
LEAD = 0.047                  # N1 grasp behind the tip (six_run A8_REGRIP)
TIP_LIMIT = T4.TIP_SLIP_STOP  # 1.5 mm: end A in clamp A (step L's tip-holder rule)
NHF_LINES = [(0, -20), (0, -10), (-15, -20), (15, -20), (0, -30), (-15, -10), (15, -10), (0, 0), (0, 10), (0, 20)]
"""N6a try 1 (2026-11-22): the released loop hangs as a vertical O - the M06 leg rises from M06-head (+26 mm at 80-100 mm
out) and curls down; the M07 leg is its lower part. Pull lines go DOWN-and-out first, so the M07 leg moves away below the
M06 leg; each line is ranked by its 3D clearance from the fixed M06 leg and side B."""
ROLLS = (0, -30, 30, -45, 45, -60, 60)    # hand roll about the string for the open-finger approach (deg)


class NHFRun(RL.ReserveLoop, M.M07Run):
    _i4 = [s[0] for s in M.M07Run.STEPS].index("M4")
    STEPS = M.M07Run.STEPS[:_i4 + 1] + [
        ("Q1", "M07-head stroke as M5a, 100 mm (end A's tail -> ~165 mm), tail unload, release (clamp A holds M07)", "q1"),
        ("Q2", "grasp at M07-head as M5b (settling, 13 mm rule) and keep holding: grip ~110 mm behind the tip", "q2"),
        ("P4", "clamp A opens; second pull with the long lead (tail ~400 mm); clamp A stays open for the carry", "p4"),
        ("N2", "carry end A around to M06-head, aimed at the hole", "n2"),
        ("N3", "push end A into M06-head past clamp A's spot on M06 (clamp A holds M07 at every regrasp)", "n3"),
        ("N4", "clamp A moves from M07 to M06 (67.5 mm inside M06-head) and closes; the Panda holds", "n4"),
        ("N5", "the Panda lets go: clamp A holds end A in M06", "n5")] + [
        (f"T{k:02d}", f"reserve-loop transfer stroke {k}: old loop M08-M07 -> new loop M07-M06 (clamp A holds end A "
                      f"in M06); the 1 N snug once the old loop is < 150 mm", f"t_{k}") for k in range(1, 41)] + [
        ("TC", "M07 completion check: the Panda has let go; old loop taken up and seated, transferred to the new loop, "
               "M07 straight, the main stays seated (watch)", "tc")]
    # (N6a-N8, the stroke right next to M07-head, are kept below but no longer run: no grasp there keeps the robot
    #  10 mm from the loop - diagnostics/next_hole_first/loop_access.py)
    SLIDE_FROM_TAIL = 99.0        # (M07Run's slide-back for a free tail: not used, the tail is a held loop now)
    _clamp_moving = False
    _nhf_loop = False             # N6-N8: the worked string is the loop M07-head -> M06-head (end A in clamp A)
    _grasp_only = False           # Q2: pull_tail stops right after the grasp (the Panda keeps holding)
    Q1_STROKE = 0.100
    Q2_LEAD_RANGE = (0.104, 0.135)

    # ---- monitors ------------------------------------------------------------------------------------------------
    def _m07_sample(self, label):
        if self._clamp_moving:                                  # N4 commands clamp A's slides: skip the slide check
            ref = self._div_refs()
            ref["clamp_joints"] = self._clamp_joints()
        super()._m07_sample(label)
        tr = self.notes.get("nhf_tip_ref")
        if tr is not None:
            win, self.S.arc_window = self.S.arc_window, None
            try:
                h = self.clamp_hold("A")
            finally:
                self.S.arc_window = win
            dm = h["string_at_jaws_from_end_A_mm"] - tr
            self._rows[-1]["end_A_moved_in_clamp_A_mm"] = round(dm, 3)
            if abs(dm) > TIP_LIMIT * 1000:
                raise Failure(f"{label}: end A moved {dm:+.2f} mm in clamp A (limit {TIP_LIMIT * 1000:.1f} mm): tip control lost")
            if not h["closed"] or not h["squeeze_N"]:
                raise Failure(f"{label}: clamp A no longer holds end A in M06")

    def _set_tip_ref(self):
        self.notes["nhf_tip_ref"] = self.clamp_hold("A")["string_at_jaws_from_end_A_mm"]

    def _setup_m07(self, step):
        super()._setup_m07(step)
        if self._nhf_loop:
            self.keep_clamp = True                              # clamp A keeps end A in M06 through every grasp

    # ---- N6/N7: the loop, not a free tail ----------------------------------------------------------------------
    def _stroke_skip(self):
        """Held / moving while pulling at M07-head: the M07 leg and the loop beyond the grip; kept as obstacles: end A
        inside M06 and the first 30 mm of the M06 leg outside M06-head."""
        if not self._nhf_loop:
            return super()._stroke_skip()

        def make(a_g):
            a_h, a6 = self.at_hole_from_A(M.WORK), self.at_hole_from_A(NEXT)
            lo = max(a6 + 0.030, a_g - 0.080)                 # held leg + 80 mm of the loop beyond the grip move along
            return lambda s_: lo < s_ <= a_h + SL.HELD_MARGIN and not (a6 <= s_ <= a6 + 0.120)
        return make

    def release(self, label):
        if self._nhf_loop and self._m07_tracking and label.endswith("release to grasp again"):
            if not self.S.closed["A"]:
                raise Failure(f"{label}: clamp A is not holding end A")
            return SL.StepLRun.release(self, label)            # step L Option 1: in place, wide open, lift 50 mm
        return super().release(label)

    def _m06_leg(self):
        pts = self.S.string_points("A")
        aA = self._arcA(pts)
        a6 = self.at_hole_from_A(NEXT)
        return pts[(aA > a6) & (aA < a6 + 0.20)]

    def stroke_candidates(self, so, chord):
        if not (self._m07_tracking and self._nhf_loop):
            return super().stroke_candidates(so, chord)
        h = _hole(self, M.WORK)
        g = h["entry"] + chord
        so_h = unit([so[0], so[1], 0.0])
        sb, _ = self._side_B()
        pts = self.S.string_points("A")
        aA = self._arcA(pts)
        a6 = self.at_hole_from_A(NEXT)
        fixed = np.concatenate([sb, pts[(aA >= a6) & (aA <= a6 + 0.120)]])
        rows = []
        for hd, rise in NHF_LINES:
            c = math.radians(hd)
            hz = unit(so_h * math.cos(c) + np.array([1.0, 0, 0]) * math.sin(c))
            d = line_dir(hz, rise)
            line = g + np.outer(np.linspace(0, self._stroke_len, 12), d)
            dmin = float(np.min(np.linalg.norm(line[:, None] - fixed[None], axis=2)))
            rows.append((dmin < THT0.FINGER_CLEAR,
                         {"label": f"M07-head: heading {hd:+d} deg, rise {rise} deg (clear of the M06 leg / side B "
                                   f"{dmin * 1000:.0f} mm)", "dir": d, "bend_at_hole_deg": round(angle_deg(d, so), 1),
                          "clear_of_fixed_string_mm": round(dmin * 1000, 1)}))
        rows.sort(key=lambda x: x[0])
        return [x[1] for x in rows]

    # ---- the open-finger approach comes in from the side that is clear of the loop (N6a try 1) ---------------------
    _nhf_target = None

    def grasp_target(self, hole):
        p = super().grasp_target(hole)
        if self._nhf_loop:
            self._nhf_target = np.asarray(p, float).copy()
        return p

    _roll_cache = None

    def _robot_string_gap(self, qs, a_g):
        """Smallest distance (m) of the robot's collision geometry along joint path qs to the string capsules
        (whole string except +-30 mm of arc around the grasp point), planner model."""
        import mujoco
        P = self.P
        m, cd = P.model, P.cdata
        place_strings(self, lambda s_: abs(s_ - a_g) < 0.030)
        caps = [int(c) for c in P.caps[:P.strings_on]]
        if not hasattr(self, "_rob_g"):
            self._rob_g = [g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
        best, ft = 0.05, np.zeros(6)
        for q in qs:
            cd.qpos[:] = P.template
            cd.qpos[P.arm.qadr] = q
            cd.qpos[P.arm.fadr] = OPEN
            mujoco.mj_kinematics(m, cd)
            for a in self._rob_g:
                for b in caps:
                    if np.linalg.norm(cd.geom_xpos[a] - cd.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > best:
                        continue
                    best = min(best, mujoco.mj_geomDistance(m, cd, a, b, best, ft))
        return best

    def _choose_roll(self, g, rot):
        """N6a tries 1-2: the open-finger approach and the grasp pose must keep the whole robot >= V.PATH_MARGIN from
        every string piece except the grasped section (planner model, real geometry): the loop's upper part (the M06
        leg) lies ~55 mm above the M07 leg, where the hand body is at the grasp pose. Rolls are tried in order."""
        S, P = self.S, self.P
        c = self._roll_cache
        if c is not None and np.linalg.norm(c["g"] - g) < 0.003 and abs(S.data.time - c["t"]) < 3.0:
            return c["best"]
        a_g = S.arc_from_A(g)[0]
        q0 = S.data.qpos[S.arm.qadr].copy()
        tried, best = [], None
        for roll in ROLLS:
            a = math.radians(roll)
            R = rot @ np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
            n = -R[:, 2]
            if n[2] < 0.25:
                continue
            try:
                place_strings(self, lambda s_: abs(s_ - a_g) < 0.030)
                qs = [q for _, qq in P.goto(q0, g + n * 0.06, R, OPEN, "probe: approach point") for q in qq]
                place_strings(self, lambda s_: abs(s_ - a_g) < 0.030)
                qs += P.line(qs[-1], g, R, OPEN, "probe: in beside the string")
                d = self._robot_string_gap(qs[-8:], a_g)
            except Failure as e:
                tried.append({"roll_deg": roll, "planner": str(e)[:100]})
                continue
            tried.append({"roll_deg": roll, "robot_to_other_string_mm": round(d * 1000, 1)})
            if best is None or d > best[2]:
                best = (roll, R, d)
            if d >= V.PATH_MARGIN:
                best = (roll, R, d)
                break
        if best is None:
            best = (None, rot, 0.0)
        self.notes.setdefault("nhf_approach_rolls", []).append(
            {"t": round(S.data.time, 3), "chosen_roll_deg": best[0], "robot_to_other_string_mm": round(best[2] * 1000, 1),
             "tried": tried})
        self._roll_cache = {"g": np.asarray(g).copy(), "t": S.data.time, "best": best}
        return best

    def grasp_rot(self, hole, so):
        rot = super().grasp_rot(hole, so)
        if not self._nhf_loop or self._nhf_target is None:
            return rot
        roll, R, d = self._choose_roll(self._nhf_target, rot)
        if d < V.PATH_MARGIN:
            raise Failure(f"no open-finger approach to the M07 leg with the robot {V.PATH_MARGIN * 1000:.0f} mm clear of the "
                          f"loop (best roll {roll} deg: {d * 1000:.1f} mm) - planner")
        return R

    def grasp_string_near(self, p_wanted, label):
        if not (self._nhf_loop and self._m07_tracking):
            return super().grasp_string_near(p_wanted, label)
        S = self.S
        s, _ = S.arc_from_tip(p_wanted)
        g = S.point_at_distance_from_tip(s)
        n = -self.rot[:, 2]
        self.goto(g + n * 0.06, OPEN, label + ": move to the approach point (clear of the loop)")
        self.line(g, OPEN, label + ": fingers in beside the string", APPROACH_SPEED)
        self.notes["m07_slid"] = True                             # M07Run: skip its own approach, follow + close here
        return super().grasp_string_near(p_wanted, label)

    def _next_grasp_plan(self, hole="M08-throat", q_from=None):
        """M07Run._next_grasp_plan with the approach point along the rolled hand's approach axis."""
        if not (self._m07_tracking and self._nhf_loop):
            return super()._next_grasp_plan(hole, q_from)
        S, P, h = self.S, self.P, _hole(self, M.WORK)
        hole = M.WORK
        so = -h["dir"]
        up = math.radians(M.tail_method.TAIL_UP_DEG)
        dup = so * math.cos(up) + np.array([0, 0, math.sin(up)])
        saved = (len(self.grasp_log or []), getattr(self, "_pull_line", None), getattr(self, "_tilt", None),
                 dict(getattr(self, "last_grasp", {}) or {}), self.rot.copy())
        try:
            S.arc_window = S.arc_from_tip(h["entry"])[0] + 0.03
            try:
                g = self.grasp_target(hole)
                g = S.point_at_distance_from_tip(S.arc_from_tip(g)[0])
            finally:
                S.arc_window = None
            self._nhf_target = g
            rot = self.grasp_rot(hole, so)
            info = dict(getattr(self, "last_grasp", {}) or {})
            _, pd, stroke = self.pull_dirs(hole, so, dup, M.STROKE_MAX)
        finally:
            if self.grasp_log is not None:
                del self.grasp_log[saved[0]:]
            self._pull_line, self._tilt, self.last_grasp, self.rot = saved[1], saved[2], saved[3], saved[4]
        q0 = S.data.qpos[S.arm.qadr].copy() if q_from is None else np.asarray(q_from, float).copy()
        above = g - rot[:, 2] * 0.06
        P.sync(S, [S.pad() if q_from is None else P.arm.fk(q0)[0], above])
        p1 = [q for _, qs in P.goto(q0, above, rot, OPEN, "check: to the approach point") for q in qs]
        P.sync(S, [above, g])
        p2 = P.line(p1[-1], g, rot, OPEN, "check: in beside the string")
        a_g = S.arc_from_A(g)[0]
        skip = self._stroke_skip()(a_g)
        cands = []
        for c in self.stroke_candidates(so, g - h["entry"]):
            place_strings(self, skip)
            try:
                c["path"] = self.plan_tracking_stroke(p2[-1], g, h["entry"], c["dir"], stroke, CLOSED_PLAN, "check: the stroke")
                wide = next((w for w in self.RELEASE_WIDE if P.collision(c["path"][-1], w) is None), None)
                c["problem"] = None if wide is not None else "no collision-free release opening at the stroke end"
                if c["problem"]:
                    c["path"] = None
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
        return {"g": g, "a_g": a_g, "stroke": stroke, "pull_dir": first["dir"], "approach": [q0] + p1 + p2,
                "pull": first["path"], "pull_problem": first["problem"], "grasp": info, "candidates": cands}

    def loop_head_mm(self):
        return round((self.at_hole_from_A(M.WORK) - self.at_hole_from_A(NEXT)) * 1000, 1)

    # ---- N steps -------------------------------------------------------------------------------------------------
    def _settle_local(self, p, label, tries=3):
        """Validation rule (local settling): string within GRASP_R of p moves < ZONE_SPEED in SETTLE_CHECKS
        consecutive SETTLE_DT windows, within SETTLE_MAX_S; up to `tries` bounded waits."""
        S = self.S
        rows = []
        for k in range(tries):
            ok, t0 = 0, S.data.time
            prev = S.string_points("A").copy()
            while S.data.time - t0 < V.SETTLE_MAX_S - 1e-9:
                S.wait(V.SETTLE_DT, f"{label}: robot still, the string settles")
                pts = S.string_points("A").copy()
                near = np.linalg.norm(pts - p, axis=1) <= V.GRASP_R
                v = float(np.linalg.norm(pts - prev, axis=1)[near].max() / V.SETTLE_DT) if near.any() else 0.0
                prev = pts
                rows.append({"t": round(S.data.time, 2), "near_mm_s": round(v * 1000, 2)})
                ok = ok + 1 if v < V.ZONE_SPEED else 0
                if ok >= V.SETTLE_CHECKS:
                    return rows
            self._rec(f"{label}: not settled after {V.SETTLE_MAX_S:.0f} s -> wait again", attempt=k + 1, last=rows[-1])
        raise Failure(f"{label}: string near the grasp point still moving {rows[-1]['near_mm_s']} mm/s after {tries} waits")

    def _setup_n(self, step):
        self._setup_m07(step)
        self.use_clamp, self.keep_clamp = True, True

    def n1(self):
        self._setup_n("N1")
        S = self.S
        r = self.partial

        def go():
            self._div_refs()
            if not S.closed["A"] or not self.clamp_hold("A")["squeeze_N"]:
                raise Failure("N1: clamp A does not hold M07")
            if self._holding():
                raise Failure("N1: the Panda already holds the string")
            r["before"] = {"tail_out_of_M07_head_mm": self.tail_out_mm(), "throat_loop_mm": self.loop_mm(),
                           "tip_mm": (S.tip() * 1000).round(1).tolist(), "clamp_A": self.clamp_hold("A")}
            out7 = -_hole(self, M.WORK)["dir"]
            self.rot = six_run.pinch_rot(out7)                     # hand x toward the tip (it turns 180 deg in N2)
            tries = []
            for lead in (LEAD, 0.040, 0.035):
                S.arc_window = 0.12
                try:
                    p = S.point_at_distance_from_tip(lead)
                finally:
                    S.arc_window = None
                r["settle"] = self._settle_local(p, "N1")
                S.arc_window = 0.12
                try:
                    p = S.point_at_distance_from_tip(lead)
                    g = self.grasp_string_near(p, f"N1: grasp end A {lead * 1000:.0f} mm behind its tip")
                    tries.append({"lead_mm": round(lead * 1000), "ok": True})
                    break
                except Failure as e:
                    tries.append({"lead_mm": round(lead * 1000), "ok": False, "why": str(e)[:200]})
                    if self._holding() or "did not grip" not in str(e) and "no collision-free" not in str(e) \
                            and "IK" not in str(e):
                        raise
                    self._rec("N1 grasp failed -> a point closer to the hole", why=str(e)[:200])
                    S.fingers(OPEN, "N1: reopen", 0.3)
                    self.line(S.pad() + [0, 0, 0.04], OPEN, "N1: lift", APPROACH_SPEED)
                finally:
                    S.arc_window = None
            else:
                raise Failure(f"N1: no grasp near the tip ({tries})")
            r["grasp"] = g
            r["tries"] = tries
            r["grip_behind_tip_mm"] = round(self.grip_point_arc() * 1000, 1)
            r["clamp_A"] = self.clamp_hold("A")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    # ---- P1 / P2 (2026-11-22, after N1 try 1: from after_M5a the 215 mm free tail's tip region kept moving 16-17 mm/s
    # for 30 s with no decay, so a grasp near the tip could not pass the 5 mm/s rule). From after_M4 instead: end A is
    # 68 mm out of M07-head and lies still; it is grasped near the tip and NOT let go while the slack is drawn out.
    P1_LEADS = (0.018, 0.022, 0.026, 0.015)
    P2_PULL = 0.150
    P2_RISE_DEG = 5.0
    P2_STEP = 0.015

    def p1(self):
        self._setup_n("P1")
        S = self.S
        r = self.partial

        def go():
            self._div_refs()
            if not S.closed["A"] or not self.clamp_hold("A")["squeeze_N"]:
                raise Failure("P1: clamp A does not hold M07")
            if self._holding():
                raise Failure("P1: the Panda already holds the string")
            h7 = _hole(self, M.WORK)
            out7 = -h7["dir"]
            r["before"] = {"tail_out_of_M07_head_mm": self.tail_out_mm(), "throat_loop_mm": self.loop_mm(),
                           "tip_mm": (S.tip() * 1000).round(1).tolist(), "clamp_A": self.clamp_hold("A")}
            pts = S.string_points("A")
            aA = self._arcA(pts)
            cands = []
            for lead in self.P1_LEADS:
                p = pts[int(np.argmin(abs(aA - lead)))]
                dmin = float(np.linalg.norm(pts[np.abs(aA - lead) > THT0.OWN_ARC] - p, axis=1).min())
                cands.append({"lead_mm": round(lead * 1000), "out_of_M07_head_mm": round(float((p - h7["entry"]) @ out7) * 1000, 1),
                              "nearest_other_string_mm": round(dmin * 1000, 1), "meets_13mm_rule": dmin >= THT0.FINGER_CLEAR})
            r["grasp_candidates"] = cands
            self.rot = six_run.pinch_rot(out7)                     # hand x toward the tip (it turns 180 deg in N2)
            tries = []
            for c in [c for c in cands if c["meets_13mm_rule"]]:
                lead = c["lead_mm"] / 1000
                S.arc_window = 0.10
                try:
                    p = S.point_at_distance_from_tip(lead)
                finally:
                    S.arc_window = None
                r["settle"] = self._settle_local(p, "P1")
                S.arc_window = 0.10
                try:
                    g = self.grasp_string_near(S.point_at_distance_from_tip(lead),
                                               f"P1: grasp end A {lead * 1000:.0f} mm behind its tip")
                    tries.append({"lead_mm": c["lead_mm"], "ok": True})
                    break
                except Failure as e:
                    tries.append({"lead_mm": c["lead_mm"], "ok": False, "why": str(e)[:200]})
                    if self._holding():
                        raise
                    self._rec("P1 grasp failed -> next grasp point", why=str(e)[:200])
                    S.fingers(OPEN, "P1: reopen", 0.3)
                    self.line(S.pad() + [0, 0, 0.04], OPEN, "P1: lift", APPROACH_SPEED)
                finally:
                    S.arc_window = None
            else:
                raise Failure(f"P1: no grasp near the tip ({tries})")
            r.update({"grasp": g, "tries": tries, "grip_behind_tip_mm": round(self.grip_point_arc() * 1000, 1),
                      "clamp_A": self.clamp_hold("A")})
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def p2(self):
        self._setup_n("P2")
        S = self.S
        r = self.partial

        def go():
            self._div_refs()
            if not self._holding():
                raise Failure("P2: the Panda does not hold end A")
            h7 = _hole(self, M.WORK)
            out7 = -h7["dir"]
            d = line_dir(out7, self.P2_RISE_DEG)
            tail0, loop0, arc0, pad0 = self.tail_out_mm(), self.loop_mm(), self.grip_point_arc(), S.pad()
            S.clamp(False, "P2: clamp A opens on M07 (the Panda holds end A)")
            S.closed["A"] = False
            S.wait(0.3, "P2: clamp A open")
            self._closed_skip = self._carry_skip()
            rows = []
            try:
                n = int(round(self.P2_PULL / self.P2_STEP))
                for k in range(1, n + 1):
                    self.line(pad0 + d * self.P2_STEP * k, CLOSED_PLAN, f"P2: draw end A out of M07-head ({k}/{n})",
                              M.tail_method.TAIL_SPEED)
                    f = float(S.grip_detail()["pull"] @ d)
                    slip = abs(self.grip_point_arc() - arc0)
                    row = {"k": k, "t": round(S.data.time, 2), "hand_mm": round(float((S.pad() - pad0) @ d) * 1000, 1),
                           "tail_out_mm": self.tail_out_mm(), "pull_N": round(f, 3), "slip_mm": round(slip * 1000, 2)}
                    rows.append(row)
                    why = None
                    if f > T4.PULL_STOP_N:
                        why = f"pull force {f:.2f} N > {T4.PULL_STOP_N} N"
                    elif slip > T4.GRIP_SLIP_STOP:
                        why = f"string slipped {slip * 1000:.2f} mm in the fingers"
                    elif k >= 2:
                        why = V.feed_failure(row["hand_mm"] / 1000, (row["tail_out_mm"] - tail0) / 1000)
                    if why:
                        raise Failure(f"P2: safety stop: {why}")
            finally:
                self._closed_skip = None
                r["rows"] = rows
            S.closed["A"] = True
            S.clamp(True, "P2: clamp A closes on M07 (the Panda still holds)")
            S.wait(0.5, "P2: clamp A closed")
            r.update({"tail_out_before_after_mm": [tail0, self.tail_out_mm()], "throat_loop_before_after_mm": [loop0, self.loop_mm()],
                      "max_pull_N": max(x["pull_N"] for x in rows), "max_slip_mm": max(x["slip_mm"] for x in rows),
                      "grip_behind_tip_mm": round(self.grip_point_arc() * 1000, 1), "clamp_A": self.clamp_hold("A")})
            if not r["clamp_A"]["squeeze_N"]:
                raise Failure("P2: clamp A closed on M07 but does not squeeze")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    # ---- P3 / P4 (2026-11-22, after N3 tries 1-2: the end released in M06-head sprang back out of the bore - the stiff
    # U-loop and its weight pull it out axially; nothing in the bore holds it axially. So the end is held until clamp A
    # closes on M06: ONE push of ~108 mm with the grip LONG_LEAD behind the tip, as A10's one push past clamp A).
    LONG_LEAD = 0.106
    P4_LINES = ((-20, -10), (-30, -20), (-30, 0), (0, -10), (-45, -20))
    P4_PULLS = (0.250, 0.200)

    def p3(self):
        self._setup_n("P3")
        S, P = self.S, self.P
        r = self.partial

        def go():
            self._div_refs()
            if not self._holding() or not S.closed["A"]:
                raise Failure("P3: needs the Panda holding end A and clamp A closed on M07")
            rows = []
            while self.grip_point_arc() < self.LONG_LEAD - 0.002:
                lead0 = self.grip_point_arc()
                S.arc_window = 0.20
                try:
                    u = unit(S.point_at_distance_from_tip(max(lead0 - 0.010, 0.0)) - S.point_at_distance_from_tip(lead0 + 0.010))
                finally:
                    S.arc_window = None
                self.fwd = u                                       # along the string, toward the tip
                step = min(six_run.A10_SLIDE_BACK, self.LONG_LEAD - lead0)
                q = S.data.qpos[S.arm.qadr].copy()
                P.sync(S, [S.pad()])
                w = next((w for w in self.SLIDE_OPEN if P.collision(q, w) is None), OPEN)
                self.release("P3: release (clamp A holds M07)")
                S.fingers(w, "P3: open for the slide", 0.3)
                self.line(S.pad() - u * step, w, "P3: slide back along the straight tail (open)", APPROACH_SPEED)
                off = self.centre_open_fingers_on_string("P3")
                S.fingers(OPEN, "P3: normal opening around the string", 0.3)
                g = self.grasp("P3: regrasp")
                rows.append({"t": round(S.data.time, 2), "lead_before_mm": round(lead0 * 1000, 1),
                             "lead_after_mm": round(self.grip_point_arc() * 1000, 1), "slide_open_mm": round(w * 1000, 1),
                             "string_off_pad_centre_mm": off, "grip_N": g["finger_force_N"]})
                if len(rows) > 10:
                    raise Failure("P3: the grip does not advance along the string")
            r.update({"regrips": rows, "grip_behind_tip_mm": round(self.grip_point_arc() * 1000, 1),
                      "tail_out_mm": self.tail_out_mm(), "clamp_A": self.clamp_hold("A")})
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def p4(self):
        self._setup_n("P4")
        S, P = self.S, self.P
        r = self.partial

        def go():
            self._div_refs()
            if not self._holding():
                raise Failure("P4: the Panda does not hold end A")
            out7 = -_hole(self, M.WORK)["dir"]
            pad0, arc0, tail0, loop0 = S.pad(), self.grip_point_arc(), self.tail_out_mm(), self.loop_mm()
            self._closed_skip = self._carry_skip()
            q0 = S.data.qpos[S.arm.qadr].copy()
            plan, tried = None, []
            for hd, rise in self.P4_LINES:
                c = math.radians(hd)
                hz = unit(out7 * math.cos(c) + np.array([1.0, 0, 0]) * math.sin(c))
                d = hz * math.cos(math.radians(rise)) + np.array([0, 0, math.sin(math.radians(rise))])
                for L in self.P4_PULLS:
                    try:
                        self._sync(pad0 + d * L, CLOSED_PLAN)
                        P.line(q0, pad0 + d * L, self.rot, CLOSED_PLAN, "P4: check the pull")
                        plan = (hd, rise, d, L)
                        break
                    except Failure as e:
                        tried.append({"heading": hd, "rise": rise, "pull_mm": round(L * 1000), "planner": str(e)[:120]})
                if plan:
                    break
            r["pull_line_tried"] = tried
            if plan is None:
                raise Failure(f"P4: no planner-accepted second pull ({tried[-3:]})")
            hd, rise, d, L = plan
            r["pull_line"] = {"heading_deg": hd, "rise_deg": rise, "pull_mm": round(L * 1000)}
            if S.closed["A"] or S.clamp_closed:
                S.clamp(False, "P4: clamp A opens on M07 (the Panda holds end A)")
            S.closed["A"] = False
            S.wait(0.3, "P4: clamp A open")
            rows = []
            try:
                n = int(math.ceil(L / self.P2_STEP))
                for k in range(1, n + 1):
                    self.line(pad0 + d * min(L, self.P2_STEP * k), CLOSED_PLAN, f"P4: draw end A out ({k}/{n})",
                              M.tail_method.TAIL_SPEED)
                    f = float(S.grip_detail()["pull"] @ d)
                    slip = abs(self.grip_point_arc() - arc0)
                    row = {"k": k, "t": round(S.data.time, 2), "hand_mm": round(float((S.pad() - pad0) @ d) * 1000, 1),
                           "tail_out_mm": self.tail_out_mm(), "pull_N": round(f, 3), "slip_mm": round(slip * 1000, 2)}
                    rows.append(row)
                    why = None
                    if f > T4.PULL_STOP_N:
                        why = f"pull force {f:.2f} N > {T4.PULL_STOP_N} N"
                    elif slip > T4.GRIP_SLIP_STOP:
                        why = f"string slipped {slip * 1000:.2f} mm in the fingers"
                    elif k >= 2:
                        why = V.feed_failure(row["hand_mm"] / 1000, (row["tail_out_mm"] - tail0) / 1000)
                    if why:
                        raise Failure(f"P4: safety stop: {why}")
            finally:
                self._closed_skip = None
                r["rows"] = rows
            r.update({"tail_out_before_after_mm": [tail0, self.tail_out_mm()], "throat_loop_before_after_mm": [loop0, self.loop_mm()],
                      "max_pull_N": max(x["pull_N"] for x in rows), "max_slip_mm": max(x["slip_mm"] for x in rows),
                      "grip_behind_tip_mm": round(self.grip_point_arc() * 1000, 1),
                      "clamp_A": "open (stays open for the carry: slack can follow through M07; the Panda holds end A)"})
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def _carry_skip(self):
        def make(_a_g):
            a_h = self.at_hole_from_A(M.WORK)
            return lambda s_: s_ <= a_h + SL.HELD_MARGIN        # end A's tail moves with the hand
        return make

    def n2(self):
        self._setup_n("N2")
        S = self.S
        r = self.partial

        def go():
            self._div_refs()
            if not self._holding():
                raise Failure("N2: the Panda does not hold end A")
            self._closed_skip = self._carry_skip()
            try:
                r.update(six_run.SixRun.carry_to(self, NEXT, "M06-throat"))
            finally:
                self._closed_skip = None
            r["head_loop_mm"] = self.loop_head_mm()
            r["side_B"] = self.side_B_clearance()
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def _past_needed(self):
        return CLAMP_A_DEPTH + JAW[1] + PAST_JAWS

    def n3(self):
        self._setup_n("N3")
        S = self.S
        r = self.partial

        def go():
            self._div_refs()
            self.use(NEXT, "M06-throat")
            self._closed_skip = self._carry_skip()
            try:
                res = self._push_into(self.head, self.head["length"] + self._past_needed(), "N3: insert into M06-head",
                                      max_pushes=1)
            finally:
                self._closed_skip = None
            r.update(res)
            r["target_past_M06_head_inner_end_mm"] = round(self._past_needed() * 1000, 1)
            r["head_loop_mm"] = self.loop_head_mm()
            r["clamp_A_on_M07"] = self.clamp_hold("A")
            if not self._holding():
                raise Failure("N3: the Panda must still hold end A at the end of the pushes")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    SLIDE_OPEN = (fc_run.WIDE_OPEN, 0.0045, 0.0035)          # per finger, planner-checked at each release

    def _push_into(self, h, target, label, max_pushes=16):
        """six_run.SixRun.s10 (A10: aim while outside, string onto the axis once inside, push to WALL_CLEAR, release,
        slide back A10_SLIDE_BACK, centre the open fingers on the string, regrasp), with one change (N3 try 1,
        2026-11-22: after the release the string sagged onto the right finger, 1.06 N > 1 N, during the slide back
        at the 1.5 mm normal opening): the fingers open to the widest planner-checked SLIDE_OPEN for the slide back."""
        S, P = self.S, self.P
        u = h["dir"]
        limit = h["entry"] - u * six_run.WALL_CLEAR
        strokes = self.partial.setdefault("strokes", [])
        for k in range(max_pushes):
            st = {}
            if self.tip_progress() < 0.002:
                corr = []
                for _ in range(3):
                    off = S.tip() - h["entry"]
                    off -= u * (off @ u)
                    corr.append(round(float(np.linalg.norm(off)) * 1000, 2))
                    if np.linalg.norm(off) < 0.0003:
                        break
                    self.line(S.pad() - off, CLOSED_PLAN, f"{label}: aim the end at the hole", APPROACH_SPEED / 2)
                    S.wait(0.3, "hold")
                st["aim_offsets_mm"] = corr
            else:
                p = S.pad()
                on_axis = h["entry"] + u * float((p - h["entry"]) @ u)
                st["grip_off_axis_before_mm"] = round(float(np.linalg.norm(p - on_axis)) * 1000, 2)
                if st["grip_off_axis_before_mm"] > 0.3:
                    self.line(on_axis, CLOSED_PLAN, f"{label}: string onto the hole axis", APPROACH_SPEED / 2)
            arc0, tip0, pad0, pen0 = self.grip_point_arc(), S.tip(), S.pad(), S.max_pen["value"]
            S.mark(f"{label}: push {k + 1}")
            self.line(limit, CLOSED_PLAN, f"{label}: push {k + 1}", six_run.m1.PUSH_SPEED)
            st.update({"pad_moved_mm": round(float((S.pad() - pad0) @ u) * 1000, 2),
                       "tip_moved_mm": round(float((S.tip() - tip0) @ u) * 1000, 2),
                       "slip_in_grip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                       "tip_past_inner_end_mm": round((self.tip_progress() - h["length"]) * 1000, 1)})
            strokes.append(st)
            if S.max_pen["value"] < min(pen0, -0.000625):
                raise Failure(f"{label}: push {k + 1}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
            if st["tip_moved_mm"] < 0.6 * st["pad_moved_mm"]:
                raise Failure(f"{label}: push {k + 1}: the string does not follow the hand (slips or buckles)")
            if self.tip_progress() >= target - 0.001:
                return {"strokes": strokes, "end_past_inner_end_mm": round((self.tip_progress() - h["length"]) * 1000, 1)}
            if k + 1 >= max_pushes:
                raise Failure(f"{label}: end {(self.tip_progress() - h['length']) * 1000:.1f} mm past the inner end after "
                              f"{k + 1} push(es), {(target - h['length']) * 1000:.1f} mm needed (the Panda still holds)")
            q = S.data.qpos[S.arm.qadr].copy()
            P.sync(S, [S.pad()])
            w = next((w for w in self.SLIDE_OPEN if P.collision(q, w) is None), OPEN)
            st["slide_open_mm"] = round(w * 1000, 1)
            tip_before = S.tip()
            self.release(f"{label}: release")
            S.fingers(w, f"{label}: open the fingers for the slide back", 0.3)
            self.line(S.pad() - u * six_run.A10_SLIDE_BACK, w, f"{label}: slide back along the string (open)", APPROACH_SPEED)
            st["string_off_pad_centre_before_regrasp_mm"] = self.centre_open_fingers_on_string(label)
            S.fingers(OPEN, f"{label}: fingers to the normal opening around the string", 0.3)
            g = self.grasp(f"{label}: regrasp")
            st["string_moved_while_not_held_mm"] = round(float((S.tip() - tip_before) @ u) * 1000, 2)
            st["regrasp_force_N"] = g["finger_force_N"]
        raise Failure(f"{label}: target not reached after {max_pushes} pushes")

    def n4(self):
        self._setup_n("N4")
        S, P = self.S, self.P
        r = self.partial

        def go():
            self._div_refs()
            self.use(NEXT, "M06-throat")
            if not self._holding():
                raise Failure("N4: the Panda must hold end A while clamp A moves")
            r["before"] = {"clamp_A": self.clamp_hold("A"), "clamp_joints": self._clamp_joints(),
                           "end_past_M06_head_inner_end_mm": round((self.tip_progress() - self.head["length"]) * 1000, 1)}
            self._clamp_moving = True
            try:
                S.active = "A"
                if S.closed["A"] or S.clamp_closed:
                    S.clamp(False, "N4: clamp A opens on M07 (the Panda holds end A)")
                S.closed["A"] = False
                spot = scene_fc._clamp_spot(NEXT, CLAMP_A_DEPTH)
                r["move"] = self.move_clamp("A", spot, NEXT, center_on_string=True)
                S.wait(0.3, "N4: clamp A open around M06")
                S.closed["A"] = True
                S.clamp(True, "N4: clamp A closes on M06 (the Panda still holds)")
                S.wait(0.5, "N4: clamp A closed on M06")
            finally:
                self._clamp_moving = False
            ref = self._div_refs()
            ref["clamp_joints"] = self._clamp_joints()
            ref["clamp_joints_rereferenced_after_N4"] = round(S.data.time, 3)
            h = self.clamp_hold("A")
            r["clamp_A_on_M06"] = h
            r["end_beyond_clamp_A_jaws_mm"] = round(float((S.tip() - S.jaw_center()) @ self.fwd - JAW[1]) * 1000, 2)
            if not h["squeeze_N"]:
                raise Failure("N4: clamp A closed on M06 but does not squeeze the string")
            if r["end_beyond_clamp_A_jaws_mm"] < 9.0:
                raise Failure(f"N4: end A only {r['end_beyond_clamp_A_jaws_mm']} mm beyond clamp A's jaws (>= 9 mm for the "
                              f"later grasp beyond the jaws)")
            self._set_tip_ref()
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def n5(self):
        self._setup_n("N5")
        S, P = self.S, self.P
        r = self.partial

        def go():
            self._div_refs()
            self.use(NEXT, "M06-throat")
            q = S.data.qpos[S.arm.qadr].copy()
            P.sync(S, [S.pad()])
            opts = {f"{w * 1000:.1f}": (P.collision(q, w) or "ok") for w in (fc_run.WIDE_OPEN, 0.0045, 0.0035, OPEN)}
            w = next((float(k) / 1000 for k, v in opts.items() if v == "ok"), None)
            r["release_planner"] = opts
            if w is None:
                raise Failure(f"N5: no collision-free release opening at the push end ({opts})")
            S.set_grip_force(tm.RELAX_FORCE, "N5: relax the grip slowly", ramp=tm.RELAX_TIME)
            S.wait(0.5, "N5: relax the grip slowly")
            self.release("N5: release (clamp A holds end A in M06)")
            S.set_grip_force(self.grip, "N5: fingers open", ramp=0.1)
            S.fingers(w, "N5: open the fingers", 0.4)
            self.line(S.pad() + [0, 0, 0.03], w, "N5: lift", APPROACH_SPEED)
            S.fingers(OPEN, "N5: fingers back to the normal opening", 0.3)
            S.wait(2.0, "N5: end A left in clamp A")
            r["release_mm"] = round(w * 1000, 1)
            r["after"] = {"clamp_A": self.clamp_hold("A"), "head_loop_mm": self.loop_head_mm(),
                          "throat_loop_mm": self.loop_mm(), "side_B": self.side_B_clearance(),
                          "end_A_moved_in_clamp_A_mm": round(self.clamp_hold("A")["string_at_jaws_from_end_A_mm"]
                                                             - self.notes["nhf_tip_ref"], 3)}
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def _n6(self, k):
        self._nhf_loop = True
        try:
            r = self._head_pull(f"N6{'abcdefgh'[k - 1]}", snug=False)
        finally:
            self._nhf_loop = False
        r["head_loop_mm"] = self.loop_head_mm()
        return r

    def n7(self):
        self._nhf_loop = True
        try:
            r = self._head_pull("N7", snug=True)
        finally:
            self._nhf_loop = False
        r["head_loop_mm"] = self.loop_head_mm()
        return r

    # ---- Q1 / Q2 (2026-11-22, after P3: a released straight tail of 218 mm sagged 31 mm at the grip, so walking the
    # grip back along a free tail fails; and a free tail >= ~150 mm never passes the settling rule ~106 mm behind its
    # tip (after_M5a recording, 30 s, validator metric). The validated M5a / M5b pair instead: a shorter first stroke
    # leaves a ~165 mm tail, and M5b's grasp 48 mm outside M07-head (13 mm from side B) is then ~110 mm behind the tip).
    def pull_tail(self, hole, label, stop_check, **kw):
        if self._grasp_only:
            def stop_check():
                return ("grasp only (next-hole-first: the Panda keeps holding)",
                        {"loop_mm": self.loop_mm(), "tail_out_mm": self.tail_out_mm()}, False)
        return super().pull_tail(hole, label, stop_check, **kw)

    def q1(self):
        old = M.STROKE_MAX
        M.STROKE_MAX = self.Q1_STROKE
        try:
            return self._head_pull("Q1", snug=False)
        finally:
            M.STROKE_MAX = old

    def q2(self):
        self._grasp_only = True
        try:
            r = self._head_pull("Q2", snug=False)
        finally:
            self._grasp_only = False
        lead = self.grip_point_arc()
        r["grip_behind_tip_mm"] = round(lead * 1000, 1)
        r["clamp_A"] = self.clamp_hold("A")
        if not self._holding():
            raise Failure("Q2: the Panda does not hold the string after the grasp")
        lo, hi = self.Q2_LEAD_RANGE
        if not lo <= lead <= hi:
            raise Failure(f"Q2: grip {lead * 1000:.1f} mm behind the tip; the one push into M06-head needs "
                          f"{lo * 1000:.0f}-{hi * 1000:.0f} mm (the Panda still holds)")
        return r

    # ---- T: the single moving reserve loop (reserve_loop.py) ----------------------------------------------------
    RL_RETRIES = 3

    def _t(self, k):
        step = f"T{k:02d}"
        self._setup_n(step)
        S = self.S
        r = self.partial
        n = self.notes

        def go():
            self._div_refs()
            self.use(NEXT, "M06-throat")
            if "rl_start" not in n:
                n["rl_start"] = self.rl_metrics()                  # the completion's reference (after_N5)
                n["rl_start"]["checkpoint"] = "after_N5"
            takeup = bool(getattr(self, "rl_takeup", False))
            if takeup and "rl_takeup_from" not in n:               # 2026-11-23: the 1 N snug (T06) is superseded
                n["rl_takeup_from"] = {"step": step, "old_snug": n.pop("rl_snug", None),
                                       "old_snug_done": n.pop("rl_snug_done", None), "metrics": self.rl_metrics()}
                n["rl_takeup_strokes"] = []
            if n.get("rl_snug_done"):
                r["skipped"] = ("the old loop is taken up as far as the force ceiling allows - the completion check is TC"
                                if takeup else "the old loop is snug (1 N) - the completion check is TC")
                return r
            if self._holding():
                raise Failure(f"{step}: the hand holds the string at the start of a transfer stroke")
            m = self.rl_metrics()
            snug = m["old_loop_mm"] < RL.RL_SNUG_FROM * 1000 and not takeup
            takeup = takeup and m["old_loop_mm"] < RL.RL_SNUG_FROM * 1000
            self._rl_exclude = set(getattr(self, "rl_pre_exclude", {}).get(step, set()))
            for att in range(1, self.RL_RETRIES + 1):
                try:
                    res = self.rl_stroke(step, snug=snug, takeup=takeup)
                    break
                except Failure as e:
                    msg = str(e)
                    recoverable = (not self._holding() and S.closed["A"]
                                   and any(x in msg for x in ("did not grip", "planner", "no collision-free", "no IK",
                                                              "not settled", "still moving")))
                    if recoverable and att < self.RL_RETRIES:
                        last = (n.get("rl_plans") or [{}])[-1].get("chosen") or {}
                        if last:
                            self._rl_exclude.add((last["s"], last["roll"]))
                        self._rec(f"{step}: recoverable -> another grasp (s, roll) on the loop", attempt=att,
                                  why=msg[:300], excluded=sorted(self._rl_exclude))
                        if any(x in msg for x in ("did not grip",)):
                            S.fingers(OPEN, f"{step}: fingers open again", 0.3)
                            self.line(S.pad() + [0, 0, RL.RL_LIFT], OPEN, f"{step}: lift away from the loop",
                                      APPROACH_SPEED)
                        continue
                    raise
            r.update(res)
            if snug and str(res["pull"]["ended_because"]).startswith("snug"):
                n["rl_snug_done"] = True
                n["rl_snug"] = {"step": step, "max_pull_N": res["pull"]["max_pull_N"],
                                "old_loop_at_release_mm": res["pull"]["old_loop_at_release_mm"],
                                "ended_because": res["pull"]["ended_because"]}
            if takeup:
                ts = n["rl_takeup_strokes"]
                ts.append({"step": step, "max_pull_N": res["pull"]["max_pull_N"],
                           "old_loop_at_release_mm": res["pull"]["old_loop_at_release_mm"],
                           "old_loop_before_mm": res["before"]["old_loop_mm"], "old_loop_after_mm": res["after"]["old_loop_mm"],
                           "ended_because": res["pull"]["ended_because"]})
                net = res["before"]["old_loop_mm"] - res["after"]["old_loop_mm"]
                end = str(res["pull"]["ended_because"]).startswith("takeup")
                if end or len(ts) >= RL.RL_TAKEUP_STROKES or net < RL.RL_TAKEUP_STALL_MM * 5:
                    n["rl_snug_done"] = True                       # no further take-up at <= the ceiling: TC measures
                    n["rl_snug"] = {"step": step, "max_pull_N": max(x["max_pull_N"] for x in ts),
                                    "old_loop_at_release_mm": res["pull"]["old_loop_at_release_mm"],
                                    "ended_because": res["pull"]["ended_because"]
                                    + ("" if end else f" (take-up ends: net {net:.1f} mm after release, {len(ts)} strokes)"),
                                    "mode": "adaptive take-up <= 3.5 N (4 N stop)"}
            r["completion_now"] = self.rl_completion(snug=n.get("rl_snug"))
            n.setdefault("rl_per_stroke", []).append(
                {"step": step, "snug": snug, "takeup": takeup, "grasp_s_mm": res["plan"]["s"], "roll_deg": res["plan"]["roll"],
                 "robot_gap_mm": res["plan"]["robot_gap_mm"], "hand_mm": res["pull"]["hand_mm"],
                 "fed_mm": res["pull"]["fed_mm"], "transferred_mm": res["transferred_mm"],
                 "new_loop_gained_mm": res["new_loop_gained_mm"], "max_pull_N": res["pull"]["max_pull_N"],
                 "max_slip_mm": res["pull"]["max_slip_mm"], "ended_because": res["pull"]["ended_because"],
                 "grew_back_after_release_mm": res["old_loop_grew_back_after_release_mm"],
                 "old_loop_mm": res["after"]["old_loop_mm"], "new_loop_mm": res["after"]["new_loop_mm"]})
            print(f"    {step}: {json.dumps(n['rl_per_stroke'][-1], default=float)}", flush=True)
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def tc(self):
        self._setup_n("TC")
        S = self.S
        r = self.partial
        n = self.notes

        def go():
            self._div_refs()
            if not n.get("rl_snug_done"):
                raise Failure(f"TC: the old loop is not snug yet ({self.rl_metrics()['old_loop_mm']} mm) after T01-T40")
            if self._holding():
                raise Failure("TC: the hand still holds the string")
            watch = [self.rl_metrics()]
            nw = int(round(M.M07Run.CLAMP_WATCH))
            for i in range(nw):                                     # the old loop each second: is the residual stable?
                S.wait(M.M07Run.CLAMP_WATCH / nw, f"TC watch {i + 1}/{nw}: the Panda has let go; does M07 stay seated?")
                watch.append(self.rl_metrics())
            m = watch[-1]
            regrow = round(m["old_loop_mm"] - n["rl_snug"]["old_loop_at_release_mm"], 1)
            c = self.rl_completion(m, snug=n["rl_snug"], regrow_mm=regrow)
            r.update({"metrics": m, "completion": c, "reference_after_N5": n["rl_start"],
                      "per_stroke": n.get("rl_per_stroke"), "division": self._division(),
                      "side_B": self.side_B_clearance(),
                      "watch_old_loop_mm": [x["old_loop_mm"] for x in watch],
                      "watch_old_slack_mm": [x["old_slack_mm"] for x in watch],
                      "watch_old_bulge_mm": [x["old_bulge_mm"] for x in watch],
                      "old_loop_change_in_last_s_mm": round(watch[-1]["old_loop_mm"] - watch[-2]["old_loop_mm"], 1)})
            print(f"    TC completion: {json.dumps(c, default=float)}", flush=True)
            print(f"    TC watch old loop (mm, each s): {r['watch_old_loop_mm']}", flush=True)
            thread = ("transferred_to_new_loop", "main_W_seated_straight", "snug_by_force_not_tension", "tip_still_in_clamp_A")
            if not c["complete"] and getattr(self, "rl_takeup", False) and all(c[k]["ok"] for k in thread):
                stable = abs(r["old_loop_change_in_last_s_mm"]) <= 0.5
                r["m07_status"] = {
                    "M07_threaded": True,
                    "slack_transfer": "completed as far as safely feasible (take-up stopped: "
                                      + str(n["rl_snug"]["ended_because"]) + ")",
                    "original_completion_criteria_met": False,
                    "failed_criteria": [k for k, v in c.items() if isinstance(v, dict) and not v["ok"]],
                    "residual_old_loop_stable": stable,
                    "label": "PARTIALLY SEATED - residual old loop (string-model stiffness); not fully seated",
                    "final_tensioning": "not performed"}
                n["m07_partial"] = r["m07_status"]
                print(f"    TC: M07 PARTIALLY SEATED: {json.dumps(r['m07_status'], default=float)}", flush=True)
                if not stable:
                    raise Failure(f"TC: residual old loop still moving ({r['old_loop_change_in_last_s_mm']} mm in the last s)")
                return r
            if not c["complete"]:
                bad = [k for k, v in c.items() if isinstance(v, dict) and not v["ok"]]
                raise Failure(f"TC: M07 NOT complete - failed: {bad}")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def n8(self):
        self._nhf_loop = True
        try:
            r = self.m7()                                          # clamp A already closed (on M06): release, 3 s watch
        finally:
            self._nhf_loop = False
        r["head_loop_mm"] = self.loop_head_mm()
        r["end_A_moved_in_clamp_A_since_N4_mm"] = round(self.clamp_hold("A")["string_at_jaws_from_end_A_mm"]
                                                        - self.notes["nhf_tip_ref"], 3)
        a6, a7h = self.at_hole_from_A(NEXT), self.at_hole_from_A(M.WORK)
        r["string_budget"]["end_A_in_M06_from_entry_mm"] = round(a6 * 1000, 1)
        r["string_budget"]["loop_M07_head_to_M06_head_mm"] = round((a7h - a6) * 1000, 1)
        r["string_budget"]["enough_for_M06"] = None
        return r


for _k in range(1, 9):
    setattr(NHFRun, f"n6_{_k}", (lambda k: lambda self: self._n6(k))(_k))
for _k in range(1, 41):
    setattr(NHFRun, f"t_{_k}", (lambda k: lambda self: self._t(k))(_k))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="Q1")
    ap.add_argument("--to", dest="stop", default="N8")
    ap.add_argument("--load-dir", default=str(SL.CKPT / "m07"))
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--exclude", action="append", default=[], help="STEP:S_MM:ROLL grasp to skip (failed before)")
    ap.add_argument("--out", default=str(OUT), help="checkpoint output directory (T steps 2026-11-23: nhf_transfer)")
    ap.add_argument("--takeup", action="store_true",
                    help="below RL_SNUG_FROM: adaptive take-up strokes (<= 3.5 N, 4 N stop) instead of the 1 N snug")
    a = ap.parse_args()
    OUT = Path(a.out)
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    run = NHFRun(a.load_dir, OUT, a.tag)
    run.rl_takeup = a.takeup
    run.rl_pre_exclude = {}
    for e in a.exclude:                                          # STEP:S_MM:ROLL, a grasp that failed before
        st_, s_, r_ = e.split(":")
        run.rl_pre_exclude.setdefault(st_, set()).add((int(s_), int(r_)))
    print(json.dumps(run.run(a.start, a.stop, TT.TM.START), indent=1, default=float)[:8000])
    if (OUT / "after_TC.pkl").exists() and run.log and run.log[-1]["step"] == "TC" and run.log[-1]["ok"]:
        if run.notes.get("m07_partial"):
            shutil.copy(OUT / "after_TC.pkl", OUT / "after_M07_partially_seated.pkl")
            print("M07 threaded, PARTIALLY SEATED (not complete): checkpoint", OUT / "after_M07_partially_seated.pkl",
                  flush=True)
        else:
            shutil.copy(OUT / "after_TC.pkl", OUT / "after_M07.pkl")
            print("M07 complete: checkpoint", OUT / "after_M07.pkl", flush=True)
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
