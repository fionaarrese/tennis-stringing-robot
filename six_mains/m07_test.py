r"""
m07_test.py - main M07 with end A, from the validated step L state (checkpoints/step_L/after_LC.pkl, read only),
2026-11-20. User-authorised autonomous run; planner study: diagnostics/m07_feasibility/RESULTS.md.

Two clamps: clamp B stays closed on M08 (the division) the whole time; clamp A (on M07, near the throat) is the
moving tip holder - it closes before EVERY Panda release and opens only after the Panda holds the string.

Steps (one checkpoint each, in checkpoints/m07/):
  M0   side B laid toward the M09 side (+x), away from the M07-head work area. Planned first (approach, grasp,
       carry, release, lift); the carry chord is kept shorter than the string between M08-head and the grip, so
       nothing pulls on clamp B; the carry stops early if the string at M08-head moves 0.5 mm or the pull exceeds
       1 N. No feasible plan = skipped (the 13 mm open-finger rule is then checked before every head grasp).
  M1   A12 (run 11): grasp end A 5.5 mm beyond clamp A's jaws while clamp A is closed; clamp A opens only once
       both fingers grip (>= 2 N each)
  M3   A13 (run 11): pull across M07 to 4 mm from M07-head's inner wall
  M4   A14 (run 11): careful pushes until the end is 30 mm out of M07-head (validated 4 mm stop and narrow
       release; the wider opening needs a 7 mm stop - both checked by the planner and logged); clamp A closes
       before every release; then release and lift
  M5a-h  hand over hand at M07-head (step L's validated stroke): pre-settling, reach-based settling, grasp
       12+ mm outside the hole (13 mm open-finger rule), string-tracking pull <= 150 mm along the first
       planner-accepted line (heading -30 deg / rise 20 deg first: away from side B), clamp A closes, wide
       release (15/12/10/5.6 mm, planner-checked), lift 50 mm. Strokes never take the loop below 150 mm.
  M6   final snug: the same stroke, force-limited at 1 N (fc_run.A15_SNUG_FORCE) or until the loop stops getting
       shorter (validated A15/A24 rules); the Panda still holds at the end
  M7   clamp A closes on M07 while the Panda holds; slow grip relax; wide release; lift; 3 s watch: clamp A must
       hold (string in its jaws <= 1 mm), the division must not move; checkpoint after_M07.pkl

Hard stops (unchanged limits): string-solid overlap 0.625 mm, finger-string 300 N, robot-solid contact, robot on
loose string 1 N / 10 mm drag or in the active section, open clamp > 2 N, pull 4 N, grip slip 1 mm, the string not
advancing (< 50 %), hand turn 10 deg, clamp-frame / clamp-robot contact, clamp B jaws or M08-head string moving
> 1 mm (the division), clamp joints moving, kinetic-energy jump. Bounded recoveries (<= 3 per issue, logged in
notes["m07_recoveries"]): settling not ready (more pre-settling), planner rejection before motion (next grasp point
farther out), release opening (narrower validated opening).

Unchanged: string physics, 0.5 ms, V-groove fingertips, Setting A finger contact (from L4, re-applied), racket and
TF7000 geometry, every limit.

    .venv\Scripts\python.exe six_mains\m07_test.py                        (M0 .. M7 from step_L/after_LC)
    .venv\Scripts\python.exe six_mains\m07_test.py --from M5c --load-dir six_mains\checkpoints\m07   (resume)
"""
import argparse
import json
import math
import shutil
import time
from pathlib import Path

import mujoco
import numpy as np

import step_L_test as SL
from step_L_test import (TT, T, CLOSED_PLAN, OPEN, APPROACH_SPEED, Failure, m1, V, tail_method, fc_run, scene_fc,
                         place_strings, unit, angle_deg, line_dir, rot_along, HELD_MARGIN)
import tip_holder_test as THT0
import tip_holder_test3 as T3
import tip_holder_test4 as T4
import two_mains_run as tm
from step_L_feasibility import goto_q

OUT = SL.CKPT / "m07"
TAG = "_m07"
WORK = "M07-head"
STROKE_MAX = 0.135           # m of hand travel per stroke (user: up to ~150 mm; 135 mm since M5c try 2: the unloaded
                             # release pose ~185 mm from M07-head leaves the elbow room to retreat - planner grid)
LOOP_AFTER_STROKES = 0.150   # strokes never take the throat loop below this; the rest is the 1 N snug (M6)
STROKE_MIN = 0.040           # a stroke shorter than this is not worth a grasp: go to the snug
SNUG_FINE_BELOW = 0.120      # snug: 2 mm increments at the slow speed once the loop is shorter than this
SNUG_GRIPS = 3
DIV_LIMIT = 0.001            # m: clamp B's jaws / M08-head string may move at most this (as LC's HOLD_DRIFT)
M0_HEAD_STOP = 0.0005        # m: M0's carry stops early if the string at M08-head moves this much
M0_PULL_STOP = 1.0           # N: ... or if the carried side B pulls this hard
CLAMP_JOINT_LIMIT = 0.0005   # m: clamp rail / cross / lift may not move (nothing commands them in M07)
RETRIES = 3
SIDE_B_MOVE = False          # M0 physics try 1 (2026-11-20) bent side B around TF7000 post_head_R: 1.86 N carry pull,
                             # 0.670 mm string-post overlap at the release (> 0.625 mm, hard stop; console
                             # results/run_console_m07_try1_M0postfail.txt). Safe alternative: side B is not touched;
M4_OUT = 0.065               # A14 pushes end A this far out of M07-head (was 30 mm) so the first head grasp is ~48 mm
                             # out, where side B is >= 13.5 mm away (planner: approach, close, -30/20 pull, 15 mm release ok)
M07_LINES = [(-30, 20), (-30, 10), (-45, 20), (-20, 20), (-30, 30), (-45, 10), (-15, 20), (-60, 20),
             (0, 20), (0, 10), (15, 20), (30, 20)]
"""Pull lines at M07-head (heading deg from the hole's outward axis, + = toward +x / side B's old side; rise deg).
Planner study: -30/20 recommended, -30/10 and -45/20 fallbacks; lines that cross side B in plan view go last."""


def _hole(run, name):
    return run.h[name] if name in run.h else scene_fc.hole_world(name)


def _cross_xy(p, q, a, b):
    """Plan-view (x, y) segments p-q and a-b intersect."""
    def o(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    return (o(p, q, a) * o(p, q, b) < 0) and (o(a, b, p) * o(a, b, q) < 0)


class M07Run(SL.StepLRun):
    STEPS = SL.StepLRun.STEPS + [
        ("M0", "side B laid toward M09, clear of the M07-head work area", "m0"),
        ("M1", "A12: grasp end A beyond clamp A (clamp A closed), then clamp A opens", "m1"),
        ("M3", "A13: pull the string across M07 (to 4 mm from M07-head)", "m3"),
        ("M4", "A14: end A pushed 30 mm out of M07-head; release (clamp A holds)", "m4")] + [
        (f"M5{c}", f"M07-head stroke {k} (string-tracking, clamp A holds at every release)", f"m5_{k}")
        for k, c in enumerate("abcdefgh", 1)] + [
        ("M6", "final snug at M07-head, force-limited 1 N (the Panda still holds)", "m6"),
        ("M7", "clamp A secures M07; the Panda lets go; M07 complete", "m7")]
    RELEASE_WIDE = (0.015, 0.012, 0.010, fc_run.WIDE_OPEN)    # last = the L2-L5 validated 5.6 mm opening
    WORK_HOLE = WORK
    _m07 = False                 # M-step mode (set per step)
    _m07_tracking = False        # M5 / M6 strokes: string-tracking from the first grip
    _closed_skip = None          # closed-finger planning: callable(a_grip) -> skip(arc_from_A) for place_strings
    _stroke_len = STROKE_MAX
    _snug = False

    # ---------------------------------------------------------------------------------------------------------------
    # small helpers
    def _rec(self, kind, **kw):
        e = {"step": getattr(self, "_cur_step", None), "t": round(self.S.data.time, 3), "kind": kind, **kw}
        self.notes.setdefault("m07_recoveries", []).append(e)
        print(f"    RECOVERY {json.dumps(e, default=float)}", flush=True)

    def _arcA(self, pts):
        arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        return arcB[-1] - arcB

    def _holding(self):
        return min(self.S.finger_string_contacts().values()) >= m1.MIN_GRIP_N

    def tail_out_mm(self):
        return round(self.at_hole_from_A(WORK) * 1000, 1)

    def _side_B(self):
        pts = self.S.string_points("A")
        aA = self._arcA(pts)
        a8 = self.at_hole_from_A("M08-head")
        sel = (aA > a8 + 0.002) & (aA < a8 + 0.60)
        return pts[sel], aA[sel] - a8

    def side_B_clearance(self):
        """Nearest side B string to the M5 grasp zone (12-30 mm outside M07-head) and to the M07-head entry (mm)."""
        sb, _ = self._side_B()
        h7 = _hole(self, WORK)
        out = -h7["dir"]
        g = {f"{d}mm": round(float(np.linalg.norm(sb - (h7["entry"] + out * d / 1000), axis=1).min()) * 1000, 1)
             for d in (12, 16, 20, 24, 30, 40)}
        z = [g[f"{d}mm"] for d in (12, 16, 20, 24, 30)]
        return {"to_grasp_points": g, "best_12_30_mm": max(z), "min_12_30_mm": min(z),
                "to_M07_head_entry_mm": round(float(np.linalg.norm(sb - h7["entry"], axis=1).min()) * 1000, 1),
                "open_finger_rule_mm": THT0.FINGER_CLEAR * 1000,
                "a_grasp_point_meets_rule": bool(max(z) >= THT0.FINGER_CLEAR * 1000)}

    def _clamp_joints(self):
        S, m = self.S, self.S.model
        return {f"{k}_{n}": float(S.data.qpos[m.jnt_qposadr[m.joint(f"tf7000_clamp{k}_{n}").id]])
                for k in "AB" for n in ("rail", "cross", "lift")}

    def _division(self):
        assert self.S.arc_window is None
        return {"M08_head_from_end_A_mm": round(self.at_hole_from_A("M08-head") * 1000, 2),
                "clamp_B": self.clamp_hold("B")}

    def _div_refs(self):
        n = self.notes
        if "m07_division_ref" not in n:
            n["m07_division_ref"] = {"t": round(self.S.data.time, 3), **self._division(), "clamp_joints": self._clamp_joints()}
        return n["m07_division_ref"]

    # ---------------------------------------------------------------------------------------------------------------
    # the monitor: end A's tip is no longer held by clamp A in M07 - the 1.5 mm tip check becomes the division check
    def _tipA(self):
        if self._m07:
            return 0.0
        return super()._tipA()

    def _m07_sample(self, label):
        SL.StepLRun._sample(self, label)
        row = self._rows[-1]
        win, self.S.arc_window = self.S.arc_window, None      # (grasp searches narrow arc_from_tip to the tip: measure
        try:                                                  #  the whole string here, then restore the window)
            ref = self._div_refs()
            a8 = self.at_hole_from_A("M08-head") * 1000
            jb = self.clamp_hold("B")
        finally:
            self.S.arc_window = win
        row["division_M08_head_from_end_A_mm"] = round(a8, 2)
        d_head = a8 - ref["M08_head_from_end_A_mm"]
        d_jaw = jb["string_at_jaws_from_end_A_mm"] - ref["clamp_B"]["string_at_jaws_from_end_A_mm"]
        cj = self._clamp_joints()
        dj = max(abs(cj[k] - ref["clamp_joints"][k]) for k in cj)
        row.update({"division_moved_at_M08_head_mm": round(d_head, 3), "string_moved_in_clamp_B_mm": round(d_jaw, 3),
                    "clamp_B_squeeze_N": jb["squeeze_N"], "clamp_joint_moved_max_mm": round(dj * 1000, 3),
                    "clamp_A_closed": bool(self.S.closed["A"])})
        lim = DIV_LIMIT * 1000
        if abs(d_jaw) > lim:
            raise Failure(f"{label}: the string moved {d_jaw:+.2f} mm in clamp B's jaws (limit {lim:.0f} mm): division lost")
        if abs(d_head) > lim:
            raise Failure(f"{label}: the string at M08-head moved {d_head:+.2f} mm (limit {lim:.0f} mm): central string moved")
        if jb["squeeze_N"] is not None and jb["squeeze_N"] <= 0:
            raise Failure(f"{label}: clamp B no longer squeezes the string")
        if dj > CLAMP_JOINT_LIMIT:
            raise Failure(f"{label}: a clamp joint moved {dj * 1000:.2f} mm (nothing commands the clamp slides in M07)")

    # ---------------------------------------------------------------------------------------------------------------
    # planning with the string while the fingers are closed
    _force_skip = False

    def _sync(self, target, finger):
        if (finger < OPEN - 1e-9 or self._force_skip) and self._closed_skip is not None:
            a_g = self.S.arc_from_A(self.S.pad())[0]
            self._last_aware = {"t": round(self.S.data.time, 3),
                                "obstacle_capsules": place_strings(self, self._closed_skip(a_g))}
            return
        return super()._sync(target, finger)

    def _stroke_skip(self):
        """While pulling at M07-head: end A's tail, the held leg and 40 mm into the hole move with the hand."""
        def make(_a_g):
            a_h = self.at_hole_from_A(WORK)                       # (re-read at every plan: the tail grows)
            return lambda s_: s_ <= a_h + HELD_MARGIN
        return make

    # ---------------------------------------------------------------------------------------------------------------
    # step L's stroke machinery at M07-head
    def _tracking(self):
        return True if self._m07_tracking else super()._tracking()

    def _presettle_active(self):
        return True if self._m07_tracking else super()._presettle_active()

    def _retreat_active(self):
        return True if self._m07_tracking else super()._retreat_active()     # (-> release_width: planner-checked wide release)

    def retreat(self, label):
        if not self._m07_tracking:
            return super().retreat(label)
        return {"kind": "none at M07-head: the open hand stays 50 mm above the release point (the released tail drops "
                        "below it; the next approach is planned against the tail's observed motion)"}

    def _loop_mask(self, pts):
        m = super()._loop_mask(pts)
        if not self._m07_tracking:
            return m
        return m | (self._arcA(pts) < self.at_hole_from_A(WORK) - 0.02)          # + end A's tail outside M07-head

    def stroke_candidates(self, so, chord):
        if not self._m07_tracking:
            return super().stroke_candidates(so, chord)
        h = _hole(self, WORK)
        g = h["entry"] + chord
        so_h = unit([so[0], so[1], 0.0])
        sb, _ = self._side_B()
        segs = list(zip(sb[:-1:2], sb[2::2]))
        rows = []
        for hd, rise in M07_LINES:
            c = math.radians(hd)
            hz = unit(so_h * math.cos(c) + np.array([1.0, 0, 0]) * math.sin(c))
            d = line_dir(hz, rise)
            e = g + d * self._stroke_len
            cross = any(_cross_xy(g, e, a, b) for a, b in segs)
            rows.append((cross, {"label": f"M07-head: heading {hd:+d} deg, rise {rise} deg"
                                          f"{' (crosses side B in plan view)' if cross else ''}",
                                 "dir": d, "bend_at_hole_deg": round(angle_deg(d, so), 1), "crosses_side_B": cross}))
        rows.sort(key=lambda x: x[0])
        return [x[1] for x in rows]

    def _next_grasp_plan(self, hole="M08-throat", q_from=None):
        """As StepLRun._next_grasp_plan, at M07-head: the tail beyond the grip and the leg to the hole move with the
        hand (step L: the string beyond the grip toward end B did)."""
        if not self._m07_tracking:
            return super()._next_grasp_plan(hole, q_from)
        S, P, h = self.S, self.P, _hole(self, WORK)
        hole = WORK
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
            _, pd, stroke = self.pull_dirs(hole, so, dup, STROKE_MAX)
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

    def reach_rules(self, rs):
        """StepLRun.reach_rules with M07-head as the worked hole (the hole name is the only change: the section that
        moves with the hand during the stroke is end A's tail + the leg to M07-head)."""
        if not self._m07_tracking:
            return super().reach_rules(rs)
        orig = self.at_hole_from_A

        def mapped(hole):
            return orig(WORK if hole == "M08-throat" else hole)
        self.at_hole_from_A = mapped
        held0 = SL.HELD_MARGIN
        SL.HELD_MARGIN = 10.0              # the whole tail beyond the grip moves with the hand too (not only 40 mm)
        try:
            row = super().reach_rules(rs)
        finally:
            del self.at_hole_from_A
            SL.HELD_MARGIN = held0
        row.setdefault("why", "this check passed, but not twice in a row before the 10 s limit")   # (settle_reach reads it)
        return row

    def pull_dirs(self, hole, so, dup, stroke):
        if not self._m07_tracking:
            return super().pull_dirs(hole, so, dup, stroke)
        x = self._pull_line
        s = min(stroke, self._stroke_len)
        if self.grasp_log:
            self.grasp_log[-1]["stroke_mm"] = round(s * 1000)
        return x, x, s

    def line(self, target, finger, label, speed):
        if self._m07_tracking and label.endswith(f"pull the tail out of {WORK}"):
            res = None
            for p, rot in self.tracking_steps(self.S.pad(), np.asarray(target, float), self.rot[:, 0],
                                              _hole(self, WORK)["entry"]):
                self.rot = rot
                res = super(SL.StepLRun, self).line(p, finger, label, speed)
            if self._align_log is not None:
                ang = self.finger_string_angle(WORK)
                self._align_log.append({"grip": self._cur_grip, "t": round(self.S.data.time, 3),
                                        "finger_vs_string_deg": None if ang is None else round(ang, 1),
                                        "frame_gap_mm": round(self._frame_gap() * 1000, 2),
                                        "tail_out_of_M07_head_mm": self.tail_out_mm(), "loop_mm": self.loop_mm()})
            return res
        return super().line(target, finger, label, speed)

    def pull_guard(self, label, hole, force, arc0, rows):
        """tip_holder_test4's monitor without the tip-in-clamp-A term (the tip is the pulled end now): 4 N pull,
        1 mm grip slip; then validation.feed_failure on the string drawn out of M07-head (not in the snug, whose own
        stop rules are the 1 N force and 'the loop stopped getting shorter')."""
        if not self._m07_tracking:
            return super().pull_guard(label, hole, force, arc0, rows)
        S, h = self.S, self.h[hole]
        S.arc_window = S.arc_from_tip(h["entry"])[0] + 0.03
        try:
            slip = abs(self.grip_point_arc() - arc0)
        finally:
            S.arc_window = None
        g = self.guard
        g["max_pull_force_N"] = max(g["max_pull_force_N"], round(force, 3))
        g["max_grip_slip_mm"] = max(g["max_grip_slip_mm"], round(slip * 1000, 2))
        g["increments"] += 1
        why = None
        if force > T4.PULL_STOP_N:
            why = f"pull force {force:.2f} N > {T4.PULL_STOP_N} N"
        elif slip > T4.GRIP_SLIP_STOP:
            why = f"string slipped {slip * 1000:.2f} mm in the fingers (> {T4.GRIP_SLIP_STOP * 1000:.1f} mm)"
        elif not self._snug:
            mine = [x for x in rows if x["grip"] == rows[-1]["grip"] and "tail_out_mm" in x]
            if len(mine) >= 2:
                why = V.feed_failure(mine[-1]["pulled_mm"] / 1000, (mine[-1]["tail_out_mm"] - mine[0]["tail_out_mm"]) / 1000)
        if why:
            g["stopped_because"] = why
            raise Failure(f"{label}: safety stop: {why}")

    # ---- unload the tail before a stroke release (2026-11-20, after M5a try 1) -----------------------------------
    # M5a's release left end A's 215 mm tail vibrating (65 mm range, M07 bed 5-8 mm) for > 85 s with no decay: the
    # stroke ends with the tail bent ~28 deg at M07-head (heading -20, rise 20) and the stiff string sprang back when
    # the fingers opened. Now, before the wide release: clamp A closes, then the hand (still holding) swings at
    # constant radius about M07-head's entry (2 mm closer, no pull) until the tail lies on its rest line - the hole
    # axis, lowered by the gravity droop (scaled L^4 from the droop measured after the previous release). The whole
    # swing is planned first; no plan = the plain validated release. A pull above UNLOAD_PULL_STOP ends the swing.
    UNLOAD_STEP_DEG = 4.0
    UNLOAD_SPEED = 0.010
    UNLOAD_PULL_STOP = 1.0
    UNLOAD_FRACS = (1.0, 0.85, 0.7, 0.5)
    _probe_shape = None
    _lift_plan = None
    _droop_ref = None            # (tail length m, droop m) from the last watch_tail

    def watch_tail(self, hole, label):
        w = super().watch_tail(hole, label)
        if self._m07_tracking and w.get("tail_lowest_z_below_hole_mm") is not None:
            self._droop_ref = (w["tail_out_mm"] / 1000, max(0.0005, w["tail_lowest_z_below_hole_mm"] / 1000))
            self.notes["m07_droop_ref"] = self._droop_ref
        return w

    REST_SEED = Path(__file__).resolve().parent / "diagnostics" / "m07_tail_rest" / "rest_360mm_try5.json"
    REST_FROM_TAIL = 0.30        # shorter tails stay straight on the hole axis (M5a: 215 mm tail, droop 0.8 mm)

    def _rest_shape(self):
        """The tail's rest shape (s from M07-head entry, position relative to the entry, m): the time-averaged shape
        measured after the previous release (notes), else the seed measured from try 5's recording (360 mm tail)."""
        rs = self.notes.get("m07_rest_shape")
        if rs is None:
            rs = json.loads(self.REST_SEED.read_text())
            rs = {"tail_mm": rs["tail_mm"], "s_mm": rs["s_mm"], "rel_mm": rs["rel_mm"], "source": rs["source"]}
        return rs

    PROBE_S = 10.0               # look-ahead: simulate the released tail this long on a COPY of the state ...
    PROBE_AVG_S = 8.0            # ... and average its shape over the last this-many seconds (= its static rest shape)

    def _probe_rest(self, wide):
        """Look-ahead on a copy of the physics state (same model, same time step; the real state, the recording and
        the monitors are untouched): the fingers open to `wide`, the arm holds, the tail falls and swings; its
        time-averaged shape over the last PROBE_AVG_S is the rest shape of THIS tail (try 5-7: each tail length rests
        differently, and a swing started at the release does not die out). None if the copy goes unstable."""
        S, m, d = self.S, self.S.model, self.S.data
        e = _hole(self, WORK)["entry"]
        d2 = mujoco.MjData(m)
        mujoco.mj_copyData(d2, m, d)
        n, n_avg = int(round(self.PROBE_S / m.opt.timestep)), int(round(self.PROBE_AVG_S / m.opt.timestep))
        f0, ramp = float(d.ctrl[S.act[7]]), int(round(0.3 / m.opt.timestep))
        d2.ctrl[S.act[:7]] = S.q_cmd
        acc, cnt, every = None, 0, int(round(0.05 / m.opt.timestep))
        t0 = time.time()
        real = S.data
        try:
            for k in range(n):
                d2.ctrl[S.act[7]] = f0 + (wide - f0) * min(1.0, k / ramp)
                mujoco.mj_step(m, d2)
                if k % 2000 == 0 and not np.all(np.isfinite(d2.qpos)):
                    return None
                if k >= n - n_avg and k % every == 0:
                    S.data = d2
                    try:
                        L = self.at_hole_from_A(WORK)
                        pts = S.string_points("A")[::-1]
                    finally:
                        S.data = real
                    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
                    sg = np.arange(0.0, min(L, 0.60) + 1e-9, 0.015)
                    rel = np.array([[np.interp(L - x, arc, pts[:, i]) for i in range(3)] for x in sg]) - e
                    if acc is None:
                        acc, sg0 = np.zeros_like(rel), sg
                    nn = min(len(rel), len(acc))
                    acc, sg0 = acc[:nn] + rel[:nn], sg0[:nn]
                    cnt += 1
        finally:
            S.data = real
        if not cnt or not np.all(np.isfinite(acc)):
            return None
        mean = acc / cnt
        return {"tail_mm": round(self.at_hole_from_A(WORK) * 1000), "s_mm": [round(x * 1000) for x in sg0],
                "rel_mm": (mean * 1000).round(2).tolist(),
                "source": f"look-ahead on a copy of the state at t {d.time:.2f}: {self.PROBE_S:.0f} s free tail, "
                          f"averaged over the last {self.PROBE_AVG_S:.0f} s ({time.time() - t0:.0f} s wall)",
                "tip_drop_mm": round(-float(mean[-1][2]) * 1000, 1)}

    def _unload_targets(self, frac=1.0):
        S, h = self.S, _hole(self, WORK)
        e, so = h["entry"], -h["dir"]
        v = S.pad() - e
        R = float(np.linalg.norm(v)) - 0.002
        L = self.at_hole_from_A(WORK)
        if L < self.REST_FROM_TAIL:
            goal, src, drop = so, "hole axis (short stiff tail)", 0.0
        else:
            rs = self._probe_shape or self._rest_shape()
            rel = np.array(rs["rel_mm"]) / 1000
            dist = np.linalg.norm(rel, axis=1)
            j = int(np.searchsorted(dist, R))
            if j >= len(rel):                                    # beyond the measured shape: its last direction
                goal = unit(rel[-1] - rel[-2])
                goal = unit(rel[-1] + goal * (R - dist[-1]))
            else:
                w = (R - dist[j - 1]) / max(dist[j] - dist[j - 1], 1e-9)
                goal = unit(rel[j - 1] + (rel[j] - rel[j - 1]) * w)
            src = f"measured rest shape of a {rs['tail_mm']} mm tail"
            drop = math.degrees(math.asin(float(np.clip(-goal[2], -1, 1))))
        if frac < 1.0 and drop > 0:
            hz = unit([goal[0], goal[1], 0.0])
            a_ = math.radians(drop * frac)
            goal = unit(hz * math.cos(a_) - np.array([0, 0, 1.0]) * math.sin(a_))
            drop *= frac
        droop = R * math.sin(math.radians(drop))
        u0 = unit(v)
        ang = angle_deg(u0, goal)
        n = max(1, int(math.ceil(ang / self.UNLOAD_STEP_DEG)))
        axis = np.cross(u0, goal)
        out = []
        for k in range(1, n + 1):
            t = k / n
            if np.linalg.norm(axis) < 1e-9:
                d = goal
            else:                                               # slerp u0 -> goal
                om = math.radians(ang)
                d = (math.sin((1 - t) * om) * u0 + math.sin(t * om) * goal) / math.sin(om)
            out.append(e + unit(d) * R)
        return out, {"radius_mm": round(R * 1000, 1), "tail_mm": round(L * 1000, 1), "rest_from": src,
                     "rest_drop_deg": round(drop, 1), "droop_at_hand_mm": round(droop * 1000, 1),
                     "swing_deg": round(ang, 1), "moves": n}

    def _unload_tail(self, label):
        S, P = self.S, self.P
        e = _hole(self, WORK)["entry"]
        self._probe_shape = None
        if self.at_hole_from_A(WORK) >= self.REST_FROM_TAIL:
            self._probe_shape = self._probe_rest(self.RELEASE_WIDE[0])
            if self._probe_shape is not None:
                self.notes.setdefault("m07_rest_probes", []).append({k: v for k, v in self._probe_shape.items() if k != "rel_mm"})
                print(f"    {label}: rest-shape look-ahead {json.dumps({k: v for k, v in self._probe_shape.items() if k not in ('rel_mm', 's_mm')})}",
                      flush=True)
            else:
                self._rec("rest-shape look-ahead failed (copy unstable) -> last measured rest shape")
        # plan the whole swing AND the retreat after the release first (string as obstacle except the tail + leg)
        tried = []
        for frac in self.UNLOAD_FRACS:
            targets, info = self._unload_targets(frac)
            place_strings(self, self._stroke_skip()(None))
            qc, ok = S.q_cmd.copy(), None
            try:
                for p in targets:
                    qc = P.line(qc, p, rot_along(p - e), CLOSED_PLAN, f"{label}: unload plan")[-1]
                wide = next((w for w in self.RELEASE_WIDE if P.collision(qc, w) is None), None)
                if wide is None:
                    raise Failure("no collision-free release opening at the unloaded pose")
                pe, rot = targets[-1], rot_along(targets[-1] - e)
                so = -_hole(self, WORK)["dir"]
                for name, t in (("up 50 mm", pe + [0, 0, 0.05]), ("up 30 mm", pe + [0, 0, 0.03]),
                                ("back along the hand 50 mm", pe - rot[:, 2] * 0.05),
                                ("up 35 mm + out 30 mm", pe + [0, 0, 0.035] + so * 0.03)):
                    P.sync(S, [pe])
                    try:
                        P.line(qc, t, rot, wide, f"{label}: retreat plan")
                        ok = (name, t, wide)
                        break
                    except Failure as ex:
                        tried.append({"drop_fraction": frac, "retreat": name, "planner": str(ex)[:90]})
                if ok is None:
                    raise Failure("no retreat after the release")
            except Failure as ex:
                tried.append({"drop_fraction": frac, "planner": str(ex)[:120]})
                continue
            break
        rec = {"t": round(S.data.time, 3), **info, "drop_fraction": frac, "plans_rejected": tried}
        if ok is None:
            rec["done"] = "not planned - plain validated release"
            self._rec("tail unload + retreat not planned -> plain release", tried=tried[-4:])
            return rec
        if info["swing_deg"] < 3.0:
            targets = []
        self._lift_plan = {"retreat": ok[0], "target": ok[1], "wide": ok[2]}
        rec["retreat_after_release"] = ok[0]
        if not S.closed["A"]:
            S.closed["A"] = True
            S.clamp(True, f"{label}: clamp A closes before the tail is unloaded")
        for p in targets:                                       # (pull_tail's grip track is still running)
            self.rot = rot_along(p - e)
            super(SL.StepLRun, self).line(p, CLOSED_PLAN, f"{label}: unload the tail toward its rest line",
                                          self.UNLOAD_SPEED)
            f = float(abs(S.grip_detail()["pull"] @ unit(S.pad() - e)))
            if not self._holding():
                raise Failure(f"{label}: lost the grip while unloading the tail")
            if f > self.UNLOAD_PULL_STOP:
                rec["stopped"] = f"pull {f:.2f} N"
                break
        rec["done"] = rec.get("stopped", "on the rest line")
        rec["finger_vs_string_deg_after"] = self.finger_string_angle(WORK)
        return rec

    _rest_acc = None
    REST_MIN_S = 5.0

    def _rest_sample(self):
        acc = self._rest_acc
        acc["k"] += 1
        if acc["k"] % 5:
            return
        S, e = self.S, _hole(self, WORK)["entry"]
        L = self.at_hole_from_A(WORK)
        pts = S.string_points("A")[::-1]
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        sg = np.arange(0.0, min(L, 0.60) + 1e-9, 0.015)
        rel = np.array([[np.interp(L - x, arc, pts[:, i]) for i in range(3)] for x in sg]) - e
        if acc["sum"] is None:
            acc["sum"], acc["s"], acc["L"] = np.zeros_like(rel), sg, L
        n = min(len(rel), len(acc["sum"]))
        acc["sum"] = acc["sum"][:n] + rel[:n]
        acc["s"] = acc["s"][:n]
        acc["n"] += 1
        acc["t1"] = S.data.time

    def _rest_finish(self):
        acc, self._rest_acc = self._rest_acc, None
        if acc is None or acc["sum"] is None or acc["t1"] - acc["t0"] < self.REST_MIN_S:
            return
        mean = acc["sum"] / acc["n"]
        self.notes["m07_rest_shape"] = {"tail_mm": round(acc["L"] * 1000), "s_mm": [round(x * 1000) for x in acc["s"]],
                                        "rel_mm": (mean * 1000).round(2).tolist(),
                                        "source": f"time-averaged over {acc['t1'] - acc['t0']:.1f} s after the release at t {acc['t0']:.1f}"}

    def _sample(self, label):
        super()._sample(label) if not self._m07 else self._m07_sample(label)
        if self._rest_acc is not None:
            self._rest_sample()

    def grasp(self, label):
        self._rest_finish()
        return super().grasp(label)

    def grasp_string_near(self, p_wanted, label):
        """main_string_run's grasp (above the string point, down open, close), at M07-head with two additions
        (2026-11-20, M5c try 1 missed: the string sagged 5.3 mm below the pads during the ~3 s descent, still
        within the 5 mm/s settling rule): before closing, the same string point (same arc) is measured again and the
        open fingers follow it (<= 3 corrections, each planner-checked); a close that grips nothing reopens,
        re-measures and closes again (<= 3 attempts). Nothing is held meanwhile; clamp A holds M07."""
        if not self._m07_tracking:
            return super().grasp_string_near(p_wanted, label)
        S = self.S
        s, _ = S.arc_from_tip(p_wanted)
        g = S.point_at_distance_from_tip(s)
        if self._slid():
            self.notes["m07_slid"] = False                        # the fingers are already open around the string here
            s, _ = S.arc_from_tip(S.pad())
        else:
            self.goto(g + [0, 0, 0.06], OPEN, label + ": move above the string")
            self.line(g, OPEN, label + ": fingers down beside the string", APPROACH_SPEED)
        log = []
        for k in range(1, RETRIES + 1):
            for _ in range(3):
                g2 = S.point_at_distance_from_tip(s)
                off = float(np.linalg.norm(g2 - S.pad()))
                if off < 0.0008:
                    break
                if off > 0.020:
                    raise Failure(f"{label}: the string moved {off * 1000:.1f} mm away from the open fingers")
                log.append({"attempt": k, "t": round(S.data.time, 3), "followed_mm": round(off * 1000, 2)})
                self.line(g2, OPEN, label + ": follow the string (re-measured)", APPROACH_SPEED / 2)
            try:
                r = self.grasp(label + ": close")
                r["string_follow_corrections"] = log
                if log:
                    self.notes.setdefault("m07_grasp_corrections", []).append({"label": label, "moves": log})
                return r
            except Failure as e:
                if "did not grip" not in str(e) or k == RETRIES:
                    raise
                self._rec("grasp missed -> reopen, re-measure, close again", attempt=k, why=str(e)[:200])
                S.fingers(OPEN, label + ": reopen after a missed grasp", 0.3)

    # ---- slide back along the string instead of letting a long tail go (2026-11-21, tries 5-9) ------------------
    # A released tail of >= 300 mm swings without decaying (its 300+ mm beyond the fingers drops; unloading the grip
    # point onto the measured or look-ahead rest shape did not stop it: 34 mm/s RMS before M5d). From SLIDE_FROM_TAIL
    # on, a stroke ends with the validated regrip of the M07 bed pulls (two_mains_run.pull_across /
    # main_string_run.push_strokes): clamp A closes, the fingers open to the normal opening (1.5 mm each side - the
    # string stays between them), the open hand slides back along the straight leg to the next grasp point
    # (grasp_target: the 13 mm open-finger rule), and closes there; clamp A opens. The tail is never let go.
    SLIDE_FROM_TAIL = 0.30
    SLIDE_SPEED = APPROACH_SPEED / 2

    def _slid(self):
        return bool(self.notes.get("m07_slid"))

    def _slide_back(self, label):
        S, P = self.S, self.P
        h = _hole(self, WORK)
        S.arc_window = S.arc_from_tip(h["entry"])[0] + 0.03
        try:
            g = self.grasp_target(WORK)
            g = S.point_at_distance_from_tip(S.arc_from_tip(g)[0])
        finally:
            S.arc_window = None
        info = dict(getattr(self, "last_grasp", {}) or {})
        rec = {"t": round(S.data.time, 3), "from_mm": (S.pad() * 1000).round(1).tolist(), "to_mm": (g * 1000).round(1).tolist(),
               "slide_mm": round(float(np.linalg.norm(g - S.pad())) * 1000, 1), "grasp": info}
        place_strings(self, self._stroke_skip()(None))
        P.line(S.q_cmd, g, self.rot, OPEN, f"{label}: slide plan")              # raises before any motion
        self._force_skip = True
        try:
            super(SL.StepLRun, self).line(g, OPEN, f"{label}: slide back along the string (open)", self.SLIDE_SPEED)
        finally:
            self._force_skip = False
        rec["string_to_pad_after_mm"] = round(float(S.arc_from_A(S.pad())[1]) * 1000, 2)
        if rec["string_to_pad_after_mm"] > 4.0:
            raise Failure(f"{label}: the string left the open fingers during the slide ({rec['string_to_pad_after_mm']} mm)")
        self.notes["m07_slid"] = True
        self.notes.setdefault("m07_slides", []).append(rec)
        print(f"    {label}: slide back {json.dumps(rec, default=float)}", flush=True)
        return rec

    def _slide_ready(self, r):
        """Between grips after a slide: no free tail to wait for - hold still until the string within GRASP_R of the
        pad moves < ZONE_SPEED (1 s windows, <= SETTLE_MAX_S), then pick the first planner-accepted pull line."""
        S, P = self.S, self.P
        gi = self._grip_base + len(self._grip_log)
        self._cur_grip = gi + 1
        rec = {"grip": gi + 1, "t": round(S.data.time, 3), "after": "slide back (fingers open around the string)"}
        self._grip_log.append(rec)
        rows, okrun, t0 = [], 0, S.data.time
        prev = S.string_points("A").copy()
        while True:
            S.wait(V.SETTLE_DT, f"M5 grip {gi + 1}: hold the open fingers at the string")
            pts = S.string_points("A").copy()
            near = np.linalg.norm(pts - S.pad(), axis=1) <= V.GRASP_R
            v = float((np.linalg.norm(pts - prev, axis=1)[near]).max() / V.SETTLE_DT) if near.any() else 0.0
            prev = pts
            okrun = okrun + 1 if v < V.ZONE_SPEED else 0
            rows.append({"t": round(S.data.time, 3), "near_grasp_mm_s": round(v * 1000, 2)})
            if okrun >= V.SETTLE_CHECKS:
                break
            if S.data.time - t0 >= V.SETTLE_MAX_S - 1e-9:
                raise Failure(f"M5 grip {gi + 1}: string at the open fingers still moving {v * 1000:.2f} mm/s after "
                              f"{V.SETTLE_MAX_S:.0f} s (not ready for the next grasp)")
        rec["settle_rows"] = rows
        h = _hole(self, WORK)
        e, so = h["entry"], -h["dir"]
        g, q0 = S.pad().copy(), S.q_cmd.copy()
        skip = self._stroke_skip()(None)
        tried = []
        for c in self.stroke_candidates(so, g - e):
            place_strings(self, skip)
            try:
                path = self.plan_tracking_stroke(q0, g, e, c["dir"], self._stroke_len, CLOSED_PLAN, "check: the stroke")
                if next((w for w in self.RELEASE_WIDE if P.collision(path[-1], w) is None), None) is None:
                    raise Failure("no collision-free opening at the stroke end")
                tried.append({"line": c["label"], "planner": "accepted"})
                self._chosen_line = {"label": c["label"], "dir": c["dir"]}
                break
            except Failure as ex:
                tried.append({"line": c["label"], "planner": str(ex)[:100]})
        else:
            raise Failure(f"M5 grip {gi + 1}: no pull line accepted from the slid-back grasp ({len(tried)} tried)")
        rec["pull_line_candidates_tried"] = tried
        rec["pull_line_chosen"] = self._chosen_line["label"]
        print(f"    M5 grip {gi + 1} after the slide: "
              f"{json.dumps({k: v for k, v in rec.items() if k != 'settle_rows'}, default=float)}", flush=True)

    def release(self, label):
        """Clamp A closes before every Panda release (two_mains Run.release) - here marked closed BEFORE the jaws are
        commanded shut, as LC did for clamp B: the validator's 'open clamp presses > 2 N' rule is for open clamps, and
        tm_core.clamp() records the state only after the closing ramp (try 3 stopped in M4 on exactly that)."""
        S = self.S
        if (self._m07_tracking and label.endswith("release to grasp again") and self._holding()
                and self.at_hole_from_A(WORK) >= self.SLIDE_FROM_TAIL):
            if not S.clamp_closed:
                S.closed[S.active] = True
                S.clamp(True, "clamp closes")
            super(SL.StepLRun, self).release(label)               # clamp A closed; fingers to the normal opening
            self._rel = None
            self._skip_next_lift = True
            self._slide_back(label)
            return None
        if self._m07_tracking and label.endswith("release to grasp again") and self._holding():
            u = self._unload_tail(label)
            self.notes.setdefault("m07_tail_unload", []).append(u)
            print(f"    {label}: tail unload {json.dumps(u, default=float)}", flush=True)
        if self._m07 and self.use_clamp and not S.clamp_closed:
            S.closed[S.active] = True
            S.clamp(True, "clamp closes")
        if self._m07_tracking and label.endswith("release to grasp again") and self._lift_plan is not None:
            lp, self._lift_plan = self._lift_plan, None
            pts, lo, hi = self._loop_pieces()                     # (StepLRun.release's loop watch, unchanged)
            self._rel = {"t_release": round(S.data.time, 3), "lo": lo, "hi": hi, "z0": pts[lo:hi + 1, 2].copy(),
                         "z0_max_mm": round(float(pts[lo:hi + 1, 2].max()) * 1000, 1), "max_rise_mm": 0.0,
                         "max_z_mm": round(float(pts[lo:hi + 1, 2].max()) * 1000, 1), "hits0": len(S.string_hits),
                         "release_width": {"chosen_mm": round(lp["wide"] * 1000, 1), "planned_with": "the tail unload"}}
            super(SL.StepLRun, self).release(label)               # fingers to the normal opening
            S.fingers(lp["wide"], f"{label}: open the fingers wide", 0.4)
            super(SL.StepLRun, self).line(lp["target"], lp["wide"], f"{label}: retreat the open hand ({lp['retreat']})",
                                          APPROACH_SPEED)
            S.fingers(OPEN, f"{label}: fingers back to the normal opening", 0.3)
            self._rel["retreat"] = {"kind": lp["retreat"], "planned_with": "the tail unload"}
            self._skip_next_lift = True
            out = None
        else:
            out = super().release(label)
        if self._m07_tracking and label.endswith("release to grasp again"):
            self._rest_acc = {"t0": S.data.time, "t1": S.data.time, "k": 0, "n": 0, "sum": None}
        return out

    def _between_grips(self, r):
        """StepLRun's hook (retreat record, pre-settling, reach-based settling) with bounded recovery: if the string is
        not ready for the next grasp after the 10 s check, more pre-settling (robot still) and a fresh check, <= 3x."""
        if not self._m07_tracking:
            return super()._between_grips(r)
        if self._slid():
            return self._slide_ready(r)
        for k in range(1, RETRIES + 1):
            n0 = len(self._grip_log)
            try:
                return super()._between_grips(r)
            except Failure as e:
                msg = str(e)
                if "not ready for the next grasp" not in msg or k == RETRIES:
                    raise
                rec = self._grip_log[n0:]
                del self._grip_log[n0:]
                self._rec("settling not ready -> more pre-settling and a new reach check", attempt=k, why=msg[:300],
                          last_rows=[(x.get("settle_rows") or [])[-1:] for x in rec])

    # ---------------------------------------------------------------------------------------------------------------
    # M0: side B laid aside
    def _plan_side_B(self):
        S, P = self.S, self.P
        h8 = _hole(self, "M08-head")
        out = -h8["dir"]
        pts = S.string_points("A")
        aA = self._arcA(pts)
        a8 = self.at_hole_from_A("M08-head")
        q0 = S.q_cmd.copy()
        dirB = unit(unit(out * math.cos(math.radians(45)) + np.array([1.0, 0, 0]) * math.sin(math.radians(45))) *
                    math.cos(math.radians(25)) + np.array([0, 0, -math.sin(math.radians(25))]))
        tried = []
        for s in (0.080, 0.100, 0.060, 0.120):
            for chord in (0.85, 0.75):
                i = int(np.argmin(abs(aA - (a8 + s))))
                p = pts[i]
                t = unit(pts[max(i - 2, 0)] - pts[min(i + 2, len(pts) - 1)])      # along side B, away from M08-head
                if t @ out < 0:
                    t = -t
                slope = math.degrees(math.asin(np.clip(-t[2], -1, 1)))
                rot = TT.T2.tilted_rot([t[0], t[1], 0.0], float(np.clip(slope, -40, 40)))[0]
                target = h8["entry"] + out * 0.004 + dirB * (s * chord)
                row = {"grasp_mm_from_M08_head": round(s * 1000), "chord_factor": chord,
                       "grasp_point_mm": (p * 1000).round(1).tolist(), "target_mm": (target * 1000).round(1).tolist()}
                others = pts[np.abs(aA - (a8 + s)) > THT0.OWN_ARC]
                row["other_string_mm"] = round(float(np.linalg.norm(others - p, axis=1).min()) * 1000, 1)
                if row["other_string_mm"] < THT0.FINGER_CLEAR * 1000:
                    row["result"] = "other string within 13 mm of the open fingers"
                    tried.append(row)
                    continue
                try:
                    P.sync(S, [S.pad(), p + [0, 0, 0.06]])
                    qa = goto_q(P, q0, p + [0, 0, 0.06], rot, OPEN, "M0 plan: above side B")
                    P.sync(S, [p + [0, 0, 0.06], p])
                    qb = P.line(qa[-1], p, rot, OPEN, "M0 plan: down beside side B")
                    hit = P.collision(qb[-1], CLOSED_PLAN)
                    if hit:
                        raise Failure(f"close: {hit}")
                    place_strings(self, lambda s_: s_ >= a8 - 0.010)
                    qc = P.line(qb[-1], target, rot, CLOSED_PLAN, "M0 plan: carry side B")
                    P.sync(S, [target])
                    wide = next((w for w in self.RELEASE_WIDE if P.collision(qc[-1], w) is None), None)
                    if wide is None:
                        raise Failure("no collision-free release opening")
                    P.line(qc[-1], target + [0, 0, 0.05], rot, wide, "M0 plan: lift")
                    row.update(result="ok", release_mm=round(wide * 1000, 1))
                    tried.append(row)
                    return {"p": p, "rot": rot, "target": target, "wide": wide, "s": s, "tried": tried}
                except Failure as e:
                    row["result"] = str(e)[:200]
                    tried.append(row)
        return {"p": None, "tried": tried}

    def m0(self):
        S = self.S
        self._cur_step = "M0"
        self.set_side("A")
        S.active = "A"
        self.use_clamp, self.keep_clamp = True, True              # clamp A stays CLOSED on end A's tip in M0
        r = self.partial
        self._m07 = True

        def go():
            self._div_refs()
            if not SIDE_B_MOVE:
                r["side_B"] = self.side_B_clearance()
                r["skipped"] = ("side B not moved: try 1 bent it around TF7000 post_head_R (0.670 mm overlap at the release, "
                                "hard stop). Alternative: end A pushed 65 mm out of M07-head in M4, head grasps >= 13 mm "
                                "from side B; pull lines away from side B")
                return r
            r["side_B_before"] = self.side_B_clearance()
            r["division_before"] = self._division()
            print(f"    M0 side B before: {json.dumps(r['side_B_before'])}", flush=True)
            plan = self._plan_side_B()
            r["plan"] = plan["tried"]
            if plan["p"] is None:
                r["skipped"] = "no planner-feasible lay-aside (see plan); the 13 mm rule is checked before every head grasp"
                self._rec("M0 skipped: no feasible lay-aside", tried=len(plan["tried"]))
                return r
            p, target = plan["p"], plan["target"]
            self.rot = plan["rot"]
            self.goto(p + [0, 0, 0.06], OPEN, "M0: above side B")
            self.line(p, OPEN, "M0: fingers down beside side B", APPROACH_SPEED)
            r["grasp"] = self.grasp("M0: grasp side B (clamp A stays closed on end A)")
            a8 = self.at_hole_from_A("M08-head")
            ref_head = a8
            self._closed_skip = lambda _a: (lambda s_: s_ >= a8 - 0.010)
            S.start_grip_track(unit(target - S.pad()))
            carry, stopped = [], None
            try:
                while True:
                    rest = target - S.pad()
                    n = float(np.linalg.norm(rest))
                    if n < 0.001:
                        break
                    self.line(S.pad() + rest / n * min(0.010, n), CLOSED_PLAN, "M0: carry side B toward M09", APPROACH_SPEED)
                    f = float(np.linalg.norm(S.grip_detail()["pull"]))
                    dh = self.at_hole_from_A("M08-head") - ref_head
                    carry.append({"t": round(S.data.time, 2), "left_mm": round(n * 1000, 1), "pull_N": round(f, 3),
                                  "M08_head_moved_mm": round(dh * 1000, 3)})
                    if not self._holding():
                        raise Failure("M0: lost side B from the fingers")
                    if abs(dh) >= M0_HEAD_STOP or f >= M0_PULL_STOP:
                        stopped = (f"M08-head string moved {dh * 1000:+.2f} mm" if abs(dh) >= M0_HEAD_STOP
                                   else f"pull {f:.2f} N") + " - carry stopped early (nothing may pull on clamp B)"
                        self._rec("M0 carry stopped early", why=stopped)
                        break
            finally:
                r["carry"] = carry
                r["grip_during_carry"] = S.stop_grip_track()
                self._closed_skip = None
            r["carry_stopped_early"] = stopped
            S.wait(0.3, "M0: hold side B")
            self.release("M0: let go of side B")                  # clamp A is already closed (keep_clamp)
            P = self.P
            q = S.data.qpos[S.arm.qadr].copy()
            P.sync(S, [S.pad()])
            wide = next((w for w in self.RELEASE_WIDE if P.collision(q, w) is None), None)
            if wide is None:
                wide = OPEN
                self._rec("M0 release: no wider opening collision-free, stays at the normal opening")
            r["release_width_mm"] = round(wide * 1000, 1)
            S.fingers(wide, "M0: open the fingers wide", 0.4)
            self.line(S.pad() + [0, 0, 0.05], wide, "M0: lift the open hand 50 mm", APPROACH_SPEED)
            S.fingers(OPEN, "M0: fingers back to the normal opening", 0.3)
            S.wait(3.0, "M0: watch side B")
            r["side_B_after"] = self.side_B_clearance()
            r["division_after"] = self._division()
            r["effective"] = bool(r["side_B_after"]["best_12_30_mm"] > r["side_B_before"]["best_12_30_mm"] + 1.0)
            print(f"    M0 side B after: {json.dumps(r['side_B_after'])}", flush=True)
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    # ---------------------------------------------------------------------------------------------------------------
    # M1, M3, M4: run 11's validated A12, A13, A14
    def _setup_m07(self, step):
        S = self.S
        self._cur_step = step
        self.set_side("A")
        S.active = "A"
        self.use("M07-throat", WORK)                              # head = M07-throat, throat = M07-head, fwd along M07
        self.use_clamp, self.keep_clamp = True, False             # clamp A closes before every release, opens after a grasp
        self._m07 = True

    def m1(self):
        self._setup_m07("M1")
        S = self.S
        r = self.partial

        def go():
            self._div_refs()
            r["before"] = {"tip_beyond_clamp_A_jaws_mm": round(self.beyond_jaws(), 2), "clamp_A": self.clamp_hold("A"),
                           "division": self._division()}
            if not S.closed["A"] or not r["before"]["clamp_A"]["squeeze_N"]:
                raise Failure("M1: clamp A does not hold end A's tip at the start")
            r.update(self.s12())                                   # A12: grasp (>= 2 N each finger), then clamp A opens
            r["after"] = {"clamp_A_open": not S.closed["A"], "fingers_N": S.finger_string_contacts(),
                          "end_ahead_of_fingers_mm": round(self.grip_point_arc() * 1000, 1)}
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def m3(self):
        self._setup_m07("M3")
        holder = {}

        def go():
            self._div_refs()
            loop0 = self.loop_mm()
            r = self.a13_m07()                                     # A13 (pull_across_main; s13 makes a new partial)
            r["loop_before_after_mm"] = [loop0, self.loop_mm()]
            r["drawn_through_M07_mm"] = round(loop0 - self.loop_mm(), 1)
            holder["r"] = r
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def m4(self):
        self._setup_m07("M4")
        S, P = self.S, self.P

        def go():
            self._div_refs()
            loop0 = self.loop_mm()
            import six_run
            old = six_run.END_OUT_TARGET
            six_run.END_OUT_TARGET = M4_OUT
            try:
                r = self.insert_second()                           # A14 (s14), target M4_OUT out of M07-head
            finally:
                six_run.END_OUT_TARGET = old
            r["target_out_of_M07_head_mm"] = M4_OUT * 1000
            r["loop_before_after_mm"] = [loop0, self.loop_mm()]
            # release at the push end: the validated narrow opening vs the wider ones (planner, at the real pose)
            q = S.data.qpos[S.arm.qadr].copy()
            P.sync(S, [S.pad()])
            opts = {f"{w * 1000:.1f}_mm": (P.collision(q, w) or "ok") for w in (OPEN, fc_run.WIDE_OPEN, 0.010, 0.012, 0.015)}
            wall = float((_hole(self, WORK)["exit"] - S.pad()) @ self.fwd)
            r["release_choice"] = {"pad_to_M07_head_inner_wall_mm": round(wall * 1000, 2), "planner": opts,
                                   "chosen": "validated narrow release (run 11 A14) at the 4 mm stop: it leaves the full "
                                             "pushed tail out for the first head grasp; a 7 mm stop would need one more "
                                             "push for the same tail and buys a wider opening that is not needed here"}
            if opts[f"{OPEN * 1000:.1f}_mm"] != "ok":
                self._rec("M4 release: the narrow opening is not collision-free here", planner=opts)
                raise Failure(f"M4: the validated release opening collides at the push end ({opts})")
            self.release(f"M4: release (clamp A closes on M07 first)")
            self.line(S.pad() + [0, 0, 0.03], OPEN, "M4: lift", APPROACH_SPEED)
            S.wait(1.0, "M4: tail left alone")
            r["after_release"] = {"clamp_A": self.clamp_hold("A"), "tail_out_of_M07_head_mm": self.tail_out_mm(),
                                  "loop_mm": self.loop_mm(), "side_B": self.side_B_clearance()}
            if not r["after_release"]["clamp_A"]["squeeze_N"]:
                raise Failure("M4: clamp A does not hold M07 after the release")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    # ---------------------------------------------------------------------------------------------------------------
    # M5 / M6: hand over hand at M07-head
    def _head_pull(self, step, snug):
        self._setup_m07(step)
        S = self.S
        r = self.partial
        loop0, tail0 = self.loop_mm(), self.tail_out_mm()
        r["before"] = {"loop_mm": loop0, "tail_out_of_M07_head_mm": tail0, "side_B": self.side_B_clearance(),
                       "clamp_A": self.clamp_hold("A")}
        if self._holding():
            raise Failure(f"{step}: the hand still holds the string at the start of a stroke step")
        if not S.closed["A"]:
            raise Failure(f"{step}: clamp A is not holding M07 while the Panda is not holding")
        if snug:
            self._stroke_len = STROKE_MAX
        else:
            self._stroke_len = min(STROKE_MAX, loop0 / 1000 - LOOP_AFTER_STROKES)
            if self._stroke_len < STROKE_MIN:
                r["skipped"] = f"loop {loop0} mm: the rest is taken up by the 1 N snug (M6)"
                self._m07 = False
                return r
        r["stroke_mm_planned"] = round(self._stroke_len * 1000, 1)
        self.grasp_log = []
        self.guard = {"max_pull_force_N": 0.0, "max_grip_slip_mm": 0.0, "increments": 0,
                      "limits": {"pull_force_N": T4.PULL_STOP_N, "grip_slip_mm": T4.GRIP_SLIP_STOP * 1000,
                                 "feed_ratio_min": V.FEED_MIN_RATIO, "snug_force_N": fc_run.A15_SNUG_FORCE if snug else None}}

        def stop():
            loop = self.loop_mm()
            return (None, {"loop_mm": loop, "tail_out_mm": self.tail_out_mm()},
                    bool(snug and loop < SNUG_FINE_BELOW * 1000))

        self._option1, self._grip_log, self._rel = True, [], None
        self._m07_tracking, self._align_log, self._chosen_line, self._snug = True, [], None, snug
        self._grip_base = int(self.notes.get("m07_grips", 0))
        self._step_tag = step
        self._active_hole = WORK
        self._closed_skip = self._stroke_skip()
        n0 = self.grasp_count
        search0 = T3.GRASP_SEARCH_START

        def go():
            self._div_refs()
            S.mark(f"{step}: {'final snug' if snug else 'stroke'} at M07-head (string-tracking; clamp A holds at release)")
            for k in range(1, RETRIES + 1):
                try:
                    self.pull_tail(WORK, step, stop, snug=snug, max_grips=SNUG_GRIPS if snug else 1,
                                   between=self._between_grips)
                    break
                except Failure as e:
                    msg = str(e)
                    if not snug and "not finished after 1 grips" in msg:
                        break
                    planner = any(x in msg for x in ("no collision-free way", "no IK", "planner", "no plan"))
                    if planner and not self._holding() and k < RETRIES:
                        T3.GRASP_SEARCH_START += 0.004             # an alternative grasp point, 4 mm farther out
                        self._rec("planner rejected the grasp before closing -> grasp 4 mm farther out", attempt=k,
                                  why=msg[:300], grasp_search_from_mm=round(T3.GRASP_SEARCH_START * 1000, 1))
                        continue
                    raise
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            T3.GRASP_SEARCH_START = search0
            self._closed_skip = None
            self._active_hole = None
            self._option1 = False
            g = (r.get("grips") or [{}])[-1]
            sg = (self.grasp_log or [{}])[-1]
            r["summary"] = {
                "step": step, "snug": snug, "loop_before_after_mm": [loop0, self.loop_mm()],
                "tail_out_before_after_mm": [tail0, self.tail_out_mm()],
                "drawn_out_of_M07_head_mm": round(self.tail_out_mm() - tail0, 1),
                "hand_travel_mm": g.get("pulled_mm"), "max_pull_force_N": self.guard.get("max_pull_force_N"),
                "max_grip_slip_mm": self.guard.get("max_grip_slip_mm"), "grip_force_N": g.get("grip_force_N"),
                "stopped_because": r.get("stopped_because"),
                "pull_line": (sg.get("stroke2") or {}).get("pull_line"), "grasps_in_step": self.grasp_count - n0,
                "still_holding": bool(self._holding()), "clamp_A": self.clamp_hold("A"),
                "planning": [{k: x.get(k) for k in ("t", "pull_line_chosen", "pull_line_candidates_tried")}
                             for x in ((self._grip_log or [{}])[-1].get("settle_rows") or [])][-2:]}
            r["stroke_monitor_rows"] = self._align_log
            r["per_grip"] = self._grip_log
            r["last_release"] = self._close_release_watch()
            r["safety_monitor"] = self.guard
            r["string_aligned_grasps"] = self.grasp_log
            self.notes["m07_grips"] = self._grip_base + len(self._grip_log or [])
            self._m07_tracking, self._align_log, self._snug = False, None, False
            self._m07 = False
            print(f"    {step}: {json.dumps({k: v for k, v in r['summary'].items() if k != 'planning'}, default=float)}",
                  flush=True)

    def _m5(self, k):
        return self._head_pull(f"M5{'abcdefgh'[k - 1]}", snug=False)

    def m6(self):
        return self._head_pull("M6", snug=True)

    # ---------------------------------------------------------------------------------------------------------------
    # M7: clamp A secures M07, the Panda lets go
    CLAMP_WATCH = 3.0

    def m7(self):
        self._setup_m07("M7")
        S, P = self.S, self.P
        r = self.partial

        def go():
            self._div_refs()
            if not self._holding():
                raise Failure("M7: the Panda does not hold the string (clamp A must close while it does)")
            r["before"] = {"loop_mm": self.loop_mm(), "tail_out_of_M07_head_mm": self.tail_out_mm(),
                           "fingers_N": S.finger_string_contacts(), "clamp_A": self.clamp_hold("A")}
            S.wait(1.0, "M7: hold the snug loop")
            loop_h = self.loop_mm()
            if not S.closed["A"]:
                S.closed["A"] = True                               # (commanded shut on the string it holds, as LC)
                S.clamp(True, "M7: clamp A closes on M07 (the Panda still holds)")
            S.wait(0.5, "M7: clamp A closed, the Panda still holds")
            hold0 = self.clamp_hold("A")
            r["clamp_A_closed"] = hold0
            if not hold0["squeeze_N"]:
                raise Failure("M7: clamp A closed but does not squeeze the string")
            S.set_grip_force(tm.RELAX_FORCE, "M7: relax the grip slowly", ramp=tm.RELAX_TIME)
            S.wait(0.5, "M7: relax the grip slowly")
            self.release("M7: release (clamp A holds M07)")
            S.set_grip_force(self.grip, "M7: fingers open", ramp=0.1)
            q = S.data.qpos[S.arm.qadr].copy()
            P.sync(S, [S.pad()])
            wide = next((w for w in self.RELEASE_WIDE if P.collision(q, w) is None), OPEN)
            r["release_width_mm"] = round(wide * 1000, 1)
            S.fingers(wide, "M7: open the fingers wide", 0.4)
            self.line(S.pad() + [0, 0, 0.05], wide, "M7: lift the open hand 50 mm", APPROACH_SPEED)
            S.fingers(OPEN, "M7: fingers back to the normal opening", 0.3)
            S.wait(self.CLAMP_WATCH, "M7 watch: clamp A alone holds M07")
            hold1 = self.clamp_hold("A")
            moved = hold1["string_at_jaws_from_end_A_mm"] - hold0["string_at_jaws_from_end_A_mm"]
            r["after_release"] = {"clamp_A": hold1, "string_moved_in_clamp_A_mm": round(moved, 2),
                                  "loop_mm": self.loop_mm(), "loop_grew_back_mm": round(self.loop_mm() - loop_h, 1),
                                  "tail_out_of_M07_head_mm": self.tail_out_mm(), "division": self._division(),
                                  "side_B": self.side_B_clearance(), "watched_s": self.CLAMP_WATCH}
            print(f"    M7 after the Panda let go: {json.dumps(r['after_release'], default=float)}", flush=True)
            if abs(moved) > DIV_LIMIT * 1000:
                raise Failure(f"M7: M07 not held: the string moved {moved:+.2f} mm in clamp A's jaws")
            if not hold1["squeeze_N"]:
                raise Failure("M7: clamp A lost its squeeze after the Panda let go")
            L = S.length
            a7h, a7t = self.at_hole_from_A(WORK), self.at_hole_from_A("M07-throat")
            a8 = self.at_hole_from_A("M08-head")
            r["string_budget"] = {"end_A_tail_out_of_M07_head_mm": round(a7h * 1000, 1),
                                  "M07_head_to_M07_throat_mm": round((a7t - a7h) * 1000, 1),
                                  "throat_loop_mm": self.loop_mm(), "end_A_side_to_M08_head_mm": round(a8 * 1000, 1),
                                  "string_length_mm": round(L * 1000, 1),
                                  "M06_needs_about_mm": 447, "enough_for_M06": bool(a7h >= 0.447)}
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False


for _k in range(1, 9):
    setattr(M07Run, f"m5_{_k}", (lambda k: lambda self: self._m5(k))(_k))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="M0")
    ap.add_argument("--to", dest="stop", default="M7")
    ap.add_argument("--load-dir", default=str(SL.OUT))
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    t0 = time.time()
    run = M07Run(a.load_dir, OUT, a.tag)
    print(json.dumps(run.run(a.start, a.stop, TT.TM.START), indent=1, default=float)[:8000])
    if (OUT / "after_M7.pkl").exists() and run.log and run.log[-1]["step"] == "M7" and run.log[-1]["ok"]:
        shutil.copy(OUT / "after_M7.pkl", OUT / "after_M07.pkl")
        print("M07 complete: checkpoint", OUT / "after_M07.pkl", flush=True)
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
