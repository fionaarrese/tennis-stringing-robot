r"""
reserve_loop.py - the single moving reserve loop (2026-11-22), reusable for every main.

Strategy (user, 2026-11-22). ONE active reserve loop moves from main to main:
  - clamp B stays on the centre division; the Panda threads the working main W;
  - the tip is carried on and inserted just far enough into the next main's hole N for clamp A, which closes on it
    before the Panda lets go (next-hole-first, nhf_test.py N2-N5);
  - then the Panda pulls string out of W, hand over hand: every stroke shortens the OLD loop (behind W) and lengthens
    the NEW loop (W -> N) by the same length;
  - W is complete only when the old loop is taken up to a short, seated path (measured, not counted in strokes);
    the new loop is then the working loop of the next main.

What this module adds to a run class (mixin, used before the run class in the MRO):
  rl_metrics()      old loop length and slack, new loop length, the main W's seating, clamp A on the tip
  rl_completion()   the explicit completion condition (each part measured, pass / fail with the numbers)
  rl_plan()         planner only: where to grasp the new loop and how to pull it (grasp map along the WHOLE loop,
                    hand rolls about the string, real robot geometry >= V.PATH_MARGIN from all other string, pull
                    lines that draw string out of W, kept clear of the fixed string, ranked by the feed they give)
  rl_stroke()       one transfer stroke in physics: settle, planned approach, grasp, pull in increments with the
                    guards, release in place, lift
Configuration per main (class attributes): RL_WORK (W's hole where the new loop starts, the Panda pulls here),
RL_NEXT (N's hole, clamp A holds the tip inside it), RL_OLD (the old loop's two holes, W's partner hole second).
For M07 -> M06: RL_WORK "M07-head", RL_NEXT "M06-head", RL_OLD ("M08-throat", "M07-throat").
For M06 -> M05 it would be "M06-throat", "M05-throat", ("M07-head", "M06-head").

Why the grasp is not next to W (planner, diagnostics/next_hole_first/loop_access.py, after_N5): the new loop hangs as
an upright O; within 100 mm of M07-head every approach either meets the loop's M06 leg (from above), comes 3-6 mm from
side B (from the side), or hits the frame / TF7000. 120-160 mm along the loop (its lower part) the hand is 18-24 mm
from all other string. A grasp at arc s along a loop of length L can pull until the leg grip -> N (length L - s,
fixed: end A is clamped) is straight, so a stroke feeds at most about L - 2 s; the guard below stops the stroke while
that leg still has RL_SLACK_KEEP of slack, so the pull never reaches clamp A.

Nothing here changes physics, Setting A, clamps or safety limits; the stroke uses the validated limits (4 N pull,
1 mm grip slip, feed rule, 1 N snug, robot / string / clamp monitors of the run).
"""
import json
import math

import mujoco
import numpy as np

from step_L_test import CLOSED_PLAN, OPEN, Failure, scene_fc, V, tail_method
from main_string_run import APPROACH_SPEED, JOINT_SPEED
from m07_test import T4, tm

# ---- completion condition (new, measured; no safety limit is changed) -------------------------------------------
RL_OLD_SLACK_MAX = 0.025      # m: old loop minus the straight chord between its two hole entries (a seated wrap)
RL_OLD_BULGE_MAX = 0.008      # m: no old-loop point farther than this from that chord (it lies on the frame)
RL_MAIN_EXCESS_MAX = 0.003    # m: main W's string minus its hole-to-hole polyline (straight across the bed)
RL_REGROW_MAX = 0.005         # m: old loop may grow back at most this in the watch after the Panda lets go
RL_SNUG_N = 1.0               # N: the final snug's force limit (fc_run.A15_SNUG_FORCE, validated) - not tension
# ---- stroke --------------------------------------------------------------------------------------------------------
RL_STROKE_MAX = 0.135         # m of hand travel per stroke (M07's validated STROKE_MAX)
RL_STROKE_MIN = 0.015         # m: a stroke predicted to feed less is not worth a grasp
RL_INC = 0.010                # m per guarded increment (P4: 15 mm)
RL_SNUG_INC = 0.002           # m per increment in the snug (M6: 2 mm)
RL_SNUG_FROM = 0.150          # m: old loop below this -> the remaining take-up is the 1 N snug (M07 LOOP_AFTER_STROKES)
RL_SLACK_KEEP = 0.020         # m: the leg grip -> N keeps at least this slack (arc - chord): the pull never reaches clamp A
RL_GRASP_FROM = 0.030         # m: grasps from this far along the loop from W ...
RL_GRASP_STEP = 0.015         # ... every this
RL_ROLLS = tuple(range(0, 360, 30))
RL_OWN = 0.030                # m of string each side of the grasp that the fingers / hand may be near (the grasped part)
RL_GAP_MIN = V.PATH_MARGIN    # robot (real geometry) to all other string at the approach and grasp
RL_FIXED_CLEAR = V.PATH_MARGIN  # pull line to the fixed string (side B, the tip leg near N, string beyond W)
RL_TIP_LEG_FIXED = 0.120      # m of the new loop outside N counted as fixed (it barely moves while W is pulled)
RL_LINES = [(h, r) for r in (-20, 0, -40, 20, 40) for h in (0, -30, 30, -60, 60, -90, 90)]
RL_FEED_RATIO_MIN = 0.8       # pull line: >= this fraction of the hand travel along grip - W (string drawn out of W)
RL_RELEASE = (0.0035, 0.0045, 0.0056)  # per finger, narrowest first (N3 / N5 validated openings at the wall). T02 try 3
                             # (2026-11-23): a 15 mm opening swept the right finger into the slack tip leg where it
                             # leaves the grip; the hand then dragged it 10.3 mm while backing out
RL_DONE_TOL = 0.001          # m: the stroke's planned travel counts as done within this (the hand lags ~0.1 mm)
RL_LIFT = 0.050
RL_APPROACH = 0.060
RL_WATCH = 1.0
RL_LEG_STEP = 0.010           # m: predicted tip-leg polyline resampled at the planner capsule length (2 x SEG)
RL_LEG_Z_MIN = 0.0           # m: measured tip leg 30-120 mm beyond the grasp must lie at least this far beyond the pad
                             # (hand frame z, toward the fingertips): the hand comes from OUTSIDE the loop's curve.
                             # T01 / T02 recordings: -4...-26 mm (hand inside the curve) -> the leg lay on a finger
RL_BACK_TILTS = (0, 30, -30, 60, -60)  # deg: release back-out directions tried, the approach axis n turned about the
                             # string (x) - chosen on the MEASURED string just before the release
RL_BACK_LEN = 0.110          # m: back-out length checked (50 + 2 x 30 mm, as the release moves)
RL_CENTRE_TOL = 0.0008       # m: the released piece is free when the robot is this far from it (else centre again)
RL_CENTRE_MAX = 0.004        # m: largest centring shift (less than the release opening per finger + string radius)
RL_UNLOAD_N = 0.20           # N: before letting go, ease the hand back along the pull until the leg to W carries < this
RL_UNLOAD_STEP = 0.002       # m per easing step (the stroke's own path, backwards)
RL_UNLOAD_MAX = 0.012        # m at most (T03 tries 1-4: the taut leg to W pressed the open fingers 1.0-1.6 N -> dragged)
RL_SIDE_STEP = 0.002         # m: sideways steps of the open hand toward where the released string presses ...
RL_SIDE_MAX = 0.016          # ... until no finger touches it (T03 try 3: aligned, it still pressed 1.5 N on the right pad)
RL_FREE_N = 0.05             # N: finger-string force counted as "not touching"
RL_CARRY_MAX = 0.5           # the released piece may move at most this fraction of a back-out move (else: dragged)
RL_BACK_FIRST = 0.015        # m: first back-out move; then check the released piece did not come along
# ---- adaptive take-up of the last old loop (2026-11-23, opt-in: run.rl_takeup; replaces the 1 N snug) ------------
# Normal strokes continue below RL_SNUG_FROM; the validated 4 N stop (T4.PULL_STOP_N) stays the safety stop.
RL_TAKEUP_SLACK = 0.010      # m: aim to leave this much old-loop slack (arc - chord); completion limits unchanged
RL_TAKEUP_CEIL_N = 3.5       # N: the stroke ends here (working ceiling, a margin under the 4 N safety stop)
RL_TAKEUP_INC = (0.001, 0.005)  # m: increment = (slack - target) / 4, clipped; 1 mm once the pull is > RL_TAKEUP_FINE_N
RL_TAKEUP_FINE_N = 2.5
RL_TAKEUP_SLOW = 0.030       # m of slack below which the pull runs at half speed
RL_TAKEUP_STALL_N = 0.4      # N: force rose this much over the last 3 increments ...
RL_TAKEUP_STALL_MM = 1.0     # ... while the old loop shortened less than this -> taut or jammed: stop
RL_TAKEUP_STROKES = 3        # take-up strokes at most (each one's spring-back after release is measured)
# T07 try 1 (run _rlTU, 2026-11-23): at an old loop of 52 mm the loop stopped shortening while the hand went on;
# 0.1 s later the string jammed on the M07-throat hole edge, overlap 0.18 -> 0.64 mm in < 60 ms (safety stop).
# Take-up try 2 adds (no limit changed):
RL_TAKEUP_FINE_LOOP = 0.075  # m: below this old loop, 1 mm moves at a quarter of the tail speed
RL_TAKEUP_OVERLAP_STOP = 0.00025  # m: stop once the deepest string-frame overlap reaches 40 % of the 0.625 mm limit
RL_TAKEUP_FEED_FRAC = 0.5    # stop when 2 moves in a row shorten the old loop by < this fraction of the hand move
RL_TAKEUP_LOOP_MIN = 0.072   # m: stop at this old loop. T07 try 2 (guards above, floor 60 mm): smooth 102 -> 61.9 mm
                             # (overlap <= 0.21 mm), then the loop jammed again and the pull jumped to 4.9 N within one
                             # 1 mm move (safety stop). Jams at 52 / 62 mm; both tries passed 75 mm cleanly -> 10 mm margin
RL_VIA_UP = (None, 0.10, 0.20)  # direct joint move, else lift this far, move high, come down (T01 try 1: the
                                # direct sweep from M06-head passed ~12 mm from the tip leg and threw it)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class ReserveLoop:
    RL_WORK = "M07-head"
    RL_NEXT = "M06-head"
    RL_OLD = ("M08-throat", "M07-throat")

    # ---- geometry / measurements ---------------------------------------------------------------------------------
    def _rl_h(self, name):
        return scene_fc.hole_world(name)

    def _rl_arcs(self):
        pts = self.S.string_points("A")
        arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        return pts, arcB[-1] - arcB                               # arc from end A of every point

    def rl_metrics(self):
        S = self.S
        pts, aA = self._rl_arcs()
        aw, an = self.at_hole_from_A(self.RL_WORK), self.at_hole_from_A(self.RL_NEXT)
        o_far, o_near = self.RL_OLD
        af, ann = self.at_hole_from_A(o_far), self.at_hole_from_A(o_near)
        ef, en = self._rl_h(o_far)["entry"], self._rl_h(o_near)["entry"]
        chord = float(np.linalg.norm(ef - en))
        lo, hi = sorted((af, ann))
        old = pts[(aA > lo) & (aA < hi)]
        ab = ef - en
        u = np.clip((old - en) @ ab / (ab @ ab), 0, 1) if len(old) else np.zeros(0)
        bulge = float(np.linalg.norm(old - (en + u[:, None] * ab), axis=1).max()) if len(old) else 0.0
        hw, hn = self._rl_h(self.RL_WORK), self._rl_h(o_near)
        poly = (np.linalg.norm(hw["exit"] - hw["entry"]) + np.linalg.norm(hn["exit"] - hw["exit"])
                + np.linalg.norm(hn["entry"] - hn["exit"]))
        main_arc = abs(ann - aw)
        win, S.arc_window = S.arc_window, None
        try:
            ca = self.clamp_hold("A")
        finally:
            S.arc_window = win
        return {"t": round(S.data.time, 3),
                "old_loop_mm": round((hi - lo) * 1000, 1), "old_chord_mm": round(chord * 1000, 1),
                "old_slack_mm": round((hi - lo - chord) * 1000, 1), "old_bulge_mm": round(bulge * 1000, 1),
                "new_loop_mm": round((aw - an) * 1000, 1),
                "main_W_string_mm": round(main_arc * 1000, 1), "main_W_polyline_mm": round(float(poly) * 1000, 1),
                "main_W_excess_mm": round((main_arc - poly) * 1000, 2),
                "tip_in_N_from_entry_mm": round(an * 1000, 1),
                "clamp_A": {"closed": ca["closed"], "squeeze_N": ca["squeeze_N"],
                            "string_at_jaws_from_end_A_mm": ca["string_at_jaws_from_end_A_mm"]}}

    def rl_completion(self, m=None, snug=None, regrow_mm=None):
        """The completion condition of main W. Every part measured; W is complete only if all pass."""
        m = m or self.rl_metrics()
        ref = self.notes.get("rl_start")
        moved = None if ref is None else round(ref["old_loop_mm"] - m["old_loop_mm"], 1)
        gained = None if ref is None else round(m["new_loop_mm"] - ref["new_loop_mm"], 1)
        c = {
            "old_loop_taken_up": {"slack_mm": m["old_slack_mm"], "limit_mm": RL_OLD_SLACK_MAX * 1000,
                                  "ok": m["old_slack_mm"] <= RL_OLD_SLACK_MAX * 1000},
            "old_loop_on_the_frame": {"bulge_mm": m["old_bulge_mm"], "limit_mm": RL_OLD_BULGE_MAX * 1000,
                                      "ok": m["old_bulge_mm"] <= RL_OLD_BULGE_MAX * 1000},
            "transferred_to_new_loop": {"old_loop_shortened_mm": moved, "new_loop_lengthened_mm": gained,
                                        "difference_mm": None if moved is None else round(gained - moved, 1),
                                        "ok": moved is not None and abs(gained - moved) <= 5.0},
            "main_W_seated_straight": {"excess_mm": m["main_W_excess_mm"], "limit_mm": RL_MAIN_EXCESS_MAX * 1000,
                                       "ok": bool(m["main_W_excess_mm"] <= RL_MAIN_EXCESS_MAX * 1000)},
            "snug_by_force_not_tension": {"snug": snug, "limit_N": RL_SNUG_N,
                                          "ok": snug is None or (snug.get("max_pull_N", 0) <= T4.PULL_STOP_N)},
            "tip_still_in_clamp_A": {"closed": m["clamp_A"]["closed"], "squeeze_N": m["clamp_A"]["squeeze_N"],
                                     "ok": bool(m["clamp_A"]["closed"] and m["clamp_A"]["squeeze_N"])}}
        if regrow_mm is not None:
            c["stays_seated_after_release"] = {"old_loop_grew_mm": regrow_mm, "limit_mm": RL_REGROW_MAX * 1000,
                                               "ok": regrow_mm <= RL_REGROW_MAX * 1000}
        c["complete"] = all(v["ok"] for v in c.values() if isinstance(v, dict))
        return c

    # ---- planner ---------------------------------------------------------------------------------------------------
    def _rl_place(self, skip):
        """Planner obstacle capsules on the string except where skip(arc from A) is true; returns each capsule's arc."""
        S, P = self.S, self.P
        P.sync(S)
        m = P.model
        pts = S.string_points("A")[::-1]
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        a, b = pts[0:-2:2], pts[2::2]
        mid = (arc[0:-2:2] + arc[2::2]) / 2
        k, arcs = 0, []
        for i in range(len(a)):
            if skip(mid[i]) or k >= P.ncap:
                continue
            g = P.caps[k]
            m.geom_pos[g] = (a[i] + b[i]) / 2
            q = np.zeros(4)
            mujoco.mju_quatZ2Vec(q, unit(b[i] - a[i]))
            m.geom_quat[g] = q
            arcs.append(mid[i])
            k += 1
        P.strings_on = k
        return arcs

    def _rl_gap(self, qs, a_g, finger=OPEN):
        """Smallest distance (m) of the robot's real collision geometry along qs to the string outside +-RL_OWN of
        the grasp, and (arc from A of that string, robot body)."""
        arcs = self._rl_place(lambda s_: abs(s_ - a_g) < RL_OWN)
        return self._rl_gap_placed(qs, finger, arcs)

    def _rl_place_poly(self, polys):
        """Planner capsules along given polylines (predicted string shapes); returns a label per capsule."""
        P = self.P
        m = P.model
        m.geom_pos[P.caps] = [0, 0, -5.0]
        k, lab = 0, []
        for name, poly in polys:
            for i in range(len(poly) - 1):
                if k >= P.ncap:
                    break
                g = P.caps[k]
                m.geom_pos[g] = (poly[i] + poly[i + 1]) / 2
                q = np.zeros(4)
                mujoco.mju_quatZ2Vec(q, unit(poly[i + 1] - poly[i]))
                m.geom_quat[g] = q
                lab.append(f"{name} {round((i + 0.5) * RL_LEG_STEP * 1000 + RL_OWN * 1000)} mm")
                k += 1
        P.strings_on = k
        return lab

    def _rl_leg_shapes(self, A, B, length):
        """Predicted tip leg from the grip A to N's entry B (string length `length`, end A clamped): taut (straight)
        and hanging (parabola sagging under gravity by the depth its slack allows). Each starts RL_OWN beyond the
        grip (the grasped part), sampled every RL_LEG_STEP of arc."""
        c = float(np.linalg.norm(B - A))
        u = unit(B - A)
        dn = np.array([0, 0, -1.0]) - u * (-u[2])
        dn = unit(dn) if np.linalg.norm(dn) > 1e-6 else np.array([1.0, 0, 0])
        h = math.sqrt(max(0.0, 3 * c * max(0.0, length - c) / 8))
        out = []
        for name, hh in (("taut leg", 0.0), ("hanging leg", h)):
            tau = np.linspace(0, 1, 400)
            pts = A + np.outer(tau, B - A) + np.outer(4 * hh * tau * (1 - tau), dn)
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            want = np.arange(RL_OWN, arc[-1] - 0.005, RL_LEG_STEP)
            poly = np.array([np.interp(want, arc, pts[:, j]) for j in range(3)]).T
            if len(poly) >= 2:
                out.append((name, poly))
        return out

    def _rl_gap_placed(self, qs, finger, arcs):
        P = self.P
        m, cd = P.model, P.cdata
        caps = [int(c) for c in P.caps[:P.strings_on]]
        if not hasattr(self, "_rl_rob"):
            self._rl_rob = [g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot
                            and (m.geom_contype[g] | m.geom_conaffinity[g])]
        best, who, ft = 0.05, (None, None), np.zeros(6)
        for q in qs:
            cd.qpos[:] = P.template
            cd.qpos[P.arm.qadr] = q
            cd.qpos[P.arm.fadr] = finger
            mujoco.mj_kinematics(m, cd)
            for a in self._rl_rob:
                for j, b in enumerate(caps):
                    if np.linalg.norm(cd.geom_xpos[a] - cd.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > best:
                        continue
                    d = mujoco.mj_geomDistance(m, cd, a, b, best, ft)
                    if d < best:
                        best, who = d, (arcs[j], m.body(m.geom_bodyid[a]).name)
        return best, who

    def _rl_path_gap(self, qs, a_g, finger=OPEN):
        """Robot-to-other-string gap along a path that starts where the robot is now (T02 dry run, 2026-11-23: after
        the release and 50 mm lift the hand is already 5.9 mm from the loop, so a plain minimum rejects every path).
        Rule: until the gap first reaches RL_GAP_MIN the robot must move away (gap never more than 0.5 mm below the
        gap so far); from then on the gap stays >= RL_GAP_MIN. Returns (the gap the rule is judged on, who)."""
        gaps = []
        for q in qs:
            g, who = self._rl_gap([q], a_g, finger)
            gaps.append((g, who))
        best = gaps[0][0]
        reached = gaps[0][0] >= RL_GAP_MIN
        worst = (gaps[0][0] if not reached else RL_GAP_MIN + 1, gaps[0][1])
        for g, who in gaps[1:]:
            if not reached:
                if g < best - 0.0005:
                    return g, who                                   # closes in before it is clear: rejected
                best = max(best, g)
                if g >= RL_GAP_MIN:
                    reached, worst = True, (g, who)
            elif g < worst[0]:
                worst = (g, who)
        if not reached:
            return worst
        return (max(worst[0], RL_GAP_MIN) if worst[0] >= RL_GAP_MIN else worst[0]), worst[1]

    def _rl_rot(self, t, roll):
        """Hand orientation: string along the pads (x = t), approach axis n turned `roll` about the string from
        straight above (0) toward t x up (90)."""
        up = np.array([0, 0, 1.0])
        e1 = unit(up - t * (up @ t)) if abs(up @ t) < 0.95 else unit(np.array([1.0, 0, 0]) - t * t[0])
        e2 = np.cross(t, e1)
        c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
        n = unit(c * e1 + s * e2)
        z = -n
        x = unit(t - z * (t @ z))
        return np.column_stack([x, np.cross(z, x), z]), n

    def _rl_loop(self):
        pts, aA = self._rl_arcs()
        aw, an = self.at_hole_from_A(self.RL_WORK), self.at_hole_from_A(self.RL_NEXT)
        return pts, aA, aw, an

    def _rl_point(self, pts, aA, a):
        i = int(np.argmin(np.abs(aA - a)))
        j0, j1 = max(i - 3, 0), min(i + 3, len(pts) - 1)
        t = unit(pts[j0] - pts[j1])
        if aA[j0] > aA[j1]:
            t = -t                                                 # t points toward N (decreasing arc from A)
        return pts[i].copy(), t

    def _rl_fixed(self, pts, aA, aw, an):
        return pts[(aA > aw + 0.020) | (aA < an + RL_TIP_LEG_FIXED)]

    def _rl_stroke_skip(self):
        """Closed-finger planning while pulling: the new loop (W's entry + 20 mm .. N + RL_TIP_LEG_FIXED) moves with
        the hand; everything else is an obstacle."""
        def make(_a_g):
            aw, an = self.at_hole_from_A(self.RL_WORK), self.at_hole_from_A(self.RL_NEXT)
            return lambda s_: an + RL_TIP_LEG_FIXED < s_ <= aw + 0.020
        return make

    def _rl_pose_ok(self, g, rot, a_g, q0):
        """Cheap pre-filter (2026-11-23, T02 planned > 2 h): IK at the grasp pose and at the approach point,
        collision-free, robot >= RL_GAP_MIN from other string at the grasp pose. Only candidates passing it get the
        full path planning and the full-path gap check (unchanged)."""
        P = self.P
        self._rl_place(lambda s_: abs(s_ - a_g) < RL_OWN)
        for seed in [q0] + list(P.arm.seeds):
            q, pe, ae = P.arm.solve(seed, g, rot, iters=400)
            if not P.arm.good(pe, ae):
                continue
            try:
                if P.collision(q, OPEN):
                    continue
            except Exception:
                continue
            gp, _ = self._rl_gap([q], a_g)
            if gp >= RL_GAP_MIN:
                return True, round(gp * 1000, 1)
            self._rl_place(lambda s_: abs(s_ - a_g) < RL_OWN)
        return False, None

    def _rl_leg_side(self, pts, aA, a_g, g, rot):
        """Lowest hand-frame z (toward the fingertips) of the measured tip leg 30-120 mm beyond the grasp."""
        sel = (aA < a_g - RL_OWN) & (aA > a_g - 0.120)
        return float(((pts[sel] - g) @ rot[:, 2]).min()) if sel.any() else 1.0

    def _rl_leg_check(self, q_end, back_qs, A, s, L, wide):
        """T02 tries 11-13 (2026-11-23, recordings: release_geometry.py): the tip leg leaving the grip lay along a
        finger and the hand, so no release could leave it untouched. Rule: at the stroke end the predicted tip leg
        (taut and hanging shapes, from RL_OWN beyond the grip to N) is >= RL_GAP_MIN from the whole robot (real
        geometry, fingers at the release opening) and stays so along the planned back-out."""
        en = self._rl_h(self.RL_NEXT)["entry"]
        lab = self._rl_place_poly(self._rl_leg_shapes(A, en, L - s))
        g0, w0 = self._rl_gap_placed([q_end], wide, lab)
        gb, wb = self._rl_gap_placed(list(back_qs)[::max(1, len(back_qs) // 25)] + [back_qs[-1]], wide, lab)
        return min(g0, gb), (w0 if g0 <= gb else wb)

    def _rl_line_eval(self, g, s, L, q_g, rot, d, snug, fixed, n=None):
        """Travel along d (<= stroke max) before the leg grip -> N would keep < RL_SLACK_KEEP slack; planner and
        clearance of the pull; predicted feed. Returns a dict (ok or problem)."""
        P = self.P
        ew, en = self._rl_h(self.RL_WORK)["entry"], self._rl_h(self.RL_NEXT)["entry"]
        leg_n = L - s
        tmax = RL_STROKE_MAX
        for tt in np.arange(0.005, RL_STROKE_MAX + 1e-9, 0.005):
            if np.linalg.norm(g + d * tt - en) > leg_n - RL_SLACK_KEEP:
                tmax = tt - 0.005
                break
        feed = float(np.linalg.norm(g + d * tmax - ew)) - s
        r = {"travel_mm": round(tmax * 1000, 1), "predicted_feed_mm": round(feed * 1000, 1)}
        if (feed < RL_STROKE_MIN and not snug) or tmax < 0.010:
            r["problem"] = "feeds too little before the tip leg would straighten"
            return r
        line = g + np.outer(np.linspace(0, tmax, 14), d)
        r["clear_of_fixed_mm"] = round(float(np.min(np.linalg.norm(line[:, None] - fixed[None], axis=2))) * 1000, 1)
        if r["clear_of_fixed_mm"] < RL_FIXED_CLEAR * 1000:
            r["problem"] = "pull line too close to the fixed string"
            return r
        try:
            self._rl_place(self._rl_stroke_skip()(None))
            path = P.line(q_g, g + d * tmax, rot, CLOSED_PLAN, "plan: transfer stroke")
            q_end = path[-1]
            wide = next((w for w in RL_RELEASE if P.collision(q_end, w) is None), None)
            if wide is None:
                r["problem"] = "no collision-free wide release at the stroke end"
                return r
            P.sync(self.S, [g + d * tmax])
            back = P.line(q_end, g + d * tmax + (np.array([0, 0, 1.0]) if n is None else n) * RL_BACK_LEN, rot, wide,
                          "plan: back the open hand out")
            r["release_mm"] = round(wide * 1000, 1)
            lg, lw = self._rl_leg_check(q_end, back, g + d * tmax, s, L, wide)
            r["tip_leg_gap_mm"] = round(lg * 1000, 1)
            if lg < RL_GAP_MIN:
                r["problem"] = (f"tip leg at the stroke end would lie {lg * 1000:.1f} mm from the hand "
                                f"({lw[0]} beyond the grip, {lw[1]})")
        except Failure as e:
            r["problem"] = str(e)[:100]
        except Exception as e:                                     # (mujoco arena overflow in a deep collision pose)
            r["problem"] = f"collision check overflow ({type(e).__name__})"
        return r

    def rl_plan(self, snug=False, only=None, log=True):
        """Planner only. Grasp candidates along the whole new loop (from W), ranked by an upper bound on their feed
        (bound = min(stroke max, L - 2 s - slack keep)); the first fully accepted candidate with the best feed wins
        (branch and bound). only=(s, roll) re-checks one candidate. Returns the plan or raises Failure."""
        S, P = self.S, self.P
        pts, aA, aw, an = self._rl_loop()
        L = aw - an
        ew = self._rl_h(self.RL_WORK)["entry"]
        fixed = self._rl_fixed(pts, aA, aw, an)
        q0 = S.q_cmd.copy()
        if only is not None:
            cands = [only[0]]
        else:
            cands = list(np.arange(RL_GRASP_FROM, L - RL_GRASP_FROM, RL_GRASP_STEP))
            bound = {s: min(RL_STROKE_MAX, L - 2 * s - RL_SLACK_KEEP) for s in cands}
            cands.sort(key=lambda s: -bound[s])
        best, tried = None, []
        excl = getattr(self, "_rl_exclude", set())
        for s in cands:
            if only is None and best is not None and min(RL_STROKE_MAX, L - 2 * s - RL_SLACK_KEEP) * 1000 <= best["predicted_feed_mm"]:
                break
            a_g = aw - s
            g, t = self._rl_point(pts, aA, a_g)
            row = {"s_mm": round(s * 1000), "rolls": {}}
            prev = getattr(self, "_rl_last_roll", None)
            rolls = [only[1]] if only is not None else ([prev] + [x for x in RL_ROLLS if x != prev] if prev in RL_ROLLS
                                                        else list(RL_ROLLS))
            for roll in rolls:
                if only is None and (round(s * 1000), roll) in excl:
                    row["rolls"][roll] = "excluded (failed before)"
                    continue
                rot, n = self._rl_rot(t, roll)
                legz = self._rl_leg_side(pts, aA, a_g, g, rot)
                if legz < RL_LEG_Z_MIN:
                    row["rolls"][roll] = f"hand inside the loop's curve: tip leg {legz * 1000:.0f} mm behind the pad"
                    continue
                if only is None:
                    okp, gp0 = self._rl_pose_ok(g, rot, a_g, q0)
                    if not okp:
                        row["rolls"][roll] = "pre-filter: no collision-free IK at the grasp pose >= 10 mm from other string"
                        continue
                try:
                    gap, who, segs, inq = None, (None, None), None, None
                    vfail = None
                    for via in RL_VIA_UP:                          # T01 try 1: the WHOLE approach must keep 10 mm
                      try:
                        self._rl_place(lambda s_: abs(s_ - a_g) < RL_OWN)
                        app = g + n * RL_APPROACH
                        if via is None:
                            sg = P.goto(q0, app, rot, OPEN, "plan: to the approach point")
                        else:                                      # lift straight up, joint move high, come down
                            p0, r0 = P.arm.fk(q0)[:2]
                            self._rl_place(lambda s_: abs(s_ - a_g) < RL_OWN)
                            l1 = P.line(q0, p0 + [0, 0, via], r0, OPEN, "plan: lift")
                            self._rl_place(lambda s_: abs(s_ - a_g) < RL_OWN)
                            sg2 = P.goto(l1[-1], app + [0, 0, via], rot, OPEN, "plan: high over the approach point")
                            self._rl_place(lambda s_: abs(s_ - a_g) < RL_OWN)
                            l3 = P.line(sg2[-1][1][-1], app, rot, OPEN, "plan: down to the approach point")
                            sg = [("line", l1)] + sg2 + [("line", l3)]
                        q1 = sg[-1][1][-1]
                        self._rl_place(lambda s_: abs(s_ - a_g) < RL_OWN)
                        iq = P.line(q1, g, rot, OPEN, "plan: in beside the string")
                        allq = [q for _, qq in sg for q in qq]
                        allq = allq[::max(1, len(allq) // 150)] + [allq[-1]] + list(iq)
                        gp, wh = self._rl_path_gap(allq, a_g)
                        gp = min(gp, self._rl_gap(list(iq[-10:]), a_g)[0])     # the grasp itself: plain 10 mm
                        if gap is None or gp > gap:
                            gap, who, segs, inq = gp, wh, sg, iq
                        if gp >= RL_GAP_MIN:
                            break
                      except Failure as e:
                        vfail = e
                    if gap is None:
                        raise vfail
                except Failure as e:
                    row["rolls"][roll] = str(e)[:60]
                    continue
                except Exception as e:
                    row["rolls"][roll] = f"overflow {type(e).__name__}"
                    continue
                if gap < RL_GAP_MIN:
                    row["rolls"][roll] = f"robot {gap * 1000:.1f} mm from string {round((aw - who[0]) * 1000) if who[0] else '?'} mm along"
                    continue
                horiz = g - ew
                horiz[2] = 0
                hyp = unit(horiz) if np.linalg.norm(horiz) > 0.01 else unit(-self._rl_h(self.RL_WORK)["dir"] * [1, 1, 0])
                lines = []
                for hd, rise in RL_LINES:
                    ca = math.radians(hd)
                    hz = unit(hyp * math.cos(ca) + np.cross([0, 0, 1.0], hyp) * math.sin(ca))
                    d = hz * math.cos(math.radians(rise)) + np.array([0, 0, math.sin(math.radians(rise))])
                    if float(unit(g - ew) @ d) < RL_FEED_RATIO_MIN:
                        continue
                    ev = self._rl_line_eval(g, s, L, inq[-1], rot, d, snug, fixed, n)
                    ev.update({"heading_deg": hd, "rise_deg": rise})
                    lines.append(ev)
                    if "problem" not in ev:
                        break                                      # lines are in preference order
                ok = [x for x in lines if "problem" not in x]
                row["rolls"][roll] = {"robot_gap_mm": round(gap * 1000, 1),
                                      "lines": len(lines), "ok": [f"{x['heading_deg']}/{x['rise_deg']}" for x in ok],
                                      "line_problems": sorted({x.get("problem", "")[:50] for x in lines if "problem" in x})}
                if ok:
                    x = max(ok, key=lambda e: e["predicted_feed_mm"])
                    hd, rise = x["heading_deg"], x["rise_deg"]
                    ca = math.radians(hd)
                    hz = unit(hyp * math.cos(ca) + np.cross([0, 0, 1.0], hyp) * math.sin(ca))
                    d = hz * math.cos(math.radians(rise)) + np.array([0, 0, math.sin(math.radians(rise))])
                    cand = {"s": s, "a_g": a_g, "g": g, "roll": roll, "rot": rot, "n": n, "dir": d,
                            "approach": segs, "in": inq, "robot_gap_mm": round(gap * 1000, 1),
                            "loop_mm": round(L * 1000, 1), **x}
                    if best is None or cand["predicted_feed_mm"] > best["predicted_feed_mm"]:
                        best = cand
                    break                                          # first accepted roll at this s
            tried.append(row)
        rec = {"t": round(S.data.time, 3), "loop_mm": round(L * 1000, 1), "candidates_checked": tried}
        if best is not None:
            rec["chosen"] = {k: best[k] for k in ("s", "roll", "robot_gap_mm", "travel_mm", "predicted_feed_mm",
                                                  "heading_deg", "rise_deg", "clear_of_fixed_mm", "release_mm", "tip_leg_gap_mm")}
            rec["chosen"]["s"] = round(best["s"] * 1000)
        if log:
            self.notes.setdefault("rl_plans", []).append(rec)
        if best is not None:
            self._rl_last_roll = best["roll"]
        if best is None:
            raise Failure(f"no grasp on the new loop with the robot >= {RL_GAP_MIN * 1000:.0f} mm from all other string "
                          f"and a planner-accepted pull (loop {L * 1000:.0f} mm, {len(tried)} grasp points) - planner")
        best["record"] = rec
        return best

    # ---- physics: one transfer stroke ------------------------------------------------------------------------------
    def _rl_run(self, segs, label):
        S, P = self.S, self.P
        for kind, qs in segs:
            if kind == "joint":
                dur = max(1.0, float(np.max(np.abs(np.array(qs[-1]) - np.array(qs[0])))) / JOINT_SPEED)
                S.run_path(qs, dur, label, settle=0.5)
            else:
                Lc = float(np.linalg.norm(P.arm.fk(qs[-1])[0] - P.arm.fk(qs[0])[0]))
                S.run_path(qs, max(0.3, Lc / APPROACH_SPEED), label, settle=0.2)

    def _rl_settle(self, p, label):
        return self._settle_local(p, label)

    def rl_stroke(self, label, snug=False, takeup=False):
        """One transfer stroke (physics). Returns its record; raises Failure on a real failure."""
        S = self.S
        r = {"label": label, "snug": snug, "takeup": takeup, "before": self.rl_metrics()}
        plan = self.rl_plan(snug=snug)
        r["plan_first"] = plan["record"]["chosen"]
        r["settle"] = self._rl_settle(plan["g"], f"{label}: before the grasp")
        try:
            plan = self.rl_plan(snug=snug, only=(plan["s"], plan["roll"]), log=False)
        except Failure:
            plan = self.rl_plan(snug=snug)
            r["settle_2"] = self._rl_settle(plan["g"], f"{label}: before the grasp (new plan)")
            plan = self.rl_plan(snug=snug, only=(plan["s"], plan["roll"]), log=False)
        r["plan"] = plan["record"]["chosen"]
        S.mark(f"{label}: approach the new loop {r['plan']['s']} mm from {self.RL_WORK} (roll {plan['roll']} deg)")
        self._rl_run(plan["approach"], f"{label}: to the approach point")
        self.rot = plan["rot"]
        S.run_path(plan["in"], max(0.3, RL_APPROACH / APPROACH_SPEED), f"{label}: fingers in beside the string",
                   settle=0.2)
        # the same string point (same arc) measured again; the open fingers follow it (<= 2 planner-checked moves)
        corr = []
        for _ in range(2):
            pts, aA = self._rl_arcs()
            p, _t = self._rl_point(pts, aA, plan["a_g"])
            off = p - S.pad()
            corr.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < 0.0015:
                break
            self._rl_place(lambda s_: abs(s_ - plan["a_g"]) < RL_OWN)
            qs = self.P.line(S.q_cmd, S.pad() + off, self.rot, OPEN, f"{label}: follow the string")
            gp, wh = self._rl_gap(qs, plan["a_g"])
            if gp < RL_GAP_MIN:
                raise Failure(f"{label}: follow the string: the move would bring the robot {gp * 1000:.1f} mm from other "
                              f"string - planner")
            S.run_path(qs, max(0.3, float(np.linalg.norm(off)) / (APPROACH_SPEED / 2)), f"{label}: follow the string",
                       settle=0.2)
        r["string_to_pad_before_close_mm"] = corr
        r["grasp"] = self.grasp(f"{label}: grasp the new loop")
        r["grip_arc_from_W_mm"] = round((self.at_hole_from_A(self.RL_WORK) - self.grip_point_arc()) * 1000, 1)
        r["pull"] = self._rl_pull(label, plan, snug, takeup)
        r["release"] = self._rl_release(label, plan)
        S.wait(RL_WATCH, f"{label}: watch after the release")
        r["after"] = self.rl_metrics()
        r["old_loop_grew_back_after_release_mm"] = round(r["after"]["old_loop_mm"] - r["pull"]["old_loop_at_release_mm"], 1)
        r["transferred_mm"] = round(r["before"]["old_loop_mm"] - r["after"]["old_loop_mm"], 1)
        r["new_loop_gained_mm"] = round(r["after"]["new_loop_mm"] - r["before"]["new_loop_mm"], 1)
        return r

    def _rl_frame_overlap(self):
        """Deepest string-racket penetration now (m) and (piece, geom name)."""
        S = self.S
        m, d = S.model, S.data
        if getattr(self, "_rl_ov_sets", None) is None:
            sg = {m.geom(f"string_g{i}").id: i for i in range(S.n)}
            rac = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "racket"}
            self._rl_ov_sets = (sg, rac)
        sg, rac = self._rl_ov_sets
        deep, at = 0.0, None
        for c in d.contact[:d.ncon]:
            for g1, g2 in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if g1 in sg and g2 in rac and -c.dist > deep:
                    deep, at = -c.dist, f"piece {sg[g1]} / {m.geom(g2).name}"
        return deep, at

    def _rl_pull(self, label, plan, snug, takeup=False):
        S = self.S
        d = plan["dir"]
        travel = plan["travel_mm"] / 1000 if not snug else RL_STROKE_MAX
        inc = RL_INC
        self._closed_skip = self._rl_stroke_skip()
        pad0, arc0, aw0 = S.pad(), self.grip_point_arc(), self.at_hole_from_A(self.RL_WORK)
        en = self._rl_h(self.RL_NEXT)["entry"]
        rows, why_end = [], "planned travel done"
        f = 0.0
        try:
            k = 0
            n_max = int(math.ceil(travel / (RL_TAKEUP_INC[0] if takeup else RL_SNUG_INC))) + 5
            while True:
                done = float((S.pad() - pad0) @ d)
                if done >= travel - RL_DONE_TOL:                   # (T02 try 1: a 0.1 mm tolerance never ended:
                    break                                          #  the hand tracks ~0.12 mm short; 546 moves)
                if k >= n_max:
                    raise Failure(f"{label}: the stroke did not reach its planned travel after {k} increments "
                                  f"({done * 1000:.1f} of {travel * 1000:.1f} mm)")
                m = self.rl_metrics()
                speed = tail_method.TAIL_SPEED
                if takeup:                                         # shorter, slower moves near the target / ceiling
                    sl = m["old_slack_mm"] / 1000
                    inc = float(np.clip((sl - RL_TAKEUP_SLACK) / 4, *RL_TAKEUP_INC))
                    if f > RL_TAKEUP_FINE_N:
                        inc = RL_TAKEUP_INC[0]
                    if sl < RL_TAKEUP_SLOW or f > RL_TAKEUP_FINE_N:
                        speed = tail_method.TAIL_SPEED / 2
                    if m["old_loop_mm"] < RL_TAKEUP_FINE_LOOP * 1000:
                        inc, speed = RL_TAKEUP_INC[0], tail_method.TAIL_SPEED / 4
                elif snug or m["old_loop_mm"] < RL_SNUG_FROM * 1000:
                    inc = RL_SNUG_INC if m["old_loop_mm"] < 120 else RL_INC
                k += 1
                tgt = pad0 + d * min(travel, done + inc)
                self.line(tgt, CLOSED_PLAN, f"{label}: draw string out of {self.RL_WORK} ({k})", speed)
                gd = S.grip_detail()
                f = float(np.linalg.norm(gd["pull"]))
                slip = abs(self.grip_point_arc() - arc0)
                a_grip = self.grip_point_arc()
                leg_n = a_grip - self.at_hole_from_A(self.RL_NEXT)
                chord_n = float(np.linalg.norm(S.pad() - en))
                hand = float((S.pad() - pad0) @ d)
                fed = self.at_hole_from_A(self.RL_WORK) - aw0
                m = self.rl_metrics()
                row = {"k": k, "t": round(S.data.time, 2), "hand_mm": round(hand * 1000, 1), "fed_mm": round(fed * 1000, 1),
                       "pull_N": round(f, 3), "slip_mm": round(slip * 1000, 2),
                       "tip_leg_slack_mm": round((leg_n - chord_n) * 1000, 1), "old_loop_mm": m["old_loop_mm"],
                       "new_loop_mm": m["new_loop_mm"]}
                if takeup:
                    ov = self._rl_frame_overlap()
                    row.update({"old_slack_mm": m["old_slack_mm"], "old_bulge_mm": m["old_bulge_mm"],
                                "inc_mm": round(inc * 1000, 1), "clamp_A_jaws_mm": m["clamp_A"]["string_at_jaws_from_end_A_mm"],
                                "frame_overlap_mm": round(ov[0] * 1000, 3), "overlap_at": ov[1]})
                rows.append(row)
                if f > T4.PULL_STOP_N:
                    raise Failure(f"{label}: safety stop: pull force {f:.2f} N > {T4.PULL_STOP_N} N")
                if slip > T4.GRIP_SLIP_STOP:
                    raise Failure(f"{label}: safety stop: string slipped {slip * 1000:.2f} mm in the fingers")
                if takeup:
                    if ov[0] >= RL_TAKEUP_OVERLAP_STOP:
                        why_end = f"takeup: string-frame overlap {ov[0] * 1000:.3f} mm at {ov[1]} (stop at 40 % of the limit)"
                        break
                    if m["old_loop_mm"] <= RL_TAKEUP_LOOP_MIN * 1000:
                        why_end = f"takeup: old loop {m['old_loop_mm']} mm <= {RL_TAKEUP_LOOP_MIN * 1000:.0f} mm (margin above the T07 jam)"
                        break
                    if len(rows) >= 3 and all(
                            (rows[j - 1]["old_loop_mm"] - rows[j]["old_loop_mm"])
                            < RL_TAKEUP_FEED_FRAC * (rows[j]["hand_mm"] - rows[j - 1]["hand_mm"]) for j in (-1, -2)):
                        why_end = (f"takeup: negligible take-up (old loop {rows[-3]['old_loop_mm']} -> {row['old_loop_mm']} mm "
                                   f"for {row['hand_mm'] - rows[-3]['hand_mm']:.1f} mm of hand travel)")
                        break
                    if m["old_slack_mm"] <= RL_TAKEUP_SLACK * 1000:
                        why_end = f"takeup: target reached (old-loop slack {m['old_slack_mm']} mm)"
                        break
                    if f >= RL_TAKEUP_CEIL_N:
                        why_end = f"takeup: ceiling {f:.2f} N >= {RL_TAKEUP_CEIL_N} N (old-loop slack {m['old_slack_mm']} mm)"
                        break
                    if (len(rows) >= 4 and row["pull_N"] - rows[-4]["pull_N"] >= RL_TAKEUP_STALL_N
                            and rows[-4]["old_loop_mm"] - row["old_loop_mm"] < RL_TAKEUP_STALL_MM):
                        why_end = (f"takeup: force rising without take-up ({rows[-4]['pull_N']:.2f} -> {f:.2f} N, old loop "
                                   f"{rows[-4]['old_loop_mm']} -> {row['old_loop_mm']} mm)")
                        break
                elif (snug or m["old_loop_mm"] < RL_SNUG_FROM * 1000) and f >= RL_SNUG_N:
                    why_end = f"snug: {f:.2f} N >= {RL_SNUG_N} N"
                    break
                if leg_n - chord_n < RL_SLACK_KEEP:
                    why_end = f"tip leg slack {(leg_n - chord_n) * 1000:.1f} mm < {RL_SLACK_KEEP * 1000:.0f} mm (stroke ends)"
                    break
                w = V.feed_failure(hand, fed)
                if w and not snug:
                    raise Failure(f"{label}: safety stop: {w}")
                if snug and len(rows) >= 6 and rows[-6]["old_loop_mm"] - row["old_loop_mm"] < 0.5:
                    why_end = "snug: the old loop stopped getting shorter"
                    break
        finally:
            self._closed_skip = None
        S.wait(0.3, f"{label}: hold")
        m = self.rl_metrics()
        return {"rows": rows, "ended_because": why_end, "hand_mm": rows[-1]["hand_mm"] if rows else 0.0,
                "fed_mm": rows[-1]["fed_mm"] if rows else 0.0, "max_pull_N": max((x["pull_N"] for x in rows), default=0),
                "max_slip_mm": max((x["slip_mm"] for x in rows), default=0), "old_loop_at_release_mm": m["old_loop_mm"]}

    def _rl_release(self, label, plan=None):
        """N5 / M7's validated release: relax, release, planner-checked wide opening, lift 50 mm, normal opening."""
        S, P = self.S, self.P
        unload = self._rl_unload(label, plan)        # first, still holding: the leg to W goes slack
        q = S.q_cmd.copy()
        P.sync(S, [S.pad()])
        widths = RL_RELEASE
        wide = next((w for w in widths if P.collision(q, w) is None), None)
        if wide is None:
            raise Failure(f"{label}: no collision-free wide release opening")
        # 2026-11-23 (T02 tries 11-13): re-check the MEASURED string before letting go. The back-out direction is
        # the approach axis turned about the string by RL_BACK_TILTS; the first whose whole path keeps the robot
        # moving away from / >= RL_GAP_MIN from every string piece outside +-RL_OWN of the grip wins. If none does,
        # the Panda keeps holding (no release that would drag or press the slack leg).
        a_gr = self.grip_point_arc()
        p0, r0 = P.arm.fk(q)[:2]
        xs = unit(r0[:, 0])
        n0 = plan["n"] if plan is not None else np.array([0, 0, 1.0])
        gap0, who0 = self._rl_gap([q], a_gr, wide)
        tried, back = [], None
        for tilt in RL_BACK_TILTS:
            c_, s_ = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
            b = unit(n0 * c_ + np.cross(xs, n0) * s_ + xs * (xs @ n0) * (1 - c_))
            try:
                P.sync(S, [S.pad()])
                qs = P.line(q, S.pad() + b * RL_BACK_LEN, r0, wide, f"{label}: plan the back-out")
            except Failure as e:
                tried.append({"tilt_deg": tilt, "problem": str(e)[:80]})
                continue
            gp, wh = self._rl_path_gap(list(qs)[::max(1, len(qs) // 25)] + [qs[-1]], a_gr, wide)
            tried.append({"tilt_deg": tilt, "gap_mm": round(gp * 1000, 1),
                          "nearest_string_from_grip_mm": None if wh[0] is None else round((a_gr - wh[0]) * 1000),
                          "robot_body": wh[1]})
            if gp >= RL_GAP_MIN:
                back = b
                break
        pre = {"unload": None, "string_gap_at_release_pose_mm": round(gap0 * 1000, 1),
               "nearest": [None if who0[0] is None else round((a_gr - who0[0]) * 1000), who0[1]],
               "back_out_candidates": tried}
        pre.update({"label": label, "t": round(S.data.time, 2)})
        self.notes.setdefault("rl_release_checks", []).append(pre)        # (the same dict: later parts are kept)
        if back is None:
            raise Failure(f"{label}: before the release the measured string gives no back-out keeping the robot "
                          f">= {RL_GAP_MIN * 1000:.0f} mm from it (at the pose {gap0 * 1000:.1f} mm, "
                          f"{who0[1]}); the hand keeps holding")
        S.set_grip_force(tm.RELAX_FORCE, f"{label}: relax the grip slowly", ramp=tm.RELAX_TIME)
        S.wait(0.5, f"{label}: relax the grip slowly")
        self.release(f"{label}: release (clamp A holds the tip in {self.RL_NEXT})")
        S.set_grip_force(self.grip, f"{label}: fingers open", ramp=0.1)
        S.fingers(wide, f"{label}: open the fingers wide", 0.4)
        # T02 try 2 (2026-11-23): lifting straight up and then narrowing the fingers pressed the loop's slack tip leg
        # (1.55 N). Now the open hand backs out along its approach axis (the side it came in from, gap-checked), and
        # the fingers narrow only once the whole robot is >= RL_GAP_MIN from every string piece.
        # T03 try 1 (2026-11-23, release_nearest.py): the released piece lay against the right finger's inner face
        # (string 2 mm from the pad, 3.5 mm opening) and friction carried it the whole 110 mm back-out. Now the open
        # hand is first centred on the released piece (shift along the finger axis y, planner-checked >= RL_GAP_MIN
        # from all other string), and after the first RL_BACK_FIRST of back-out the piece must not have come along.
        pre["unload"] = unload
        centre = pre["centring"] = {"turn": self._rl_align(label, a_gr, wide)}
        centre["side"] = self._rl_side_free(label, a_gr, wide)
        moves, gap = [], None
        steps = [RL_BACK_FIRST, RL_BACK_FIRST, RL_LIFT - 2 * RL_BACK_FIRST, 0.030, 0.030]
        for k, ln in enumerate(steps):
            pts0, aA0 = self._rl_arcs()
            p_rel0, _t = self._rl_point(pts0, aA0, a_gr)
            fc0 = S.finger_string_contacts()
            self.line(S.pad() + back * ln, wide, f"{label}: back the open hand out", APPROACH_SPEED)
            pts1, aA1 = self._rl_arcs()
            p_rel1, _t = self._rl_point(pts1, aA1, a_gr)
            carried = float(np.linalg.norm(p_rel1 - p_rel0))
            fc = S.finger_string_contacts()
            row = {"move_mm": round(ln * 1000), "released_piece_moved_mm": round(carried * 1000, 1),
                   "finger_string_N": round(fc["left"] + fc["right"], 3)}
            moves.append(row)
            pre["back_out_moves"] = moves
            if k < 2 and carried > RL_CARRY_MAX * ln and (fc0["left"] + fc0["right"] > RL_FREE_N
                                                          or fc["left"] + fc["right"] > RL_FREE_N):
                raise Failure(f"{label}: the released string moved {carried * 1000:.1f} mm with the open hand in a "
                              f"{ln * 1000:.0f} mm back-out move (finger contact) - not backing out further "
                              f"(it would be dragged)")
            if k < 2:
                continue
            gap, who = self._rl_gap([S.q_cmd], -10.0, finger=wide)
            moves.append(round(gap * 1000, 1))
            if gap >= RL_GAP_MIN:
                break
        if gap < RL_GAP_MIN:
            raise Failure(f"{label}: the open hand is still {gap * 1000:.1f} mm from string after backing out "
                          f"{RL_LIFT * 1000 + 60:.0f} mm (the fingers stay wide) - planner")
        S.fingers(OPEN, f"{label}: fingers back to the normal opening", 0.3)
        return {"wide_mm": round(wide * 1000, 1), "backed_out_along": np.round(back, 2).tolist(),
                "centring": centre, "robot_to_string_after_each_move_mm": moves, "pre_release": pre}

    def _rl_own_gap(self, a_gr, finger):
        """Robot (real geometry) to the released piece only (string within +-RL_OWN of the former grip)."""
        arcs = self._rl_place(lambda s_: abs(s_ - a_gr) >= RL_OWN)
        return self._rl_gap_placed([self.S.q_cmd], finger, arcs)[0]

    def _rl_align(self, label, a_gr, wide):
        """T03 try 2 (2026-11-23, release_piece.py): after the release the string ran 21 deg across the pads and
        was bent round the outer end of the right pad (1.0-1.5 N); a shift along the finger axis cannot free it.
        Turn the open hand about its own axis (z, through the pad) until the pads lie along the measured string
        (secant over +-2 pieces), and centre it: <= 2 planner-checked moves, each >= RL_GAP_MIN from all other
        string. Returns the record."""
        S, P = self.S, self.P
        rec = []
        for _ in range(2):
            S.wait(0.3, f"{label}: let the released string settle between the open fingers")
            own = self._rl_own_gap(a_gr, wide)
            pts, aA = self._rl_arcs()
            pad = S.pad()
            ig = int(np.argmin(np.linalg.norm(pts - pad, axis=1)))
            R = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
            tg = R.T @ (pts[min(ig + 2, len(pts) - 1)] - pts[max(ig - 2, 0)])
            yaw = math.atan2(tg[1], tg[0])
            if yaw > math.pi / 2:
                yaw -= math.pi
            elif yaw < -math.pi / 2:
                yaw += math.pi
            yaw = float(np.clip(yaw, -math.pi / 4, math.pi / 4))
            off = float((pts[ig] - pad) @ R[:, 1])
            row = {"released_piece_gap_mm": round(own * 1000, 2), "string_angle_to_pads_deg": round(math.degrees(yaw), 1),
                   "offset_along_finger_axis_mm": round(off * 1000, 2)}
            rec.append(row)
            if own >= RL_CENTRE_TOL or (abs(yaw) < math.radians(3) and abs(off) < 0.0003):
                break
            sh = float(np.clip(off, -RL_CENTRE_MAX, RL_CENTRE_MAX))
            q0 = S.q_cmd.copy()
            p0, r0 = P.arm.fk(q0)[:2]
            nst = max(2, int(math.ceil(abs(math.degrees(yaw)))) + 1)
            self._rl_place(lambda s_: abs(s_ - a_gr) < RL_OWN)
            qs, q, bad = [], q0.copy(), None
            for u in np.linspace(0, 1, nst):
                c_, s_ = math.cos(u * yaw), math.sin(u * yaw)
                rz = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1.0]])
                q, pe, ae = P.arm.solve(q, p0 + r0[:, 1] * sh * u, r0 @ rz)
                if not P.arm.good(pe, ae):
                    bad = "IK cannot follow the turn"
                    break
                try:
                    hit = P.collision(q, wide)
                except Exception as e:
                    hit = f"collision check overflow ({type(e).__name__})"
                if hit:
                    bad = str(hit)[:80]
                    break
                qs.append(q)
            if bad is None:
                gp, _w = self._rl_gap(qs, a_gr, wide)
                if gp < RL_GAP_MIN:
                    bad = f"the turn would bring the robot {gp * 1000:.1f} mm from other string"
            if bad is not None:
                row["problem"] = bad
                break
            S.run_path(qs, max(0.6, abs(yaw) / 0.25, abs(sh) / (APPROACH_SPEED / 4)),
                       f"{label}: turn the open hand along the string", settle=0.2)
            self.rot = P.arm.fk(qs[-1])[1]
            row.update({"turned_deg": round(math.degrees(yaw), 1), "shifted_mm": round(sh * 1000, 2)})
        return rec

    def _rl_unload(self, label, plan):
        """Still holding: ease the hand back along the stroke (-dir) in RL_UNLOAD_STEP steps until the string force
        at the grip is < RL_UNLOAD_N (<= RL_UNLOAD_MAX). The leg to W goes slack; string already drawn through W
        stays (hole friction). The stroke's guards apply (4 N, slip)."""
        S = self.S
        if plan is None:
            return None
        d = plan["dir"]
        arc0 = self.grip_point_arc()
        rows, back = [], 0.0
        self._closed_skip = self._rl_stroke_skip()
        try:
            while True:
                f = float(np.linalg.norm(S.grip_detail()["pull"]))
                rows.append({"eased_mm": round(back * 1000, 1), "pull_N": round(f, 3)})
                if f < RL_UNLOAD_N or back >= RL_UNLOAD_MAX - 1e-9:
                    break
                self.line(S.pad() - d * RL_UNLOAD_STEP, CLOSED_PLAN, f"{label}: ease the pull off before letting go",
                          tail_method.TAIL_SPEED)
                back += RL_UNLOAD_STEP
                S.wait(0.2, f"{label}: ease the pull off before letting go")
                slip = abs(self.grip_point_arc() - arc0)
                if slip > T4.GRIP_SLIP_STOP:
                    raise Failure(f"{label}: safety stop: string slipped {slip * 1000:.2f} mm in the fingers")
        finally:
            self._closed_skip = None
        return {"rows": rows, "metrics_after": self.rl_metrics()}

    def _rl_side_free(self, label, a_gr, wide):
        """Move the open hand sideways (finger axis) in RL_SIDE_STEP steps toward the side the released string
        presses on, until no finger touches it: the string goes to where its own bend wants it, the pad leaves it
        without sliding along it. Each step planner-checked >= RL_GAP_MIN from all other string."""
        S, P = self.S, self.P
        m, d = S.model, S.data
        rec, moved = [], 0.0
        while True:
            S.wait(0.3, f"{label}: released string settles")
            fc = S.finger_string_contacts()
            f = fc["left"] + fc["right"]
            row = {"left_N": round(fc["left"], 3), "right_N": round(fc["right"], 3), "moved_mm": round(moved * 1000, 1)}
            rec.append(row)
            if f < RL_FREE_N:
                break
            if moved >= RL_SIDE_MAX - 1e-9:
                row["problem"] = "still touching at the sideways limit"
                break
            R = d.site_xmat[S.arm.site].reshape(3, 3)
            side = "right" if fc["right"] >= fc["left"] else "left"
            fy = float(R[:, 1] @ (d.xpos[m.body(f"{side}_finger").id] - S.pad()))
            y = R[:, 1] * (1.0 if fy >= 0 else -1.0)            # toward the finger the string presses on
            self._rl_place(lambda s_: abs(s_ - a_gr) < RL_OWN)
            try:
                qs = P.line(S.q_cmd, S.pad() + y * RL_SIDE_STEP, self.rot, wide, f"{label}: open hand sideways")
            except Failure as e:
                row["problem"] = str(e)[:80]
                break
            gp, _w = self._rl_gap(qs, a_gr, wide)
            if gp < RL_GAP_MIN:
                row["problem"] = f"a sideways step would bring the robot {gp * 1000:.1f} mm from other string"
                break
            S.run_path(qs, max(0.3, RL_SIDE_STEP / (APPROACH_SPEED / 4)), f"{label}: open hand sideways", settle=0.2)
            moved += RL_SIDE_STEP
        return rec

    def _rl_centre(self, label, a_gr, wide):
        """Shift the open hand along its finger axis so the released piece is midway between the fingers (<= 2
        planner-checked moves of <= RL_CENTRE_MAX). Returns the record."""
        S, P = self.S, self.P
        rec = []
        for _ in range(2):
            S.wait(0.3, f"{label}: let the released string settle between the open fingers")
            own = self._rl_own_gap(a_gr, wide)
            pts, aA = self._rl_arcs()
            p, _t = self._rl_point(pts, aA, a_gr)
            y = S.data.site_xmat[S.arm.site].reshape(3, 3)[:, 1]
            off = float((p - S.pad()) @ y)
            row = {"released_piece_gap_mm": round(own * 1000, 2), "offset_along_finger_axis_mm": round(off * 1000, 2)}
            rec.append(row)
            if own >= RL_CENTRE_TOL or abs(off) < 0.0003:
                break
            sh = float(np.clip(off, -RL_CENTRE_MAX, RL_CENTRE_MAX))
            self._rl_place(lambda s_: abs(s_ - a_gr) < RL_OWN)
            try:
                qs = P.line(S.q_cmd, S.pad() + y * sh, P.arm.fk(S.q_cmd)[1], wide, f"{label}: centre the open hand")
            except Failure as e:
                row["problem"] = str(e)[:80]
                break
            gp, _w = self._rl_gap(qs, a_gr, wide)
            if gp < RL_GAP_MIN:
                row["problem"] = f"the shift would bring the robot {gp * 1000:.1f} mm from other string"
                break
            S.run_path(qs, max(0.3, abs(sh) / (APPROACH_SPEED / 4)), f"{label}: centre the open hand", settle=0.2)
            row["shifted_mm"] = round(sh * 1000, 2)
        return rec
