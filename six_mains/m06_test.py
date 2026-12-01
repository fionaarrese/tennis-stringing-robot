r"""
m06_test.py - main M06 (head -> throat) from the PARTIALLY SEATED M07 (2026-11-23, user-approved investigation).
Physics from checkpoints/nhf_takeup/after_TC.pkl (= after_M07_partially_seated.pkl, read only); everything new goes
to checkpoints/m06/ (tag _m06). Planner study: diagnostics/m06_feasibility/ (RESULTS.md).

Why L1 first: the residual old loop M08-throat -> M07-throat (71.7 mm) stands IN the string plane and comes 3.8 mm
from M06-throat's exit axis, so no grasp of end A outside M06-throat keeps the robot 10 mm from it, and turned entries
into M05-throat come 4-7 mm from it. Turned ~60 deg down out of the plane (planner what-if) both clear.

  L1  lay the residual old loop ~60 deg down out of the string plane: settle, planned approach to the loop's apex
      (robot >= 10 mm from all other string), grasp, turn the grip about the line through the two hole entries in
      3 deg steps (gentle: stop at L1_FORCE_N string force on the grip, the 4 N / slip / overlap guards stay), hold,
      validated release (planner-checked opening, centring, gap-checked back-out), 5 s watch: does it stay?
      The loop is not shortened or tensioned (the grip moves on a circle about the chord, arc length unchanged).

Clamp A keeps end A in M06, clamp B stays on M08; nothing commands the clamps. Physics, Setting A, timestep,
hardware and every safety limit unchanged.

    .venv\Scripts\python.exe six_mains\m06_test.py --plan-only          (planner only, no physics)
    .venv\Scripts\python.exe six_mains\m06_test.py --from L1 --to L1
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if "--plan-only" in sys.argv:                                    # planner only: mj_step disabled in this process
    sys.path.insert(0, str(HERE / "diagnostics" / "m07_feasibility"))
    import m07_feasibility as _F  # noqa: F401

import nhf_test as N  # noqa: E402
import reserve_loop as RL  # noqa: E402
from nhf_test import SL, TT, T, OPEN, CLOSED_PLAN, APPROACH_SPEED, Failure, V, unit  # noqa: E402
from m07_test import T4  # noqa: E402
import m07_test as M  # noqa: E402
import mujoco  # noqa: E402

OUT = SL.CKPT / "m06"
TAG = "_m06"
L1_TILT = -60.0             # deg about the chord M07-throat -> M08-throat (+ = up out of the string plane)
L1_TILTS_ALT = (-50.0, -70.0, -40.0)   # planner fallbacks (stop short / further), same direction
L1_STEP = 3.0               # deg per guarded move
L1_SPEED = 0.003            # m/s of the grip along its circle (gentle)
L1_FORCE_N = 1.0            # N: string force on the grip at which the turn stops ("do not force": the validated 1 N)
L1_HOLD = 1.0
L1_WATCH = 5.0
L1_GRASP_OFFS = (0.0, -0.006, 0.006, -0.012, 0.012)   # m of arc from the apex
L1_TWISTS = (0.0, 0.5, 1.0)  # the hand turns this fraction of the loop's turn (apex tangent ~ the chord: 0 suffices)
L1_TILTS_UP = (60.0, 90.0)   # planner fallback if no downward turn is feasible


def rot_dir(t, yaw, pitch):
    """t turned yaw deg about world z, then pitch deg up about the horizontal normal."""
    a = math.radians(yaw)
    c, s_ = math.cos(a), math.sin(a)
    t1 = np.array([c * t[0] - s_ * t[1], s_ * t[0] + c * t[1], t[2]])
    side = unit(np.cross(t1, [0, 0, 1.0]))
    b = math.radians(pitch)
    return unit(t1 * math.cos(b) + np.cross(side, t1) * math.sin(b))


def rodrigues(ax, th):
    ax = unit(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


# ---- M06 with the residual loop in place (user-approved local exception, 2026-11-24) ---------------------------------
G3_OUT = 0.044              # A14: end A this far out of M06-throat (the throat arm is 48.7 mm out on the axis; the G4
                            # grasp is 35 mm out: natural_loop_study.py best pose, slim pad 5 mm long)
LOOP_EXC = 0.0035           # m: planner clearance robot -> residual M08-M07 loop (approved exception; 10 mm elsewhere)
LOOP_MOVE_STOP = 0.001      # m: abort if the residual loop moves more than this from its reference shape ...
LOOP_GROW_STOP = 0.002      # m: ... or grows more than this
G4_OUTS = (0.035, 0.034, 0.036, 0.033, 0.037)   # grasp this far out of M06-throat (natural_loop_study: best 35 mm)
G4_YAWS = (15.0, 0.0, -15.0)          # pad axis vs the measured tail (deg, in plane)
G4_PITCHES = (0.0, -15.0, 15.0)
G4_DEPTHS = (0.0, 0.003)              # string this far toward the fingertips from the pad centre
G4_PAD_HALF = 0.0025                  # slim fingertip: 5 mm along the string
G4_DRAW = 0.030                       # first draw, still near the residual loop (study: gap rises to 15-26 mm)
G4_TIP_AT_ARM = 0.046                 # tip out of M06-throat beyond this = resting on the throat arm (48.7 mm): G4a try 1
                                      # (2026-11-24) drew at 45 deg up / -20 deg and pushed the tip into the arm: 6.9 N
G4_LINES_TIP_AT_ARM = ((90, 0), (100, 0), (110, 0), (90, 20), (90, -20), (100, 20), (100, -20))  # lift it off first
G4_LINES = ((30, 0), (45, 0), (45, 20), (45, -20), (60, 0), (60, 20), (60, -20), (75, 0), (90, 0))  # (rise, heading) deg from the outward axis
G4_LEAD = 0.012                       # grip behind the tip for G5. Was 15 mm; G4b try 1 (2026-11-24): releasing the
                                      # lifted 60 mm tail next to the throat arm let it spring into the arm (string-
                                      # racket overlap 3.3 mm > 0.625 mm, safety stop). No release there: G4a's 12.4 mm
                                      # grip is kept (g5_push_plan: the 21 -> 7 mm pad strokes start from any lead)
G4B_STEP = 0.008                      # m per slide-back
G4_TAIL = 0.250                       # tail out of M06-throat for the carry and the U loop to M05
G4C_LINES = [(rise, hd) for rise in (30, 45, 15, 60) for hd in (0, -30, 30, -60, 60)]
G4C_PULLS = (0.200, 0.150, 0.100)
G4D_TAIL = 0.400                      # Option 1: a longer U loop (G5b try 1 with 262 mm: the released end sprang out)
G5_YAWS = (-8.0, -10.0, -6.0)         # entry line toward the racket centre (straight pass 12.2 deg; aim band 1.0 / 0.5 mm)
G5_PRE = 0.006                        # tip this far before the entry after the carry
G5_PAD_MIN = 0.007                    # stroke end: pad this far out (2.12 mm release opening collision-free; planner)
G5_PAD_START = 0.021                  # regrasp: pad this far out (start pose of g5_push_plan, lead 15 mm)
G5_TARGET = 0.0387                    # tip past the entry: clamp A at 11 mm (3.5 mm racket, 4.7 mm clamp B; planner)
G5_STROKES = 6
G5_INC = 0.002
G5_FEED_AFTER = 0.006                 # jam check (validated 50 % feed ratio) after this much hand travel in a stroke
G5_WATCH = 1.0                        # s: the released end is watched before the slide back
G5_KEEP_IN = 0.002                    # the released end must stay at least this far in M05-throat ...
G5_SPRING_STOP = 0.003                # ... and spring back at most this (else: tip control lost, stop)
G6_DEPTH = 0.011
G5_RELEASE_AXIAL_N = 0.30             # held end loaded harder than this along the entry line -> it is not released
G5_PROBE_S = 1.0                      # release probe: grip eased to the validated relax force (0.5 N) for this long ...
G5_PROBE_CREEP = 0.0005               # ... the end may creep at most this out of M05-throat, else it is not released
G5_VIAS = (((0.080, 0.200, 0.080), (0.080, 0.100, 0.050), (0.040, 0.050, 0.050)),
           ((0.100, 0.150, 0.030), (0.060, 0.060, 0.030)),
           ((0.060, 0.100, 0.060),))   # carry waypoints rel. M05-throat entry (toward the centre, out, up). G5a tries 1-4:
                                      # direct / one waypoint above: the tail buckled round the FAR side of M05 and its M06
                                      # leg crossed under the fingers; below the plane the hand hits the racket throat.
                                      # Sweeping in from the centre side should bend the tail toward the centre instead
G5_APPROACH_DZ = (0.050,)             # final move into the pre-pose from above (below: hand hits the racket)
G5_VIAS_NOTE = None  # carry waypoint rel. M05-throat
                                      # entry (toward the centre, out, up): G5a try 1 (direct carry) looped the tail round
                                      # the far side of M05 and its M06 leg crossed under the fingers (1.34 N > 1 N)
G5_TAIL_GAP = 0.0010                  # planner gap (~2.5 mm real) robot -> the worked tail beyond +-30 mm of the grip
                                      # before the lowering and every stroke (added safeguard: no contact planned)
LOOP_TOUCH_R = 0.003        # m: a robot-string contact within this of a residual-loop point = contact with the loop


class M06Run(N.NHFRun):
    STEPS = N.NHFRun.STEPS + [
        ("G1", "A12 on M06: grasp end A beyond clamp A's jaws (clamp A closed), then clamp A opens", "g1"),
        ("G2", "A13 on M06: pull the string across M06 (to 4 mm from M06-throat's inner end)", "g2"),
        ("G3", "A14 on M06: push end A out of M06-throat (G3_OUT); release (clamp A closes on M06)", "g3"),
        ("G4a", "grasp end A outside M06-throat (exception: >= 3.5 mm planner gap to the residual loop), clamp A opens, "
                "draw 30 mm away from the loop, clamp A closes (the Panda holds)", "g4a"),
        ("G4b", "walk the grip back along the short held tail to 15 mm behind the tip (P3 slide-back regrasps)", "g4b"),
        ("G4c", "clamp A opens; long draw of the tail out of M06-throat (~250 mm); clamp A closes (the Panda holds)", "g4c"),
        ("G4d", "Option 1 (user, 2026-11-24): the validated G4c draw again, to a ~400 mm tail (longer, looser U loop)", "g4d"),
        ("G5a", "carry end A round to M05-throat, aimed along an entry line 8-10 deg toward the racket centre", "g5a"),
        ("G5b", "guarded angled push strokes into M05-throat with regrasps until the end is 38.7 mm in", "g5b"),
        ("G6", "clamp A moves from M06 to M05 (11 mm inside M05-throat's inner end) and closes; the Panda holds", "g6"),
        ("G7", "the Panda lets go: clamp A holds end A in M05", "g7"),
        ("L1", "lay the residual M08-M07 loop ~60 deg down out of the string plane (not shortened); release; watch", "l1")]
    _l1_no_unload = False

    # ---- old-loop geometry ----------------------------------------------------------------------------------------
    def _old(self):
        pts, aA = self._rl_arcs()
        lo, hi = sorted((self.at_hole_from_A("M08-throat"), self.at_hole_from_A("M07-throat")))
        sel = (aA > lo) & (aA < hi)
        e7, e8 = self._rl_h("M07-throat")["entry"], self._rl_h("M08-throat")["entry"]
        return pts, aA, sel, e7, e8, lo, hi

    def old_loop_pose(self):
        """The old loop's turn out of the string plane: angle of each point about the chord (0 = in the plane, out of
        the frame; - = below); apex angle, mean angle (weighted by distance from the chord), nearest approach to
        M06-throat's exit axis 10 / 20 / 30 mm out."""
        pts, aA, sel, e7, e8, lo, hi = self._old()
        ax = unit(e8 - e7)
        out = -np.asarray(self._rl_h("M07-throat")["dir"])
        out = unit(out - ax * (out @ ax))
        up = np.cross(ax, out)
        r = pts[sel] - e7
        r = r - np.outer(r @ ax, ax)
        rad = np.linalg.norm(r, axis=1)
        ang = np.degrees(np.arctan2(r @ up, r @ out))
        i = int(np.argmax(rad))
        w = rad > 0.008
        h6 = self._rl_h("M06-throat")
        t6 = -np.asarray(h6["dir"])
        old = pts[sel]
        return {"old_loop_mm": round((hi - lo) * 1000, 1), "apex_from_chord_mm": round(float(rad[i]) * 1000, 1),
                "apex_angle_deg": round(float(ang[i]), 1),
                "mean_angle_deg": round(float(np.average(ang[w], weights=rad[w])) if w.any() else 0.0, 1),
                "lowest_below_plane_mm": round(float((old[:, 2] - e7[2]).min()) * 1000, 1),
                "to_M06_throat_axis_mm": {s: round(float(np.linalg.norm(old - (h6["entry"] + t6 * s / 1000), axis=1).min()) * 1000, 1)
                                          for s in (10, 20, 30)}}

    def _l1_waypoints(self, g, rot, e7, ax, tilt, twist=1.0):
        ths = np.radians(np.arange(0.0, tilt - 1e-9 if tilt < 0 else tilt + 1e-9, -L1_STEP if tilt < 0 else L1_STEP))
        ths = list(ths[1:]) + ([math.radians(tilt)] if abs(math.degrees(ths[-1]) - tilt) > 1e-6 else [])
        out = []
        for th in ths:
            Rm = rodrigues(ax, th)
            out.append((math.degrees(th), e7 + Rm @ (g - e7), rodrigues(ax, th * twist) @ rot))
        return out

    def _l1_approach(self, g, rot, n, a_g, q0):
        """Approach + grasp pose for the apex grasp (as rl_plan): returns (gap, who, segments, in-path) or a reason."""
        P = self.P
        okp, gp0 = self._rl_pose_ok(g, rot, a_g, q0)
        if not okp:
            return "grasp pose: no collision-free IK >= 10 mm from other string"
        best = None
        for via in RL.RL_VIA_UP:
            try:
                self._rl_place(lambda s_: abs(s_ - a_g) < RL.RL_OWN)
                app = g + n * RL.RL_APPROACH
                if via is None:
                    sg = P.goto(q0, app, rot, OPEN, "plan: to the approach point")
                else:
                    p0, r0 = P.arm.fk(q0)[:2]
                    l1 = P.line(q0, p0 + [0, 0, via], r0, OPEN, "plan: lift")
                    self._rl_place(lambda s_: abs(s_ - a_g) < RL.RL_OWN)
                    sg2 = P.goto(l1[-1], app + [0, 0, via], rot, OPEN, "plan: high over the approach point")
                    self._rl_place(lambda s_: abs(s_ - a_g) < RL.RL_OWN)
                    l3 = P.line(sg2[-1][1][-1], app, rot, OPEN, "plan: down to the approach point")
                    sg = [("line", l1)] + sg2 + [("line", l3)]
                self._rl_place(lambda s_: abs(s_ - a_g) < RL.RL_OWN)
                iq = P.line(sg[-1][1][-1], g, rot, OPEN, "plan: in beside the loop")
                allq = [q for _, qq in sg for q in qq]
                allq = allq[::max(1, len(allq) // 150)] + [allq[-1]] + list(iq)
                gp, wh = self._rl_path_gap(allq, a_g)
                gp = min(gp, self._rl_gap(list(iq[-10:]), a_g)[0])
                if best is None or gp > best[0]:
                    best = (gp, wh, sg, iq)
                if gp >= RL.RL_GAP_MIN:
                    break
            except Failure:
                continue
        if best is None or best[0] < RL.RL_GAP_MIN:
            return "approach: " + ("no path" if best is None else f"robot {best[0] * 1000:.1f} mm from string")
        return best

    def l1_plan(self, log=True):
        """Planner only: apex grasp (approach + grasp robot >= RL_GAP_MIN from all string outside +-RL_OWN of the grip)
        and the turn (closed fingers; collision-free; robot >= RL_GAP_MIN from all string except the old loop, which
        turns with the hand). Returns the plan or raises Failure."""
        S, P = self.S, self.P
        pts, aA, sel, e7, e8, lo, hi = self._old()
        ax = unit(e8 - e7)
        r = pts[sel] - e7
        r = r - np.outer(r @ ax, ax)
        i_ap = int(np.argmax(np.linalg.norm(r, axis=1)))
        a_ap = float(aA[sel][i_ap])
        q0 = S.q_cmd.copy()
        tried = []
        old_skip = lambda s_: lo - 0.003 <= s_ <= hi + 0.003           # noqa: E731  (turns with the hand)
        approach_cache = {}
        for tilt in (L1_TILT,) + L1_TILTS_ALT + L1_TILTS_UP:
            for off in L1_GRASP_OFFS:
                a_g = a_ap + off
                g, t = self._rl_point(pts, aA, a_g)
                for roll in RL.RL_ROLLS:
                    row0 = {"tilt": tilt, "off_mm": round(off * 1000), "roll": roll}
                    rot, n = self._rl_rot(t, roll)
                    key = (off, roll)
                    if key not in approach_cache:
                        approach_cache[key] = self._l1_approach(g, rot, n, a_g, q0)
                    best = approach_cache[key]
                    if isinstance(best, str):
                        if tilt == L1_TILT:
                            tried.append(dict(row0, why=best))
                        continue
                    for twist in L1_TWISTS:              # fraction of the turn the hand itself turns (0: grip only moves)
                        row = dict(row0, twist=twist)
                        self._rl_place(old_skip)
                        qs, q, bad = [], best[3][-1], None
                        wps = self._l1_waypoints(g, rot, e7, ax, tilt, twist)
                        for th, p, Rm in wps:
                            q2, pe, ae = P.arm.solve(q, p, Rm, iters=300)
                            if not P.arm.good(pe, ae):
                                bad = f"IK fails at {th:.0f} deg"
                                break
                            if np.max(np.abs(q2 - q)) > 0.35:
                                bad = f"IK jumps at {th:.0f} deg"
                                break
                            try:
                                hit = P.collision(q2, CLOSED_PLAN)
                            except Exception as e:
                                hit = f"overflow {type(e).__name__}"
                            if hit:
                                bad = f"{hit} at {th:.0f} deg"
                                break
                            q = q2
                            qs.append(q2)
                        if bad is None:
                            arcs = self._rl_place(old_skip)
                            gt, wt = self._rl_gap_placed(qs, CLOSED_PLAN, arcs)
                            if gt < RL.RL_GAP_MIN:
                                bad = f"turn: robot {gt * 1000:.1f} mm from string (arc {wt[0]}, {wt[1]})"
                        if bad is None:
                            wide = next((w for w in RL.RL_RELEASE if P.collision(qs[-1], w) is None), None)
                            if wide is None:
                                bad = "no collision-free release opening at the end of the turn"
                        if bad is not None:
                            row["why"] = bad
                            tried.append(row)
                            continue
                        n_end = rodrigues(ax, math.radians(tilt * twist)) @ n
                        row.update({"ok": True, "approach_gap_mm": round(best[0] * 1000, 1),
                                    "turn_gap_mm": round(gt * 1000, 1), "release_mm": round(wide * 1000, 1)})
                        tried.append(row)
                        plan = {"g": g, "a_g": a_g, "rot": rot, "n": n, "n_end": n_end, "roll": roll, "tilt": tilt,
                                "twist": twist, "approach": best[2], "in": best[3], "turn": qs,
                                "waypoints": [w[0] for w in wps], "dir": unit(wps[0][1] - g),
                                "record": {"chosen": row}}
                        if log:
                            self.notes.setdefault("l1_plans", []).append({"t": round(S.data.time, 2), "tried": tried})
                        return plan
        if log:
            self.notes.setdefault("l1_plans", []).append({"t": round(S.data.time, 2), "tried": tried})
        raise Failure(f"L1: no planner-accepted grasp + turn of the old loop ({len(tried)} candidates) - planner")

    def _rl_unload(self, label, plan):
        if self._l1_no_unload:
            return None                     # L1: easing back along the turn would undo it; the force is already < 1 N
        return super()._rl_unload(label, plan)

    # ---- residual-loop guard (G steps; approved exception: monitored, 1 mm move / 2 mm growth / no robot contact) --
    _loop_guard = False

    def _old_pts(self):
        o = self._old()
        return o[0][o[2]]

    def _loop_ref(self):
        n = self.notes
        if n.get("m06_loop_ref") is None:
            pts = self._old_pts()
            n["m06_loop_ref"] = {"t": round(self.S.data.time, 3), "len_mm": self.loop_mm(), "pts": pts.tolist()}
        return n["m06_loop_ref"]

    def loop_guard_state(self):
        ref = self._loop_ref()
        win, self.S.arc_window = self.S.arc_window, None
        try:
            pts = self._old_pts()
            ln = self.loop_mm()
        finally:
            self.S.arc_window = win
        rp = np.asarray(ref["pts"])
        segA, ab = rp[:-1], rp[1:] - rp[:-1]
        t = np.clip(np.einsum("ijk,jk->ij", pts[:, None] - segA[None], ab) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
        proj = segA[None] + t[..., None] * ab[None]
        dmin = np.linalg.norm(pts[:, None] - proj, axis=2).min(axis=1)
        return {"moved_max_mm": round(float(dmin.max()) * 1000, 3), "grew_mm": round(ln - ref["len_mm"], 2), "pts": pts}

    def _m07_sample(self, label):
        super()._m07_sample(label)
        if not self._loop_guard:
            return
        g = self.loop_guard_state()
        row = self._rows[-1]
        row["residual_loop_moved_mm"], row["residual_loop_grew_mm"] = g["moved_max_mm"], g["grew_mm"]
        if g["moved_max_mm"] > LOOP_MOVE_STOP * 1000:
            raise Failure(f"{label}: the residual M08-M07 loop moved {g['moved_max_mm']:.2f} mm (limit "
                          f"{LOOP_MOVE_STOP * 1000:.0f} mm) - remeasure and replan")
        if abs(g["grew_mm"]) > LOOP_GROW_STOP * 1000:
            raise Failure(f"{label}: the residual M08-M07 loop changed length {g['grew_mm']:+.2f} mm (limit "
                          f"{LOOP_GROW_STOP * 1000:.0f} mm) - remeasure and replan")
        S, m, d = self.S, self.S.model, self.S.data
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in S.robot) == (b2 in S.robot):
                continue
            other = c.geom2 if b1 in S.robot else c.geom1
            if not m.geom(other).name.startswith("string"):
                continue
            if float(np.linalg.norm(g["pts"] - c.pos, axis=1).min()) < LOOP_TOUCH_R:
                raise Failure(f"{label}: the robot touches the protected residual M08-M07 loop "
                              f"({m.body(b1).name} / {m.body(b2).name})")

    def _loop_summary(self):
        return {k: v for k, v in self.loop_guard_state().items() if k != "pts"}

    # ---- G1-G3: the validated A12 / A13 / A14 on M06 (head -> throat) --------------------------------------------
    def _setup_m07(self, step):
        super()._setup_m07(step)
        if step.startswith("G"):
            self.use("M06-head", "M06-throat")                 # head = M06-head, throat = M06-throat, fwd along M06
            self._loop_guard = True
            self._loop_ref()

    def m06_tip_ahead_mm(self):
        """End A's tip projected on M06-throat's outward axis (the throat arm is 48.7 mm out on it)."""
        h = self._rl_h("M06-throat")
        return round(float((self.S.tip() - np.asarray(h["entry"])) @ -np.asarray(h["dir"])) * 1000, 1)

    def m06_tail_out_mm(self):
        """String length from end A's tip to M06-throat's outer end (G4a try 2: the axis projection does not grow
        when the tail is lifted)."""
        win, self.S.arc_window = self.S.arc_window, None
        try:
            return round(self.at_hole_from_A("M06-throat") * 1000, 1)
        finally:
            self.S.arc_window = win

    def g1(self):
        self._setup_m07("G1")
        S = self.S
        r = self.partial

        def go():
            self._div_refs()
            r["before"] = {"tip_beyond_clamp_A_jaws_mm": round(self.beyond_jaws(), 2), "clamp_A": self.clamp_hold("A"),
                           "division": self._division(), "residual_loop_mm": self.loop_mm(),
                           "head_loop_mm": self.loop_head_mm()}
            if not S.closed["A"] or not r["before"]["clamp_A"]["squeeze_N"]:
                raise Failure("G1: clamp A does not hold end A in M06 at the start")
            self.notes["nhf_tip_ref"] = None                    # the Panda takes over the end (s12 opens clamp A)
            r.update(self.s12())
            r["after"] = {"clamp_A_open": not S.closed["A"], "fingers_N": S.finger_string_contacts(),
                          "end_ahead_of_fingers_mm": round(self.grip_point_arc() * 1000, 1),
                          "residual_loop": self._loop_summary()}
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def g2(self):
        self._setup_m07("G2")

        def go():
            self._div_refs()
            hl0 = self.loop_head_mm()
            r = self.pull_across_main()                          # A13 (s13)
            r["head_loop_before_after_mm"] = [hl0, self.loop_head_mm()]
            r["drawn_through_M06_head_mm"] = round(hl0 - self.loop_head_mm(), 1)
            r["tip_to_M06_throat_entry_mm"] = round(float((self.S.tip() - self.throat["entry"]) @ self.fwd) * 1000, 1)
            r["residual_loop"] = self._loop_summary()
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def g3(self):
        self._setup_m07("G3")
        S, P = self.S, self.P

        def go():
            self._div_refs()
            import six_run
            old = six_run.END_OUT_TARGET
            six_run.END_OUT_TARGET = G3_OUT
            try:
                r = self.insert_second()                           # A14 (s14), target G3_OUT out of M06-throat
            finally:
                six_run.END_OUT_TARGET = old
            r["target_out_of_M06_throat_mm"] = G3_OUT * 1000
            q = S.data.qpos[S.arm.qadr].copy()
            P.sync(S, [S.pad()])
            opts = {f"{w * 1000:.2f}_mm": (P.collision(q, w) or "ok") for w in (OPEN, 0.0035, 0.0056)}
            r["release_planner"] = opts
            if opts[f"{OPEN * 1000:.2f}_mm"] != "ok":
                raise Failure(f"G3: the validated narrow release opening collides at the push end ({opts})")
            self.release("G3: release (clamp A closes on M06 first)")
            self.line(S.pad() + [0, 0, 0.03], OPEN, "G3: lift", APPROACH_SPEED)
            S.wait(1.0, "G3: end left alone")
            r["after_release"] = {"clamp_A": self.clamp_hold("A"), "tip_out_of_M06_throat_mm": self.m06_tail_out_mm(),
                                  "head_loop_mm": self.loop_head_mm(), "residual_loop": self._loop_summary()}
            if not r["after_release"]["clamp_A"]["squeeze_N"]:
                raise Failure("G3: clamp A does not hold M06 after the release")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    # ---- G4: grasp the end outside M06-throat (approved local exception) and draw the tail out -------------------
    def _g4_gaps(self, qs, finger, skip):
        """(min gap to the residual loop, min gap to all other string, per-q list) along qs, robot real geometry,
        planner capsules on the measured string except where skip(arc from A)."""
        S, P = self.S, self.P
        o = self._old()
        lo, hi = o[5], o[6]
        arcs = self._rl_place(skip)
        m, cd = P.model, P.cdata
        caps = [int(c) for c in P.caps[:P.strings_on]]
        is_old = [lo - 0.003 <= a <= hi + 0.003 for a in arcs]
        if not hasattr(self, "_rl_rob"):
            self._rl_rob = [g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot
                            and (m.geom_contype[g] | m.geom_conaffinity[g])]
        ft, per = np.zeros(6), []
        for q in qs:
            cd.qpos[:] = P.template
            cd.qpos[P.arm.qadr] = q
            cd.qpos[P.arm.fadr] = finger
            mujoco.mj_kinematics(m, cd)
            best = [0.05, 0.05]
            for a in self._rl_rob:
                for j, b in enumerate(caps):
                    k = 0 if is_old[j] else 1
                    if np.linalg.norm(cd.geom_xpos[a] - cd.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > best[k]:
                        continue
                    best[k] = min(best[k], mujoco.mj_geomDistance(m, cd, a, b, best[k], ft))
            per.append(tuple(best))
        return min(p[0] for p in per), min(p[1] for p in per), per

    @staticmethod
    def _path_rule(vals, thr):
        """RL path rule: until the gap first reaches thr the robot must move away (never 0.5 mm below the best so far);
        from then on it stays >= thr. Returns (ok, the gap judged)."""
        best, reached = vals[0], vals[0] >= thr
        worst = vals[0]
        for v in vals[1:]:
            if not reached:
                if v < best - 0.0005:
                    return False, v
                best = max(best, v)
                reached = v >= thr
                worst = v
            else:
                worst = min(worst, v)
        return reached and worst >= thr, worst

    def _solid_free(self, q, finger):
        P = self.P
        P.model.geom_pos[P.caps] = [0, 0, -5.0]
        P.strings_on = 0
        try:
            return P.collision(q, finger) is None
        except mujoco.FatalError:
            return False

    def g4_plan(self, log=True):
        S, P = self.S, self.P
        h = self._rl_h("M06-throat")
        E, t6 = np.asarray(h["entry"]), -np.asarray(h["dir"])
        pts, aA = self._rl_arcs()
        a6t = self.at_hole_from_A("M06-throat")
        q0 = S.q_cmd.copy()
        tip_out = self.m06_tip_ahead_mm() / 1000
        seeds = [q0] + list(P.arm.seeds)[:6]
        tried, feas = [], []
        for out in G4_OUTS:
            if tip_out - out < G4_PAD_HALF + 0.001:
                tried.append({"out_mm": out * 1000, "why": f"tip only {tip_out * 1000:.1f} mm out"})
                continue
            sel = aA < a6t
            i = int(np.argmin(np.abs((pts[sel] - E) @ t6 - out)))
            a_g = float(aA[sel][i])
            g, t = self._rl_point(pts, aA, a_g)
            if t @ t6 < 0:
                t = -t
            skip = (lambda a_g_: (lambda s_: s_ < a6t + 0.002 or abs(s_ - a_g_) < RL.RL_OWN))(a_g)
            for yaw in G4_YAWS:
                for pitch in G4_PITCHES:
                    tt = rot_dir(t, yaw, pitch)
                    for roll in RL.RL_ROLLS:
                        rot, n = self._rl_rot(tt, roll)
                        for dep in G4_DEPTHS:
                            gp = g + n * dep
                            row = {"out_mm": round(out * 1000), "yaw": yaw, "pitch": pitch, "roll": roll, "depth_mm": dep * 1000}
                            q = None
                            for sd in seeds:
                                qq, pe, ae = P.arm.solve(sd, gp, rot, iters=300)
                                if P.arm.good(pe, ae):
                                    q = qq
                                    break
                            if q is None or not self._solid_free(q, OPEN):
                                continue
                            go, gx, _ = self._g4_gaps([q], OPEN, skip)
                            if go < LOOP_EXC or gx < V.PATH_MARGIN:
                                continue
                            feas.append((go, row, q, rot, n, gp, a_g, skip))
            if feas:
                break
        feas.sort(key=lambda x: -x[0])
        for go, row, q, rot, n, gp, a_g, skip in feas[:12]:
            try:
                self._rl_place(skip)
                app = gp + n * RL.RL_APPROACH
                sg = P.goto(q0, app, rot, OPEN, "G4 plan: to the approach point")
                self._rl_place(skip)
                iq = P.line(sg[-1][1][-1], gp, rot, OPEN, "G4 plan: in beside the end")
            except Failure as e:
                tried.append(dict(row, why=f"approach: {str(e)[:100]}"))
                continue
            allq = [qq for _, s_ in sg for qq in s_]
            allq = allq[::max(1, len(allq) // 120)] + [allq[-1]] + list(iq)
            o_min, x_min, per = self._g4_gaps(allq, OPEN, skip)
            ok_x, x_j = self._path_rule([p[1] for p in per], V.PATH_MARGIN)
            # the old-loop gap must hold over the whole path (strict), except where the robot starts closer and moves away
            ok_o, o_j = self._path_rule([p[0] for p in per], LOOP_EXC)
            if not (ok_x and ok_o):
                tried.append(dict(row, why=f"approach path: residual loop {o_j * 1000:.1f} mm, other string {x_j * 1000:.1f} mm"))
                continue
            gc, xc, _ = self._g4_gaps([q], CLOSED_PLAN, skip)
            # the first draw: directions that pull the end out of M06-throat away from the residual loop
            draw = None
            lines = G4_LINES_TIP_AT_ARM if tip_out > G4_TIP_AT_ARM else G4_LINES
            for rise, hd in lines:
                d = rot_dir(t6, hd, rise)
                qq, qs_d, bad = iq[-1], [], None
                for k in range(1, int(round(G4_DRAW / 0.005)) + 1):
                    q2, pe, ae = P.arm.solve(qq, gp + d * 0.005 * k, rot, iters=200)
                    if not P.arm.good(pe, ae) or np.max(np.abs(q2 - qq)) > 0.3 or not self._solid_free(q2, CLOSED_PLAN):
                        bad = f"IK / solids at {5 * k} mm"
                        break
                    qs_d.append(q2)
                    qq = q2
                if bad is None:
                    od, xd, perd = self._g4_gaps(qs_d, CLOSED_PLAN, skip)
                    if od < LOOP_EXC or xd < V.PATH_MARGIN:
                        bad = f"gaps residual loop {od * 1000:.1f} / other {xd * 1000:.1f} mm"
                if bad is not None:
                    tried.append(dict(row, draw={"rise": rise, "heading": hd, "why": bad}))
                    continue
                feed = float(np.linalg.norm(gp + d * G4_DRAW - E) - np.linalg.norm(gp - E))
                draw = {"rise": rise, "heading": hd, "dir": d, "path": qs_d, "feed_est_mm": round(feed * 1000, 1),
                        "min_residual_loop_mm": round(od * 1000, 1), "min_other_mm": round(xd * 1000, 1)}
                break
            if draw is None:
                continue
            rec = dict(row, ok=True, grasp_gap_residual_loop_mm=round(go * 1000, 1),
                       approach_min_residual_loop_mm=round(o_min * 1000, 1), approach_other_judged_mm=round(x_j * 1000, 1),
                       closed_gap_residual_loop_mm=round(gc * 1000, 1),
                       draw={k: v for k, v in draw.items() if k not in ("dir", "path")})
            tried.append(rec)
            if log:
                self.notes.setdefault("g4_plans", []).append({"t": round(S.data.time, 2), "tried": tried[-40:]})
            return {"g": gp, "a_g": a_g, "rot": rot, "n": n, "approach": sg, "in": iq, "skip": skip, "draw": draw,
                    "record": rec}
        if log:
            self.notes.setdefault("g4_plans", []).append({"t": round(S.data.time, 2), "tried": tried[-40:]})
        raise Failure(f"G4: no grasp outside M06-throat meets the exception ({LOOP_EXC * 1000:.1f} mm to the residual "
                      f"loop, {V.PATH_MARGIN * 1000:.0f} mm to other string) - planner; {len(feas)} poses passed the "
                      f"static check; last: {tried[-3:]}")

    def g4a(self):
        self._setup_n("G4a")
        S, P = self.S, self.P
        r = self.partial

        def go():
            self._div_refs()
            if self._holding():
                raise Failure("G4a: the hand holds string at the start")
            if not S.closed["A"] or not self.clamp_hold("A")["squeeze_N"]:
                raise Failure("G4a: clamp A does not hold M06")
            r["before"] = {"tip_out_of_M06_throat_mm": self.m06_tail_out_mm(), "tip_ahead_on_axis_mm": self.m06_tip_ahead_mm(),
                           "residual_loop": self._loop_summary(),
                           "head_loop_mm": self.loop_head_mm()}
            plan = self.g4_plan()
            r["plan"] = plan["record"]
            r["settle"] = self._settle_local(plan["g"], "G4a: before the grasp")
            plan = self.g4_plan(log=False)
            r["plan_after_settle"] = plan["record"]
            S.mark(f"G4a: approach end A outside M06-throat ({plan['record']['out_mm']} mm out, roll {plan['record']['roll']})")
            self._rl_run(plan["approach"], "G4a: to the approach point")
            self.rot = plan["rot"]
            S.run_path(plan["in"], max(0.3, RL.RL_APPROACH / APPROACH_SPEED), "G4a: fingers in beside the end", settle=0.2)
            corr = []
            for _ in range(2):
                pts, aA = self._rl_arcs()
                p, _t = self._rl_point(pts, aA, plan["a_g"])
                off = p - S.pad()
                corr.append(round(float(np.linalg.norm(off)) * 1000, 2))
                if np.linalg.norm(off) < 0.0010:
                    break
                qs = P.line(S.q_cmd, S.pad() + off, self.rot, OPEN, "G4a: follow the string")
                o_, x_, _ = self._g4_gaps(qs, OPEN, plan["skip"])
                if o_ < LOOP_EXC or x_ < V.PATH_MARGIN:
                    raise Failure(f"G4a: following the string would bring the robot {o_ * 1000:.1f} mm from the residual "
                                  f"loop / {x_ * 1000:.1f} mm from other string - planner")
                S.run_path(qs, max(0.3, float(np.linalg.norm(off)) / (APPROACH_SPEED / 2)), "G4a: follow the string", settle=0.2)
            r["string_to_pad_before_close_mm"] = corr
            r["grasp"] = self.grasp("G4a: grasp end A outside M06-throat")
            r["grip_behind_tip_mm"] = round(self.grip_point_arc() * 1000, 1)
            arc0, tail0 = self.grip_point_arc(), self.m06_tail_out_mm()
            S.clamp(False, "G4a: clamp A opens on M06 (the Panda holds end A)")
            S.closed["A"] = False
            S.wait(0.3, "G4a: clamp A open")
            d, rows = plan["draw"]["dir"], []
            pad0 = S.pad()
            n_inc = int(round(G4_DRAW / 0.005))
            for k in range(1, n_inc + 1):
                S.run_path([S.q_cmd, plan["draw"]["path"][k - 1]], max(0.3, 0.005 / M.tail_method.TAIL_SPEED),
                           f"G4a: draw end A out of M06-throat ({k}/{n_inc})", settle=0.1)
                f = float(S.grip_detail()["pull"] @ d)
                slip = abs(self.grip_point_arc() - arc0)
                row = {"k": k, "t": round(S.data.time, 2), "hand_mm": round(float((S.pad() - pad0) @ d) * 1000, 1),
                       "tail_out_mm": self.m06_tail_out_mm(), "pull_N": round(f, 3), "slip_mm": round(slip * 1000, 2)}
                rows.append(row)
                if f > T4.PULL_STOP_N:
                    raise Failure(f"G4a: safety stop: pull force {f:.2f} N > {T4.PULL_STOP_N} N")
                if slip > T4.GRIP_SLIP_STOP:
                    raise Failure(f"G4a: safety stop: string slipped {slip * 1000:.2f} mm in the fingers")
            fed = (self.m06_tail_out_mm() - tail0) / 1000
            exp = plan["draw"]["feed_est_mm"] / 1000
            if fed < V.FEED_MIN_RATIO * exp:
                raise Failure(f"G4a: the tail came out {fed * 1000:.1f} mm for an expected {exp * 1000:.1f} mm "
                              f"(< {V.FEED_MIN_RATIO:.0%}): jammed")
            r["draw"] = {"rows": rows, "tail_before_after_mm": [tail0, self.m06_tail_out_mm()], "expected_feed_mm": exp * 1000,
                         "max_pull_N": max(x["pull_N"] for x in rows), "max_slip_mm": max(x["slip_mm"] for x in rows)}
            S.closed["A"] = True                                      # (as N4: closing, not an open clamp)
            S.clamp(True, "G4a: clamp A closes on M06 (the Panda still holds)")
            S.wait(0.5, "G4a: clamp A closed")
            r["after"] = {"clamp_A": self.clamp_hold("A"), "grip_behind_tip_mm": round(self.grip_point_arc() * 1000, 1),
                          "tail_out_of_M06_throat_mm": self.m06_tail_out_mm(), "residual_loop": self._loop_summary(),
                          "head_loop_mm": self.loop_head_mm()}
            if not r["after"]["clamp_A"]["squeeze_N"]:
                raise Failure("G4a: clamp A closed on M06 but does not squeeze")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    # ---- G4b: walk the grip back along the short held tail to G4_LEAD behind the tip (P3's slide-back regrasp) ----
    def _tail_skip(self, extra=0.002):
        a6t = self.at_hole_from_A("M06-throat")
        return lambda s_: s_ < a6t + extra                      # end A's tail outside M06-throat: the worked string

    def g4b(self):
        self._setup_n("G4b")
        S, P = self.S, self.P
        r = self.partial

        def go():
            self._div_refs()
            if not self._holding() or not S.closed["A"]:
                raise Failure("G4b: needs the Panda holding end A and clamp A closed on M06")
            rows = []
            while self.grip_point_arc() < G4_LEAD - 0.001:
                lead0 = self.grip_point_arc()
                S.arc_window = 0.20
                try:
                    u = unit(S.point_at_distance_from_tip(max(lead0 - 0.005, 0.0)) - S.point_at_distance_from_tip(lead0 + 0.005))
                finally:
                    S.arc_window = None
                self.fwd = u                                       # along the string, toward the tip
                step = min(G4_LEAD + 0.001 - lead0, G4B_STEP)
                q = S.q_cmd.copy()
                target = S.pad() - u * step
                skip = self._tail_skip()
                choice = None
                for w in N.NHFRun.SLIDE_OPEN:
                    if not self._solid_free(q, w):
                        continue
                    try:
                        qs = P.line(q, target, self.rot, w, "G4b plan: slide back (open)")
                    except Failure:
                        continue
                    if not all(self._solid_free(x, w) for x in qs[::3] + [qs[-1]]):
                        continue
                    o_, x_, _ = self._g4_gaps([q] + list(qs), w, skip)
                    if o_ >= LOOP_EXC and x_ >= V.PATH_MARGIN:
                        choice = (w, qs, o_, x_)
                        break
                if choice is None:
                    raise Failure("G4b: no slide-back opening keeps the exception / 10 mm gaps - planner")
                w, qs, o_, x_ = choice
                self.release("G4b: release (clamp A holds M06)")
                S.fingers(w, "G4b: open for the slide", 0.3)
                S.run_path(qs, max(0.3, step / APPROACH_SPEED), "G4b: slide back along the tail (open)", settle=0.2)
                off = self.centre_open_fingers_on_string("G4b")
                S.fingers(OPEN, "G4b: normal opening around the string", 0.3)
                g = self.grasp("G4b: regrasp")
                rows.append({"t": round(S.data.time, 2), "lead_before_mm": round(lead0 * 1000, 1),
                             "lead_after_mm": round(self.grip_point_arc() * 1000, 1), "slide_open_mm": round(w * 1000, 2),
                             "planned_gap_residual_loop_mm": round(o_ * 1000, 1), "planned_gap_other_mm": round(x_ * 1000, 1),
                             "string_off_pad_centre_mm": off, "grip_N": g["finger_force_N"]})
                print(f"    G4b regrasp {json.dumps(rows[-1], default=float)}", flush=True)
                if len(rows) >= 4:
                    raise Failure("G4b: the grip does not advance along the string")
            r.update({"regrips": rows, "grip_behind_tip_mm": round(self.grip_point_arc() * 1000, 1),
                      "tail_out_of_M06_throat_mm": self.m06_tail_out_mm(), "clamp_A": self.clamp_hold("A"),
                      "residual_loop": self._loop_summary()})
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    # ---- G4c: the long draw (P4): clamp A opens, the tail is drawn out to ~G4_TAIL, clamp A closes ---------------
    def _tail_gap(self, qs, finger):
        """Planner gap robot -> the worked tail (end A's string outside M06-throat) beyond +-RL_OWN of the grip."""
        S = self.S
        win, S.arc_window = S.arc_window, None
        try:
            a_g = S.arc_from_A(S.pad())[0]
            a6t = self.at_hole_from_A("M06-throat")
        finally:
            S.arc_window = win
        o_, x_, _ = self._g4_gaps(qs, finger, lambda s_: not (a_g + RL.RL_OWN < s_ < a6t + 0.002))
        return min(o_, x_)

    def _line_plan(self, q0, p0, d, L, rot, finger, skip, step=0.005, tail=False):
        P = self.P
        qq, qs = q0, []
        for k in range(1, int(math.ceil(L / step)) + 1):
            q2, pe, ae = P.arm.solve(qq, p0 + d * min(L, step * k), rot, iters=200)
            if not P.arm.good(pe, ae) or np.max(np.abs(q2 - qq)) > 0.3:
                return None, f"IK at {step * k * 1000:.0f} mm"
            if not self._solid_free(q2, finger):
                return None, f"solids at {step * k * 1000:.0f} mm"
            qs.append(q2)
            qq = q2
        o_, x_, per = self._g4_gaps(qs[::2] + [qs[-1]], finger, skip)
        if o_ < LOOP_EXC:
            return None, f"residual loop {o_ * 1000:.1f} mm"
        ok, xj = self._path_rule([p[1] for p in per], V.PATH_MARGIN)
        if not ok:
            return None, f"other string {xj * 1000:.1f} mm"
        info = {"min_residual_loop_mm": round(o_ * 1000, 1), "other_judged_mm": round(xj * 1000, 1)}
        if tail:
            tg = self._tail_gap(qs[::2] + [qs[-1]], finger)
            info["worked_tail_mm"] = round(tg * 1000, 1)
            if tg < G5_TAIL_GAP:
                return None, f"worked tail {tg * 1000:.1f} mm (planner) - would touch it"
        return qs, info

    def g4c(self):
        return self._g4_draw("G4c", G4_TAIL)

    def g4d(self):
        return self._g4_draw("G4d", G4D_TAIL)

    def tail_shape(self):
        """The worked tail (end A's string outside M06-throat): length, tightest bend radius and mean curvature
        (beyond 30 mm of the grip, where the fingers do not set it), and the U loop's load on the grip (string force
        on the fingers, and its component along the entry line u)."""
        S = self.S
        win, S.arc_window = S.arc_window, None
        try:
            pts, aA = self._rl_arcs()
            a6t = self.at_hole_from_A("M06-throat")
            a_g = S.arc_from_A(S.pad())[0] if self._holding() else 0.0
        finally:
            S.arc_window = win
        sel = (aA > a_g + RL.RL_OWN) & (aA < a6t - 0.005)
        tp = pts[sel]
        out = {"tail_mm": round(a6t * 1000, 1)}
        if len(tp) >= 5:
            d1 = np.diff(tp, axis=0)
            ln = np.linalg.norm(d1, axis=1)
            t_ = d1 / ln[:, None]
            ang = np.arccos(np.clip(np.einsum("ij,ij->i", t_[:-1], t_[1:]), -1, 1))
            k = ang / ((ln[:-1] + ln[1:]) / 2)
            ks = np.convolve(k, np.ones(3) / 3, mode="same")
            out.update({"min_bend_radius_mm": round(float(1 / max(ks.max(), 1e-9)) * 1000, 1),
                        "mean_curvature_1_per_m": round(float(k.mean()), 2),
                        "bending_energy_index": round(float((k ** 2 * ((ln[:-1] + ln[1:]) / 2)).sum()), 3)})
        if self._holding() and self.notes.get("g5_line"):
            u = np.asarray(self.notes["g5_line"]["u"])
            f = np.asarray(S.grip_detail()["pull"])
            out["axial_load_on_grip_N"] = round(float(f @ u), 3)
            out["load_on_grip_N"] = round(float(np.linalg.norm(f)), 3)
        return out

    def _g4_draw(self, step, tail_target):
        self._setup_n(step)
        S, P = self.S, self.P
        r = self.partial

        def go():
            self._div_refs()
            if not self._holding():
                raise Failure("G4c: the Panda does not hold end A")
            t6 = -np.asarray(self._rl_h("M06-throat")["dir"])
            pulls, tried = [], []
            S.clamp(False, "G4c: clamp A opens on M06 (the Panda holds end A)")
            S.closed["A"] = False
            S.wait(0.3, "G4c: clamp A open")
            try:
                while self.m06_tail_out_mm() < tail_target * 1000 - 5 and len(pulls) < 3:
                    need = tail_target - self.m06_tail_out_mm() / 1000
                    q0, pad0 = S.q_cmd.copy(), S.pad()
                    plan = None
                    for rise, hd in G4C_LINES:
                        d = rot_dir(t6, hd, rise)
                        for L in [x for x in G4C_PULLS if x <= need + 0.02] or [min(G4C_PULLS)]:
                            qs, info = self._line_plan(q0, pad0, d, L, self.rot, CLOSED_PLAN, self._tail_skip(0.020))
                            if qs is None:
                                tried.append({"rise": rise, "heading": hd, "L_mm": round(L * 1000), "why": info})
                                continue
                            plan = (rise, hd, d, L, qs, info)
                            break
                        if plan:
                            break
                    if plan is None:
                        if pulls:
                            break
                        raise Failure(f"G4c: no planner-accepted draw ({tried[-4:]})")
                    rise, hd, d, L, qs, info = plan
                    arc0, tail0, rows = self.grip_point_arc(), self.m06_tail_out_mm(), []
                    for k in range(0, len(qs), 3):
                        seg = qs[max(0, k - 2):k + 1] if k else qs[:1]
                        S.run_path([S.q_cmd] + seg, max(0.3, 0.005 * len(seg) / M.tail_method.TAIL_SPEED),
                                   f"G4c: draw end A out (rise {rise}, heading {hd})", settle=0.05)
                        f = float(S.grip_detail()["pull"] @ d)
                        slip = abs(self.grip_point_arc() - arc0)
                        hand = float((S.pad() - pad0) @ d)
                        row = {"t": round(S.data.time, 2), "hand_mm": round(hand * 1000, 1), "tail_out_mm": self.m06_tail_out_mm(),
                               "pull_N": round(f, 3), "slip_mm": round(slip * 1000, 2)}
                        rows.append(row)
                        why = None
                        if f > T4.PULL_STOP_N:
                            why = f"pull force {f:.2f} N > {T4.PULL_STOP_N} N"
                        elif slip > T4.GRIP_SLIP_STOP:
                            why = f"string slipped {slip * 1000:.2f} mm in the fingers"
                        elif hand > 0.03:
                            why = V.feed_failure(hand, (row["tail_out_mm"] - tail0) / 1000)
                        if why:
                            raise Failure(f"G4c: safety stop: {why}")
                    pulls.append({"rise": rise, "heading": hd, "L_mm": round(L * 1000), "planner": info,
                                  "tail_before_after_mm": [tail0, self.m06_tail_out_mm()], "rows": rows[::2] + rows[-1:],
                                  "max_pull_N": max(x["pull_N"] for x in rows), "max_slip_mm": max(x["slip_mm"] for x in rows)})
                    print(f"    G4c pull {json.dumps({k: v for k, v in pulls[-1].items() if k != 'rows'}, default=float)}", flush=True)
            finally:
                S.closed["A"] = True                                  # (as N4: closing, not an open clamp)
                S.clamp(True, "G4c: clamp A closes on M06 (the Panda still holds)")
                S.wait(0.5, "G4c: clamp A closed")
            r["tail_shape"] = self.tail_shape()
            r.update({"pulls": pulls, "tried": tried[-10:], "tail_out_of_M06_throat_mm": self.m06_tail_out_mm(),
                      "grip_behind_tip_mm": round(self.grip_point_arc() * 1000, 1), "clamp_A": self.clamp_hold("A"),
                      "head_loop_mm": self.loop_head_mm(), "residual_loop": self._loop_summary()})
            if not r["clamp_A"]["squeeze_N"]:
                raise Failure("G4c: clamp A closed on M06 but does not squeeze")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    # ---- G5: carry to M05-throat and the angled, guarded push strokes (g5_push_plan.py) ----------------------------
    def m05_depth(self):
        h = self._rl_h("M05-throat")
        return float((self.S.tip() - np.asarray(h["entry"])) @ np.asarray(h["dir"]))

    def _g5_line(self, yaw):
        h = self._rl_h("M05-throat")
        u = rot_dir(-np.asarray(h["dir"]), yaw, 0.0)            # from the hole out along the held string
        rot, _n = self._rl_rot(-u, 0)
        return np.asarray(h["entry"]), u, rot

    def g5a(self):
        self._setup_n("G5a")
        S, P = self.S, self.P
        r = self.partial

        def go():
            self._div_refs()
            if not self._holding() or not S.closed["A"]:
                raise Failure("G5a: needs the Panda holding end A and clamp A closed on M06")
            lead = self.grip_point_arc()
            q0 = S.q_cmd.copy()
            skip = self._tail_skip(0.020)
            tried, plan = [], None
            for yaw, via, adz in [(y_, v_, z_) for v_ in G5_VIAS for z_ in G5_APPROACH_DZ for y_ in G5_YAWS]:
                E, u, rot = self._g5_line(yaw)
                pre = E + u * (lead + G5_PRE)
                try:
                    self._closed_skip = lambda _a: skip
                    self._rl_place(skip)
                    sg = []
                    qs_from = q0
                    for wp in (via or ()):
                        W = E + np.array([wp[0], 0.0, wp[2]]) - np.asarray(self._rl_h("M05-throat")["dir"]) * wp[1]
                        sg = sg + P.goto(qs_from, W, rot, CLOSED_PLAN, "G5a plan: carry via the centre side")
                        qs_from = sg[-1][1][-1]
                        self._rl_place(skip)
                    sg = sg + P.goto(qs_from, pre + np.array([0, 0, adz]), rot, CLOSED_PLAN, "G5a plan: carry (hand turns)")
                    self._rl_place(skip)
                    dn = P.line(sg[-1][1][-1], pre, rot, CLOSED_PLAN, "G5a plan: lower in front of M05-throat")
                except (Failure, mujoco.FatalError) as e:              # (planner stack overflow = route rejected)
                    tried.append({"yaw": yaw, "via": via, "why": str(e)[:120]})
                    continue
                finally:
                    self._closed_skip = None
                allq = [q for _, s_ in sg for q in s_]
                allq = allq[::max(1, len(allq) // 120)] + [allq[-1]] + list(dn)
                o_, x_, per = self._g4_gaps(allq, CLOSED_PLAN, skip)
                ok_x, xj = self._path_rule([p[1] for p in per], V.PATH_MARGIN)
                ok_o, oj = self._path_rule([p[0] for p in per], LOOP_EXC)
                if not (ok_x and ok_o):
                    tried.append({"yaw": yaw, "via": via, "why": f"carry path: residual loop {oj * 1000:.1f} mm, other {xj * 1000:.1f} mm"})
                    continue
                plan = {"yaw": yaw, "via": via, "adz": adz, "u": u, "rot": rot, "pre": pre, "segs": sg, "down": dn,
                        "rec": {"yaw": yaw, "via_mm": None if via is None else [[round(x * 1000) for x in w_] for w_ in via],
                                "final_move_from_dz_mm": round(adz * 1000),
                                "lead_mm": round(lead * 1000, 1), "min_residual_loop_mm": round(o_ * 1000, 1),
                                "other_judged_mm": round(xj * 1000, 1)}}
                break
            r["tried"] = tried
            if plan is None:
                raise Failure(f"G5a: no planner-accepted carry to M05-throat ({tried})")
            r["plan"] = plan["rec"]
            S.mark(f"G5a: carry end A to M05-throat ({plan['yaw']:+.0f} deg toward the centre)")
            self._rl_run(plan["segs"], "G5a: carry the end round to M05-throat")
            self.rot = plan["rot"]
            S.wait(1.0, "G5a: next to M05-throat, the tail settles")
            dn = P.line(S.q_cmd, plan["pre"], self.rot, CLOSED_PLAN, "G5a: lower in front of M05-throat (re-planned)")
            tg = self._tail_gap(dn, CLOSED_PLAN)
            r["lowering_worked_tail_gap_mm"] = round(tg * 1000, 1)
            if tg < G5_TAIL_GAP:
                raise Failure(f"G5a: lowering would touch the worked tail (planner gap {tg * 1000:.1f} mm, needs "
                              f"{G5_TAIL_GAP * 1000:.1f} mm) - planner; the Panda holds above M05-throat")
            S.run_path(dn, max(0.3, 0.05 / APPROACH_SPEED), "G5a: lower the end in front of M05-throat", settle=0.3)
            S.wait(0.5, "G5a: hold in front of M05-throat")
            E, u = np.asarray(self._rl_h("M05-throat")["entry"]), plan["u"]
            corr = []
            for _ in range(3):
                off = S.tip() - E
                off = off - u * (off @ u)
                corr.append(round(float(np.linalg.norm(off)) * 1000, 2))
                if np.linalg.norm(off) < 0.0002:
                    break
                qs = P.line(S.q_cmd, S.pad() - off, self.rot, CLOSED_PLAN, "G5a: aim the end on the entry line")
                o_, x_, _ = self._g4_gaps(qs, CLOSED_PLAN, skip)
                if o_ < LOOP_EXC or x_ < V.PATH_MARGIN:
                    raise Failure(f"G5a: aiming would bring the robot {o_ * 1000:.1f} / {x_ * 1000:.1f} mm from string - planner")
                S.run_path(qs, max(0.3, float(np.linalg.norm(off)) / (APPROACH_SPEED / 2)), "G5a: aim the end", settle=0.3)
            self.notes["g5_line"] = {"yaw": plan["yaw"], "u": u.tolist(), "rot": np.asarray(plan["rot"]).tolist()}
            r["tail_shape_held"] = self.tail_shape()
            print(f"    G5a tail shape {json.dumps(r['tail_shape_held'])}", flush=True)
            r.update({"aim_offsets_mm": corr, "tip_before_entry_mm": round(-self.m05_depth() * 1000, 1),
                      "grip_behind_tip_mm": round(self.grip_point_arc() * 1000, 1), "residual_loop": self._loop_summary(),
                      "tail_out_of_M06_throat_mm": self.m06_tail_out_mm()})
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def g5b(self):
        self._setup_n("G5b")
        S, P = self.S, self.P
        r = self.partial

        def go():
            import six_run
            self._div_refs()
            if not self._holding():
                raise Failure("G5b: the Panda does not hold end A")
            gl = self.notes.get("g5_line")
            if gl is None:
                raise Failure("G5b: no G5a entry line")
            E = np.asarray(self._rl_h("M05-throat")["entry"])
            u, rot = np.asarray(gl["u"]), np.asarray(gl["rot"])
            self.rot = rot
            skip = self._tail_skip(0.020)
            strokes = []
            for k in range(1, G5_STROKES + 1):
                d0, pad_d0 = self.m05_depth(), float((S.pad() - E) @ u)
                pad_end = max(G5_PAD_MIN, pad_d0 - (G5_TARGET + 0.001 - d0))
                qs, info = self._line_plan(S.q_cmd, S.pad(), -u, pad_d0 - pad_end, rot, CLOSED_PLAN, skip, step=G5_INC,
                                           tail=True)
                if qs is None:
                    raise Failure(f"G5b stroke {k}: push not planner-accepted ({info})")
                arc0, rows = self.grip_point_arc(), []
                S.mark(f"G5b: push stroke {k} into M05-throat ({gl['yaw']:+.0f} deg)")
                for j, q in enumerate(qs, 1):
                    S.run_path([S.q_cmd, q], max(0.2, G5_INC / M.m1.PUSH_SPEED), f"G5b: push {k} into M05-throat", settle=0.05)
                    hand = float((pad_d0 - (S.pad() - E) @ u))
                    dep = self.m05_depth()
                    slip = abs(self.grip_point_arc() - arc0)
                    f = float(np.linalg.norm(S.grip_detail()["pull"]))
                    row = {"j": j, "t": round(S.data.time, 2), "hand_mm": round(hand * 1000, 1), "tip_depth_mm": round(dep * 1000, 1),
                           "force_N": round(f, 3), "slip_mm": round(slip * 1000, 2),
                           "overlap_mm": round(max(0.0, -S.max_pen["value"]) * 1000, 3)}
                    rows.append(row)
                    why = None
                    if f > T4.PULL_STOP_N:
                        why = f"push force {f:.2f} N > {T4.PULL_STOP_N} N"
                    elif slip > T4.GRIP_SLIP_STOP:
                        why = f"string slipped {slip * 1000:.2f} mm in the fingers"
                    elif hand > G5_FEED_AFTER and dep - d0 < V.FEED_MIN_RATIO * hand:
                        why = (f"the end advanced {(dep - d0) * 1000:.1f} mm for {hand * 1000:.1f} mm of hand travel "
                               f"(< {V.FEED_MIN_RATIO:.0%}): jamming or buckling")
                    if why:
                        raise Failure(f"G5b stroke {k}: safety stop: {why} (jamming / buckling check)")
                    if dep >= G5_TARGET:
                        break
                st = {"k": k, "planner": info, "depth_before_after_mm": [round(d0 * 1000, 1), round(self.m05_depth() * 1000, 1)],
                      "pad_out_before_after_mm": [round(pad_d0 * 1000, 1), round(float((S.pad() - E) @ u) * 1000, 1)],
                      "max_force_N": max(x["force_N"] for x in rows), "max_slip_mm": max(x["slip_mm"] for x in rows),
                      "rows": rows[::3] + rows[-1:]}
                strokes.append(st)
                print(f"    G5b stroke {json.dumps({kk: v for kk, v in st.items() if kk != 'rows'}, default=float)}", flush=True)
                if self.m05_depth() >= G5_TARGET:
                    break
                # regrasp: release (clamp A holds M06), watch the end, slide back open along the string, regrasp
                q = S.q_cmd.copy()
                if not self._solid_free(q, OPEN):
                    raise Failure(f"G5b stroke {k}: the normal release opening is not collision-free at the stroke end")
                st["before_release"] = self.tail_shape()
                axial = st["before_release"].get("axial_load_on_grip_N", 0.0)
                print(f"    G5b before release {k}: {json.dumps(st['before_release'])}", flush=True)
                if abs(axial) > G5_RELEASE_AXIAL_N:
                    raise Failure(f"G5b stroke {k}: the U loop loads the held end {axial:+.3f} N along the entry line "
                                  f"(> {G5_RELEASE_AXIAL_N} N): releasing would lose it - not released, the Panda holds")
                d_p0, a_p0 = self.m05_depth(), self.grip_point_arc()
                S.set_grip_force(N.tm.RELAX_FORCE, f"G5b: release probe {k} (grip eased)", ramp=N.tm.RELAX_TIME)
                S.wait(G5_PROBE_S, f"G5b: release probe {k}: does the end creep out?")
                creep = d_p0 - self.m05_depth()
                st["release_probe"] = {"grip_eased_to_N": N.tm.RELAX_FORCE, "end_crept_out_mm": round(creep * 1000, 2),
                                       "slip_in_fingers_mm": round(abs(self.grip_point_arc() - a_p0) * 1000, 2),
                                       "axial_load_eased_N": self.tail_shape().get("axial_load_on_grip_N")}
                print(f"    G5b release probe {k}: {json.dumps(st['release_probe'])}", flush=True)
                if creep > G5_PROBE_CREEP:
                    S.set_grip_force(self.grip, f"G5b: grip back to full (probe {k} failed)", ramp=0.3)
                    S.wait(0.5, "G5b: the Panda holds the end again")
                    raise Failure(f"G5b stroke {k}: with the grip eased the end crept {creep * 1000:.2f} mm out of "
                                  f"M05-throat: releasing would lose it - not released, the Panda holds")
                dep_rel = self.m05_depth()
                self.release(f"G5b: release after stroke {k} (clamp A holds M06)")
                S.set_grip_force(self.grip, f"G5b: grip force back to normal for the regrasp {k}", ramp=0.1)
                S.wait(G5_WATCH, f"G5b: end left in M05-throat after stroke {k}")
                dep_w = self.m05_depth()
                st["after_release"] = {"depth_mm": round(dep_w * 1000, 1), "sprang_back_mm": round((dep_rel - dep_w) * 1000, 2)}
                print(f"    G5b after release {k}: {json.dumps(st['after_release'])}", flush=True)
                if dep_w < G5_KEEP_IN or dep_rel - dep_w > G5_SPRING_STOP:
                    raise Failure(f"G5b stroke {k}: the released end sprang back {(dep_rel - dep_w) * 1000:.1f} mm "
                                  f"(now {dep_w * 1000:.1f} mm in M05-throat): tip control lost")
                s_, _ = S.arc_from_tip(S.pad())
                S.arc_window = 0.15
                try:
                    lead_now = self.grip_point_arc()
                    p_back = S.point_at_distance_from_tip(lead_now + (G5_PAD_START - float((S.pad() - E) @ u)))
                finally:
                    S.arc_window = None
                qs2, info2 = self._line_plan(S.q_cmd, S.pad(), unit(p_back - S.pad()), float(np.linalg.norm(p_back - S.pad())),
                                             rot, OPEN, skip, step=G5_INC, tail=True)
                if qs2 is None:
                    raise Failure(f"G5b stroke {k}: slide back not planner-accepted ({info2})")
                S.run_path(qs2, max(0.3, float(np.linalg.norm(p_back - S.pad())) / APPROACH_SPEED), "G5b: slide back (open)",
                           settle=0.2)
                self.fwd = -u
                off = self.centre_open_fingers_on_string(f"G5b {k}")
                g = self.grasp(f"G5b: regrasp {k}")
                st["regrasp"] = {"grip_N": g["finger_force_N"], "string_off_pad_centre_mm": off,
                                 "lead_mm": round(self.grip_point_arc() * 1000, 1), "depth_mm": round(self.m05_depth() * 1000, 1)}
            r.update({"strokes": strokes, "tip_depth_mm": round(self.m05_depth() * 1000, 1), "target_mm": G5_TARGET * 1000,
                      "residual_loop": self._loop_summary(), "max_bend_deg": S.max_bend_deg()})
            if self.m05_depth() < G5_TARGET:
                raise Failure(f"G5b: end only {self.m05_depth() * 1000:.1f} mm into M05-throat after {G5_STROKES} strokes")
            if not self._holding():
                raise Failure("G5b: the Panda must still hold end A at the end of the pushes")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    # ---- G6 / G7: clamp A moves to M05 (11 mm inside M05-throat's inner end) and takes the end; the Panda lets go --
    def g6(self):
        self._setup_n("G6")
        S = self.S
        r = self.partial

        def go():
            self._div_refs()
            self.use("M05-throat", "M05-head")
            if not self._holding():
                raise Failure("G6: the Panda must hold end A while clamp A moves")
            r["before"] = {"clamp_A": self.clamp_hold("A"), "clamp_joints": self._clamp_joints(),
                           "tip_depth_in_M05_throat_mm": round(self.m05_depth() * 1000, 1)}
            self._clamp_moving = True
            try:
                S.active = "A"
                if S.closed["A"] or S.clamp_closed:
                    S.clamp(False, "G6: clamp A opens on M06 (the Panda holds end A)")
                S.closed["A"] = False
                spot = N.scene_fc._clamp_spot("M05-throat", G6_DEPTH)
                r["move"] = self.move_clamp("A", spot, "M05-throat", center_on_string=True)
                S.wait(0.3, "G6: clamp A open around M05")
                S.closed["A"] = True
                S.clamp(True, "G6: clamp A closes on M05 (the Panda still holds)")
                S.wait(0.5, "G6: clamp A closed on M05")
            finally:
                self._clamp_moving = False
            ref = self._div_refs()
            ref["clamp_joints"] = self._clamp_joints()
            ref["clamp_joints_rereferenced_after_G6"] = round(S.data.time, 3)
            h = self.clamp_hold("A")
            r["clamp_A_on_M05"] = h
            r["end_beyond_clamp_A_jaws_mm"] = round(float((S.tip() - S.jaw_center()) @ self.fwd - N.JAW[1]) * 1000, 2)
            if not h["squeeze_N"]:
                raise Failure("G6: clamp A closed on M05 but does not squeeze the string")
            if r["end_beyond_clamp_A_jaws_mm"] < 9.0:
                raise Failure(f"G6: end A only {r['end_beyond_clamp_A_jaws_mm']} mm beyond clamp A's jaws (>= 9 mm)")
            self._set_tip_ref()
            r["residual_loop"] = self._loop_summary()
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def g7(self):
        self._setup_n("G7")
        S, P = self.S, self.P
        r = self.partial

        def go():
            self._div_refs()
            self.use("M05-throat", "M05-head")
            q = S.data.qpos[S.arm.qadr].copy()
            opts = {f"{w * 1000:.1f}": ("ok" if self._solid_free(q, w) else "collides")
                    for w in (N.fc_run.WIDE_OPEN, 0.0045, 0.0035, OPEN)}
            w = next((float(k) / 1000 for k, v in opts.items() if v == "ok"), None)
            r["release_planner"] = opts
            if w is None:
                raise Failure(f"G7: no collision-free release opening ({opts})")
            S.set_grip_force(N.tm.RELAX_FORCE, "G7: relax the grip slowly", ramp=N.tm.RELAX_TIME)
            S.wait(0.5, "G7: relax the grip slowly")
            self.release("G7: release (clamp A holds end A in M05)")
            S.set_grip_force(self.grip, "G7: fingers open", ramp=0.1)
            S.fingers(w, "G7: open the fingers", 0.4)
            q = S.q_cmd.copy()
            back = None
            for dvec in (np.array([0, 0, 1.0]), -np.asarray(self.notes["g5_line"]["rot"])[:, 2]):
                qs, info = self._line_plan(q, S.pad(), unit(dvec), 0.04, self.rot, w, self._tail_skip(0.0))
                if qs is not None:
                    back = qs
                    break
            if back is None:
                raise Failure(f"G7: no planner-accepted retreat after the release ({info})")
            S.run_path(back, max(0.3, 0.04 / APPROACH_SPEED), "G7: retreat", settle=0.2)
            S.fingers(OPEN, "G7: fingers back to the normal opening", 0.3)
            S.wait(2.0, "G7: end A left in clamp A")
            r["release_mm"] = round(w * 1000, 1)
            r["after"] = {"clamp_A": self.clamp_hold("A"), "head_loop_mm": self.loop_head_mm(),
                          "new_loop_M06_throat_to_M05_throat_mm": round((self.at_hole_from_A("M06-throat")
                                                                         - self.at_hole_from_A("M05-throat")) * 1000, 1),
                          "residual_loop": self._loop_summary(),
                          "end_A_moved_in_clamp_A_mm": round(self.clamp_hold("A")["string_at_jaws_from_end_A_mm"]
                                                             - self.notes["nhf_tip_ref"], 3)}
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def l1(self):
        self._setup_n("L1")
        S, P = self.S, self.P
        r = self.partial

        def go():
            self._div_refs()
            self.use(N.NEXT, "M06-throat")
            if self._holding():
                raise Failure("L1: the hand holds string at the start")
            if not S.closed["A"]:
                raise Failure("L1: clamp A does not hold end A in M06")
            r["before"] = {"metrics": self.rl_metrics(), "old_loop_pose": self.old_loop_pose()}
            plan = self.l1_plan()
            r["plan"] = plan["record"]["chosen"]
            r["settle"] = self._settle_local(plan["g"], "L1: before the grasp")
            try:
                plan = self.l1_plan(log=False)
            except Failure:
                raise
            r["plan_after_settle"] = plan["record"]["chosen"]
            S.mark(f"L1: approach the residual old loop's apex (roll {plan['roll']} deg)")
            self._rl_run(plan["approach"], "L1: to the approach point")
            self.rot = plan["rot"]
            S.run_path(plan["in"], max(0.3, RL.RL_APPROACH / APPROACH_SPEED), "L1: fingers in beside the loop", settle=0.2)
            corr = []
            for _ in range(2):
                pts, aA = self._rl_arcs()
                p, _t = self._rl_point(pts, aA, plan["a_g"])
                off = p - S.pad()
                corr.append(round(float(np.linalg.norm(off)) * 1000, 2))
                if np.linalg.norm(off) < 0.0015:
                    break
                self._rl_place(lambda s_: abs(s_ - plan["a_g"]) < RL.RL_OWN)
                qs = P.line(S.q_cmd, S.pad() + off, self.rot, OPEN, "L1: follow the string")
                gp, _w = self._rl_gap(qs, plan["a_g"])
                if gp < RL.RL_GAP_MIN:
                    raise Failure(f"L1: follow the string would bring the robot {gp * 1000:.1f} mm from other string - planner")
                S.run_path(qs, max(0.3, float(np.linalg.norm(off)) / (APPROACH_SPEED / 2)), "L1: follow the string", settle=0.2)
            r["string_to_pad_before_close_mm"] = corr
            r["grasp"] = self.grasp("L1: grasp the old loop at its apex")
            arc0 = self.grip_point_arc()
            # the turn, re-planned from the real grip pose (same waypoints about the chord)
            pts, aA, sel, e7, e8, lo, hi = self._old()
            ax = unit(e8 - e7)
            g0, R0 = P.arm.fk(S.q_cmd)[:2]
            wps = self._l1_waypoints(g0, R0, e7, ax, plan["tilt"], plan["twist"])
            S.mark(f"L1: turn the old loop {plan['tilt']:.0f} deg about its chord")
            rows, why, q = [], "turn done", S.q_cmd.copy()
            self._rl_place(lambda s_: lo - 0.003 <= s_ <= hi + 0.003)
            for th, p, Rm in wps:
                q2, pe, ae = P.arm.solve(q, p, Rm, iters=300)
                if not P.arm.good(pe, ae) or P.collision(q2, CLOSED_PLAN):
                    why = f"planner: no collision-free IK at {th:.0f} deg (stopped there)"
                    break
                seg = float(np.linalg.norm(p - S.pad()))
                S.run_path([q, q2], max(0.3, seg / L1_SPEED), f"L1: turn the loop ({th:.0f} deg)", settle=0.2)
                q = q2
                f = float(np.linalg.norm(S.grip_detail()["pull"]))
                slip = abs(self.grip_point_arc() - arc0)
                ov, ov_at = self._rl_frame_overlap()
                pose = self.old_loop_pose()
                row = {"deg": round(th, 1), "t": round(S.data.time, 2), "force_N": round(f, 3), "slip_mm": round(slip * 1000, 2),
                       "frame_overlap_mm": round(ov * 1000, 3), "overlap_at": ov_at, "apex_angle_deg": pose["apex_angle_deg"],
                       "old_loop_mm": pose["old_loop_mm"], "clamp_A_jaws_mm": self.clamp_hold("A")["string_at_jaws_from_end_A_mm"]}
                rows.append(row)
                print(f"    L1 turn {json.dumps(row, default=float)}", flush=True)
                if slip > T4.GRIP_SLIP_STOP:
                    raise Failure(f"L1: safety stop: string slipped {slip * 1000:.2f} mm in the fingers")
                if ov >= RL.RL_TAKEUP_OVERLAP_STOP:
                    why = f"frame overlap {ov * 1000:.3f} mm >= {RL.RL_TAKEUP_OVERLAP_STOP * 1000:.2f} mm (stopped there)"
                    break
                if f >= L1_FORCE_N:
                    why = f"string force on the grip {f:.2f} N >= {L1_FORCE_N} N: not forced further"
                    break
            r["turn"] = {"rows": rows, "ended_because": why, "planned_deg": plan["tilt"]}
            S.wait(L1_HOLD, "L1: hold the turned loop")
            r["held"] = self.old_loop_pose()
            # validated release (no easing back along the turn); back-out along the turned approach axis
            self._l1_no_unload = True
            try:
                r["release"] = self._rl_release("L1", {"n": rodrigues(ax, math.radians((rows[-1]["deg"] if rows else 0) * plan["twist"])) @ plan["n"],
                                                       "dir": plan["dir"]})
            finally:
                self._l1_no_unload = False
            watch = []
            for k in range(int(L1_WATCH)):
                S.wait(1.0, f"L1 watch {k + 1}/{int(L1_WATCH)}: does the loop stay out of the plane?")
                watch.append(self.old_loop_pose())
            r["watch"] = watch
            r["after"] = {"metrics": self.rl_metrics(), "old_loop_pose": watch[-1]}
            r["sprang_back_deg"] = round(watch[-1]["apex_angle_deg"] - (rows[-1]["apex_angle_deg"] if rows else 0), 1)
            print(f"    L1 after release, each s: {json.dumps([w['apex_angle_deg'] for w in watch])} deg; "
                  f"to M06 axis {json.dumps(watch[-1]['to_M06_throat_axis_mm'])}", flush=True)
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="L1")
    ap.add_argument("--to", dest="stop", default="L1")
    ap.add_argument("--load-dir", default=str(SL.CKPT / "nhf_takeup"))
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--save-dir", default=str(OUT))
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--plan-state", default=None, help="checkpoint file name in --load-dir for --plan-only")
    ap.add_argument("--plan-g4", action="store_true", help="with --plan-only: the G4 grasp plan")
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    if a.plan_only:
        sys.path.insert(0, str(HERE / "diagnostics" / "next_hole_first"))
        from loop_access import load
        run = M06Run(a.load_dir, HERE / "diagnostics" / "m06_feasibility" / "sandbox_never_written", "_dry")
        load(run, Path(a.load_dir) / (a.plan_state or "after_TC.pkl"))
        run.S.active = "A"
        if a.plan_g4:
            run.use("M06-head", "M06-throat")
            print("tip out of M06-throat", run.m06_tail_out_mm(), "mm; residual loop", run.loop_mm(), flush=True)
            try:
                p = run.g4_plan()
                print("G4 PLAN OK", json.dumps(p["record"], default=float))
            except Failure as e:
                print("G4 PLAN FAILED", e)
            (HERE / "diagnostics" / "m06_feasibility" / "g4_plan_live.json").write_text(
                json.dumps(run.notes.get("g4_plans"), indent=1, default=float))
            print(f"wall {time.time() - t0:.0f} s")
            sys.exit(0)
        print(json.dumps(run.old_loop_pose()), flush=True)
        try:
            p = run.l1_plan()
            print("PLAN OK", json.dumps(p["record"]["chosen"], default=float), "waypoints", p["waypoints"][-1])
        except Failure as e:
            print("PLAN FAILED", e)
        tried = run.notes["l1_plans"][-1]["tried"]
        from collections import Counter
        print(Counter(x.get("why", "ok")[:60] for x in tried).most_common(12))
        (HERE / "diagnostics" / "m06_feasibility" / "l1_plan.json").write_text(json.dumps(tried, indent=1, default=float))
        print(f"wall {time.time() - t0:.0f} s")
        sys.exit(0)
    Path(a.save_dir).mkdir(exist_ok=True)
    run = M06Run(a.load_dir, Path(a.save_dir), a.tag)
    print(json.dumps(run.run(a.start, a.stop, TT.TM.START), indent=1, default=float)[:8000])
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
