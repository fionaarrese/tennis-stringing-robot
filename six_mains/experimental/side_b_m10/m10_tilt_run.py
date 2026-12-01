r"""m10_tilt_run.py - EXPERIMENTAL. M10-throat insertion on a TILTED entry line (user task 2026-11-26: "Solve M10
insertion - 12 deg entry first, no new hardware"), from side_b_manual/after_T10B_branch1 (copied, read only):
the Panda holds end B 75 mm behind its tip, clamp B holds the division on M08 (30 mm), clamp A waits OPEN at
M10-throat (11 mm inside the inner end).

Planner basis (m10_entry_plan.py, ../side_b_manual/m10_entry_plan_focus.json):
  * M10-throat channel 4.0 x 4.0 mm, 12.26 mm long: a 1.25 mm string passes straight up to 12.64 deg per channel
    axis; the validated aim rule (band >= 0.5 mm) allows 10.4 deg per axis.
  * a straight 75 mm string on the hole axis cuts the throat arm (racket_col_throat_0258/0260, -0.3 mm); tilted
    DOWN >= 8 deg it clears every racket geom along the whole insertion (>= 0.45 mm at 8 deg); sideways > 2.5 deg it
    runs into clamp A's open jaws.
  * the entry line goes through the channel's MID-DEPTH centre (aiming at the entry centre wastes half the band).
  * the Panda reaches the line from 50 mm above the start pose, pushes to the end (tip 15 mm past clamp A's jaws,
    pad ~33 mm outside the entry: ONE stroke, the fingers never let go before clamp A closes), wide-release + lift.

Steps (all limits unchanged; the side-B monitor of side_b_mains.SideBM10 runs throughout):
  T10M  carry end B to the start pose (tip 6 mm before the entry on the tilted line), 50 mm above first, lower,
        aim the tip on the line (<= 3 corrections, stop at 0.2 mm).
  T10N  guarded push along the line in 2 mm increments (2 mm/s for the first 10 mm, then 4 mm/s); every increment:
        push force <= 4 N, slip in the fingers <= the validated stop, string-frame overlap <= 0.625 mm, feed ratio
        >= 50 % after 6 mm (jamming / buckling); stops at the tip target.
  T10E  (b11) clamp A closes on end B BEFORE the fingers open (release closes the clamp first), wide release, lift,
        watch; clamp A must squeeze end B.
Saves ONLY to checkpoints/side_b_m10/ (tag _m10t*).
    .venv\Scripts\python.exe six_mains\experimental\side_b_m10\m10_tilt_run.py --from T10M --to T10E [--tv 8 --th 0 --roll 0]
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
sys.path.insert(0, str(SIX / "experimental" / "side_b_manual"))
import side_b_mains as X  # noqa: E402
from side_b_mains import SB, SL, TT, T, Failure  # noqa: E402
from tf7000 import JAW  # noqa: E402

OUT = SL.CKPT / "side_b_m10"
SRC = SL.CKPT / "side_b_manual"
LOAD = OUT / "from_T10B_branch1"
TAG = "_m10t"
PRE = 0.006                  # tip this far before the entry (as b9 / G5a)
INC = 0.002                  # push increment
V_SLOW, V_PUSH, SLOW_FIRST = 0.002, 0.004, 0.010
FEED_AFTER = 0.006
PAST_JAWS = 0.015            # four_mains B_INSIDE_PAST_CLAMP
AIM_TOL = 0.0003             # b9's aim tolerance
AIM_DIR_TOL = 1.5            # deg
AIM_STOP, AIM_DIR_STOP = 0.0003, 3.0   # half of the 9 deg vertical band is 0.40 mm: b9 tolerance 0.3 mm
AIM_TRIES = 4
CLOSED_PLAN, OPEN = TT.CLOSED_PLAN, TT.OPEN


def _slerp(Ra, Rb, t):
    Rr = Ra.T @ Rb
    ang = np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return Ra.copy()
    ax = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
    if np.linalg.norm(ax) < 1e-9:
        w, v = np.linalg.eigh((Rr + Rr.T) / 2)
        ax = v[:, np.argmax(w)]
    ax /= np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    a = ang * t
    return Ra @ (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K)


class M10Tilt(X.SideBM10):
    STEPS = [s for s in X.SideBM10.STEPS if s[0] != "T10C" and s[0] != "T10D" and s[0] != "T10E"] + [
        ("T10M", "M10: carry end B to the tilted entry line of M10-throat (from above), aim", "t10m"),
        ("T10Q", "M10: aim end B on the entry line: tip position AND tip direction (hand tilted about the grip)", "t10q"),
        ("T10N", "M10: guarded push along the tilted line, tip 15 mm past clamp A's jaws (one stroke)", "t10n"),
        ("T10E", "M10: clamp A closes on end B before the fingers open; wide release, lift (b11)", "t10e"),
        ("T10L", "M10: lift the M09-M10 throat loop above the throat supports (T10G try 1: the shrinking loop "
                 "was dragged over tf7000_lip_throat_L, 0.639 mm)", "t10l"),
        ("T10U", "M10: unwrap the M09-M10 throat loop from the left throat arm (carry it inward over the arm)", "t10u"),
        ("T10F", "M10: regrasp inside, beyond clamp A; clamp A opens (B12)", "t10f"),
        ("T10G", "M10: pull across M10 toward M10-head (B13, 5 mm/s; clamp A closes at every regrip)", "t10g"),
        ("T10H", "M10: push end B out of M10-head (A14); clamp A closes, the Panda lets go", "t10h"),
        ("T10S", "M10: reserve take-up - draw M10 toward its head, slack out through M10-head (B15, 1 N stop); "
                 "clamp A closes on M10", "t10s")]
    END_OUT = 0.065
    TV, TH, ROLL = 9.0, -2.5, 15.0
    BACK, A_DY, A_Z = 0.025, 0.0, 1.095   # carry_plan3.json (first accepted route)
    DZ = 0.120                # carry_plan.py: the only planner-accepted carry (9 / -2.5 / roll 15) comes via 120 mm above

    # ---- physics-step overlap stop (2026-11-26) ---------------------------------------------------------------
    # T10G tries 1-2 and T10U try 7 logged string-frame overlaps of 0.639 / 0.626 / 0.705 mm without stopping: the
    # 0.625 mm limit was enforced only inside push loops and after a step (six_run.check_step_overlap), and those
    # steps failed first on something else. This hook checks after EVERY physics step and stops at once.
    OVERLAP_LIMIT = 0.000625

    def _watched(self, fn, clamp_B_free):
        S = self.S

        def fn2():
            inner = S.step

            def step(label):
                inner(label)
                if S.max_pen["value"] < -self.OVERLAP_LIMIT:
                    w = S.max_pen
                    raise Failure(f"physics-step stop: string-frame overlap {-w['value'] * 1000:.3f} mm > "
                                  f"{self.OVERLAP_LIMIT * 1000:.3f} mm at t = {S.data.time:.4f} s during '{w.get('where')}'")
                mp = getattr(S, "max_pen_machine", None)
                if mp and mp["value"] < -self.OVERLAP_LIMIT:
                    raise Failure(f"physics-step stop: string-machine overlap {-mp['value'] * 1000:.3f} mm > "
                                  f"{self.OVERLAP_LIMIT * 1000:.3f} mm at t = {S.data.time:.4f} s on {mp.get('part')}")
            S.step = step
            try:
                return fn()
            finally:
                S.step = inner
        return super()._watched(fn2, clamp_B_free)

    # ---- the line ---------------------------------------------------------------------------------------------
    def _line(self):
        h = self.h["M10-throat"]
        E, Xe, u = np.asarray(h["entry"]), np.asarray(h["exit"]), np.asarray(h["dir"])
        L = float((Xe - E) @ u)
        side = np.cross(u, [0, 0, 1.0])
        side /= np.linalg.norm(side)
        upv = np.cross(side, u)
        ut = u - upv * math.tan(math.radians(self.TV)) + side * math.tan(math.radians(self.TH))
        ut /= np.linalg.norm(ut)
        C = E + u * (L / 2) + side * 0.00008                 # m10_entry_plan: axis 0.08 mm off the channel centre
        return E, u, L, ut, C

    def depth10(self):
        E, u, *_ = self._line()
        return float((self.S.tip() - E) @ u)

    def _pad_for(self, dep, lead):
        E, u, L, ut, C = self._line()
        return C + ut * ((dep - L / 2) / (ut @ u)) - ut * lead

    def _solid_free_q(self, q, finger):
        P = self.P
        keep = (P.model.geom_pos[P.caps].copy(), P.strings_on)
        P.model.geom_pos[P.caps] = [0, 0, -5.0]
        P.strings_on = 0
        try:
            return P.collision(q, finger) is None
        except X.SB.M6.mujoco.FatalError:
            return False
        finally:
            P.model.geom_pos[P.caps], P.strings_on = keep

    def _chain(self, pts, finger):
        P, q, qs = self.P, self.S.q_cmd.copy(), []
        for k, p in enumerate(pts):
            q2, pe, ae = P.arm.solve(q, p, self.rot, iters=300)
            if not P.arm.good(pe, ae) or np.max(np.abs(q2 - q)) > 0.3:
                raise Failure(f"planner: IK refused at point {k} of {len(pts)}")
            if not self._solid_free_q(q2, finger):
                raise Failure(f"planner: the hand would touch a solid at point {k} of {len(pts)} - {P.collision(q2, finger)}")
            qs.append(q2)
            q = q2
        return qs

    def _pose_chain(self, poses):
        P, q, qs = self.P, self.S.q_cmd.copy(), []
        for k, (p, Rm) in enumerate(poses):
            q2, pe, ae = P.arm.solve(q, p, Rm, iters=300)
            if not P.arm.good(pe, ae) or np.max(np.abs(q2 - q)) > 0.3:
                raise Failure(f"planner: IK refused at pose {k} of {len(poses)}")
            if not self._solid_free_q(q2, CLOSED_PLAN):
                raise Failure(f"planner: the hand would touch a solid at pose {k} of {len(poses)}")
            qs.append(q2)
            q = q2
        return qs

    def _tip_target(self):
        E, u, *_ = self._line()
        return float((np.asarray(self.S.jaw_center()) - E) @ u) + JAW[1] + PAST_JAWS

    # ---- T10M: carry and aim --------------------------------------------------------------------------------
    def t10m(self):
        S = self.S
        self._prep_t("T10M", ("M10-throat", "M10-head"), True, True)
        r = self.partial

        def go():
            if not self._holding():
                raise Failure("T10M: the Panda must hold end B")
            if S.closed["A"]:
                raise Failure("T10M: clamp A must wait open at M10-throat")
            E, u, L, ut, C = self._line()
            lead = self.grip_point_arc()
            self.rot, n = self._rl_rot(ut, self.ROLL)
            pre = self._pad_for(-PRE, lead)
            r.update({"line": {"down_deg": self.TV, "side_deg": self.TH, "roll_deg": self.ROLL,
                               "ut": np.round(ut, 4).tolist()}, "lead_mm": round(lead * 1000, 1),
                      "budget_before": self._budget()})
            S.mark(f"T10M: carry end B to M10-throat's entry line ({self.TV:g} deg down)")
            # carry_plan3.py (Cartesian; every joint-space carry pulled the 160 mm tail taut, try 2 stopped on the
            # throat support lip): back out along the hand's approach axis, over to above the start pose, turn there,
            # lower onto the line
            p0 = S.pad().copy()
            R0 = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
            U = p0 - R0[:, 2] * self.BACK
            A = np.array([pre[0], pre[1] + self.A_DY, self.A_Z])
            via = np.array([U[0], (U[1] + A[1]) / 2, max(U[2], A[2])])
            legs = [("back out along the approach axis", p0, U, R0, R0), ("over toward M10-throat", U, via, R0, R0),
                    ("over toward M10-throat", via, A, R0, R0), ("turn the hand above M10-throat", A, A, R0, self.rot),
                    ("lower onto the entry line", A, pre, self.rot, self.rot)]
            M9 = np.asarray(self.h["M09-throat"]["entry"])
            dmax = 0.0
            for name, a_, b_, Ra, Rb in legs:
                if Ra is Rb:
                    n_ = max(2, int(np.linalg.norm(b_ - a_) / 0.002))
                    poses = [(a_ + (b_ - a_) * t_, Ra) for t_ in np.linspace(0, 1, n_)[1:]]
                else:
                    ang = math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))
                    poses = [(a_, _slerp(Ra, Rb, t_)) for t_ in np.linspace(0, 1, max(2, int(ang / 3)))[1:]]
                qs = self._pose_chain(poses)
                S.mark(f"T10M: {name}")
                for q in qs:
                    S.run_path([S.q_cmd, q], 0.2, f"T10M: {name}", settle=0.0)
                    dmax = max(dmax, float(np.linalg.norm(S.pad() - M9)))
                S.wait(0.3, f"T10M: {name}: settle")
            r["pad_to_M09_throat_max_mm"] = round(dmax * 1000, 1)
            S.wait(1.0, "T10M: hold in front of M10-throat (the held string settles)")
            r["after_carry"] = self._aim_state()
            self.notes["m10_line"] = {"tv": self.TV, "th": self.TH, "roll": self.ROLL, "rot": np.asarray(self.rot).tolist()}
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def _aim_state(self):
        S = self.S
        E, u, L, ut, C = self._line()
        off = S.tip() - C
        off = off - ut * (off @ ut)
        side = np.cross(u, [0, 0, 1.0])
        side /= np.linalg.norm(side)
        upv = np.cross(side, u)
        td = S.tip_dir()
        pts = S.string_points("A")
        return {"tip_off_line_mm": round(float(np.linalg.norm(off)) * 1000, 3),
                "tip_off_up_side_mm": [round(float(off @ upv) * 1000, 3), round(float(off @ side) * 1000, 3)],
                "tip_before_entry_mm": round(-self.depth10() * 1000, 2),
                "tip_dir_vs_line_deg": round(math.degrees(math.acos(np.clip(td @ ut, -1, 1))), 2),
                "tip_dir_down_side_deg": [round(math.degrees(math.atan2(-(td @ upv), td @ u)), 2),
                                          round(math.degrees(math.atan2(td @ side, td @ u)), 2)],
                "held_string_chord_vs_line_deg": round(math.degrees(math.acos(np.clip(
                    np.dot((pts[0] - S.pad()) / np.linalg.norm(pts[0] - S.pad()), ut), -1, 1))), 2),
                "grip_lead_mm": round(self.grip_point_arc() * 1000, 1)}

    # ---- T10Q: aim position and direction ---------------------------------------------------------------------
    def t10q(self):
        """The held 75 mm of string is not straight (T10M try 3: the tip 9.5 mm above the line, a straight shift
        down put a finger on the frame). Each correction: the minimal rotation that turns the measured tip direction
        onto the line, applied to the hand ABOUT THE GRIP POINT (the held string turns with the fingers), then the
        translation that puts the tip on the line; planner-checked (IK + hand vs solids), slow; <= AIM_TRIES."""
        S = self.S
        self._prep_t("T10Q", ("M10-throat", "M10-head"), True, True)
        r = self.partial

        def go():
            if not self._holding():
                raise Failure("T10Q: the Panda must hold end B")
            ln = self.notes.get("m10_line")
            self.TV, self.TH, self.ROLL = ln["tv"], ln["th"], ln["roll"]
            E, u, L, ut, C = self._line()
            tries = []
            for k in range(1, AIM_TRIES + 1):
                st = self._aim_state()
                tries.append(st)
                print(f"    T10Q aim {k}: {json.dumps(st)}", flush=True)
                if st["tip_off_line_mm"] <= AIM_TOL * 1000 and st["tip_dir_vs_line_deg"] <= AIM_DIR_TOL:
                    break
                td, p, tip = S.tip_dir(), S.pad().copy(), S.tip().copy()
                Rh = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
                # mode 1 (pivot): turn the hand about the grip only, so the tip lands on the line (the pad does not
                # move: T10Q try 1 - moving the pad down toward the frame put a finger on it)
                rho = float(np.linalg.norm(tip - p))
                w = C - p
                bq = float(w @ ut)
                disc = bq * bq - (float(w @ w) - rho * rho)
                plan_ok = False
                if disc > 0:
                    s0 = float((tip - C) @ ut)
                    roots = [-bq + math.sqrt(disc), -bq - math.sqrt(disc)]
                    sr = min(roots, key=lambda z_: abs(z_ - s0))
                    tgt = C + ut * sr
                    v1, v2 = (tip - p) / rho, (tgt - p) / rho
                    ax = np.cross(v1, v2)
                    sa = float(np.linalg.norm(ax))
                    ang = math.atan2(sa, float(v1 @ v2))
                    if sa > 1e-9:
                        ax /= sa
                        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                        Rc = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
                        dir_err = math.degrees(math.acos(np.clip((Rc @ td) @ ut, -1, 1)))
                        n_ = max(3, int(math.degrees(ang) / 0.5))
                        poses = [(p, _slerp(Rh, Rc @ Rh, t_)) for t_ in np.linspace(0, 1, n_)[1:]]
                        try:
                            qs = self._pose_chain(poses)
                            plan_ok = dir_err <= AIM_DIR_STOP
                            st["pivot_plan"] = {"turn_deg": round(math.degrees(ang), 2), "predicted_dir_err_deg": round(dir_err, 2)}
                        except Failure as e:
                            st["pivot_plan"] = {"turn_deg": round(math.degrees(ang), 2), "refused": str(e)[:80]}
                if plan_ok:
                    S.mark(f"T10Q: aim {k}: the hand turns {math.degrees(ang):.1f} deg about the grip")
                    for q in qs:
                        S.run_path([S.q_cmd, q], 0.15, f"T10Q: aim {k} (pivot)", settle=0.0)
                    S.wait(1.0, f"T10Q: aim {k}: the held string settles")
                    continue
                ax = np.cross(td, ut)
                sa = float(np.linalg.norm(ax))
                ang = math.atan2(sa, float(td @ ut))
                if sa > 1e-9:
                    ax /= sa
                    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                    Rc = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
                else:
                    Rc = np.eye(3)
                tip2 = p + Rc @ (tip - p)
                off = tip2 - C
                off = off - ut * (off @ ut)
                p2, R2 = p - off, Rc @ Rh
                n_ = max(3, int(max(np.linalg.norm(p2 - p) / 0.001, math.degrees(ang) / 1.0)))
                poses = [(p + (p2 - p) * t_, _slerp(Rh, R2, t_)) for t_ in np.linspace(0, 1, n_)[1:]]
                qs = self._pose_chain(poses)
                S.mark(f"T10Q: aim {k}: hand turns {math.degrees(ang):.1f} deg about the grip, moves {np.linalg.norm(p2 - p) * 1000:.1f} mm")
                for q in qs:
                    S.run_path([S.q_cmd, q], 0.15, f"T10Q: aim {k}", settle=0.0)
                S.wait(1.0, f"T10Q: aim {k}: the held string settles")
            st = self._aim_state()
            r.update({"tries": tries, "final": st,
                      "hand_rot": np.asarray(S.data.site_xmat[S.arm.site].reshape(3, 3)).round(4).tolist()})
            if st["tip_off_line_mm"] > AIM_STOP * 1000 or st["tip_dir_vs_line_deg"] > AIM_DIR_STOP:
                raise Failure(f"T10Q: end B {st['tip_off_line_mm']:.2f} mm / {st['tip_dir_vs_line_deg']:.1f} deg off the "
                              f"entry line after {AIM_TRIES} corrections - not pushed")
            self.notes["m10_line"]["rot"] = S.data.site_xmat[S.arm.site].reshape(3, 3).tolist()
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    # ---- M10 across the bed and the reserve take-up (validated primitives, as S9C-S9E / B12-B15) ---------------
    def _loops_now(self):
        return {k: v.get("length_mm") for k, v in self.all_loops().items()}

    LOOP_GRASP_I = 42          # loop_lip_probe.py at after_T10F: piece 42 from end B (27, 275, 1040 mm), beyond the pads
    LOOP_MOVES = [(0.0, 0.0, 0.045), (-0.010, 0.0, 0.045), (0.0, -0.010, 0.045), (0.0, 0.0, 0.030), (0.0, 0.010, 0.045),
                  (0.010, 0.0, 0.040)]

    def _loop_vs_supports(self):
        """Clearance of the M09-M10 throat loop to the throat supports (lips / pads, both sides)."""
        S = self.S
        m, d = S.model, S.data
        pts = S.string_points("A")
        a9, _ = S.arc_from_A(np.asarray(self.h["M09-throat"]["entry"]))
        a10, _ = S.arc_from_A(np.asarray(self.h["M10-throat"]["entry"]))
        n = len(pts)
        i9, i10 = int(round(n - 1 - a9 / 0.005)), int(round(n - 1 - a10 / 0.005))
        lo, hi = sorted((i9, i10))
        out = {}
        for nm in ("tf7000_lip_throat_L", "tf7000_lip_throat_R", "tf7000_pad_throat_L", "tf7000_pad_throat_R"):
            g = m.geom(nm).id
            c, hs = d.geom_xpos[g], m.geom_size[g]
            best = 1.0
            for p in pts[lo:hi + 1]:
                q = np.abs(p - c) - hs                       # axis-aligned boxes
                best = min(best, float(np.linalg.norm(np.maximum(q, 0))) if np.any(q > 0) else -float(np.min(-q)))
            out[nm] = round((best - 0.000625) * 1000, 1)
        out["loop_lowest_z_above_plane_mm"] = round(float(pts[lo:hi + 1, 2].min() - 1.045) * 1000, 1)
        return out

    def t10l(self):
        S = self.S
        r = self.partial
        self._prep_t("T10L", ("M10-throat", "M10-head"), False, True, hold_rot=False)   # clamp A stays closed

        def go():
            if self._holding() or not S.closed["A"]:
                raise Failure("T10L: needs the Panda free and clamp A closed on M10")
            r["before"] = {"supports": self._loop_vs_supports(), "loops": self._loops_now()}
            pts = S.string_points("A")
            g = pts[self.LOOP_GRASP_I].copy()
            win, S.arc_window = S.arc_window, None
            try:
                r["grasp"] = self.grasp_string_near(g, "T10L: grasp the throat loop beyond the throat pads")
            finally:
                S.arc_window = win
            tried, mv = [], None
            for cand in self.LOOP_MOVES:
                try:
                    self._sync(S.pad() + np.array(cand), CLOSED_PLAN)
                    self.P.line(S.q_cmd, S.pad() + np.array(cand), self.rot, CLOSED_PLAN, "T10L plan")
                    mv = cand
                    break
                except Failure as e:
                    tried.append({"move_mm": [round(c * 1000) for c in cand], "why": str(e)[:80]})
            r["lift_tried"] = tried
            if mv is None:
                raise Failure("T10L: no planner-accepted lift of the loop")
            r["lift_mm"] = [round(c * 1000) for c in mv]
            self.line(S.pad() + np.array(mv), CLOSED_PLAN, "T10L: lift the loop above the throat supports",
                      TT.APPROACH_SPEED / 2)
            S.wait(0.5, "T10L: hold the loop up")
            import fc_run
            S.fingers(fc_run.WIDE_OPEN, "T10L: open wide", 0.4)
            self.line(S.pad() + [0, 0, 0.05], fc_run.WIDE_OPEN, "T10L: lift away", TT.APPROACH_SPEED)
            S.fingers(OPEN, "T10L: fingers back to the normal opening", 0.3)
            S.wait(2.0, "T10L: loop left alone")
            r["after"] = {"supports": self._loop_vs_supports(), "loops": self._loops_now(),
                          "clamp_A": SB.M6.M06Run.clamp_hold(self, "A")}
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    ARM_L_INNER = ((0.210, 0.0345), (0.230, 0.0276), (0.250, 0.0208), (0.270, 0.0151), (0.290, 0.0114))  # arm_wrap_probe

    def _arm_L_x(self, y):
        ys, xs = zip(*self.ARM_L_INNER)
        return float(np.interp(y, ys, xs))

    def _loop_pts(self):
        S = self.S
        pts = S.string_points("A")
        a9, _ = S.arc_from_A(np.asarray(self.h["M09-throat"]["entry"]))
        a10, _ = S.arc_from_A(np.asarray(self.h["M10-throat"]["entry"]))
        n = len(pts)
        i9, i10 = int(round(n - 1 - a9 / 0.005)), int(round(n - 1 - a10 / 0.005))
        lo, hi = sorted((i9, i10))
        return pts, lo, hi

    def _outside_arm(self):
        pts, lo, hi = self._loop_pts()
        out = [i for i in range(lo, hi + 1) if 0.210 <= pts[i][1] <= 0.290 and pts[i][0] > self._arm_L_x(pts[i][1])]
        return {"pieces_outside_left_arm": len(out), "first_last": [out[0], out[-1]] if out else None,
                "max_x_beyond_arm_mm": round(max((pts[i][0] - self._arm_L_x(pts[i][1])) for i in out) * 1000, 1) if out else 0.0}

    ARM_TOP, ARM_BOTTOM = 1.0553, 1.0347       # racket_col_throat_0258-0262: z 1045 +- 10.3 mm

    def _crossings(self):
        """Where the M09-M10 throat loop crosses the left throat arm's line (y 210-290 mm): over / under / through."""
        pts, lo, hi = self._loop_pts()
        out = []
        for i in range(lo, hi):
            a, b = pts[i], pts[i + 1]
            if not (0.205 <= a[1] <= 0.295):
                continue
            fa, fb = a[0] - self._arm_L_x(a[1]), b[0] - self._arm_L_x(b[1])
            if fa * fb < 0:
                t = fa / (fa - fb)
                z = float(a[2] + (b[2] - a[2]) * t)
                kind = "over" if z > self.ARM_TOP + 0.000625 else "under" if z < self.ARM_BOTTOM - 0.000625 else "through?"
                out.append({"between": [i, i + 1], "y_mm": round(float(a[1] + (b[1] - a[1]) * t) * 1000, 1),
                            "z_mm": round(z * 1000, 1), "kind": kind, "outward": bool(fb > 0), "outside_piece": i + 1 if fb > 0 else i})
        return out

    def _grasp_following(self, p_wanted, label):
        """grasp_string_near + M07Run's follow / retry (tries 4-5: the light loop moved away from the descending
        fingers; a close gripped nothing): re-measure the same string point, follow it (<= 3 moves, each <= 20 mm),
        close; a close that grips nothing reopens and repeats (<= 3)."""
        S = self.S
        s_arc, _ = S.arc_from_tip(p_wanted)
        g = S.point_at_distance_from_tip(s_arc)
        self.goto(g + [0, 0, 0.06], OPEN, label + ": move above the string")
        self.line(g, OPEN, label + ": fingers down beside the string", TT.APPROACH_SPEED)
        log = []
        for k in range(1, 4):
            for _ in range(3):
                g2 = S.point_at_distance_from_tip(s_arc)
                off = float(np.linalg.norm(g2 - S.pad()))
                if off < 0.0008:
                    break
                if off > 0.020:
                    raise Failure(f"{label}: the string moved {off * 1000:.1f} mm away from the open fingers")
                log.append({"attempt": k, "followed_mm": round(off * 1000, 2)})
                self.line(g2, OPEN, label + ": follow the string (re-measured)", TT.APPROACH_SPEED / 2)
            try:
                r = self.grasp(label + ": close")
                r["follow"] = log
                return r
            except Failure as e:
                log.append({"attempt": k, "missed": str(e)[:90]})
                if "did not grip" not in str(e) or k == 3:
                    raise
                S.fingers(OPEN, label + ": reopen after a missed grasp", 0.3)
                S.wait(0.3, label + ": the string settles")
        return {"follow": log}

    def t10u(self):
        S = self.S
        r = self.partial
        self._prep_t("T10U", ("M10-throat", "M10-head"), False, True, hold_rot=False)   # clamp A stays closed

        def go():
            if self._holding() or not S.closed["A"]:
                raise Failure("T10U: needs the Panda free and clamp A closed on M10")
            r["before"] = {"crossings": self._crossings(), "outside": self._outside_arm()}
            r["rounds"] = []
            for k in range(1, 3):
                cr = self._crossings()
                under = [c for c in cr if c["kind"] != "over"]
                if not under:
                    break
                c = under[0]
                pts, lo, hi = self._loop_pts()
                # the outside piece next to the under crossing, 1-2 pieces farther out (room for the fingers)
                step_ = 1 if c["outside_piece"] == c["between"][1] else -1
                ig, refused = None, []
                for off in range(4, 9):                      # tries 1, 6: 1-2 pieces out, the finger met the arm
                    cand = c["outside_piece"] + step_ * off
                    gpt = pts[cand]
                    try:
                        self._sync(gpt, OPEN)
                        from ms_core import pinch_rot
                        t_ = pts[cand + 2] - pts[cand - 2]
                        t_ = np.array([t_[0], t_[1], 0.0])
                        rot_ = pinch_rot(t_ / np.linalg.norm(t_))   # try 3: M10's pinch pose closed ALONG the loop
                        sg = self.P.goto(S.q_cmd, gpt + [0, 0, 0.06], rot_, OPEN, "T10U plan: above")
                        self.P.line(sg[-1][1][-1], gpt, rot_, OPEN, "T10U plan: down")
                        ig = cand
                        break
                    except Failure as e:
                        refused.append({"piece": cand, "why": str(e)[:70]})
                if ig is None:
                    raise Failure(f"T10U {k}: no planner-accepted grasp on the outside part ({refused})")
                self.rot = rot_
                rd = {"crossing": c, "grasp_piece": ig, "grasp_xyz_mm": np.round(pts[ig] * 1000, 1).tolist(), "refused": refused}
                r["rounds"].append(rd)
                win, S.arc_window = S.arc_window, None
                try:
                    rd["grasp"] = self._grasp_following(pts[ig].copy(), f"T10U {k}: grasp the loop next to its under-arm crossing")
                finally:
                    S.arc_window = win
                p = S.pad().copy()
                zc = self.ARM_TOP + self.UNWRAP_ABOVE
                way = [np.array([p[0], p[1], zc]), np.array([self.UNWRAP_X, p[1], zc]),
                       np.array([self.UNWRAP_X, p[1], self.ARM_TOP + self.UNWRAP_DROP])]
                for j, w in enumerate(way):
                    self.line(w, CLOSED_PLAN, f"T10U {k}: carry it over the arm, inward ({j + 1}/3)", TT.APPROACH_SPEED / 2)
                S.wait(0.5, f"T10U {k}: hold")
                self.release(f"T10U {k}: release (normal opening)")
                S.wait(0.5, f"T10U {k}: fingers open, the loop settles")
                self.line(S.pad() + [0, 0, 0.05], OPEN, f"T10U {k}: lift away", TT.APPROACH_SPEED / 2)
                S.wait(2.0, f"T10U {k}: loop left alone")
                rd["after"] = self._crossings()
                print(f"    T10U round {k}: {json.dumps(rd, default=str)[:900]}", flush=True)
            r["after"] = {"crossings": self._crossings(), "outside": self._outside_arm(), "supports": self._loop_vs_supports(),
                          "loops": self._loops_now(), "clamp_A": SB.M6.M06Run.clamp_hold(self, "A")}
            bad = [c for c in r["after"]["crossings"] if c["kind"] != "over"]
            if bad:
                raise Failure(f"T10U: the loop still crosses under / through the left throat arm: {bad}")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    UNWRAP_ABOVE, UNWRAP_X, UNWRAP_DROP = 0.025, 0.002, 0.008

    def t10f(self):
        S = self.S
        r = self.partial
        self._prep_t("T10F", ("M10-throat", "M10-head"), True, False, hold_rot=False)

        def go():
            if not S.closed["A"]:
                raise Failure("T10F: clamp A must hold end B in M10")
            r.update(self.regrasp_beyond_clamp())                    # grasp; clamp A opens (use_clamp, not keep_clamp)
            r["clamp_A_open"] = not S.closed["A"]
            r["fingers_N"] = S.finger_string_contacts()
            r["loops"] = self._loops_now()
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def t10g(self):
        self._prep_t("T10G", ("M10-throat", "M10-head"), True, False, hold_rot=False)

        def go():
            l0, b0 = self._loops_now(), self._budget()
            r = {"supports_before": self._loop_vs_supports()}
            r.update(self.pull_across_main())                              # s13: pull across M10 (regrips: clamp A closes)
            r["loops_before_after"] = [l0, self._loops_now()]
            r["budget_before_after"] = [b0, self._budget()]
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def t10h(self):
        S = self.S
        self._prep_t("T10H", ("M10-throat", "M10-head"), True, False, hold_rot=False)

        def go():
            import six_run
            old = six_run.END_OUT_TARGET
            six_run.END_OUT_TARGET = self.END_OUT
            try:
                r = self.insert_second()                             # s14: out of M10-head
            finally:
                six_run.END_OUT_TARGET = old
            self.release("T10H: release (clamp A closes on M10 first)")
            self.line(S.pad() + [0, 0, 0.03], TT.OPEN, "T10H: lift", TT.APPROACH_SPEED)
            S.wait(1.0, "T10H: end left alone")
            r["after_release"] = {"clamp_A": SB.M6.M06Run.clamp_hold(self, "A"),
                                  "end_B_out_of_M10_head_mm": round(self.out_of("M10-head") * 1000, 1),
                                  "loops": self._loops_now(), "budget": self._budget()}
            if not r["after_release"]["clamp_A"]["squeeze_N"]:
                raise Failure("T10H: clamp A does not hold M10 after the release")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def t10s(self):
        """B15 (four_mains / two_mains): the slack of the M08-M09 head link and of the M09-M10 throat loop leaves
        through M10-head, where end B is free: clamp B holds the division on M08, clamp A (M10-throat) opens while
        the Panda draws M10 toward its head at 5 mm/s, stop at 1 N (A15_SNUG_FORCE) or when the loops stop getting
        shorter; clamp A closes on M10 between grips and at the end; slow release."""
        import fc_run
        S = self.S
        r = self.partial
        self._prep_t("T10S", ("M10-throat", "M10-head"), True, True, hold_rot=False)

        def go():
            if self._holding():
                raise Failure("T10S: the Panda must start free")
            if not S.closed["A"]:
                raise Failure("T10S: clamp A must hold M10")
            r["loops_before"] = self._loops_now()
            r["budget_before"] = self._budget()
            stop = self.draw_toward_head("M10", r, max_grips=8, stop_force=fc_run.A15_SNUG_FORCE)
            S.clamp(True, "T10S: clamp A closes on M10")
            self._relax_and_leave(r)
            r["clamp_A"] = SB.M6.M06Run.clamp_hold(self, "A")
            r["loops_after"] = self._loops_now()
            r["budget_after"] = self._budget()
            r["end_B_out_of_M10_head_mm"] = round(self.out_of("M10-head") * 1000, 1)
            if not r["clamp_A"]["squeeze_N"]:
                raise Failure("T10S: clamp A does not hold M10 after the take-up")
            r["stop"] = stop
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    # ---- T10N: the guarded push ------------------------------------------------------------------------------
    def t10n(self):
        S = self.S
        T4, V = SB.M6.T4, SB.M6.V
        self._prep_t("T10N", ("M10-throat", "M10-head"), True, True)
        r = self.partial

        def go():
            if not self._holding():
                raise Failure("T10N: the Panda must hold end B")
            ln = self.notes.get("m10_line")
            if ln is None:
                raise Failure("T10N: no T10M entry line")
            self.TV, self.TH, self.ROLL = ln["tv"], ln["th"], ln["roll"]
            self.rot = np.asarray(ln["rot"])
            E, u, L, ut, C = self._line()
            target = self._tip_target()
            d0, arc0, pad0 = self.depth10(), self.grip_point_arc(), S.pad().copy()
            travel = (target - d0) / (ut @ u)
            pts = [pad0 + ut * s for s in np.arange(INC, travel + INC - 1e-9, INC)]
            qs = self._chain(pts, CLOSED_PLAN)
            r.update({"tip_target_mm": round(target * 1000, 1), "planned_increments": len(qs),
                      "hand_travel_planned_mm": round(travel * 1000, 1)})
            S.mark(f"T10N: guarded push into M10-throat ({self.TV:g} deg down)")
            rows = []
            pen_stop = -0.000625
            for j, q in enumerate(qs, 1):
                hand = float((pts[j - 1] - pad0) @ ut)
                v = V_SLOW if hand <= SLOW_FIRST else V_PUSH
                S.run_path([S.q_cmd, q], max(0.2, INC / v), f"T10N: push {j}", settle=0.05)
                hand = float((S.pad() - pad0) @ ut)
                dep = self.depth10()
                slip = abs(self.grip_point_arc() - arc0)
                f = float(np.linalg.norm(S.grip_detail()["pull"]))
                row = {"j": j, "t": round(S.data.time, 2), "hand_mm": round(hand * 1000, 2), "tip_depth_mm": round(dep * 1000, 2),
                       "force_N": round(f, 3), "slip_mm": round(slip * 1000, 3),
                       "overlap_step_mm": round(max(0.0, -S.max_pen["value"]) * 1000, 3)}
                rows.append(row)
                if j % 3 == 0 or j == len(qs):
                    print(f"    T10N {json.dumps(row)}", flush=True)
                why = None
                if f > T4.PULL_STOP_N:
                    why = f"push force {f:.2f} N > {T4.PULL_STOP_N} N"
                elif slip > T4.GRIP_SLIP_STOP:
                    why = f"string slipped {slip * 1000:.2f} mm in the fingers"
                elif S.max_pen["value"] < pen_stop:
                    why = f"string-frame overlap {-S.max_pen['value'] * 1000:.3f} mm"
                elif hand > FEED_AFTER and dep - d0 < V.FEED_MIN_RATIO * hand * (ut @ u):
                    why = (f"the tip advanced {(dep - d0) * 1000:.1f} mm for {hand * 1000:.1f} mm of hand travel: "
                           f"jamming or buckling")
                if why:
                    r["rows"] = rows
                    raise Failure(f"T10N: safety stop at increment {j}: {why} - the Panda holds end B")
                if dep >= target:
                    break
            r.update({"rows": rows[::2] + rows[-1:], "tip_depth_mm": round(self.depth10() * 1000, 2),
                      "tip_past_clamp_A_jaws_mm": round(float((S.tip() - np.asarray(S.jaw_center())) @ u - JAW[1]) * 1000, 2),
                      "tip_vs_jaw_centre_up_side_mm": [round(float((S.tip() - np.asarray(S.jaw_center())) @ np.array([0, 0, 1.0])) * 1000, 2),
                                                       round(float((S.tip() - np.asarray(S.jaw_center())) @ np.cross(u, [0, 0, 1.0])) * 1000, 2)],
                      "max_force_N": max(x["force_N"] for x in rows), "max_slip_mm": max(x["slip_mm"] for x in rows),
                      "string_in_M10_throat_max_offset_mm": self.through("M10-throat"),
                      "max_bend_deg": S.max_bend_deg(), "budget": self._budget()})
            if self.depth10() < target - 0.001:
                raise Failure("T10N: tip target not reached")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False




def prepare_load_dir():
    LOAD.mkdir(parents=True, exist_ok=True)
    for a, b in (("after_T10B_branch1.pkl", "after_T10B.pkl"), ("frames_after_T10B_branch1.npz", "frames_after_T10B.npz")):
        if (SRC / a).exists() and not (LOAD / b).exists():
            shutil.copy2(SRC / a, LOAD / b)                 # copies; the validated originals are only read


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="T10M")
    ap.add_argument("--to", dest="stop", default="T10E")
    ap.add_argument("--load-dir", default=str(LOAD))
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--tv", type=float, default=M10Tilt.TV)
    ap.add_argument("--th", type=float, default=M10Tilt.TH)
    ap.add_argument("--roll", type=float, default=M10Tilt.ROLL)
    ap.add_argument("--dz", type=float, default=M10Tilt.DZ * 1000, help="mm")
    a = ap.parse_args()
    t0 = time.time()
    prepare_load_dir()
    OUT.mkdir(exist_ok=True)
    M10Tilt.TV, M10Tilt.TH, M10Tilt.ROLL, M10Tilt.DZ = a.tv, a.th, a.roll, a.dz / 1000
    run = M10Tilt(a.load_dir, OUT, a.tag)
    res = run.run(a.start, a.stop, TT.TM.START)
    print(json.dumps(res, indent=1, default=float)[:6000])
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
