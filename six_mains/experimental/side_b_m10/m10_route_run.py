r"""m10_route_run.py - EXPERIMENTAL (2026-11-26, user task "Fix M10 string routing before carry - no hardware").

From the VALIDATED side_b_manual/after_S9E (copied; read only). Branch 1's T10A pulled the tail out ALONG M09-throat's
axis at plane height: its free end lay UNDER the racket handle, T10R could only grasp it from the side under the
handle, and every carry from there wraps the tail round the left throat arm (m10_tilt_run T10M; carry_plan4 ~216
routes rejected). Tail repositioning at after_T10B is the same problem (the hand-held tail is moved only by the hand,
which is hooked under the handle; letting end B go would leave side B's end uncontrolled).

Redesign of T10A ONLY (t10a_plan.py, all checks passed for theta 8 / 9 / 10 deg):
  T10A' the validated strokes (20 mm, clamp B closes on M09 at each regrip, the open hand slides back and closes) along a
        line through M09-throat's mid-depth centre RISING UP_DEG = 9 deg (channel band 0.83 mm >= 0.5 mm aim rule);
        the hand is tilted onto the line slowly first (S9B lesson: never an instant orientation change). The free tail
        lies above the handle (planner: >= 7.1 mm from the handle and both arms; z ~1066 mm at the handle's start).
  T10R  unchanged search, lead 75 mm (the validated insertion lead), rolls 0 / +-30 (planner: hand 9.4 mm from solids).
  T10B  unchanged (reverse clamp swap: clamp B back to M08 30 mm, clamp A to M10-throat open).
  T10M' carry (t10a_plan): back 40 mm along the tail toward M09-throat + 15 mm up (slack), over to 40 mm above the
        validated entry pose, turn there, lower; ROUTING CHECK on the real string after every leg (no tail piece beside /
        outside a throat arm or over the handle lower than that solid's top) - stops with the Panda holding.
  T10Q / T10N / T10E   unchanged (m10_tilt_run: pivot aim, guarded single push, clamp-A closure + holding check).
  T10F / T10G / T10H / T10S   regrasp beyond clamp A, pull across M10, out of M10-head, reserve take-up (B12-B15).
Every step: the side-B monitor + the physics-step 0.625 mm overlap stop (m10_tilt_run.M10Tilt._watched).
Saves ONLY to checkpoints/side_b_m10r/ (tag _m10r*).
    .venv\Scripts\python.exe six_mains\experimental\side_b_m10\m10_route_run.py --from T10A --to T10B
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
sys.path.insert(0, str(HERE))
import m10_tilt_run as R  # noqa: E402
from m10_tilt_run import X, SB, SL, TT, T, Failure, CLOSED_PLAN, OPEN, _slerp  # noqa: E402

OUT = SL.CKPT / "side_b_m10r"
LOAD = OUT / "from_S9E"
TAG = "_m10r"
UP_DEG = float(__import__("os").environ.get("M10R_UP_DEG", "9.0"))   # try 2 at 9 deg: the released tail settled at ~5.3 deg (3-4 mm over the handle at the 75 mm lead)
BACK, LIFT, ABOVE = 0.040, 0.015, 0.040
HANDLE_TOP = 1.0553
HOLD_LIFT = __import__("os").environ.get("M10R_HOLD_LIFT", "0") == "1"
C10 = __import__("os").environ.get("M10R_C10", "0") == "1"
PRELIFT_CLEAR, PRELIFT_MAX = 0.005, 0.090
DRAW_TO = 0.170                # m: tail slack before the turn (the validated T10M turned with ~160 mm of tail)
C1_STROKES, C3_PAD_END, C3_REGRIP = 2, 0.110, False                              # c10_plan.py (tail ~105 mm; pad 130 mm out at the end)  # try 5: stroke 5 (110->130 mm) put the down-curled held lead on the handle start (0.822 mm)
K_PHI, K_UP, K_ROLL, K_LEAD = 12.0, 0.010, -75.0, 0.075      # t10k_plan.py (the only fully accepted sequence)            # racket_col geoms: z 1045 +- 10.3 mm (arms, handle)


class M10Route(R.M10Tilt):
    STEPS = [s for s in X.SideBM10.STEPS if s[0] in ("S9A", "S9B", "S9C", "S9D", "S9E", "T10A", "T10R", "T10B")] or []
    STEPS = [s for s in X.SideBM10.STEPS if s[0] not in ("T10C", "T10D", "T10E")] + \
        [s for s in R.M10Tilt.STEPS if s[0] in ("T10M", "T10Q", "T10N", "T10E", "T10F", "T10G", "T10H", "T10S")]
    T10R_LEADS = (0.075,)
    T10R_ROLLS = (0, 30, -30)

    # ---- the rising line out of M09-throat -----------------------------------------------------------------
    def _line9(self):
        h = self.h["M09-throat"]
        E, Xe, din = np.asarray(h["entry"]), np.asarray(h["exit"]), np.asarray(h["dir"])
        L = float((Xe - E) @ din)
        a = math.radians(UP_DEG)
        dl = -din * math.cos(a) + np.array([0, 0, 1.0]) * math.sin(a)
        dl /= np.linalg.norm(dl)
        # try 1 pivoted at the channel's mid-depth: the string in the channel tilted 9 deg, the M09 main bent in the bed,
        # and clamp B's regrip closures pressed it into M09-head's ring (0.653 mm at stroke 5). Pivot at the OUTER face:
        # the string stays on the hole axis inside the channel; only the free tail outside rises.
        return E, din, L, dl, E

    def _on9(self, p):
        E, din, L, dl, C = self._line9()
        return C + dl * float((p - C) @ dl)

    def _b8_slide(self):
        if C10:
            return self._c10()
        return self._b8_slide_rising()

    # ---- C10: coordinated - fix the final grip at the insertion lead first, then make the slack (c10_plan.py) ------
    def _c10(self):
        S = self.S
        tm = TT.tm
        self.use("M09-head", "M09-throat")
        E, din, L, dl, C = self._line9()
        r = {"mode": "C10", "line_deg": UP_DEG}
        S.arc_window = 0.12
        try:
            want = S.point_at_distance_from_tip(tm.M07_GRIP)
        finally:
            S.arc_window = None
        r["c1_grasp"] = self.grasp_string_near(want, "C1: grasp the tail 32 mm behind end B")
        R1, _ = self._rl_rot(dl, 0)
        p0 = S.pad().copy()
        Rh = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
        tgt = self._on9(p0)
        ang = math.degrees(math.acos(np.clip((np.trace(Rh.T @ R1) - 1) / 2, -1, 1)))
        n_ = max(4, int(max(np.linalg.norm(tgt - p0) / 0.001, ang)))
        for q in self._pose_chain([(p0 + (tgt - p0) * t_, _slerp(Rh, R1, t_)) for t_ in np.linspace(0, 1, n_)[1:]]):
            S.run_path([S.q_cmd, q], 0.15, "C1: tail onto the rising line", settle=0.0)
        self.rot = R1
        rows = []
        for k in range(1, C1_STROKES + 1):
            on = self._on9(S.pad())
            if float(np.linalg.norm(S.pad() - on)) > 0.0005:
                self.line(on, CLOSED_PLAN, f"C1: stroke {k}: onto the line", TT.APPROACH_SPEED / 4)
            ak = self.grip_point_arc()
            self.line(on + dl * self.T10A_INC, CLOSED_PLAN, f"C1: stroke {k} along the rising line", self.T10A_SPEED)
            slip = abs(self.grip_point_arc() - ak)
            rows.append({"k": k, "slip_mm": round(slip * 1000, 3), "tail_mm": round(S.arc_from_tip(E)[0] * 1000, 1)})
            if slip > TT.PT.GRIP_SLIP_STOP:
                raise Failure(f"C1: the string slid {slip * 1000:.2f} mm in stroke {k}")
            self.release(f"C1: stroke {k}: release (clamp B closes on M09)")
            S.wait(0.3, f"C1: stroke {k}: string loose between the open fingers")
            if k < C1_STROKES:
                S.arc_window = 0.40
                try:
                    gp = S.point_at_distance_from_tip(self.grip_point_arc() + self.T10A_INC)
                finally:
                    S.arc_window = None
                self.line(gp, OPEN, f"C1: stroke {k}: slide the open hand along the string", TT.APPROACH_SPEED / 2)
                self.grasp(f"C1: stroke {k}: regrip (clamp B opens)")
        r["c1"] = rows
        S.fingers(X.fc_run_WIDE(), "C1: open wide", 0.4)
        self.line(S.pad() + [0, 0, 0.03], X.fc_run_WIDE(), "C1: lift the wide-open hand", TT.APPROACH_SPEED)
        S.fingers(OPEN, "C1: fingers back to the normal opening", 0.3)
        S.wait(1.0, "C1: the short tail settles over the open throat")
        r["c1_tail_routing"] = self._routing()
        S.arc_window = 0.40
        try:
            g = S.point_at_distance_from_tip(K_LEAD)
        finally:
            S.arc_window = None
        r["c2_point_out_of_M09_mm"] = round(float((g - E) @ -din) * 1000, 1)
        self.rot = R1
        r["c2_grasp"] = self._grasp_following(g, "C2: grasp end B at the insertion lead (75 mm behind the tip)")
        r["c2_lead_mm"] = round(self.grip_point_arc() * 1000, 1)
        rows = []
        while float((S.pad() - E) @ dl) < C3_PAD_END - 0.001:
            k = len(rows) + 1
            if k > 8:
                raise Failure("C3: pad end not reached in 8 strokes")
            on = self._on9(S.pad())
            if float(np.linalg.norm(S.pad() - on)) > 0.0005:
                self.line(on, CLOSED_PLAN, f"C3: stroke {k}: onto the line", TT.APPROACH_SPEED / 4)
            ak = self.grip_point_arc()
            step = min(self.T10A_INC, C3_PAD_END - float((S.pad() - E) @ dl))
            self.line(self._on9(S.pad()) + dl * step, CLOSED_PLAN, f"C3: stroke {k} (lead held)", self.T10A_SPEED)
            slip = abs(self.grip_point_arc() - ak)
            row = {"k": k, "slip_mm": round(slip * 1000, 3), "pad_out_mm": round(float((S.pad() - E) @ dl) * 1000, 1),
                   "lead_mm": round(self.grip_point_arc() * 1000, 1), "fingers_N": S.finger_string_contacts()}
            rows.append(row)
            print("    C3 " + json.dumps(row, default=float), flush=True)
            if slip > TT.PT.GRIP_SLIP_STOP:
                raise Failure(f"C3: the string slid {slip * 1000:.2f} mm in stroke {k}")
            if float((S.pad() - E) @ dl) >= C3_PAD_END - 0.001:
                break
            if not C3_REGRIP:
                # try 2: one continuous grip (try 1: the in-place opening after stroke 2 let the 145 mm of free
                # string spring 29.7 mm away); the per-grip slip limit applies to the WHOLE C3 pull
                tot = abs(self.grip_point_arc() - r["c2_lead_mm"] / 1000)
                row["slip_since_grasp_mm"] = round(tot * 1000, 3)
                if tot > TT.PT.GRIP_SLIP_STOP:
                    raise Failure(f"C3: {tot * 1000:.2f} mm slip since the C2 grasp (one grip)")
                # try 3: try 2's unbroken pull kept the head loop under tension and dragged it onto tf7000_housing
                # (0.825 mm, stroke 5). Between strokes clamp B closes on M09 (the Panda keeps holding): the head loop
                # relaxes; clamp B opens again for the next stroke.
                S.closed["B"] = True                                    # (try 3: the monitor's clamp state must follow)
                S.clamp(True, f"C3: stroke {k}: clamp B closes on M09 (head loop relaxes; the Panda holds)")
                S.wait(1.0, f"C3: stroke {k}: head loop relaxes")
                S.clamp(False, f"C3: stroke {k}: clamp B opens for the next stroke")   # (tm_core.clamp flips the flag after the ramp)
                S.wait(0.3, f"C3: stroke {k}: clamp B open")
                continue
            s_arc = self.grip_point_arc()
            self.release(f"C3: stroke {k}: open in place (clamp B closes on M09)")
            S.wait(0.2, f"C3: stroke {k}: fingers at the normal opening")
            row["regrip"] = self._close_in_place(s_arc, f"C3: stroke {k}")
        r["c3"] = rows
        S.closed["B"] = True
        S.clamp(True, "C3: clamp B closes on M09 (the Panda keeps holding the lead)")
        S.wait(0.5, "C3: clamp B holds M09")
        self.keep_clamp = True
        r.update({"lead_end_mm": round(self.grip_point_arc() * 1000, 1), "routing": self._routing(),
                  "string_out_of_M09_throat_mm": round(S.arc_from_tip(E)[0] * 1000, 1), "clamp_B_closed": bool(S.closed["B"])})
        if r["routing"]["pieces_below_an_arm_or_handle_top"]:
            pts = S.string_points("A")
            dump = {"pad_mm": np.round(S.pad() * 1000, 1).tolist(),
                    "hand_rot": np.round(S.data.site_xmat[S.arm.site].reshape(3, 3), 3).tolist(),
                    "lead_mm": round(self.grip_point_arc() * 1000, 1),
                    "pts_from_end_B_mm": [np.round(pts[i] * 1000, 1).tolist() for i in range(0, 60)]}
            (HERE / "c10_end_geometry.json").write_text(json.dumps(dump, indent=0))
            raise Failure(f"C10: tail below an arm / the handle: {r['routing']} (geometry: c10_end_geometry.json)")
        return r

    def _close_in_place(self, s_arc, label):
        """SideBM10P._close_following: re-measure the same string point, follow (<= 3, <= 20 mm), close (<= 3)."""
        S = self.S
        log = []
        for k in range(1, 4):
            for _ in range(3):
                S.arc_window = 0.40
                try:
                    g2 = S.point_at_distance_from_tip(s_arc)
                finally:
                    S.arc_window = None
                off = float(np.linalg.norm(g2 - S.pad()))
                if off < 0.0008:
                    break
                if off > 0.020:
                    raise Failure(f"{label}: the string moved {off * 1000:.1f} mm away from the open fingers")
                log.append({"attempt": k, "followed_mm": round(off * 1000, 2)})
                self.line(g2, OPEN, f"{label}: follow the string (re-measured)", TT.APPROACH_SPEED / 2)
            try:
                self.grasp(f"{label}: close again in place (clamp B opens), attempt {k}")
                return log
            except Failure as e:
                log.append({"attempt": k, "missed": str(e)[:90]})
                if "did not grip" not in str(e) or k == 3:
                    raise
                S.fingers(OPEN, f"{label}: reopen after a missed grasp", 0.3)
                S.wait(0.3, f"{label}: string settles")
        return log

    def _b8_slide_rising(self):
        """branch 1's _b8_slide (side_b_mains), the stroke line rising UP_DEG instead of M09-throat's axis."""
        S = self.S
        tm = TT.tm
        self.use("M09-head", "M09-throat")
        r = {"up_deg": UP_DEG}
        E, din, L, dl, C = self._line9()
        S.arc_window = 0.12
        try:
            want = S.point_at_distance_from_tip(tm.M07_GRIP)
        finally:
            S.arc_window = None
        g = self.grasp_string_near(want, "T10A': grasp the tail 32 mm behind end B")
        r["grasp"] = g
        # onto the rising line, the hand turning onto it SLOWLY (pose chain, 1 deg / 1 mm per sample)
        R1, _ = self._rl_rot(dl, 0)
        p0 = S.pad().copy()
        Rh = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
        tgt = self._on9(p0)
        ang = math.degrees(math.acos(np.clip((np.trace(Rh.T @ R1) - 1) / 2, -1, 1)))
        n_ = max(4, int(max(np.linalg.norm(tgt - p0) / 0.001, ang)))
        qs = self._pose_chain([(p0 + (tgt - p0) * t_, _slerp(Rh, R1, t_)) for t_ in np.linspace(0, 1, n_)[1:]])
        S.mark(f"T10A': tail onto the line rising {UP_DEG:g} deg out of M09-throat (hand turns {ang:.1f} deg)")
        for q in qs:
            S.run_path([S.q_cmd, q], 0.15, "T10A': tail onto the rising line", settle=0.0)
        self.rot = R1
        r["hand_turn_onto_line_deg"] = round(ang, 1)
        rows = []
        n = int(round(self.T10A_PULL / self.T10A_INC))
        for k in range(1, n + 1):
            pad = S.pad()
            on = self._on9(pad)
            if float(np.linalg.norm(pad - on)) > 0.0005:
                self.line(on, CLOSED_PLAN, f"T10A': stroke {k}: string onto the rising line", TT.APPROACH_SPEED / 4)
            ak = self.grip_point_arc()
            self.line(on + dl * self.T10A_INC, CLOSED_PLAN, f"T10A': stroke {k}/{n} along the rising line", self.T10A_SPEED)
            slip = abs(self.grip_point_arc() - ak)
            rows.append({"k": k, "t": round(S.data.time, 2), "slip_mm": round(slip * 1000, 3), "fingers_N": S.finger_string_contacts(),
                         "overlap_so_far_mm": round(max(0.0, -S.max_pen["value"]) * 1000, 3),
                         "string_out_of_M09_throat_mm": round(S.arc_from_tip(E)[0] * 1000, 1)})
            self.partial["increments"] = rows
            if slip > TT.PT.GRIP_SLIP_STOP:
                raise Failure(f"T10A': the string slid {slip * 1000:.2f} mm in the fingers in stroke {k}")
            if k == n and HOLD_LIFT:
                r["t10k"] = self._t10k()
                break
            self.release(f"T10A': stroke {k}: release to regrip (clamp B closes on M09)")
            S.wait(0.3, f"T10A': stroke {k}: string loose between the open fingers")
            if k == n:
                S.fingers(X.fc_run_WIDE(), f"T10A': stroke {k}: open the fingers wide", 0.4)
                self.line(S.pad() + [0, 0, 0.03], X.fc_run_WIDE(), "T10A': lift the wide-open hand", TT.APPROACH_SPEED)
                S.fingers(OPEN, "T10A': fingers back to the normal opening", 0.3)
                break
            S.arc_window = 0.40
            try:
                a_t = self.grip_point_arc() + self.T10A_INC
                gp = S.point_at_distance_from_tip(a_t)
            finally:
                S.arc_window = None
            self.line(gp, OPEN, f"T10A': stroke {k}: slide the open hand along the string", TT.APPROACH_SPEED / 2)
            try:
                self.grasp(f"T10A': stroke {k}: regrip (clamp B opens)")
            except Failure as e:
                if "did not grip" not in str(e) or self._holding():
                    raise
                self.notes.setdefault("sb_recoveries", []).append({"t": round(S.data.time, 2), "what": f"T10A' stroke {k}: regrip missed -> grasp from above", "why": str(e)[:160]})
                S.fingers(OPEN, f"T10A': stroke {k}: reopen", 0.3)
                self._grasp_following(gp, f"T10A': stroke {k}: regrip (re-measured)")
        r["increments"] = rows
        r.update({"max_slip_mm": max(x["slip_mm"] for x in rows), "max_bend_deg": S.max_bend_deg(),
                  "string_out_of_M09_throat_mm": round(S.arc_from_tip(E)[0] * 1000, 1), "routing": self._routing()})
        return r

    # ---- T10K: hold - lift - roll - release onto the lower finger - slide out - grasp at the lead (t10k_plan) ---
    def _t10k(self):
        S = self.S
        E, din, L, dl, C = self._line9()
        r = {"lift_deg": K_PHI, "lift_extra_mm": K_UP * 1000, "roll_deg": K_ROLL}
        a = math.radians(K_PHI)
        dlp = -din * math.cos(a) + np.array([0, 0, 1.0]) * math.sin(a)
        dlp /= np.linalg.norm(dlp)
        p0 = S.pad().copy()
        R0 = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
        p_l = E + dlp * float(np.linalg.norm(p0 - E)) + np.array([0, 0, K_UP])
        R1p, _ = self._rl_rot(dlp, 0)
        S.mark("T10K: still holding - lift the held string above the line")
        for q in self._pose_chain([(p0 + (p_l - p0) * t, _slerp(R0, R1p, t)) for t in np.linspace(0, 1, 21)[1:]]):
            S.run_path([S.q_cmd, q], 0.15, "T10K: lift (holding)", settle=0.0)
        Rp, _ = self._rl_rot(dlp, K_ROLL)
        S.mark(f"T10K: roll the hand {K_ROLL:g} deg about the string (fingers above / below it)")
        for q in self._pose_chain([(p_l, _slerp(R1p, Rp, t)) for t in np.linspace(0, 1, 31)[1:]]):
            S.run_path([S.q_cmd, q], 0.15, "T10K: roll (holding)", settle=0.0)
        r["after_lift_roll"] = self._routing()
        self.release("T10K: release onto the lower finger (clamp B closes on M09 first)")
        S.wait(0.5, "T10K: the string rests on the lower finger")
        S.arc_window = 0.40
        try:
            s_here = S.arc_from_tip(S.pad())
        finally:
            S.arc_window = None
        r["string_to_pad_after_release_mm"] = round(float(s_here[1]) * 1000, 2)
        if s_here[1] > 0.004:
            raise Failure(f"T10K: after the release the string is {s_here[1] * 1000:.1f} mm from the fingers - not between them")
        dls = (p_l - E) / np.linalg.norm(p_l - E)
        Rs, _ = self._rl_rot(dls, K_ROLL)
        s0 = float(np.linalg.norm(p_l - E))
        s_g = float(S.arc_from_tip(E)[0]) - K_LEAD
        poses = [(p_l, _slerp(Rp, Rs, t)) for t in np.linspace(0, 1, 4)[1:]]
        poses += [(E + dls * s_, Rs) for s_ in np.arange(s0 + 0.002, s_g + 1e-9, 0.002)]
        qs = self._pose_chain_open(poses)
        S.mark("T10K: slide the open hand out along the raised string to the 75 mm lead")
        rows = []
        for j, q in enumerate(qs):
            S.run_path([S.q_cmd, q], 0.2, "T10K: slide (open, the lower finger carries the string)", settle=0.0)
            if j % 10 == 9 or j == len(qs) - 1:
                S.arc_window = 0.40
                try:
                    a_, dd = S.arc_from_tip(S.pad())
                finally:
                    S.arc_window = None
                rows.append({"j": j, "string_to_pad_mm": round(float(dd) * 1000, 2), "lead_here_mm": round(float(a_) * 1000, 1)})
                if dd > 0.004:
                    r["slide"] = rows
                    raise Failure(f"T10K: the string left the open fingers during the slide ({dd * 1000:.1f} mm)")
        r["slide"] = rows
        self.keep_clamp = True                                    # clamp B keeps M09 (as T10R)
        r["grasp"] = self._grasp_following(S.pad().copy(), "T10K: grasp at the lead (clamp B keeps M09)")
        r["grip_behind_tip_mm"] = round(self.grip_point_arc() * 1000, 1)
        r["routing"] = self._routing()
        r["clamp_B_closed"] = bool(S.closed["B"])
        return r

    def _pose_chain_open(self, poses):
        P, q, qs = self.P, self.S.q_cmd.copy(), []
        for k, (p, Rm) in enumerate(poses):
            q2, pe, ae = P.arm.solve(q, p, Rm, iters=300)
            if not P.arm.good(pe, ae) or np.max(np.abs(q2 - q)) > 0.3:
                raise Failure(f"planner: IK refused at slide pose {k} of {len(poses)}")
            if not self._solid_free_q(q2, OPEN):
                raise Failure(f"planner: the open hand would touch a solid at slide pose {k} of {len(poses)}")
            qs.append(q2)
            q = q2
        return qs

    def t10r(self):
        if self._holding():
            self._prep_t("T10R", ("M09-head", "M09-throat"), True, True)
            self.partial["skipped"] = "T10K already holds end B at the lead (clamp B keeps M09)"
            self.partial["grip_behind_tip_mm"] = round(self.grip_point_arc() * 1000, 1)
            return self.partial
        return super().t10r()

    # ---- routing of the real tail vs both throat arms and the handle --------------------------------------
    def _arm_x(self, y):
        return self._arm_L_x(y)                       # the arms are symmetric about x = 0 (arm_wrap_probe rows)

    def _routing(self):
        """Tail (M09-throat -> the fingers; the whole free tail if the Panda does not hold): wherever it is beside / outside
        a throat arm (|x| >= arm - 2 mm, y 205-295) or over the handle (y >= 297 mm, |x| <= 12 mm) it must be ABOVE that
        solid's top. Held end (the fingers -> end B; C10 try 6: it folded down in FRONT of the handle's end face, y 296.5):
        it must never be UNDER an arm or the handle (z below the bottom there) - only that can hook it."""
        S = self.S
        pts = S.string_points("A")
        a9, _ = S.arc_from_A(np.asarray(self.h["M09-throat"]["entry"]))
        n = len(pts)
        i9 = int(round(n - 1 - a9 / 0.005))
        i_f = int(round(self.grip_point_arc() / 0.005)) if self._holding() else 0
        worst, bad, lead_bad = (1.0, None), [], []
        for i in range(0, max(i9, 0)):
            x, y, z = pts[i]
            in_arm = 0.205 <= y <= 0.295 and abs(x) >= self._arm_x(y) - 0.002
            in_handle = y >= 0.297 and abs(x) <= 0.012
            if not (in_arm or in_handle):
                continue
            if i >= i_f:                                         # tail
                c = float(z - 0.000625 - (self.ARM_TOP if in_arm else HANDLE_TOP))
                if c < worst[0]:
                    worst = (c, i)
                if c < 0:
                    bad.append(i)
            elif z + 0.000625 < self.ARM_BOTTOM - 0.0005 and (in_handle or in_arm):    # held end under a solid
                lead_bad.append(i)
        return {"pieces_below_an_arm_or_handle_top": len(bad) + len(lead_bad), "tail_bad": bad[:3], "held_end_under": lead_bad[:3],
                "held_end_pieces": i_f,
                "min_height_over_arm_or_handle_mm": None if worst[1] is None else round(worst[0] * 1000, 1)}

    # ---- T10M': the corrected carry ------------------------------------------------------------------------
    def t10m(self):
        S = self.S
        self._prep_t("T10M", ("M10-throat", "M10-head"), True, True)
        r = self.partial

        def go():
            if not self._holding():
                raise Failure("T10M': the Panda must hold end B")
            if S.closed["A"]:
                raise Failure("T10M': clamp A must wait open at M10-throat")
            E, u, L, ut, C = self._line()
            lead = self.grip_point_arc()
            rotT, _ = self._rl_rot(ut, self.ROLL)
            pre = self._pad_for(-R.PRE, lead)
            r.update({"line": {"down_deg": self.TV, "side_deg": self.TH, "roll_deg": self.ROLL}, "lead_mm": round(lead * 1000, 1),
                      "budget_before": self._budget(), "routing_before": self._routing()})
            if r["routing_before"]["pieces_below_an_arm_or_handle_top"]:
                raise Failure(f"T10M': the tail already runs below an arm / the handle: {r['routing_before']}")
            # C10 try 7: the held end hangs straight down in FRONT of the handle's throat-end bridge (to z ~997); moving back
            # and up at once swung its tip under the bridge. First lift straight up, slowly, until the held end's lowest
            # point is PRELIFT_CLEAR above the bridge top (string drawn through the unclamped M09 as needed).
            pts = S.string_points("A")
            i_f = int(round(self.grip_point_arc() / 0.005))
            zlow = float(pts[:max(i_f, 1), 2].min())
            lift = min(PRELIFT_MAX, max(0.0, HANDLE_TOP + PRELIFT_CLEAR - zlow))
            r["prelift_mm"] = round(lift * 1000, 1)
            if lift > 0.001:
                pA = S.pad().copy()
                RA = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
                qs = self._pose_chain([(pA + np.array([0, 0, lift * t_]), RA) for t_ in np.linspace(0, 1, max(2, int(lift / 0.002)) + 1)[1:]])
                S.mark("T10M': lift the held end straight up, clear of the handle bridge (slow)")
                for q in qs:
                    S.run_path([S.q_cmd, q], 0.4, "T10M': pre-lift (held end up along the bridge face)", settle=0.0)
                S.wait(1.0, "T10M': pre-lift: the held end settles")
                pts = S.string_points("A")
                r["after_prelift"] = {"held_end_lowest_z_mm": round(float(pts[:max(i_f, 1), 2].min()) * 1000, 1), "routing": self._routing()}
                print("    T10M' prelift " + json.dumps(r["after_prelift"], default=float), flush=True)
                if r["after_prelift"]["routing"]["pieces_below_an_arm_or_handle_top"]:
                    raise Failure(f"T10M': after the pre-lift the string is below / under a solid {r['after_prelift']} - the Panda holds")
            # C10 try 8: turning the hand with only ~95-110 mm of tail bent it hard at M09-throat's inner exit (0.688 mm).
            # Draw slack first: move out along the tail (high, above the handle) until the pad is DRAW_TO from M09-throat;
            # the string comes through the unclamped M09 from the head loop; the later legs bring the hand back -> slack.
            M9 = np.asarray(self.h["M09-throat"]["entry"])
            pB = S.pad().copy()
            dB = float(np.linalg.norm(pB - M9))
            if DRAW_TO > dB + 0.002:
                RB = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
                u_ = (pB - M9) / dB
                dd = DRAW_TO - dB
                qs = self._pose_chain([(pB + u_ * dd * t_, RB) for t_ in np.linspace(0, 1, max(2, int(dd / 0.002)) + 1)[1:]])
                S.mark("T10M': draw slack - out along the tail (string through the unclamped M09)")
                t9 = float(S.arc_from_tip(M9)[0])
                for q in qs:
                    S.run_path([S.q_cmd, q], 0.4, "T10M': draw slack along the tail", settle=0.0)
                S.wait(0.5, "T10M': draw slack: hold")
                r["slack_draw"] = {"pad_to_M09_mm": [round(dB * 1000, 1), round(float(np.linalg.norm(S.pad() - M9)) * 1000, 1)],
                                   "string_drawn_through_M09_mm": round((float(S.arc_from_tip(M9)[0]) - t9) * 1000, 1),
                                   "routing": self._routing()}
                print("    T10M' draw " + json.dumps(r["slack_draw"], default=float), flush=True)
                if r["slack_draw"]["routing"]["pieces_below_an_arm_or_handle_top"]:
                    raise Failure(f"T10M': routing after the slack draw {r['slack_draw']} - the Panda holds")
            p0 = S.pad().copy()
            R0 = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
            dl = (p0 - M9) / np.linalg.norm(p0 - M9)
            W1 = p0 - dl * BACK + np.array([0, 0, LIFT])
            W2 = pre + np.array([0, 0, ABOVE])
            legs = [("back toward M09-throat along the tail, up (slack)", p0, W1, R0, R0),
                    ("over to above the M10 entry pose", W1, W2, R0, R0),
                    ("turn the hand above M10-throat", W2, W2, R0, rotT),
                    ("lower onto the entry line", W2, pre, rotT, rotT)]
            d0 = float(np.linalg.norm(p0 - M9))
            dmax, rows = 0.0, []
            for name, a_, b_, Ra, Rb in legs:
                if Ra is Rb:
                    n_ = max(2, int(np.linalg.norm(b_ - a_) / 0.002))
                    poses = [(a_ + (b_ - a_) * t_, Ra) for t_ in np.linspace(0, 1, n_)[1:]]
                else:
                    ang = math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))
                    poses = [(a_, _slerp(Ra, Rb, t_)) for t_ in np.linspace(0, 1, max(2, int(ang / 3)))[1:]]
                qs = self._pose_chain(poses)
                S.mark(f"T10M': {name}")
                for q in qs:
                    S.run_path([S.q_cmd, q], 0.2, f"T10M': {name}", settle=0.0)
                    dmax = max(dmax, float(np.linalg.norm(S.pad() - M9)))
                S.wait(0.3, f"T10M': {name}: settle")
                rt = self._routing()
                rows.append({"leg": name, "routing": rt, "pad_to_M09_mm": round(float(np.linalg.norm(S.pad() - M9)) * 1000, 1)})
                print(f"    T10M' {json.dumps(rows[-1])}", flush=True)
                if rt["pieces_below_an_arm_or_handle_top"]:
                    r["legs"] = rows
                    raise Failure(f"T10M': routing check after '{name}': the tail runs below an arm / the handle {rt} - "
                                  f"stopped, the Panda holds end B")
            r.update({"legs": rows, "pad_to_M09_throat_start_max_mm": [round(d0 * 1000, 1), round(dmax * 1000, 1)]})
            self.rot = rotT
            S.wait(1.0, "T10M': hold in front of M10-throat (the held string settles)")
            r["after_carry"] = self._aim_state()
            r["crossings_left_arm"] = self._crossings_tail()
            self.notes["m10_line"] = {"tv": self.TV, "th": self.TH, "roll": self.ROLL, "rot": np.asarray(self.rot).tolist()}
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def _crossings_tail(self):
        """Crossings of the tail (M09-throat -> end B) with both arm lines (y 205-295): over / under."""
        S = self.S
        pts = S.string_points("A")
        a9, _ = S.arc_from_A(np.asarray(self.h["M09-throat"]["entry"]))
        i9 = int(round(len(pts) - 1 - a9 / 0.005))
        out = []
        for side in (1, -1):
            for i in range(0, max(i9, 1)):
                a, b = pts[i], pts[i + 1]
                if not (0.205 <= a[1] <= 0.295):
                    continue
                fa, fb = side * a[0] - self._arm_x(a[1]), side * b[0] - self._arm_x(b[1])
                if fa * fb < 0:
                    t_ = fa / (fa - fb)
                    z = float(a[2] + (b[2] - a[2]) * t_)
                    out.append({"arm": "left" if side > 0 else "right", "piece": i, "z_mm": round(z * 1000, 1),
                                "kind": "over" if z > self.ARM_TOP + 0.000625 else "under" if z < self.ARM_BOTTOM - 0.000625 else "through?"})
        return out


def prepare_load_dir():
    LOAD.mkdir(parents=True, exist_ok=True)
    for a in ("after_S9E.pkl", "frames_after_S9E.npz"):
        if (R.SRC / a).exists() and not (LOAD / a).exists():
            shutil.copy2(R.SRC / a, LOAD / a)                    # copies; the validated originals are only read


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="T10A")
    ap.add_argument("--to", dest="stop", default="T10B")
    ap.add_argument("--load-dir", default=str(LOAD))
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    t0 = time.time()
    prepare_load_dir()
    OUT.mkdir(exist_ok=True)
    run = M10Route(a.load_dir, OUT, a.tag)
    res = run.run(a.start, a.stop, TT.TM.START)
    print(json.dumps(res, indent=1, default=float)[:4000])
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
