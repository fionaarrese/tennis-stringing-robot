r"""
six_run.py - the six central mains of the Wilson Blade 98 16x19 (M08, M07, M06 with end A; M09, M10, M11
with end B) on the TF7000, with ONE continuous string. Extends four_mains/fc_run.py (its steps are reused
unchanged; nothing in four_mains/ is modified).

    .venv\Scripts\python.exe six_mains\six_run.py                    (whole sequence, from the settled start)
    .venv\Scripts\python.exe six_mains\six_run.py --from A17         (continue from the state saved before A17)

Order (Wilson: start at the head with the two centre mains, each side outward):
  B1-B3, A1-A16, B4-B14   as the four-main run (M08, M07 with end A; M09, M10 with end B)
  B15  CHANGED: takes the slack out of the 2nd throat loop only. The four-main B15 also pulled the whole
       middle of the string (the head link, our reserve) out through M10-head; here the reserve must stay
       in the middle, because M06 and M11 are made from it.
  B16  release and check the four mains
  K6   clamp B (end A's clamp since step C) opens, leaves M07 and waits open inside M06-head
  A17-A25  end A: M06 (head -> throat), the second-main steps of milestone 2 mirrored to the head side:
       pull more string out of M07-head, carry it around to M06-head, insert past clamp B, release (clamp B
       holds), regrasp beyond the clamp, pull across M06, insert through M06-throat; then (A24) clamp B moves
       back onto M07 and the robot pulls end A out of M06-throat until the new head loop M07-M06 is snug
  K11  clamp B opens, leaves M07 and waits open inside M11-head
  B17-B25  end B: M11 the same way (clamp A, on M10 since step C, opens while string is drawn through M10
       and closes on M10 for the snug in B24)

Where the unused string is (and why): in the MIDDLE of the string, as one big, gently curved loop on the
head tray (the head link M08-head -> M09-head), exactly as in the four-main run. Both string ends stay
short and are always held by the robot or a clamp. A new main draws its string from this reserve through
the mains already installed. Feasibility test (c) (sixteen_mains/feasibility) showed why the reserve must
not be a free trailing tail: a coiled spare springs open (~1.5 N) far more than table friction can hold
(~0.01 N), and a free end slid back 50-84 mm/s. A big loop held at both ends has almost no spring.

Settings: noslip 10 (stops loop creep, review_2026-11-01.md), Newton solver, 1 ms; B4/B12/A21/B21 regrasp
12 mm beyond the clamp jaws (validated in the B4 fix test).
"""
import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "four_mains"))
import scene_fc  # noqa: E402

CKPT, RESULTS = HERE / "checkpoints", HERE / "results"
STRING_M = 3.30                 # see README "string length"
TRAY_LEN = 1.60                 # longer tray for the longer reserve loop (four_mains: 1.25 m)
TRAY_HALF_W = 0.34              # wider (four_mains: 0.30): the relaxed 3.3 m loop spreads to +-0.305 m (settle test)


GUIDE_Y = (0.090, 0.400)        # feed guide from / to this far out from the head holes (four_mains: 0.062-0.182,
                                # dropped at step G). Here it STAYS up: see SixRun.g_keep_guide
LEG = 0.400                     # straight start legs in the guide (four_mains: 0.175)


def configure(length=STRING_M, tray_len=TRAY_LEN, noslip=10, tray_half_w=TRAY_HALF_W, guide=GUIDE_Y, leg=LEG):
    scene_fc.GUIDE_Y = guide
    scene_fc.LEG = leg
    scene_fc.L_TOT = length
    scene_fc.TRAY_LEN = tray_len
    scene_fc.TRAY_HALF_W = tray_half_w
    scene_fc.NOSLIP_ITERATIONS = noslip
    scene_fc.SOLVER = "newton"


configure()
import fc_run  # noqa: E402
import two_mains_run as tm  # noqa: E402
import main_string_run as m1  # noqa: E402
from fc_run import A15_SNUG_FORCE, FCRun, B_INSIDE_PAST_CLAMP  # noqa: E402
from main_string_run import APPROACH_SPEED, CLOSED_PLAN, OPEN, PULL_SPEED, WALL_CLEAR  # noqa: E402
from ms_core import Failure, pinch_rot  # noqa: E402
from scene_fc import _clamp_spot, hole_world  # noqa: E402
from tf7000 import JAW  # noqa: E402

fc_run.REGRASP_BEYOND_JAW = 0.012      # validated fix of the B4 crush with noslip (results/review_2026-11-01.md)
HOLES12 = ["M06-throat", "M06-head", "M07-head", "M07-throat", "M08-throat", "M08-head",
           "M09-head", "M09-throat", "M10-throat", "M10-head", "M11-head", "M11-throat"]
HEAD_PULL_FLAT = 0.040     # A17/B17: flat pull out of the head hole (the tray starts 58 mm out; fingertips
                           # reach 3 mm below the string, the tray top is 0.7 mm below it)
END_OUT_TARGET = 0.030     # A23/B23: push the end 30 mm out of the throat hole (four-main: 15 mm), so that it
                           # can be grasped outside for the head-loop snug
SNUG_GRASP_OUT = 0.008     # A24/B24: grasp the end this far outside the throat hole (6 mm: hand hits the frame)
SNUG_MAX_PULL = 0.15       # A24/B24: per grip
HEAD_CLAMP_FROM_WALL = 0.011
A10_SLIDE_BACK = 0.015    # A10: slide back along the string between strokes (milestone 2: 15 mm; --a10-slide-back)
A10_FOLLOW_STRING = False  # A10: once the end is in the hole, push from the string's own height instead of moving
                           # the grip onto the hole axis first (--a10-follow)
A8_REGRIP = 0.047          # A8: regrip this far behind the tip (milestone 2: 32 mm), so that ONE push carries the end
                           # 12.3 mm through M07-throat + 30 mm inside (no release/regrasp in the hole; README run 8)
A8_PULL_OUT_UP = 0.125     # A8: diagonal pull out of M08-throat (milestone 2: 100 mm). +25 mm because of the 47 mm
                           # regrip: A9 ends 15 mm farther out, and string that A8 does not supply is dragged through
                           # M08 during the carry, under tension, which crushed it into the fingers (runs 3 and 8)
GRIP_CRUSH_N = 300.0       # after every step: a finger-string contact force above this (10 x the 30 N grip) or a
                           # finger past fully closed means the string is jammed in the fingertips -> the step fails
OVERLAP_LIMIT = 0.000625   # string-frame overlap (the string radius), so far checked only inside the push loops


def check_step_overlap(S, name):
    """After every step (2026-11-03): the deepest string-frame overlap of the WHOLE step must stay within the
    0.625 mm limit. Before, it was checked only inside the push loops, so a step such as test_clamp_m07's A11
    logged 'ok' with 3.9 mm."""
    if S.max_pen["value"] < -OVERLAP_LIMIT:
        raise Failure(f"{name}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm "
                      f"(limit {OVERLAP_LIMIT * 1000:.3f} mm) at t = {S.max_pen.get('t')} s, during '{S.max_pen.get('where')}'")


# ---------------------------------------------------------------------------------------------------
# start shape: a long "racetrack" loop on the tray (the four-main round loop would not fit for 3.3 m)
# ---------------------------------------------------------------------------------------------------
def racetrack_points(lane=0.22):
    from string_model import resample
    hA, hB = hole_world("M08-head"), hole_world("M09-head")
    out = -hA["dir"]
    side = np.cross([0, 0, 1.0], out)
    c0 = (hA["entry"] + hB["entry"]) / 2
    xA = float((hA["entry"] - c0) @ side)
    sA = np.sign(xA)
    y0 = -(scene_fc.TIP_OUT + scene_fc.LEG)

    def bez(P0, P1, P2, P3, n=60):
        return [(1 - t) ** 3 * P0 + 3 * (1 - t) ** 2 * t * P1 + 3 * (1 - t) * t ** 2 * P2 + t ** 3 * P3
                for t in np.linspace(0, 1, n)]

    b = np.array(bez(np.array([xA, y0]), np.array([xA, y0 - 0.12]), np.array([sA * lane, y0 - 0.13]),
                     np.array([sA * lane, y0 - 0.25])))
    lb = float(np.linalg.norm(np.diff(b, axis=0), axis=1).sum())
    straight = (scene_fc.L_TOT - 2 * scene_fc.LEG - 2 * lb - math.pi * lane) / 2
    vf = y0 - 0.25 - straight
    arc = [np.array([sA * lane * math.cos(a), vf - lane * math.sin(a)]) for a in np.linspace(0, math.pi, 80)]
    half = [np.array([xA, -scene_fc.TIP_OUT])] + list(b) + [np.array([sA * lane, vf])]
    p2 = np.array(half + arc[1:-1] + [q * [-1, 1] for q in half[::-1]])
    path = np.array([c0 + side * u + (-out) * v for u, v in p2])
    path[:, 2] = scene_fc.ZR
    path = path[::-1]                                    # tail (end B) first
    pts = resample(path, scene_fc.SEG)
    n = scene_fc.n_seg()
    if len(pts) < n + 1:
        pts = np.vstack([pts, path[-1]])
    return pts[:n + 1]


scene_fc.start_shape_points = racetrack_points


# ---------------------------------------------------------------------------------------------------
class SixRun(FCRun):
    def __init__(self, load_dir=CKPT, save_dir=CKPT, tag=""):
        super().__init__(load_dir, save_dir, tag)
        self.h.update({n: hole_world(n) for n in HOLES12})
        self._only_loop = None

    # ---- measurements ----------------------------------------------------------------------------------
    def all_loops(self):
        loops = {"throat_loop_M08_M07": self.throat_loop("M08", "M07"), "head_link_M08_M09": self.head_link(),
                 "throat_loop_M09_M10": self.throat_loop("M09", "M10"),
                 "head_loop_M07_M06": self._outside_loop(self.h["M07-head"], self.h["M06-head"]),
                 "head_loop_M10_M11": self._outside_loop(self.h["M10-head"], self.h["M11-head"])}
        if self._only_loop:
            return {self._only_loop: loops[self._only_loop]}
        return {k: v for k, v in loops.items() if "note" not in v}       # (loops not yet made are left out)

    def hole_order(self, names=None):
        return super().hole_order(names or HOLES12)

    def out_of(self, hole):
        """How far the working end sticks out of `hole` (along the hole axis, outward)."""
        h = self.h[hole]
        return float((self.S.tip() - h["entry"]) @ -h["dir"])

    # ---- extra validation after every step: the grip must not be crushed, overlap within the limit ------
    # (used by SixRun.step below. Until 2026-11-03 this was a second `def step` that the later one silently
    # replaced, so the grip-crush check never ran in any six-main run or test before that date.)
    def _checked(self, name, fn):
        def checked():
            r = fn()
            self.check_grip_not_crushed(name)
            check_step_overlap(self.S, name)
            return r
        return checked

    def check_grip_not_crushed(self, name):
        """Runs 3 and 8: during A9's carry the string was pulled sideways INTO the fingertips (contact force 59 kN,
        fingers 0.24 mm past fully closed). The later steps then looked clean only because the string was locked
        solid in the hand, and in A11 the hand could not let go and lifted the string out of the hole. A real
        30 N gripper cannot do this; it is a contact-model failure, so it must stop the run."""
        S, m, d = self.S, self.S.model, self.S.data
        q = [float(d.qpos[m.jnt_qposadr[m.joint(f"finger_joint{i}").id]]) for i in (1, 2)]
        fing = S.finger_geoms["left"] | S.finger_geoms["right"]
        f6, fmax = np.zeros(6), 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in fing and c.geom2 in S.string_geoms) or (c.geom2 in fing and c.geom1 in S.string_geoms):
                mujoco.mj_contactForce(m, d, i, f6)
                fmax = max(fmax, float(f6[0]))
        if min(q) < -0.00005 or fmax > GRIP_CRUSH_N:
            raise Failure(f"{name}: the string is jammed in the fingertips (finger joints {[round(x * 1000, 2) for x in q]} mm, "
                          f"finger-string contact {fmax:.0f} N; real grip 30 N)")

    # ---- step A8: pull string out of M08-throat ------------------------------------------------------
    def s8(self):
        """Milestone 2's step 8; the diagonal pull length is A8_PULL_OUT_UP.
        Tried (run 3, 2026-11-02): 80 mm instead of 100 mm, to make the M08-M07 throat loop smaller for A10. It
        did not: A9's carry ends at a fixed spot in front of M07-throat, so the missing ~25 mm was dragged through
        M08 during the carry, under tension (loop 182 mm, more than run 2c's 171 mm). That tension pressed the
        string 0.94 mm into the frame and pulled it sideways into the fingertips (71 kN contact, fingers jammed
        shut), so in A10 the hand could not let go. Back to 100 mm (as milestone 2 and the four-main run)."""
        old = tm.PULL_OUT_UP, tm.M07_GRIP
        tm.PULL_OUT_UP, tm.M07_GRIP = A8_PULL_OUT_UP, A8_REGRIP
        try:
            r = super().s8()
        finally:
            tm.PULL_OUT_UP, tm.M07_GRIP = old
        r["diagonal_pull_mm"], r["regrip_behind_tip_wanted_mm"] = round(A8_PULL_OUT_UP * 1000), round(A8_REGRIP * 1000)
        return r

    # ---- step A10 with the four-main B10 insertion method ------------------------------------------------
    def s10_on_axis(self):
        """(Tried, failed: see README.) Milestone 2's step 10 (insert into M07-throat) with the stroke method of the four-main B10
        (push_until_on_axis: before every stroke the gripped string is moved onto the hole axis and pushed
        along it). First six-main run 2: the old strokes pushed a regrasped string lying above the axis into
        the upper edge of M07-throat (3.4 mm overlap, finger pinched it against the frame, the string sprang
        127 mm out of the grip) - the same failure the four-main attempt 4 had at M10-throat."""
        self.use_clamp = True
        target = self.head["length"] + m1.INSIDE_EXPOSED
        strokes = self.push_until_on_axis(self.head, target, "insert into M07-throat")
        return {"strokes": strokes, "tip_inside_racket_mm": round((self.tip_progress() - self.head["length"]) * 1000, 1),
                "loop": self.loop_info()}

    def s10(self):
        """Milestone 2's step 10 (insert into M07-throat, short strokes) with one change, from the six-main
        attempts (README): before each stroke the string is lined up with the hole -
          * while the end is still OUTSIDE the hole: the end is aimed at the hole (as step A9 does);
          * once the end is IN the hole: the gripped string is moved onto the hole axis (as four-main B10).
        Run 2 (milestone-2 strokes, no lining up): push 1 fine, push 2 drove a regrasped string lying above the
        axis into the hole edge. Moving the grip onto the axis while the end was still outside (B10 rule only)
        moved the end 2.6 mm off the hole instead."""
        S, h = self.S, self.head
        u = h["dir"]
        self.use_clamp = True
        target = h["length"] + m1.INSIDE_EXPOSED
        limit = h["entry"] - u * WALL_CLEAR
        r = self.partial
        strokes = r.setdefault("strokes", [])
        r["slide_back_mm"], r["follow_string_height"] = round(A10_SLIDE_BACK * 1000, 1), A10_FOLLOW_STRING
        for k in range(16):
            st = {}
            push_to = limit
            if self.tip_progress() < 0.002:
                corr = []
                for _ in range(3):
                    off = S.tip() - h["entry"]
                    off -= u * (off @ u)
                    corr.append(round(float(np.linalg.norm(off)) * 1000, 2))
                    if np.linalg.norm(off) < 0.0003:
                        break
                    self.line(S.pad() - off, CLOSED_PLAN, "insert into M07-throat: aim the end at the hole", APPROACH_SPEED / 2)
                    S.wait(0.3, "hold")
                st["aim_offsets_mm"] = corr
            else:
                p = S.pad()
                on_axis = h["entry"] + u * float((p - h["entry"]) @ u)
                st["grip_off_axis_before_mm"] = round(float(np.linalg.norm(p - on_axis)) * 1000, 2)
                st["grip_off_axis_xyz_mm"] = np.round((p - on_axis) * 1000, 2).tolist()
                if A10_FOLLOW_STRING:          # keep the grip where the string lies; push parallel to the hole axis
                    push_to = limit + (p - on_axis)
                elif st["grip_off_axis_before_mm"] > 0.3:
                    self.line(on_axis, CLOSED_PLAN, "insert into M07-throat: string onto the hole axis", APPROACH_SPEED / 2)
            arc0, tip0, pad0, pen0 = self.grip_point_arc(), S.tip(), S.pad(), S.max_pen["value"]
            S.mark(f"insert into M07-throat: push {k + 1}")
            self.line(push_to, CLOSED_PLAN, f"insert into M07-throat: push {k + 1}", m1.PUSH_SPEED)
            st.update({"pad_moved_mm": round(float((S.pad() - pad0) @ u) * 1000, 2),
                       "tip_moved_mm": round(float((S.tip() - tip0) @ u) * 1000, 2),
                       "slip_in_grip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3), "max_bend_deg": S.max_bend_deg()})
            strokes.append(st)
            if S.max_pen["value"] < min(pen0, -0.000625):
                raise Failure(f"insert into M07-throat: push {k + 1}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
            if st["tip_moved_mm"] < 0.6 * st["pad_moved_mm"]:
                raise Failure(f"insert into M07-throat: push {k + 1}: the string does not follow the hand (slips or buckles)")
            if self.tip_progress() >= target - 0.001:
                return {"strokes": strokes, "tip_inside_racket_mm": round((self.tip_progress() - h["length"]) * 1000, 1),
                        "loop": self.loop_info()}
            tip_before = S.tip()
            self.release("insert into M07-throat: release")
            self.line(S.pad() - u * A10_SLIDE_BACK, OPEN, "insert into M07-throat: slide back along the string (open)", APPROACH_SPEED)
            st["string_off_pad_centre_before_regrasp_mm"] = self.centre_open_fingers_on_string("insert into M07-throat")
            g = self.grasp("insert into M07-throat: regrasp")
            st["string_moved_while_not_held_mm"] = round(float((S.tip() - tip_before) @ u) * 1000, 2)
            st["regrasp_force_N"] = g["finger_force_N"]
        raise Failure("insert into M07-throat: target not reached after 16 pushes")

    def centre_open_fingers_on_string(self, label):
        """Before a regrasp: move the OPEN hand (sideways / up-down only, not along the string) so that the
        grip-pad centre is on the string where it really is now. Run 2c diagnosis (results/diag_a10_pull100.json):
        when the hand let go, the throat loop lifted the string ~4 mm, and the regrasp caught it 3.6-4.5 mm above
        the pad centre, on the thin face above the 6 mm pad. During the next push it slid down onto the pad edge
        and popped through the grip (fingers snapped shut for a few ms, a solver force spike of 58 kN where the
        real hand can only squeeze 30 N), and that kick pressed the string 0.86 mm into the M07-throat rim.
        A real robot would see (camera) or feel the string before closing; here the measured string is used."""
        S = self.S
        u = self.fwd
        s, _ = S.arc_from_tip(S.pad())
        off = S.point_at_distance_from_tip(s) - S.pad()
        off -= u * (off @ u)
        d = round(float(np.linalg.norm(off)) * 1000, 2)
        self.partial.setdefault("regrasp_offsets_xyz_mm", []).append(np.round(off * 1000, 2).tolist())
        if d > 0.3:
            self.line(S.pad() + off, OPEN, f"{label}: open fingers onto the string", APPROACH_SPEED / 2)
        return d

    # ---- step G: the guide stays ----------------------------------------------------------------------
    def g_keep_guide(self):
        """The four-main run dropped the start guide here. With the 3.3 m string the reserve on the tray relaxes
        into a wide teardrop (+-0.3 m), and pulling M08 then drew the string into M08-head diagonally (up to
        ~40 deg): the string pressed into the hole wall (3.2 mm overlap without noslip; jammed with noslip, and
        the pull tore it out of the fingers; first six-main run, step A5). Like a stringer who feeds the string
        straight into the hole, the guide stays: its frictionless walls (0.09-0.40 m out) keep both legs of the
        reserve on the hole axes, so string is always drawn straight. It starts 90 mm out so that the robot's
        motions just outside the head (A15: 35 mm out, 10 deg up) pass above it."""
        return {"guide": "stays up", "guide_from_to_mm": [round(x * 1000) for x in scene_fc.GUIDE_Y],
                "head_link": self.head_link()}

    # ---- B15 for six mains -----------------------------------------------------------------------------
    def b15s(self):
        """As the four-main B15 (draw M10 toward M10-head, force-limited, clamp then holds M10), but the
        stop test watches ONLY the 2nd throat loop: once it is snug, drawing on would empty the head link
        (the reserve for M06 and M11) out through M10-head."""
        S = self.S
        r = self.partial
        self.release("release the M10 string (the clamp holds M10)")
        self.line(S.pad() + [0, 0, 0.05], OPEN, "lift", APPROACH_SPEED)
        r["loops_before"] = self.all_loops()
        self._only_loop = "throat_loop_M09_M10"
        try:
            self.draw_toward_head("M10", r, max_grips=6, stop_force=A15_SNUG_FORCE)
        finally:
            self._only_loop = None
        S.clamp(True, "clamp closes on M10")
        self.keep_clamp = True
        self._relax_and_leave(r)
        r["all_loops_after"] = self.all_loops()
        r["end_B_out_of_M10_head_mm"] = round(self.out_of("M10-head") * 1000, 1)
        self.use("M10-throat", "M10-head")
        return r

    # ---- clamp moves -----------------------------------------------------------------------------------
    def _clamp_to(self, key, hole, from_wall, close=False, center=False):
        S = self.S
        S.active = key
        r = {}
        if S.closed[key]:
            S.clamp(False, f"clamp {key} opens")
        r.update(self.move_clamp(key, _clamp_spot(hole, from_wall), hole, center_on_string=center))
        if close:
            S.clamp(True, f"clamp {key} closes on {hole[:3]}")
            r[f"clamp_{key}_squeeze_N"] = S.clamp_string_force()
        return r

    def k6(self):
        """Clamp B (end A's clamp since step C) leaves M07 and waits, open, 11 mm inside M06-head. M07 is then
        held only by friction (noslip), so that string can be drawn through it for M06."""
        self.set_side("A")
        r = self._clamp_to("B", "M06-head", HEAD_CLAMP_FROM_WALL)
        self.S.active = "B"
        self.use_clamp, self.keep_clamp = False, False
        r["loops"] = self.all_loops()
        return r

    def k11(self):
        """Clamp B leaves M07 and waits, open, 11 mm inside M11-head; it now serves end B (clamp A stays on M10)."""
        self.set_side("B")
        r = self._clamp_to("B", "M11-head", HEAD_CLAMP_FROM_WALL)
        self.clamp_of["B"] = "B"
        self.S.active = "B"
        self.use_clamp, self.keep_clamp = False, False
        r["loops"] = self.all_loops()
        return r

    # ---- generic second-main steps (milestone 2's A8-A16, mirrored to the head) -------------------------
    def pull_out_more(self, first, second):
        """As step A8/B8 at a HEAD hole: pull more string out of `second` for the new head loop (the string
        comes through the installed mains from the reserve in the middle), then regrip 32 mm behind the end."""
        S = self.S
        self.use(first, second)
        r = {"end_out_before_mm": round(self.out_of(second) * 1000, 1)}
        mid0 = S.arc_from_A(self.h["M08-head"]["entry"])[0]
        S.start_grip_track(self.fwd)
        try:
            if self.out_of(second) < 0.15:
                want = self.throat["entry"] + self.fwd * (WALL_CLEAR + 0.002)
                r.update(self.grasp_string_near(want, f"grasp the string outside {second}"))
                a0 = self.grip_point_arc()
                S.mark(f"pull string out of {second}")
                self.line(S.pad() + self.fwd * HEAD_PULL_FLAT, CLOSED_PLAN, f"pull string out of {second}", PULL_SPEED)
                r["slip_flat_mm"] = round(abs(self.grip_point_arc() - a0) * 1000, 3)
                self.release("release to regrip")
                self.line(S.pad() + [0, 0, 0.03], OPEN, "lift", APPROACH_SPEED)
            g = self.grasp_string_near(S.point_at_distance_from_tip(tm.M07_GRIP), "regrip farther from the end")
            r["regrip_force_N"] = g["finger_force_N"]
            up = math.radians(tm.PULL_OUT_UP_DEG)
            d = self.fwd * math.cos(up) + np.array([0, 0, math.sin(up)])
            a1 = self.grip_point_arc()
            self.line(S.pad() + d * tm.PULL_OUT_UP, CLOSED_PLAN, f"pull string out of {second} (up)", PULL_SPEED)
            r["slip_up_mm"] = round(abs(self.grip_point_arc() - a1) * 1000, 3)
        finally:
            r["grip_during_pulls"] = S.stop_grip_track()
        r["end_out_after_mm"] = round(self.out_of(second) * 1000, 1)
        r["string_drawn_from_the_middle_reserve_mm"] = round((S.arc_from_A(self.h["M08-head"]["entry"])[0] - mid0) * 1000, 1) \
            if self.side == "A" else None
        r["loops"] = self.all_loops()
        r["max_bend_deg"] = S.max_bend_deg()
        return r

    def carry_to(self, hole, nxt_second):
        """As step A9/B9: carry the end around (hand turns 180 deg) to just outside `hole`, aimed at it."""
        S = self.S
        h = self.h[hole]
        f = h["dir"]
        lead = self.grip_point_arc()
        pre = h["entry"] - f * (lead + tm.PRE_GAP)
        S.mark(f"carry the end around to {hole}")
        self.use(hole, nxt_second)
        self.goto(pre + np.array([0, 0, 0.05]), CLOSED_PLAN, "carry the end around (hand turns 180 deg)")
        self.line(pre, CLOSED_PLAN, f"lower the end in front of {hole}", APPROACH_SPEED)
        S.wait(0.5, f"hold in front of {hole}")
        corr = []
        for _ in range(2):
            off = S.tip() - h["entry"]
            off -= f * (off @ f)
            corr.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < 0.0003:
                break
            self.line(S.pad() - off, CLOSED_PLAN, "aim the end at the hole", APPROACH_SPEED)
            S.wait(0.3, f"hold in front of {hole}")
        off = S.tip() - h["entry"]
        return {"grip_point_from_end_mm": round(lead * 1000, 1), "aim_offsets_before_correction_mm": corr,
                "end_in_front_of_hole_mm": round(float(-(off @ f)) * 1000, 1),
                "end_off_hole_axis_mm": round(float(np.linalg.norm(off - f * (off @ f))) * 1000, 2),
                "loops": self.all_loops(), "max_bend_deg": S.max_bend_deg()}

    def insert_past_clamp(self):
        """As step B10: push strokes into the first hole until the end is 15 mm past the open clamp's jaws."""
        S = self.S
        self.use_clamp = True
        jc = S.jaw_center()
        past = float((jc - self.head["exit"]) @ self.fwd) + JAW[1] + B_INSIDE_PAST_CLAMP
        strokes = self.push_until_on_axis(self.head, self.head["length"] + past, f"insert into {self.first}")
        return {"strokes": strokes, "end_inside_racket_mm": round((self.tip_progress() - self.head["length"]) * 1000, 1),
                "clamp_jaws_from_inner_wall_mm": round(float((jc - self.head["exit"]) @ self.fwd) * 1000, 1)}

    def release_check(self):
        """As step B11: release (the clamp closes first), open wide, lift, watch 2 s."""
        self._release_wide_and_lift()
        p0 = self.tip_progress()
        self.S.wait(tm.STAY_WAIT, "string left alone")
        return {"end_moved_back_while_released_mm": round((p0 - self.tip_progress()) * 1000, 2),
                "clamp_squeeze_N": self.S.clamp_string_force(), "clamp": f"TF7000 clamp {self.S.active}",
                "end_inside_racket_mm": round((self.tip_progress() - self.head["length"]) * 1000, 1),
                f"string_in_{self.first}_max_offset_mm": self.through(self.first)}

    def regrasp_beyond_clamp(self):
        """As step B12 (12 mm beyond the jaws)."""
        c, d = self.S.jaw_center(), self.head["dir"]
        self.S.arc_window = 0.1
        try:
            r = self.grasp_string_near(c + d * (JAW[1] + fc_run.REGRASP_BEYOND_JAW), "regrasp inside, beyond the clamp")
        finally:
            self.S.arc_window = None
        r["end_ahead_of_fingers_mm"] = round(self.grip_point_arc() * 1000, 1)
        return r

    def pull_across_main(self):
        """As step A13/B13 (5 mm/s, force tracked): the new string comes through the first hole."""
        r = self.s13()
        r["loops"] = self.all_loops()
        return r

    def insert_second(self):
        """As step A14/B14, but the end is pushed 30 mm out (grasped outside for the snug)."""
        self.S.arc_window = 0.12
        old = tm.OUTSIDE_TARGET
        tm.OUTSIDE_TARGET = END_OUT_TARGET
        try:
            r = self.s14()
        finally:
            tm.OUTSIDE_TARGET = old
            self.S.arc_window = None
        r["loops"] = self.all_loops()
        return r

    def snug_head_loop(self, prev, cur, loop_name, prev_clamp, prev_clamp_moves):
        """Take the slack out of the new head loop (prev-head -> cur-head), like a stringer: the previous
        main is clamped, and the free end is pulled out of the new main's throat hole (slowly, 5 mm/s,
        force-limited at 1 N as A15/B15) until the loop is snug; then milestone 2's slow release.
          1 the robot lets go (the clamp on `cur` closes first)
          2 clamp `prev_clamp` closes on `prev` (moved there first if prev_clamp_moves), the clamp on `cur` opens
          3 grasp the end 8 mm outside cur-throat; pull out (flat 10 mm, then 35 deg up) until 1 N / snug
        """
        S = self.S
        r = self.partial
        cur_clamp = S.active
        self._release_wide_and_lift()
        r["end_out_of_throat_after_release_mm"] = round(self.out_of(f"{cur}-throat") * 1000, 1)
        r["loop_before"] = self.all_loops()[loop_name]
        if prev_clamp_moves:
            r.update(self._clamp_to(prev_clamp, f"{prev}-head", HEAD_CLAMP_FROM_WALL, close=True, center=True))
        else:
            S.active = prev_clamp
            S.clamp(True, f"clamp {prev_clamp} closes on {prev}")
            r[f"clamp_{prev_clamp}_squeeze_on_{prev}_N"] = S.clamp_string_force()
            S.active = cur_clamp
            S.clamp(False, f"clamp {cur_clamp} opens on {cur}")
        S.active = prev_clamp
        self.use_clamp, self.keep_clamp = False, True
        ht = self.h[f"{cur}-throat"]
        so = -ht["dir"]
        self.rot = pinch_rot(so)
        up = math.radians(tm.PULL_OUT_UP_DEG)
        dup = so * math.cos(up) + np.array([0, 0, math.sin(up)])
        rows, grips, stop = [], [], None
        S.start_grip_track(dup)
        try:
            for gi in range(3):
                g = self.grasp_string_near(ht["entry"] + so * SNUG_GRASP_OUT, f"grasp the end outside {cur}-throat")
                grips.append({"grip_force_N": g["finger_force_N"], "grip_point_from_end_mm": round(self.grip_point_arc() * 1000, 1)})
                pad0, arc0 = S.pad(), self.grip_point_arc()
                while True:
                    lp = self.all_loops()[loop_name]
                    f = float(S.grip_detail()["pull"] @ dup)
                    moved = float(np.linalg.norm(S.pad() - pad0))
                    rows.append({"grip": gi + 1, "pulled_mm": round(moved * 1000, 1), "pull_force_N": round(f, 3),
                                 "loop_mm": lp["length_mm"], "loop_reaches_out_mm": lp.get("reaches_out_mm")})
                    if f >= A15_SNUG_FORCE:
                        stop = f"pull force reached {A15_SNUG_FORCE} N"
                        break
                    if len(rows) > 6 and rows[-7]["grip"] == gi + 1 and rows[-7]["loop_mm"] - lp["length_mm"] < 0.5:
                        stop = "the loop stopped getting shorter"
                        break
                    if moved > SNUG_MAX_PULL:
                        break
                    d = so if moved < 0.010 else dup
                    stepl = 0.010 if lp["length_mm"] > tm.SNUG_FINE_BELOW else 0.002
                    self.line(S.pad() + d * stepl, CLOSED_PLAN, f"pull the end out of {cur}-throat: loop slack out", tm.SNUG_SPEED)
                    if min(S.finger_string_contacts().values()) < m1.MIN_GRIP_N:
                        raise Failure("snug the head loop: lost the grip")
                    if S.max_pen["value"] < -0.000625:
                        raise Failure(f"snug the head loop: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
                grips[-1]["slip_in_grip_mm"] = round(abs(self.grip_point_arc() - arc0) * 1000, 2)
                if stop:
                    break
                self.release("release to grip again")
                self.line(S.pad() + [0, 0, 0.03], OPEN, "lift", APPROACH_SPEED)
            else:
                raise Failure("snug the head loop: still not snug after 3 grips")
        finally:
            r["pull_log"] = rows[::max(1, len(rows) // 25)] + rows[-3:]
            r["grips"] = grips
            r["grip_during_pull"] = S.stop_grip_track()
        r["stopped_because"] = stop
        r["loop_snug_held"] = self.all_loops()[loop_name]
        S.wait(1.0, "hold the snug loop")
        held = self.all_loops()[loop_name]["length_mm"]
        S.set_grip_force(tm.RELAX_FORCE, "relax the grip slowly", ramp=tm.RELAX_TIME)
        S.wait(0.5, "relax the grip slowly")
        self.release("release")
        S.set_grip_force(self.grip, "fingers open", ramp=0.1)
        self.lift_away(0.05)
        S.wait(2.0, "string left alone")
        after = self.all_loops()[loop_name]
        r["after_release"] = {"loop": after, "loop_grew_back_mm": round(after["length_mm"] - held, 1)}
        r["end_out_of_throat_mm"] = round(self.out_of(f"{cur}-throat") * 1000, 1)
        return r

    def check(self, mains):
        S = self.S
        S.wait(2.0, "string left alone")
        holes = [h for h in HOLES12 if h[:3] in mains]
        missing = [n for n, v in self.hole_order(holes).items() if v is None]
        if missing:
            raise Failure(f"the string no longer runs through {', '.join(missing)}")
        clamps = {}
        a = S.active
        for k in "AB":
            S.active = k
            clamps[k] = {"closed": S.clamp_closed, "squeeze_N": S.clamp_string_force()}
        S.active = a
        return {"max_offset_from_hole_axis_mm": {n: self.through(n) for n in holes},
                "hole_positions_along_string_from_end_A_mm": self.hole_order(holes),
                "loops": self.all_loops(), "max_bend_deg": S.max_bend_deg(), "clamps": clamps,
                "end_A_out_of_M06_throat_mm": round(self._out_end("A", "M06-throat") * 1000, 1),
                "end_B_out_of_M11_throat_mm": round(self._out_end("B", "M11-throat") * 1000, 1)}

    def _out_end(self, end, hole):
        e, self.S.end = self.S.end, end
        try:
            return self.out_of(hole)
        finally:
            self.S.end = e

    # ---- the new steps -----------------------------------------------------------------------------------
    def a17(self):
        return self.pull_out_more("M07-throat", "M07-head")

    def a18(self):
        return self.carry_to("M06-head", "M06-throat")

    def a19(self):
        return self.insert_past_clamp()

    def a20(self):
        return self.release_check()

    def a21(self):
        return self.regrasp_beyond_clamp()

    def a22(self):
        return self.pull_across_main()

    def a23(self):
        return self.insert_second()

    def a24(self):
        return self.snug_head_loop("M07", "M06", "head_loop_M07_M06", "B", prev_clamp_moves=True)

    def a25(self):
        return self.check({"M06", "M07", "M08", "M09", "M10"})

    def b17(self):
        S = self.S
        S.active = "A"                       # clamp A (on M10 since step C) opens: string can come through M10
        if S.closed["A"]:
            S.clamp(False, "clamp A opens on M10 (string may be drawn through M10)")
        S.active = "B"
        return self.pull_out_more("M10-throat", "M10-head")

    def b18(self):
        return self.carry_to("M11-head", "M11-throat")

    def b19(self):
        return self.insert_past_clamp()

    def b20(self):
        return self.release_check()

    def b21(self):
        return self.regrasp_beyond_clamp()

    def b22(self):
        return self.pull_across_main()

    def b23(self):
        return self.insert_second()

    def b24(self):
        return self.snug_head_loop("M10", "M11", "head_loop_M10_M11", "A", prev_clamp_moves=False)

    def b25(self):
        return self.check({"M06", "M07", "M08", "M09", "M10", "M11"})

    STEPS = ([s if s[0] != "G" else ("G", "the feed guide stays (keeps the reserve on the head-hole axes)", "g_keep_guide")
              for s in FCRun.STEPS if s[0] not in ("B15",)][:-1] +
             [("B15", "take the slack out of the 2nd throat loop (the head link stays as the reserve)", "b15s"),
              ("B16", "release and check the four mains", "b16"),
              ("K6", "clamp B leaves M07, waits open inside M06-head", "k6"),
              ("A17", "end A: pull more string out of M07-head (slack for the head loop)", "a17"),
              ("A18", "end A: carry it around to M06-head", "a18"),
              ("A19", "end A: insert it through M06-head, past clamp B", "a19"),
              ("A20", "end A: release (clamp B holds M06)", "a20"),
              ("A21", "end A: regrasp inside, beyond clamp B", "a21"),
              ("A22", "end A: pull the string across the racket (M06)", "a22"),
              ("A23", "end A: insert it through M06-throat", "a23"),
              ("A24", "head loop M07-M06 snug (clamp B on M07, pull end A)", "a24"),
              ("A25", "check five mains", "a25"),
              ("K11", "clamp B leaves M07, waits open inside M11-head", "k11"),
              ("B17", "end B: pull more string out of M10-head (clamp A opens on M10)", "b17"),
              ("B18", "end B: carry it around to M11-head", "b18"),
              ("B19", "end B: insert it through M11-head, past clamp B", "b19"),
              ("B20", "end B: release (clamp B holds M11)", "b20"),
              ("B21", "end B: regrasp inside, beyond clamp B", "b21"),
              ("B22", "end B: pull the string across the racket (M11)", "b22"),
              ("B23", "end B: insert it through M11-throat", "b23"),
              ("B24", "head loop M10-M11 snug (clamp A on M10, pull end B)", "b24"),
              ("B25", "check the six mains", "b25")])
    MAIN_DONE = {"A16": "M08_M07", "B16": "four_mains", "A25": "M06", "B25": "six_mains"}

    def step(self, number, name, fn):
        side = self.side
        if number.startswith("K"):
            self.S.new_step_overlap()
            return tm.Run.step(self, number, name, self._checked(name, fn))
        return super().step(number, name, self._checked(name, fn))

    def run(self, start="B1", stop="B25", start_state=None):
        out = super().run(start, stop, start_state)
        return out

    def finish(self):
        S = self.S
        done = [e for e in self.log if e["ok"]]
        final = self.log[-1]
        holes = final.get("hole_positions_along_string_from_end_A_mm") or {}
        order_ok = len(holes) == 12 and all(v is not None for v in holes.values()) and \
            all(holes[a] < holes[b] for a, b in zip(HOLES12[:-1], HOLES12[1:]))
        summary = {"six_central_mains_complete": bool(len(done) == len(self.STEPS) and order_ok and not S.robot_hits
                                                      and not S.unstable),
                   "steps_ok": len(done), "steps_total": len(self.STEPS),
                   "string_runs_through_the_twelve_holes_in_order": order_ok,
                   "robot_contacts_with_racket_machine_tray_or_floor": S.robot_hits,
                   "robot_touches_of_the_string_away_from_its_grip": S.string_hits,
                   "deepest_string_frame_overlap": {**S.deepest_overlap(), "value_mm": round(-S.deepest_overlap()["value"] * 1000, 3)},
                   "deepest_string_machine_overlap": {**S.max_pen_machine, "value_mm": round(-S.max_pen_machine["value"] * 1000, 3)},
                   "number_of_grasps": self.grasp_count, "simulated_seconds": round(S.data.time, 1),
                   "string": {"pieces": S.n, "length_m": round(S.length, 3), "piece_length_mm": scene_fc.SEG * 1000},
                   "settings": {"noslip_iterations": scene_fc.NOSLIP_ITERATIONS, "solver": scene_fc.SOLVER,
                                "regrasp_beyond_clamp_jaws_mm": fc_run.REGRASP_BEYOND_JAW * 1000,
                                "tray_length_m": scene_fc.TRAY_LEN}}
        out = {"summary": summary, "steps": self.log, "events": S.events, "notes": self.notes}
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"six_log{self.tag}.json").write_text(json.dumps(out, indent=1, default=float))
        q, t = S.recording(self.save_dir, self.load_dir)
        np.savez_compressed(RESULTS / f"six_recording{self.tag}.npz", qpos=q, t=t,
                            marks_t=np.array([m[0] for m in S.phase_marks]),
                            marks_text=np.array([m[1] for m in S.phase_marks]))
        return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="B1")
    ap.add_argument("--to", dest="stop", default="B25")
    ap.add_argument("--load-dir", default=str(CKPT))
    ap.add_argument("--save-dir", default=str(CKPT))
    ap.add_argument("--start-state", default=str(CKPT / "start_state.pkl"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--noslip", type=int, default=10)
    ap.add_argument("--a10-slide-back", type=float, default=A10_SLIDE_BACK * 1000, help="mm")
    ap.add_argument("--a10-follow", action="store_true")
    ap.add_argument("--a8-regrip", type=float, default=A8_REGRIP * 1000, help="mm")
    ap.add_argument("--a8-pull-up", type=float, default=A8_PULL_OUT_UP * 1000, help="mm")
    a = ap.parse_args()
    A8_REGRIP, A8_PULL_OUT_UP = a.a8_regrip / 1000, a.a8_pull_up / 1000
    A10_SLIDE_BACK, A10_FOLLOW_STRING = a.a10_slide_back / 1000, a.a10_follow
    scene_fc.NOSLIP_ITERATIONS = a.noslip
    t0 = time.time()
    run = SixRun(a.load_dir, a.save_dir, a.tag)
    summary = run.run(a.start, a.stop, Path(a.start_state))
    print(json.dumps(summary, indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s")
