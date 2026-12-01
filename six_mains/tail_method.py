r"""
tail_method.py - feasibility tests of the REALISTIC stringing method (2026-11-05): each string end carries its own
free tail, as a human stringer does; nothing is drawn backward through installed mains.

Old method (six_run.py): the spare string was in the MIDDLE of the string (a loop on the tray), so every new main
was fed by dragging string backward through the mains already installed (B13 failure, research_videos/old_method).
New method: the middle of the string ends up as the short link between M08-head and M09-head, against the head;
each half (~1.6 m) belongs to its end. Threading a main = the robot pulls the WHOLE remaining tail of that end
through the main's holes, hand over hand, while a TF7000 clamp holds the previous main; it stops when the loop to
the previous main lies against the frame (force-limited, as the old snug steps). The pulled-out tail is left to
hang off the frame (no new hardware; user's choice 2026-11-05).

Same simulation as the validated set-up: 0.5 ms time step, V-groove fingertips, the same string material; the
last 55 mm at EACH end in 2.5 mm pieces (both ends are working ends now), the rest 5 mm. Same limits: 0.625 mm
string-frame overlap, grip-crush check, robot contacts, 300 N force-spike stop (six_run_fine.py).

Start: a new settled start state for this string (the same lay-out and settle procedure as six_mains/settle_six.py:
both ends 20 mm in front of M08-head / M09-head, the rest a racetrack loop on the tray).

  test 1 (M08 by end A, then M09 by end B):
    B1-B3, A1-A7  unchanged steps (end B into M09-head and clamped by clamp B; end A through M08)
    A7T   end A pulls ITS tail out of M08-throat until the middle of the string reaches the head
    K1    clamp A moves onto M08 (at the throat) and closes: M08 is held from now on
    B4-B7 unchanged (end B: regrasp beyond clamp B, pull across M09, out of M09-throat, release)
    B7T   end B pulls ITS tail out of M09-throat until the head link M08-M09 is snug (M08 clamped)
  test 2 (M10 by end B):
    K2    clamp B closes on M09 (holds it); clamp A leaves M08 and waits open on M10 at the throat
    B8P   pick up end B (the end of the hanging tail)
    B9-B14 unchanged (carry to M10-throat, insert past clamp A, release, regrasp, pull across M10, out of M10-head)
    B14T  end B pulls its tail out of M10-head until the M09-M10 throat loop is snug (M09 clamped)

    .venv\Scripts\python.exe six_mains\tail_method.py --settle      (start state, ~20 min)
    .venv\Scripts\python.exe six_mains\tail_method.py --to B7T      (test 1)
    .venv\Scripts\python.exe six_mains\tail_method.py --from K2 --to B14T --load-dir six_mains\checkpoints\tail_method
"""
import os

os.environ.setdefault("SLIM_PADS", "vgroove")
os.environ.setdefault("FINE_PIECES", "11")
os.environ.setdefault("DT_MS", "0.5")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import six_run_fine as F  # noqa: E402  (fine-string patches, monitoring, load of fine checkpoints)
from six_run_fine import FT, T  # noqa: E402
import six_run  # noqa: E402
from six_run import CKPT, RESULTS, SixRun  # noqa: E402
import fc_run  # noqa: E402
import settle_start as SS  # noqa: E402
import string_model  # noqa: E402
import two_mains_run as tm  # noqa: E402
import main_string_run as m1  # noqa: E402
from main_string_run import APPROACH_SPEED, CLOSED_PLAN, OPEN  # noqa: E402
from ms_core import Failure, pinch_rot  # noqa: E402

sc = six_run.scene_fc
OUT = CKPT / "tail_method"
START = OUT / "start_state.pkl"
TAG = "_tail_method"

# ---- the string: 2.5 mm pieces in the last 55 mm at BOTH ends (11 x 5 mm -> 22 x 2.5 mm each), same total length
FINE_END = 11
SEGS = [sc.SEG / 2] * (2 * FINE_END) + [sc.SEG] * (FT.N_OLD - 2 * FINE_END) + [sc.SEG / 2] * (2 * FINE_END)
FT.SEGS = SEGS                                     # FT's builder patch reads FT.SEGS (and n_seg = len(FT.SEGS))
assert abs(sum(SEGS) - sc.L_TOT) < 1e-9

# ---- tail pulls
TAIL_STROKE = 0.15         # m per grip (as six_run.SNUG_MAX_PULL)
TAIL_SPEED = 0.020         # m/s while the pull force is low (main_string_run.PULL_SPEED)
TAIL_STEP = 0.020          # m per pull increment while far from the stop; 2 mm at tm.SNUG_SPEED when close
GRASP_OUT = 0.008          # grasp the string this far outside the hole (six_run.SNUG_GRASP_OUT)
LINK_HALF = 0.015          # A7T: stop when end A's half reaches the middle of the string minus this
GUIDE_DROP_BELOW = 1.0     # B7T: the start guide drops once the head link is shorter than this (m): its two channels
                           # would catch the bend of the shrinking link (old B13: 62 guide contacts, the feed stopped)
# Tail fix (2026-11-05, after the first A7T failed: the released tail fell onto the throat, in line with the pull, and the
# next stroke pushed it ahead of the fingers until it jammed 2.11 mm into the throat). Each stroke now goes 10 mm along
# the hole axis, then steeply UP; before letting go, the hand carries the string out past the +x side of the frame (away
# from the robot's pedestal on the -x side) so the free tail hangs beside the racket, not on it.
# Second A7T try (same day) failed differently: the 170 mm stub, laid aside and released, sprang back straight along the
# hole axis (the string's rest shape is straight) and its tip pressed 0.9-1.3 mm into the throat where the two arms meet.
# Third version: 45 deg pull (60 deg gave an 8.3 N spike at the hole edge); the FIRST stroke is long enough that 250-300
# mm of tail is out before the first release; the tail is laid over the +x throat arm and the hand goes BELOW the racket
# before opening, so the tail hangs beside the racket; after every release the tail is watched for 2 s.
TAIL_UP_DEG = 45.0         # pull direction above the string plane after the first 10 mm
FIRST_TAIL = 0.25          # if less tail than this is out at a grasp, this grip pulls FIRST_STROKE ...
FIRST_STROKE = 0.26        # ... (m of hand travel) before its release
LAY_DIR = np.array([0.85, 0.45, -0.30])   # lay the tail aside: from the hole, +x (outside the throat arms, away from
                           # the robot), outward along the hole axis (the second number) and down below the racket
LAY_SLACK = 0.010          # ... the hand ends this much closer to the hole than the string between them is long
LAY_SPEED = 0.030          # m/s while laying the tail aside (pull force there is ~0)
WATCH_S = 2.0              # after each release: watch the tail this long
TAIL_REST_MAX = 0.0005     # ... stop if the resting tail overlaps the frame more than this (m; the limit is 0.625 mm)
THROAT_STRIP = 0.022       # ... or if it touches the frame's centre strip (|x| < this, > 50 mm beyond the hole) where
                           # the two throat arms meet (both earlier jams: x = -9 to -20 mm). Was 0.03 in the release test,
                           # which wrongly flagged the intended rest on top of the +x arm (x = +24.5 mm, 0.005 mm overlap).
PATH_CLEAR = 0.015         # before each regrasp: no loose string of this end within this distance of the next pull path
PATH_CLEAR_SKIP = 0.050    # ... ignoring the string within this arc of the hole (the part that will be grasped)


def start_points():
    """six_run's racetrack lay-out, sampled at the piece lengths SEGS (tail = end B first)."""
    orig = string_model.resample

    def resample_segs(path, _seg):
        path = np.asarray(path, float)
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        want = np.concatenate([[0], np.cumsum(SEGS)])
        assert want[-1] <= cum[-1] + 0.001, (want[-1], cum[-1])     # (polyline 0.05 mm short: last point clamped)
        return np.array([np.interp(np.minimum(want, cum[-1]), cum, path[:, k]) for k in range(3)]).T

    string_model.resample = resample_segs
    try:
        return six_run.racetrack_points()
    finally:
        string_model.resample = orig


sc.start_shape_points = start_points


def _ss_string_points(m, d):
    segs = np.array([2 * m.geom_size[m.geom(f"string_g{i}").id][1] for i in range(len(SEGS))])
    ids = [m.body(f"string_{i}").id for i in range(len(SEGS))]
    pts = d.xpos[ids] - d.xmat[ids].reshape(-1, 3, 3)[:, :, 2] * (segs[:, None] / 2)
    return np.vstack([pts, d.site_xpos[m.site("string_tip").id]])


SS.string_points = _ss_string_points


def make_start_state():
    """six_mains/settle_six.py for this string (same lay-out, same settle procedure, 0.5 ms)."""
    t0 = time.time()
    m = sc.build_spec().compile()
    m.opt.timestep = F.DT
    d = mujoco.MjData(m)
    info = SS.settle(m, d, np.array([0, -0.6, 0, -2.4, 0, 1.9, 0.785]))
    info["check"].update({"string_m": sc.L_TOT, "pieces": len(SEGS), "fine_pieces_each_end": 2 * FINE_END,
                          "time_step_ms": F.DT * 1000, "setup_wall_s": round(time.time() - t0, 1)})
    print(json.dumps(info["check"], indent=1), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    SS.save_state(m, d, START, info)
    (RESULTS / "tail_method_settle.json").write_text(json.dumps(info, indent=1))


# ---------------------------------------------------------------------------------------------------
_OLD = {s[0]: s for s in SixRun.STEPS}


class TailRun(F.SixRunFine):
    STEPS = ([_OLD[k] for k in ("B1", "B2", "B3", "A1", "A2", "A3", "G", "A4", "A5", "A6", "A7")] +
             [("A7T", "end A: pull its own tail out of M08-throat (the middle of the string to the head)", "a7t"),
              ("K1", "clamp A moves onto M08 at the throat and closes (holds M08)", "k1")] +
             [_OLD[k] for k in ("B4", "B5", "B6", "B7")] +
             [("B7T", "end B: pull its own tail out of M09-throat until the head link is snug (M08 clamped)", "b7t"),
              ("K2", "clamp B closes on M09; clamp A leaves M08, waits open on M10 at the throat", "k2"),
              ("B8P", "end B: pick up the free end of its hanging tail", "b8p")] +
             [_OLD[k] for k in ("B9", "B10", "B11", "B12", "B13", "B14")] +
             [("B14T", "end B: pull its tail out of M10-head until the M09-M10 throat loop is snug (M09 clamped)", "b14t")])
    MAIN_DONE = {"B7T": "M08_M09_test1", "B14T": "M10_test2"}
    release_test = False       # --release-test: A7T stops after its first release and 2 s watch

    # ---- measurements -------------------------------------------------------------------------------------------
    def at_hole_from_A(self, hole):
        """String material at the hole's outer end, measured from end A (changes only if string slides there)."""
        return self.S.arc_from_A(self.h[hole]["entry"])[0]

    def clamp_hold(self, key):
        """Clamp `key`: closed?, squeeze, and the string material at its jaws (from end A)."""
        S = self.S
        a = S.active
        S.active = key
        try:
            return {"closed": bool(S.clamp_closed), "squeeze_N": S.clamp_string_force(),
                    "string_at_jaws_from_end_A_mm": round(S.arc_from_A(S.jaw_center())[0] * 1000, 2)}
        finally:
            S.active = a

    # ---- the tail pull (hand over hand) ------------------------------------------------------------------------------
    def pull_tail(self, hole, label, stop_check, snug=False, max_grips=16, between=None, release_test=False):
        """Grasp the string GRASP_OUT outside `hole`, pull it out (10 mm along the hole axis, then 35 deg up, as
        six_run.snug_head_loop) by up to TAIL_STROKE, release, lift, grasp again at the hole; until stop_check()
        says done. snug=True: also stop at fc_run.A15_SNUG_FORCE or when the loop stops getting shorter (as the
        old snug steps); the last 2 mm increments are slow (tm.SNUG_SPEED). Returns the per-grip log."""
        S, h = self.S, self.h[hole]
        so = -h["dir"]
        up = math.radians(TAIL_UP_DEG)
        dup = so * math.cos(up) + np.array([0, 0, math.sin(up)])
        r = self.partial
        rows, grips, stop = [], [], None
        S.start_grip_track(dup)
        t_start = S.data.time
        try:
            for gi in range(max_grips):
                if between:
                    between(r)
                clear = self.path_clearance(hole, dup)
                if gi > 0 and clear["min_mm"] < self.path_clear * 1000:
                    raise Failure(f"{label}: loose string {clear['min_mm']:.1f} mm from the next pull path "
                                  f"(at {clear['arc_from_hole_mm']:.0f} mm along the tail); not pulling into it")
                self.rot = self.grasp_rot(hole, so)
                S.arc_window = S.arc_from_tip(h["entry"])[0] + 0.03        # only this end's own string
                try:
                    g = self.grasp_string_near(self.grasp_target(hole), f"{label}: grasp the string outside {hole}")
                    arc0 = self.grip_point_arc()
                finally:
                    S.arc_window = None
                pad0 = S.pad()
                tail0 = S.arc_from_tip(h["entry"])[0]
                stroke = FIRST_STROKE if tail0 < FIRST_TAIL else TAIL_STROKE
                pd0, pd, stroke = self.pull_dirs(hole, so, dup, stroke)        # subclasses may follow the grip
                grips.append({"grip": gi + 1, "grip_force_N": g["finger_force_N"],
                              "loose_string_to_pull_path_mm": clear["min_mm"], "tail_out_at_grasp_mm": round(tail0 * 1000, 1),
                              "stroke_mm": round(stroke * 1000)})
                while True:
                    f = float(S.grip_detail()["pull"] @ pd)
                    moved = float(np.linalg.norm(S.pad() - pad0))
                    done, info, fine = stop_check()
                    rows.append({"grip": gi + 1, "t": round(S.data.time, 2), "pulled_mm": round(moved * 1000, 1),
                                 "pull_force_N": round(f, 3), **info})
                    if done:
                        stop = done
                        break
                    if snug and f >= fc_run.A15_SNUG_FORCE:
                        stop = f"pull force reached {fc_run.A15_SNUG_FORCE} N"
                        break
                    if snug and len(rows) > 6 and rows[-7]["grip"] == gi + 1 and \
                            rows[-7]["loop_mm"] - info["loop_mm"] < 0.5 and fine:
                        stop = "the loop stopped getting shorter"
                        break
                    if moved > stroke:
                        break
                    d = pd0 if moved < 0.010 else pd
                    stepl, speed = (0.002, tm.SNUG_SPEED) if fine else (self.tail_step, TAIL_SPEED)
                    self.line(S.pad() + d * stepl, CLOSED_PLAN, f"{label}: pull the tail out of {hole}", speed)
                    if min(S.finger_string_contacts().values()) < m1.MIN_GRIP_N:
                        raise Failure(f"{label}: lost the grip")
                    if S.max_pen["value"] < -0.000625:
                        raise Failure(f"{label}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
                    self.pull_guard(label, hole, f, arc0, rows)
                S.arc_window = S.arc_from_tip(h["entry"])[0] + 0.03
                try:
                    grips[-1]["slip_in_grip_mm"] = round(abs(self.grip_point_arc() - arc0) * 1000, 2)
                finally:
                    S.arc_window = None
                grips[-1]["pulled_mm"] = round(float(np.linalg.norm(S.pad() - pad0)) * 1000, 1)
                grips[-1]["max_pull_force_N"] = max(x["pull_force_N"] for x in rows if x["grip"] == gi + 1)
                if stop:
                    break
                grips[-1]["laid_aside_at"] = self.lay_tail_aside(hole, label)
                if S.max_pen["value"] < -0.000625:
                    raise Failure(f"{label}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
                self.release(f"{label}: release to grasp again")
                self.line(S.pad() + [0, 0, 0.03], OPEN, f"{label}: lift", APPROACH_SPEED)
                grips[-1]["after_release"] = w = self.watch_tail(hole, label)
                print(f"    {label} grip {gi + 1} after release: {json.dumps(w)}", flush=True)
                if w["max_tail_frame_overlap_mm"] > TAIL_REST_MAX * 1000 or w["on_the_throat"]:
                    raise Failure(f"{label}: the released tail rests on the frame ({w['max_tail_frame_overlap_mm']} mm "
                                  f"overlap, on the throat: {w['on_the_throat']})")
                if S.max_pen["value"] < -0.000625:
                    raise Failure(f"{label}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
                if release_test:
                    stop = "release test: one grip only"
                    break
            else:
                raise Failure(f"{label}: not finished after {max_grips} grips")
        finally:
            r["pull_log"] = rows[::max(1, len(rows) // 40)] + rows[-3:]
            r["grips"] = grips
            r["grip_during_pull"] = S.stop_grip_track()
            r["sim_seconds"] = round(S.data.time - t_start, 1)
        r["stopped_because"] = stop
        r["max_pull_force_N"] = max(x["pull_force_N"] for x in rows)
        r["total_slip_in_grip_mm"] = round(sum(g.get("slip_in_grip_mm", 0) for g in grips), 2)
        return r

    def lay_tail_aside(self, hole, label):
        """Still holding the string: carry it over the +x throat arm and down below the racket (keeping the string
        between the hole and the hand nearly straight), so after the release the free tail hangs beside the racket."""
        S, h = self.S, self.h[hole]
        so = -h["dir"]
        S.arc_window = S.arc_from_tip(h["entry"])[0] + 0.03
        try:
            held = S.arc_from_tip(h["entry"])[0] - S.arc_from_tip(S.pad())[0]   # string between the hole and the hand
        finally:
            S.arc_window = None
        v = LAY_DIR[0] * np.array([1.0, 0, 0]) + LAY_DIR[1] * so + LAY_DIR[2] * np.array([0, 0, 1.0])
        target = h["entry"] + v / np.linalg.norm(v) * max(0.10, held - LAY_SLACK)
        mid = (S.pad() + target) / 2 + [0, 0, 0.06]              # over the arm, not through it
        self.line(mid, CLOSED_PLAN, f"{label}: carry the tail out over the throat arm", LAY_SPEED)
        self.line(target, CLOSED_PLAN, f"{label}: lower the tail beside the racket", LAY_SPEED)
        if min(S.finger_string_contacts().values()) < m1.MIN_GRIP_N:
            raise Failure(f"{label}: lost the grip while laying the tail aside")
        return {"hand_mm": [round(float(x) * 1000, 1) for x in S.pad()], "string_hole_to_hand_mm": round(held * 1000, 1)}

    def _tail_frame_contacts(self, hole):
        """String-racket contacts on this end's tail (outside `hole`): deepest overlap (m) and contact positions."""
        S, m, d, h = self.S, self.S.model, self.S.data, self.h[hole]
        if not hasattr(self, "_is_str"):
            names = [m.geom(g).name for g in range(m.ngeom)]
            self._is_str = np.array([n.startswith("string_g") for n in names])
            self._is_rkt = np.array([n.startswith("racket") for n in names])
        so = -h["dir"]
        deep, where = 0.0, []
        for c in d.contact[:d.ncon]:
            a, b = c.geom1, c.geom2
            if not ((self._is_str[a] and self._is_rkt[b]) or (self._is_str[b] and self._is_rkt[a])):
                continue
            if (c.pos - h["entry"]) @ so < 0.010:             # the string in or at the hole itself
                continue
            deep = max(deep, -c.dist)
            where.append(c.pos.copy())
        return deep, where

    def watch_tail(self, hole, label):
        """After a release: watch WATCH_S; where the tail lies, whether it lies on the throat, whether it settles."""
        S, h = self.S, self.h[hole]
        so = -h["dir"]
        deep, n, on_throat = 0.0, 0, False
        tips = []
        t_end = S.data.time + WATCH_S
        while S.data.time < t_end:
            S.wait(0.1, f"{label}: watch the released tail")
            dd, where = self._tail_frame_contacts(hole)
            deep = max(deep, dd)
            n = max(n, len(where))
            on_throat |= any(abs(p[0]) < THROAT_STRIP and (p - h["entry"]) @ so > 0.05 for p in where)
            tips.append(S.tip())
        tips = np.array(tips)
        pts = S.string_points()[::-1]
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        tail = pts[arc < S.arc_from_tip(h["entry"])[0] - 0.01]
        k = 10                                                   # 1 s of 0.1 s samples
        return {"tail_out_mm": round(S.arc_from_tip(h["entry"])[0] * 1000, 1),
                "tip_mm": [round(float(x) * 1000, 1) for x in tips[-1]],
                "tail_lowest_z_below_hole_mm": round(float(h["entry"][2] - tail[:, 2].min()) * 1000, 1) if len(tail) else None,
                "tail_x_range_mm": [round(float(tail[:, 0].min()) * 1000, 1), round(float(tail[:, 0].max()) * 1000, 1)] if len(tail) else None,
                "max_tail_frame_overlap_mm": round(deep * 1000, 3), "tail_frame_contacts": n, "on_the_throat": bool(on_throat),
                "tip_moved_in_last_1s_mm": round(float(np.linalg.norm(tips[-1] - tips[-k - 1])) * 1000, 2) if len(tips) > k else None}

    path_clear = PATH_CLEAR    # minimum loose-string distance from the next pull path (subclasses may use the finger size)

    tail_step = TAIL_STEP      # pull increment while far from the stop

    def pull_dirs(self, hole, so, dup, stroke):
        """(direction for the first 10 mm, then the pull direction, stroke): along the hole axis, then dup."""
        return so, dup, stroke

    def pull_guard(self, label, hole, force, arc0, rows):
        """Called after every pull increment; subclasses may stop the pull (raise Failure) before something slips."""
        return None

    def grasp_rot(self, hole, so):
        """Hand orientation for the grasp: level, string along the hole axis (subclasses may follow the string)."""
        return pinch_rot(so)

    def grasp_target(self, hole):
        """Where the hand grasps the string for the next pull: GRASP_OUT outside the hole (subclasses may choose)."""
        return self.h[hole]["entry"] - self.h[hole]["dir"] * GRASP_OUT

    def path_clearance(self, hole, dup):
        """Closest distance of this end's loose string (beyond PATH_CLEAR_SKIP from the hole) to the next pull path:
        grasp point -> 10 mm along the hole axis -> TAIL_STROKE along dup."""
        S, h = self.S, self.h[hole]
        so = -h["dir"]
        g = self.grasp_target(hole)
        path = [g, g + so * 0.010, g + so * 0.010 + dup * TAIL_STROKE]
        pts = S.string_points()[::-1]                       # from this end's tip
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        S.arc_window = S.arc_from_tip(h["entry"])[0] + 0.03
        try:
            a_hole = S.arc_from_tip(h["entry"])[0]
        finally:
            S.arc_window = None
        sel = arc < a_hole - PATH_CLEAR_SKIP
        if not sel.any():
            return {"min_mm": 1e3, "arc_from_hole_mm": 0.0}
        p = pts[sel]
        best = np.full(len(p), np.inf)
        for a, b in zip(path[:-1], path[1:]):
            ab = b - a
            u = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
            best = np.minimum(best, np.linalg.norm(a + u[:, None] * ab - p, axis=1))
        k = int(np.argmin(best))
        return {"min_mm": round(float(best[k]) * 1000, 1), "arc_from_hole_mm": round(float(a_hole - arc[sel][k]) * 1000, 0)}

    def _hold_and_release(self, r, loop_fn):
        """As six_run.snug_head_loop's end: hold, relax the grip slowly, release, lift, watch 2 s."""
        S = self.S
        S.wait(1.0, "hold the snug loop")
        held = loop_fn()
        S.set_grip_force(tm.RELAX_FORCE, "relax the grip slowly", ramp=tm.RELAX_TIME)
        S.wait(0.5, "relax the grip slowly")
        self.release("release")
        S.set_grip_force(self.grip, "fingers open", ramp=0.1)
        self.lift_away(0.05)
        S.wait(2.0, "string left alone")
        after = loop_fn()
        r["after_release"] = {"loop_mm": after, "loop_grew_back_mm": round(after - held, 1)}

    # ---- new steps -------------------------------------------------------------------------------------------------
    def a7t(self):
        """End A pulls its own tail out of M08-throat until half the string is on end A's side of M08-head."""
        self.set_side("A")
        self.use("M08-head", "M08-throat")
        S = self.S
        target = S.length / 2 - LINK_HALF
        r = self.partial
        r["target_string_from_end_A_to_M08_head_mm"] = round(target * 1000, 1)
        r["before"] = {"string_from_end_A_to_M08_head_mm": round(self.at_hole_from_A("M08-head") * 1000, 1),
                       "head_side_loop_mm": self.head_link()["length_mm"], "clamp_B": self.clamp_hold("B")}

        def stop():
            a = self.at_hole_from_A("M08-head")
            return (f"half the string reached M08-head" if a >= target else None,
                    {"end_A_to_M08_head_mm": round(a * 1000, 1), "loop_mm": self.head_link()["length_mm"]},
                    target - a < 0.03)
        self.pull_tail("M08-throat", "A7T", stop, release_test=self.release_test)
        if self.release_test:
            return r
        self.release("release")
        self.lift_away(0.05)
        S.wait(2.0, "string left alone")
        r["after"] = {"string_from_end_A_to_M08_head_mm": round(self.at_hole_from_A("M08-head") * 1000, 1),
                      "head_side_loop_mm": self.head_link()["length_mm"], "clamp_B": self.clamp_hold("B"),
                      "end_A_tail_out_of_M08_throat_mm": round(S.arc_from_tip(self.h["M08-throat"]["entry"])[0] * 1000, 1)}
        return r

    def k1(self):
        """Clamp A (open, waiting on M07 at the throat since the start) moves onto M08 and closes."""
        S = self.S
        r = self._clamp_to("A", "M08-throat", sc.CLAMP_A_FROM_WALL, close=True, center=True)
        r["clamp_A_on_M08"] = self.clamp_hold("A")
        S.active = "B"
        self.clamp_of = {"A": "A", "B": "B"}
        return r

    def b7t(self):
        """End B pulls its own tail out of M09-throat until the head link M08-head -> M09-head is snug.
        M08 is held by clamp A; nothing may slide through M08."""
        self.set_side("B")
        self.use("M09-head", "M09-throat")
        S = self.S
        r = self.partial
        m08 = {h: self.at_hole_from_A(h) for h in ("M08-head", "M08-throat")}
        r["before"] = {"head_link_mm": self.head_link()["length_mm"], "clamp_A_on_M08": self.clamp_hold("A")}

        def guide(rr):
            if not self.flags.get("guide_dropped") and self.head_link()["length_mm"] < GUIDE_DROP_BELOW * 1000:
                rr["guide_dropped_at_head_link_mm"] = self.head_link()["length_mm"]
                self.g_drop_guide()
                self.flags["guide_dropped"] = True

        def stop():
            L = self.head_link()["length_mm"]
            return None, {"loop_mm": L}, L < tm.SNUG_FINE_BELOW
        self.pull_tail("M09-throat", "B7T", stop, snug=True, between=guide)
        r["loop_snug_held_mm"] = self.head_link()["length_mm"]
        self._hold_and_release(r, lambda: self.head_link()["length_mm"])
        r["head_link_after"] = self.head_link()
        r["M08_string_slid_mm"] = {h: round((self.at_hole_from_A(h) - v) * 1000, 2) for h, v in m08.items()}
        r["clamp_A_on_M08_after"] = self.clamp_hold("A")
        r["end_B_tail_out_of_M09_throat_mm"] = round(self.S.arc_from_tip(self.h["M09-throat"]["entry"])[0] * 1000, 1)
        return r

    def k2(self):
        """Clamp B (open on M09 at the head since B4) closes on M09; clamp A opens on M08 and moves to M10 at the
        throat (open), where it serves end B as in the old step C. The clamps never pass each other on the rail."""
        S = self.S
        r = {}
        S.active = "B"
        S.clamp(True, "clamp B closes on M09")
        r["clamp_B_on_M09"] = self.clamp_hold("B")
        r.update(self._clamp_to("A", "M10-throat", sc.CLAMP_A_M10_FROM_WALL))
        self.clamp_of = {"A": "B", "B": "A"}
        S.active = "A"
        self.use_clamp, self.keep_clamp = True, False
        r["clamp_B_on_M09_after_clamp_A_left_M08"] = self.clamp_hold("B")
        return r

    def b8p(self):
        """Pick up end B where its tail ended up (ideal sensing of the string, as every grasp): grasp 15 mm from the
        end, as step B1."""
        self.set_side("B")
        self.use("M09-head", "M09-throat")
        S = self.S
        tip = S.tip()
        r = {"end_B_position_m": np.round(tip, 3).tolist(),
             "end_B_below_string_plane_mm": round((sc.ZR - tip[2]) * 1000, 1)}
        S.arc_window = 0.05
        try:
            g = self.grasp_string_near(S.point_at_distance_from_tip(tm.FIRST_GRIP_FROM_TIP), "pick up end B")
        finally:
            S.arc_window = None
        r.update(g)
        r["grip_point_from_end_mm"] = round(self.grip_point_arc() * 1000, 1)
        self.line(S.pad() + [0, 0, 0.03], CLOSED_PLAN, "lift end B", APPROACH_SPEED)
        return r

    def b14t(self):
        """End B pulls its tail out of M10-head (onto the tray) until the M09-M10 throat loop is snug; M09 is held
        by clamp B, so nothing may slide back through M09."""
        self.set_side("B")
        self.use("M10-throat", "M10-head")
        r = self.partial
        m09 = {h: self.at_hole_from_A(h) for h in ("M09-head", "M09-throat")}
        r["before"] = {"throat_loop_M09_M10_mm": self.throat_loop("M09", "M10")["length_mm"],
                       "clamp_B_on_M09": self.clamp_hold("B")}

        def stop():
            L = self.throat_loop("M09", "M10")["length_mm"]
            return None, {"loop_mm": L}, L < tm.SNUG_FINE_BELOW
        self.pull_tail("M10-head", "B14T", stop, snug=True)
        r["loop_snug_held_mm"] = self.throat_loop("M09", "M10")["length_mm"]
        self._hold_and_release(r, lambda: self.throat_loop("M09", "M10")["length_mm"])
        r["throat_loop_after"] = self.throat_loop("M09", "M10")
        r["M09_string_slid_mm"] = {h: round((self.at_hole_from_A(h) - v) * 1000, 2) for h, v in m09.items()}
        r["clamp_B_on_M09_after"] = self.clamp_hold("B")
        r["end_B_tail_out_of_M10_head_mm"] = round(self.S.arc_from_tip(self.h["M10-head"]["entry"])[0] * 1000, 1)
        return r

    def finish(self):
        self.notes["tail_method"] = {"pieces": len(SEGS), "fine_pieces_each_end": 2 * FINE_END, "time_step_ms": F.DT * 1000,
                                     "pads": F.slim_gripper.PAD_MODEL, "start_state": str(START)}
        return super().finish()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settle", action="store_true")
    ap.add_argument("--from", dest="start", default="B1")
    ap.add_argument("--to", dest="stop", default="B7T")
    ap.add_argument("--load-dir", default=str(OUT))
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--release-test", action="store_true",
                    help="from after_A7: only A7T's first stroke, lay-aside, release and 2 s watch (saved in release_test/)")
    a = ap.parse_args()
    if a.settle:
        make_start_state()
    else:
        t0 = time.time()
        if a.release_test:
            run = TailRun(OUT, OUT / "release_test", "_release_test")
            run.release_test = True
            summary = run.run("A7T", "A7T", START)
        else:
            run = TailRun(a.load_dir, OUT, a.tag)
            summary = run.run(a.start, a.stop, START)
        print(json.dumps(summary, indent=1, default=float))
        print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
