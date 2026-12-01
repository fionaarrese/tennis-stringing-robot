r"""
test_tail_pull.py - feasibility test (c): can the robot pull a long spare string ("tail") through a main,
hand over hand, and where does the pulled string go?

Situation (as in the 16-main plan, main M06, head -> throat, end A): the string end has just been pulled
across M06 and sticks 30 mm out of M06-throat. Behind it, the spare string runs back through M06 and
out of M06-head onto the head tray (zig-zag), and ends at M07-head, where the previous main is held by
the machine clamp. In this rig that held end is a fixed point (a weld at M07-head stands in for "M07 is
clamped"). To tighten the head loop M07-head -> M06-head, ALL of the spare string must be pulled out
through M06-throat.

Hand over hand: grasp the string 6 mm outside M06-throat, pull it out and up (35 deg, as step A8) by up to
STROKE, let go, lift, repeat. Fast (50 mm/s) while the head loop is long, slow (5 mm/s, 2 mm steps) and
force-limited (stop at 1 N, as A15) at the end. The released string is left to fall where it will.

    .venv\Scripts\python.exe sixteen_mains\feasibility\test_tail_pull.py [spare_m]   -> results/tail_pull.json
"""
import math
import sys
import time

import mujoco
import numpy as np

import rig
from rig import Rig, scene_fc
from fc_run import A15_SNUG_FORCE
from main_string_run import APPROACH_SPEED, CLOSED_PLAN, OPEN, WALL_CLEAR
import main_string_run as m1
from ms_core import Failure, pinch_rot
from string_model import resample

SPARE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.6
if len(sys.argv) > 2:
    scene_fc.TRAY_EVERY = int(sys.argv[2])      # every N-th string piece touches the tray (four_mains: 18)
STROKE = 0.150
FAST, SLOW = 0.020, 0.005          # 20 mm/s as step A8 (a first try at 50 mm/s, pulling up at once, lost the grip)
FLAT = 0.035                       # each stroke first pulls flat along the hole axis (as A8; the throat arm is 49 mm out)
UP_DEG = 35.0


def tray_zigzag(start, end, length, out, side, row_gap=0.035, first_row=0.08, w=0.22):
    """A flat zig-zag on the head tray from `start` (outside M07-head) to `end` (outside M06-head), at least
    `length` long: straight out to the first row, rows across the tray (alternately to +w and -w from the
    middle), each row `row_gap` farther out, then straight back in to `end`."""
    # (as bench_long_string.zigzag_points: the start's half of the tray first, rows outward; the far end
    # crosses over; the other half mirrored back in, so the string never crosses itself)
    c = (start + end) / 2
    us = float((start - c) @ side)
    sg = 1.0 if us > 0 else -1.0

    def half(n_rows):
        pts = [(us, 0.0), (us, first_row)]
        v = first_row
        inner, outer = sg * 0.012, sg * (0.012 + w)
        for r in range(n_rows):
            tgt = outer if r % 2 == 0 else inner
            pts.append((tgt, v))
            turn = sg * (1 if r % 2 == 0 else -1)
            for a in np.linspace(0, math.pi, 12)[1:]:
                pts.append((tgt + turn * (row_gap / 2) * math.sin(a), v + row_gap / 2 * (1 - math.cos(a))))
            v += row_gap
            pts[-1] = (tgt, v)
        pts.append((0.0, v))
        return np.array(pts)

    for n_rows in range(1, 200):
        h = half(n_rows)
        if 2 * np.linalg.norm(np.diff(h, axis=0), axis=1).sum() >= length:
            break
    p2 = np.vstack([h, (h[::-1] * [-1, 1])[1:]])
    p = np.array([c + side * u + out * v for u, v in p2])
    p[:, 2] = scene_fc.ZR
    return p


def build_path():
    h7, h6t, h6h = scene_fc.hole_world("M07-head"), scene_fc.hole_world("M06-throat"), scene_fc.hole_world("M06-head")
    out = -h6h["dir"]                                   # away from the head
    side = np.cross([0, 0, 1.0], out)
    zz = tray_zigzag(h7["entry"] + out * 0.004, h6h["entry"] + out * 0.004, SPARE, out, side)
    inside = [h6h["entry"] + out * 0.025, h6h["entry"], h6h["exit"], h6t["exit"], h6t["entry"], h6t["entry"] - h6t["dir"] * 0.030]
    return np.vstack([zz, inside]), h7


def main():
    path, h7 = build_path()
    L = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    R = Rig(round(L - 0.002, 3), f"tail_pull_{SPARE:.1f}m_tray{scene_fc.TRAY_EVERY}", anchor_tail=True)
    S = R.S
    m, d = S.model, S.data
    R.lower_clamps()
    R.place_string(path)
    err = R.anchor_tail_here()             # the held end (stand-in for the clamped M07)
    R.use("M06-head", "M06-throat")
    so = -R.throat["dir"]
    R.park_start(pinch_rot(so))
    # test set-up: the drawn zig-zag stores some spring; it relaxes for 2 s with the end held (then let go)
    R.anchor_tail_here("rig_tiphold", f"string_{S.n - 1}")
    S.wait(2.0, "start shape settles (end held by the test rig)")
    d.eq_active[m.equality("rig_tiphold").id] = 0
    tip_hold = S.tip()
    S.wait(1.0, "settle")
    print(f"end moved {np.linalg.norm(S.tip() - tip_hold) * 1000:.1f} mm in 1 s after the rig let go;"
          f" end is {float((S.tip() - R.throat['entry']) @ so) * 1000:.1f} mm out of M06-throat", flush=True)
    fixed = d.xpos[m.body("string_0").id].copy()
    print(f"string {S.length:.2f} m, {S.n} pieces; spare on the tray {SPARE} m; anchor error {err * 1000:.3f} mm;"
          f" overlap after settling {-S.max_pen['value'] * 1000:.3f} mm", flush=True)

    rows = []

    def head_loop():
        a7 = S.arc_from_A(h7["entry"])[0]
        a6 = S.arc_from_A(R.h["M06-head"]["entry"])[0]
        return abs(a7 - a6)

    def pulled_tail():
        """Where the string pulled out of M06-throat lies: lowest point, how far it spreads, what it touches."""
        s6 = S.arc_from_tip(R.throat["entry"])[0]
        pts = S.string_points()[::-1]
        k = int(s6 / scene_fc.SEG)
        tail = pts[:k + 1]
        touch = set()
        bodies = set(S.string_bodies[::-1][:k + 1])
        for c in d.contact[:d.ncon]:
            for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if m.geom_bodyid[g] in bodies and m.geom_bodyid[o] not in bodies and not m.geom(o).name.startswith("string"):
                    nm = m.geom(o).name or m.body(m.geom_bodyid[o]).name
                    touch.add(nm.split("_col")[0][:24])
        return {"out_of_M06_throat_mm": round(s6 * 1000), "lowest_z_m": round(float(tail[:, 2].min()), 3),
                "farthest_from_hole_mm": round(float(np.linalg.norm(tail - R.throat["entry"], axis=1).max()) * 1000),
                "touches": sorted(touch)}

    def cycles():
        S.start_grip_track(so)
        n = 0
        stop = None
        t_start = time.time()
        while n < 60:
            n += 1
            loop = head_loop()
            fine = loop < 0.150
            s_hole = S.arc_from_tip(R.throat["entry"])[0]
            g = R.grasp_string_near(S.point_at_distance_from_tip(max(0.0, s_hole - (WALL_CLEAR + 0.004))),
                                    f"cycle {n}: grasp outside M06-throat")
            up = math.radians(UP_DEG)
            dpull = so * math.cos(up) + np.array([0, 0, math.sin(up)])
            a0, m0, p0, t0 = R.grip_point_arc(), R.material_at("M06-throat"), S.pad(), d.time
            pulled = 0.0
            f = 0.0
            while pulled < STROKE - 1e-4:
                stepl = (0.002 if fine else 0.0175)
                dirn = so if pulled < FLAT - 1e-6 else dpull
                try:
                    R.line(S.pad() + dirn * stepl, CLOSED_PLAN, f"cycle {n}: pull out", SLOW if fine else FAST)
                except Failure as e:
                    if pulled < 0.03:
                        raise
                    break
                pulled += stepl
                f = float(S.grip_detail()["pull"] @ dpull)
                if min(S.finger_string_contacts().values()) < m1.MIN_GRIP_N:
                    raise Failure(f"cycle {n}: lost the grip")
                if S.max_pen["value"] < -0.000625:
                    raise Failure(f"cycle {n}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
                if fine and f >= A15_SNUG_FORCE:
                    stop = f"pull force reached {A15_SNUG_FORCE} N"
                    break
                if not fine and head_loop() < 0.150:
                    break
            drawn = R.material_at("M06-throat") - m0
            rows.append({"cycle": n, "hand_moved_mm": round(float(np.linalg.norm(S.pad() - p0)) * 1000, 1),
                         "string_drawn_through_M06_mm": round(abs(drawn) * 1000, 1),
                         "slip_in_grip_mm": round(abs(R.grip_point_arc() - a0) * 1000, 2),
                         "pull_force_end_N": round(f, 3), "head_loop_mm": round(head_loop() * 1000, 1),
                         "grip_N": g["finger_force_N"], "sim_s": round(d.time - t0, 1)})
            if stop:
                S.wait(1.0, "hold the snug loop")
                S.set_grip_force(0.5, "relax the grip slowly", ramp=3.0)
            R.release(f"cycle {n}: release")
            S.set_grip_force(R.grip, "fingers open", ramp=0.1) if stop else None
            R.lift_away(0.04, f"cycle {n}: lift")
            rows[-1]["pulled_string"] = pulled_tail()
            print("   ", rows[-1], f"wall {time.time() - t_start:.0f} s", flush=True)
            if stop:
                break
        S.wait(2.0, "string left alone")
        return {"stopped_because": stop or "60 cycles", "cycles": rows, "grip_during_pulls": S.stop_grip_track(),
                "head_loop_after_release_mm": round(head_loop() * 1000, 1), "pulled_string_at_end": pulled_tail(),
                "string_in_M06_holes_max_offset_mm": {k: R.through(k) for k in ("M06-head", "M06-throat")},
                "anchor_moved_mm": round(float(np.linalg.norm(d.xpos[m.body("string_0").id] - fixed)) * 1000, 2)}

    R.report(f"tail pull-through, {SPARE} m spare", [("pull the spare string out of M06-throat, hand over hand", cycles)])


if __name__ == "__main__":
    main()
