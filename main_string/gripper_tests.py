"""
gripper_tests.py - tests of the new slim gripper before any stringing (run one after the other,
no parallel simulations).

    .venv\\Scripts\\python.exe main_string\\gripper_tests.py

A. Mechanism (physics): the fingers open and close over the full range.
B. Grasp - hold - release of the 1.25 mm string (physics).
C. Grip strength (physics): the gripper holds the string while a force pulling the string back is
   slowly increased until the string slips in the fingers; done at 10 N and 30 N grip force.
D. Fit between installed strings (IK + collision), original Panda fingers vs slim fingers:
     D1 mains stage: pinch each main along its whole length with all the other mains installed
     D2 cross stage: pinch cross C10 in every gap, with all mains + crosses C01-C09 installed
E. Reach (IK + collision, slim fingers, empty racket, turntable 90 deg): central mains M08 and M09,
   outside both holes and along the whole line inside the racket; also straight-line paths.
F. Physics replay of the inside path along M08 (motors, gravity, contacts).

Writes results/gripper_tests.json.
"""
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ms_core import Failure, Planner, Sim, pinch_rot  # noqa: E402
from scene_main import (HOLES, STRING_R, TURNTABLE_DEG, dir_world, first_hole_frame, hole_world,  # noqa: E402
                        main_line, to_world)
from slim_gripper import GRASP_CMD, TIP_W  # noqa: E402

RESULTS = HERE / "results"
OPEN = STRING_R + 0.0015                 # each finger 1.5 mm from the string when open
CLOSED = 0.00045                         # each finger when closed on the string (string in the groove)
PANDA_OPEN, PANDA_CLOSED = STRING_R + 0.0015, STRING_R
out = {}


def save():
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "gripper_tests.json").write_text(json.dumps(out, indent=1))


def start_pose(P, p, rot, finger):
    for seed in P.arm.seeds:
        q, pe, ae = P.arm.solve(seed, p, rot, iters=400)
        if P.arm.good(pe, ae) and not P.collision(q, finger):
            return q
    raise RuntimeError("no start pose")


def world_force_on_string(S):
    """Total force the fingers put on the string (world frame)."""
    m, d = S.model, S.data
    total = np.zeros(3)
    f = np.zeros(6)
    fingers = S.finger_geoms["left"] | S.finger_geoms["right"]
    for i, c in enumerate(d.contact[:d.ncon]):
        if (c.geom1 in fingers and c.geom2 in S.string_geoms) or (c.geom2 in fingers and c.geom1 in S.string_geoms):
            mujoco.mj_contactForce(m, d, i, f)
            fw = c.frame.reshape(3, 3).T @ f[:3]          # force on geom2, world frame
            total += fw if c.geom2 in S.string_geoms else -fw
    return total


# ---------------------------------------------------------------------------------------------
def test_A():
    S = Sim()
    P = Planner()
    entry, o = first_hole_frame()
    rot = pinch_rot(-o)
    S.set_start(start_pose(P, entry + o * 0.10 + [0, 0, 0.15], rot, 0.04))
    res = {}
    for cmd, label in ((0.04, "fully open"), (0.0021, "open for the string"), (GRASP_CMD, "grasp command, no string")):
        S.fingers(cmd, label, 0.8)
        res[label] = round(S.finger_opening() * 2000, 2)        # total distance between the gripping faces, mm
    out["A_mechanism"] = {"gap_between_fingertips_mm": res,
                          "note": "fully open = 80 mm (Franka Hand stroke); grasp without string closes to 0"}
    print("A. fingertip gap (mm):", res, flush=True)


def grasp_at(S, P, s_from_tip, rot, label):
    g = S.point_at_distance_from_tip(s_from_tip)
    for kind, qs in P.goto(S.q_cmd, g + [0, 0, 0.06], rot, OPEN, label + ": above"):
        S.run_path(qs, max(1.0, float(np.max(np.abs(qs[-1] - qs[0]))) / 0.5), label, settle=0.5)
    S.run_path(P.line(S.q_cmd, g, rot, OPEN, label + ": down"), 3.0, label, settle=0.3)
    before = S.finger_string_contacts()
    S.fingers(GRASP_CMD, label + ": close", 0.6)
    return before


def test_B():
    S, P = Sim(), Planner()
    entry, o = first_hole_frame()
    d_in = -o
    rot = pinch_rot(d_in)
    S.set_start(start_pose(P, S.point_at_distance_from_tip(0.015) + [0, 0, 0.15], rot, OPEN))
    S.fingers(OPEN, "open", 0.5)
    S.wait(0.5, "settle")
    touched_before = grasp_at(S, P, 0.015, rot, "grasp")
    opening = S.finger_opening()
    normal = S.finger_string_contacts()
    s0, _ = S.arc_from_tip(S.pad())
    tip0 = S.tip()
    S.run_path(P.line(S.q_cmd, S.pad() + d_in * 0.010, rot, CLOSED, "push"), 1.0, "push", settle=0.3)
    s1, _ = S.arc_from_tip(S.pad())
    moved = float((S.tip() - tip0) @ d_in)
    S.fingers(OPEN, "release", 0.5)
    tip1 = S.tip()
    S.run_path(P.line(S.q_cmd, S.pad() + [0, 0, 0.05], rot, OPEN, "lift"), 1.5, "lift", settle=0.5)
    res = {"fingers_touch_string_before_closing": any(v > 0 for v in touched_before.values()),
           "finger_opening_when_closed_mm": round(opening * 1000, 3),
           "string_sits_in_groove": opening < STRING_R - 0.1e-3,
           "sum_of_contact_normal_forces_N": {k: round(v, 1) for k, v in normal.items()},
           "push_10mm_tip_moved_mm": round(moved * 1000, 2),
           "slip_during_push_mm": round(abs(s1 - s0) * 1000, 3),
           "string_moved_after_release_and_lift_mm": round(float(np.linalg.norm(S.tip() - tip1)) * 1000, 3),
           "robot_contacts_with_racket": S.robot_hits}
    out["B_grasp_hold_release"] = res
    print("B.", res, flush=True)


def test_C():
    """Grip strength: the gripper holds still while a force pulling the string's far end back
    (out of the racket) is increased slowly from 0 to 40 N over 4 s. The force at which the string
    starts to slide 0.5 mm in the grip is the holding force."""
    res = {}
    for grip in (10.0, 30.0):
        S, P = Sim(grip_force=grip), Planner()
        entry, o = first_hole_frame()
        rot = pinch_rot(-o)
        S.set_start(start_pose(P, S.point_at_distance_from_tip(0.015) + [0, 0, 0.15], rot, OPEN))
        S.fingers(OPEN, "open", 0.5)
        S.wait(0.5, "settle")
        grasp_at(S, P, 0.015, rot, "grasp")
        held = S.finger_string_contacts()
        s0, _ = S.arc_from_tip(S.pad())
        tail = S.string_bodies[0]
        t0, slip_at, ramp = S.data.time, None, 40.0 / 4.0
        while S.data.time - t0 < 4.0:
            F = ramp * (S.data.time - t0)
            S.data.xfrc_applied[tail, :3] = o * F
            S.data.ctrl[S.act[:7]] = S.q_cmd
            S.step("pull test")
            s, _ = S.arc_from_tip(S.pad())
            if slip_at is None and abs(s - s0) > 0.0005:
                slip_at = round(F, 2)
        S.data.xfrc_applied[tail] = 0
        s_end, _ = S.arc_from_tip(S.pad())
        res[f"grip_{grip:.0f}N"] = {"contact_normal_force_sum_N": {k: round(v, 1) for k, v in held.items()},
                                    "holding_force_N (pull when slip > 0.5 mm)": slip_at if slip_at is not None else "> 40",
                                    "slip_at_end_of_ramp_mm": round(abs(s_end - s0) * 1000, 2),
                                    "simple_estimate_2_mu_F_N": round(2 * 0.25 * grip, 1)}
        print(f"C. grip {grip} N:", res[f"grip_{grip:.0f}N"], flush=True)
    out["C_grip_strength"] = res
    out["C_grip_strength"]["note"] = ("gripper holds still; a force pulling the string's far end is ramped 0 -> 40 N "
                                      "in 4 s; friction coefficient 0.25 (estimate)")


# ---------------------------------------------------------------------------------------------
def pinch_ok(P, p, rot, fingers, warm):
    """IK + collision for one pinch pose with the fingers open and closed. Returns (ok, reason, q)."""
    a = P.arm
    reason, last_q = "no IK solution", warm
    for seed in ([warm] if warm is not None else []) + a.seeds[:5]:
        q, pe, ae = a.solve(seed, p, rot, iters=300)
        if not a.good(pe, ae):
            continue
        hit = P.collision(q, fingers[0]) or P.collision(q, fingers[1])
        if hit is None:
            return True, None, q
        reason, last_q = hit, q
    return False, reason, last_q


def test_D():
    res = {}
    for gripper in ("panda", "slim"):
        fingers = (PANDA_OPEN, PANDA_CLOSED) if gripper == "panda" else (OPEN, CLOSED)
        # sanity check: fingers ON a main must be detected
        P = Planner(gripper, mains=(8,))
        a, b = main_line(8)
        mid = to_world((a + b) / 2)
        fwd8 = dir_world(b - a)
        side = np.cross([0, 0, 1.0], fwd8)
        q = start_pose(P, mid + [0, 0, 0.2], pinch_rot(fwd8), fingers[0])
        q, pe, ae = P.arm.solve(q, mid + side * 0.002, pinch_rot(fwd8), iters=400)   # one finger ON the main
        sanity = P.collision(q, fingers[1])
        # D1 mains stage
        per_main = {}
        for n in range(1, 17):
            P = Planner(gripper, mains=tuple(k for k in range(1, 17) if k != n))
            a, b = main_line(n)                      # head exit, throat exit
            fwd = dir_world(b - a)
            rot = pinch_rot(fwd)
            L = np.linalg.norm(b - a)
            warm, ok, reasons = None, 0, {}
            ss = np.arange(0.010, L - 0.009, 0.020)
            for s in ss:
                p = to_world(a + (b - a) * s / L)
                good, why, q = pinch_ok(P, p, rot, fingers, warm)
                if good:
                    ok += 1
                    warm = q
                else:
                    key = why.split(" (")[0] if why else "?"
                    key = "hits a neighbouring main" if "installed string main" in key else key
                    reasons[key] = reasons.get(key, 0) + 1
            per_main[f"M{n:02d}"] = {"ok": ok, "of": len(ss), "problems": reasons}
        tot = sum(v["ok"] for v in per_main.values())
        n_all = sum(v["of"] for v in per_main.values())
        # D2 cross stage: C10 gaps with mains + C01-C09
        P = Planner(gripper, mains=tuple(range(1, 17)), crosses=tuple(range(1, 10)))
        lo = np.array(HOLES["C10-y"]["local"]["exit"])
        hi = np.array(HOLES["C10+y"]["local"]["exit"])
        ys = sorted(main_line(k)[0][1] + (lo[0] - main_line(k)[0][0]) / (main_line(k)[1][0] - main_line(k)[0][0])
                    * (main_line(k)[1][1] - main_line(k)[0][1]) for k in range(1, 17))
        bounds = [lo[1]] + ys + [hi[1]]
        rot = pinch_rot(dir_world([0, 1, 0]))
        warm, cells_ok, cell_res = None, 0, []
        for i in range(len(bounds) - 1):
            yc = (bounds[i] + bounds[i + 1]) / 2
            z = 0.00175 * (1 if i % 2 else -1) if 0 < i < len(bounds) - 2 else 0.0
            good, why, q = pinch_ok(P, to_world([lo[0], yc, z]), rot, fingers, warm)
            cells_ok += good
            if good:
                warm = q
            cell_res.append({"cell": i, "ok": good, "problem": why})
        res[gripper] = {"sanity_fingers_on_a_main_detected": sanity,
                        "D1_mains_stage": {"ok_positions": tot, "of": n_all, "per_main": per_main},
                        "D2_cross_stage_C10": {"ok_cells": cells_ok, "of": len(cell_res), "cells": cell_res}}
        print(f"D. {gripper}: mains stage {tot}/{n_all} pinch positions OK; C10 cross stage {cells_ok}/{len(cell_res)} "
              f"cells OK; sanity: {sanity}", flush=True)
    out["D_fit_between_strings"] = res


# ---------------------------------------------------------------------------------------------
def test_E():
    res = {}
    P = Planner("slim")
    for n in (8, 9):
        head, throat = hole_world(f"M{n:02d}-head"), hole_world(f"M{n:02d}-throat")
        fwd = head["dir"]                         # from the head toward the throat
        rot = pinch_rot(fwd)
        pts = {}
        # outside the head hole: grasp / push window (pad 4..35 mm outside the frame)
        for s in (0.004, 0.015, 0.025, 0.035):
            pts[f"outside head hole, {s*1000:.0f} mm out"] = head["entry"] - fwd * s
        a, b = head["exit"], throat["exit"]
        L = np.linalg.norm(b - a)
        for s in np.arange(0.004, L - 0.003, 0.020):
            pts[f"inside, {s*1000:.0f} mm from the head wall"] = a + fwd * s
        pts["inside, 4 mm from the throat wall"] = b - fwd * 0.004
        for s in (0.004, 0.015, 0.025):
            pts[f"outside throat hole, {s*1000:.0f} mm out"] = throat["entry"] + fwd * s
        warm, table = None, {}
        for k, p in pts.items():
            good, why, q = pinch_ok(P, p, rot, (OPEN, CLOSED), warm)
            table[k] = "ok" if good else why
            if good:
                warm = q
        # straight-line paths (IK every 1 mm, collision every 2 mm)
        lines = {}
        for name, p0, p1 in (("push outside the head hole (35 -> 4 mm out)", head["entry"] - fwd * 0.035, head["entry"] - fwd * 0.004),
                             ("pull along the whole line inside", a + fwd * 0.004, b - fwd * 0.004)):
            try:
                q0 = start_pose(P, p0, rot, CLOSED)
                qs = P.line(q0, p1, rot, CLOSED, name)
                lines[name] = f"ok ({len(qs)} IK steps)"
            except (Failure, RuntimeError) as e:
                lines[name] = f"FAILED: {e}"
        n_ok = sum(v == "ok" for v in table.values())
        res[f"M{n:02d}"] = {"poses_ok": n_ok, "of": len(table), "poses": table, "straight_lines": lines}
        print(f"E. M{n:02d}: {n_ok}/{len(table)} pinch poses OK; lines: {lines}", flush=True)
        bad = {k: v for k, v in table.items() if v != "ok"}
        if bad:
            print("   not OK:", bad, flush=True)
    out["E_reach_central_mains"] = res


def test_F():
    S, P = Sim(), Planner()
    head, throat = hole_world("M08-head"), hole_world("M08-throat")
    fwd = head["dir"]
    rot = pinch_rot(fwd)
    a, b = head["exit"] + fwd * 0.004, throat["exit"] - fwd * 0.004
    S.set_start(start_pose(P, a + [0, 0, 0.12], rot, OPEN))
    S.fingers(OPEN, "open", 0.4)
    S.wait(0.5, "settle")
    S.run_path(P.line(S.q_cmd, a, rot, OPEN, "down"), 3.0, "down", settle=0.5)
    qs = P.line(S.q_cmd, b, rot, OPEN, "along M08")
    p_plan = np.array([P.arm.fk(q)[0] for q in qs])
    worst = 0.0
    from stringing_experiment import Segment
    seg = Segment("along", qs, np.linalg.norm(b - a) / 0.02)
    t0 = S.data.time
    while S.data.time - t0 < seg.duration + 0.3:
        S.data.ctrl[S.act[:7]] = seg.q_at(S.data.time - t0)
        S.step("along M08")
        pad = S.pad()
        worst = max(worst, float(np.min(np.linalg.norm(p_plan - pad, axis=1))))
    res = {"path_length_mm": round(float(np.linalg.norm(b - a)) * 1000, 1), "speed_mm_s": 20,
           "max_distance_from_planned_path_mm": round(worst * 1000, 3), "robot_contacts": S.robot_hits}
    out["F_physics_inside_path"] = res
    print("F.", res, flush=True)


if __name__ == "__main__":
    t0 = time.time()
    if (RESULTS / "gripper_tests.json").exists():          # keep the results of tests not rerun now
        out.update(json.loads((RESULTS / "gripper_tests.json").read_text()))
    for name, fn in (("A", test_A), ("B", test_B), ("C", test_C), ("D", test_D), ("E", test_E), ("F", test_F)):
        if len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue
        t = time.time()
        fn()
        out.setdefault("seconds", {})[name] = round(time.time() - t, 1)
        save()
    print(f"done in {time.time() - t0:.0f} s -> results/gripper_tests.json")
