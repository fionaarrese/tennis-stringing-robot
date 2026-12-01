"""
c10_sequence.py - plan the full stringing sequence for cross C10 with IK + collision checks.

    .venv\\Scripts\\python.exe gripper_study\\c10_sequence.py            (all setups, all racket states)

For each hardware setup and each racket state, the sequence is planned step by step:
  1. grasp the string outside the racket (the string tip held like a pencil, 'pencil grip')
  2. insert the tip through hole C10-y (straight push along the hole axis)
  3. release it and back away
  4. regrasp it from INSIDE the racket (fingers come down from above and pinch the string)
  5. guide it across the racket: in every gap ('cell') between two mains the fingers pinch the
     string, lift / lower it so the tip passes OVER or UNDER the next main (weaving), push it
     forward, release, slide back, and repeat (like a person weaving the cross by hand)
  6. insert it into the opposite hole C10+y from inside
  7. regrasp it outside the racket and pull it through
Setup 4 (auxiliary shed comb) replaces steps 1-6 by pushing a straight needle across the
opened 'shed' from outside, then pulling it out on the other side.

Every motion is a straight Cartesian line solved by IK every 1 mm (0.5 mm / 0.5 deg accuracy)
and checked for collisions every 2 mm, or a joint-space move (checked every 0.02 rad) between
stations. A step fails if IK fails or anything touches the frame, a string, the comb, the table,
the other arm or the robot itself. The held string is rigid between the finger pads and its
tip; the rest of the string is flexible and not modeled (see README for all simplifications).

Results: gripper_study/results/sequence_results.json and plans.pkl (joint paths, for the
physics check and the screenshots).
"""
import json
import math
import pickle
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from study_setup import (C10_X, GRIPPERS, NEEDLE_LEN, NEEDLE_R, OPEN_EXTRA, OUTER_Y, PAD_CLEAR,  # noqa: E402
                         RACKET_HEIGHT, ROBOT_BASE, SAFE_DZ, STATES, STRING_R, TIP_WEAVE_Z, WALL_Y, World,
                         c10_cells, cross_over, pinch_rot, world_pt)

RESULTS = HERE / "results"
STEP = 0.001
CHECK_EVERY = 2            # collision check every 2 IK steps (2 mm)
JOINT_STEP = 0.02
NEEDLE_STROKE = 0.060
PULL_LENGTH = 0.100
CLOSED = STRING_R          # finger joint when closed on the 1.25 mm string (each finger 0.625 mm from center)
OPEN = STRING_R + OPEN_EXTRA
NEEDLE_CLOSED = NEEDLE_R
NEEDLE_OPEN = NEEDLE_R + OPEN_EXTRA


class Failure(Exception):
    pass


class Planner:
    """Keeps the current pose of each arm, checks every move, and records the plan."""

    def __init__(self, world):
        self.w = world
        self.segments = []          # (arm, kind, qs, finger, held, label)
        self.log = []               # one entry per sequence step
        self.held = {k: None for k in world.arms}
        self.sign = {k: 1 for k in world.arms}

    # --- state helpers ------------------------------------------------------------------
    def set_grip(self, arm, finger, held):
        self.w.finger[arm] = finger
        self.held[arm] = held
        self.w.arms[arm].set_held(held)

    def pad(self, arm):
        return self.w.arms[arm].fk(self.w.q[arm])[0]

    def check_here(self, arm, label):
        hit = self.w.collision()
        if hit:
            raise Failure(f"{label}: {hit}")
        self.segments.append((arm, "hold", [self.w.q[arm].copy()], self.w.finger[arm], self.held[arm], label))

    # --- motions --------------------------------------------------------------------------
    def line(self, arm, p1, label, rot=None, axis=None):
        a = self.w.arms[arm]
        p0 = self.pad(arm)
        n = max(2, int(math.ceil(np.linalg.norm(p1 - p0) / STEP)) + 1)
        qs, q = [], self.w.q[arm].copy()
        for i, u in enumerate(np.linspace(0, 1, n)):
            q, perr, aerr = a.solve(q, (1 - u) * p0 + u * p1, rot=rot, axis=axis)
            if not a.good(perr, aerr):
                raise Failure(f"{label}: IK cannot follow the straight line (error {perr*1000:.1f} mm, "
                              f"{math.degrees(aerr):.1f} deg)")
            qs.append(q)
            if i % CHECK_EVERY == 0 or i == n - 1:
                saved = self.w.q[arm]
                self.w.q[arm] = q
                hit = self.w.collision()
                self.w.q[arm] = saved
                if hit:
                    raise Failure(f"{label}: {hit} (at {np.round(((1-u)*p0+u*p1 - [0,0,RACKET_HEIGHT])*1000,1)} mm)")
        self.w.q[arm] = qs[-1]
        self.segments.append((arm, "line", qs, self.w.finger[arm], self.held[arm], label))

    def joint_move(self, arm, q1):
        q0 = self.w.q[arm]
        n = max(2, int(math.ceil(np.max(np.abs(q1 - q0)) / JOINT_STEP)) + 1)
        qs = [q0 + (q1 - q0) * u for u in np.linspace(0, 1, n)]
        saved = self.w.q[arm]
        for q in qs:
            self.w.q[arm] = q
            hit = self.w.collision()
            if hit:
                self.w.q[arm] = saved
                return None, hit
        self.w.q[arm] = saved
        return qs, None

    def goto(self, arm, p, label, rot=None, axis=None, via_up=0.15):
        """Move to a new station: try IK solutions from several start guesses, each with a
        collision-checked joint-space move. If none works, go to a point above it first and
        come down in a straight line."""
        a = self.w.arms[arm]
        last_hit = "no IK solution"
        for target, then_down in ((p, False), (p + [0, 0, via_up], True)):
            for seed in [self.w.q[arm]] + a.seeds:
                q, perr, aerr = a.solve(seed, target, rot=rot, axis=axis, iters=400)
                if not a.good(perr, aerr):
                    continue
                saved = self.w.q[arm]
                self.w.q[arm] = q
                hit = self.w.collision()
                self.w.q[arm] = saved
                if hit:
                    last_hit = hit
                    continue
                qs, hit = self.joint_move(arm, q)
                if qs is None:
                    last_hit = hit
                    continue
                self.w.q[arm] = q
                self.segments.append((arm, "joint", qs, self.w.finger[arm], self.held[arm], label))
                if then_down:
                    self.line(arm, p, label + " (straight down)", rot=rot, axis=axis)
                return
        raise Failure(f"{label}: no collision-free way to get there (last problem: {last_hit})")

    def park(self, arm, q_park, label):
        qs, hit = self.joint_move(arm, q_park)
        if qs is None:
            # lift straight up first, then try again
            p = self.pad(arm)
            try:
                self.line(arm, p + [0, 0, 0.12], label + " (lift)", rot=self.current_rot(arm))
            except Failure:
                pass
            qs, hit = self.joint_move(arm, q_park)
            if qs is None:
                raise Failure(f"{label}: {hit}")
        self.w.q[arm] = q_park.copy()
        self.segments.append((arm, "joint", qs, self.w.finger[arm], self.held[arm], label))

    def current_rot(self, arm):
        return self.w.arms[arm].fk(self.w.q[arm])[1]

    # --- logging --------------------------------------------------------------------------
    def run_step(self, number, name, arm, fn):
        t0 = time.time()
        n_seg = len(self.segments)
        try:
            extra = fn()
            entry = {"step": number, "name": name, "arm": arm, "ok": True}
            if extra:
                entry.update(extra)
        except Failure as e:
            entry = {"step": number, "name": name, "arm": arm, "ok": False, "detail": str(e)}
        entry["motions"] = len(self.segments) - n_seg
        entry["seconds"] = round(time.time() - t0, 1)
        self.log.append(entry)
        print(f"    {'ok  ' if entry['ok'] else 'FAIL'} {number:>4} {name}" +
              ("" if entry["ok"] else f"  -> {entry['detail']}"), flush=True)
        return entry["ok"]


# ---------------------------------------------------------------------------------------------
def start_pose(world, arm, placed=()):
    """A safe start pose: finger pads 0.25 m above the racket plane, 0.35 m in front of the base,
    pointing down; the first IK solution that touches nothing."""
    a = world.arms[arm]
    d = mujoco.MjData(world.model)
    mujoco.mj_kinematics(world.model, d)
    base = d.xpos[a.base_body][:2].copy()
    toward = -base / np.linalg.norm(base)
    p = np.array([*(base + toward * 0.30), RACKET_HEIGHT + 0.25])
    for seed in a.seeds:
        q, perr, aerr = a.solve(seed, p, rot=pinch_rot([0, 1, 0]), iters=400)
        if a.good(perr, aerr):
            saved = world.q[arm]
            world.q[arm] = q
            hit = world.collision(only=arm)
            if hit == "the two arms collide" and not placed:
                hit = None                    # the other arm is not placed yet
            world.q[arm] = saved
            if not hit:
                return q
    raise RuntimeError(f"no start pose for arm {arm}")


def tip_weave_z(state, cell_index, n_cells):
    """Height at which the tip must pass the main at the far side of this cell."""
    if state == "empty" or cell_index == n_cells - 1:
        return 0.0
    j = cell_index + 1                 # main number (from -y) at the far side of the cell
    return TIP_WEAVE_Z if cross_over(10, j) else -TIP_WEAVE_Z


def pinch_sequence(world, assign, label):
    """Steps 1-7 with pinch regrasps (setups 1, 2, 3). assign(cell or 'outside'/'pull') -> arm."""
    P = Planner(world)
    cells = c10_cells() if world.state != "empty" else [{"index": 0, "lo": -WALL_Y, "hi": WALL_Y,
                                                          "clear_width": 2 * WALL_Y, "lo_wall": True,
                                                          "hi_wall": True}]
    n = len(cells)
    placed = []
    for k in world.arms:
        world.q[k] = start_pose(world, k, placed)
        world.finger[k] = CLOSED
        placed.append(k)
    parks = {k: world.q[k].copy() for k in world.arms}
    hw = {k: GRIPPERS[a.gripper]["pad_hw"] for k, a in world.arms.items()}
    body_hw = {k: GRIPPERS[a.gripper]["body_hw"] for k, a in world.arms.items()}
    tipext = {k: GRIPPERS[a.gripper]["tip_z"] - GRIPPERS[a.gripper]["pad_z"] for k, a in world.arms.items()}

    def back(c, arm):
        return c["lo"] + PAD_CLEAR + (body_hw if c["lo_wall"] else hw)[arm]

    def front(c, arm):
        return c["hi"] - PAD_CLEAR - (body_hw if c["hi_wall"] else hw)[arm]

    arm_out = assign("outside")
    arm_pull = assign("pull")
    first = assign(0)
    tip = {"y": back(cells[0], first) + hw[first] + 0.001, "z": 0.0}     # where the tip ends after step 2
    d_in = np.array([0, 1.0, 0])

    # ---- steps 1-3: outside insertion with a pencil grip ----------------------------------
    pad_end_y = -OUTER_Y - 0.003 - tipext[arm_out]        # fingertips stay 3 mm outside the frame
    f_pen = tip["y"] - pad_end_y

    def s1():
        P.set_grip(arm_out, CLOSED, ("pencil", -0.005, f_pen, STRING_R))
        P.goto(arm_out, world_pt(-OUTER_Y - 0.080 - f_pen), "move the held string to 80 mm outside C10-y", axis=d_in)
        return {"free_string_mm": round(f_pen * 1000, 1)}

    def s2():
        P.line(arm_out, world_pt(-OUTER_Y - 0.030 - f_pen), "approach along the hole axis", axis=d_in)
        P.line(arm_out, world_pt(pad_end_y), "push the tip through C10-y", axis=d_in)
        return {"tip_past_inner_wall_mm": round((tip["y"] + WALL_Y) * 1000, 1)}

    def s3():
        P.set_grip(arm_out, OPEN, None)
        P.check_here(arm_out, "open the fingers")
        P.line(arm_out, P.pad(arm_out) + [0, -0.060, 0], "back away along the hole axis", axis=d_in)
        P.line(arm_out, P.pad(arm_out) + [0, 0, 0.080], "lift", axis=d_in)

    ok = P.run_step("1", "grasp the string outside, go to C10-y", arm_out, s1)
    ok = ok and P.run_step("2", "insert the tip through C10-y", arm_out, s2)
    ok = ok and P.run_step("3", "release and back away", arm_out, s3)
    sequence_ok = ok

    # ---- steps 4-6: regrasp inside, weave across, insert into C10+y ----------------------------
    holding = None                   # arm that is still holding the string (for hand-overs)
    cell_results = []
    for c in cells:
        arm = assign(c["index"])
        g = GRIPPERS[world.arms[arm].gripper]
        last = c["index"] == n - 1
        z_to = tip_weave_z(world.state, c["index"], n)
        if last:
            target = OUTER_Y + 0.003 + body_hw[arm_pull] + hw[arm_pull] + 0.002   # sticks out enough to be pinched outside
        else:
            nxt = cells[c["index"] + 1]
            target = back(nxt, assign(c["index"] + 1)) + hw[assign(c["index"] + 1)] + 0.001
        yb, yf = back(c, arm), front(c, arm)
        number = "4" if c["index"] == 0 else ("6" if last else "5")
        if n == 1:
            number = "4-6"
        name = ("empty racket: regrasp inside, carry across, insert into C10+y from inside" if n == 1 else (f"cell {c['index']:2d} (y {c['lo']*1000:+.0f}..{c['hi']*1000:+.0f} mm, gap {c['clear_width']*1000:.1f} mm)"
                + (": regrasp inside" if number == "4" else ": insert into C10+y from inside" if last
                   else f": weave {'over' if z_to > 0 else 'under'} the next main")))
        cres = {"cell": c["index"], "clear_width_mm": round(c["clear_width"] * 1000, 1), "arm": arm,
                "needed_mm": round((c["clear_width"] - (yf - yb)) * 1000, 1)}

        def do_cell():
            nonlocal holding
            if yf < yb:
                # Fingers do not fit: still place them at the cell center to show what they hit.
                why = (f"the fingertips ({2*g['pad_hw']*1000:.0f} mm along the string, +1 mm clearance each side) "
                       f"do not fit in the {c['clear_width']*1000:.1f} mm gap")
                ym = (c["lo"] + c["hi"]) / 2
                P.set_grip(arm, OPEN, None)
                try:
                    P.goto(arm, world_pt(ym, tip["z"] + SAFE_DZ), "go above the cell", rot=pinch_rot([0, 1, 0]))
                    P.line(arm, world_pt(ym, tip["z"]), "fingers down into the gap", rot=pinch_rot([0, 1, 0]))
                except Failure as e:
                    why += f"; placing them there anyway: {str(e).split(': ', 1)[-1]}"
                raise Failure(why)
            if not last and target + STRING_R + 0.0005 > cells[c["index"] + 1]["hi"]:
                raise Failure("the next gap is too short: the tip would reach the main after it before it can be regrasped")
            # Find a pinch orientation (string along +hand x or -hand x) that works.
            errors = []
            for sign in (1, -1):
                saved = (dict(world.q), dict(world.finger), dict(P.held), len(P.segments), dict(tip), holding)
                try:
                    rot = pinch_rot([0, sign, 0])
                    P.sign[arm] = sign
                    P.set_grip(arm, OPEN, None)
                    if holding != arm or holding is None:
                        P.goto(arm, world_pt(yb, tip["z"] + SAFE_DZ), "go above the cell", rot=rot)
                    else:
                        P.line(arm, world_pt(yb, tip["z"] + SAFE_DZ), "move above the cell", rot=rot)
                    P.line(arm, world_pt(yb, tip["z"]), "fingers down beside the string (open)", rot=rot)
                    strokes = 0
                    while True:
                        f = tip["y"] - yb
                        stroke = min(yf - yb, target - tip["y"])
                        P.set_grip(arm, CLOSED, ("pinch", -g["pad_hw"], f, STRING_R) if sign > 0
                                   else ("pinch", -f, g["pad_hw"], STRING_R))
                        P.check_here(arm, "close the fingers on the string")
                        if holding is not None and holding != arm:
                            # hand-over: the other arm lets go only now
                            other = holding
                            P.set_grip(other, OPEN, None)
                            P.check_here(other, "other arm opens")
                            P.line(other, P.pad(other) + [0, 0, SAFE_DZ], "other arm lifts", rot=P.current_rot(other))
                            P.park(other, parks[other], "other arm parks")
                            holding = None
                        if strokes == 0 and abs(z_to - tip["z"]) > 1e-9:
                            P.line(arm, world_pt(yb, z_to), f"move the string {'up' if z_to > tip['z'] else 'down'} "
                                   "to weave height", rot=rot)
                            tip["z"] = z_to
                        P.line(arm, world_pt(yb + stroke, tip["z"]), "push the string forward", rot=rot)
                        tip["y"] += stroke
                        strokes += 1
                        if tip["y"] >= target - 1e-6:
                            break
                        P.set_grip(arm, OPEN, None)
                        P.check_here(arm, "open")
                        P.line(arm, world_pt(yb, tip["z"]), "slide back (open)", rot=rot)
                    holding = arm
                    return {"strokes": strokes, "pinch_sign": sign}
                except Failure as e:
                    errors.append(str(e))
                    world.q.update(saved[0])
                    world.finger.update(saved[1])
                    P.held.update(saved[2])
                    del P.segments[saved[3]:]
                    tip.update(saved[4])
                    holding = saved[5]
                    for k in world.arms:
                        world.arms[k].set_held(P.held[k])
            raise Failure(" | ".join(errors[:1]))

        def cell_step():
            out = do_cell()
            nxt_arm = assign(c["index"] + 1) if not last else arm_pull
            if nxt_arm == arm and not last:
                # same arm continues: open, lift, the string stays where it is
                P.set_grip(arm, OPEN, None)
                P.check_here(arm, "open")
                P.line(arm, P.pad(arm) + [0, 0, SAFE_DZ], "lift", rot=P.current_rot(arm))
                nonlocal holding
                holding = None
            return out

        ok_cell = P.run_step(number, name, arm, cell_step)
        cres["ok"] = ok_cell
        cres["detail"] = P.log[-1].get("detail")
        cres["strokes"] = P.log[-1].get("strokes")
        cell_results.append(cres)
        if not ok_cell:
            sequence_ok = False
            # carry on as if the cell had been done, so every cell gets its own verdict
            tip["y"], tip["z"] = target, z_to
            holding = None
            for k in world.arms:
                P.set_grip(k, OPEN, None)
                try:
                    P.park(k, parks[k], "recover: park")
                except Failure:
                    world.q[k] = parks[k].copy()

    # ---- step 7: pull through from outside -------------------------------------------------
    def s7():
        nonlocal holding
        if holding is not None:
            P.set_grip(holding, OPEN, None)
            P.check_here(holding, "open")
            P.line(holding, P.pad(holding) + [0, 0, SAFE_DZ], "lift out of the racket", rot=P.current_rot(holding))
            holding = None
        y = OUTER_Y + 0.003 + body_hw[arm_pull]
        errors = []
        for sign in (1, -1):
            n_seg = len(P.segments)
            q_saved = world.q[arm_pull].copy()
            try:
                rot = pinch_rot([0, sign, 0])
                P.set_grip(arm_pull, OPEN, None)
                P.goto(arm_pull, world_pt(y, SAFE_DZ), "go above the tip outside C10+y", rot=rot)
                P.line(arm_pull, world_pt(y, 0.0), "fingers down beside the tip (open)", rot=rot)
                f = tip["y"] - y
                ghw = hw[arm_pull]
                P.set_grip(arm_pull, CLOSED, ("pinch", -ghw, f, STRING_R) if sign > 0 else ("pinch", -f, ghw, STRING_R))
                P.check_here(arm_pull, "close on the tip")
                P.line(arm_pull, world_pt(y + PULL_LENGTH, 0.0), "pull the string through", rot=rot)
                return {"tip_outside_mm": round((tip['y'] - OUTER_Y) * 1000, 1)}
            except Failure as e:
                errors.append(str(e))
                del P.segments[n_seg:]
                world.q[arm_pull] = q_saved
        raise Failure(errors[0])

    if sequence_ok or True:
        ok7 = P.run_step("7", "regrasp outside C10+y and pull through", arm_pull, s7)
        sequence_ok = sequence_ok and ok7
    return {"label": label, "ok": sequence_ok, "steps": P.log, "cells": cell_results}, P.segments


def needle_sequence(world, label):
    """Setup 4: shed comb + straight needle, all handling from OUTSIDE the racket (arm A)."""
    P = Planner(world)
    arm = "A"
    world.q[arm] = start_pose(world, arm)
    world.finger[arm] = NEEDLE_OPEN
    hw = GRIPPERS[world.arms[arm].gripper]["pad_hw"]
    body_hw = GRIPPERS[world.arms[arm].gripper]["body_hw"]
    y_push = -OUTER_Y - 0.003 - body_hw       # pad position at the END of a push stroke (fingers outside)
    y_pull = OUTER_Y + 0.003 + body_hw        # pad position at the START of a pull stroke
    needle = {"tip": -OUTER_Y - 0.030}         # needle tip starts 30 mm outside C10-y

    def held(pad_y, sign):
        a, b = needle["tip"] - NEEDLE_LEN - pad_y, needle["tip"] - pad_y
        return ("pinch", a, b, NEEDLE_R) if sign > 0 else ("pinch", -b, -a, NEEDLE_R)

    state = {"sign": 1}

    def strokes(y0, until, name):
        """Repeated pinch-push-release-slide back strokes with the pad between y0 and y0+S."""
        n = 0
        sign = state["sign"]
        rot = pinch_rot([0, sign, 0])
        while not until():
            P.set_grip(arm, NEEDLE_CLOSED, held(y0, sign))
            P.check_here(arm, "close on the needle")
            P.line(arm, world_pt(y0 + NEEDLE_STROKE, 0.0), name, rot=rot)
            needle["tip"] += NEEDLE_STROKE
            n += 1
            P.set_grip(arm, NEEDLE_OPEN, None)
            P.check_here(arm, "open")
            if not until():
                P.line(arm, world_pt(y0, 0.0), "slide back (open)", rot=rot)
        return n

    def station(y, name):
        errors = []
        for sign in (1, -1):
            n_seg, q_saved = len(P.segments), world.q[arm].copy()
            try:
                rot = pinch_rot([0, sign, 0])
                P.set_grip(arm, NEEDLE_OPEN, None)
                P.goto(arm, world_pt(y, SAFE_DZ), f"go above {name}", rot=rot)
                P.line(arm, world_pt(y, 0.0), "fingers down beside the needle (open)", rot=rot)
                state["sign"] = sign
                return
            except Failure as e:
                errors.append(str(e))
                del P.segments[n_seg:]
                world.q[arm] = q_saved
        raise Failure(errors[0])

    def s1():
        station(y_push - NEEDLE_STROKE, "the push station outside C10-y")

    def s2():
        k = strokes(y_push - NEEDLE_STROKE, lambda: needle["tip"] >= OUTER_Y + 0.030,
                    "push the needle across the opened shed")
        return {"push_strokes": k, "needle_tip_outside_mm": round((needle["tip"] - OUTER_Y) * 1000, 1)}

    def s3():
        P.line(arm, P.pad(arm) + [0, 0, SAFE_DZ], "lift", rot=P.current_rot(arm))
        station(y_pull, "the needle tip outside C10+y")

    def s4():
        k = strokes(y_pull, lambda: needle["tip"] - NEEDLE_LEN > OUTER_Y + 0.003,
                    "pull the needle (and the string behind it) out")
        return {"pull_strokes": k}

    ok = P.run_step("1", "grasp the needle outside C10-y", arm, s1)
    ok = ok and P.run_step("2", "push the needle straight across through C10-y and C10+y", arm, s2)
    ok = ok and P.run_step("3", "release, move to the other side", arm, s3)
    ok = ok and P.run_step("4", "pull the needle and string through", arm, s4)
    return {"label": label, "ok": ok, "steps": P.log}, P.segments


# ---------------------------------------------------------------------------------------------
ARM_B_CANDIDATES = [(x, y) for y in (0.45, 0.55) for x in (-0.25, -0.05, 0.15, 0.35)]


def choose_arm_b(gripper):
    """Pick a base for arm B (on the +y side): it must reach a middle cell, the last cell and the
    outside of C10+y with a pinch, collision-free (quick check in the mains state)."""
    best = None
    for base in ARM_B_CANDIDATES:
        w = World("empty", gripper, arm_b=base)
        try:
            w.q["A"] = start_pose(w, "A")
            w.q["B"] = start_pose(w, "B", ["A"])
        except RuntimeError as e:
            print(f"    arm B at {base}: {e}", flush=True)
            continue
        score = 0
        b = w.arms["B"]
        for y in (0.010, 0.100, OUTER_Y + 0.013):
            for sign in (1, -1):
                ok_here = False
                for seed in [w.q["B"]] + b.seeds[:6]:
                    q, pe, ae = b.solve(seed, world_pt(y, 0.0), rot=pinch_rot([0, sign, 0]), iters=300)
                    if b.good(pe, ae):
                        w.q["B"], saved = q, w.q["B"]
                        hit = w.collision()
                        w.q["B"] = saved
                        if not hit:
                            ok_here = True
                            break
                if ok_here:
                    score += 1
                    break
        dist = math.hypot(*base)
        print(f"    arm B at {base}: {score}/3 test poses reachable", flush=True)
        if best is None or (score, -dist) > (best[0], -best[2]):
            best = (score, base, dist)
    return best[1]


def run_all():
    RESULTS.mkdir(exist_ok=True)
    out = {"date": time.strftime("%Y-%m-%d"), "robot_base_A": ROBOT_BASE, "racket_height": RACKET_HEIGHT,
           "c10_x_mm": round(C10_X * 1000, 1), "cells": [{k: (round(v * 1000, 1) if k != "index" else v)
                                                       for k, v in c.items()} for c in c10_cells()],
           "setups": {}}
    plans = {}
    if (RESULTS / "sequence_results.json").exists() and (RESULTS / "plans.pkl").exists():
        old = json.loads((RESULTS / "sequence_results.json").read_text())
        out["setups"], out["arm_B_base"] = old.get("setups", {}), old.get("arm_B_base", {})
        plans = pickle.loads((RESULTS / "plans.pkl").read_bytes())
        print("resuming: already done:", sorted(plans), flush=True)
    t_all = time.time()

    def done(key, state):
        return (key, state) in plans and state in out["setups"].get(key, {})

    def record(key, state, result, segs):
        out["setups"].setdefault(key, {})[state] = result
        plans[(key, state)] = segs
        (RESULTS / "sequence_results.json").write_text(json.dumps(out, indent=1))
        with open(RESULTS / "plans.pkl", "wb") as f:
            pickle.dump(plans, f)

    for gripper, key in (("panda", "1_one_panda_standard"), ("slim", "2_one_panda_slim")):
        for state in STATES:
            if done(key, state):
                continue
            print(f"\n=== {key} / {state} ===", flush=True)
            w = World(state, gripper)
            res, segs = pinch_sequence(w, lambda c: "A", f"one Panda, {GRIPPERS[gripper]['label']}")
            record(key, state, res, segs)

    for gripper, key in (("panda", "3a_two_pandas_standard"), ("slim", "3b_two_pandas_slim")):
        if all(done(key, st) for st in STATES):
            continue
        base_b = out.get("arm_B_base", {}).get(key)
        if base_b is None:
            print(f"\n=== {key}: choosing the base of arm B ===", flush=True)
            base_b = choose_arm_b(gripper)
            out.setdefault("arm_B_base", {})[key] = base_b

        def assign(c):
            if c == "outside":
                return "A"
            if c == "pull":
                return "B"
            return "A" if c <= 8 else "B"          # cells 0-8 on the -y side (arm A), 9-16 arm B

        for state in STATES:
            if done(key, state):
                continue
            print(f"\n=== {key} / {state} (arm B at {base_b}) ===", flush=True)
            w = World(state, gripper, arm_b=base_b)
            if state == "empty":
                res, segs = pinch_sequence(w, lambda c: {"outside": "A", "pull": "B"}.get(c, "A"),
                                           f"two Pandas, {GRIPPERS[gripper]['label']}")
            else:
                res, segs = pinch_sequence(w, assign, f"two Pandas, {GRIPPERS[gripper]['label']}")
            record(key, state, res, segs)

    for state in STATES:
        if done("4_one_panda_shed_comb", state):
            continue
        print(f"\n=== 4_one_panda_shed_comb / {state} ===", flush=True)
        w = World(state, "panda", shed=state != "empty")
        res, segs = needle_sequence(w, "one Panda (standard fingers) + shed comb + needle")
        record("4_one_panda_shed_comb", state, res, segs)
        if state != "empty":
            print(f"--- control: the same needle WITHOUT the comb / {state} ---", flush=True)
            w = World(state, "panda", shed=False)
            res, segs = needle_sequence(w, "control: needle without the comb")
            record("4x_needle_without_comb", state, res, segs)
    print(f"\nDone in {time.time() - t_all:.0f} s. Wrote results/sequence_results.json and plans.pkl")


if __name__ == "__main__":
    only = sys.argv[1:]
    if only:
        # quick single run:  c10_sequence.py <panda|slim|needle> <state>
        kind, state = only[0], only[1]
        if kind == "needle":
            w = World(state, "panda", shed=state != "empty")
            r, _ = needle_sequence(w, "test")
        else:
            w = World(state, kind)
            r, _ = pinch_sequence(w, lambda c: "A", "test")
        print("SEQUENCE OK" if r["ok"] else "SEQUENCE NOT FEASIBLE")
    else:
        run_all()
