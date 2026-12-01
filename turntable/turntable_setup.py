"""
turntable_setup.py - the flat racket on a TURNTABLE, like a real stringing machine.

The robot stays fixed at the best single-arm position from the reachability
study. The racket can be turned around a vertical axis through the center of
its head (where a stringing machine's turntable is). Nothing in the existing
files is changed: this builds on reachability/horizontal_setup.py and
reachability/reachability_core.py.

Racket angle:
    0 deg   = the same orientation as in the reachability study
              (head tip toward +x, handle toward -x)
    180 deg = turned half a turn (handle toward +x)
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "reachability"))
sys.path.insert(0, str(PROJECT))

from horizontal_setup import build_horizontal_spec, horizontal_holes, place  # noqa: E402
from reachability_core import (APPROACH_DIST, ARM, INSERT_SPEED, PASS_DIST,  # noqa: E402
                               SETTLE_TIME, Evaluator, Monitor, Segment)

_best = json.loads((PROJECT / "reachability" / "results" / "results.json").read_text())["setups"]["best_single"]
ROBOT_BASE = tuple(_best["bases"][0])     # (+0.30, -0.10) m from the head center
RACKET_HEIGHT = _best["height"]           # 0.55 m above the robot's floor
FAR_DIST = 0.080                          # the approach starts 80 mm in front of the hole


def rotz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def turntable_quat(deg):
    a = math.radians(deg)
    return [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]


def cross_holes(angle_deg, height=RACKET_HEIGHT):
    """The 38 cross-string holes, in world coordinates, with the racket turned by angle_deg."""
    rot = rotz(angle_deg)
    lift = np.array([0.0, 0.0, height])
    holes = []
    for h in horizontal_holes(height):
        if h["kind"] != "cross":
            continue
        loc = h["local"]
        h["world"] = {k: (rot @ np.array(loc[k]) + lift).tolist() for k in ("center", "entry", "exit")}
        h["world"]["direction"] = (rot @ np.array(loc["direction"])).tolist()
        holes.append(h)
    return holes


def build_turntable_spec(angle_deg=0.0):
    """Scene with the racket on a turntable at angle_deg (for the viewer and screenshots)."""
    spec = build_horizontal_spec(RACKET_HEIGHT, ROBOT_BASE)
    spec.body("racket").quat = turntable_quat(angle_deg)
    # Hole markers: rotate the ones made for 0 deg. Cross holes keep their color,
    # main-string holes (not part of this experiment) are made faint.
    rot = rotz(angle_deg)
    lift = np.array([0.0, 0.0, RACKET_HEIGHT])
    for site in spec.sites:
        if site.name.startswith("hole_"):
            site.pos = (rot @ (np.array(site.pos) - lift) + lift).tolist()
            if site.name.startswith("hole_M"):
                site.rgba = [0.6, 0.6, 0.6, 0.25]
    # Turntable: a post and a disc under the head center instead of the post under the handle.
    spec.delete(spec.geom("stand"))
    post_h = RACKET_HEIGHT - 0.06
    spec.worldbody.add_geom(name="turntable_post", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                            pos=[0, 0, post_h / 2], size=[0.03, post_h / 2, 0],
                            rgba=[0.45, 0.45, 0.48, 1], contype=0, conaffinity=0)
    spec.worldbody.add_geom(name="turntable_disc", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                            pos=[0, 0, post_h + 0.005], size=[0.12, 0.005, 0],
                            rgba=[0.55, 0.55, 0.58, 1], contype=0, conaffinity=0)
    return spec


def set_turntable(model, angle_deg):
    """Turn the racket in an already compiled model (the racket body has no joint)."""
    model.body_quat[model.body("racket").id] = turntable_quat(angle_deg)


class TurntableEvaluator(Evaluator):
    """The 3-level hole test from the reachability study, for the 38 cross holes,
    with the racket at any turntable angle. One extra requirement (point 6 of the
    task): the robot must also be able to APPROACH each hole, moving the probe
    in a straight line along the hole axis from 80 mm out to the start of the
    insertion, with the right probe direction and without collisions."""

    def __init__(self, angle_deg=0.0):
        super().__init__(height=RACKET_HEIGHT, base=ROBOT_BASE)
        self.set_angle(angle_deg)

    def set_angle(self, angle_deg):
        place(self.model, ROBOT_BASE, RACKET_HEIGHT)
        set_turntable(self.model, angle_deg)
        self.base = np.array([ROBOT_BASE[0], ROBOT_BASE[1], 0.0])
        self.height = RACKET_HEIGHT
        self.angle = angle_deg
        self.holes = cross_holes(angle_deg)

    def evaluate_hole(self, h, warm=None):
        """Like the reachability study, but every candidate arm pose must pass
        BOTH the straight push AND the straight approach (80 mm -> 30 mm out)."""
        d, approach, through = self.targets(h)
        far = approach - d * (FAR_DIST - APPROACH_DIST)
        seeds = ([warm] if warm is not None else []) + [self.home] + self.random_seeds
        sols = self.aligned_solutions(approach, d, seeds, stop_after=8)
        if not sols:
            kind, why = self.diagnose(approach, d)
            return {"level": 0, "reason": kind, "detail": why}
        best_failure = {"level": 0, "reason": "insertion path", "detail": "start pose works but the straight push does not"}
        for q0 in sols:
            qs, ok = self.straight_push(q0, approach, through, d)
            if not ok:
                continue
            hit = self.first_collision(qs)
            if hit:
                best_failure = {"level": 1, "reason": "collision", "detail": hit, "path": qs}
                continue
            back, ok = self.straight_push(q0, approach, far, d)   # solved backward from the start pose
            if not ok:
                best_failure = {"level": 1, "reason": "approach", "detail": "cannot move in along the hole axis", "path": qs}
                continue
            hit = self.first_collision(back)
            if hit:
                best_failure = {"level": 1, "reason": "approach", "detail": f"collision while approaching: {hit}", "path": qs}
                continue
            return {"level": 2, "path": qs, "approach_path": back[::-1]}
        return best_failure

    def verify_in_physics(self, h, qs, approach_qs=None):
        """Physics simulation of approach + insertion with the real controller."""
        m = self.model
        data = mujoco.MjData(m)
        start = approach_qs[0] if approach_qs else qs[0]
        data.qpos[ARM] = start
        data.ctrl[ARM] = start
        data.ctrl[7] = 0.0
        mujoco.mj_forward(m, data)
        monitor = Monitor(m, [h])
        segs = [Segment("settle", [start], SETTLE_TIME)]
        if approach_qs:
            segs.append(Segment("approach", approach_qs, (FAR_DIST - APPROACH_DIST) / 0.02))
        _, approach, through = self.targets(h)
        segs.append(Segment("insert", qs, np.linalg.norm(through - approach) / INSERT_SPEED, h["name"]))
        for seg in segs:
            t0 = data.time
            while data.time - t0 < seg.duration:
                data.ctrl[ARM] = seg.q_at(data.time - t0)
                mujoco.mj_step(m, data)
                monitor.update(data, seg)
        r = monitor.results[h["name"]]
        ok = r["max_depth"] > 0.010 and not r["contacts"] and not monitor.other_contacts
        return ok, r["max_offset"]

    def report(self):
        out, warm = [], None
        for h in self.holes:
            r = self.evaluate_hole(h, warm)
            entry = {"name": h["name"], "level": r["level"], "reason": r.get("reason"), "detail": r.get("detail")}
            if r["level"] == 2:
                warm = r["path"][0]
                ok, offset = self.verify_in_physics(h, r["path"], r.get("approach_path"))
                if not ok:
                    # The pose found from the previous hole can be close to a singularity
                    # (the joints must move fast for tiny probe motions, the motors lag and
                    # the probe drifts into the wall). Retry once with a fresh start pose.
                    r2 = self.evaluate_hole(h, None)
                    if r2["level"] == 2:
                        ok, offset = self.verify_in_physics(h, r2["path"], r2.get("approach_path"))
                        if ok:
                            warm = r2["path"][0]
                if ok:
                    entry["level"] = 3
                    entry["max_offset_mm"] = round(offset * 1000, 3)
                else:
                    entry["reason"], entry["detail"] = "physics", "contact or did not pass in the physics simulation"
            out.append(entry)
        return out
