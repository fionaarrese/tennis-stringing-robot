"""
verify_physics.py - replay the planned C10 sequences in the MuJoCo physics simulation.

    .venv\\Scripts\\python.exe gripper_study\\verify_physics.py

Run after c10_sequence.py. Only sequences that passed the IK + collision planning are replayed.
The arm(s) follow the planned joint paths with the real position controllers (motors, gravity
compensation, contacts), like the physics checks of the earlier studies. A sequence is VERIFIED
when, over the whole replay, nothing on the robot or the held string/needle touches the frame,
a string, the comb, the table or the other arm, and during every straight move the finger pads
stay within 1 mm of the planned straight path (sideways deviation; being a little behind in time
along the path is normal for a position-controlled arm and is reported separately).

Speeds: straight moves 15 mm/s, joint moves 0.6 rad/s (fastest joint) + 0.6 s to settle,
open/close 0.3 s.
Writes results/physics_results.json.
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
sys.path.insert(0, str(HERE.parent))

from stringing_experiment import Segment  # noqa: E402
from study_setup import World  # noqa: E402

RESULTS = HERE / "results"
LINE_SPEED = 0.015
JOINT_SPEED = 0.6
GRIP_TIME = 0.3
MAX_TRACK = 0.001
SETTLE_AFTER_JOINT = 0.6


def world_for(key, state, arm_b):
    gripper = "slim" if "slim" in key else "panda"
    shed = key.startswith("4_") and state != "empty"
    if key.startswith("3"):
        return World(state, gripper, arm_b=tuple(arm_b[key]))
    return World(state, gripper, shed=shed)


def dist_to_path(p, pts):
    """Shortest distance from p to the polyline pts."""
    a, b = pts[:-1], pts[1:]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18), 0, 1)
    return float(np.min(np.linalg.norm(a + ab * t[:, None] - p, axis=1)))


def replay(w, segments):
    m = w.model
    d = mujoco.MjData(m)
    arms = w.arms
    # start: every arm at the first pose it appears with
    first = {}
    for arm, _, qs, _, _, _ in segments:
        first.setdefault(arm, qs[0])
    for k, a in arms.items():
        d.qpos[a.qadr] = first.get(k, a.home)
        d.ctrl[a.act[:7]] = d.qpos[a.qadr]
    finger = {k: None for k in arms}
    held = {k: None for k in arms}
    mujoco.mj_forward(m, d)
    robot_of = {}
    for k, a in arms.items():
        for b in a.bodies:
            robot_of[b] = k
    contacts, worst_track, worst_lag, sim_time = [], 0.0, 0.0, 0.0
    for arm, kind, qs, f, h, label in segments:
        a = arms[arm]
        if finger[arm] != f:
            finger[arm] = f
            d.ctrl[a.act[7]] = 255 * f / 0.04
        if held[arm] != h:
            held[arm] = h
            a.set_held(h)
        if kind == "line":
            pads = [a.fk(q)[0] for q in (qs[0], qs[-1])]
            dur = max(0.2, np.linalg.norm(pads[1] - pads[0]) / LINE_SPEED)
        elif kind == "joint":
            dur = max(0.3, float(np.max(np.abs(np.array(qs[-1]) - np.array(qs[0])))) / JOINT_SPEED)
        else:
            dur = GRIP_TIME
        seg = Segment(label, qs, dur)
        path = np.array([a.fk(q)[0] for q in qs]) if kind == "line" else None
        if path is not None and len(path) == 1:
            path = np.vstack([path, path])
        t0 = d.time
        # after a joint-space move the arm settles before the next straight move, like the 0.5 s
        # settle time of the original experiment
        extra = SETTLE_AFTER_JOINT if kind == "joint" else (0.15 if kind == "line" else 0.0)
        while d.time - t0 < dur + extra:
            d.ctrl[a.act[:7]] = seg.q_at(d.time - t0)
            mujoco.mj_step(m, d)
            for c in d.contact[:d.ncon]:
                g1, g2 = c.geom1, c.geom2
                if c.dist > 0:
                    continue
                r1, r2 = robot_of.get(m.geom_bodyid[g1]), robot_of.get(m.geom_bodyid[g2])
                hit = None
                if (g1 in w.obstacles and r2) or (g2 in w.obstacles and r1):
                    og, rg = (g1, g2) if g1 in w.obstacles else (g2, g1)
                    hit = f"{w.part(rg)} touches the {w.what(og)}"
                elif w.floor in (g1, g2) and (r1 or r2):
                    b = m.geom_bodyid[g2 if g1 == w.floor else g1]
                    if b not in [x.base_body for x in arms.values()]:
                        hit = "arm touches the table"
                elif r1 and r2 and r1 != r2:
                    hit = "the two arms touch"
                if hit and (not contacts or contacts[-1]["what"] != hit):
                    contacts.append({"what": hit, "during": label, "t": round(d.time, 2)})
            if kind == "line":
                actual = d.site_xpos[a.site].copy()
                worst_track = max(worst_track, dist_to_path(actual, path))
                worst_lag = max(worst_lag, float(np.linalg.norm(a.fk(seg.q_at(d.time - t0))[0] - actual)))
        sim_time = d.time
    return {"verified": not contacts and worst_track < MAX_TRACK, "contacts": contacts[:10],
            "n_contact_events": len(contacts), "max_pad_path_deviation_mm": round(worst_track * 1000, 3),
            "max_pad_lag_behind_plan_mm": round(worst_lag * 1000, 3),
            "simulated_seconds": round(sim_time, 1)}


def main():
    res = json.loads((RESULTS / "sequence_results.json").read_text())
    plans = pickle.loads((RESULTS / "plans.pkl").read_bytes())
    out = {}
    for (key, state), segs in plans.items():
        r = res["setups"][key][state]
        if not r["ok"]:
            continue
        t0 = time.time()
        w = world_for(key, state, res.get("arm_B_base", {}))
        pr = replay(w, segs)
        pr["wall_seconds"] = round(time.time() - t0, 1)
        out.setdefault(key, {})[state] = pr
        print(f"{key:28s} {state:14s} {'VERIFIED' if pr['verified'] else 'NOT VERIFIED'}  "
              f"off-path {pr['max_pad_path_deviation_mm']} mm (lag {pr['max_pad_lag_behind_plan_mm']} mm), {pr['n_contact_events']} contact events, "
              f"{pr['simulated_seconds']} s simulated" + (f"  first: {pr['contacts'][0]}" if pr["contacts"] else ""),
              flush=True)
        (RESULTS / "physics_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
