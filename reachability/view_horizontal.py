"""
view_horizontal.py - watch the Panda pass the probe through the flat racket.

    .venv\\Scripts\\python.exe reachability\\view_horizontal.py                 (current position)
    .venv\\Scripts\\python.exe reachability\\view_horizontal.py --setup best_single
    .venv\\Scripts\\python.exe reachability\\view_horizontal.py --setup arm_A
    .venv\\Scripts\\python.exe reachability\\view_horizontal.py --setup arm_B
    .venv\\Scripts\\python.exe reachability\\view_horizontal.py --base 0.4 0.3 --height 0.25
    add --holes C05+y,C06+y to only show some holes

For every hole that this robot position can reach, the robot is placed in front
of the hole, the straight push is simulated with physics (motors, gravity,
contacts) and then pulled back. Between holes the robot JUMPS to the next start
pose: this script checks each hole on its own, it does not plan a collision-free
path from one hole to the next.
Two-arm setups are shown one arm at a time (arm_A, arm_B); no second arm is built.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from horizontal_setup import CURRENT_BASE, CURRENT_HEIGHT  # noqa: E402
from reachability_core import ARM, INSERT_SPEED, RETRACT_SPEED, Evaluator, Segment  # noqa: E402


def pick_setup(args):
    if args.base:
        return tuple(args.base), args.height
    if args.setup == "current":
        return CURRENT_BASE, CURRENT_HEIGHT
    results = json.loads((HERE / "results" / "results.json").read_text())["setups"]
    if args.setup == "best_single":
        s = results["best_single"]
        return tuple(s["bases"][0]), s["height"]
    s = results["two_arms"]
    return tuple(s["bases"][0 if args.setup == "arm_A" else 1]), s["height"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", default="current", choices=["current", "best_single", "arm_A", "arm_B"])
    parser.add_argument("--base", type=float, nargs=2, metavar=("X", "Y"), help="robot base relative to head center")
    parser.add_argument("--height", type=float, default=CURRENT_HEIGHT, help="racket height above the robot base")
    parser.add_argument("--holes", default=None, help="comma-separated hole names (default: all)")
    args = parser.parse_args()

    base, height = pick_setup(args)
    print(f"Robot base at ({base[0]:+.2f}, {base[1]:+.2f}) m from the head center, racket {height:.2f} m up")
    ev = Evaluator(height=height, base=base)
    ev.set_config(base, height)
    holes = ev.holes if not args.holes else [h for h in ev.holes if h["name"] in args.holes.split(",")]

    print("Checking which holes this position can reach (IK + collisions) ...")
    plans, warm = [], None
    for h in holes:
        r = ev.evaluate_hole(h, warm)
        if r["level"] >= 2:
            plans.append((h, r["path"]))
            warm = r["path"][0]
    print(f"{len(plans)} of {len(holes)} holes reachable without collisions. Opening the viewer ...")

    model = ev.model
    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [base[0] / 2, base[1] / 2, height]
        viewer.cam.distance = 1.6
        viewer.cam.elevation = -35
        for h, qs in plans:
            if not viewer.is_running():
                break
            print("  hole", h["name"])
            data.qpos[:] = 0
            data.qvel[:] = 0
            data.qpos[ARM] = qs[0]
            data.ctrl[ARM] = qs[0]
            data.ctrl[7] = 0.0
            mujoco.mj_forward(model, data)
            _, approach, through = ev.targets(h)
            length = np.linalg.norm(through - approach)
            for seg in (Segment("settle", [qs[0]], 0.3), Segment("insert", qs, length / INSERT_SPEED),
                        Segment("retract", qs[::-1], length / RETRACT_SPEED)):
                start = data.time
                while data.time - start < seg.duration and viewer.is_running():
                    t0 = time.time()
                    data.ctrl[ARM] = seg.q_at(data.time - start)
                    mujoco.mj_step(model, data)
                    viewer.sync()
                    time.sleep(max(0.0, model.opt.timestep - (time.time() - t0)))
        print("Done. Close the window to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
