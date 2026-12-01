"""
view_turntable.py - watch one fixed Panda do all cross-string holes with a turntable.

    .venv\\Scripts\\python.exe turntable\\view_turntable.py
    .venv\\Scripts\\python.exe turntable\\view_turntable.py --holes C17+y,C18+y   (only some holes)

Uses turntable/results/results.json (run cross_rotation_study.py first):
  1. racket at 0 deg: the robot does every hole verified at 0 deg,
  2. the turntable turns the racket 180 deg (animated),
  3. the robot does the holes that are only verified at 180 deg.
For each hole: approach along the hole axis, push through, pull back (physics
simulation). Between holes the robot JUMPS to the next start pose: moving from
hole to hole is not planned yet.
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
from turntable_setup import (APPROACH_DIST, ARM, FAR_DIST, INSERT_SPEED, RACKET_HEIGHT,  # noqa: E402
                             Segment, TurntableEvaluator, build_turntable_spec, rotz, set_turntable)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holes", default=None, help="comma-separated cross hole names (default: all)")
    args = parser.parse_args()
    results = json.loads((HERE / "results" / "results.json").read_text())
    wanted = set(args.holes.split(",")) if args.holes else None

    # Which holes to do at which angle: everything possible at 0 deg, the rest at 180 deg.
    plan = {0: [], 180: []}
    for r in results["combined"]:
        if wanted and r["name"] not in wanted or not r["verified_at"]:
            continue
        plan[0 if 0 in r["verified_at"] else 180].append(r["name"])

    model = build_turntable_spec(0).compile()
    data = mujoco.MjData(model)
    marker_ids = [i for i in range(model.nsite) if model.site(i).name.startswith("hole_")]
    marker_pos0 = model.site_pos[marker_ids].copy()
    lift = np.array([0.0, 0.0, RACKET_HEIGHT])

    def turn_racket(deg):
        set_turntable(model, deg)
        model.site_pos[marker_ids] = (marker_pos0 - lift) @ rotz(deg).T + lift

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.15, -0.05, 0.45]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.7, 145, -28

        def run(segments):
            for seg in segments:
                start = data.time
                while data.time - start < seg.duration and viewer.is_running():
                    t0 = time.time()
                    data.ctrl[ARM] = seg.q_at(data.time - start)
                    mujoco.mj_step(model, data)
                    viewer.sync()
                    time.sleep(max(0.0, model.opt.timestep - (time.time() - t0)))

        for angle in (0, 180):
            if angle == 180 and plan[180]:
                print("Turning the racket 180 deg ...")
                for k in range(121):
                    turn_racket(180 * k / 120)
                    mujoco.mj_forward(model, data)
                    viewer.sync()
                    time.sleep(0.025)
            print(f"Racket at {angle} deg: planning {len(plan[angle])} holes ...")
            ev = TurntableEvaluator(angle)
            for h in ev.holes:
                if h["name"] not in plan[angle] or not viewer.is_running():
                    continue
                r = ev.evaluate_hole(h)
                if r["level"] < 2:
                    print(f"  {h['name']}: skipped (no collision-free plan found this time)")
                    continue
                print("  hole", h["name"])
                qs, aq = r["path"], r["approach_path"]
                data.qpos[:] = 0
                data.qvel[:] = 0
                data.qpos[ARM] = aq[0]
                data.ctrl[ARM] = aq[0]
                data.ctrl[7] = 0.0
                mujoco.mj_forward(model, data)
                _, approach, through = ev.targets(h)
                push = np.linalg.norm(through - approach)
                run([Segment("settle", [aq[0]], 0.3),
                     Segment("approach", aq, (FAR_DIST - APPROACH_DIST) / 0.02),
                     Segment("insert", qs, push / INSERT_SPEED),
                     Segment("retract", qs[::-1] + aq[::-1], (push + FAR_DIST - APPROACH_DIST) / 0.03)])
        print("Done. Close the window to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
