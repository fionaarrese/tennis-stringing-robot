"""
render_screenshots.py - MuJoCo pictures of the flat-racket setups (run after reachability_study.py).

    .venv\\Scripts\\python.exe reachability\\render_screenshots.py

Writes:
  reachability/scene_horizontal_best.xml       best single robot position (open in the MuJoCo viewer)
  reachability/scene_horizontal_arm_A.xml      two-arm study: position of arm A (one arm per file)
  reachability/scene_horizontal_arm_B.xml      two-arm study: position of arm B
  reachability/results/shot_*.png              offscreen renders: the probe inside a verified hole
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from horizontal_setup import CURRENT_BASE, CURRENT_HEIGHT, save_scene  # noqa: E402
from reachability_core import APPROACH_DIST, ARM, Evaluator  # noqa: E402

RESULTS = HERE / "results"
W, H = 1280, 900


def render(ev, qpos, lookat, distance, azimuth, elevation, path, show_collision=False):
    m = ev.model
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    data = mujoco.MjData(m)
    data.qpos[:] = qpos
    mujoco.mj_forward(m, data)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    opt = mujoco.MjvOption()
    if show_collision:
        opt.geomgroup[:] = [1, 1, 0, 1, 0, 0]
    with mujoco.Renderer(m, H, W) as r:
        r.update_scene(data, cam, opt)
        Image.fromarray(r.render()).save(path)


def pose_in_hole(ev, report, prefer=None):
    """Robot pose with the probe tip in the middle of a verified hole."""
    names = [r["name"] for r in report if r["level"] == 3]
    name = prefer if prefer in names else names[len(names) // 2]
    h = next(h for h in ev.holes if h["name"] == name)
    qs = ev.evaluate_hole(h)["path"]
    i = int(round((APPROACH_DIST + h["length"] / 2) * 1000))     # 1 mm per step
    q = np.zeros(ev.model.nq)
    q[ARM] = qs[min(i, len(qs) - 1)]
    q[7:9] = 0.001
    return h, q


def main():
    setups = json.loads((RESULTS / "results.json").read_text())["setups"]
    best = setups["best_single"]
    best_base, best_h = tuple(best["bases"][0]), best["height"]
    save_scene(HERE / "scene_horizontal_best.xml", best_h, best_base)
    for i, label in enumerate(["A", "B"]):
        save_scene(HERE / f"scene_horizontal_arm_{label}.xml", setups["two_arms"]["height"],
                   tuple(setups["two_arms"]["bases"][i]))

    for key, base, height in [("current", CURRENT_BASE, CURRENT_HEIGHT), ("best_single", best_base, best_h)]:
        ev = Evaluator(height=height, base=base)
        ev.set_config(base, height)
        h, q = pose_in_hole(ev, setups[key]["report"])
        center = np.array(h["world"]["center"])
        mid = np.array([base[0] / 2, base[1] / 2, height])
        render(ev, q, mid, 1.9, 135, -30, RESULTS / f"shot_{key}_overview.png")
        render(ev, q, center, 0.16, np.degrees(np.arctan2(*h["world"]["direction"][1::-1])) + 90, -25,
               RESULTS / f"shot_{key}_probe_in_{h['name']}.png")
        render(ev, q, center, 0.16, np.degrees(np.arctan2(*h["world"]["direction"][1::-1])) + 90, -25,
               RESULTS / f"shot_{key}_collision_model.png", show_collision=True)
        render(ev, q, [0, 0, height], 1.5, 90, -89.9, RESULTS / f"shot_{key}_top.png")
        print(f"{key}: rendered with the probe in hole {h['name']}")
    print("Saved scene_horizontal_best.xml, scene_horizontal_arm_A.xml, scene_horizontal_arm_B.xml")


if __name__ == "__main__":
    main()
