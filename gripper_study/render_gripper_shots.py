"""
render_gripper_shots.py - screenshots of the grippers inside the racket (offscreen, no window).

    .venv\\Scripts\\python.exe gripper_study\\render_gripper_shots.py

Each picture is one pose from the C10 study, solved with IK and labeled with what the collision
check says about exactly that pose. Writes results/shot_*.png and results/screenshots.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from study_setup import (GRIPPERS, NEEDLE_LEN, NEEDLE_R, OUTER_Y, STRING_R, TIP_WEAVE_Z, WALL_Y, World,  # noqa: E402
                         c10_cells, pinch_rot, world_pt)

RESULTS = HERE / "results"
W, H = 900, 640


def pose(w, arm, p, rot, finger, held):
    a = w.arms[arm]
    best = None
    for seed in [w.q[arm]] + a.seeds:
        q, pe, ae = a.solve(seed, p, rot=rot, iters=400)
        if a.good(pe, ae):
            w.q[arm], w.finger[arm] = q, finger
            a.set_held(held)
            hit = w.collision()
            if hit is None:
                return None
            best = best or (q, hit)
    w.q[arm], w.finger[arm] = best[0], finger
    a.set_held(held)
    return best[1]


def render(w, lookat, distance, azimuth, elevation, path):
    w.model.vis.global_.offwidth, w.model.vis.global_.offheight = W, H
    for name in ("turntable_post", "turntable_disc"):      # looks only; hidden so the view from below is clear
        w.model.geom_rgba[w.model.geom(name).id][3] = 0.0
    d = mujoco.MjData(w.model)
    for k, a in w.arms.items():
        d.qpos[a.qadr] = w.q[k]
        d.qpos[a.fadr] = w.finger[k]
    mujoco.mj_forward(w.model, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    opt = mujoco.MjvOption()
    with mujoco.Renderer(w.model, H, W) as r:
        r.update_scene(d, camera=cam, scene_option=opt)
        img = r.render()
    plt.imsave(path, img)
    return img


def cell_center(i):
    c = c10_cells()[i]
    return (c["lo"] + c["hi"]) / 2


def main():
    RESULTS.mkdir(exist_ok=True)
    shots = []
    closed = STRING_R

    def pinch_shot(state, gripper, y, z, title, name, azimuth=200, elevation=38, distance=0.13):
        w = World(state, gripper)
        for k in w.arms:
            w.q[k] = w.arms[k].home.copy()
        hw = GRIPPERS[gripper]["pad_hw"]
        hit = pose(w, "A", world_pt(y, z), pinch_rot([0, 1, 0]), closed, ("pinch", -hw, 0.012, STRING_R))
        img = render(w, world_pt(y, 0.0), distance, azimuth, elevation, RESULTS / f"shot_{name}.png")
        shots.append((img, title, hit))

    # 1-2: the same place, the middle gap between mains M08 and M09 (9.5 mm), mains + C01-C09
    y8 = cell_center(8)
    pinch_shot("mains_crosses", "panda", y8, -TIP_WEAVE_Z, "Standard Panda fingers, middle gap (9.5 mm)", "panda_middle_gap")
    pinch_shot("mains_crosses", "slim", y8, -TIP_WEAVE_Z, "Slim tweezer fingers, same gap", "slim_middle_gap")
    # 3-4: the edge gap beside the frame (27.8 mm), Panda fingers, without / with cross C09
    y16 = c10_cells()[16]["lo"] + 0.001 + GRIPPERS["panda"]["pad_hw"]
    pinch_shot("mains", "panda", y16, 0.0, "Panda fingers, edge gap, mains only", "panda_edge_mains")
    pinch_shot("mains_crosses", "panda", y16, 0.0, "Panda fingers, edge gap, C09 installed", "panda_edge_crosses")
    # 5: slim fingers pushing the tip into C10+y from inside
    w = World("mains_crosses", "slim")
    yf = WALL_Y - 0.001 - GRIPPERS["slim"]["body_hw"]
    tip = OUTER_Y + 0.003 + GRIPPERS["slim"]["body_hw"] + GRIPPERS["slim"]["pad_hw"] + 0.002
    hit = pose(w, "A", world_pt(yf, 0.0), pinch_rot([0, 1, 0]), closed, ("pinch", -0.002, tip - yf, STRING_R))
    shots.append((render(w, world_pt(yf + 0.006, 0.0), 0.13, 200, 38, RESULTS / "shot_slim_insert_C10+y.png"),
                  "Slim fingers push the tip into C10+y from inside", hit))
    # 6: shed comb + needle (standard fingers, all outside the racket)
    w = World("mains_crosses", "panda", shed=True)
    pad_y = -OUTER_Y - 0.003 - GRIPPERS["panda"]["body_hw"]
    needle_tip = 0.020
    hit = pose(w, "A", world_pt(pad_y, 0.0), pinch_rot([0, 1, 0]), NEEDLE_R,
               ("pinch", needle_tip - NEEDLE_LEN - pad_y, needle_tip - pad_y, NEEDLE_R))
    shots.append((render(w, world_pt(0.0, 0.0), 0.62, 200, -58, RESULTS / "shot_needle_shed_comb.png"),
                  "Shed comb opens the mains; standard fingers push a needle", hit))
    # 7: two arms, hand-over in the middle (slim fingers)
    rfile = RESULTS / "sequence_results.json"
    res = json.loads(rfile.read_text()) if rfile.exists() else {}
    base_b = res.get("arm_B_base", {}).get("3b_two_pandas_slim")
    if base_b:
        w = World("mains_crosses", "slim", arm_b=tuple(base_b))
        for k in w.arms:
            w.q[k] = w.arms[k].home.copy()
        c8, c9 = c10_cells()[8], c10_cells()[9]
        hit_a = pose(w, "A", world_pt(c8["hi"] - 0.003, -TIP_WEAVE_Z), pinch_rot([0, 1, 0]), closed,
                     ("pinch", -0.002, 0.008, STRING_R))
        hit_b = pose(w, "B", world_pt(c9["lo"] + 0.003, -TIP_WEAVE_Z), pinch_rot([0, 1, 0]), closed,
                     ("pinch", -0.002, 0.004, STRING_R))
        shots.append((render(w, world_pt(0.0, 0.0), 1.5, 180, -45, RESULTS / "shot_two_arms_handover.png"),
                      "Two Pandas hand the string over in the middle", hit_a or hit_b))

    n = len(shots)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4.3 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (img, title, hit) in zip(axes.flat, shots):
        ax.imshow(img)
        verdict = "collision-free" if hit is None else f"COLLISION: {hit}"
        ax.set_title(f"{title}\n{verdict}", fontsize=10, color="#0b0b0b" if hit is None else "#b0281f", loc="left")
    fig.suptitle("Gripper inside the racket on the C10 line (pink = the new cross string being woven)",
                 x=0.02, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS / "screenshots.png", dpi=110)
    for img, title, hit in shots:
        print(f"{title}: {'collision-free' if hit is None else hit}")


if __name__ == "__main__":
    main()
