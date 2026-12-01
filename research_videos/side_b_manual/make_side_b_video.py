r"""
make_side_b_video.py - side B after the clamp-role exchange (runs _sbm*, 2026-11-25/26), rendered ONLY from the recorded
MuJoCo states in six_mains/checkpoints/side_b_manual/frames_after_<step>.npz (30 frames per simulated second, joint
positions). Nothing is simulated; frames are skipped for the speed-up shown on screen.

I1 is the user-approved MANUAL END-B INITIALIZATION (experimental starting condition: a virtual hand = external force
on end B's first 5 pieces only); every later step is the Panda / the TF7000 clamps, autonomously.

Left: close-up of the side-B work area. Right: top view of the bed.
    .venv\Scripts\python.exe research_videos\side_b_manual\make_side_b_video.py [--check]
Output here: side_b_mains.mp4, still_<i>_<step>.png
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "six_mains"))
import step_L_test as SL  # noqa: E402

CK = ROOT / "six_mains" / "checkpoints" / "side_b_manual"
FPS, W, H = 30, 1920, 1080
CHECK = "--check" in sys.argv
# (step, speed-up, caption, close-up target hole)
STEPS = [("I1", 8, "MANUAL end-B initialization (experimental): virtual hand draws end B from the floor into M09-head", "M09-head"),
         ("S9A", 3, "Panda grasps end B outside M09-head (31 mm out, >= 6 mm from the posts), holds it on the axis", "M09-head"),
         ("S9B", 3, "clamp B moves to M09 and closes on end B; the Panda lowers the string 3.5 mm and lets go", "M09-head"),
         ("S9C", 3, "Panda regrasps end B inside the bed, beyond clamp B; clamp B opens", "M09-head"),
         ("S9D", 8, "pull across M09 (5 mm/s): ~290 mm drawn from the head loop through M09-head", "M09-throat"),
         ("S9E", 6, "push end B out of M09-throat; clamp B closes; the Panda lets go - M09 THREADED", "M09-throat"),
         ("T10A_branch1", 6, "M10 prep: 8 strokes of 20 mm along M09-throat's axis (fresh grip each, slip <= 0.002 mm)", "M09-throat"),
         ("T10R_branch1", 3, "M10 prep: grasp the 226 mm tail 75 mm behind end B (planned roll 45 deg, clear of the handle)", "M09-throat"),
         ("T10B_branch1", 4, "reverse clamp swap: clamp B takes the division back on M08; clamp A to M10-throat (M10 STOPPED here)", "M10-throat")]
STEPS = [s for s in STEPS if (CK / f"frames_after_{s[0]}.npz").exists()]


def font(sz, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf", int(sz))


def cam(lookat, distance, azimuth, elevation):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c


def main():
    run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_video")          # model only (writes nothing)
    m = run.S.model
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    for i in range(run.S.n):
        m.geom_rgba[m.geom(f"string_g{i}").id] = (0.80, 0.0, 0.42, 1.0)
    d = mujoco.MjData(m)
    hw = SL.scene_fc.hole_world
    rl = mujoco.Renderer(m, 1080, 960)
    rr = mujoco.Renderer(m, 1080, 960)
    right = cam(np.array([0.0, 0.0, 1.045]), 0.60, 0, -72)
    wide = cam(np.array([0.20, -0.50, 0.55]), 1.7, 60, -12)
    f_t, f_s, f_b = font(34, True), font(26), font(24)
    writer = None if CHECK else imageio.get_writer(HERE / "side_b_mains.mp4", fps=FPS, codec="libx264", quality=8,
                                                   macro_block_size=8)
    nst, img = 0, None

    def frame(q, label, sub, t, speed, hole):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        if label == "I1":
            left = wide
        else:
            e = np.asarray(hw(hole)["entry"])
            out = -np.asarray(hw(hole)["dir"])
            left = cam(e + out * 0.03, 0.48, 60 if out[1] < 0 else 300, -42)
        rl.update_scene(d, left)
        rr.update_scene(d, right)
        im = Image.fromarray(np.concatenate([rl.render(), rr.render()], axis=1))
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 96], fill=(12, 15, 22))
        dr.text((24, 10), "Side B: manual end-B start + autonomous M09 threading + M10 preparation (recorded MuJoCo states)",
                font=f_t, fill=(235, 238, 245))
        dr.text((24, 54), f"{label}: {sub}", font=f_s, fill=(255, 120, 120) if label == "I1" else (255, 184, 40))
        dr.rectangle([0, H - 44, W, H], fill=(12, 15, 22))
        dr.text((24, H - 38), f"t {t:7.2f} s   x{speed} speed   |   left: work area   right: the bed   |   "
                              f"{'EXPERIMENTAL manual initialization' if label == 'I1' else 'autonomous Panda + TF7000 clamps'}",
                font=f_b, fill=(150, 158, 175))
        return np.asarray(im)

    for label, speed, sub, hole in STEPS:
        z = np.load(CK / f"frames_after_{label}.npz")
        Q, T = z["qpos"], z["t"]
        idx = list(range(0, len(T), speed)) if not CHECK else [len(T) // 2]
        for k in idx:
            img = frame(Q[k], label, sub, float(T[k]), speed, hole)
            if CHECK:
                Image.fromarray(img).resize((W // 2, H // 2)).save(HERE / f"check_{label}.png")
                continue
            writer.append_data(img)
        if not CHECK:
            nst += 1
            Image.fromarray(frame(Q[-1], label, sub, float(T[-1]), speed, hole)).save(HERE / f"still_{nst}_{label}.png")
        del Q, T, z
    if writer:
        for _ in range(FPS * 2):
            writer.append_data(img)
        writer.close()
        print("wrote", HERE / "side_b_mains.mp4", [s[0] for s in STEPS])


if __name__ == "__main__":
    main()
