r"""
make_nhf_video.py - next-hole-first handoff M07-head -> M06-head (run _nhf, 2026-11-22), rendered ONLY from the recorded
MuJoCo states in six_mains/checkpoints/nhf/frames_after_{Q1,Q2,P4,N2,N3,N4,N5}.npz (30 frames per simulated second,
joint positions). Nothing is simulated; frames are skipped for the speed-up shown on screen.

Left: close-up of the head (M07-head / M06-head, the new loop). Right: top view of the head half of the bed (clamp B on
M08 holding the division, clamp A moving from M07 to M06).

    .venv\Scripts\python.exe research_videos\next_hole_first\make_nhf_video.py [--check]
Output here: nhf_handoff.mp4, still_<i>.png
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

CK = ROOT / "six_mains" / "checkpoints" / "nhf"
FPS, W, H = 30, 1920, 1080
CHECK = "--check" in sys.argv
STEPS = [("Q1", 4, "M07-head stroke (validated M5a motion, 100 mm): tail -> 168 mm"),
         ("Q2", 3, "grasp 48 mm outside M07-head (settling + 13 mm rule), keep holding: 119 mm behind the tip"),
         ("P4", 3, "clamp A opens; second pull 250 mm while holding end A (0.4 N max)"),
         ("N2", 2, "carry end A around to M06-head, aimed at the hole"),
         ("N3", 2, "ONE push: end A 101.5 mm past M06-head's inner end (held all the time)"),
         ("N4", 2, "clamp A: M07 -> M06, 67.5 mm inside the head (clear of clamp B), closes"),
         ("N5", 2, "Panda lets go: clamp A holds end A in M06 (moved 0.0 mm)")]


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
    e7, e6 = hw("M07-head")["entry"], hw("M06-head")["entry"]
    head = (e7 + e6) / 2 + np.array([0, -0.08, -0.025])
    left = cam(head, 0.36, 50, -12)
    right = cam(np.array([-0.015, -0.03, 1.045]), 0.50, 180, -55)
    rl = mujoco.Renderer(m, 1080, 960)
    rr = mujoco.Renderer(m, 1080, 960)
    f_t, f_s, f_b = font(34, True), font(26), font(24)
    writer = None if CHECK else imageio.get_writer(HERE / "nhf_handoff.mp4", fps=FPS, codec="libx264", quality=8,
                                                   macro_block_size=8)
    stills, nst = [], 0

    def frame(q, label, sub, t, speed, title=None):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        rl.update_scene(d, left)
        rr.update_scene(d, right)
        img = np.concatenate([rl.render(), rr.render()], axis=1)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 96], fill=(12, 15, 22))
        dr.text((24, 10), title or "Next-hole-first: M07-head -> M06-head handoff (recorded MuJoCo states, run _nhf)",
                font=f_t, fill=(235, 238, 245))
        dr.text((24, 54), f"{label}: {sub}", font=f_s, fill=(255, 184, 40))
        dr.rectangle([0, H - 44, W, H], fill=(12, 15, 22))
        dr.text((24, H - 38), f"t {t:7.2f} s   x{speed} speed   |   left: head close-up   right: the bed (clamp B on M08 "
                              f"holds the division; clamp A = tip holder)", font=f_b, fill=(150, 158, 175))
        return np.asarray(im)

    for label, speed, sub in STEPS:
        z = np.load(CK / f"frames_after_{label}.npz")
        Q, T = z["qpos"], z["t"]
        idx = list(range(0, len(T), speed)) if not CHECK else [len(T) // 2]
        for k in idx:
            img = frame(Q[k], label, sub, float(T[k]), speed)
            if CHECK:
                Image.fromarray(img).resize((W // 2, H // 2)).save(HERE / f"check_{label}.png")
                continue
            writer.append_data(img)
        if not CHECK:
            nst += 1
            Image.fromarray(frame(Q[-1], label, sub, float(T[-1]), speed)).save(HERE / f"still_{nst}_{label}.png")
        del Q, T, z
    if writer:
        for _ in range(FPS * 2):                                   # hold the last frame 2 s
            writer.append_data(img)
        writer.close()
        print("wrote", HERE / "nhf_handoff.mp4")


if __name__ == "__main__":
    main()
