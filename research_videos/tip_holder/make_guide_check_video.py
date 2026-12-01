r"""
make_guide_check_video.py - step L, second try (two-rail TF7000 model, 2026-11-12): the feed-guide safety check.
The start guide on the tray drops; the loose head-side string is watched for 2 s. Rendered only from the recorded
MuJoCo states (six_mains/results/six_recording_tip_holder4.npz); nothing is re-simulated.

    .venv\Scripts\python.exe research_videos\tip_holder\make_guide_check_video.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("SLIM_PADS", "vgroove")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "stringing_machine"))
import tf7000_two_rails  # noqa: E402
tf7000_two_rails.enable()
sys.path.insert(0, str(ROOT / "research_videos" / "new_method"))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import make_tail_method_videos as V  # noqa: E402
from make_a7t_regrasp_video import font, INK, DIM, PANEL, ACCENT, RED, GREEN  # noqa: E402

FPS, W, H = 30, 1920, 1080
sc = V.Scene("six_recording_tip_holder4.npz", "six_log_tip_holder4.json")
sc.rnd.close()
S, m, d = sc.S, sc.m, sc.d
m.vis.global_.offwidth, m.vis.global_.offheight = 1920, 1080
r = mujoco.Renderer(m, H, W)
sc.at(130.07)
p0 = S.string_points("A").copy()
tray = m.geom("fc_tray_top").id
look = d.geom_xpos[tray].copy()
CAM = (look + np.array([0.0, 0.25, 0.0]), 1.45, 90, -70)


def frame(t, speed, cap, stop):
    p = S.string_points("A")
    mv = np.linalg.norm(p - p0, axis=1)
    r.update_scene(d, camera=V.cam(*CAM))
    im = Image.fromarray(r.render()).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    dr.rounded_rectangle((24, 20, 1260, 110), 10, fill=PANEL)
    dr.text((44, 26), "Step L, try 2: feed-guide safety check (two-rail TF7000 model)", font=font(36, True), fill=INK)
    dr.text((44, 72), "The guide on the tray drops; the loose spare string is watched for 2 s before any feeding.",
            font=font(23), fill=DIM)
    if stop:
        dr.rounded_rectangle((1272, 28, 1412, 78), 8, fill=RED + (240,))
        dr.text((1342, 53), "STOPPED", font=font(24, True), fill=(255, 255, 255), anchor="mm")
    bx = W - 28 - 470
    dr.rounded_rectangle((bx, 20, W - 28, 96), 10, fill=PANEL)
    dr.ellipse((bx + 16, 34, bx + 32, 50), fill=GREEN)
    dr.text((bx + 42, 26), "RECORDED MuJoCo SIMULATION", font=font(23, True), fill=INK)
    spd = "hold (last recorded frame)" if speed == 0 else f"playback {speed:.1f}×"
    dr.text((bx + 16, 60), f"{spd}   ·   t = {t:.2f} s", font=font(21), fill=DIM)
    dr.rounded_rectangle((24, H - 190, 1260, H - 60), 10, fill=PANEL)
    dr.rectangle((24, H - 190, 30, H - 60), fill=RED if stop else ACCENT)
    for i, c in enumerate(cap):
        dr.text((48, H - 176 + 50 * i), c, font=font(28), fill=INK)
    dr.rounded_rectangle((1280, H - 190, W - 24, H - 60), 10, fill=PANEL)
    dr.text((1300, H - 180), "largest movement of the loose string", font=font(20), fill=DIM)
    dr.text((1300, H - 154), f"{mv.max() * 1000:.0f} mm  (check limit 30 mm)", font=font(28, True), fill=INK)
    dr.text((1300, H - 112), "pieces moved more than 30 mm", font=font(20), fill=DIM)
    dr.text((1300, H - 88), f"{int((mv > 0.03).sum())}", font=font(28, True), fill=INK)
    dr.text((24, H - 40), "values measured on recorded frames  ·  string colour darkened, end A's tail painted yellow",
            font=font(18), fill=DIM)
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


SEG = [(130.07, 131.6, 3.0, ["The guide drops into the tray (it kept the coiled spare string in place).",
                             "Nothing is being pulled; the tip stays held in the tip holder."], False),
       (131.6, 133.87, 4.5, ["Without the guide the coil springs open across the tray (still moving after 2 s).",
                             "It does not fall onto the racket and does not tangle - but it is not settled."], True),
       (133.87, 133.87, 2.0, ["Safety check failed (movement 138 mm > 30 mm): feeding was not started.",
                              "The guide is needed to hold the coil; drag must be reduced another way."], True)]


def main():
    w = imageio.get_writer(HERE / "video_step_L_guide_check.mp4", fps=FPS, codec="libx264", pixelformat="yuv420p",
                           quality=None, output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart"],
                           macro_block_size=1)
    k = 0
    for t0, t1, secs, cap, stop in SEG:
        n = int(round(secs * FPS))
        for j in range(n):
            t = sc.at(t0 + (t1 - t0) * j / max(1, n - 1))
            w.append_data(frame(t, (t1 - t0) / secs, cap, stop))
            k += 1
    w.close()
    t = sc.at(133.87)
    Image.fromarray(frame(t, 0, SEG[2][3], True)).save(HERE / "screenshot_step_L_guide_check.png")
    print(f"video: {k / FPS:.1f} s", flush=True)


if __name__ == "__main__":
    main()
