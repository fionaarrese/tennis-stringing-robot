r"""
make_tip_holder_video.py - the first physics test of the two-clamp ("tip holder") strategy, M08 -> M07 (2026-11-11),
rendered only from the recorded MuJoCo states (six_mains/results/six_recording_tip_holder.npz). The run stopped in
step A9 (carry the tip around the frame), before the tip holder was used.

    .venv\Scripts\python.exe research_videos\tip_holder\make_tip_holder_video.py

Outputs here: video_tip_holder_A9_stop.mp4, screenshot_tip_holder_A9_stop.png (2560 x 1440).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("SLIM_PADS", "vgroove")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research_videos" / "new_method"))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import make_tail_method_videos as V  # noqa: E402
from make_a7t_regrasp_video import font, label, INK, DIM, PANEL, ACCENT, RED, GREEN  # noqa: E402

FPS, W, H, PW, PH, Y0 = 30, 1920, 1080, 960, 720, 100

sc = V.Scene("six_recording_tip_holder.npz", "six_log_tip_holder.json")
sc.rnd.close()
S, m, d, R = sc.S, sc.m, sc.d, sc.R
m.vis.global_.offwidth, m.vis.global_.offheight = 2560, 1440
names = [m.geom(g).name for g in range(m.ngeom)]
n = sum(1 for x in names if x.startswith("string_g"))
is_r = np.array([x.startswith("racket") for x in names])
fing = np.array([m.body(m.geom_bodyid[g]).name in ("left_finger", "right_finger") for g in range(m.ngeom)])
rgba0 = m.geom_rgba.copy()
h7 = R.h["M07-throat"]
f7 = h7["dir"]
rnd = {}
cam_state = {}


def render(c, w, h, see=False):
    if (w, h) not in rnd:
        rnd[(w, h)] = mujoco.Renderer(m, h, w)
    r = rnd[(w, h)]
    if see:
        m.geom_rgba[fing, 3] = 0.3
    r.update_scene(d, camera=V.cam(*c))
    img = r.render()
    m.geom_rgba[:] = rgba0
    g = r.scene.camera
    cam_state["c"] = ((np.array(g[0].pos) + np.array(g[1].pos)) / 2, np.array(g[0].forward), np.array(g[0].up),
                      g[0].frustum_near, g[0].frustum_bottom, g[0].frustum_top, w, h)
    return img


def project(p):
    pos, fwd, up, near, bot, top, w, h = cam_state["c"]
    rel = np.asarray(p, float) - pos
    z = rel @ fwd
    if z <= 1e-6:
        return None
    x, y = (rel @ np.cross(fwd, up)) * near / z, (rel @ up) * near / z
    hw = 0.5 * (w / h) * (top - bot)
    return (w * (x / hw + 1) / 2, h * (1 - (y - (top + bot) / 2) / ((top - bot) / 2)) / 2)


def vals():
    tip = S.tip()
    off = tip - h7["entry"]
    along = off @ f7
    side = off - f7 * along
    ang = np.degrees(np.arccos(np.clip(S.tip_dir() @ f7, -1, 1)))
    touch = None
    for c in d.contact[:d.ncon]:
        for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if names[a].startswith("string_g") and n - 30 <= int(names[a][8:]) <= n - 21 and is_r[b]:
                touch = c.pos.copy()
    return {"front": -along * 1000, "side": np.linalg.norm(side) * 1000, "ang": ang, "touch": touch,
            "lead": S.arc_from_tip(S.pad())[0] * 1000}


OVER = (np.array([-0.01, 0.20, 1.06]), 0.42, 140, -32)
CLOSE = (h7["entry"] + [0.0, 0.025, 0.004], 0.11, 210, -22)
SEG = [  # (t0, t1, secs, caption, fail)
    (83.9, 106.0, 4.0, ["A8: end A pulls 178 mm of slack out of M08-throat (for the loop around the frame)."], False),
    (106.0, 113.0, 4.0, ["A9: the hand turns and carries the tip around the frame to M07-throat."], False),
    (113.0, 113.75, 5.5, ["Lowering the last 10 mm: the string just behind the fingers lands on the throat.",
                          "The 47 mm of free string ahead of the fingers is knocked 8.6 mm sideways, 18° off line."], True),
    (113.75, 114.32, 2.0, ["The aiming correction would put the left finger into the frame: the check stops the run",
                           "(no contact happened; string-frame overlap 0.22 mm). The tip holder was never reached."], True),
    (114.32, 114.32, 2.0, ["Run stopped in A9 (an old, unchanged step) - before the two-clamp part of the test."], True),
]


def frame(t, speed, seg, s=1.0):
    pw, ph = int(PW * s), int(PH * s)
    v = vals()
    over = render(OVER, pw, ph)
    ao = {"hand": project(S.pad()), "tip": project(S.tip())}
    close = render(CLOSE, pw, ph, see=True)
    ac = {"hole": project(h7["entry"]), "tip": project(S.tip()), "touch": project(v["touch"]) if v["touch"] is not None else None}
    w, h, y0 = int(W * s), int(H * s), int(Y0 * s)
    base = Image.new("RGB", (w, h), (10, 14, 24))
    base.paste(Image.fromarray(over), (0, y0))
    base.paste(Image.fromarray(close), (pw, y0))
    im = base.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    cap, fail = seg[3], seg[4]
    box_l, box_r = (0, y0, pw, y0 + ph), (pw, y0, 2 * pw, y0 + ph)
    if ao["hand"]:
        label(dr, (ao["hand"][0], ao["hand"][1] + y0), "gripper", (60, -120), box_l, s)
    if ac["hole"]:
        label(dr, (ac["hole"][0] + pw, ac["hole"][1] + y0), "hole M07-throat", (-330, 110), box_r, s)
    if ac["tip"] and t > 112.5:
        label(dr, (ac["tip"][0] + pw, ac["tip"][1] + y0), "string tip (end A)", (60, -150), box_r, s)
    if ac["touch"] is not None and t > 113.0:
        label(dr, (ac["touch"][0] + pw, ac["touch"][1] + y0), "string behind the fingers on the throat", (-480, 160), box_r, s)
    ft = font(21 * s, True)
    for x, tag in ((0, "OVERVIEW (throat side)"), (pw, "CLOSE-UP AT M07-THROAT  ·  fingertips see-through")):
        tw = dr.textbbox((0, 0), tag, font=ft)[2]
        dr.rounded_rectangle((x + 14 * s, y0 + 12 * s, x + 34 * s + tw, y0 + 46 * s), int(6 * s), fill=PANEL)
        dr.text((x + 24 * s, y0 + 14 * s), tag, font=ft, fill=INK)
    dr.text((28 * s, 14 * s), "Two-clamp strategy, first physics test (M08 -> M07)", font=font(38 * s, True), fill=INK)
    dr.text((28 * s, 60 * s), "Franka Panda · Wilson Blade 98 v3 · Tecnifibre TF7000 · 0.5 ms, V-groove fingertips, 2.5 mm tip pieces",
            font=font(23 * s), fill=DIM)
    if fail:
        dr.rounded_rectangle((1180 * s, 18 * s, 1360 * s, 68 * s), int(8 * s), fill=RED + (240,))
        dr.text((1270 * s, 43 * s), "STOPPED", font=font(28 * s, True), fill=(255, 255, 255), anchor="mm")
    spd = "hold (last recorded frame)" if speed == 0 else (f"playback {speed:.1f}×" if speed >= 1 else f"slow motion {speed:.2f}×")
    bx = w - 28 * s - 470 * s
    dr.rounded_rectangle((bx, 12 * s, w - 28 * s, 88 * s), int(10 * s), fill=PANEL)
    dr.ellipse((bx + 16 * s, 26 * s, bx + 32 * s, 42 * s), fill=GREEN)
    dr.text((bx + 42 * s, 18 * s), "RECORDED MuJoCo SIMULATION", font=font(23 * s, True), fill=INK)
    dr.text((bx + 16 * s, 52 * s), f"{spd}   ·   t = {t:.2f} s", font=font(21 * s), fill=DIM)
    yb = y0 + ph + 14 * s
    cw = 1250 * s
    dr.rounded_rectangle((24 * s, yb, 24 * s + cw, yb + 130 * s), int(10 * s), fill=PANEL)
    dr.rectangle((24 * s, yb, 30 * s, yb + 130 * s), fill=RED if fail else ACCENT)
    for i, c in enumerate(cap):
        dr.text((48 * s, yb + 16 * s + 50 * s * i), c, font=font(28 * s), fill=INK)
    mx = 24 * s + cw + 18 * s
    dr.rounded_rectangle((mx, yb, w - 24 * s, yb + 196 * s), int(10 * s), fill=PANEL)
    rows = [("tip in front of the hole", f"{v['front']:.1f} mm"), ("tip off the hole axis", f"{v['side']:.1f} mm"),
            ("tip direction vs hole", f"{v['ang']:.1f}°"), ("free string ahead of pads", f"{v['lead']:.0f} mm")]
    for i, (a, b) in enumerate(rows):
        cx, cy = mx + 16 * s + (i % 2) * 300 * s, yb + 14 * s + (i // 2) * 80 * s
        dr.text((cx, cy), a, font=font(19 * s), fill=DIM)
        dr.text((cx, cy + 24 * s), b, font=font(26 * s, True), fill=INK)
    dr.text((24 * s, h - 34 * s), "amber = annotation  ·  values measured on recorded frames  ·  recording has 30 frames/s: "
            "slow motion repeats frames", font=font(18 * s), fill=DIM)
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def main():
    w = imageio.get_writer(HERE / "video_tip_holder_A9_stop.mp4", fps=FPS, codec="libx264", pixelformat="yuv420p",
                           quality=None, output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart"],
                           macro_block_size=1)
    k = 0
    for seg in SEG:
        t0, t1, secs = seg[:3]
        nfr = int(round(secs * FPS))
        for j in range(nfr):
            t = sc.at(t0 + (t1 - t0) * j / max(1, nfr - 1))
            w.append_data(frame(t, (t1 - t0) / secs, seg))
            k += 1
    w.close()
    print(f"video: {k / FPS:.1f} s", flush=True)
    t = sc.at(113.7)
    Image.fromarray(frame(t, SEG[2][1] - SEG[2][0] and (SEG[2][1] - SEG[2][0]) / SEG[2][2], SEG[2], s=4 / 3)).save(
        HERE / "screenshot_tip_holder_A9_stop.png")


if __name__ == "__main__":
    main()
