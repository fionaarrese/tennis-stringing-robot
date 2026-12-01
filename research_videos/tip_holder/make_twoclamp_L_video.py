r"""
make_twoclamp_L_video.py - (from make_insertion_video.py) the two-rail TF7000 model: insertion (tilted approach, 2026-11-11) and the tip holder,
rendered only from the recorded MuJoCo states (six_mains/results/six_recording_tip_holder2_transition.npz):
A9 (carry, tilted), A10 (tilted push, then levelled), A11 (tip holder closes, Panda lets go), and the start of the
new step L, where the run stopped at the first grasp of the loop.

    .venv\Scripts\python.exe research_videos\tip_holder\make_insertion_video.py

Outputs here: video_corrected_insertion_M08_M07.mp4, screenshot_tip_held_by_clamp.png,
screenshot_corrected_insertion.png (2560 x 1440).
"""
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

sys.path.insert(0, str(ROOT / "stringing_machine"))
import tf7000_two_rails  # noqa: E402
tf7000_two_rails.enable()
import make_tail_method_videos as V  # noqa: E402
from make_a7t_regrasp_video import font, label, INK, DIM, PANEL, ACCENT, RED, GREEN  # noqa: E402

FPS, W, H, PW, PH, Y0 = 30, 1920, 1080, 960, 720, 100
sc = V.Scene("six_recording_tip_holder3.npz", "six_log_tip_holder3.json")
sc.rnd.close()
S, m, d, R = sc.S, sc.m, sc.d, sc.R
m.vis.global_.offwidth, m.vis.global_.offheight = 2560, 1440
names = [m.geom(g).name for g in range(m.ngeom)]
is_s = np.array([x.startswith("string_g") for x in names])
is_r = np.array([x.startswith("racket") for x in names])
fing = np.array([m.body(m.geom_bodyid[g]).name in ("left_finger", "right_finger") for g in range(m.ngeom)])
rgba0 = m.geom_rgba.copy()
h7, h8 = R.h["M07-throat"], R.h["M08-throat"]
u7 = h7["dir"]
jaw_ids = [m.body("tf7000_clampA_jaw0").id, m.body("tf7000_clampA_jaw1").id]
jq = [m.jnt_qposadr[m.joint("tf7000_clampA_jaw0").id], m.jnt_qposadr[m.joint("tf7000_clampA_jaw1").id]]
rnd, cs = {}, {}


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
    cs["c"] = ((np.array(g[0].pos) + np.array(g[1].pos)) / 2, np.array(g[0].forward), np.array(g[0].up),
               g[0].frustum_near, g[0].frustum_bottom, g[0].frustum_top, w, h)
    return img


def project(p):
    pos, fwd, up, near, bot, top, w, h = cs["c"]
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
    side = off - u7 * (off @ u7)
    jc = (d.xpos[jaw_ids[0]] + d.xpos[jaw_ids[1]]) / 2
    beyond = float((tip - jc) @ u7) * 1000 - 3.0                    # jaw half length 3 mm
    ov, pos = 0.0, None
    for c in d.contact[:d.ncon]:
        if (is_s[c.geom1] and is_r[c.geom2]) or (is_s[c.geom2] and is_r[c.geom1]):
            if -c.dist * 1000 > ov:
                ov, pos = -c.dist * 1000, c.pos.copy()
    closed = float(np.mean([d.qpos[j] for j in jq])) > 0.0015
    return {"side": np.linalg.norm(side) * 1000, "front": -float(off @ u7) * 1000, "beyond": beyond, "ov": ov,
            "ovpos": pos, "clamp": "closed" if closed else "open", "jc": jc,
            "down": float(np.degrees(np.arcsin(np.clip(-S.tip_dir()[2], -1, 1))))}


OVER = (np.array([-0.012, 0.215, 1.07]), 0.40, 140, -30)
CLOSE = (h7["entry"] + [0.003, 0.012, 0.002], 0.085, 215, -24)
SEG = [  # (t0, t1, secs, caption, stopped?)
    (106.1, 123.07, 5.0, ["Corrected insertion (two-rail TF7000 model): tilted carry to M07-throat, then the push",
                          "(tilted into the hole, levelled while pushing on): tip 16 mm past the tip holder's jaws."], False),
    (123.07, 130.07, 3.0, ["The tip holder (clamp A) closes on the tip, the Panda lets go: the tip stays put.",
                           "The fixed clamp (clamp B) holds the central string (end B on M09) at the head."], False),
    (130.07, 139.0, 3.5, ["Step L: the Panda grasps the M08 side of the loop 12 mm from the hole, fingers turned",
                          "along the string (21° down, 26° to the side) - no more levering into the hole edge."], False),
    (139.0, 144.9, 4.0, ["Feeding works at first: 94 mm of string comes through M08 at 0.2-2 N and the loop grows,",
                         "but the tip slowly slides back through the closed tip holder (16.4 -> 11.9 mm past the jaws)."], False),
    (144.9, 147.2, 4.5, ["Then the feed catches (8.6 N; the fed string drags on the tray guide and in M08-head) and",
                         "the string, held at an angle to the pull, slides out of the fingers: 'lost the grip'."], True),
    (147.2, 147.2, 1.5, ["Run stopped (no limit exceeded: overlap 0.56 mm, finger force 225 N < 300 N). Tip still held,",
                         "but it slid 6.6 mm back in the tip holder; end B moved 0.3 mm in the fixed clamp."], True),
]


def frame(t, speed, seg, s=1.0):
    pw, ph = int(PW * s), int(PH * s)
    v = vals()
    over = render(OVER, pw, ph)
    ao = {"hand": project(S.pad()), "clamp": project(v["jc"])}
    close = render(CLOSE, pw, ph, see=True)
    ac = {"hole7": project(h7["entry"]), "hole8": project(h8["entry"]), "tip": project(S.tip()), "jaws": project(v["jc"]),
          "ov": project(v["ovpos"]) if (v["ovpos"] is not None and v["ov"] > 0.4) else None}
    w, h, y0 = int(W * s), int(H * s), int(Y0 * s)
    base = Image.new("RGB", (w, h), (10, 14, 24))
    base.paste(Image.fromarray(over), (0, y0))
    base.paste(Image.fromarray(close), (pw, y0))
    im = base.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    cap, stop = seg[3], seg[4]
    bl, br = (0, y0, pw, y0 + ph), (pw, y0, 2 * pw, y0 + ph)
    off = lambda p: None if p is None else (p[0] + pw, p[1] + y0)  # noqa: E731
    if ao["hand"]:
        label(dr, (ao["hand"][0], ao["hand"][1] + y0), "Panda gripper", (60, -130), bl, s)
    if ao["clamp"] and t > 120:
        label(dr, (ao["clamp"][0], ao["clamp"][1] + y0), "tip holder (clamp A)", (-380, 120), bl, s)
    if t < 130.1:
        if ac["hole7"]:
            label(dr, off(ac["hole7"]), "hole M07-throat", (-360, 150), br, s)
        if ac["tip"] and t < 115.5:
            label(dr, off(ac["tip"]), "string tip (end A)", (60, -170), br, s)
        if ac["jaws"] and t > 115.5:
            label(dr, off(ac["jaws"]), "tip held in the jaws", (60, -170), br, s)
    else:
        if ac["hole8"]:
            label(dr, off(ac["hole8"]), "hole M08-throat", (60, -170), br, s)
        if ac["ov"]:
            label(dr, off(ac["ov"]), "string levered into the hole edge", (-470, 150), br, s)
    ft = font(21 * s, True)
    for x, tag in ((0, "OVERVIEW (throat side)"), (pw, "CLOSE-UP AT M07/M08-THROAT  ·  fingertips see-through")):
        tw = dr.textbbox((0, 0), tag, font=ft)[2]
        dr.rounded_rectangle((x + 14 * s, y0 + 12 * s, x + 34 * s + tw, y0 + 46 * s), int(6 * s), fill=PANEL)
        dr.text((x + 24 * s, y0 + 14 * s), tag, font=ft, fill=INK)
    dr.text((28 * s, 14 * s), "Two-clamp strategy, two-rail TF7000 model", font=font(38 * s, True), fill=INK)
    dr.text((28 * s, 60 * s), "Franka Panda · Wilson Blade 98 v3 · Tecnifibre TF7000 · 0.5 ms, V-groove fingertips, 2.5 mm tip pieces",
            font=font(23 * s), fill=DIM)
    if stop:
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
    dr.rectangle((24 * s, yb, 30 * s, yb + 130 * s), fill=RED if stop else ACCENT)
    for i, c in enumerate(cap):
        dr.text((48 * s, yb + 16 * s + 50 * s * i), c, font=font(27 * s), fill=INK)
    mx = 24 * s + cw + 18 * s
    dr.rounded_rectangle((mx, yb, w - 24 * s, yb + 196 * s), int(10 * s), fill=PANEL)
    if t > 130.1:
        fed = sc.R.at_hole_from_A("M08-head") * 1000 - 630.3
        loop = abs(sc.R.at_hole_from_A("M08-throat") - sc.R.at_hole_from_A("M07-throat")) * 1000
        held = any((fing[c.geom1] and is_s[c.geom2]) or (fing[c.geom2] and is_s[c.geom1]) for c in d.contact[:d.ncon])
        rows = [("string fed through M08", f"{fed:.0f} mm"), ("loop M08-M07", f"{loop:.0f} mm"),
                ("tip past the clamp jaws", f"{v['beyond']:.1f} mm"), ("fingers on the string", "yes" if held else "NO")]
    elif t < 115.43:
        rows = [("tip off the hole axis", f"{v['side']:.1f} mm"), ("tip in front of the hole", f"{v['front']:.1f} mm"),
                ("tip pointing down", f"{v['down']:.1f}°"), ("string–frame overlap now", f"{v['ov']:.2f} mm")]
    else:
        rows = [("tip past the clamp jaws", f"{v['beyond']:.1f} mm"), ("tip-holder clamp", v["clamp"]),
                ("string–frame overlap now", f"{v['ov']:.2f} mm"), ("limit", "0.625 mm")]
    for i, (a, b) in enumerate(rows):
        cx, cy = mx + 16 * s + (i % 2) * 300 * s, yb + 14 * s + (i // 2) * 80 * s
        dr.text((cx, cy), a, font=font(19 * s), fill=DIM)
        dr.text((cx, cy + 24 * s), b, font=font(26 * s, True), fill=INK)
    dr.text((24 * s, h - 34 * s), "amber = annotation  ·  values measured on recorded frames  ·  recording has 30 frames/s: "
            "slow motion repeats frames", font=font(18 * s), fill=DIM)
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def main():
    w = imageio.get_writer(HERE / "video_twoclamp_two_rails_M08_M07.mp4", fps=FPS, codec="libx264", pixelformat="yuv420p",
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
    for name, t, seg in (("screenshot_twoclamp_loop_feeding.png", 144.0, SEG[3]), ("screenshot_twoclamp_grip_lost.png", 147.1, SEG[4])):
        tt = sc.at(t)
        Image.fromarray(frame(tt, (seg[1] - seg[0]) / seg[2], seg, s=4 / 3)).save(HERE / name)


if __name__ == "__main__":
    main()
