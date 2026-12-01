r"""
make_string_rotation_video.py - why the free end of the string ends up tilted in the Panda's fingers in step A9 (carry
from M08-throat to M07-throat with the string hanging, transition_test.py, run "A9aim2fail").

Rendered only from the recorded MuJoCo states (six_mains/results/six_recording_transition_A9aim2fail.npz); nothing is
re-simulated or animated by hand. All angles and offsets are MEASURED on the recorded frames: the string's direction
relative to the hand's own x axis (positive = up), in three places - inside the pinch (+-2 mm around the pad centre),
just ahead of the pads (2-6 mm), and the free end (pad -> tip). Forces were not recorded; the video says so, and any
statement about forces is labelled as a hypothesis.

    .venv\Scripts\python.exe research_videos\string_rotation\make_string_rotation_video.py
"""
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("SLIM_PADS", "vgroove")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "six_mains"))
sys.path.insert(0, str(ROOT / "research_videos" / "new_method"))
sys.path.insert(0, str(ROOT / "research_videos" / "adaptive_regrasp"))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from make_regrasp_videos import Rec  # noqa: E402  (renderer + projection on the recorded states)
from make_a7t_regrasp_video import font, INK, DIM, PANEL, ACCENT, RED, GREEN, AMBER  # noqa: E402

REC = "six_recording_transition_A9aim2fail.npz"
FPS, W, H, PW, PH, Y0 = 30, 1920, 1080, 960, 700, 96
CYAN, WHITE, MAG = (40, 220, 255), (235, 235, 235), (255, 90, 200)
T_START, T_TURN0, T_TURN1, T_END = 155.15, 179.0, 182.5, 196.5


class Rot(Rec):
    def __init__(self):
        super().__init__(REC)
        self.h7 = self.run.h["M07-throat"]
        self.e8 = self.run.h["M08-throat"]["entry"]

    def meas(self):
        """Measured on the current recorded frame."""
        S, d = self.S, self.d
        X = d.site_xmat[S.arm.site].reshape(3, 3).copy()
        g = S.arc_from_tip(S.pad())[0]
        P = S.point_at_distance_from_tip

        def up(v):
            h = X.T @ v
            return math.degrees(math.atan2(-h[2], h[0]))
        tip, pad = S.tip(), S.pad()
        off = tip - self.h7["entry"]
        off -= self.h7["dir"] * (off @ self.h7["dir"])
        return {"X": X, "pad": pad, "tip": tip, "g": g,
                "behind": up(P(g + 0.002) - P(g + 0.008)), "pinch": up(P(g - 0.002) - P(g + 0.002)),
                "ahead": up(P(g - 0.006) - P(g - 0.002)), "free": up(tip - pad),
                "off_up": off[2] * 1000, "off_side": off[0] * 1000,
                "pad_height": (pad - self.e8)[2] * 1000}

    def cam_close(self, v):
        """Tracks the pad, looking along the fingers' closing axis (hand y), so up/down angles in the hand show true."""
        hy = v["X"][:, 1]
        az = math.degrees(math.atan2(hy[1], hy[0]))
        return (v["pad"] + v["X"][:, 0] * 0.018, 0.085, az, -4)


def arrow(dr, a, b, col, w):
    dr.line([a, b], fill=col, width=w)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    for s in (2.6, -2.6):
        dr.line([b, (b[0] - 16 * math.cos(ang + s * 0.18), b[1] - 16 * math.sin(ang + s * 0.18))], fill=col, width=w)


def tag(dr, xy, text, col, s=1.0, anchor="la"):
    f = font(int(20 * s), True)
    bb = dr.textbbox(xy, text, font=f, anchor=anchor)
    dr.rounded_rectangle((bb[0] - 7 * s, bb[1] - 5 * s, bb[2] + 7 * s, bb[3] + 5 * s), int(6 * s), fill=(15, 18, 28, 225),
                         outline=col, width=2)
    dr.text(xy, text, font=f, fill=col, anchor=anchor)


def close_overlay(R, v, dr, dx, dy, s, big=True):
    """Hand axis (white, dashed), string inside the pinch (amber) and free end (cyan), angles, pinch marker."""
    L = 0.040
    pad = v["pad"]
    pp = R.project(pad)
    if pp is None:
        return
    P0 = (pp[0] + dx, pp[1] + dy)
    X = v["X"]
    ref = R.project(pad + X[:, 0] * L)
    if ref:
        a, b = P0, (ref[0] + dx, ref[1] + dy)
        for k in range(0, 20, 2):
            dr.line([(a[0] + (b[0] - a[0]) * k / 20, a[1] + (b[1] - a[1]) * k / 20),
                     (a[0] + (b[0] - a[0]) * (k + 1) / 20, a[1] + (b[1] - a[1]) * (k + 1) / 20)], fill=WHITE, width=int(3 * s))
        tag(dr, (b[0] + 10 * s, b[1] + 6 * s), "hand axis", WHITE, s * 0.8)
    tp = R.project(v["tip"])
    if tp:
        arrow(dr, P0, (tp[0] + dx, tp[1] + dy), CYAN, int(4 * s))
        tag(dr, (tp[0] + dx + 12 * s, tp[1] + dy - 34 * s), f"free end {v['free']:+.1f}°", CYAN, s)
    r = 22 * s
    dr.ellipse((P0[0] - r, P0[1] - r, P0[0] + r, P0[1] + r), outline=AMBER, width=int(4 * s))
    if big:
        tag(dr, (P0[0] - 30 * s, P0[1] + 40 * s), f"in the pinch {v['pinch']:+.1f}°  ·  behind {v['behind']:+.1f}°", AMBER, s,
            anchor="ra")


def header(dr, w, s, title, t, speed):
    dr.text((28 * s, 12 * s), title, font=font(int(34 * s), True), fill=INK)
    dr.text((28 * s, 56 * s), "Step A9 (carry M08-throat → M07-throat) · string hanging · recorded MuJoCo states · run A9aim2fail",
            font=font(int(20 * s)), fill=DIM)
    bx = w - 28 * s - 470 * s
    dr.rounded_rectangle((bx, 10 * s, w - 28 * s, 84 * s), int(10 * s), fill=PANEL)
    dr.ellipse((bx + 16 * s, 24 * s, bx + 32 * s, 40 * s), fill=GREEN)
    dr.text((bx + 42 * s, 16 * s), "RECORDED MuJoCo SIMULATION", font=font(int(22 * s), True), fill=INK)
    spd = "hold (one recorded frame)" if speed == 0 else (f"fast {speed:.1f}×" if speed > 1.05 else f"slow motion {speed:.2f}×")
    dr.text((bx + 16 * s, 50 * s), f"{spd}   ·   t = {t:.2f} s", font=font(int(20 * s)), fill=DIM)


def footer(dr, w, h, s, cap, v, kind):
    yb = int((Y0 + PH + 12) * s)
    cw = 1240 * s
    dr.rounded_rectangle((24 * s, yb, 24 * s + cw, yb + 150 * s), int(10 * s), fill=PANEL)
    dr.rectangle((24 * s, yb, 30 * s, yb + 150 * s), fill={"measured": ACCENT, "fail": RED}.get(kind, ACCENT))
    for i, c in enumerate(cap):
        dr.text((48 * s, yb + 14 * s + 44 * s * i), c, font=font(int(26 * s)), fill=INK)
    mx = 24 * s + cw + 18 * s
    dr.rounded_rectangle((mx, yb, w - 24 * s, yb + 150 * s), int(10 * s), fill=PANEL)
    rows = [("free end vs hand (measured)", f"{v['free']:+.1f}°"), ("string in the pinch vs hand", f"{v['pinch']:+.1f}°"),
            ("tip vs M07-throat axis: up", f"{v['off_up']:+.1f} mm" if abs(v["off_up"]) < 60 else "—  (far away)"),
            ("hand above M08-throat", f"{v['pad_height']:.0f} mm")]
    for i, (a, b) in enumerate(rows):
        cx, cy = mx + 16 * s + (i % 2) * 300 * s, yb + 12 * s + (i // 2) * 70 * s
        dr.text((cx, cy), a, font=font(int(18 * s)), fill=DIM)
        dr.text((cx, cy + 22 * s), b, font=font(int(26 * s), True), fill=INK)
    dr.text((24 * s, h - 32 * s), "Angles: direction of the string relative to the hand's own axis (+ = up), measured on every "
            "recorded frame.  Forces were NOT recorded.  Slow motion repeats frames (30 frames/s recording).",
            font=font(int(17 * s)), fill=DIM)


def frame_carry(R, t, speed, cap, kind, wide, hl_motion=True, s=1.0):
    v = R.meas()
    w, h, pw, ph, y0 = int(W * s), int(H * s), int(PW * s), int(PH * s), int(Y0 * s)
    left = R.render(wide, pw, ph)
    pts_l = {"pad": R.project(v["pad"]), "tip": R.project(v["tip"]), "m07": R.project(R.h7["entry"]),
             "m08": R.project(R.e8)}
    a8 = R.S.arc_from_tip(R.e8)[0]                                     # loop: projected with the WIDE camera
    loop = [R.project(R.S.point_at_distance_from_tip(x)) for x in np.arange(v["g"], a8, 0.003)]
    loop = [(p[0], p[1] + y0) for p in loop if p]
    k = min(int(np.searchsorted(R.t, t + 0.4)), len(R.t) - 1)          # where the hand is 0.4 s later (recorded)
    qsave = R.d.qpos.copy()
    R.d.qpos[:] = R.q[k]
    mujoco.mj_forward(R.S.model, R.d)
    nxt = R.project(R.S.pad())
    R.d.qpos[:] = qsave
    mujoco.mj_forward(R.S.model, R.d)
    right = R.render(R.cam_close(v), pw, ph, see=True)
    base = Image.new("RGB", (w, h), (10, 14, 24))
    base.paste(Image.fromarray(left), (0, y0))
    im = base.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    # left annotations: the loop (recorded string points between M08-throat and the fingers, drawn thicker), holes,
    # hand motion (recorded), tip
    if len(loop) > 1:
        dr.line(loop, fill=(255, 110, 40, 235), width=int(5 * s))
        mid_pt = loop[len(loop) // 2]
        tag(dr, (mid_pt[0] + 14 * s, mid_pt[1]), f"loop M08 → fingers: {(a8 - v['g']) * 1000:.0f} mm (recorded)", (255, 140, 60), s * 0.8)
    for key, txt, col in (("m08", "M08-throat", WHITE), ("m07", "M07-throat (target)", GREEN)):
        p = pts_l[key]
        if p:
            dr.ellipse((p[0] - 8 * s, p[1] + y0 - 8 * s, p[0] + 8 * s, p[1] + y0 + 8 * s), outline=col, width=3)
            tag(dr, (p[0] + (14 if key == "m07" else -14) * s, p[1] + y0 + 20 * s), txt, col, s * 0.85,
                anchor="la" if key == "m07" else "ra")
    if hl_motion and pts_l["pad"] and nxt and np.hypot(nxt[0] - pts_l["pad"][0], nxt[1] - pts_l["pad"][1]) > 6 * s:
        a = (pts_l["pad"][0], pts_l["pad"][1] + y0)
        b = (a[0] + (nxt[0] - pts_l["pad"][0]) * 2.5, a[1] + (nxt[1] - pts_l["pad"][1]) * 2.5)
        arrow(dr, a, b, MAG, int(4 * s))
        tag(dr, (b[0] + 10 * s, b[1] - 10 * s), "hand moves (recorded)", MAG, s * 0.8)
    im = Image.alpha_composite(im, ov)
    base2 = Image.new("RGBA", im.size, (0, 0, 0, 0))
    base2.paste(Image.fromarray(right).convert("RGBA"), (pw, y0))
    im = Image.alpha_composite(im, base2)
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    close_overlay(R, v, dr, pw, y0, s)
    for x, txt in ((0, "WIDE VIEW: carry; orange = loop between M08 and the fingers"), (pw, "CLOSE-UP: fingertips (see-through), view along the closing axis")):
        f = font(int(20 * s), True)
        tw = dr.textbbox((0, 0), txt, font=f)[2]
        dr.rounded_rectangle((x + 12 * s, y0 + 10 * s, x + 32 * s + tw, y0 + 42 * s), int(6 * s), fill=PANEL)
        dr.text((x + 22 * s, y0 + 13 * s), txt, font=f, fill=INK)
    header(dr, w, s, "Why the free end ends up tilted in the fingers", t, speed)
    footer(dr, w, h, s, cap, v, kind)
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def frame_compare(R, tb, ta, cap, s=1.0, misalign=False):
    w, h, pw, ph, y0 = int(W * s), int(H * s), int(PW * s), int(PH * s), int(Y0 * s)
    base = Image.new("RGB", (w, h), (10, 14, 24))
    vals = []
    for i, tt in enumerate((tb, ta)):
        R.at(tt)
        v = R.meas()
        vals.append(v)
        img = R.render(R.cam_close(v), pw, ph, see=True)
        base.paste(Image.fromarray(img), (i * pw, y0))
        ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        close_overlay(R, v, dr, i * pw, y0, s)
        txt = (f"BEFORE the carry  (t = {tt:.1f} s)", f"AFTER the carry, in front of M07  (t = {tt:.1f} s)")[i]
        f = font(int(22 * s), True)
        tw = dr.textbbox((0, 0), txt, font=f)[2]
        dr.rounded_rectangle((i * pw + 12 * s, y0 + 10 * s, i * pw + 32 * s + tw, y0 + 46 * s), int(6 * s), fill=PANEL)
        dr.text((i * pw + 22 * s, y0 + 14 * s), txt, font=f, fill=(INK if i == 0 else AMBER))
        base = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    im = base.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    dr.line([(pw, y0), (pw, y0 + ph)], fill=(80, 90, 110), width=3)
    if misalign:
        # the free end's line continued to M07-throat, vs the hole axis (measured on the 'after' frame)
        v = vals[1]
        tp = R.project(v["tip"])
        ax = R.project(R.h7["entry"] - R.h7["dir"] * 0.0) if R.project(R.h7["entry"]) else None
        if tp and ax:
            a = (tp[0] + pw, tp[1] + y0)
            b = (ax[0] + pw, ax[1] + y0)
            arrow(dr, a, b, RED, int(4 * s))
            tag(dr, (b[0] + 12 * s, b[1] + 10 * s), f"tip is {v['off_up']:.1f} mm above the hole axis", RED, s)
    header(dr, w, s, "Before vs after the carry: the string turned in the fingers", ta, 0)
    footer(dr, w, h, s, cap, vals[1], "fail" if misalign else "measured")
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def main():
    R = Rot()
    R.S.end = "A"
    mid = (R.e8 + R.h7["entry"]) / 2 + np.array([0.0, 0.06, 0.08])
    wide = (mid, 0.34, -40, -12)
    segs = [
        dict(t0=T_START, t1=T_TURN0, secs=5.0, kind="measured",
             cap=["1  The Panda carries the string up and around, from M08 toward M07.",
                  "Measured: the free end starts only a little tilted (+3.4°) in the fingers."]),
        dict(t0=T_TURN0, t1=T_TURN1, secs=6.0, kind="measured",
             cap=["2  SLOW MOTION: here the string turns INSIDE the pinch (amber circle).",
                  "Measured: in the pinch +9.9° → +11.8°; free end +7.3° → +10.4° in 3.5 s."]),
        dict(t0=T_TURN1, t1=T_END, secs=3.0, kind="measured",
             cap=["3  The hand comes down in front of M07-throat. The tilt stays.",
                  "Measured at the end: free end +11.1° up in the fingers."]),
    ]
    out = HERE / "video_A9_string_rotation.mp4"
    wr = imageio.get_writer(out, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=None,
                            output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart"], macro_block_size=1)
    n = 0
    for sg in segs:
        k = int(round(sg["secs"] * FPS))
        speed = (sg["t1"] - sg["t0"]) / sg["secs"]
        for j in range(k):
            t = R.at(sg["t0"] + (sg["t1"] - sg["t0"]) * j / max(1, k - 1))
            wr.append_data(frame_carry(R, t, speed, sg["cap"], sg["kind"], wide))
            n += 1
    cmp_cap = ["4  Same fingers, same string: before +3.4°, after +11.1° (measured).",
               "Hypothesis (forces not recorded): the loop's bending pushes on the string at the fingers."]
    f = frame_compare(R, T_START + 0.05, T_END, cmp_cap)
    for _ in range(int(5.0 * FPS)):
        wr.append_data(f)
        n += 1
    mis_cap = ["5  Result: the free end points above M07-throat.",
               "Measured: the tip is about 6 mm above the hole axis before any aiming."]
    f = frame_compare(R, T_START + 0.05, T_END, mis_cap, misalign=True)
    for _ in range(int(3.5 * FPS)):
        wr.append_data(f)
        n += 1
    wr.close()
    print(f"{out.name}: {n / FPS:.1f} s", flush=True)
    Image.fromarray(frame_compare(R, T_START + 0.05, T_END, mis_cap, s=4 / 3, misalign=True)).save(
        HERE / "screenshot_A9_string_rotation_before_after.png")
    R.at(180.7)
    Image.fromarray(frame_carry(R, 180.7, 0, segs[1]["cap"], "measured", wide, s=4 / 3)).save(
        HERE / "screenshot_A9_string_rotation_during_carry.png")


if __name__ == "__main__":
    main()
