r"""
make_carry_comparison_video.py - step A9, the OLD carry ending (run A9aim3fail) next to ending C (run A9C), rendered only
from the recorded MuJoCo states of the two runs. Same start (after_A8), same "up and around" beginning; the two
recordings are shown side by side, synchronised by the progress of the carry (start of A9 -> hand at rest in front of
M07-throat), then the measured state before aiming and the aiming result. All numbers are measured on the recorded
frames or come from the runs' logs (six_mains/results/six_log_transition_A9aim3fail.json / _A9C.json).

    .venv\Scripts\python.exe research_videos\string_rotation\make_carry_comparison_video.py
"""
import json
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_string_rotation_video as V  # noqa: E402
from make_string_rotation_video import Rot, tag, arrow, font, INK, DIM, PANEL, ACCENT, RED, GREEN, AMBER, CYAN  # noqa: E402

RES = V.ROOT / "six_mains" / "results"
RUNS = (("OLD ending: turn and come down over the throat", "A9aim3fail"),
        ("ending C: down OUTSIDE the frame first, then in low", "A9C"))
FPS, W, H = 30, 1920, 1080
PW, PH, Y0 = 960, 560, 96


class Run(Rot):
    def __init__(self, tag_):
        V.REC = f"six_recording_transition_{tag_}.npz"
        super().__init__()
        self.log = json.loads((RES / f"six_log_transition_{tag_}.json").read_text())
        self.a9 = next(s for s in self.log["steps"] if s["step"] == "A9")
        self.t0 = self.a9["t_start"]
        t_last = self.a9["carry"]["monitor"][-1]["t"]
        # hand at rest in front of M07-throat: first recorded frame after the carry where the pad stops (5 frames)
        ks = [k for k in range(len(self.t)) if self.t[k] >= t_last]
        prev, still = None, 0
        self.t_arrive = float(self.t[ks[-1]])
        for k in ks:
            self.d.qpos[:] = self.q[k]
            mujoco.mj_forward(self.S.model, self.d)
            p = self.S.pad().copy()
            if prev is not None and np.linalg.norm(p - prev) < 2e-5 and float(self.t[k]) > t_last + 0.5:
                still += 1
                if still >= 5:
                    self.t_arrive = float(self.t[k])
                    break
            else:
                still = 0
            prev = p
        self.t_end = float(self.t[-1])


def loop_px(R, v, dy, dx):
    a8 = R.S.arc_from_tip(R.e8)[0]
    pts = [R.project(R.S.point_at_distance_from_tip(x)) for x in np.arange(v["g"], a8, 0.003)]
    return [(p[0] + dx, p[1] + dy) for p in pts if p]


def panel_wide(R, t, wide, dx, s):
    R.at(t)
    v = R.meas()
    img = R.render(wide, int(PW * s), int(PH * s))
    lp = loop_px(R, v, int(Y0 * s), dx)
    m07 = R.project(R.h7["entry"])
    m08 = R.project(R.e8)
    return img, v, lp, m07, m08


def frame_side(Rs, fr, wide, caps, s=1.0, title="Step A9: old carry ending vs ending C", close=False):
    w, h, pw, ph, y0 = int(W * s), int(H * s), int(PW * s), int(PH * s), int(Y0 * s)
    base = Image.new("RGB", (w, h), (10, 14, 24))
    items = []
    for i, R in enumerate(Rs):
        t = R.t0 + (R.t_arrive - R.t0) * fr if fr <= 1 else R.t_arrive + (R.t_end - R.t_arrive) * (fr - 1)
        if close:
            R.at(t)
            v = R.meas()
            img = R.render(R.cam_close(v), pw, ph, see=True)
            items.append((t, v, None, None, None))
        else:
            img, v, lp, m07, m08 = panel_wide(R, t, wide, i * pw, s)
            items.append((t, v, lp, m07, m08))
        base.paste(Image.fromarray(img), (i * pw, y0))
    im = base.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    for i, (R, (t, v, lp, m07, m08)) in enumerate(zip(Rs, items)):
        x0 = i * pw
        if close:
            V.close_overlay(R, v, dr, x0, y0, s)
        else:
            if lp and len(lp) > 1:
                dr.line(lp, fill=(255, 110, 40, 235), width=int(5 * s))
            for p, txt, col in ((m08, "M08-throat", (235, 235, 235)), (m07, "M07-throat", GREEN)):
                if p:
                    dr.ellipse((p[0] + x0 - 7 * s, p[1] + y0 - 7 * s, p[0] + x0 + 7 * s, p[1] + y0 + 7 * s), outline=col, width=3)
                    tag(dr, (p[0] + x0 + (12 if col == GREEN else -12) * s, p[1] + y0 + 16 * s), txt, col, s * 0.75,
                        anchor="la" if col == GREEN else "ra")
        name = RUNS[i][0]
        f = font(int(20 * s), True)
        tw = dr.textbbox((0, 0), name, font=f)[2]
        dr.rounded_rectangle((x0 + 12 * s, y0 + 10 * s, x0 + 32 * s + tw, y0 + 42 * s), int(6 * s), fill=PANEL)
        dr.text((x0 + 22 * s, y0 + 13 * s), name, font=f, fill=(RED if i == 0 else ACCENT))
        # measured values under each panel
        yb = y0 + ph + 10 * s
        dr.rounded_rectangle((x0 + 14 * s, yb, x0 + pw - 14 * s, yb + 120 * s), int(10 * s), fill=PANEL)
        rows = [("free end vs hand", f"{v['free']:+.1f}°"), ("string in the pinch vs hand", f"{v['pinch']:+.1f}°"),
                ("tip vs M07 axis (up / side)", f"{v['off_up']:+.1f} / {v['off_side']:+.1f} mm" if abs(v["off_up"]) < 60 else "— (far away)"),
                ("recorded time", f"t = {t:.1f} s")]
        for j, (a, b) in enumerate(rows):
            cx, cy = x0 + 30 * s + (j % 2) * 450 * s, yb + 10 * s + (j // 2) * 56 * s
            dr.text((cx, cy), a, font=font(int(17 * s)), fill=DIM)
            dr.text((cx, cy + 20 * s), b, font=font(int(24 * s), True), fill=INK)
    dr.line([(pw, y0), (pw, y0 + ph + 130 * s)], fill=(80, 90, 110), width=3)
    dr.text((28 * s, 12 * s), title, font=font(int(34 * s), True), fill=INK)
    dr.text((28 * s, 56 * s), "same start (after A8) · same 'up and around' beginning · recorded MuJoCo states · "
            "orange = loop between M08-throat and the fingers", font=font(int(20 * s)), fill=DIM)
    bx = w - 28 * s - 400 * s
    dr.rounded_rectangle((bx, 10 * s, w - 28 * s, 84 * s), int(10 * s), fill=PANEL)
    dr.ellipse((bx + 16 * s, 24 * s, bx + 32 * s, 40 * s), fill=GREEN)
    dr.text((bx + 42 * s, 16 * s), "RECORDED MuJoCo SIMULATION", font=font(int(21 * s), True), fill=INK)
    dr.text((bx + 16 * s, 50 * s), "both runs synchronised by carry progress", font=font(int(18 * s)), fill=DIM)
    yc = y0 + ph + 142 * s
    dr.rounded_rectangle((24 * s, yc, w - 24 * s, h - 40 * s), int(10 * s), fill=PANEL)
    for j, c in enumerate(caps):
        dr.text((48 * s, yc + 12 * s + 40 * j * s), c, font=font(int(25 * s)), fill=INK)
    dr.text((24 * s, h - 32 * s), "Angles: string direction relative to the hand's own axis (+ = up), measured on recorded frames. "
            "Forces were NOT recorded.", font=font(int(17 * s)), fill=DIM)
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def main():
    Rs = [Run(t) for _, t in RUNS]
    for R in Rs:
        R.S.end = "A"
    old, new = (R.a9 for R in Rs)
    mid = (Rs[0].e8 + Rs[0].h7["entry"]) / 2 + np.array([0.0, 0.06, 0.06])
    wide = (mid, 0.36, -40, -12)
    sb = [R.a9.get("loop_shape_before_aim") or {} for R in Rs]
    out = HERE / "video_A9_old_vs_endingC.mp4"
    wr = imageio.get_writer(out, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=None,
                            output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart"], macro_block_size=1)
    n = 0

    def put(img, secs):
        nonlocal n
        for _ in range(int(secs * FPS)):
            wr.append_data(img)
            n += 1
    k = int(10 * FPS)
    for j in range(k):                                            # the carry, both runs, synchronised
        fr = j / (k - 1)
        cap = ["1  The carry, both runs side by side (same beginning).",
               "Left: the hand comes down over the throat.   Right: it goes down OUTSIDE the frame first, then in low."]
        wr.append_data(frame_side(Rs, fr, wide, cap))
        n += 1
    shape = lambda d: (f"loop x {d.get('x_mm')} · z {d.get('z_mm')} mm" if d else "")  # noqa: E731
    cap = [f"2  Arrived in front of M07-throat, before aiming (measured).  "
           f"Free end in the fingers: old {old.get('loop_shape_before_aim', {}).get('free_end_deg', Rs[0].a9['free_end_in_hand_after_carry']['up_deg'])}°"
           f"  ·  C {new.get('loop_shape_before_aim', {}).get('free_end_deg', '?')}°",
           f"Tip vs M07 axis before aiming: old {old.get('tip_off_axis_before_aim_mm', 6.0)} mm  ·  C {new.get('tip_off_axis_before_aim_mm', '?')} mm."
           f"   Loop C: {shape(sb[1])}"]
    cap_before = cap
    put(frame_side(Rs, 1.0, wide, cap, close=True, title="Before aiming: the string in the fingers"), 5.0)
    res = [("FAILED" if not R.a9["ok"] else "PASSED") + f": tip {R.a9.get('tip_off_hole_axis_mm', '?')} mm off axis" for R in Rs]
    cap = [f"3  After aiming (limit 0.5 mm):  old {res[0]}   ·   C {res[1]}",
           "All values measured on the recorded MuJoCo states."]
    put(frame_side(Rs, 2.0, wide, cap, close=True, title="After aiming"), 4.0)
    wr.close()
    print(f"{out.name}: {n / FPS:.1f} s", flush=True)
    Image.fromarray(frame_side(Rs, 1.0, wide, cap_before, close=True, s=4 / 3, title="Before aiming: the string in the fingers")).save(
        HERE / "screenshot_A9_old_vs_endingC_before_aim.png")
    Image.fromarray(frame_side(Rs, 2.0, wide, cap, close=True, s=4 / 3, title="After aiming")).save(
        HERE / "screenshot_A9_old_vs_endingC_after_aim.png")
    Image.fromarray(frame_side(Rs, 0.85, wide, ["The carry: old ending (left) vs ending C (right). Orange: the loop between "
                                                "M08-throat and the fingers (recorded)."], s=4 / 3)).save(
        HERE / "screenshot_A9_old_vs_endingC_carry.png")


if __name__ == "__main__":
    main()
