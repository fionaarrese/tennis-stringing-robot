r"""
make_contact_comparison_video.py - side-by-side close-ups of the six finger-string contact settings compared by
six_mains/contact_compare.py (2026-11-15). Rendered only from the recorded states of each run
(six_mains/diagnostics/contact_compare/<config>/qpos_1ms.npz, signals.npz); nothing is re-simulated. All six start from
the same saved state (preclose.pkl) and run the same close / 3 s hold / 5 mm move / 1 s hold.

Each tile: section view along the V-grooves (string in front of the fingertips hidden; camera follows the hand) and a
trace of the string's position in the groove depth.

    .venv\Scripts\python.exe research_videos\grip_chatter_diagnostic\make_contact_comparison_video.py
Outputs here: contact_comparison.mp4, contact_comparison_1..3.png
"""
import json
import math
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

D = ROOT / "six_mains" / "diagnostics" / "contact_compare"
FPS, W, H = 30, 1920, 1080
INK, DIM, BG, PANEL = (235, 238, 245), (150, 158, 175), (14, 17, 24), (26, 30, 40)
AMBER, GREEN, RED, CYAN = (255, 184, 40), (110, 230, 120), (255, 90, 80), (60, 210, 255)
ORDER = ["B0", "A", "B", "C", "D", "E"]
TW, TH, RH = 640, 450, 330          # tile, render height
FOV, DIST = 1.6, 0.10


def font(sz, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf", int(sz))


run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_video")
S, m, d = run.S, run.S.model, run.S.data
S.load(D / "preclose.pkl")
S.end = "A"
m.vis.global_.offwidth, m.vis.global_.offheight = 1920, 1080
m.vis.global_.fovy = FOV
REN = mujoco.Renderer(m, RH, TW)
sg = np.array(sorted(S.string_geoms))
rgba0 = m.geom_rgba.copy()
CMP = json.loads((D / "comparison.json").read_text())
RUNS = {}
for c in ORDER:
    z = np.load(D / c / "qpos_1ms.npz")
    s = np.load(D / c / "signals.npz", allow_pickle=True)
    r = json.loads((D / c / "run.json").read_text())
    RUNS[c] = {"Q": z["qpos"], "QT": z["t"], "t": s["t"], "z": s["str_z"] * 1000,
               "fn": (s["fn_l"] + s["fn_r"]) / 2, "nc": (s["n_con_l"] + s["n_con_r"]) / 2,
               "pen": s["pen_max"] * 1000, "g": s["grip_from_A_mm"], "ph": s["phase"].astype(str),
               "res": r["result"], "set": r["settings"]}
T_HOLD = float(RUNS["B"]["t"][np.argmax(RUNS["B"]["ph"] == "hold")])


def cam(look, f):
    c = mujoco.MjvCamera()
    c.lookat[:] = look
    c.distance = DIST
    c.azimuth = math.degrees(math.atan2(f[1], f[0]))
    c.elevation = math.degrees(math.asin(float(np.clip(f[2], -1, 1))))
    return c


def at(R, key, t):
    return R[key][min(int(np.searchsorted(R["t"], t)), len(R["t"]) - 1)]


def tile(c, t, win):
    R = RUNS[c]
    stopped = not R["res"]["ok"] and t > R["res"]["t"]
    tq = min(t, R["QT"][-1])
    k = min(int(np.searchsorted(R["QT"], tq)), len(R["QT"]) - 1)
    d.qpos[:] = R["Q"][k]
    mujoco.mj_kinematics(m, d)
    p = S.pad()
    Rm = d.site_xmat[S.arm.site].reshape(3, 3)
    xl = (d.geom_xpos[sg] - p) @ Rm[:, 0]
    m.geom_rgba[:] = rgba0
    m.geom_rgba[sg[xl > 0.0035], 3] = 0.0
    REN.update_scene(d, cam(p, -Rm[:, 0]))
    img = Image.new("RGB", (TW, TH), PANEL)
    img.paste(Image.fromarray(REN.render()), (0, 0))
    m.geom_rgba[:] = rgba0
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, TW - 1, TH - 1], outline=(60, 66, 80), width=2)
    tc, dmp = {"B0": (2, 1), "A": (2, 2), "B": (4, 1), "C": (4, 2), "D": (8, 1), "E": (4, 1)}[c]
    title = f"{c}{' (current)' if c == 'B0' else ''}:  {tc} ms, damping ratio {dmp}" + ("  + soft ramp" if c == "E" else "")
    dr.rectangle([0, 0, TW, 34], fill=(0, 0, 0))
    dr.text((10, 6), title, font=font(21, True), fill=AMBER if c == "B0" else INK)
    # trace of the groove-depth position
    y0, h = RH + 6, TH - RH - 40
    a, b = t - win * 0.75, t + win * 0.25
    sel = (R["t"] >= a) & (R["t"] <= b)
    dr.line([(8, y0 + h / 2), (TW - 8, y0 + h / 2)], fill=(60, 66, 80), width=1)
    if sel.sum() > 1:
        X = 8 + (R["t"][sel] - a) / (b - a) * (TW - 16)
        Y = y0 + h / 2 - np.clip(R["z"][sel] - at(R, "z", T_HOLD - 0.01), -0.2, 0.2) / 0.2 * (h / 2 - 4)
        st = max(1, len(X) // 1200)
        dr.line(list(zip(X[::st].tolist(), Y[::st].tolist())), fill=AMBER, width=2)
    xc = 8 + (t - a) / (b - a) * (TW - 16)
    dr.line([(xc, y0), (xc, y0 + h)], fill=INK, width=1)
    dr.text((10, y0), "groove-depth position  +-0.2 mm", font=font(15), fill=DIM)
    tt = min(t, R["t"][-1])
    slip = at(R, "g", tt) - at(R, "g", T_HOLD) if tt > T_HOLD else 0.0
    vals = f"force {at(R, 'fn', tt):5.1f} N   contacts {at(R, 'nc', tt):4.1f}   overlap {at(R, 'pen', tt):.3f} mm   slip {slip:+.3f} mm"
    dr.text((10, TH - 30), vals, font=font(17), fill=INK)
    if stopped:
        dr.rectangle([0, 34, TW, RH], fill=(40, 10, 10))
        dr.text((TW / 2, RH / 2 - 20), "STOPPED", font=font(44, True), fill=RED, anchor="mm")
        dr.text((TW / 2, RH / 2 + 30), f"finger-string overlap > 0.625 mm at t {R['res']['t']:.3f} s", font=font(20), fill=INK,
                anchor="mm")
    return img


def phase(t):
    if t < 387.078:
        return "fingers closing"
    if t < T_HOLD:
        return "closing / settling of the grip"
    if t < T_HOLD + 3.0:
        return "3 s hold (hand still)"
    if t < T_HOLD + 5.0:
        return "one 5 mm pull move"
    return "1 s hold after the move"


def frame(t, speed, win, caps):
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)
    dr.text((24, 12), "Finger-string contact settings compared (same start state, same sequence)", font=font(32, True), fill=INK)
    sp = "real time" if speed >= 0.999 else f"slow motion {1 / speed:.0f}x slower"
    dr.text((24, 54), f"RECORDED MuJoCo states   t = {t:.4f} s   {sp}   ·   {phase(t)}", font=font(21), fill=DIM)
    for i, c in enumerate(ORDER):
        img.paste(tile(c, t, win), ((i % 3) * TW, 92 + (i // 3) * TH))
    for i, cap in enumerate(caps):
        dr.text((24, 92 + 2 * TH + 10 + 40 * i), cap, font=font(25, i == 0), fill=INK)
    return img


SEG = [
    (387.05, 387.50, 6.0, 0.15, ["Closing: the same grasp command and grip force in all six. Watch B0 (current) snap at t 387.31 s",
                                 "and start bouncing; the softer settings settle into the groove without the snap."]),
    (388.000, 388.024, 5.0, 0.024, ["During the hold, slowed 208x: B0 bounces +-0.13 mm every 4 ms; compare the others' traces."]),
    (T_HOLD, T_HOLD + 3.0, 3.0, 3.0, ["The whole 3 s hold in real time (hand still, no pull). Slip counter: string through the fingers."]),
    (T_HOLD + 3.0, T_HOLD + 6.0, 3.0, 3.0, ["One 5 mm pull move, then 1 s still (real time)."]),
]


def summary():
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)
    dr.text((60, 40), "Measured over the 3 s hold (and the move)", font=font(40, True), fill=INK)
    cols = ["", "vibration p-p", "force p-p / 20 ms", "force / finger", "contacts", "overlap max", "slip in hold",
            "slip move+after", "solver iter"]
    xs = [60, 300, 520, 760, 960, 1110, 1300, 1490, 1720]
    for x, ccol in zip(xs, cols):
        dr.text((x, 120), ccol, font=font(21, True), fill=DIM)
    for j, c in enumerate(ORDER):
        r = CMP[c]
        y = 170 + 70 * j
        h_, p_ = r.get("hold"), r.get("pull")
        ok = r["result"]["ok"]
        name = f"{c} {'(current)' if c == 'B0' else ''}"
        dr.text((xs[0], y), name, font=font(24, True), fill=AMBER if c == "B0" else INK)
        if h_ is None:
            dr.text((xs[1], y), "stopped during the hold: finger-string overlap 0.626 mm > 0.625 mm", font=font(24), fill=RED)
            continue
        ov = max(x["finger_string_overlap_mm_max"] for x in (h_, p_, r.get("after")) if x)
        vals = [f"{h_['in_groove_pp_mm_median']:.3f} mm", f"{h_['normal_force_pp_per_20ms_N_median']:.1f} N",
                f"{h_['normal_force_per_finger_N_mean']:.1f} N", f"{h_['contacts_per_finger_mean']:.1f}", f"{ov:.3f} mm",
                f"{h_['material_through_grip_mm']:+.3f} mm",
                f"{(p_['material_through_grip_mm'] + (r['after'] or {}).get('material_through_grip_mm', 0)):+.3f} mm" if p_ else "-",
                f"{h_['solver_iterations_mean']:.0f} / {h_['solver_iterations_max']}"]
        for x, v in zip(xs[1:], vals):
            dr.text((x, y), v, font=font(24), fill=INK if ok else RED)
    dr.text((60, 620), "Limits unchanged: overlap 0.625 mm, slip 1 mm, pull 4 N.", font=font(24), fill=DIM)
    return img


def main():
    out = HERE / "contact_comparison.mp4"
    wr = imageio.get_writer(out, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    shots = []
    for si, (t0, t1, secs, win, caps) in enumerate(SEG):
        n = max(1, int(round(secs * FPS)))
        speed = (t1 - t0) / secs
        for i in range(n):
            t = t0 + (t1 - t0) * i / max(1, n - 1)
            im = frame(t, speed, win, caps)
            wr.append_data(np.asarray(im))
            if (si, i) in ((0, int(n * 0.75)), (1, n // 2)):
                shots.append(im)
        print(f"segment {si + 1}/{len(SEG)} done", flush=True)
    sm = summary()
    for _ in range(int(8 * FPS)):
        wr.append_data(np.asarray(sm))
    wr.close()
    shots.append(sm)
    for k, im in enumerate(shots, 1):
        im.save(HERE / f"contact_comparison_{k}.png")
    print("wrote", out)


if __name__ == "__main__":
    main()
