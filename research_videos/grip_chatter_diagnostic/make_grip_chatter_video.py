r"""
make_grip_chatter_video.py - short close-up video of the grip chatter found by six_mains/chatter_diagnostic.py
(2026-11-15), rendered only from the recorded MuJoCo states (diagnostics/chatter_after_L3/qpos_1ms.npz, every 1 ms)
and the per-physics-step signals (signals.npz, every 0.5 ms). Nothing is re-simulated.

Views: (1) section view along the fingers' V-grooves (the string pieces between the camera and the fingertips are
hidden so the string's cross-section in the groove can be seen; the camera follows the hand), (2) context view of
the hand on the loop's M08 leg, (3) traces of the recorded signals with a cursor.

    .venv\Scripts\python.exe research_videos\grip_chatter_diagnostic\make_grip_chatter_video.py
Outputs here: grip_chatter_diagnostic.mp4, screenshot_1..4.png
"""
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

D = ROOT / "six_mains" / "diagnostics" / "chatter_after_L3"
FPS, W, H = 30, 1920, 1080
INK, DIM, BG, PANEL = (235, 238, 245), (150, 158, 175), (14, 17, 24), (26, 30, 40)
AMBER, CYAN, GREEN, RED, MAG = (255, 184, 40), (60, 210, 255), (110, 230, 120), (255, 90, 80), (255, 110, 200)
SNAP_T = 387.3115


def font(sz, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf", int(sz))


run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_video")
S, m, d = run.S, run.S.model, run.S.data
S.load(SL.OUT / "after_L3.pkl")
S.end = "A"
m.vis.global_.offwidth, m.vis.global_.offheight = 1920, 1080
z = np.load(D / "qpos_1ms.npz")
Q, QT = z["qpos"], z["t"]
sz = np.load(D / "signals.npz", allow_pickle=True)
SIG = {k: sz[k] for k in sz.files}
ST = SIG["t"]
OPEN = (SIG["open_l"] + SIG["open_r"]) / 2 * 1000
ZG = SIG["str_z"] * 1000
FN = (SIG["fn_l"] + SIG["fn_r"]) / 2
NC = (SIG["n_con_l"] + SIG["n_con_r"]) / 2
GRIP = SIG["grip_from_A_mm"]
sg = np.array(sorted(S.string_geoms))
rgba0 = m.geom_rgba.copy()
R_sec = mujoco.Renderer(m, 720, 960)
R_ctx = mujoco.Renderer(m, 360, 960)
SEC_FOV, SEC_DIST = 2.4, 0.10
REF_LOC = None                      # string centre in the hand frame just before the snap


def set_frame(t):
    k = min(int(np.searchsorted(QT, t)), len(QT) - 1)
    d.qpos[:] = Q[k]
    mujoco.mj_forward(m, d)
    return float(QT[k])


def cam(look, f, dist):
    f = f / np.linalg.norm(f)
    c = mujoco.MjvCamera()
    c.lookat[:] = look
    c.distance = dist
    c.azimuth = math.degrees(math.atan2(f[1], f[0]))
    c.elevation = math.degrees(math.asin(float(np.clip(f[2], -1, 1))))
    return c


def string_centre_local():
    p = S.pad()
    Rm = d.site_xmat[S.arm.site].reshape(3, 3)
    pts = S.string_points("A")
    a, b = pts[:-1], pts[1:]
    ab = b - a
    u = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.einsum("ij,ij->i", ab, ab), 0, 1)
    q = a + ab * u[:, None]
    i = int(np.argmin(np.linalg.norm(q - p, axis=1)))
    return Rm.T @ (q[i] - p)


def project(pt, look, f, fov, dist, w, h):
    f = f / np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    ppm = h / (2 * dist * math.tan(math.radians(fov) / 2))
    v = pt - look
    return w / 2 + (v @ r) * ppm, h / 2 - (v @ u) * ppm


def render_section():
    p = S.pad()
    Rm = d.site_xmat[S.arm.site].reshape(3, 3)
    xl = (d.geom_xpos[sg] - p) @ Rm[:, 0]
    m.geom_rgba[:] = rgba0
    m.geom_rgba[sg[xl > 0.0035], 3] = 0.0
    m.vis.global_.fovy = SEC_FOV
    f = -Rm[:, 0]
    R_sec.update_scene(d, cam(p, f, SEC_DIST))
    img = Image.fromarray(R_sec.render())
    m.geom_rgba[:] = rgba0
    dr = ImageDraw.Draw(img)
    # where the string centre was in the firm state (fixed in the hand frame) and where it is now
    if REF_LOC is not None:
        x, y = project(p + Rm @ REF_LOC, p, f, SEC_FOV, SEC_DIST, 960, 720)
        dr.line([(x - 150, y), (x - 40, y)], fill=GREEN, width=3)
        dr.line([(x + 40, y), (x + 150, y)], fill=GREEN, width=3)
        dr.text((x + 156, y - 14), "firm-state centre", font=font(20), fill=GREEN)
    x, y = project(p + Rm @ string_centre_local(), p, f, SEC_FOV, SEC_DIST, 960, 720)
    dr.ellipse([x - 7, y - 7, x + 7, y + 7], outline=AMBER, width=3)
    # scale bar 0.5 mm
    ppm = 720 / (2 * SEC_DIST * math.tan(math.radians(SEC_FOV) / 2))
    dr.line([(40, 680), (40 + 0.0005 * ppm, 680)], fill=INK, width=5)
    dr.text((40, 646), "0.5 mm", font=font(22, True), fill=INK)
    return img


def render_context():
    p = S.pad()
    Rm = d.site_xmat[S.arm.site].reshape(3, 3)
    f = -Rm[:, 1] * 0.6 + Rm[:, 2] * 0.3 - Rm[:, 0] * 0.7
    m.vis.global_.fovy = 24
    R_ctx.update_scene(d, cam(p + [0, 0, 0.01], f, 0.30))
    return Image.fromarray(R_ctx.render())


def traces(t, win, x0, y0, w, h):
    """Recorded signals around t (window `win` s, cursor at t)."""
    img = Image.new("RGB", (w, h), PANEL)
    dr = ImageDraw.Draw(img)
    a, b = t - win * 0.75, t + win * 0.25
    sel = (ST >= a) & (ST <= b)
    rows = [("string position in the groove depth (mm)", ZG, (-0.2, 0.2), AMBER),
            ("finger normal force per finger (N)", FN, (0, 100), CYAN),
            ("finger opening (mm)", OPEN, (0.3, 0.65), GREEN)]
    rh = (h - 30) / 3
    for i, (name, y, (lo, hi), col) in enumerate(rows):
        top = 10 + i * rh
        dr.text((12, top), name, font=font(19, True), fill=col)
        yy = y[sel]
        tt = ST[sel]
        if len(tt) > 1:
            X = 12 + (tt - a) / (b - a) * (w - 24)
            Y = top + rh - 8 - (np.clip(yy, lo, hi) - lo) / (hi - lo) * (rh - 34)
            step = max(1, len(X) // 1500)
            dr.line(list(zip(X[::step].tolist(), Y[::step].tolist())), fill=col, width=2)
        dr.text((w - 12, top), f"{lo:g} .. {hi:g}", font=font(16), fill=DIM, anchor="ra")
    xc = 12 + (t - a) / (b - a) * (w - 24)
    dr.line([(xc, 6), (xc, h - 22)], fill=INK, width=2)
    if a <= SNAP_T <= b:
        xs = 12 + (SNAP_T - a) / (b - a) * (w - 24)
        dr.line([(xs, 6), (xs, h - 22)], fill=RED, width=1)
        dr.text((xs + 4, h - 22), "snap", font=font(16), fill=RED)
    dr.text((12, h - 22), f"window {win * 1000:.0f} ms" if win < 1 else f"window {win:.1f} s", font=font(16), fill=DIM)
    return img


def phase_of(t):
    if t < 387.078:
        return "fingers closing"
    if t < SNAP_T:
        return "closed - firm"
    if t < 387.5145:
        return "closed - chatter starts"
    if t < 390.5145:
        return "3 s hold (hand still)"
    if t < 392.5165:
        return "one 5 mm pull move"
    return "1 s hold after the move"


def value_at(arr, t):
    return arr[min(int(np.searchsorted(ST, t)), len(ST) - 1)]


def frame(t, speed, caps, win):
    tq = set_frame(t)
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)
    dr.text((28, 16), "Grip chatter diagnostic (from after_L3): string in the V-groove fingertips", font=font(34, True), fill=INK)
    sp = "real time" if speed >= 0.999 else f"slow motion {1 / speed:.0f}x slower"
    dr.text((28, 58), f"RECORDED MuJoCo states   t = {tq:.4f} s   {sp}   ·   {phase_of(tq)}", font=font(22), fill=DIM)
    img.paste(render_section(), (0, 96))
    dr.rectangle([0, 96, 959, 815], outline=(60, 66, 80), width=2)
    dr.text((14, 104), "SECTION VIEW along the grooves (string in front of the fingertips hidden)", font=font(19, True), fill=INK)
    img.paste(render_context(), (960, 96))
    dr.text((974, 104), "CONTEXT: the hand on the loop's M08 leg", font=font(19, True), fill=INK)
    img.paste(traces(tq, win, 960, 456, 960, 360), (960, 456))
    # live values
    ncon = value_at(NC, tq)
    vals = f"contacts per finger {ncon:4.1f}    normal force {value_at(FN, tq):5.1f} N    opening {value_at(OPEN, tq):.3f} mm    " \
           f"string slid since close {value_at(GRIP, tq) - value_at(GRIP, 387.5145) if tq > 387.5145 else 0.0:+.3f} mm"
    dr.text((28, 826), vals, font=font(21), fill=INK)
    for i, c in enumerate(caps):
        dr.text((28, 870 + 44 * i), c, font=font(27, i == 0), fill=INK if i == 0 else (215, 220, 230))
    dr.text((28, H - 30), "Unchanged physics (0.5 ms, V-groove fingertips, string model). Values measured on the recorded states; nothing re-simulated.",
            font=font(17), fill=DIM)
    return img


SEG = [  # (t0, t1, video s, trace window s, captions)
    (386.70, 387.07, 2.0, 0.4, ["The fingers close on the string (L4's grasp, run again from after_L3, unchanged settings).",
                                "Watch the pink circle: the string's cross-section between the two V-groove fingertips."]),
    (387.07, 387.300, 3.0, 0.12, ["First contact: the string rests FIRM on the groove - 2 contacts per finger, ~32 N each.",
                                  "The string is still. This is the good (firm) grip state."]),
    (387.300, 387.345, 6.0, 0.03, ["t = 387.312 s: with the hand still and no pull, the string SNAPS deeper into the V.",
                                   "Contacts jump from 2 to 15-28 per finger and a 250 Hz bounce starts (the chatter state)."]),
    (388.000, 388.024, 5.0, 0.024, ["Chatter during the hold: the string bounces +-0.13 mm every 4 ms (8 physics steps).",
                                    "Each finger's force swings 90 -> 12 N every cycle; contacts break and re-form."]),
    (387.52, 390.52, 3.0, 3.0, ["The whole 3 s hold (real time): the bounce never stops,",
                                "and 0.40 mm of string creeps through the fingers with NO pulling force."]),
    (390.515, 392.52, 2.0, 2.0, ["One 5 mm pull move (real time): the chatter continues unchanged.",
                                 "The far loop moves only 3-5 mm/s; the grip vibrates at ~86 mm/s."]),
    (392.52, 393.50, 1.2, 1.0, ["1 s hold after the move: still chattering. Diagnostic ends here, still holding."]),
]


def summary_card():
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)
    dr.text((80, 70), "What the recorded states show", font=font(48, True), fill=INK)
    lines = [
        ("Chatter starts during the stationary close, 0.23 s after first contact - not when pulling starts.", AMBER),
        ("It is locked to the solver: period 4 ms = 8 physics steps; finger contacts' time constant is 2 ms (4 steps).", INK),
        ("The string pops from 2 groove contacts to 11-28 box contacts per finger, then bounces between them.", INK),
        ("The loop is not driving it: string >60 mm from the grip moves 3-5 mm/s and does not change at the onset.", INK),
        ("Consequence: 0.40 mm slip in 3 s with no pull; L4's 1.37 mm slip happened when this state started mid-stroke.", RED),
        ("Verdict: numerical contact instability in the V-groove grip (the loop at most a small trigger).", GREEN),
        ("No fix applied yet - next step waits for approval.", DIM),
    ]
    for i, (s, c) in enumerate(lines):
        dr.text((80, 190 + 104 * i), s, font=font(31, i in (0, 5)), fill=c)
    return img


def title_card():
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)
    dr.text((W / 2, 380), "Why does the grip chatter?", font=font(64, True), fill=INK, anchor="mm")
    dr.text((W / 2, 470), "Diagnostic from the saved after_L3 state: grasp, hold 3 s, one 5 mm pull, hold 1 s",
            font=font(32), fill=DIM, anchor="mm")
    dr.text((W / 2, 530), "Recorded MuJoCo states, physics unchanged (0.5 ms, V-groove fingertips)", font=font(28), fill=DIM,
            anchor="mm")
    return img


def main():
    global REF_LOC
    set_frame(387.30)
    REF_LOC = string_centre_local()
    out = HERE / "grip_chatter_diagnostic.mp4"
    wr = imageio.get_writer(out, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    shots = {}
    tc = np.asarray(title_card())
    for _ in range(int(2.5 * FPS)):
        wr.append_data(tc)
    for si, (t0, t1, secs, win, caps) in enumerate(SEG):
        n = max(1, int(round(secs * FPS)))
        speed = (t1 - t0) / secs
        for i in range(n):
            t = t0 + (t1 - t0) * i / max(1, n - 1)
            im = frame(t, speed, caps, win)
            wr.append_data(np.asarray(im))
            if (si, i) in ((1, n // 2), (2, int(n * 0.45)), (3, n // 2)):
                shots[len(shots) + 1] = im
        print(f"segment {si + 1}/{len(SEG)} done", flush=True)
    sc = summary_card()
    for _ in range(int(7 * FPS)):
        wr.append_data(np.asarray(sc))
    wr.close()
    shots[len(shots) + 1] = sc
    for k, im in shots.items():
        im.save(HERE / f"screenshot_{k}.png")
    print("wrote", out)


if __name__ == "__main__":
    main()
