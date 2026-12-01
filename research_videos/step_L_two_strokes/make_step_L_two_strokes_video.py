r"""
make_step_L_two_strokes_video.py - short educational video (about 40 s) of the passed two-stroke step L test (L2,
2026-11-14), rendered ONLY from recorded MuJoCo states: six_mains/results/six_recording_stepL_L2stroke2track_pass.npz
(t 272.0-337.8 s). Nothing is simulated or invented: every picture is a recorded frame, every arrow is the real motion
of the string / hand between recorded frames, every number is measured on the frame or quoted from the run's log
(six_log_stepL_L2stroke2track_pass.json).

Layout: main view (wide or close-up) + wide / close-up + side view of the loop; captions, a feed bar, slow motion
during the release and the regrasp, a before/after comparison of the loop at the end.

    .venv\Scripts\python.exe research_videos\step_L_two_strokes\make_step_L_two_strokes_video.py [preview]

Outputs here: step_L_two_strokes.mp4 and screenshot_*.png (2560 x 1440).
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "string_division_explanation"))

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import make_string_division_video_v2 as V  # noqa: E402  (loads the passed L2 recording; drawing helpers)
from make_string_division_video_v2 import (R, S, d, h, run, render, poly, dot, arrow, dashed, label, tag, font,  # noqa: E402
                                           INK, DIM, PANEL, ACCENT, GREEN, AMBER, RED, YELLOW, MAGENTA, CYAN, LIME,
                                           ORANGE, TARGET_FROM_A, A0_M08H)

FPS, W, H = 30, 1920, 1080
MW, MH, SW, SH, Y0 = 1280, 720, 640, 360, 90
NEED = (TARGET_FROM_A - A0_M08H) * 1000          # 965 mm to feed through M08 before the central clamp closes
T_GRASP2 = 312.3                                 # fingers closed for stroke 2 (recorded)

WIDE = ((-0.05, 0.05, 0.86), 1.38, 215, -20)
SIDE = ((0.0, 0.42, 1.09), 0.56, 0, -4)
RACKET = ((0.0, 0.0, 1.0), 0.78, 215, -38)
TOPV = ((0.0, 0.33, 1.05), 0.36, 0, -89)


def close_cam():
    """Close-up beside the gripper and M08-throat: looks at a point between the grasp area and the hand."""
    p = S.pad()
    g = h["M08-throat"]["entry"] + np.array([0, 0.012, 0])
    la = g + 0.5 * np.clip(p - g, [-0.1, -0.05, -0.02], [0.1, 0.16, 0.08])
    return (tuple(la), 0.21, 20, -18)


# (t0, t1, video seconds, main view, small top view, captions, flags)
SEG = [
    (272.0, 272.0, 5.0, "racket", "wide",
     ["Start: the string runs through the racket. Clamp A holds the string tip at M07.",
      "Clamp B waits OPEN underneath M08. Goal: feed string through M08 before clamp B closes."], {"setup": True}),
    (275.1, 282.4, 3.0, "close", "wide",
     ["Pull 1: the Panda moves to the loop and grips the M08 leg 12 mm from the hole."], {"n": 1}),
    (282.4, 298.4, 5.0, "close", "wide",
     ["The Panda pulls about 15 cm. The string slides through M08 (arrows show the string moving)."], {"n": 1, "move": True}),
    (298.4, 302.0, 5.0, "close", "wide",
     ["Release: the fingers open wide, then the open hand lifts 5 cm straight up.",
      "The loop is free and moves on its own."], {"n": 1, "slow": True}),
    (302.0, 307.2, 1.5, "wide", "close",
     ["The robot waits until the string near the next grip point is still (under 5 mm/s)."], {"n": 1}),
    (307.2, 311.0, 2.0, "close", "wide",
     ["Pull 2: the Panda comes back to the same spot near M08..."], {"n": 2}),
    (311.0, 312.6, 3.5, "close", "wide",
     ["...and closes its fingers on the string, lined up with the real string direction."], {"n": 2, "slow": True}),
    (312.6, 332.0, 7.0, "close", "wide",
     ["The Panda pulls another 15 cm. The wrist turns slowly so the fingers stay lined up",
      "with the string (white = fingers, green = string)."], {"n": 2, "move": True, "wrist": True}),
    (332.0, 337.7, 2.0, "wide", "close",
     ["Release again: fingers open, hand lifts. Both pulls passed every safety check."], {"n": 2}),
]
FINAL_SECS = 7.0


# ---- measurements on the current frame ------------------------------------------------------------------------------
def string_A():
    pts = S.string_points("A")[::-1]                     # from end A
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return pts, arc


def at_arc(pts, arc, a):
    return np.array([np.interp(a, arc, pts[:, i]) for i in range(3)])


def grip_info(v):
    """Hand x axis (finger V-groove line) and the string leaving the grip toward M08-throat."""
    if v["grip"] is None:
        return None
    pts, arc = string_A()
    k = int(np.argmin(np.linalg.norm(pts - S.pad(), axis=1)))
    a_g, a_h = arc[k], run.at_hole_from_A("M08-throat")
    if a_h - a_g < 0.016:
        return None
    x = d.site_xmat[S.arm.site].reshape(3, 3)[:, 0].copy()
    sdir = at_arc(pts, arc, a_g + 0.008) - at_arc(pts, arc, a_h)
    sdir /= np.linalg.norm(sdir)
    return {"x": x, "s": sdir, "ang": math.degrees(math.acos(abs(float(np.clip(x @ sdir, -1, 1)))))}


def motion(t, dt=0.3):
    """Real motion between recorded frames: string pieces at M08-throat and M08-head, and the hand (unit dirs, mm/s)."""
    pts0 = S.string_points("A").copy()
    pad0 = S.pad()
    i_t = int(np.argmin(np.linalg.norm(pts0 - h["M08-throat"]["entry"], axis=1)))
    i_h = int(np.argmin(np.linalg.norm(pts0 - h["M08-head"]["entry"], axis=1)))
    t1 = R.at(t + dt)
    pts1, pad1 = S.string_points("A").copy(), S.pad()
    R.at(t)
    span = max(t1 - t, 1e-3)
    out = {}
    for key, i, p in (("throat", i_t, pts0[i_t]), ("head", i_h, pts0[i_h]), ("hand", None, pad0)):
        dd = (pts1[i] - pts0[i]) if i is not None else (pad1 - pad0)
        sp = float(np.linalg.norm(dd)) / span
        out[key] = (p, dd / max(np.linalg.norm(dd), 1e-9), sp * 1000)
    return out


# ---- drawing ------------------------------------------------------------------------------------------------------
def cam_of(name):
    return {"wide": WIDE, "close": close_cam(), "side": SIDE, "racket": RACKET, "top": TOPV}[name]


def string_layers(dr, v, name, s):
    """Loop (cyan, M07-throat .. M08-throat), end A's side (yellow), the rest (pink), held leg (green)."""
    pts, arcB, L = v["pts"], v["arcB"], v["L"]
    kA = int(np.argmin(abs(arcB - (L - v["a8"]))))
    wd = max(2, int((3 if name == "wide" else 4) * s))
    poly(dr, R, pts[:kA + 1], MAGENTA + (200,), wd, (0, 0))
    poly(dr, R, pts[kA:], YELLOW + (230,), wd, (0, 0))
    lo, hi = sorted((v["i7"], v["i8"]))
    poly(dr, R, pts[lo:hi + 1], CYAN + (245,), wd + 1, (0, 0))
    if v["grip"] is not None:
        lo, hi = sorted((v["grip"], v["i8"]))
        poly(dr, R, pts[lo:hi + 1], LIME + (255,), wd + 2, (0, 0))
    if name == "wide":
        dot(dr, R, v["target_pt"], LIME, 7 * s, (0, 0))


def world_arrow(dr, p, u, length, col, width, s, box):
    a, b = R.project(p), R.project(p + u * length)
    if a and b and box[0] <= a[0] <= box[2] and box[1] <= a[1] <= box[3]:
        arrow(dr, a, b, col, width, s)
        return b
    return None


def panel(t, name, x0, y0, w, hh, v, seg, mv, gi, s, see=False):
    """Render one view with its overlays; returns the RGBA panel."""
    img = render(cam_of(name), w, hh, see=see)
    pr = R._c
    layer = Image.new("RGBA", (w, hh), (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    R._c = pr
    string_layers(dr, v, "wide" if name == "racket" else name, s)
    box = (0, 0, w, hh)
    fl = seg[6] if seg else {}
    if mv and fl.get("move"):
        L = 0.045 if name == "wide" else 0.025
        for key, col in (("throat", ORANGE), ("head", ORANGE), ("hand", AMBER)):
            p, u, sp = mv[key]
            if sp > 2.0 and not (key == "head" and name != "wide"):
                world_arrow(dr, p + (u * 0.004 if key != "hand" else np.array([0, 0, 0.02])), u, L, col, max(3, int(5 * s)), s, box)
    if gi and name == "close":                            # fingers vs string at the grip
        p = S.pad()
        for u, col in ((gi["x"], (255, 255, 255)), (gi["s"], LIME)):
            a, b = R.project(p - u * 0.03), R.project(p + u * 0.03)
            if a and b:
                dashed(dr, [a, b], col + (255,), max(2, int(3 * s)), dash=int(10 * s))
    base = Image.fromarray(img).convert("RGBA")
    base.alpha_composite(layer)
    lab = ImageDraw.Draw(base)
    R._c = pr
    if name == "racket" and fl.get("setup"):
        for p, txt, o in ((v["jA"], "clamp A holds the string tip at M07", (60, 150)),
                          (v["jB"], "clamp B: open, waiting under M08", (-420, 170)),
                          (h["M08-head"]["entry"], "M08-head", (-300, -60)), (h["M08-throat"]["entry"], "M08-throat", (-80, -150))):
            q = R.project(p)
            if q:
                label(lab, q, txt, o, box, s)
        q = R.project(v["target_pt"])
        if q:
            label(lab, q, "green dot: must reach M08-head", (60, -60), box, s)
    if name == "close" and v["grip"] is not None and not gi:
        q = R.project(S.pad())
        if q:
            label(lab, q, "fingers grip the string", (-360, -110), box, s)
    if name in ("side", "top") and seg is None:
        pass
    if name == "side":
        q = R.project(h["M08-throat"]["entry"])
        if q:
            label(lab, q, "throat holes", (-60, 70), box, s)
    return base


def view_tag(dr, x, y, txt, s):
    tag(dr, x, y, txt, s)


def header(dr, w, s, t, speed, fl):
    dr.text((28 * s, 14 * s), "Step L test: two pulls through M08 (passed)", font=font(38 * s, True), fill=INK)
    dr.text((28 * s, 58 * s), "Franka Panda · Wilson Blade 98 · Tecnifibre TF7000 · recorded MuJoCo frames only",
            font=font(22 * s), fill=DIM)
    if fl.get("slow"):
        dr.rounded_rectangle((900 * s, 20 * s, 1140 * s, 66 * s), int(8 * s), fill=AMBER + (240,))
        dr.text((1020 * s, 43 * s), "SLOW MOTION", font=font(26 * s, True), fill=(20, 20, 20), anchor="mm")
    if fl.get("n"):
        dr.rounded_rectangle((1160 * s, 20 * s, 1340 * s, 66 * s), int(8 * s), fill=ACCENT + (240,))
        dr.text((1250 * s, 43 * s), f"PULL {fl['n']} of 2", font=font(26 * s, True), fill=(255, 255, 255), anchor="mm")
    spd = "hold (recorded frame)" if speed == 0 else (f"playback {speed:.1f}x" if speed >= 1 else f"slow motion {speed:.2f}x")
    bx = w - 28 * s - 470 * s
    dr.rounded_rectangle((bx, 12 * s, w - 28 * s, 84 * s), int(10 * s), fill=PANEL)
    dr.ellipse((bx + 16 * s, 24 * s, bx + 32 * s, 40 * s), fill=GREEN)
    dr.text((bx + 42 * s, 16 * s), "RECORDED MuJoCo SIMULATION", font=font(23 * s, True), fill=INK)
    dr.text((bx + 16 * s, 50 * s), f"{spd}   ·   t = {t:.2f} s", font=font(21 * s), fill=DIM)


def feed_bar(dr, x0, y0, x1, v, s):
    fed = max(0.0, (v["a8"] - A0_M08H) * 1000)
    dr.text((x0, y0), "String fed through M08", font=font(20 * s), fill=DIM)
    dr.text((x1, y0), f"{fed:.0f} of {NEED:.0f} mm", font=font(22 * s, True), fill=INK, anchor="ra")
    yb = y0 + 34 * s
    dr.rounded_rectangle((x0, yb, x1, yb + 22 * s), int(8 * s), fill=(40, 48, 66))
    xf = x0 + (x1 - x0) * min(1.0, fed / NEED)
    if xf > x0 + 4:
        dr.rounded_rectangle((x0, yb, xf, yb + 22 * s), int(8 * s), fill=CYAN)
    for mm in (150, 300):
        xx = x0 + (x1 - x0) * mm / NEED
        dr.line((xx, yb - 4 * s, xx, yb + 26 * s), fill=DIM, width=max(1, int(2 * s)))
    return fed


def frame(t, speed, seg, s=1.0):
    t0, t1, secs, main, top, cap, fl = seg
    v = V.vals()
    mv = motion(t) if fl.get("move") else None
    gi = grip_info(v) if fl.get("wrist") else None
    w, hh = int(W * s), int(H * s)
    im = Image.new("RGBA", (w, hh), (10, 14, 24, 255))
    mw, mh, sw, sh, y0 = int(MW * s), int(MH * s), int(SW * s), int(SH * s), int(Y0 * s)
    im.alpha_composite(panel(t, main, 0, y0, mw, mh, v, seg, mv, gi, s), (0, y0))
    im.alpha_composite(panel(t, top, mw, y0, sw, sh, v, seg, mv, gi, s * 0.6), (mw, y0))
    im.alpha_composite(panel(t, "side", mw, y0 + sh, sw, sh, v, seg, None, None, s * 0.6, see=True), (mw, y0 + sh))
    dr = ImageDraw.Draw(im)
    names = {"racket": "THE RACKET AND BOTH TF7000 CLAMPS", "wide": "WIDE VIEW: whole robot and racket", "close": "CLOSE-UP: gripper and string at M08",
             "side": "SIDE VIEW: the loop (cyan) · robot see-through"}
    view_tag(dr, 0, y0, names[main], s)
    view_tag(dr, mw, y0, names[top], s * 0.8)
    view_tag(dr, mw, y0 + sh, names["side"], s * 0.8)
    header(dr, w, s, t, speed, fl)
    # caption
    yb = y0 + mh + 12 * s
    dr.rounded_rectangle((20 * s, yb, mw - 10 * s, hh - 14 * s), int(10 * s), fill=PANEL)
    dr.rectangle((20 * s, yb, 26 * s, hh - 14 * s), fill=ACCENT)
    for i, c in enumerate(cap):
        dr.text((44 * s, yb + 22 * s + 52 * s * i), c, font=font(27 * s), fill=INK)
    dr.text((44 * s, hh - 50 * s), "cyan = loop · yellow = end A's side · green = string held by the fingers · "
            "orange arrows = real string motion", font=font(18 * s), fill=DIM)
    # numbers
    x0, x1 = mw + 10 * s, w - 20 * s
    dr.rounded_rectangle((x0, yb, x1, hh - 14 * s), int(10 * s), fill=PANEL)
    feed_bar(dr, x0 + 18 * s, yb + 14 * s, x1 - 18 * s, v, s)
    rows = [("loop length", f"{v['loop']:.0f} mm"), ("still to feed", f"{max(0.0, TARGET_FROM_A - v['a8']) * 1000:.0f} mm")]
    if gi:
        rows =[("fingers vs string", f"{gi['ang']:.1f} deg"), ("wrist turned", f"{wrist_turn():.1f} deg")]
    for i, (a, b) in enumerate(rows):
        cx = x0 + 18 * s + i * 300 * s
        dr.text((cx, yb + 92 * s), a, font=font(19 * s), fill=DIM)
        dr.text((cx, yb + 118 * s), b, font=font(26 * s, True), fill=INK)
    return np.array(im.convert("RGB"))


R.at(T_GRASP2)
X_GRASP2 = d.site_xmat[S.arm.site].reshape(3, 3)[:, 0].copy()     # finger line when the stroke-2 grip closed


def wrist_turn():
    x = d.site_xmat[S.arm.site].reshape(3, 3)[:, 0]
    return math.degrees(math.acos(float(np.clip(x @ X_GRASP2, -1, 1))))


def final_frame(s=1.0):
    """Before / after: the same side view at the start (t 272.0) and the end (t 337.7), measured values."""
    w, hh, y0 = int(W * s), int(H * s), int(Y0 * s)
    im = Image.new("RGBA", (w, hh), (10, 14, 24, 255))
    pw, ph = int(940 * s), int(590 * s)
    vals = []
    for j, t in enumerate((272.0, R.t[-1])):
        R.at(t)
        v = V.vals()
        vals.append(v)
        x = int((20 + j * 960) * s)
        half = ph // 2
        im.alpha_composite(panel(t, "top", 0, 0, pw, half, v, None, None, None, s, see=True), (x, y0))
        im.alpha_composite(panel(t, "side", 0, 0, pw, ph - half, v, None, None, None, s, see=True), (x, y0 + half))
    dr = ImageDraw.Draw(im)
    for j, (txt, v) in enumerate((("BEFORE (start of the test)", vals[0]), ("AFTER two pulls", vals[1]))):
        x = int((20 + j * 960) * s)
        tag(dr, x, y0, f"{txt} · top view", s)
        tag(dr, x, y0 + ph // 2, "side view", s)
        dr.rounded_rectangle((x, y0 + ph + 10 * s, x + pw, y0 + ph + 70 * s), int(8 * s), fill=PANEL)
        dr.text((x + 20 * s, y0 + ph + 22 * s), f"loop {v['loop']:.0f} mm   ·   fed through M08 {max(0.0, (v['a8'] - A0_M08H) * 1000):.0f} mm",
                font=font(27 * s, True), fill=CYAN if j else INK)
    dr.text((28 * s, 14 * s), "Result after two pulls", font=font(38 * s, True), fill=INK)
    dr.text((28 * s, 58 * s), "Same camera, first and last recorded frame of the test", font=font(22 * s), fill=DIM)
    dr.rounded_rectangle((w - 28 * s - 300 * s, 20 * s, w - 28 * s, 70 * s), int(8 * s), fill=GREEN + (240,))
    dr.text((w - 28 * s - 150 * s, 45 * s), "TEST PASSED", font=font(28 * s, True), fill=(10, 20, 10), anchor="mm")
    yb = y0 + ph + 86 * s
    dr.rounded_rectangle((20 * s, yb, w - 20 * s, hh - 14 * s), int(10 * s), fill=PANEL)
    fed = (vals[1]["a8"] - A0_M08H) * 1000
    left = (TARGET_FROM_A - vals[1]["a8"]) * 1000
    dr.text((44 * s, yb + 16 * s), f"{fed:.0f} mm of string fed through M08", font=font(40 * s, True), fill=CYAN)
    dr.text((44 * s, yb + 72 * s), f"{left:.0f} mm still to feed before clamp B can close on M08 (about 5 more pulls)",
            font=font(30 * s), fill=INK)
    dr.text((44 * s, yb + 118 * s), "Max pull force 0.36 N (limit 4 N) · grip slip 0.19 / 0.00 mm (limit 1 mm) · "
            "tip in clamp A moved 0.02 mm · no robot collisions", font=font(21 * s), fill=DIM)
    feed_bar(dr, w * 0.62, yb + 22 * s, w - 50 * s, vals[1], s)
    return np.array(im.convert("RGB"))


def main():
    out = HERE / "step_L_two_strokes.mp4"
    wr = imageio.get_writer(out, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=None,
                            output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart"], macro_block_size=1)
    n = 0
    for seg in SEG:
        t0, t1, secs = seg[:3]
        nfr = int(round(secs * FPS))
        for j in range(nfr):
            t = R.at(t0 + (t1 - t0) * j / max(1, nfr - 1))
            wr.append_data(frame(t, (t1 - t0) / secs, seg))
            n += 1
        print(f"  segment {t0}-{t1} done ({n / FPS:.1f} s)", flush=True)
    img = final_frame()
    for _ in range(int(FINAL_SECS * FPS)):
        wr.append_data(img)
        n += 1
    wr.close()
    print(f"video: {n / FPS:.1f} s -> {out}", flush=True)
    shots = [("screenshot_1_setup_clamps_and_routing.png", 272.0, SEG[0]),
             ("screenshot_2_regrasp_closeup_slow_motion.png", 312.4, SEG[6]),
             ("screenshot_3_pull2_wrist_follows_string.png", 318.0, SEG[7])]
    for name, t, seg in shots:
        tt = R.at(t)
        Image.fromarray(frame(tt, 0 if seg[0] == seg[1] else (seg[1] - seg[0]) / seg[2], seg, s=4 / 3)).save(HERE / name)
    Image.fromarray(final_frame(s=4 / 3)).save(HERE / "screenshot_4_before_after_loop_309mm_fed.png")
    print("screenshots done", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "preview":
        for i, seg in enumerate(SEG):
            tt = R.at((seg[0] + seg[1]) / 2 if seg[0] != seg[1] else seg[0])
            Image.fromarray(frame(tt, 1.0, seg, s=0.5)).save(HERE / f"_preview_{i:02d}.png")
        Image.fromarray(final_frame(s=0.5)).save(HERE / "_preview_final.png")
        print("previews written")
    else:
        main()
