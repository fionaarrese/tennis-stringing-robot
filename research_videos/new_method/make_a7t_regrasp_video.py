r"""
make_a7t_regrasp_video.py - the current A7T failure (try 4, 2026-11-05): after the first stroke and the release, the
regrasp closes on nothing. Rendered only from the recorded MuJoCo states; nothing is re-simulated.

    .venv\Scripts\python.exe research_videos\new_method\make_a7t_regrasp_video.py [--stills]

Source (read only): six_mains/results/six_recording_tail_fix2_A7T.npz, six_log_tail_fix2_A7T.json and the console
run_console_tail_fix2_A7T.txt (robot-string touch events). Outputs here: video_A7T_regrasp_miss.mp4,
screenshot_A7T_regrasp_miss.png (2560 x 1440), figure_A7T_regrasp_sequence.png (four moments, for the paper).

Measured on every recorded frame: string pulled through M08, end A's tail out of M08-throat, distance from the
fingers' target point to the nearest string, sideways position of the tail end, finger joint opening, and whether the
robot touches the string. Rendering aids (not physics): see-through arm (top view) and fingertips (close-up), the
string darkened, end A's tail painted yellow, and in the top view a thicker yellow line traced along the recorded tail.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("SLIM_PADS", "vgroove")
os.environ.setdefault("FINE_PIECES", "11")
os.environ.setdefault("DT_MS", "0.5")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import make_tail_method_videos as V  # noqa: E402  (Scene: model + recording; tail_method's string)

FPS = 30
W, H = 1920, 1080
PW, PH = 960, 720                 # each pane
TOP_Y = 100                       # panes start below the header
INK, DIM = (240, 243, 247), (170, 180, 195)
PANEL = (14, 20, 32, 215)
ACCENT, AMBER, RED, GREEN = (64, 156, 255), (255, 176, 0), (214, 40, 57), (46, 182, 115)
YELLOW = (255, 217, 0)


def font(size, bold=False):
    try:
        return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", int(size))
    except OSError:
        return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", int(size))


class Rec:
    def __init__(self):
        self.sc = sc = V.Scene("six_recording_tail_fix2_A7T.npz", "six_log_tail_fix2_A7T.json")
        sc.rnd.close()                                   # one renderer per size, created below
        self.S, self.m, self.d, self.R = sc.S, sc.m, sc.d, sc.R
        m = self.m
        m.vis.global_.offwidth, m.vis.global_.offheight = 2560, 1440
        body = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        names = [m.geom(g).name for g in range(m.ngeom)]
        self.is_s = np.array([n.startswith("string_g") for n in names])
        self.arm = np.array([b.startswith("link") or b == "hand" for b in body])
        self.fing = np.array([b in ("left_finger", "right_finger") for b in body])
        self.robot = self.arm | self.fing
        n = int(self.is_s.sum())
        for k in range(n - 80, n):                       # end A's tail beyond M08-throat (~320 mm), painted
            m.geom_rgba[m.geom(f"string_g{k}").id] = (1.0, 0.85, 0.0, 1.0)
        self.rgba0 = m.geom_rgba.copy()
        self.hole = self.R.h["M08-throat"]
        self.rnd = {}
        s = self.sc.sp["A7T"]
        self.t0, self.t1 = s["t_start"], s["t_end"]
        self.at(self.t0)
        self.a0 = self.R.at_hole_from_A("M08-head")
        self.at(self.t1)
        self.target = self.S.pad().copy()                # where the fingers closed (the planned grasp point)
        txt = (ROOT / "six_mains" / "run_console_tail_fix2_A7T.txt").read_text()
        summ = json.loads(txt[txt.index("\n{\n"):txt.rindex("\n}") + 2])
        self.touch_t = np.array([e["t"] for e in summ["robot_touches_of_the_string_away_from_its_grip"]])

    def at(self, t):
        return self.sc.at(t)

    def render(self, c, w, h, see):
        if (w, h) not in self.rnd:
            self.rnd[(w, h)] = mujoco.Renderer(self.m, h, w)
        r = self.rnd[(w, h)]
        if see == "arm":
            self.m.geom_rgba[self.arm, 3] = 0.25
        elif see == "fingers":
            self.m.geom_rgba[self.fing, 3] = 0.3
        r.update_scene(self.d, camera=V.cam(*c))
        img = r.render()
        self.m.geom_rgba[:] = self.rgba0
        g = r.scene.camera
        self._cam = (np.array(g[0].pos) + np.array(g[1].pos)) / 2, np.array(g[0].forward), np.array(g[0].up), \
            g[0].frustum_near, g[0].frustum_bottom, g[0].frustum_top, (w, h)
        return img

    def project(self, p):
        pos, fwd, up, near, bot, top, (w, h) = self._cam
        rel = np.asarray(p, float) - pos
        z = rel @ fwd
        if z <= 1e-6:
            return None
        right = np.cross(fwd, up)
        x, y = (rel @ right) * near / z, (rel @ up) * near / z
        hw = 0.5 * (w / h) * (top - bot)
        return (w * (x / hw + 1) / 2, h * (1 - (y - (top + bot) / 2) / ((top - bot) / 2)) / 2)

    # ---- measurements on the current frame ----------------------------------------------------------------------
    def tail_points(self):
        S, e = self.S, self.hole["entry"]
        pts = S.string_points()[::-1]                    # from end A's tip
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        return pts[arc <= S.arc_from_tip(e)[0] + 0.004]

    def vals(self, t):
        S, m, d = self.S, self.m, self.d
        q = sum(float(d.qpos[m.jnt_qposadr[m.joint(n).id]]) for n in ("finger_joint1", "finger_joint2")) * 1000
        rob = [c for c in d.contact[:d.ncon] if (self.is_s[c.geom1] and self.robot[c.geom2]) or
               (self.is_s[c.geom2] and self.robot[c.geom1])]
        holding = q < 1.6 and any(self.fing[c.geom1] or self.fing[c.geom2] for c in rob)
        touch = "holding the string" if holding else ("touching the loose tail" if rob else "none")
        return {"pulled": (self.R.at_hole_from_A("M08-head") - self.a0) * 1000,
                "tail": S.arc_from_tip(self.hole["entry"])[0] * 1000,
                "off": S.arc_from_tip(self.target)[1] * 1000,
                "tip_x": S.tip()[0] * 1000, "q": q, "touch": touch}


TOP = (np.array([0.0, 0.25, 1.04]), 0.66, 90, -70)
CLOSE = None                                              # set from the hole in main()


def arrow(dr, a, b, col, w):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    L = np.linalg.norm(d)
    if L < 1:
        return
    u = d / L
    tip = b - u * 12
    dr.line([tuple(a), tuple(tip)], fill=col, width=w)
    nn = np.array([-u[1], u[0]])
    dr.polygon([tuple(tip), tuple(tip - u * 20 + nn * 9), tuple(tip - u * 20 - nn * 9)], fill=col)
    dr.ellipse((b[0] - 11, b[1] - 11, b[0] + 11, b[1] + 11), outline=col, width=3)


def label(dr, target, text, off, box, s):
    """Amber label + arrow to target (pixel coords); the label is kept inside box (x0, y0, x1, y1)."""
    if target is None:
        return
    f = font(24 * s, bold=True)
    tw = dr.textbbox((0, 0), text, font=f)[2]
    pad = 9 * s
    x = min(max(target[0] + off[0] * s, box[0] + 10 * s), box[2] - tw - 2 * pad - 10 * s)
    y = min(max(target[1] + off[1] * s, box[1] + 50 * s), box[3] - 50 * s)
    bx = (x, y, x + tw + 2 * pad, y + 24 * s + 2 * pad + 4)
    dr.rounded_rectangle(bx, int(7 * s), fill=(20, 16, 4, 220), outline=AMBER, width=max(2, int(2 * s)))
    dr.text((x + pad, y + pad - 2), text, font=f, fill=AMBER)
    cx = min(max(target[0], bx[0]), bx[2])
    cy = bx[1] if target[1] < bx[1] else (bx[3] if target[1] > bx[3] else (bx[1] + bx[3]) / 2)
    arrow(dr, (cx, cy), target, AMBER, max(3, int(3 * s)))


# ---- the storyboard -----------------------------------------------------------------------------------------------
# (t0, t1, video seconds, caption lines, failure?, top-pane labels, close-pane labels)
SEGMENTS = [
    (88.5, 105.8, 4.5, ["Stroke 1: the Panda pulls end A's tail out of M08-throat at 45°:",
                        "278 mm of string comes through M08 with 0.2–0.3 N and no slip."], False,
     [("hand", "gripper", (-260, -90))], [("hole", "hole M08-throat", (-330, 120))]),
    (105.8, 118.6, 3.5, ["Still holding the string, the hand carries the tail over the throat arm",
                         "and lowers it beside the racket."], False,
     [("hand", "gripper", (60, 60)), ("tip", "end A's tail", (60, -110))], [("hole", "hole M08-throat", (-330, 120))]),
    (118.6, 122.6, 3.5, ["The fingers open and the hand lifts 30 mm. The tail end does not fall:",
                         "it leans on the open hand (robot–string contacts in the run log)."], False,
     [("tip", "tail end resting on the hand", (40, -120))], [("str", "string leaving the hole", (-360, 110))]),
    (122.6, 124.4, 3.5, ["The hand moves back to the hole for the next grasp",
                         "and brushes the tail on the way (28 logged contacts)."], False,
     [("tip", "tail end", (40, -110)), ("hand", "hand returning", (-330, -100))], [("target", "planned grasp point", (-380, -130))]),
    (124.4, 126.3, 4.5, ["No longer supported, the stiff tail springs up and swings across the racket",
                         "(tail end x: +257 → −255 mm). It pulls the string at the hole 6.5 mm sideways."], False,
     [("tip", "tail end swinging", (40, -120))], [("target", "planned grasp point", (-380, -130)),
                                                    ("str", "string now", (60, 130))]),
    (126.3, 128.13, 4.5, ["The fingers come down at the planned point and close (t = 127.7 s).",
                          "The string is 6.5 mm to the side: they close on nothing."], True,
     [], [("target", "fingers close here", (-380, -130)), ("str", "string 6.5 mm away", (60, 130))]),
    (128.13, 128.13, 1.5, ["Run stopped: \"the fingers did not grip the string\" (0 N on both fingers).",
                           "Not a collision-limit failure: max string–frame overlap 0.24 mm."], True,
     [], [("target", "closed fingers", (-380, -130)), ("str", "string 6.5 mm away", (60, 130))]),
]


def compose(rec, t, speed, seg, s=1.0, top_img=None, close_img=None, top_anchor=None, close_anchor=None,
            tail_px=None):
    """One output frame. s = scale (1 -> 1920 x 1080)."""
    w, h = int(W * s), int(H * s)
    pw, ph = int(PW * s), int(PH * s)
    y0 = int(TOP_Y * s)
    base = Image.new("RGB", (w, h), (10, 14, 24))
    base.paste(Image.fromarray(top_img), (0, y0))
    base.paste(Image.fromarray(close_img), (pw, y0))
    im = base.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    _, _, _, cap, fail, tl, cl = seg
    if tail_px is not None and len(tail_px) > 1:                       # recorded tail, drawn thicker (top view)
        dr.line([(x, y + y0) for x, y in tail_px], fill=YELLOW + (150,), width=max(4, int(5 * s)), joint="curve")
    v = rec.vals(t)
    for key, text, off in tl:
        p = top_anchor.get(key)
        if p is not None:
            label(dr, (p[0], p[1] + y0), text, off, (0, y0, pw, y0 + ph), s)
    for key, text, off in cl:
        p = close_anchor.get(key)
        if p is not None:
            label(dr, (p[0] + pw, p[1] + y0), text, off, (pw, y0, 2 * pw, y0 + ph), s)
    # pane tags
    ft = font(21 * s, bold=True)
    for x, tag in ((0, "TOP VIEW  ·  robot arm drawn see-through"), (pw, "CLOSE-UP AT M08-THROAT  ·  fingertips see-through")):
        tw = dr.textbbox((0, 0), tag, font=ft)[2]
        dr.rounded_rectangle((x + 14 * s, y0 + 12 * s, x + 34 * s + tw, y0 + 46 * s), int(6 * s), fill=PANEL)
        dr.text((x + 24 * s, y0 + 14 * s), tag, font=ft, fill=INK)
    dr.line((pw, y0, pw, y0 + ph), fill=(10, 14, 24), width=max(3, int(4 * s)))
    # header
    dr.text((28 * s, 14 * s), "New method, step A7T (try 4): the regrasp misses the string", font=font(38 * s, True), fill=INK)
    dr.text((28 * s, 60 * s), "Franka Panda · Wilson Blade 98 v3 · Tecnifibre TF7000 · recorded run of 2026-11-05",
            font=font(23 * s), fill=DIM)
    if fail:
        fF = font(28 * s, True)
        fx = 1180 * s
        dr.rounded_rectangle((fx, 18 * s, fx + 180 * s, 68 * s), int(8 * s), fill=RED + (240,))
        dr.text((fx + 90 * s, 43 * s), "FAILURE", font=fF, fill=(255, 255, 255), anchor="mm")
    spd = "hold (last recorded frame)" if speed == 0 else (f"playback {speed:.1f}×" if speed >= 1 else
                                                           f"slow motion {speed:.2f}×")
    bx = w - 28 * s - 470 * s
    dr.rounded_rectangle((bx, 12 * s, w - 28 * s, 88 * s), int(10 * s), fill=PANEL)
    dr.ellipse((bx + 16 * s, 26 * s, bx + 32 * s, 42 * s), fill=GREEN)
    dr.text((bx + 42 * s, 18 * s), "RECORDED MuJoCo SIMULATION", font=font(23 * s, True), fill=INK)
    dr.text((bx + 16 * s, 52 * s), f"{spd}   ·   t = {t:.2f} s", font=font(21 * s), fill=DIM)
    # caption
    yb = y0 + ph + 14 * s
    cw = 1250 * s
    dr.rounded_rectangle((24 * s, yb, 24 * s + cw, yb + 130 * s), int(10 * s), fill=PANEL)
    dr.rectangle((24 * s, yb, 30 * s, yb + 130 * s), fill=RED if fail else ACCENT)
    for i, c in enumerate(cap):
        dr.text((48 * s, yb + 16 * s + 50 * s * i), c, font=font(30 * s), fill=INK)
    # measurements
    mx = 24 * s + cw + 18 * s
    dr.rounded_rectangle((mx, yb, w - 24 * s, yb + 196 * s), int(10 * s), fill=PANEL)
    rows = [("pulled through M08", f"{v['pulled']:.0f} mm"), ("tail out of the hole", f"{v['tail']:.0f} mm"),
            ("string to grasp point", f"{v['off']:.1f} mm" if t > 122.6 else "– (hand away)"), ("tail end sideways (x)", f"{v['tip_x']:+.0f} mm"),
            ("finger joint opening", f"{v['q']:.1f} mm"), ("robot–string contact", v["touch"])]
    fl, fv = font(19 * s), font(23 * s, True)
    for i, (a, b) in enumerate(rows):
        cx = mx + 16 * s + (i % 2) * 300 * s
        cy = yb + 10 * s + (i // 2) * 62 * s
        dr.text((cx, cy), a, font=fl, fill=DIM)
        dr.text((cx, cy + 22 * s), b, font=fv, fill=INK)
    # legend
    leg = "amber = annotation  ·  yellow = end A's tail (painted; traced thicker in the top view)  ·  values measured on recorded frames"
    dr.text((24 * s, h - 34 * s), leg, font=font(18 * s), fill=DIM)
    if 0 < speed < 0.5:
        dr.text((w - 24 * s, h - 34 * s), "recording has 30 frames/s: slow motion repeats frames", font=font(18 * s),
                fill=DIM, anchor="ra")
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def frame(rec, t, speed, seg, s=1.0):
    pw, ph = int(PW * s), int(PH * s)
    top = rec.render(TOP, pw, ph, "arm")
    S = rec.S
    tail = rec.tail_points()
    tail_px = [p for p in (rec.project(x) for x in tail) if p is not None]
    ta = {"hand": rec.project(S.pad()), "tip": rec.project(S.tip())}
    close = rec.render(CLOSE, pw, ph, "fingers")
    near = S.point_at_distance_from_tip(S.arc_from_tip(rec.target)[0])
    a8 = S.point_at_distance_from_tip(S.arc_from_tip(rec.hole["entry"])[0] - 0.012)
    ca = {"hole": rec.project(rec.hole["entry"]), "target": rec.project(rec.target),
          "str": rec.project(near if rec.vals(t)["off"] > 2 else a8)}
    return compose(rec, t, speed, seg, s, top, close, ta, ca, tail_px)


def main():
    global CLOSE
    rec = Rec()
    CLOSE = (rec.hole["entry"] + [0.0, 0.008, 0.004], 0.09, 300, -40)
    if "--stills" in sys.argv:
        for i, seg in enumerate(SEGMENTS):
            t = rec.at((seg[0] + seg[1]) / 2)
            Image.fromarray(frame(rec, t, (seg[1] - seg[0]) / seg[2], seg)).resize((960, 540)).save(HERE / f"_still_regrasp_{i}.png")
        return
    out = HERE / "video_A7T_regrasp_miss.mp4"
    w = imageio.get_writer(out, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=None,
                           output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart"], macro_block_size=1)
    n = 0
    for seg in SEGMENTS:
        t0, t1, secs = seg[:3]
        k = int(round(secs * FPS))
        speed = (t1 - t0) / secs
        for j in range(k):
            t = rec.at(t0 + (t1 - t0) * j / max(1, k - 1))
            w.append_data(frame(rec, t, speed, seg))
            n += 1
    w.close()
    print(f"{out.name}: {n / FPS:.1f} s", flush=True)
    # high-resolution screenshot: the moment the fingers have closed
    t = rec.at(127.85)
    Image.fromarray(frame(rec, t, (SEGMENTS[5][1] - SEGMENTS[5][0]) / SEGMENTS[5][2], SEGMENTS[5], s=4 / 3)).save(
        HERE / "screenshot_A7T_regrasp_miss.png")
    sequence_figure(rec)


def sequence_figure(rec):
    """Four recorded moments, top view above close-up, for the paper (no playback text)."""
    moments = [(118.3, "a) laid aside, still held", "hand below the racket, beside the throat"),
               (121.0, "b) released: tail rests on the hand", "fingers open; tail end leaning on the hand"),
               (125.5, "c) hand gone: tail swings across", "string at the hole pulled sideways"),
               (127.85, "d) fingers close on nothing", "string 6.5 mm from the closed fingers")]
    tw, th = 820, 615
    head, lab = 120, 120
    fig = Image.new("RGB", (4 * tw + 5 * 20, head + 2 * th + lab + 3 * 20), (10, 14, 24))
    dr = ImageDraw.Draw(fig)
    dr.text((20, 18), "A7T regrasp failure, step by step (recorded MuJoCo states)", font=font(50, True), fill=INK)
    dr.text((20, 80), "Top: top view (robot arm see-through, end A's tail traced in yellow). Bottom: close-up at M08-throat "
            "(fingertips see-through). Amber marks are annotations.", font=font(26), fill=DIM)
    for i, (t, a, b) in enumerate(moments):
        rec.at(t)
        top = rec.render(TOP, tw, th, "arm")
        tail_px = [p for p in (rec.project(x) for x in rec.tail_points()) if p is not None]
        im = Image.fromarray(top).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d2 = ImageDraw.Draw(ov)
        d2.line(tail_px, fill=YELLOW + (150,), width=5, joint="curve")
        top = Image.alpha_composite(im, ov).convert("RGB")
        close = rec.render(CLOSE, tw, th, "fingers")
        im = Image.fromarray(close).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d2 = ImageDraw.Draw(ov)
        if t > 124:
            p = rec.project(rec.target)
            d2.ellipse((p[0] - 14, p[1] - 14, p[0] + 14, p[1] + 14), outline=AMBER, width=4)
        close = Image.alpha_composite(im, ov).convert("RGB")
        x = 20 + i * (tw + 20)
        fig.paste(top, (x, head))
        fig.paste(close, (x, head + th + 20))
        dr.text((x, head + 2 * th + 34), a, font=font(32, True), fill=INK)
        v = rec.vals(t)
        dr.text((x, head + 2 * th + 78), f"{b}  (t = {t:.1f} s; string to grasp point {v['off']:.1f} mm)", font=font(21),
                fill=DIM)
    fig.save(HERE / "figure_A7T_regrasp_sequence.png")
    print("figure:", fig.size, flush=True)


if __name__ == "__main__":
    main()
