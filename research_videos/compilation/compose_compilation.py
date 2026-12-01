r"""
compose_compilation.py - stage 2: builds robot_stringing_challenges.mp4 and the contact sheet from the raw clips of
render_clips.py (recorded MuJoCo states). This script only adds text, arrows and cards; it never changes the footage.

    .venv\Scripts\python.exe research_videos\compilation\compose_compilation.py

Visual language (kept the same in every section):
  - green badge "RECORDED MuJoCo SIMULATION": the picture is a recorded physics state (with its playback speed)
  - amber arrows/labels: explanatory annotations added afterwards (legend in the corner)
  - red "FAILURE" tag: the failure moment; measurement panel: values measured on the recorded frame, or "(log)" for
    values from the run log (forces are not stored in the recordings)
"""
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
CLIPS = HERE / "_clips"
OUT_VIDEO = HERE / "robot_stringing_challenges.mp4"
FPS = 30
W, H = 1920, 1080
FADE = 8                      # frames of fade to/from black between sections

INK = (240, 243, 247)
DIM = (170, 180, 195)
PANEL = (14, 20, 32, 205)
ACCENT = (64, 156, 255)       # section numbers, rules
AMBER = (255, 176, 0)         # annotations
RED = (214, 40, 57)           # failure
GREEN = (46, 182, 115)        # recorded badge


def font(size, bold=False, light=False):
    name = "segoeuib.ttf" if bold else ("segoeuil.ttf" if light else "segoeui.ttf")
    try:
        return ImageFont.truetype(name, int(size))
    except OSError:
        return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", int(size))


# ---- the sections ------------------------------------------------------------------------------------------------
def kN(v):
    return "–" if v is None else (f"{v / 1000:.1f} kN" if v >= 1000 else f"{v:.0f} N")


def mm(v, nd=2):
    return "–" if v is None else f"{v:.{nd}f} mm"


SECTIONS = [
    dict(clip="overview", num=None, title="Set-up",
         sub="Franka Panda · Wilson Blade 98 v3 (16×19) · Tecnifibre TF7000 · MuJoCo 3.15",
         shots=[dict(cap=["A Franka Panda strings a Wilson Blade 98 v3 held in a simulated Tecnifibre TF7000.",
                          "Shown: the robot threading main string M08."],
                     ann=[("panda", "Franka Panda (7-DoF)", (-330, -60)), ("gripper", "Slim gripper, V-groove fingertips", (250, -90)),
                          ("racket", "Wilson Blade 98 v3, 16×19", (-430, 90)), ("tf7000", "Tecnifibre TF7000 + 2 clamps", (240, 120))])],
         rows=lambda v: [("String", "3.3 m, Ø 1.25 mm"), ("String model", "rigid pieces + bending springs"),
                         ("Time step", "0.5 ms (validated)")]),
    dict(clip="s1_fingertip", num=1, title="Gripper contact model",
         sub="Original fingertip pad blocks were only 0.4 mm thick (less than the string radius)",
         shots=[dict(cap=["Step A11: the TF7000 clamp starts closing on the inserted string;",
                          "the gripper still holds it."], ann=[("hand", "gripper fingertips", (-360, -160))]),
                dict(cap=["The string is pushed through the thin pad block into the steel fingertip.",
                          "The contact force jumps from 45 N to 76 kN and the fingers close past zero."], fail=True,
                     ann=[("finger_contact", "string inside the fingertip", (-480, -190))]),
                dict(cap=["The fingers open and lift: the trapped string is dragged along",
                          "and pulled into the racket frame (3.9 mm overlap; limit 0.625 mm)."], fail=True,
                     ann=[("finger_contact", "string still trapped", (-470, -170))]),
                dict(cap=["Fix: solid fingertip blocks with a 90° V-groove (string pushed outward)."], fail=True,
                     ann=[("finger_contact", "string still trapped", (-470, -170))])],
         rows=lambda v: [("String inside fingertip", mm(v.get("string_in_finger_mm"))),
                         ("Finger–string force (log)", kN(v.get("logged_force_N"))),
                         ("Finger opening (log)", mm(v.get("finger_gap_mm"))),
                         ("String–frame overlap", mm(v.get("frame_overlap_mm")) + "  (limit 0.625)")]),
    dict(clip="s2_timestep", num=2, title="Numerical instability (1 ms time step)",
         sub="Contact time constant 2 ms = 2 × time step: the stiff clamp–string–finger chain has no margin",
         shots=[dict(cap=["Step A12: the fingers have closed on the string 5.5 mm from the clamp.",
                          "The arm is commanded to stand still."], ann=[("hand", "hand (commanded: hold still)", (-470, -170))]),
                dict(cap=["Within one recorded frame (33 ms) the hand jumps 4.6 mm,",
                          "and the finger–string force jumps from 29 N to 47–72 kN."], fail=True,
                     ann=[("hand_before", "commanded position", (-520, 120)), ("hand", "hand after the jump", (300, -170))]),
                dict(cap=["The string is driven into the right fingertip (fingertips drawn see-through)."], fail=True,
                     ann=[("finger_contact", "string forced into the fingertip", (-560, -170))]),
                dict(cap=["Fix: 0.5 ms time step + a force check on every physics step (stop above 300 N)."], fail=True,
                     ann=[("finger_contact", "string forced into the fingertip", (-560, -170))])],
         rows=lambda v: [("Hand moved from commanded pose", mm(v.get("hand_shift_mm"))),
                         ("Finger–string force (log)", kN(v.get("logged_force_N"))),
                         ("String inside fingertip", mm(v.get("string_in_finger_mm"))),
                         ("String–frame overlap", mm(v.get("frame_overlap_mm")) + "  (limit 0.625)")]),
    dict(clip="s3_drawback", num=3, title="Incorrect stringing strategy",
         sub="Old method: the spare string sat in the MIDDLE, so each new main was fed through the installed ones",
         shots=[dict(cap=["Step B13: the robot pulls end B across M10. The new string comes from the reserve,",
                          "dragging the installed M09 backward (yellow paint marks on M09 move)."],
                     ann=[("m09", "installed M09: drawn backward", (-520, -200)), ("m10", "M10 being threaded", (170, -210))]),
                dict(cap=["A human stringer pulls each free end through instead: the installed mains stay put."],
                     ann=[("m09", "installed M09: drawn backward", (-520, -200)), ("m10", "M10 being threaded", (170, -210))])],
         rows=lambda v: [("String pulled into M10", mm(v.get("into_m10_mm"), 0)),
                         ("M09 drawn back", mm(v.get("m09_back_mm"), 0)),
                         ("M09–M10 outside loop", f"{mm(v.get('loop_mm'), 0)}  (start {v.get('loop0_mm', 0):.0f})")]),
    dict(clip="s4_slip", num=4, title="String slipping from the gripper",
         sub="B13: the reserve stops feeding, pulling gets hard, and end B slides out of the fingertips",
         shots=[dict(cap=["The outside loop between M09 and M10 is used up and pulled tight around the frame."],
                     ann=[("loop", "M09–M10 loop pulled tight", (-520, -230))]),
                dict(cap=["Only a few millimetres of string are ahead of the fingers (fingertips see-through):",
                          "under the 14 N pull the string end slides out of the grip."], fail=True,
                     ann=[("tip", "string end sliding out", (230, -200))]),
                dict(cap=["Run stopped: 1.6 mm of string left ahead of the finger pads."], fail=True,
                     ann=[("tip", "string end sliding out", (230, -200))])],
         rows=lambda v: [("M09–M10 outside loop", f"{mm(v.get('loop_mm'), 1)}  (start {v.get('loop0_mm', 0):.0f})"),
                         ("String ahead of fingers", mm(v.get("ahead_mm"), 1)),
                         ("Peak pull force (log)", f"{v.get('peak_pull_N', 0):.1f} N")]),
    dict(clip="s5_tail", num=5, title="Loose string management",
         sub="New method (each end pulls its own 1.6 m tail): where does the free tail go?",
         shots=[dict(cap=["End A pulls its own free tail out of M08 — the string slides easily (0.16 N, no slip)."],
                     ann=[("hand", "gripper pulls the tail", (-470, -160))]),
                dict(cap=["Released, the stiff tail falls back onto the racket throat,",
                          "right in line with the next pulling stroke."], ann=[("tail", "loose tail on the throat", (-480, -170))]),
                dict(cap=["The next stroke pushes the loose tail: it buckles and jams into the throat",
                          "(2.11 mm overlap in the run log; limit 0.625 mm)."], fail=True,
                     ann=[("jam", "tail pressed into the frame", (-520, -200))]),
                dict(cap=["Fix under test: lay the tail outside the frame and lower it before releasing."], fail=True,
                     ann=[("jam", "tail pressed into the frame", (-520, -200))])],
         rows=lambda v: [("String pulled through M08", mm(v.get("pulled_mm"), 0)),
                         ("End A's tail out of the hole", mm(v.get("tail_mm"), 0)),
                         ("String–frame overlap now", mm(v.get("overlap_mm")) + "  (limit 0.625)")]),
]

LESSONS = [
    ("Fingertip collision shapes", "must be thicker than the string radius → solid blocks with a 90° V-groove"),
    ("Time step", "1 ms gave 10–115 kN contact spikes → 0.5 ms + force check on every physics step"),
    ("Stringing strategy", "never feed a main through installed strings → each end carries its own tail"),
    ("Grip margin", "keep pull forces low and enough string ahead of the fingers (B13: 14 N, 4.6 mm)"),
    ("Free tail", "lay it outside the frame before releasing (release test passed; regrasp in progress)"),
]


# ---- drawing helpers ----------------------------------------------------------------------------------------------
def rbox(dr, xy, fill, r=12):
    dr.rounded_rectangle(xy, r, fill=fill)


def text_w(dr, t, f):
    return dr.textbbox((0, 0), t, font=f)[2]


def arrow(dr, p_from, p_to, col=AMBER, width=4):
    p_from, p_to = np.array(p_from, float), np.array(p_to, float)
    d = p_to - p_from
    L = np.linalg.norm(d)
    if L < 1:
        return
    u = d / L
    tip = p_to - u * 14                                         # stop short of the target circle
    dr.line([tuple(p_from), tuple(tip)], fill=col, width=width)
    n = np.array([-u[1], u[0]])
    head = [tuple(tip), tuple(tip - u * 22 + n * 10), tuple(tip - u * 22 - n * 10)]
    dr.polygon(head, fill=col)
    dr.ellipse((p_to[0] - 12, p_to[1] - 12, p_to[0] + 12, p_to[1] + 12), outline=col, width=3)


def label_arrow(dr, target, text, off, s=1.0):
    if target is None:
        return
    f = font(26 * s, bold=True)
    x, y = target[0] + off[0] * s, target[1] + off[1] * s
    tw = text_w(dr, text, f)
    pad = 10 * s
    x = min(max(x, 20 * s), W * s - tw - 2 * pad - 520 * s)        # never over the measurement column
    y = min(max(y, 150 * s), H * s - 240 * s)
    box = (x, y, x + tw + 2 * pad, y + 26 * s + 2 * pad + 4)
    rbox(dr, box, (20, 16, 4, 215), r=int(8 * s))
    dr.rounded_rectangle(box, int(8 * s), outline=AMBER, width=max(2, int(2 * s)))
    dr.text((x + pad, y + pad - 2), text, font=f, fill=AMBER)
    cx = box[0] if target[0] < box[0] else (box[2] if target[0] > box[2] else (box[0] + box[2]) / 2)
    cy = box[1] if target[1] < box[1] else (box[3] if target[1] > box[3] else (box[1] + box[3]) / 2)
    arrow(dr, (cx, cy), target, width=max(3, int(4 * s)))


def overlay(img, sec, shot, rec, total_info=None, s=1.0):
    """All text and annotation for one frame. s: scale (1 = 1920 x 1080)."""
    im = Image.fromarray(img).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    w = im.size[0]
    # top-left: section chip
    fT, fS = font(40 * s, bold=True), font(25 * s)
    x0, y0 = 28 * s, 26 * s
    num = sec["num"]
    title = sec["title"] if num is None else sec["title"]
    tw = max(text_w(dr, title, fT) + (78 * s if num else 0), text_w(dr, sec["sub"], fS)) + 40 * s
    rbox(dr, (x0, y0, x0 + tw, y0 + 112 * s), PANEL)
    tx = x0 + 20 * s
    if num:
        rbox(dr, (tx, y0 + 16 * s, tx + 58 * s, y0 + 66 * s), ACCENT, r=int(8 * s))
        dr.text((tx + 29 * s, y0 + 41 * s), str(num), font=fT, fill=(255, 255, 255), anchor="mm")
        tx += 78 * s
    dr.text((tx, y0 + 14 * s), title, font=fT, fill=INK)
    dr.text((x0 + 20 * s, y0 + 72 * s), sec["sub"], font=fS, fill=DIM)
    if shot.get("fail"):
        fF = font(30 * s, bold=True)
        fx = x0 + tw + 14 * s
        rbox(dr, (fx, y0, fx + text_w(dr, "FAILURE", fF) + 36 * s, y0 + 56 * s), RED + (235,))
        dr.text((fx + 18 * s, y0 + 9 * s), "FAILURE", font=fF, fill=(255, 255, 255))
    # top-right: recorded badge + playback speed
    fB, fb = font(24 * s, bold=True), font(21 * s)
    sp = rec["speed"]
    spd = "hold (last recorded frame)" if sp == 0 else (f"playback {sp:.1f}× real time" if sp >= 1 else
                                                         f"slow motion {sp:.2f}× real time")
    lines = [spd, f"recorded time t = {rec['t']:.2f} s"]
    if 0 < sp < 0.4:
        lines.append("recording has 30 frames/s: frames repeat")
    bw = max(text_w(dr, "RECORDED MuJoCo SIMULATION", fB) + 46 * s, max(text_w(dr, t, fb) for t in lines) + 40 * s)
    bx = w - 28 * s - bw
    bh = 52 * s + 30 * s * len(lines)
    rbox(dr, (bx, y0, bx + bw, y0 + bh), PANEL)
    dr.ellipse((bx + 18 * s, y0 + 20 * s, bx + 34 * s, y0 + 36 * s), fill=GREEN)
    dr.text((bx + 44 * s, y0 + 12 * s), "RECORDED MuJoCo SIMULATION", font=fB, fill=INK)
    for i, t in enumerate(lines):
        dr.text((bx + 20 * s, y0 + 50 * s + 30 * s * i), t, font=fb, fill=DIM)
    # right: measurements
    rows = sec["rows"](rec["vals"])
    if rows:
        fl, fv = font(22 * s), font(27 * s, bold=True)
        rw = max(max(text_w(dr, a, fl) for a, _ in rows), max(text_w(dr, b, fv) for _, b in rows)) + 44 * s
        rw = max(rw, bw)
        ry = y0 + bh + 14 * s
        rh = 26 * s + 66 * s * len(rows)
        rx = w - 28 * s - rw
        rbox(dr, (rx, ry, rx + rw, ry + rh), PANEL)
        for i, (a, b) in enumerate(rows):
            yy = ry + 10 * s + 66 * s * i
            dr.text((rx + 20 * s, yy), a, font=fl, fill=DIM)
            dr.text((rx + 20 * s, yy + 24 * s), b, font=fv, fill=INK)
    # annotations
    for key, text, off in shot.get("ann", []):
        p = rec["anchors"].get(key)
        if p is not None:
            label_arrow(dr, (p[0] * s * (W / W), p[1] * s), text, off, s)
    # bottom: caption
    fC = font(33 * s)
    cap = shot["cap"]
    ch = 22 * s + 46 * s * len(cap)
    cw = max(text_w(dr, c, fC) for c in cap) + 56 * s
    cx = (w - cw) / 2
    cy = im.size[1] - 70 * s - ch
    rbox(dr, (cx, cy, cx + cw, cy + ch), PANEL)
    dr.rectangle((cx, cy, cx + 6 * s, cy + ch), fill=RED if shot.get("fail") else ACCENT)
    for i, c in enumerate(cap):
        dr.text((cx + 30 * s, cy + 12 * s + 46 * s * i), c, font=fC, fill=INK)
    # footer: legend
    ff = font(19 * s)
    leg = "amber arrows and labels = explanatory annotation  ·  measurements on recorded frames; (log) = run log"
    lw = text_w(dr, leg, ff) + 52 * s
    ly = im.size[1] - 46 * s
    rbox(dr, (w - 28 * s - lw, ly, w - 28 * s, ly + 32 * s), (14, 20, 32, 170), r=int(6 * s))
    dr.rectangle((w - 28 * s - lw + 14 * s, ly + 11 * s, w - 28 * s - lw + 30 * s, ly + 21 * s), fill=AMBER)
    dr.text((w - 28 * s - lw + 40 * s, ly + 4 * s), leg, font=ff, fill=DIM)
    if total_info:
        dr.text((28 * s, ly + 4 * s), total_info, font=ff, fill=DIM)
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def background(img_path, dark=0.35, blur=14):
    im = Image.open(img_path).convert("RGB").resize((W, H), Image.LANCZOS).filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(im).astype(np.float32) * dark + np.array([8, 12, 22]) * (1 - dark)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8)).convert("RGBA")


def title_card(bg):
    im = bg.copy()
    dr = ImageDraw.Draw(im)
    dr.text((W / 2, 330), "Robotic Tennis Racket Stringing in MuJoCo", font=font(66, bold=True), fill=INK, anchor="mm")
    dr.text((W / 2, 420), "Engineering and simulation challenges we encountered", font=font(40, light=True), fill=INK, anchor="mm")
    dr.line((W / 2 - 330, 480, W / 2 + 330, 480), fill=ACCENT, width=3)
    dr.text((W / 2, 535), "Franka Panda  ·  Wilson Blade 98 v3 (16×19)  ·  Tecnifibre TF7000  ·  MuJoCo 3.15",
            font=font(30), fill=DIM, anchor="mm")
    dr.text((W / 2, 585), "USC CSCI 645 final project", font=font(28), fill=DIM, anchor="mm")
    rbox(dr, (W / 2 - 600, 700, W / 2 + 600, 800), PANEL)
    dr.ellipse((W / 2 - 570, 728, W / 2 - 552, 746), fill=GREEN)
    dr.text((W / 2 - 538, 722), "All motion shown is recorded MuJoCo physics (nothing re-simulated or animated).",
            font=font(25), fill=INK)
    dr.rectangle((W / 2 - 570, 765, W / 2 - 552, 775), fill=AMBER)
    dr.text((W / 2 - 538, 756), "Amber arrows, labels and see-through fingertips are explanatory annotations.",
            font=font(25), fill=INK)
    return np.array(im.convert("RGB"))


def conclusion_card(bg):
    im = bg.copy()
    dr = ImageDraw.Draw(im)
    dr.text((W / 2, 120), "What we learned", font=font(58, bold=True), fill=INK, anchor="mm")
    dr.line((W / 2 - 250, 172, W / 2 + 250, 172), fill=ACCENT, width=3)
    y = 230
    for i, (a, b) in enumerate(LESSONS):
        rbox(dr, (170, y, W - 170, y + 112), PANEL)
        rbox(dr, (192, y + 26, 252, y + 86), ACCENT, r=8)
        dr.text((222, y + 56), str(i + 1), font=font(38, bold=True), fill=(255, 255, 255), anchor="mm")
        dr.text((280, y + 14), a, font=font(32, bold=True), fill=INK)
        dr.text((280, y + 58), b, font=font(29), fill=DIM)
        y += 128
    dr.text((W / 2, y + 40), "Footage: recorded MuJoCo states of runs from 2026-11-02 to 2026-11-05; values from the "
            "recorded frames and the run logs.", font=font(22), fill=DIM, anchor="mm")
    return np.array(im.convert("RGB"))


# ---- assembly -----------------------------------------------------------------------------------------------------
def clip_frames(sec):
    rec = json.loads((CLIPS / f"{sec['clip']}.json").read_text())
    rd = imageio.get_reader(CLIPS / f"{sec['clip']}.mp4")
    for i, frame in enumerate(rd):
        if i >= len(rec):
            break
        r = rec[i]
        yield overlay(frame, sec, sec["shots"][min(r["shot"], len(sec["shots"]) - 1)], r)
    rd.close()


def faded(frames, n_total):
    for i, f in enumerate(frames):
        k = min(i, n_total - 1 - i)
        yield f if k >= FADE else (f.astype(np.float32) * (k + 1) / (FADE + 1)).astype(np.uint8)


def main():
    bg = background(CLIPS / "key_overview_0.png")
    w = imageio.get_writer(OUT_VIDEO, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=None,
                           output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart"], macro_block_size=1)
    n = 0
    card = title_card(bg)
    for f in faded([card] * int(3.0 * FPS), int(3.0 * FPS)):
        w.append_data(f); n += 1
    for sec in SECTIONS:
        k = len(json.loads((CLIPS / f"{sec['clip']}.json").read_text()))
        for f in faded(clip_frames(sec), k):
            w.append_data(f); n += 1
        print(f"  {sec['clip']}: {k / FPS:.1f} s", flush=True)
    card = conclusion_card(bg)
    for f in faded([card] * int(7.0 * FPS), int(7.0 * FPS)):
        w.append_data(f); n += 1
    w.close()
    print(f"{OUT_VIDEO.name}: {n / FPS:.1f} s, {n} frames", flush=True)


# ---- contact sheet + annotated stills for the paper ----------------------------------------------------------------
SHEET = [  # (key image, section index, shot index for the annotations, one-line finding)
    ("key_overview_0", 0, 0, "Franka Panda, Wilson Blade 98 v3 (16×19), Tecnifibre TF7000"),
    ("key_s1_fingertip_0", 1, 1, "Thin pad blocks: string pushed into the steel fingertip (0.77 mm), 76–92 kN"),
    ("key_s2_timestep_0", 2, 1, "1 ms step: hand jumps 4.6 mm in 33 ms while holding still; 47–72 kN"),
    ("key_s3_drawback_0", 3, 0, "Reserve in the middle: installed M09 dragged backward while threading M10"),
    ("key_s4_slip_1", 4, 2, "B13: loop 149 → 35 mm, 14 N pull, string slides out (1.6 mm left)"),
    ("key_s5_tail_0", 5, 2, "Free tail falls onto the throat; next stroke jams it 2.11 mm into the frame"),
]


def stills_and_sheet():
    out = HERE / "stills"
    out.mkdir(exist_ok=True)
    tiles = []
    for key, si, shi, finding in SHEET:
        sec = SECTIONS[si]
        img = np.asarray(Image.open(CLIPS / f"{key}.png").convert("RGB"))
        meta = json.loads((CLIPS / f"{key}.json").read_text())
        s = img.shape[1] / W
        shot = dict(sec["shots"][shi])
        im = Image.fromarray(img).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        for k, text, off in shot.get("ann", []):
            p = meta["anchors"].get(k)
            if p is not None:
                label_arrow(dr, p, text, off, s)
        ann = np.array(Image.alpha_composite(im, ov).convert("RGB"))
        Image.fromarray(img).save(out / f"raw_{key[4:]}.png")
        Image.fromarray(ann).save(out / f"annotated_{key[4:]}.png")
        tiles.append((ann, sec, finding))
    tw, th = 1280, 720
    head, lab = 150, 118
    sheet = Image.new("RGB", (3 * tw + 4 * 24, head + 2 * (th + lab) + 3 * 24), (10, 14, 24))
    dr = ImageDraw.Draw(sheet)
    dr.text((24, 26), "Robotic tennis racket stringing in MuJoCo: main failures", font=font(54, bold=True), fill=INK)
    dr.text((24, 94), "All images are recorded MuJoCo states; amber arrows and labels are annotations. "
            "Franka Panda · Wilson Blade 98 v3 · Tecnifibre TF7000.", font=font(28), fill=DIM)
    for i, (ann, sec, finding) in enumerate(tiles):
        r, c = divmod(i, 3)
        x, y = 24 + c * (tw + 24), head + 24 + r * (th + lab + 24) - 24
        sheet.paste(Image.fromarray(ann).resize((tw, th), Image.LANCZOS), (x, y))
        tag = "Set-up" if sec["num"] is None else f"{sec['num']}. {sec['title']}"
        dr.text((x, y + th + 10), tag, font=font(34, bold=True), fill=INK)
        dr.text((x, y + th + 58), finding, font=font(25), fill=DIM)
    sheet.save(HERE / "robot_stringing_challenges_contact_sheet.png")
    print("contact sheet:", sheet.size, flush=True)


if __name__ == "__main__":
    import sys
    if "--sheet-only" not in sys.argv:
        main()
    stills_and_sheet()
