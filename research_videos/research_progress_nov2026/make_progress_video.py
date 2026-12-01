r"""
make_progress_video.py - research progress video (Nov 2026), ~90 s, 1920x1080, rendered ONLY from recorded MuJoCo
states (see progress_lib.RECS). Every frame states which run it comes from and carries a status badge:
  VALIDATED (the checkpoint chain A2 -> L6), DIAGNOSTIC (isolated tests), FAILED ATTEMPT (L6 attempts 1-3, L7 stop),
  NOT YET SIMULATED (options). Slow motion repeats recorded frames (30 frames/s recordings); nothing is interpolated.
Memory-efficient rendering: render_video.sh renders one part per process into _segments/ (frames streamed to the
encoder, never stored), then joins the parts losslessly. Commands: parts | part <name> | join | shots | preview [i,j]
Outputs here: research_progress_nov2026.mp4, screenshot_*.png (2560x1440)
"""
import json
import math
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

import progress_lib as PL
from progress_lib import (S, m, d, H8, View, at, state, colour_string, label, textbox, arrow, world_arrow, dashed,
                          font, INK, DIM, BG, PANEL, PANEL2, YELLOW, CYAN, MAGENTA, ORANGE, CLAMPA, CLAMPB, GREEN, RED,
                          AMBER, BLUE, GREY, LIME)

HERE = PL.HERE
FPS, W, H = 30, 1920, 1080
MW, MH, SW, SH, Y0 = 1280, 720, 640, 360, 84
BADGE = {"VAL": ("VALIDATED", GREEN), "DIAG": ("DIAGNOSTIC TEST", BLUE), "FAIL": ("FAILED ATTEMPT", RED),
         "CON": ("NOT YET SIMULATED", AMBER), "INFO": ("SUMMARY", GREY)}
STROKE_T = [272.03, 304.33, 337.78, 370.31, 406.35, 438.88]
L6LOG = [s for s in json.loads((PL.RES / "six_log_stepL_A3.json").read_text())["steps"] if s["step"] == "L6"][-1]
L6ROW = [r for r in L6LOG["option1_per_grip"][-1]["settle_rows"] if r["ok"]][-1]


RELEASE_T = [298.53, 332.03, 364.58, 400.61, 433.15]


def stroke_no(t):
    return sum(1 for x in RELEASE_T if t >= x)


# ---------------------------------------------------------------------------------------------------------------
def cam(name, v):
    if callable(name):
        return name(v)
    return getattr(PL, name)


def view(camname, w, h, v, s, see=False, overlay=None, seg=None, fovy=45.0):
    V = View(w * s, h * s)
    c = cam(camname, v)
    if isinstance(c, dict):                                  # special: section view along the finger grooves
        img = V.render(c["cam"], fovy=c["fovy"], hide=c.get("hide"))
    else:
        img = V.render(c, fovy=fovy, see=see)
    im = Image.fromarray(img).convert("RGBA")
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)
    if overlay:
        overlay(dr, V, v, s, camname)
    im.alpha_composite(lay)
    return im


def groove_cam(v):
    p, R = v["pad"], v["R"]
    xl = (d.geom_xpos[PL.SG] - p) @ R[:, 0]
    hide = np.zeros(m.ngeom, bool)
    hide[PL.SG[xl > 0.010]] = True
    look = p + R @ np.array([0.0, 0.0, -0.022])
    return {"cam": PL.cam_dir(look, -R[:, 0], 0.30), "fovy": 15.0, "hide": hide}


def side_hand_cam(v):
    p, R = v["pad"], v["R"]
    return PL.cam_dir(p + np.array([0, 0, 0.02]) - PL.UU * 0.01, -R[:, 1], 0.30)


def l6_close(v):
    return PL.close_cam(v, 0.30)


def hand_follow(v):
    p = v["pad"]
    return (tuple(p + np.array([0.0, 0.0, -0.02])), 0.42, 215, -25)


# ---- overlays ---------------------------------------------------------------------------------------------------
def ov_overview(dr, V, v, s, name):
    pts = v["pts"]
    items = [(v["jA"], "clamp A: holds end A's tip at M07", CLAMPA, (40, -110)),
             (v["jB"], "clamp B: open, waiting under M08", CLAMPB, (-330, 90)),
             (H8["M08-head"]["entry"], "M08-head", INK, (-160, -60)), (H8["M08-throat"]["entry"], "M08-throat", INK, (30, -150)),
             (pts[-1], "end A (tip)", YELLOW, (40, 70)), (pts[0], "end B: free", ORANGE, (30, -40)),
             (pts[int(np.argmin(pts[:, 2]))], "string hangs naturally (no tray)", MAGENTA, (40, -40)),
             (d.xpos[m.body("link4").id], "Franka Panda", INK, (40, -40)),
             (np.array([0.0, 0.0, 0.93]), "Tecnifibre TF7000 stringing machine", INK, (-420, 60))]
    if name in ("RACKET", "WIDE"):
        for p, txt, col, off in items:
            label(dr, V, p, txt, off, col, s, 19)
    if name == "HEAD":
        tb = v["t"] if PL.CUR["rec"] == "A5" else 0.0
        label(dr, V, v["jB"], "clamp B (CLOSED on the string)" if tb >= 532.17 else
              "clamp B (raised, open)" if tb >= 529.87 else "clamp B (open)", (-200, 60), CLAMPB, s, 18)
        label(dr, V, H8["M08-head"]["entry"], "M08-head", (40, -60), INK, s, 18)
    if name == "TOP":
        label(dr, V, v["jA"], "clamp A", (30, 30), CLAMPA, s, 16)
        label(dr, V, v["jB"], "clamp B", (30, -40), CLAMPB, s, 16)


def ov_motion(dr, V, v, s, name, mv=None):
    if mv is None:
        return
    L = 0.05 if name in ("WIDE", "RACKET", "ANGLED") else 0.025
    for key, col in (("throat", ORANGE), ("head", ORANGE), ("hand", AMBER)):
        p, u, sp = mv[key]
        if sp > 2.0:
            world_arrow(dr, V, p + (np.array([0, 0, 0.02]) if key == "hand" else u * 0.004), u, L, col + (255,), max(3, 5 * s), 16 * s)


def ov_target(dr, V, v, s, name):
    if v["looped"] and name in ("WIDE", "RACKET", "TOP", "HEADTOP", "HEAD"):
        q = V.project(v["target_pt"])
        if q:
            r = 8 * s
            dr.ellipse((q[0] - r, q[1] - r, q[0] + r, q[1] + r), fill=LIME + (255,), outline=(0, 0, 0, 255), width=2)


def ov_tracking(dr, V, v, s, name):
    gi = PL.finger_vs_string(v)
    if gi and name in ("close", "hand_follow"):
        p = v["pad"]
        for u, col in ((gi["x"], (255, 255, 255)), (gi["s"], LIME)):
            a, b = V.project(p - u * 0.035), V.project(p + u * 0.035)
            if a and b:
                dashed(dr, [a, b], col + (255,), max(2, 3 * s), 10 * s)


def ov_l6_lines(dr, V, v, s, name):
    g = np.array(L6ROW["grasp_point_mm"]) / 1000
    so = -H8["M08-throat"]["dir"]
    so_h = np.array([so[0], so[1], 0.0]) / np.linalg.norm(so[:2])
    for a, rise, col, txt in ((0, 20, RED, "straight pull lines: loop too close (rejected)"),
                              (20, 30, LIME, "chosen: +20 deg sideways, rise 30 deg (11.2 mm clear)")):
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        hz = np.array([ca * so_h[0] - sa * so_h[1], sa * so_h[0] + ca * so_h[1], 0.0])
        dv = hz * math.cos(math.radians(rise)) + np.array([0, 0, math.sin(math.radians(rise))])
        A, B = V.project(g), V.project(g + dv * 0.15)
        if A and B:
            dashed(dr, [A, B], col + (255,), max(3, 4 * s), 12 * s)
            arrow(dr, A, B, col + (255,), max(2, 3 * s), 14 * s)
            textbox(dr, (B[0] + 8 * s, B[1] + (24 if a == 0 else -44) * s), txt, col, 16, s)


def ov_release(dr, V, v, s, name, contact=False, wide=False):
    p, R = v["pad"], v["R"]
    if name == "groove_cam":
        op = [float(d.qpos[m.jnt_qposadr[m.joint(f"finger_joint{i}").id]]) for i in (1, 2)]
        for sgn, o, txt in ((-1, op[0], "RIGHT finger"), (1, op[1], "LEFT finger")):
            a = V.project(p + R @ np.array([0.0, sgn * o, 0.003]))
            b = V.project(p + R @ np.array([0.0, sgn * o, -0.057]))
            if a and b:
                col = RED if (contact and sgn < 0) else AMBER
                dr.line((a, b), fill=col + (230,), width=int(4 * s))
                right_of = a[0] > (V.project(p) or a)[0]
                textbox(dr, (a[0] + (24 if right_of else -170) * s, a[1] - 60 * s), txt, col, 20, s)
        q = V.project(v["pts"][460])
        if q:
            r = 9 * s
            dr.ellipse((q[0] - r, q[1] - r, q[0] + r, q[1] + r), outline=(255, 230, 60, 255), width=int(3 * s))
            textbox(dr, (q[0] + 16 * s, q[1] - 90 * s), "released grip point", (255, 230, 60), 17, s)
            if contact:
                dr.ellipse((q[0] - 30 * s, q[1] - 30 * s, q[0] + 30 * s, q[1] + 30 * s), outline=RED + (255,), width=int(5 * s))
        tip = V.project(p + R @ np.array([0.0, 0.0, 0.008]))
        if tip:
            textbox(dr, (tip[0] - 90 * s, tip[1] + 14 * s), "fingertips (open end)", DIM, 16, s, False)
        if contact:
            textbox(dr, (30 * s, 60 * s), "CONTACT 5.09 N on the right finger  >  1 N limit  ->  safety stop", RED, 26, s)
        if wide:
            textbox(dr, (30 * s, 60 * s), "fingers 15 mm each: no finger contact after the release (0.0 N)", GREEN, 24, s)


def ov_l7(dr, V, v, s, name):
    t = v["t"]
    if t >= 496.25:
        q = V.project(v["pts"][622])
        if q:
            r = 26 * s
            dr.ellipse((q[0] - r, q[1] - r, q[0] + r, q[1] + r), outline=RED + (255,), width=int(4 * s))
            if name == "LOOPSIDE":
                textbox(dr, (q[0] + 34 * s, q[1] - 20 * s), "loop slides on the frame (t 496.3)", RED, 17, s)
    if name == "LOOPSIDE":
        last = [c for c in L7_CHECKS if c[0] <= t + 1e-6]
        txt = (f"settling check t {last[-1][0]:.1f}: near grasp {last[-1][1]:.1f} mm/s (limit 5)" if last
               else "settling check: first check at t 495.7")
        textbox(dr, (20 * s, 60 * s), txt, RED if last and last[-1][1] > 5 else INK, 20, s)


# ---- segments -------------------------------------------------------------------------------------------------
# (section, rec, t0, t1, secs, main, right_top, right_bottom, captions, badge, flags)
SEG = [
    ("1  Project overview", "SL", 272.0, 272.0, 5.5, "RACKET", "TOP", "HEAD",
     ["Goal: a Franka Panda manipulates ONE continuous flexible string (3.3 m) to thread a tennis racket's main strings",
      "on a Tecnifibre TF7000 stringing machine with two independent clamps.",
      "State now: end A runs through M08 and its tip is held at M07 by clamp A; clamp B waits open under M08;",
      "end B is free and the rest of the string hangs naturally - no artificial tray."], "VAL", {"labels": True}),
    ("1  Project overview", "SL", 272.0, 272.0, 3.5, "WIDE", "TOP", "HEAD",
     ["Colours: yellow = end A's side, cyan = active loop, magenta = end B's side (orange: end B),",
      "orange = clamp A, green = clamp B, green dot = the division point that must reach M08-head."], "VAL", {"labels": True}),
    ("2  Stringing strategy: push", "A2", 62.86, 74.86, 3.0, "HEAD", "WIDE", "TOP",
     ["Push: the Panda pushes end A's tip through hole M08-head in 2 mm steps (46 mm; the tip follows the hand 1:1)."], "VAL", {"move": True}),
    ("2  Stringing strategy: grasp inside and pull through", "A2", 74.86, 89.16, 3.5, "HEAD", "WIDE", "TOP",
     ["It lets go, reaches over the frame, grasps the exposed tip on the inside (slow motion) and pulls it",
      "through (21 mm at 0.15 N, slip 0.001 mm)."], "VAL", {"move": True}),
    ("2  Stringing strategy: across the racket", "TR", 99.96, 122.6, 2.0, "RACKET", "WIDE", "TOP",
     ["It pulls the string across the racket along M08 and inserts the tip into M08-throat."], "VAL", {"move": True}),
    ("2  Stringing strategy: carry around the frame", "TR", 155.1, 210.97, 2.5, "RACKET", "WIDE", "THROATTOP",
     ["It carries the tip up and around the frame to M07-throat (83 IK- and collision-checked segments, 0 robot contacts)."],
     "VAL", {"move": True}),
    ("2  Stringing strategy: clamp A", "TR", 210.97, 225.73, 3.5, "THROATTOP", "WIDE", "RACKET",
     ["One push into M07-throat past clamp A (tip 13.6 mm beyond the jaws); clamp A closes on the tip (57.6 N)",
      "and the Panda lets go."], "VAL", {}),
    ("3  String division: stroke 1", "SL", 272.03, 304.33, 3.0, "close", "WIDE", "LOOPSIDE",
     ["Repeated ~150 mm pulls on the M08 leg outside M08-throat feed string through M08, toward the division point",
      "(1,635 mm from end A at M08-head = 965 mm to feed). Each stroke: grasp, pull, release in place, lift."], "VAL", {"move": True, "feed": True}),
    ("3  String division: stroke 2", "SL", 304.33, 337.78, 2.0, "close", "WIDE", "LOOPSIDE",
     ["Stroke 2. The loop outside the racket (cyan) grows by the fed length after every stroke."], "VAL", {"move": True, "feed": True}),
    ("3  String division: stroke 3", "SL", 337.78, 370.31, 2.0, "close", "WIDE", "LOOPSIDE",
     ["Stroke 3. Before every grasp the robot waits until the string near the grasp point is still (< 5 mm/s)."], "VAL", {"move": True, "feed": True}),
    ("3  String division: stroke 4", "SL", 370.31, 406.35, 2.0, "close", "WIDE", "LOOPSIDE",
     ["Stroke 4 (fingertip contact Setting A from here on, see section 5)."], "VAL", {"move": True, "feed": True}),
    ("3  String division: stroke 5", "SL", 406.35, 438.85, 2.0, "close", "WIDE", "LOOPSIDE",
     ["Stroke 5: 765.8 mm of the required 965 mm fed through M08 in five validated strokes; loop now 1,041 mm."],
     "VAL", {"move": True, "feed": True}),
    ("4  Adaptive motion planning: string-tracking grasp", "SL", 307.3, 311.0, 1.8, "hand_follow", "close", "WIDE",
     ["String-tracking grasp: before closing, the fingers' V-grooves are lined up with the string's measured direction"], "VAL", {"feed": True, "track": True}),
    ("4  Adaptive motion planning: string-tracking grasp", "SL", 311.0, 312.6, 3.2, "hand_follow", "close", "WIDE",
     ["(white = finger grooves, green = string). Slow motion: the fingers close on the string."], "VAL", {"feed": True, "track": True}),
    ("4  Adaptive motion planning: the wrist follows the string", "SL", 312.6, 332.0, 3.5, "close", "hand_follow", "WIDE",
     ["During the pull the wrist turns <= 2 deg per move so the grooves keep following the leg (median ~1 deg off).",
      "Measured: stroke 1 (fixed wrist) slipped 0.19 mm, stroke 2 (string-tracking) 0.00 mm. The pull line is",
      "re-planned before every stroke from the string's current shape (IK, collisions, clearance from the moving loop)."],
     "VAL", {"feed": True, "track": True, "move": True}),
    ("5  Numerical contact stability", None, 0, 0, 7.5, "CONTACT", None, None,
     ["Same saved start state, same grasp. Original fingertip contact (time constant 2 ms = 4 steps, damping ratio 1.0):",
      "the string bounces in the V-groove at ~250 Hz (+-0.13 mm). Setting A (damping ratio 2.0): no bounce.",
      "Full L4 stroke from after_L3: original contact STOP at 55 mm (slip 1.37 mm); Setting A 152.9 mm, slip 0.01 mm."],
     "DIAG", {}),
    ("6  L6 challenge: the loop is in the way", "L6", 438.88, 438.88, 2.5, "LOOPSIDE", "close", "TOP",
     ["L6 attempts 1 and 2 (separate runs from after_L5) stopped before grasping: the open hand was parked inside the",
      "1,041 mm loop, and the loop lay on every straight pull line (clearance below the required 10 mm)."], "FAIL", {"feed": True}),
    ("6  L6 attempt 3: safe retreat", "L6", 438.88, 451.38, 2.5, "LOOPSIDE", "close", "TOP",
     ["Attempt 3 (run from after_L5): the hand retreats up and back over M08-throat, planned first (IK, collisions,",
      "predicted loop swing) - no string contact."], "FAIL", {"feed": True, "move": True}),
    ("6  L6 attempt 3: sideways pull", "L6", 451.38, 478.0, 4.5, "l6_close", "TOP", "LOOPSIDE",
     ["The planner rejects the straight pull lines and picks a sideways line (+20 deg, rise 30 deg, 11.2 mm clear).",
      "The stroke succeeds: 152.4 mm fed, slip 0.04 mm, max pull 0.41 N."], "FAIL", {"feed": True, "move": True, "l6lines": True}),
    ("6  L6 attempt 3: release", "L6", 477.97, 479.04, 4.5, "groove_cam", "side_hand_cam", "l6_close",
     ["Release (slow motion), fingers open 5.6 mm each: the freed string recoils back along the hole axis and up.",
      "With the grooves turned 20 deg, 4.5 mm of that recoil goes across the finger gap, onto the right finger."], "FAIL", {"release": True, "feed": True}),
    ("6  L6 attempt 3: safety stop", "L6", 479.04, 479.04, 2.0, "groove_cam", "side_hand_cam", "l6_close",
     ["The 5.09 N contact exceeded the 1 N robot-on-loose-string limit and stopped the run. Not a snag (no drag).",
      "The attempt-3 stroke succeeded, but that L6 step did NOT pass; no checkpoint was saved."],
     "FAIL", {"release": True, "contact": True, "feed": True}),
    ("6  L6 rerun with a wider release: PASSED", "A4", 477.97, 479.6, 5.0, "groove_cam", "side_hand_cam", "l6_close",
     ["New run from after_L5, identical up to the release (152.1 mm fed, slip 0.04 mm). The fingers now open 15 mm each",
      "(planner-checked first). Slow motion: the string recoils into the wider slot without touching the fingers",
      "(robot on loose string 0.0 N)."], "VAL", {"release": True, "wide": True, "feed": True}),
    ("6  L6 rerun: lift, retreat, checkpoint after_L6", "A4", 479.6, 494.73, 2.5, "LOOPSIDE", "close", "TOP",
     ["Lift 50 mm and retreat over M08-throat (10.9 s, no string contact). L6 passes -> checkpoint after_L6:",
      "917.9 of 965 mm fed, 46.7 mm to go, loop 1,192 mm."], "VAL", {"feed": True, "move": True}),
    ("7  L7: settling check stopped the run", "A4", 494.73, 504.74, 4.5, "LOOPSIDE", "WIDE", "close",
     ["Before the next grasp the string near the grasp point must be slower than 5 mm/s, within 10 s. The 1.19 m loop",
      "keeps swinging; at t 496.3 its lower part slides on the racket frame and re-excites it. After 10 s: 5.43 mm/s",
      "-> stop (no limit breached, robot not moving). L7 has NOT passed; clamp B has NOT closed."],
     "FAIL", {"feed": True, "l7": True}),
]
L7_CHECKS = [(495.73, 5.66), (496.73, 47.61), (497.73, 30.92), (498.73, 16.73), (499.73, 10.10), (500.74, 14.40),
             (501.74, 7.34), (503.74, 8.63), (504.74, 5.43)]
L6_PASS_T = 494.73


def header(dr, s, sec, badge, t, speed, rec):
    txt, col = BADGE[badge]
    dr.text((24 * s, 10 * s), sec, font=font(32 * s, True), fill=INK)
    bx = W * s - 24 * s
    ft = font(22 * s, True)
    tw = dr.textbbox((0, 0), txt, font=ft)[2]
    dr.rounded_rectangle((bx - tw - 36 * s, 12 * s, bx, 50 * s), int(8 * s), fill=col)
    dr.text((bx - tw - 18 * s, 18 * s), txt, font=ft, fill=(10, 12, 18))
    src = PL.RECS[rec][1] if rec else "isolated diagnostics (diagnostics/contact_compare, diagnostics/settingA)"
    sp = "" if speed is None else ("  ·  hold (recorded frame)" if speed == 0 else
                                   ("  ·  real time" if 0.95 <= speed < 1.05 else f"  ·  {speed:.1f}x" if speed >= 1.05 else f"  ·  slow motion {1 / speed:.1f}x slower"))
    tt = f"  ·  t = {t:.2f} s" if t is not None else ""
    dr.text((24 * s, 52 * s), f"RECORDED MuJoCo simulation  ·  {src}{tt}{sp}", font=font(17 * s), fill=DIM)


def metrics(dr, s, x0, y0, x1, y1, v, fl):
    dr.rounded_rectangle((x0, y0, x1, y1), int(10 * s), fill=PANEL)
    if fl.get("feed") and v is not None:
        fed = v["fed"]
        a4 = PL.CUR["rec"] in ("A4", "A5")
        a5 = PL.CUR["rec"] == "A5"
        unval = v["t"] > 438.9 and not a4
        dr.text((x0 + 18 * s, y0 + 14 * s), "String fed through M08", font=font(19 * s), fill=DIM)
        dr.text((x1 - 18 * s, y0 + 12 * s), f"{fed:.0f} of 965 mm", font=font(24 * s, True), fill=INK, anchor="ra")
        yb = y0 + 48 * s
        bx0, bx1 = x0 + 18 * s, x1 - 18 * s
        dr.rounded_rectangle((bx0, yb, bx1, yb + 22 * s), int(8 * s), fill=(40, 48, 66))
        xv = bx0 + (bx1 - bx0) * min(1.0, 765.8 / 965) if unval else bx0 + (bx1 - bx0) * min(1.0, fed / 965)
        if xv > bx0 + 3:
            dr.rounded_rectangle((bx0, yb, xv, yb + 22 * s), int(8 * s), fill=CYAN)
        if unval and fed > 766:
            xf = bx0 + (bx1 - bx0) * min(1.0, fed / 965)
            for xx in np.arange(xv, xf, 8 * s):
                dr.line((xx, yb + 22 * s, min(xx + 10 * s, xf), yb), fill=RED, width=max(1, int(2 * s)))
        nval = (7 if (a5 and v["t"] >= 529.87) else 6 if v["t"] >= L6_PASS_T else 5) if a4 else (min(stroke_no(v['t']), 5) if v['t'] < 438.9 else 5)
        rows = [("validated strokes", f"{nval}"),
                ("loop length", f"{v['loop']:.0f} mm" if v["loop"] else "-")]
        if unval:
            rows.append(("this L6 stroke", "NOT validated" if fed > 766 else "-"))
        if a4:
            tt_ = v["t"]
            stp = (("LC: clamp B alone holds" if tt_ >= 536.97 else "LC: Panda releases" if tt_ >= 533.07 else
                    "LC: clamp B closing" if tt_ >= 529.87 else "L7: final stroke" if tt_ >= 521.33 else
                    "L7: pre-settle / settle") if a5 and tt_ > L6_PASS_T + 0.05 else
                   "L7: NOT passed" if tt_ > L6_PASS_T + 0.05 else "L6: PASSED" if tt_ >= L6_PASS_T - 0.05
                   else "L6: released, checks" if tt_ >= 478.3 else "L6")
            rows.append(("step", stp))
        gi = PL.finger_vs_string(v) if fl.get("track") else None
        if gi:
            rows.append(("fingers vs string", f"{gi['ang']:.1f} deg"))
        for i, (a, b) in enumerate(rows):
            yy = y0 + 86 * s + 34 * s * i
            dr.text((x0 + 18 * s, yy), a, font=font(18 * s), fill=DIM)
            dr.text((x1 - 18 * s, yy), b, font=font(20 * s, True), fill=RED if "NOT" in b else INK, anchor="ra")
    elif v is not None:
        rows = [("step", PL.CUR["rec"] and _step_name(v["t"])), ("robot collisions", "0")]
        for i, (a, b) in enumerate(rows):
            yy = y0 + 18 * s + 36 * s * i
            dr.text((x0 + 18 * s, yy), a, font=font(18 * s), fill=DIM)
            dr.text((x1 - 18 * s, yy), str(b), font=font(20 * s, True), fill=INK, anchor="ra")


STEPS_T = [(62.86, "A2"), (89.16, "A4P"), (99.96, "A5"), (115.1, "A6"), (122.6, "A7"), (128.7, "A8"), (155.1, "A9"),
           (210.97, "A10"), (218.76, "A11"), (225.76, "K1A")]


def _step_name(t):
    n = "-"
    for t0, nm in STEPS_T:
        if t >= t0:
            n = nm
    return n


_CONTACT_RD = None


def contact_tiles(k, s):
    """Frame 180+k (k <= 150) of the existing contact_comparison.mp4 (the slowed hold: original vs Setting A tiles).
    Read one frame at a time (no frame cache) to keep memory low."""
    global _CONTACT_RD
    if _CONTACT_RD is None:
        _CONTACT_RD = imageio.get_reader(str(PL.ROOT / "research_videos" / "grip_chatter_diagnostic" / "contact_comparison.mp4"))
    f = np.asarray(_CONTACT_RD.get_data(180 + min(k, 150)))
    b0 = Image.fromarray(f[92:542, 0:640])
    a = Image.fromarray(f[92:542, 640:1280])
    return b0.resize((int(640 * s), int(450 * s))), a.resize((int(640 * s), int(450 * s)))


CHART = Image.open(HERE / "chart_L4_slip.png").convert("RGB")


def frame(seg, t, speed, s=1.0, k=0):
    sec, rk, t0, t1, secs, mainc, rtc, rbc, caps, badge, fl = seg
    im = Image.new("RGBA", (int(W * s), int(H * s)), BG + (255,))
    dr0 = ImageDraw.Draw(im)
    v = None
    if mainc == "CONTACT":
        b0, a = contact_tiles(k, s)
        im.paste(b0, (0, int((Y0 + 40) * s)))
        im.paste(a, (int(640 * s), int((Y0 + 40) * s)))
        textbox(dr0, (14 * s, (Y0 + 6) * s), "ORIGINAL contact (damping ratio 1.0): grip chatter", RED, 20, s)
        textbox(dr0, (654 * s, (Y0 + 6) * s), "SETTING A (damping ratio 2.0): stable", GREEN, 20, s)
        textbox(dr0, (14 * s, (Y0 + 500) * s), "section through the V-groove, hold, 208x slow motion (from contact_comparison.mp4)", DIM, 16, s, False)
        im.paste(CHART.resize((int(SW * s), int(SH * s))), (int(MW * s), int(Y0 * s)))
        dr0.rounded_rectangle((MW * s, (Y0 + SH) * s, W * s, (Y0 + 2 * SH) * s), int(10 * s), fill=PANEL2)
        rows = [("L4 from after_L3", ""), ("original contact", "STOP at 55 mm, slip 1.37 mm"),
                ("Setting A", "152.9 mm fed, slip 0.01 mm"), ("hold vibration p-p", "0.281 -> 0.0001 mm"),
                ("solver iterations (hold)", "15.5 -> 11.7"), ("change", "contact damping ratio 1.0 -> 2.0, from L4 on")]
        for i, (a_, b_) in enumerate(rows):
            yy = (Y0 + SH + 18 + 52 * i) * s
            dr0.text(((MW + 18) * s, yy), a_, font=font(19 * s, i == 0), fill=INK if i == 0 else DIM)
            dr0.text(((W - 18) * s, yy), b_, font=font(19 * s, True), fill=GREEN if "0.01" in b_ else (RED if "STOP" in b_ else INK), anchor="ra")
    else:
        at(rk, t)
        v = state()
        colour_string(v)
        mv = PL.motion(rk, t) if fl.get("move") and t1 > t0 else None
        cams = {"close": lambda v_: PL.close_cam(v_, 0.34), "hand_follow": hand_follow, "groove_cam": groove_cam,
                "side_hand_cam": side_hand_cam, "l6_close": l6_close}

        def ov(dr, V, v_, s_, name):
            if fl.get("labels"):
                ov_overview(dr, V, v_, s_, name)
            ov_target(dr, V, v_, s_, name)
            ov_motion(dr, V, v_, s_, name, mv)
            if fl.get("track"):
                ov_tracking(dr, V, v_, s_, name)
            if fl.get("l6lines") and name in ("l6_close",):
                ov_l6_lines(dr, V, v_, s_, name)
            if fl.get("release"):
                ov_release(dr, V, v_, s_, name, contact=fl.get("contact", False), wide=fl.get("wide", False))
            if fl.get("l7"):
                ov_l7(dr, V, v_, s_, name)
        for (cn, x, y, w, h_, ss) in ((mainc, 0, Y0, MW, MH, s), (rtc, MW, Y0, SW, SH, s), (rbc, MW, Y0 + SH, SW, SH, s)):
            camfn = cams.get(cn, cn)
            name = cn

            def ovn(dr, V, v_, s_, _n, name=name):
                ov(dr, V, v_, s_, name)
            img = view(camfn, w, h_, v, ss, see=(cn in ("LOOPSIDE", "SIDE")), overlay=ovn)
            im.alpha_composite(img, (int(x * s), int(y * s)))
        names = {"RACKET": "RACKET AND BOTH CLAMPS", "WIDE": "WIDE VIEW", "TOP": "TOP VIEW", "HEAD": "CLOSE-UP: M08-head",
                 "close": "CLOSE-UP: gripper at M08-throat", "LOOPSIDE": "SIDE VIEW: the loop (robot see-through)",
                 "THROATTOP": "TOP CLOSE-UP: throat, clamp A", "hand_follow": "CLOSE-UP: fingers on the string",
                 "groove_cam": "SECTION VIEW along the finger grooves", "side_hand_cam": "SIDE VIEW of the fingers",
                 "l6_close": "CLOSE-UP: M08-throat"}
        for (cn, x, y, sz) in ((mainc, 0, Y0, 19), (rtc, MW, Y0, 15), (rbc, MW, Y0 + SH, 15)):
            textbox(dr0, ((x + 14) * s, (y + 12) * s), names.get(cn, cn), INK, sz, s)
    dr = ImageDraw.Draw(im)
    header(dr, s, sec, badge, (t if rk else None), (None if rk is None else speed), rk)
    yb = (Y0 + MH + 10) * s
    col = BADGE[badge][1]
    dr.rounded_rectangle((16 * s, yb, (MW - 8) * s, (H - 12) * s), int(10 * s), fill=PANEL)
    dr.rectangle((16 * s, yb, 22 * s, (H - 12) * s), fill=col)
    for i, c in enumerate(caps):
        dr.text((40 * s, yb + (14 + 40 * i) * s), c, font=font(22 * s, i == 0), fill=INK)
    metrics(dr, s, (MW + 8) * s, yb, (W - 16) * s, (H - 12) * s, v, fl)
    if mainc == "CONTACT":
        for i, ln in enumerate(["Setting A is used from L4 onward only;", "earlier checkpoints keep the original contact.",
                                "Limits unchanged (0.625 mm overlap, 1 mm slip)."]):
            dr.text(((MW + 26) * s, yb + (18 + 36 * i) * s), ln, font=font(19 * s), fill=INK)
    return np.array(im.convert("RGB"))


# ---- cards ----------------------------------------------------------------------------------------------------
def title_card(s=1.0):
    im = Image.new("RGB", (int(W * s), int(H * s)), BG)
    dr = ImageDraw.Draw(im)
    dr.text((110 * s, 300 * s), "Robotic tennis stringing with one continuous string", font=font(60 * s, True), fill=INK)
    dr.text((110 * s, 390 * s), "Research progress  ·  November 2026", font=font(34 * s), fill=CYAN)
    lines = ["Franka Panda  ·  Wilson Blade 98 racket  ·  Tecnifibre TF7000 with two independent clamps  ·  MuJoCo 3.15",
             "Everything shown is recorded MuJoCo simulation. Every frame names its source run and its status:"]
    for i, ln in enumerate(lines):
        dr.text((110 * s, (480 + 46 * i) * s), ln, font=font(26 * s), fill=DIM)
    x = 110 * s
    for key in ("VAL", "DIAG", "FAIL", "CON"):
        txt, col = BADGE[key]
        ft = font(24 * s, True)
        tw = dr.textbbox((0, 0), txt, font=ft)[2]
        dr.rounded_rectangle((x, 590 * s, x + tw + 36 * s, 632 * s), int(8 * s), fill=col)
        dr.text((x + 18 * s, 597 * s), txt, font=ft, fill=(10, 12, 18))
        x += tw + 60 * s
    dr.text((110 * s, 670 * s), "Validated steps A2 -> L6 form one chain of saved checkpoints (failed steps were rerun from the last",
            font=font(22 * s), fill=DIM)
    dr.text((110 * s, 702 * s), "validated checkpoint). Diagnostics and the L6 attempts are separate runs and are labelled as such.",
            font=font(22 * s), fill=DIM)
    return np.array(im)


def status_card(s=1.0):
    im = Image.new("RGB", (int(W * s), int(H * s)), BG)
    dr = ImageDraw.Draw(im)
    dr.text((80 * s, 50 * s), "8  Current status", font=font(44 * s, True), fill=INK)
    items = [(GREEN, "Six fully validated feeding strokes (checkpoint after_L6)"),
             (GREEN, "917.9 mm of 965 mm fed through M08  (95 %)"),
             (GREEN, "46.7 mm remaining from the latest validated checkpoint"),
             (GREEN, "Setting A fingertip contact: slip 1.37 mm -> 0.01 mm in L4"),
             (GREEN, "Wider release (15 mm per finger): L6 release with 0.0 N on the fingers"),
             (RED, "L7 stopped at the settling check: loop still swinging (5.43 mm/s > 5)"),
             (RED, "Central clamp B has NOT closed yet; no further mains threaded")]
    for i, (c, t) in enumerate(items):
        y = (150 + 64 * i) * s
        dr.ellipse((84 * s, y + 6 * s, 104 * s, y + 26 * s), fill=c)
        dr.text((124 * s, y), t, font=font(27 * s), fill=INK)
    dr.text((80 * s, 640 * s), "Next: resume L7 from after_L6 (settling rule to be decided); final short stroke;",
            font=font(26 * s, True), fill=CYAN)
    dr.text((80 * s, 678 * s), "verify side A / side B lengths; close clamp B on M08 while holding; confirm the hold.",
            font=font(26 * s, True), fill=CYAN)
    dr.text((80 * s, 740 * s), "Limits kept throughout: 0.625 mm string-frame overlap, 1 mm grip slip, 4 N pull, 300 N grip,",
            font=font(22 * s), fill=DIM)
    dr.text((80 * s, 772 * s), "1 N robot-on-loose-string, no robot-solid collisions, 0.5 ms timestep.", font=font(22 * s), fill=DIM)
    # options for L7 (NOT YET SIMULATED)
    x0, y0, x1, y1 = 1180 * s, 130 * s, 1880 * s, 900 * s
    dr.rounded_rectangle((x0, y0, x1, y1), int(14 * s), outline=AMBER, width=int(4 * s), fill=(24, 22, 16))
    dr.rounded_rectangle((x0 + 20 * s, y0 + 18 * s, x0 + 470 * s, y0 + 60 * s), int(8 * s), fill=AMBER)
    dr.text((x0 + 34 * s, y0 + 24 * s), "OPTIONS - NOT YET SIMULATED", font=font(24 * s, True), fill=(20, 16, 4))
    dr.text((x0 + 24 * s, y0 + 84 * s), "Settling the 1.19 m loop before L7", font=font(26 * s, True), fill=INK)
    opts = [("1", "Start the 10 s settling window later", "(timing only; no limit changes)"),
            ("2", "Allow a longer settling time", "(a validation-rule change)"),
            ("3", "Damp the loop: hold or release more slowly", "(changes the motion)")]
    for i, (n_, a_, b_) in enumerate(opts):
        y = y0 + (160 + 120 * i) * s
        dr.ellipse((x0 + 24 * s, y, x0 + 64 * s, y + 40 * s), outline=AMBER, width=int(3 * s))
        dr.text((x0 + 44 * s, y + 20 * s), n_, font=font(22 * s, True), fill=AMBER, anchor="mm")
        dr.text((x0 + 84 * s, y + 2 * s), a_, font=font(22 * s, True), fill=INK)
        dr.text((x0 + 84 * s, y + 38 * s), b_, font=font(19 * s), fill=DIM)
    dr.text((x0 + 24 * s, y1 - 140 * s), "Measured after the L6 release: loop RMS speed", font=font(18 * s), fill=DIM)
    dr.text((x0 + 24 * s, y1 - 112 * s), "35 -> 9 mm/s in 16 s, re-excited to 21 mm/s by a", font=font(18 * s), fill=DIM)
    dr.text((x0 + 24 * s, y1 - 84 * s), "frame contact, 7-9 mm/s at 23-27 s. Awaiting a decision.", font=font(18 * s), fill=DIM)
    return np.array(im)


SEGDIR = HERE / "_segments"
ENC = dict(fps=FPS, codec="libx264", pixelformat="yuv420p", quality=None,
           output_params=["-crf", "18", "-preset", "slow"], macro_block_size=1)
PARTS = ["title"] + [f"{i:02d}" for i in range(len(SEG))] + ["status"]


def render_part(name):
    """Render ONE part to _segments/<name>.mp4 (frames streamed to the encoder, never kept). Run one part per
    process so all memory (recordings, renderer, encoder) is released between parts."""
    SEGDIR.mkdir(exist_ok=True)
    out, tmp = SEGDIR / f"{name}.mp4", SEGDIR / f"{name}.part.mp4"
    if out.exists():
        print(f"part {name}: exists, skipped", flush=True)
        return
    wr = imageio.get_writer(tmp, **ENC)
    n = 0
    if name in ("title", "status"):
        img = title_card() if name == "title" else status_card()
        for _ in range(int((4 if name == "title" else 9) * FPS)):
            wr.append_data(img)
            n += 1
    else:
        seg = SEG[int(name)]
        t0, t1, secs = seg[2], seg[3], seg[4]
        nf = int(round(secs * FPS))
        speed = 0 if t1 == t0 else (t1 - t0) / secs
        for j in range(nf):
            t = t0 + (t1 - t0) * j / max(1, nf - 1)
            wr.append_data(frame(seg, t, speed, k=int(j * 150 / max(1, nf - 1))))
            n += 1
    wr.close()
    tmp.replace(out)
    print(f"part {name}: {n} frames ({n / FPS:.1f} s) -> {out.name}", flush=True)


def join():
    """Concatenate the finished parts losslessly (same encoder settings, stream copy)."""
    import subprocess
    import imageio_ffmpeg
    missing = [p for p in PARTS if not (SEGDIR / f"{p}.mp4").exists()]
    if missing:
        raise SystemExit(f"missing parts: {missing}")
    lst = SEGDIR / "parts.txt"
    lst.write_text("".join(f"file '{p}.mp4'" + chr(10) for p in PARTS))
    out = HERE / "research_progress_nov2026.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    print(f"joined {len(PARTS)} parts -> {out}", flush=True)


SHOTS = [("screenshot_1_overview_clamps_routing.png", 0, 272.0), ("screenshot_2_push_through_M08_head.png", 2, 70.0),
         ("screenshot_3_carry_around_frame.png", 5, 185.0), ("screenshot_4_loop_after_stroke_5.png", 11, 438.0),
         ("screenshot_5_string_tracking_grasp.png", 13, 312.3), ("screenshot_6_contact_comparison.png", 15, 0.0),
         ("screenshot_7_L6_sideways_pull.png", 18, 470.0), ("screenshot_8_L6_release_contact.png", 20, 479.04),
         ("screenshot_9_L6_wide_release_pass.png", 21, 478.9), ("screenshot_10_L7_settling_stop.png", 23, 497.2)]


def shots():
    for name, si, t in SHOTS:
        seg = SEG[si]
        Image.fromarray(frame(seg, t, 1.0 if seg[3] > seg[2] else 0, s=4 / 3, k=75)).save(HERE / name)
        print("shot", name, flush=True)
    Image.fromarray(status_card(s=4 / 3)).save(HERE / "screenshot_11_status_and_options.png")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "preview":
        idx = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else range(len(SEG))
        for i in idx:
            seg = SEG[i]
            t = (seg[2] + seg[3]) / 2
            Image.fromarray(frame(seg, t, 1.0, s=0.5, k=75)).save(HERE / f"_preview_{i:02d}.png")
            print("preview", i, flush=True)
        Image.fromarray(title_card(0.5)).save(HERE / "_preview_title.png")
        Image.fromarray(status_card(0.5)).save(HERE / "_preview_status.png")
    elif arg == "parts":
        print(" ".join(PARTS))
    elif arg == "part":
        render_part(sys.argv[2])
    elif arg == "join":
        join()
    elif arg == "shots":
        shots()
    else:
        raise SystemExit("usage: make_progress_video.py parts | part <name> | join | shots | preview [i,j]")
