r"""
make_string_division_video_v2.py - explanatory video of the string-division process so far (updated 2026-11-14), rendered
only from recorded MuJoCo states (six_mains/results/six_recording_stepL_L2stroke2track_pass.npz: one continuous
recording from the end of A11 through K1A, K1B, K1S, K1C and the passed two-stroke Test 2 (L2: Option 1 release in place,
reach-based settling, string-tracking stroke 2), t 225.8-337.8 s). Nothing is re-simulated. The last part is a
conceptual illustration of the remaining steps, drawn over the last recorded frame and labelled NOT YET SIMULATED.
(The previous version, ending with the stopped lay-aside run, is in previous_2026-11-13/.)

Overlays (drawn on top of the rendering, not occluded): the string's sections (end A side / rest), the planned
division point (1635 mm from end A), and in the throat views the two legs of the pulled loop. Values in the panel are
measured on each recorded frame (geometry only); forces quoted in captions come from the run's own log
(six_log_stepL_L2stroke2track_pass.json, six_log_stepL_K1B.json).

    .venv\Scripts\python.exe research_videos\string_division_explanation\make_string_division_video_v2.py

Outputs here: video_string_division_explained.mp4 and screenshot_*.png (2560 x 1440).
"""
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("SLIM_PADS", "vgroove")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "six_mains"))
sys.path.insert(0, str(ROOT / "research_videos" / "adaptive_regrasp"))
sys.path.insert(0, str(ROOT / "research_videos" / "new_method"))

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from make_regrasp_videos import Rec  # noqa: E402
from make_a7t_regrasp_video import font, label, INK, DIM, PANEL, ACCENT, RED, GREEN, AMBER  # noqa: E402
import tail_method  # noqa: E402

FPS, W, H, PW, PH, Y0 = 30, 1920, 1080, 960, 720, 100
YELLOW, MAGENTA, CYAN, ORANGE, LIME = (255, 214, 0), (255, 70, 190), (40, 220, 255), (255, 140, 30), (120, 255, 120)
TARGET_FROM_A = 1.635            # step L's division point at M08-head (tail_method: half the 3.3 m string - 15 mm)
A0_M08H = 0.6704                 # end A -> M08-head before step L (m, measured)
OV_LIMIT = 0.000625

R = Rec("six_recording_stepL_L2stroke2track_pass.npz")
S, m, d, run = R.S, R.m, R.d, R.run
h = run.h
names = [m.geom(g).name for g in range(m.ngeom)]
is_s = np.array([x.startswith("string_g") for x in names])
robot = np.array([m.geom_bodyid[g] in S.robot for g in range(m.ngeom)])
handg = np.array([m.body(m.geom_bodyid[g]).name in ("hand", "left_finger", "right_finger") for g in range(m.ngeom)])
jawB = [m.body("tf7000_clampB_jaw0").id, m.body("tf7000_clampB_jaw1").id]
jawA = [m.body("tf7000_clampA_jaw0").id, m.body("tf7000_clampA_jaw1").id]
S.end = "A"


# ---- cameras (lookat, distance, azimuth, elevation) --------------------------------------------------------------
TOP = ((0.0, 0.0, 1.04), 0.80, 90, -89)
ANGLED = ((0.35, -0.35, 0.55), 1.9, 200, -14)
HEAD = ((0.0, -0.20, 1.04), 0.36, -60, -30)
UNDER = ((-0.005, -0.15, 1.03), 0.22, 200, 15)
HEADTOP = ((0.0, -0.17, 1.045), 0.20, 90, -80)
THROAT = ((0.03, 0.24, 1.04), 0.55, 120, -35)
THROATTOP = ((0.02, 0.24, 1.05), 0.26, 90, -80)
PINCH = ((0.02, 0.265, 1.05), 0.16, 90, -80)


def render(c, w, h_, see=False):
    if see:
        m.geom_rgba[robot, 3] = 0.22
    img = R.render(c, w, h_)
    m.geom_rgba[:] = R.rgba0
    return img


# ---- measured values on the current frame ------------------------------------------------------------------------
def string_state():
    pts = S.string_points("A")                         # from end B
    arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    L = arcB[-1]
    a8 = run.at_hole_from_A("M08-head")
    return pts, arcB, L, a8


def overlap_now():
    best, pos = 0.0, None
    for c in d.contact[:d.ncon]:
        g1, g2 = c.geom1, c.geom2
        if (is_s[g1] and not is_s[g2] and not robot[g2]) or (is_s[g2] and not is_s[g1] and not robot[g1]):
            if -c.dist > best:
                best, pos = -c.dist, c.pos.copy()
    return best, pos


def vals():
    pts, arcB, L, a8 = string_state()
    v = {"pts": pts, "arcB": arcB, "L": L, "a8": a8}
    v["fed"] = (a8 - A0_M08H) * 1000
    v["target_pt"] = pts[int(np.argmin(abs(arcB - (L - TARGET_FROM_A))))]
    v["m08h"] = h["M08-head"]["entry"]
    h9 = h["M09-head"]
    v["endB"] = pts[0]
    v["endB_out"] = float((pts[0] - h9["entry"]) @ -h9["dir"]) * 1000
    v["loop"] = abs(run.at_hole_from_A("M08-throat") - run.at_hole_from_A("M07-throat")) * 1000
    v["tip"] = run.tip_beyond_holder_mm()
    v["jB"] = (d.xpos[jawB[0]] + d.xpos[jawB[1]]) / 2
    v["jA"] = (d.xpos[jawA[0]] + d.xpos[jawA[1]]) / 2
    off = v["jB"] - h["M08-head"]["exit"]
    v["jB_in"], v["jB_side"], v["jB_below"] = float(off @ h["M08-head"]["dir"]) * 1000, float(off[0]) * 1000, float(-off[2]) * 1000
    v["ov"], v["ovpos"] = overlap_now()
    # the pulled loop's legs (only meaningful while the hand holds it): grip -> M08-throat, grip -> M07-throat
    dist = np.linalg.norm(pts[:-1] - S.pad(), axis=1)
    k = int(np.argmin(dist))
    v["grip"] = k if dist[k] < 0.010 else None
    i8 = int(np.argmin(abs(arcB - (L - run.at_hole_from_A("M08-throat")))))
    i7 = int(np.argmin(abs(arcB - (L - run.at_hole_from_A("M07-throat")))))
    v["i8"], v["i7"] = i8, i7
    return v


# ---- drawing helpers ------------------------------------------------------------------------------------------------
def poly(dr, R_, pts, col, width, off):
    xy = [R_.project(p) for p in pts]
    seg = []
    for p in xy + [None]:
        if p is None:
            if len(seg) > 1:
                dr.line([(x + off[0], y + off[1]) for x, y in seg], fill=col, width=width, joint="curve")
            seg = []
        else:
            seg.append(p)


def dot(dr, R_, p, col, r, off, outline=(0, 0, 0)):
    q = R_.project(p)
    if q is None:
        return None
    x, y = q[0] + off[0], q[1] + off[1]
    dr.ellipse((x - r, y - r, x + r, y + r), fill=col, outline=outline, width=2)
    return (x, y)


def dashed(dr, xy, col, width, dash=14):
    for a, b in zip(xy[:-1], xy[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(L / dash))
        for i in range(0, n, 2):
            u0, u1 = i / n, min(1, (i + 1) / n)
            dr.line((a[0] + (b[0] - a[0]) * u0, a[1] + (b[1] - a[1]) * u0,
                     a[0] + (b[0] - a[0]) * u1, a[1] + (b[1] - a[1]) * u1), fill=col, width=width)


def arrow(dr, a, b, col, width, s):
    dr.line((a, b), fill=col, width=width)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    for da in (2.6, -2.6):
        dr.line((b, (b[0] + 18 * s * math.cos(ang + da), b[1] + 18 * s * math.sin(ang + da))), fill=col, width=width)


def tag(dr, x, y, text, s, col=PANEL):
    ft = font(21 * s, True)
    tw = dr.textbbox((0, 0), text, font=ft)[2]
    dr.rounded_rectangle((x + 14 * s, y + 12 * s, x + 34 * s + tw, y + 46 * s), int(6 * s), fill=col)
    dr.text((x + 24 * s, y + 14 * s), text, font=ft, fill=INK)


# ---- segments --------------------------------------------------------------------------------------------------------
# (t0, t1, secs, part, cameras (left, right, see_right), captions, flags)
SEG = [
    (225.8, 225.8, 9.0, "routing", (TOP, ANGLED, False),
     ["One continuous 3.3 m string. End A (yellow) is held by clamp A at M07-throat; from there 670 mm of string runs",
      "to M08-head. The rest (pink) hangs below the racket; end B is held by clamp B in M09-head."], {}),
    (225.8, 225.8, 6.0, "routing", (TOP, ANGLED, False),
     ["The goal of step L: put the division point (green dot, 1,635 mm from end A) at M08-head, i.e. feed 965 mm",
      "through M08 - ONLY THEN close the central clamp. The tip stays held in clamp A the whole time."], {}),
    (225.8, 231.6, 4.0, "endB", (ANGLED, HEAD, True),
     ["Test 1, K1A: the Panda grasps end B's string 24 mm outside M09-head while clamp B still holds it."], {}),
    (231.6, 237.8, 4.0, "endB", (ANGLED, HEAD, True),
     ["K1B: clamp B opens and lowers under the string plane; the Panda starts drawing end B back out of M09-head",
      "(hand kept in its measured gripping orientation; string-aware path planning)."], {}),
    (237.8, 245.7, 5.0, "endB", (ANGLED, HEAD, True),
     ["The last 15 mm are drawn slowly (5 mm/s) as end B leaves the hole: grip 36-41 N, slip 0.11 mm, hand turn 0.01°."], {}),
    (245.7, 249.5, 7.6, "endB", (ANGLED, HEAD, True),
     ["Release in place: fingers open WIDE, then the open hand lifts 50 mm straight up. End B flicks up ~60 mm and",
      "touches the fingers lightly 3 times, does not spring back into M09 and does not tangle.  (slow motion)"], {}),
    (249.5, 267.4, 6.0, "endB", (ANGLED, HEAD, False),
     ["K1S: end B falls to the floor and rests there after 16 s, ~1.6 m from the racket (unchanged physics, no added",
      "damping). The long hanging part keeps swinging slowly - our strings are ~200x heavier (mass scaling)."], {}),
    (267.4, 272.0, 6.0, "clampB", (HEADTOP, UNDER, False),
     ["K1C: clamp B, open and 22 mm below the string, moves from M09 to M08 and stops 30 mm inside M08-head,",
      "on the hole's axis. It touches nothing (closest string 17.4 mm). It stays open: the string must still slide."], {}),
    (272.0, 275.1, 3.0, "pull", (THROAT, THROATTOP, True),
     ["Test 2 starts with the REACH-BASED settling check: string within 30 mm of the grasp point < 5 mm/s (0.11);",
      "moving string elsewhere (range 53 mm) stays 69 mm from the hand's path (>= 10 mm needed). Ready after 3 s."], {}),
    (275.1, 282.4, 4.0, "pull", (THROAT, THROATTOP, True),
     ["Stroke 1: the Panda grasps the loop's M08 leg (green) 12 mm outside M08-throat, fingers along the string (30 N)."], {}),
    (282.4, 289.3, 4.0, "pull", (THROAT, THROATTOP, True),
     ["Pull: string comes out of M08-throat and is drawn up through M08-head - the division point moves toward",
      "M08-head. Pull force at most 0.36 N (limit 4 N); grip slip 0.19 mm (limit 1 mm)."], {}),
    (289.3, 290.2, 4.5, "pull", (THROAT, PINCH, True),
     ["Mid-pull, the loop's other leg (orange, back to M07-throat and clamp A) catches briefly between two of the small",
      "shapes that make up the racket's collision surface (overlap 0.31-0.41 mm, limit 0.625) - a model artifact."], {"wedge": True}),
    (290.2, 298.4, 4.0, "pull", (THROAT, THROATTOP, True),
     ["Stroke 1 complete: 153.8 mm of hand travel, 149 mm fed through M08; the tip moved 0.02 mm in clamp A.",
      "The left finger passed only 0.74 mm from the throat arm - too close to repeat for stroke 2."], {}),
    (298.4, 304.2, 6.0, "pull", (THROAT, THROATTOP, True),
     ["NEW - release in place (no lay-aside): fingers open wide, the open hand lifts 50 mm straight up.",
      "The stiff loop stands out from the throat and bobs (rises up to 28 mm); no robot-string contact."], {}),
    (304.2, 307.3, 4.0, "pull", (THROAT, THROATTOP, True),
     ["Reach-based check before regrasp 2: string at the grasp point 0.75 mm/s (< 5). The bobbing loop (range 23 mm)",
      "stays 42 mm from the approach and 11 mm from the planned stroke (>= 10 mm needed). Ready after 3 s."], {}),
    (307.3, 314.9, 5.0, "pull", (THROAT, THROATTOP, True),
     ["Regrasp 12 mm from M08-throat, fingers along the REAL string direction (24 deg off the hole axis, 13 deg up),",
      "39 N grip. The old pull line would hit the throat arm; the new one runs along the hole axis, rising 20 deg."], {}),
    (314.9, 322.0, 5.0, "pull", (THROAT, THROATTOP, True),
     ["NEW - string-tracking stroke: the hand moves on the 0 deg / 20 deg line while the wrist turns <= 2 deg per step,",
      "keeping the V-grooves along the string (measured 5.3 deg at the start -> 0.7 deg). Hand-frame gap >= 10 mm."], {}),
    (322.0, 332.0, 5.0, "pull", (THROAT, THROATTOP, True),
     ["Stroke 2 complete: 154.6 mm of hand travel, 148.5 mm fed through M08. Pull force at most 0.24 N (limit 4 N),",
      "grip slip 0.00 mm (limit 1 mm), tip moved 0.02 mm in clamp A (limit 1.5 mm)."], {}),
    (332.0, 337.7, 5.0, "pull", (THROAT, THROATTOP, True),
     ["Release in place again. The released string touches the throat strip lightly (0.02 mm overlap: logged as",
      "minor, not a failure); 0.4 mm more string came through while released (no slide-back)."], {}),
    (337.7, 337.7, 7.0, "pull", (THROAT, THROATTOP, True),
     ["TEST 2 PASSED - both strokes: 308.7 mm fed through M08 (end A -> M08-head 670 -> 979 mm), no robot",
      "contacts, no safety stops. Checkpoint saved: after_L2. Still to feed before the central clamp closes: 656 mm."],
     {"pass": True}),
]
CONCEPT_T = 337.7


def panel_rows(part, v):
    if part in ("routing", "endB"):
        eb = (("end B out of M09-head", f"{v['endB_out']:.0f} mm") if v["endB_out"] >= 0
              else ("end B inside M09-head", f"{-v['endB_out']:.0f} mm"))
        return [("end A -> M08-head", f"{v['a8'] * 1000:.0f} mm"), ("still to feed", f"{(TARGET_FROM_A - v['a8']) * 1000:.0f} mm"),
                eb, ("end B height above floor", f"{v['endB'][2] * 1000:.0f} mm")]
    if part == "clampB":
        return [("clamp B inside M08-head", f"{v['jB_in']:.1f} mm"), ("clamp B off M08 axis", f"{v['jB_side']:.1f} mm"),
                ("clamp B below string", f"{v['jB_below']:.1f} mm"), ("clamp B", "open")]
    ovc = f"{v['ov'] * 1000:.2f} mm" + ("  (> half limit)" if v["ov"] > OV_LIMIT / 2 else "")
    return [("fed through M08", f"{max(v['fed'], 0.0):.1f} mm"), ("still to feed", f"{(TARGET_FROM_A - v['a8']) * 1000:.0f} mm"),
            ("tip past clamp A jaws", f"{v['tip']:.2f} mm"), ("string-solid overlap now", ovc)]


def frame(t, speed, seg, s=1.0):
    t0, t1, secs, part, (cl, cr, see), cap, fl = seg
    v = vals()
    pw, ph = int(PW * s), int(PH * s)
    w, hh, y0 = int(W * s), int(H * s), int(Y0 * s)
    base = Image.new("RGB", (w, hh), (10, 14, 24))
    left = render(cl, pw, ph, see=False)
    proj_l = R._c
    right = render(cr, pw, ph, see=see)
    proj_r = R._c
    base.paste(Image.fromarray(left), (0, y0))
    base.paste(Image.fromarray(right), (pw, y0))
    im = base.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    offl, offr = (0, y0), (pw, y0)
    bl, br = (0, y0, pw, y0 + ph), (pw, y0, 2 * pw, y0 + ph)
    pts, arcB, L = v["pts"], v["arcB"], v["L"]
    kA = int(np.argmin(abs(arcB - (L - v["a8"]))))            # piece at M08-head: end A side = indices above it
    main_dr = dr
    for side, (pr, off0) in enumerate(((proj_l, offl), (proj_r, offr))):
        R._c = pr
        layer = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))        # string overlays clipped to their panel
        dr, off = ImageDraw.Draw(layer), (0, 0)
        wide = (cl if side == 0 else cr) in (TOP, ANGLED, HEAD, THROAT)
        if part in ("routing", "endB", "clampB") and wide:
            poly(dr, R, pts[:kA + 1], MAGENTA + (230,), max(2, int(3 * s)), off)
            poly(dr, R, pts[kA:], YELLOW + (240,), max(2, int(3 * s)), off)
            q = dot(dr, R, v["target_pt"], LIME, 9 * s, off)
            if q and side == 1 and part == "routing":
                label(main_dr, (q[0] + off0[0], q[1] + off0[1]), "division point (1,635 mm from end A)", (60, 70), br, s)
        if part == "pull":
            g = v["grip"]
            if g is not None:
                lo, hi = sorted((g, v["i8"]))
                poly(dr, R, pts[lo:hi + 1], LIME + (240,), max(2, int(4 * s)), off)
                lo, hi = sorted((g, v["i7"]))
                poly(dr, R, pts[lo:hi + 1], ORANGE + (240,), max(2, int(4 * s)), off)
        ov.alpha_composite(layer, off0)
    dr = main_dr
    # labels
    R._c = proj_l
    if part == "routing":
        for key, txt, o in (("M08-head", "M08-head", (-300, 110)), ("M09-head", "M09-head + clamp B (end B)", (60, 110)),
                            ("M07-throat", "M07-throat + clamp A (end A)", (60, -130)), ("M08-throat", "M08-throat", (-300, -130))):
            q = R.project(h[key]["entry"])
            if q:
                label(dr, (q[0], q[1] + y0), txt, o, bl, s)
    if part == "endB":
        R._c = proj_r
        q = R.project(v["endB"])
        if q and t < 249.5:
            label(dr, (q[0] + pw, q[1] + y0), "end B", (60, 110), br, s)
        q = R.project(h["M09-head"]["entry"])
        if q:
            label(dr, (q[0] + pw, q[1] + y0), "M09-head", (-300, 140), br, s)
    if part == "clampB":
        R._c = proj_r
        q = R.project(v["jB"])
        if q:
            label(dr, (q[0] + pw, q[1] + y0), "clamp B (open, lowered)", (60, -160), br, s)
        R._c = proj_l
        for key, o in (("M08-head", (-280, 120)), ("M09-head", (60, 120))):
            q = R.project(h[key]["entry"])
            if q:
                label(dr, (q[0], q[1] + y0), key, o, bl, s)
    if part == "pull":
        R._c = proj_r
        if cr == THROATTOP:
            for key, o in (("M08-throat", (60, 140)), ("M07-throat", (-330, 150))):
                q = R.project(h[key]["entry"])
                if q:
                    label(dr, (q[0] + pw, q[1] + y0), key, o, br, s)
        if fl.get("pinch") or fl.get("wedge"):
            if v["ovpos"] is not None and v["ov"] > 0.0001:
                q = R.project(v["ovpos"])
                if q:
                    x, y = q[0] + pw, q[1] + y0
                    dr.ellipse((x - 16 * s, y - 16 * s, x + 16 * s, y + 16 * s), outline=RED, width=int(4 * s))
                    label(dr, (x, y), f"string sinks into the throat: {v['ov'] * 1000:.2f} mm" if fl.get("pinch") else
                          f"wedged between collision shapes: {v['ov'] * 1000:.2f} mm", (-420, -170), br, s)
        R._c = proj_l
        q = R.project(S.pad())
        if q:
            label(dr, (q[0], q[1] + y0), "Panda gripper", (60, -150), bl, s)
    # view tags
    vt = {TOP: "TOP VIEW", ANGLED: "WIDE VIEW (string drawn over the scene)", HEAD: "CLOSE-UP AT M09-HEAD",
          UNDER: "UNDER THE HEAD: clamp B", HEADTOP: "TOP VIEW OF THE HEAD", THROAT: "WIDE VIEW, THROAT SIDE",
          THROATTOP: "TOP VIEW AT M07/M08-THROAT · hand see-through", PINCH: "CLOSE-UP: THROAT · hand see-through"}
    tag(dr, 0, y0, vt[cl], s)
    tag(dr, pw, y0, vt[cr], s)
    # header
    dr.text((28 * s, 14 * s), "Dividing the string before the central clamp closes", font=font(38 * s, True), fill=INK)
    dr.text((28 * s, 60 * s), "Franka Panda · Wilson Blade 98 · Tecnifibre TF7000 (two clamps) · MuJoCo 0.5 ms · 3.3 m string",
            font=font(23 * s), fill=DIM)
    if fl.get("stop"):
        dr.rounded_rectangle((1180 * s, 18 * s, 1360 * s, 68 * s), int(8 * s), fill=RED + (240,))
        dr.text((1270 * s, 43 * s), "STOPPED", font=font(28 * s, True), fill=(255, 255, 255), anchor="mm")
    if fl.get("pass"):
        dr.rounded_rectangle((1180 * s, 18 * s, 1360 * s, 68 * s), int(8 * s), fill=GREEN + (240,))
        dr.text((1270 * s, 43 * s), "PASSED", font=font(28 * s, True), fill=(10, 20, 10), anchor="mm")
    spd = "hold (recorded frame)" if speed == 0 else (f"playback {speed:.1f}×" if speed >= 1 else f"slow motion {speed:.2f}×")
    bx = w - 28 * s - 470 * s
    dr.rounded_rectangle((bx, 12 * s, w - 28 * s, 88 * s), int(10 * s), fill=PANEL)
    dr.ellipse((bx + 16 * s, 26 * s, bx + 32 * s, 42 * s), fill=GREEN)
    dr.text((bx + 42 * s, 18 * s), "RECORDED MuJoCo SIMULATION", font=font(23 * s, True), fill=INK)
    dr.text((bx + 16 * s, 52 * s), f"{spd}   ·   t = {t:.2f} s", font=font(21 * s), fill=DIM)
    # caption + values
    yb = y0 + ph + 14 * s
    cw = 1250 * s
    dr.rounded_rectangle((24 * s, yb, 24 * s + cw, yb + 130 * s), int(10 * s), fill=PANEL)
    dr.rectangle((24 * s, yb, 30 * s, yb + 130 * s), fill=RED if fl.get("stop") else ACCENT)
    for i, c in enumerate(cap):
        dr.text((48 * s, yb + 16 * s + 50 * s * i), c, font=font(25 * s), fill=INK)
    mx = 24 * s + cw + 18 * s
    dr.rounded_rectangle((mx, yb, w - 24 * s, yb + 196 * s), int(10 * s), fill=PANEL)
    for i, (a, b) in enumerate(panel_rows(part, v)):
        cx, cy = mx + 16 * s + (i % 2) * 300 * s, yb + 14 * s + (i // 2) * 80 * s
        dr.text((cx, cy), a, font=font(19 * s), fill=DIM)
        warn = "half limit" in b
        dr.text((cx, cy + 24 * s), b, font=font(24 * s, True), fill=AMBER if warn else INK)
    leg = ("yellow = end A side · pink = rest of the string · green dot = division point" if part != "pull" else
           "green = pulled leg (to M08-throat) · orange = return leg (to M07-throat, clamp A) · drawn over the scene")
    dr.text((24 * s, hh - 34 * s), leg + "  ·  values measured on recorded frames (30 frames/s)", font=font(18 * s), fill=DIM)
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


# ---- conceptual part (NOT simulated) ---------------------------------------------------------------------------------
CONCEPT = [
    ("1  Repeat the stroke cycle", ["Release in place -> reach-based check -> regrasp 12 mm from M08-throat -> 150 mm stroke,",
                                    "about 5 more times until the division point is at M08-head. Each stroke planner-checked first."]),
    ("2  Lock the division", ["Close clamp B on M08, 30 mm inside the head (it has waited there open since K1C):",
                              "the division is locked. Then: end A's side mains, then end B's side."]),
]


STEPS_PLAN = ["Release in place, lift 50 mm  (simulated, passed x2)", "Reach-based settling, regrasp  (simulated, passed)",
              "String-tracking 150 mm stroke  (simulated, passed: stroke 2)",
              "Repeat ~5 more strokes until the division point is at M08-head", "Close clamp B on M08: division locked",
              "Then: end A's side mains, then end B's side"]
STEP_HI = [(3,), (4, 5)]


def concept_frame(k, s=1.0):
    R.at(R.t[-1])                      # the bar shows the measured state at the end of the run ...
    v = vals()
    R.at(CONCEPT_T)                    # ... the picture is the last recorded frame
    pw, ph = int(PW * s), int(PH * s)
    w, hh, y0 = int(W * s), int(H * s), int(Y0 * s)
    left = render(THROAT, pw, ph, see=True)
    pl = R._c
    dim = lambda a: (np.asarray(a, float) * 0.6 + 8).astype(np.uint8)  # noqa: E731
    base = Image.new("RGB", (w, hh), (10, 14, 24))
    base.paste(Image.fromarray(dim(left)), (0, y0))
    im = base.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    layer = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    dl = ImageDraw.Draw(layer)
    dr = ImageDraw.Draw(ov)
    R._c = pl
    box = (0, y0, pw, y0 + ph)
    pad = S.pad()
    ht, h7 = h["M08-throat"], h["M07-throat"]
    so = -ht["dir"]
    a = R.project(pad)
    g = ht["entry"] + so * 0.012
    q = R.project(g)
    if q:                                                     # next grasp point and stroke line (illustration)
        e = R.project(g + (so * math.cos(math.radians(20)) + np.array([0, 0, math.sin(math.radians(20))])) * 0.15)
        if e:
            dashed(dl, [q, e], AMBER + (255,), int(4 * s))
            arrow(dl, ((q[0] + 3 * e[0]) / 4, (q[1] + 3 * e[1]) / 4), e, AMBER, int(5 * s), s)
            label(dr, (e[0], e[1] + y0), "next strokes: 150 mm each (illustration)", (40, -120), box, s)
        dl.ellipse((q[0] - 11 * s, q[1] - 11 * s, q[0] + 11 * s, q[1] + 11 * s), fill=LIME, outline=(0, 0, 0), width=2)
        label(dr, (q[0], q[1] + y0), "regrasp 12 mm from M08-throat", (-470, 150), box, s)
    ov.alpha_composite(layer, (0, y0))
    # right: schematic (not a rendering)
    x0, x1 = pw + 30 * s, 2 * pw - 30 * s
    dr.rounded_rectangle((x0, y0 + 10 * s, x1, y0 + ph - 10 * s), int(12 * s), fill=(18, 26, 42, 255))
    dr.text((x0 + 24 * s, y0 + 26 * s), "Where the string is divided (measured at the end of the run)", font=font(25 * s, True), fill=INK)
    bx0, bx1, by = x0 + 40 * s, x1 - 40 * s, y0 + 150 * s
    Lm = 3.3
    X = lambda a_: bx0 + (bx1 - bx0) * a_ / Lm  # noqa: E731
    dr.line((X(0), by, X(Lm), by), fill=MAGENTA, width=int(10 * s))
    dr.line((X(0), by, X(v["a8"]), by), fill=YELLOW, width=int(10 * s))
    dr.line((X(v["a8"]), by, X(TARGET_FROM_A), by), fill=CYAN, width=int(10 * s))
    for a_, txt, up in ((0, "end A", True), (A0_M08H, "670 (start)", False), (v["a8"], f"{v['a8'] * 1000:.0f} (now)", True),
                        (TARGET_FROM_A, "1,635 (target)", False), (Lm, "end B (3,300)", True)):
        dr.line((X(a_), by - 16 * s, X(a_), by + 16 * s), fill=INK, width=int(2 * s))
        dr.text((X(a_), by - 22 * s if up else by + 22 * s), txt, font=font(18 * s), fill=INK, anchor="mb" if up else "mt")
    dr.text((bx0, by + 60 * s), f"fed so far {v['fed']:.0f} mm  ·  still to feed {(TARGET_FROM_A - v['a8']) * 1000:.0f} mm (cyan)"
            f"  ·  ~{math.ceil((TARGET_FROM_A - v['a8']) / 0.15)} strokes of 150 mm", font=font(19 * s), fill=DIM)
    dr.text((x0 + 24 * s, by + 120 * s), "Planned sequence", font=font(25 * s, True), fill=INK)
    for i, txt in enumerate(STEPS_PLAN):
        yy = by + 165 * s + i * 50 * s
        hi = i in STEP_HI[k]
        dr.rounded_rectangle((x0 + 20 * s, yy - 6 * s, x1 - 20 * s, yy + 38 * s), int(8 * s),
                             fill=(AMBER + (60,)) if hi else (0, 0, 0, 0), outline=AMBER if hi else (60, 70, 90), width=2)
        dr.text((x0 + 36 * s, yy), f"{i + 1}.  {txt}", font=font(21 * s, hi), fill=INK if hi else DIM)
    tag(dr, 0, y0, "WIDE VIEW, THROAT SIDE (recorded frame, dimmed)", s)
    dr.text((28 * s, 14 * s), "Planned next steps", font=font(38 * s, True), fill=INK)
    dr.text((28 * s, 60 * s), f"Conceptual illustration over the last recorded frame of the passed Test 2 (t = {CONCEPT_T:.1f} s)",
            font=font(23 * s), fill=DIM)
    bx = w - 28 * s - 470 * s
    dr.rounded_rectangle((bx, 12 * s, w - 28 * s, 88 * s), int(10 * s), fill=AMBER + (240,))
    dr.text(((bx + w - 28 * s) / 2, 50 * s), "CONCEPT - NOT YET SIMULATED", font=font(27 * s, True), fill=(20, 20, 20), anchor="mm")
    for i in range(0, w, int(40 * s)):                              # hatched frame: concept, not data
        dr.line((i, y0 - 6 * s, i + 20 * s, y0 - 6 * s), fill=AMBER, width=int(4 * s))
        dr.line((i, y0 + ph + 6 * s, i + 20 * s, y0 + ph + 6 * s), fill=AMBER, width=int(4 * s))
    yb = y0 + ph + 14 * s
    title, lines = CONCEPT[k]
    dr.rounded_rectangle((24 * s, yb, w - 24 * s, yb + 150 * s), int(10 * s), fill=PANEL)
    dr.rectangle((24 * s, yb, 30 * s, yb + 150 * s), fill=AMBER)
    dr.text((48 * s, yb + 10 * s), title, font=font(27 * s, True), fill=AMBER)
    for i, c in enumerate(lines):
        dr.text((48 * s, yb + 50 * s + 44 * s * i), c, font=font(25 * s), fill=INK)
    dr.text((24 * s, hh - 34 * s), "dashed / amber drawings are illustrations, not simulation results  ·  "
            f"bar values measured on the last recorded frame (t = {R.t[-1]:.1f} s)", font=font(18 * s), fill=DIM)
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def main():
    out = HERE / "video_string_division_explained.mp4"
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
        print(f"  segment {seg[0]}-{seg[1]} done ({n / FPS:.0f} s)", flush=True)
    for k in range(len(CONCEPT)):
        img = concept_frame(k)
        for _ in range(int(6.5 * FPS)):
            wr.append_data(img)
            n += 1
    wr.close()
    print(f"video: {n / FPS:.1f} s -> {out}", flush=True)
    for f in HERE.glob("screenshot_*.png"):                     # (previous set kept in previous_2026-11-13/)
        f.unlink()
    shots = [("screenshot_1_routing_and_division_point.png", 225.8, SEG[1]),
             ("screenshot_2_end_B_wide_release.png", 247.0, SEG[5]),
             ("screenshot_3_clamp_B_under_M08.png", 271.9, SEG[7]),
             ("screenshot_4_stroke1_complete.png", 298.3, SEG[12]),
             ("screenshot_5_release_in_place_loop_stands_out.png", 302.0, SEG[13]),
             ("screenshot_6_regrasp2_fingers_along_string.png", 314.8, SEG[15]),
             ("screenshot_7_stroke2_string_tracking.png", 320.0, SEG[16]),
             ("screenshot_8_test2_passed.png", 337.7, SEG[19])]
    for name, t, seg in shots:
        tt = R.at(t)
        Image.fromarray(frame(tt, 0 if seg[0] == seg[1] else (seg[1] - seg[0]) / seg[2], seg, s=4 / 3)).save(HERE / name)
    for k in range(len(CONCEPT)):
        Image.fromarray(concept_frame(k, s=4 / 3)).save(HERE / f"screenshot_{9 + k}_concept_next_step_{k + 1}_NOT_SIMULATED.png")
    print("screenshots done", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "preview":           # one still per segment, for checking the layout
        for i, seg in enumerate(SEG):
            tt = R.at((seg[0] + seg[1]) / 2 if seg[0] != seg[1] else seg[0])
            Image.fromarray(frame(tt, 1.0, seg, s=0.5)).save(HERE / f"_preview_{i:02d}.png")
        for k in range(len(CONCEPT)):
            Image.fromarray(concept_frame(k, s=0.5)).save(HERE / f"_preview_c{k}.png")
        print("previews written")
    else:
        main()
