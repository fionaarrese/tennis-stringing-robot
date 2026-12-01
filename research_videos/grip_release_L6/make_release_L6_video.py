r"""
make_release_L6_video.py - short annotated close-up of the L6 release that stopped (run _stepL_A3, 2026-11-16),
rendered ONLY from the recorded MuJoCo states (six_mains/results/six_recording_stepL_A3.npz, 30 frames/s). Nothing is
re-simulated or interpolated: slow motion repeats recorded frames. Numbers are measured on each recorded frame
(finger opening, string-to-finger gap, the released grip point in the hand frame) or quoted from the run log (the
5.09 N contact, sampled by the validator at t 479.039) and from the planner-only checks
(six_mains/diagnostics/release_L6/release_options.json).

Views: main = section view along the finger grooves (string pieces in front of the fingers hidden, so the string is
seen end-on in the slot between the open fingers); right top = side view along the closing axis (fingers see-through)
with the recoil direction; right bottom = context near M08-throat.

    .venv\Scripts\python.exe research_videos\grip_release_L6\make_release_L6_video.py [preview]
Outputs here: release_L6_failure.mp4, screenshot_1..4.png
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

RES = ROOT / "six_mains" / "results"
DIAG = ROOT / "six_mains" / "diagnostics" / "release_L6"
FPS, W, H = 30, 1920, 1080
MW, MH, SW, SH, Y0 = 1280, 720, 640, 360, 80
INK, DIM, BG, PANEL = (235, 238, 245), (150, 158, 175), (12, 15, 22), (26, 30, 40)
AMBER, CYAN, GREEN, RED, MAG, LIME = (255, 184, 40), (60, 210, 255), (110, 230, 120), (255, 80, 70), (255, 110, 200), (150, 255, 120)
T_OPEN_CMD, T_STOP = 477.979, 479.039
CONTACT_N, LIMIT_N = 5.09, 1.0
OPT = json.loads((DIAG / "release_options.json").read_text())
LOG = json.loads((RES / "six_log_stepL_A3.json").read_text())
L6 = [s for s in LOG["steps"] if s["step"] == "L6"][-1]


def font(sz, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf", int(sz))


run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_video")
S, m, d = run.S, run.S.model, run.S.data
S.end = "A"
m.vis.global_.offwidth, m.vis.global_.offheight = 1920, 1080
z = np.load(RES / "six_recording_stepL_A3.npz")
Q, QT = z["qpos"], z["t"]
names = [m.geom(g).name for g in range(m.ngeom)]
sg = np.array([m.geom(f"string_g{i}").id for i in range(S.n)])
rgba0 = m.geom_rgba.copy()
for g in sg:
    m.geom_rgba[g] = (0.85, 0.1, 0.5, 1.0)
for i in range(452, 469):                                   # the section the fingers held: green
    m.geom_rgba[sg[i]] = (0.45, 1.0, 0.35, 1.0)
m.geom_rgba[sg[460]] = (1.0, 0.9, 0.1, 1.0)                 # the point the validator flagged: yellow
rgba1 = m.geom_rgba.copy()
fing = np.array([m.body(m.geom_bodyid[g]).name in ("left_finger", "right_finger") for g in range(m.ngeom)])
robot = np.array([m.geom_bodyid[g] in S.robot for g in range(m.ngeom)])
fr = {k: [g for g in sorted(S.finger_geoms[k]) if m.geom_contype[g] | m.geom_conaffinity[g]] for k in ("left", "right")}
fadr = [m.jnt_qposadr[m.joint(f"finger_joint{i}").id] for i in (1, 2)]
REN = {}
ft = np.zeros(6)
e8, UU, WW = run._throat_frame()


class View:
    def __init__(self, w, h):
        self.r = REN.setdefault((w, h), mujoco.Renderer(m, h, w))
        self.w, self.h = w, h

    def render(self, look, fwd, dist, fovy):
        fwd = fwd / np.linalg.norm(fwd)
        c = mujoco.MjvCamera()
        c.lookat[:] = look
        c.distance = dist
        c.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
        c.elevation = math.degrees(math.asin(float(np.clip(fwd[2], -1, 1))))
        m.vis.global_.fovy = fovy
        self.r.update_scene(d, camera=c)
        img = self.r.render()
        g = self.r.scene.camera
        self.c = ((np.array(g[0].pos) + np.array(g[1].pos)) / 2, np.array(g[0].forward), np.array(g[0].up),
                  g[0].frustum_near, g[0].frustum_bottom, g[0].frustum_top)
        return img

    def project(self, p):
        pos, fwd, up, near, bot, top = self.c
        rel = np.asarray(p, float) - pos
        zz = rel @ fwd
        if zz <= 1e-6:
            return None
        x, y = (rel @ np.cross(fwd, up)) * near / zz, (rel @ up) * near / zz
        hw = 0.5 * (self.w / self.h) * (top - bot)
        return (self.w * (x / hw + 1) / 2, self.h * (1 - (y - (top + bot) / 2) / ((top - bot) / 2)) / 2)


V_MAIN, V_SIDE, V_CTX = View(MW, MH), View(SW, SH), View(SW, SH)


def set_frame(t):
    k = min(int(np.searchsorted(QT, t - 1e-6)), len(QT) - 1)
    d.qpos[:] = Q[k]
    mujoco.mj_forward(m, d)
    return float(QT[k])


def gap(gs, pieces=range(440, 482)):
    best = 1.0
    for a in gs:
        for i in pieces:
            b = int(sg[i])
            if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) > 0.04:
                continue
            best = min(best, mujoco.mj_geomDistance(m, d, a, b, best, ft))
    return best


set_frame(477.97)
P_REL = S.pad().copy()
R_REL = d.site_xmat[S.arm.site].reshape(3, 3).copy()
P460_REL = S.string_points("A")[460].copy()
TRAIL = []


def measure():
    p = S.pad()
    R = d.site_xmat[S.arm.site].reshape(3, 3)
    pts = S.string_points("A")
    return {"pad": p, "R": R, "open": [float(d.qpos[a]) * 1000 for a in fadr], "p460": pts[460].copy(),
            "loc460": (pts[460] - p) @ R * 1000, "gap_r": gap(fr["right"]) * 1000, "gap_l": gap(fr["left"]) * 1000}


def arrow(dr, a, b, col, w):
    dr.line((a, b), fill=col, width=w)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    for da in (2.6, -2.6):
        dr.line((b, (b[0] + 16 * math.cos(ang + da), b[1] + 16 * math.sin(ang + da))), fill=col, width=w)


def label(dr, xy, text, col=INK, sz=22, bold=True, bg=(0, 0, 0, 170)):
    ft_ = font(sz, bold)
    bb = dr.textbbox(xy, text, font=ft_)
    dr.rectangle((bb[0] - 6, bb[1] - 4, bb[2] + 6, bb[3] + 4), fill=bg)
    dr.text(xy, text, font=ft_, fill=col)


def main_view(M, t, contact):
    p, R = M["pad"], M["R"]
    xl = (d.geom_xpos[sg] - p) @ R[:, 0]
    m.geom_rgba[:] = rgba1
    m.geom_rgba[sg[xl > 0.010], 3] = 0.0                      # string in front of the fingers hidden (section view)
    look = p + R @ np.array([0.0, 0.0, -0.022])
    img = V_MAIN.render(look, -R[:, 0], 0.30, 15.0)
    m.geom_rgba[:] = rgba1
    im = Image.fromarray(img).convert("RGBA")
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)
    # finger inner faces (measured opening) and labels
    for side, sgn, col in (("RIGHT finger", -1, RED if contact else AMBER), ("LEFT finger", 1, AMBER)):
        o = M["open"][0 if sgn < 0 else 1] / 1000
        a = V_MAIN.project(p + R @ np.array([0.0, sgn * o, 0.003]))
        b = V_MAIN.project(p + R @ np.array([0.0, sgn * o, -0.057]))
        if a and b:
            dr.line((a, b), fill=col + (230,), width=4)
            right_of = a[0] > (V_MAIN.project(p) or a)[0]
            label(dr, (a[0] + (24 if right_of else -190), a[1] - 60), side, col, 22)
    tip = V_MAIN.project(p + R @ np.array([0.0, 0.0, 0.006]))
    palm = V_MAIN.project(p + R @ np.array([0.0, 0.0, -0.060]))
    if tip:
        label(dr, (tip[0] - 95, tip[1] + 18), "fingertips (open end of the slot)", DIM, 18, False)
    if palm:
        label(dr, (palm[0] - 60, palm[1] - 40), "toward the palm", DIM, 18, False)
    # trail of the released grip point
    q = V_MAIN.project(M["p460"])
    if q:
        TRAIL.append(q)
    if len(TRAIL) > 1:
        dr.line(TRAIL[-60:], fill=(255, 230, 60, 220), width=3)
    if q:
        r = 9
        dr.ellipse((q[0] - r, q[1] - r, q[0] + r, q[1] + r), outline=(255, 230, 60, 255), width=3)
        label(dr, (q[0] + 16, q[1] - 34), "released grip point (piece 460)", (255, 230, 60), 18)
    if contact:
        dr.ellipse((q[0] - 30, q[1] - 30, q[0] + 30, q[1] + 30), outline=RED + (255,), width=5)
        label(dr, (40, 70), f"CONTACT: {CONTACT_N:.2f} N on the right finger (validator limit {LIMIT_N:.0f} N)", RED, 28)
        label(dr, (40, 118), "run stopped at t 479.039 s (no physics after this frame)", INK, 22, False)
    im.alpha_composite(lay)
    return im


def side_view(M, t):
    p, R = M["pad"], M["R"]
    m.geom_rgba[:] = rgba1
    m.geom_rgba[fing, 3] = 0.25
    m.geom_rgba[robot & ~fing, 3] = 0.25
    img = V_SIDE.render(p + np.array([0, 0, 0.02]) - UU * 0.01, -R[:, 1], 0.30, 30.0)
    m.geom_rgba[:] = rgba1
    im = Image.fromarray(img).convert("RGBA")
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)
    rec = np.array(OPT["recoil_direction (u,w,z)"])
    rdir = rec[0] * UU + rec[1] * WW + np.array([0, 0, rec[2]])
    a, b = V_SIDE.project(P460_REL), V_SIDE.project(P460_REL + rdir * 0.035)
    if a and b:
        arrow(dr, a, b, CYAN + (255,), 4)
        label(dr, (b[0] - 150, b[1] - 34), "recoil: back along the hole axis + up", CYAN, 16)
    a, b = V_SIDE.project(p), V_SIDE.project(p + R[:, 0] * 0.035)
    if a and b:
        dr.line((a, b), fill=(255, 255, 255, 220), width=3)
        label(dr, (b[0] + 6, b[1] - 6), "finger grooves", INK, 15, False)
    q = V_SIDE.project(M["p460"])
    if q:
        dr.ellipse((q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7), outline=(255, 230, 60, 255), width=3)
    im.alpha_composite(lay)
    return im


def ctx_view(M):
    m.geom_rgba[:] = rgba1
    look = e8 + UU * 0.10 + np.array([0, 0, 0.05])
    img = V_CTX.render(look, np.array([-0.55, -0.55, -0.62]), 0.55, 45.0)
    im = Image.fromarray(img).convert("RGBA")
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)
    q = V_CTX.project(e8)
    if q:
        label(dr, (q[0] - 60, q[1] + 16), "M08-throat", INK, 16)
    hp = V_CTX.project(M["pad"])
    if hp:
        label(dr, (hp[0] + 18, hp[1] - 30), "hand (stroke 6 pulled 20 deg sideways)", AMBER, 15)
    im.alpha_composite(lay)
    return im


def tagbox(dr, x, y, text, sz=20):
    ft_ = font(sz, True)
    tw = dr.textbbox((0, 0), text, font=ft_)[2]
    dr.rounded_rectangle((x + 10, y + 10, x + 28 + tw, y + 42), 6, fill=PANEL)
    dr.text((x + 19, y + 13), text, font=ft_, fill=INK)


def frame(t, slow, caps, contact=False):
    set_frame(t)
    M = measure()
    im = Image.new("RGBA", (W, H), BG + (255,))
    im.alpha_composite(main_view(M, t, contact), (0, Y0))
    im.alpha_composite(side_view(M, t), (MW, Y0))
    im.alpha_composite(ctx_view(M), (MW, Y0 + SH))
    dr = ImageDraw.Draw(im)
    tagbox(dr, 0, Y0, "SECTION VIEW along the finger grooves (string in front hidden)")
    tagbox(dr, MW, Y0, "SIDE VIEW along the closing axis", 17)
    tagbox(dr, MW, Y0 + SH, "CONTEXT at M08-throat", 17)
    dr.text((24, 10), "L6 release: the released string springs into the open gripper", font=font(34, True), fill=INK)
    sp = "real time" if slow <= 1.0 else f"slow motion: each recorded frame shown {slow:.0f}x longer (30 frames/s recording)"
    dr.text((24, 50), f"RECORDED MuJoCo states   t = {t:.3f} s   ({t - T_OPEN_CMD:+.2f} s from the release command)   ·   {sp}",
            font=font(19), fill=DIM)
    yb = Y0 + MH + 10
    dr.rounded_rectangle((16, yb, MW - 8, H - 12), 10, fill=PANEL)
    dr.rectangle((16, yb, 22, H - 12), fill=AMBER)
    for i, c in enumerate(caps):
        dr.text((40, yb + 16 + 44 * i), c, font=font(25, i == 0), fill=INK)
    x0 = MW + 8
    dr.rounded_rectangle((x0, yb, W - 16, H - 12), 10, fill=PANEL)
    rows = [("finger opening (each)", f"{np.mean(M['open']):.1f} mm"),
            ("string to RIGHT finger", f"{max(M['gap_r'], 0):.2f} mm"), ("string to LEFT finger", f"{max(M['gap_l'], 0):.2f} mm"),
            ("hand lifted", f"{(M['pad'] - P_REL)[2] * 1000:.1f} mm"),
            ("grip point moved (back / up)", f"{-(M['p460'] - P460_REL) @ UU * 1000:.1f} / {(M['p460'] - P460_REL)[2] * 1000:.1f} mm")]
    for i, (a, b) in enumerate(rows):
        yy = yb + 14 + 38 * i
        dr.text((x0 + 18, yy), a, font=font(19), fill=DIM)
        dr.text((W - 34, yy), b, font=font(22, True), fill=RED if (a.startswith("string to RIGHT") and M["gap_r"] < 0.6) else INK, anchor="ra")
    return np.array(im.convert("RGB"))


def card(title, lines, sub=None, table=None):
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    dr.text((80, 70), title, font=font(46, True), fill=INK)
    if sub:
        dr.text((80, 135), sub, font=font(24), fill=DIM)
    y = 200
    for ln in lines:
        col = INK
        if isinstance(ln, tuple):
            ln, col = ln
        dr.text((80, y), ln, font=font(28), fill=col)
        y += 50
    if table:
        y += 20
        xs = [80, 760, 1130, 1460]
        for j, row in enumerate(table):
            for x, cell in zip(xs, row):
                dr.text((x, y), cell, font=font(25, j == 0), fill=DIM if j == 0 else (GREEN if "15 mm" in row[0] else INK))
            y += 46
    return np.array(im)


A = OPT["A_as_run"]
B = OPT["B_roll_about_the_string"]["variants"][0]
C = {r["opening_per_finger_mm"]: r for r in OPT["C_wider_opening"]}
SEG = [
    (470.0, 477.97, 2.5, ["End of stroke 6: fed 152.4 mm through M08 (slip 0.04 mm, max pull 0.41 N) - this part passed.",
                          "The pull ran 20 deg sideways, so the finger grooves were turned 20 deg off the hole axis."], False),
    (477.97, 478.70, 6.0, ["Release: the fingers open wide (5.6 mm each). The string the fingers held (green, yellow dot)",
                           "starts to spring back as soon as the grip is gone."], False),
    (478.70, 479.04, 7.0, ["The released string recoils back along the hole axis and up - faster than the hand begins to lift.",
                           "With the grooves turned 20 deg, 20 % of that recoil goes ACROSS the gap, toward the right finger."], False),
]


def main(preview=False):
    out = HERE / "release_L6_failure.mp4"
    shots = []
    if preview:
        for i, (t0, t1, secs, caps, _) in enumerate(SEG):
            Image.fromarray(frame((t0 + t1) / 2, 6, caps)).save(HERE / f"_preview_{i}.png")
        Image.fromarray(frame(479.04, 1, ["CONTACT"], True)).save(HERE / "_preview_contact.png")
        return
    wr = imageio.get_writer(out, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=None,
                            output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart"], macro_block_size=1)
    n = 0
    intro = card("L6 release - what stopped the run",
                 ["Stroke 6 itself passed: 152.4 mm fed through M08, 46.4 mm left to the division point.",
                  "Then, 1.06 s after the release command, the validator measured 5.09 N between the RIGHT finger and the",
                  "string the fingers had just let go (limit for robot-on-loose-string contact: 1 N) and stopped the run.",
                  ("This video replays the recorded release, slowed down. Nothing is re-simulated.", DIM)],
                 sub="Panda · V-groove fingertips (Setting A) · recorded states of run _stepL_A3, 30 frames/s")
    for _ in range(int(6 * FPS)):
        wr.append_data(intro)
        n += 1
    for si, (t0, t1, secs, caps, contact) in enumerate(SEG):
        nf = int(round(secs * FPS))
        speed = (t1 - t0) / secs
        slow = 1 / speed if speed < 1 else 1
        for j in range(nf):
            t = t0 + (t1 - t0) * j / max(1, nf - 1)
            wr.append_data(frame(t, slow, caps, contact))
            n += 1
        print(f"segment {si + 1} done ({n / FPS:.1f} s)", flush=True)
        shots.append(frame((t0 + t1) / 2 if si < 2 else t1 - 0.04, slow, caps))
    last = frame(479.04, 1, ["Contact at t 479.03-479.04 s: the string reached the right finger's inner face, 23.5 mm inside",
                             "the slot. The run stopped at once - the recording ends here."], True)
    for _ in range(int(5 * FPS)):
        wr.append_data(last)
        n += 1
    shots.append(last)
    why = card("What the recording shows",
               [f"Released grip point moved {-OPT['recorded_recoil_of_released_grip_point_mm (u,w,z)'][0]:.0f} mm back along the hole axis "
                f"and {OPT['recorded_recoil_of_released_grip_point_mm (u,w,z)'][2]:.0f} mm up in 0.8 s; the hand had lifted 0.7 mm.",
                f"Share of the recoil across the finger gap: {A['recoil_share_across_gap']:.2f} -> {abs(A['max_lateral_excursion_mm']):.1f} mm sideways; "
                f"room left {A['room_left_mm (finger face - string surface)']:.2f} mm.",
                "Not a snag: the string stayed inside the open slot (open at the fingertips), was not dragged",
                "(validator drag 0.0 mm), overlap 0.004 mm. One 20 ms sample before the stop: duration unknown.",
                "After straight (0 deg) strokes the recoil runs along the grooves - L4 (+11 deg) released cleanly."],
               sub="Planner / kinematic check of release variants against the recorded recoil (no physics):",
               table=[["variant", "across the gap", "room to the finger", "planner"],
                      ["as run: 5.6 mm per finger", f"{A['recoil_share_across_gap']:.2f}", f"{A['room_left_mm (finger face - string surface)']:.1f} mm", "-"],
                      [f"roll {B['roll_deg']:.0f} deg about the string", f"{B['recoil_share_across_gap']:.2f}",
                       f"{B['room_left_mm at 5.6 mm opening']:.1f} mm", "IK + collision ok"],
                      ["open 10 mm per finger", f"{A['recoil_share_across_gap']:.2f}", f"{C[10]['room_left_mm vs recorded excursion']:.1f} mm", "no collision"],
                      ["open 15 mm per finger", f"{A['recoil_share_across_gap']:.2f}", f"{C[15]['room_left_mm vs recorded excursion']:.1f} mm", "no collision"]])
    for _ in range(int(10 * FPS)):
        wr.append_data(why)
        n += 1
    shots.append(why)
    wr.close()
    for k, im in enumerate(shots[:2] + shots[-2:], 1):
        Image.fromarray(im).save(HERE / f"screenshot_{k}.png")
    print(f"video {n / FPS:.1f} s -> {out}", flush=True)


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "preview")
