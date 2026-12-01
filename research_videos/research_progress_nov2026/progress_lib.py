r"""
progress_lib.py - shared rendering helpers for the research-progress media (2026-11). Renders ONLY recorded MuJoCo
states (six_mains/results/six_recording_*.npz); nothing is simulated. Colours: end A's side yellow, the active loop
(M07-throat .. M08-throat) cyan, end B's side magenta (end B's last 50 mm orange), clamp A orange, clamp B green.
"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "six_mains"))
import step_L_test as SL  # noqa: E402

RES = ROOT / "six_mains" / "results"
INK, DIM, BG, PANEL, PANEL2 = (236, 239, 245), (150, 158, 176), (11, 14, 21), (25, 29, 39), (34, 39, 52)
YELLOW, CYAN, MAGENTA, ORANGE, CLAMPA, CLAMPB = (255, 214, 0), (40, 220, 255), (232, 64, 172), (255, 140, 30), (255, 120, 40), (70, 225, 120)
GREEN, RED, AMBER, BLUE, GREY, LIME = (90, 220, 120), (255, 82, 72), (255, 184, 40), (90, 160, 255), (170, 176, 190), (150, 255, 120)
TARGET_FROM_A, A0_M08H, NEED = 1.635, 0.6704, 965.0

# recordings (all from the same scene; which run each one is, is stated on every frame)
RECS = {
    "A2": ("six_recording_pull_through.npz", "validated chain: A2 (pull-through run, checkpoint after_A2)"),
    "TR": ("six_recording_transition_A11.npz", "validated chain: A4P-A11 (transition run, checkpoints after_A4P..A11)"),
    "SL": ("six_recording_stepL_A.npz", "validated chain: K1A-L5 (checkpoints after_K1A..after_L5; Setting A from L4)"),
    "L6": ("six_recording_stepL_A3.npz", "L6 attempt 3: separate run from after_L5 - stroke passed, step NOT passed"),
    "A4": ("six_recording_stepL_A4.npz", "validated chain: L6 rerun from after_L5 with 15 mm release -> after_L6; then L7 (stopped)"),
    "A5": ("six_recording_stepL_A5.npz", "validated chain: ... after_L5 -> L6 (checkpoint after_L6) -> L7 + LC (run from after_L6 with pre-settling)"),
}


def font(sz, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf", max(6, int(sz)))


run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_media")
S, m, d = run.S, run.S.model, run.S.data
S.end = "A"
m.vis.global_.offwidth, m.vis.global_.offheight = 2560, 1440
H8 = run.h
E8, UU, WW = run._throat_frame()
SG = np.array([m.geom(f"string_g{i}").id for i in range(S.n)])
FING = np.array([m.body(m.geom_bodyid[g]).name in ("left_finger", "right_finger") for g in range(m.ngeom)])
ROBOT = np.array([m.geom_bodyid[g] in S.robot for g in range(m.ngeom)])
CLA = np.array([m.body(m.geom_bodyid[g]).name.startswith("tf7000_clampA") for g in range(m.ngeom)])
CLB = np.array([m.body(m.geom_bodyid[g]).name.startswith("tf7000_clampB") for g in range(m.ngeom)])
RGBA0 = m.geom_rgba.copy()
RGBA0[CLA] = (1.0, 0.47, 0.16, 1.0)
RGBA0[CLB] = (0.27, 0.88, 0.47, 1.0)
JAWB = [m.body("tf7000_clampB_jaw0").id, m.body("tf7000_clampB_jaw1").id]
JAWA = [m.body("tf7000_clampA_jaw0").id, m.body("tf7000_clampA_jaw1").id]
_LOADED = {}
CUR = {"rec": None, "t": None}


def rec(key):
    if key not in _LOADED:
        z = np.load(RES / RECS[key][0])
        _LOADED[key] = (z["qpos"], z["t"])
    return _LOADED[key]


def at(key, t):
    Q, T = rec(key)
    k = min(int(np.searchsorted(T, t - 1e-6)), len(T) - 1)
    d.qpos[:] = Q[k]
    mujoco.mj_kinematics(m, d)
    CUR.update(rec=key, t=float(T[k]))
    return float(T[k])


def state():
    """Measured on the current frame."""
    pts = S.string_points("A")                                   # from end B
    arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    L = arcB[-1]
    a = {n: run.at_hole_from_A(n) for n in ("M08-head", "M08-throat", "M07-throat")}
    t = CUR["t"]
    v = {"pts": pts, "arcB": arcB, "L": L, "a8h": a["M08-head"], "a8t": a["M08-throat"], "a7t": a["M07-throat"],
         "pad": S.pad().copy(), "R": d.site_xmat[S.arm.site].reshape(3, 3).copy(), "t": t}
    v["looped"] = t is not None and t >= 218.7                  # clamp A on the tip: the loop scheme applies
    v["fed"] = max(0.0, (v["a8h"] - A0_M08H) * 1000) if t is not None and t >= 272.0 else 0.0
    v["loop"] = abs(v["a8t"] - v["a7t"]) * 1000 if v["looped"] else None
    v["target_pt"] = pts[int(np.argmin(abs(arcB - (L - TARGET_FROM_A))))]
    v["jB"] = (d.xpos[JAWB[0]] + d.xpos[JAWB[1]]) / 2
    v["jA"] = (d.xpos[JAWA[0]] + d.xpos[JAWA[1]]) / 2
    return v


def colour_string(v):
    """Per-piece colours by where the piece is now (arc from end A)."""
    pts, arcB, L = v["pts"], v["arcB"], v["L"]
    mid = (arcB[:-1] + arcB[1:]) / 2
    aA = L - mid[:len(SG)]
    col = np.tile([0.91, 0.25, 0.67, 1.0], (len(SG), 1))      # end B's side
    if v["looped"]:
        col[aA <= v["a8h"] + 0.002] = (1.0, 0.84, 0.0, 1.0)    # end A's side (end A .. M08-head)
        col[(aA >= v["a7t"] - 0.003) & (aA <= v["a8t"] + 0.003)] = (0.16, 0.86, 1.0, 1.0)
    else:
        col[aA <= max(v["a8h"], 0.03)] = (1.0, 0.84, 0.0, 1.0)
    col[aA >= L - 0.05] = (1.0, 0.55, 0.12, 1.0)               # end B's last 50 mm
    m.geom_rgba[:] = RGBA0
    m.geom_rgba[SG] = col


class View:
    def __init__(self, w, h):
        self.w, self.h = int(w), int(h)
        key = (self.w, self.h)
        if key not in _REN:
            _REN[key] = mujoco.Renderer(m, self.h, self.w)
        self.r = _REN[key]

    def render(self, cam, fovy=45.0, see=False, hide=None):
        look, dist, az, el = cam
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = look
        c.distance, c.azimuth, c.elevation = dist, az, el
        keep = m.geom_rgba.copy()
        if see:
            m.geom_rgba[ROBOT, 3] = 0.25
        if hide is not None:
            m.geom_rgba[hide, 3] = 0.0
        m.vis.global_.fovy = fovy
        self.r.update_scene(d, camera=c)
        img = self.r.render()
        m.geom_rgba[:] = keep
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


_REN = {}


def cam_dir(look, fwd, dist):
    fwd = np.asarray(fwd, float) / np.linalg.norm(fwd)
    return (tuple(look), dist, math.degrees(math.atan2(fwd[1], fwd[0])), math.degrees(math.asin(float(np.clip(fwd[2], -1, 1)))))


# fixed cameras (lookat, distance, azimuth, elevation)
WIDE = ((-0.05, 0.05, 0.86), 1.38, 215, -20)
RACKET = ((0.0, 0.0, 1.0), 0.78, 215, -38)
TOP = ((0.0, 0.0, 1.04), 0.80, 90, -89)
ANGLED = ((0.35, -0.35, 0.55), 1.9, 200, -14)
HEAD = ((0.0, -0.20, 1.04), 0.36, -60, -30)
HEADTOP = ((0.0, -0.17, 1.045), 0.24, 90, -80)
UNDER = ((-0.005, -0.15, 1.03), 0.22, 200, 15)
THROAT = ((0.03, 0.24, 1.04), 0.55, 120, -35)
THROATTOP = ((0.02, 0.26, 1.05), 0.34, 90, -80)
SIDE = ((0.0, 0.42, 1.09), 0.62, 0, -4)
LOOPSIDE = ((0.0, 0.40, 1.12), 0.80, 0, -6)


def close_cam(v, dist=0.24):
    p = v["pad"]
    g = H8["M08-throat"]["entry"] + np.array([0, 0.012, 0])
    la = g + 0.5 * np.clip(p - g, [-0.1, -0.05, -0.02], [0.1, 0.18, 0.12])
    return (tuple(la), dist, 20, -18)


def arrow(dr, a, b, col, w, head=16):
    dr.line((a, b), fill=col, width=int(w))
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    for da in (2.6, -2.6):
        dr.line((b, (b[0] + head * math.cos(ang + da), b[1] + head * math.sin(ang + da))), fill=col, width=int(w))


def world_arrow(dr, V, p, u, length, col, w, head=16):
    a, b = V.project(p), V.project(np.asarray(p) + np.asarray(u) * length)
    if a and b and 0 <= a[0] <= V.w and 0 <= a[1] <= V.h:
        arrow(dr, a, b, col, w, head)
        return b
    return None


def dashed(dr, xy, col, width, dash=12):
    for a, b in zip(xy[:-1], xy[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(L / dash))
        for i in range(0, n, 2):
            u0, u1 = i / n, min(1, (i + 1) / n)
            dr.line((a[0] + (b[0] - a[0]) * u0, a[1] + (b[1] - a[1]) * u0,
                     a[0] + (b[0] - a[0]) * u1, a[1] + (b[1] - a[1]) * u1), fill=col, width=int(width))


def label(dr, V, p, text, off, col=INK, s=1.0, sz=20):
    """Leader line from the projected point p to a text box at p + off (px)."""
    q = V.project(p)
    if q is None:
        return
    x, y = q[0] + off[0] * s, q[1] + off[1] * s
    x = min(max(x, 6 * s), V.w - 10 * s)
    y = min(max(y, 6 * s), V.h - 34 * s)
    ft = font(sz * s, True)
    bb = dr.textbbox((x, y), text, font=ft)
    if bb[2] > V.w - 6 * s:
        x -= bb[2] - (V.w - 6 * s)
        bb = dr.textbbox((x, y), text, font=ft)
    cx = min(max(q[0], bb[0]), bb[2])
    cy = bb[3] if q[1] > bb[3] else bb[1]
    dr.line((q, (cx, cy)), fill=col + (230,), width=max(1, int(2 * s)))
    dr.ellipse((q[0] - 4 * s, q[1] - 4 * s, q[0] + 4 * s, q[1] + 4 * s), fill=col + (255,))
    dr.rounded_rectangle((bb[0] - 7 * s, bb[1] - 5 * s, bb[2] + 7 * s, bb[3] + 5 * s), int(5 * s), fill=(8, 10, 16, 215))
    dr.text((x, y), text, font=ft, fill=col)


def textbox(dr, xy, text, col=INK, sz=20, s=1.0, bold=True, bg=(8, 10, 16, 215)):
    ft = font(sz * s, bold)
    bb = dr.textbbox(xy, text, font=ft)
    dr.rounded_rectangle((bb[0] - 7 * s, bb[1] - 5 * s, bb[2] + 7 * s, bb[3] + 5 * s), int(5 * s), fill=bg)
    dr.text(xy, text, font=ft, fill=col)
    return bb


def motion(key, t, dt=0.3):
    """Real motion between recorded frames: string at M08-throat and M08-head, and the hand."""
    pts0 = S.string_points("A").copy()
    pad0 = S.pad().copy()
    i_t = int(np.argmin(np.linalg.norm(pts0 - H8["M08-throat"]["entry"], axis=1)))
    i_h = int(np.argmin(np.linalg.norm(pts0 - H8["M08-head"]["entry"], axis=1)))
    at(key, t + dt)
    pts1, pad1, t1 = S.string_points("A").copy(), S.pad().copy(), CUR["t"]
    at(key, t)
    span = max(t1 - CUR["t"], 1e-3)
    out = {}
    for k, i, p in (("throat", i_t, pts0[i_t]), ("head", i_h, pts0[i_h]), ("hand", None, pad0)):
        dd = (pts1[i] - pts0[i]) if i is not None else (pad1 - pad0)
        out[k] = (p, dd / max(np.linalg.norm(dd), 1e-9), float(np.linalg.norm(dd)) / span * 1000)
    return out


def finger_vs_string(v):
    """Hand x (groove line) vs the string leaving the grip toward M08-throat (deg); None if not holding near M08."""
    pts = v["pts"][::-1]
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    k = int(np.argmin(np.linalg.norm(pts - v["pad"], axis=1)))
    if np.linalg.norm(pts[k] - v["pad"]) > 0.006:
        return None
    a_g, a_h = arc[k], v["a8t"]
    if a_h - a_g < 0.016:
        return None
    q = np.array([np.interp(a_g + 0.008, arc, pts[:, i]) for i in range(3)])
    r = np.array([np.interp(a_h, arc, pts[:, i]) for i in range(3)])
    sdir = (q - r) / np.linalg.norm(q - r)
    x = v["R"][:, 0]
    return {"x": x, "s": sdir, "ang": math.degrees(math.acos(abs(float(np.clip(x @ sdir, -1, 1)))))}
