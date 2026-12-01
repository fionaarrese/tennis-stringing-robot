r"""
make_regrasp_videos.py - research videos of step A2 (push end A's tip through M08-head) from the realistic hanging-string
start, rendered only from recorded MuJoCo states (nothing is re-simulated, nothing is animated by hand).

    .venv\Scripts\python.exe research_videos\adaptive_regrasp\make_regrasp_videos.py failed      (old A2, failed regrasp)
    .venv\Scripts\python.exe research_videos\adaptive_regrasp\make_regrasp_videos.py adaptive    (A2 with the adaptive regrasp)

Two views: TOP (looking down on M08-head and the hand) and CLOSE-UP (side view along the fingers' closing direction, so
the height of the string relative to the fingertips is visible; fingertips drawn see-through). Annotations (amber): the
string as it was recorded just before the release (cyan trace), the hole, the finger-pad centre and the string point
under it. Measured on every recorded frame: tip depth in the hole, string height below the pad centre, sideways
offset, finger opening.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("SLIM_PADS", "vgroove")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "six_mains"))
sys.path.insert(0, str(ROOT / "research_videos" / "new_method"))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import hang_start_test as Hs  # noqa: E402  (two-rail TF7000, tray and guide removed, hanging-string start)
from make_a7t_regrasp_video import font, label, INK, DIM, PANEL, ACCENT, RED, GREEN, AMBER  # noqa: E402

FPS, W, H, PW, PH, Y0 = 30, 1920, 1080, 960, 720, 100
CYAN = (40, 220, 255)
TIP_LABEL = "tip inside the hole"
RES = ROOT / "six_mains" / "results"


class Rec:
    def __init__(self, rec):
        self.run = Hs.HangRun(Hs.OUT, Hs.OUT, "_media")
        self.S, self.m, self.d = self.run.S, self.run.S.model, self.run.S.data
        z = np.load(RES / rec)
        self.q, self.t = z["qpos"], z["t"]
        m = self.m
        m.vis.global_.offwidth, m.vis.global_.offheight = 2560, 1440
        names = [m.geom(g).name for g in range(m.ngeom)]
        sid = [g for g, n in enumerate(names) if n.startswith("string_g")]
        for g in sid[1:-1]:
            m.geom_rgba[g] = (0.80, 0.0, 0.42, 1.0)
        n = len(sid)
        for k in range(n - 22, n):                              # end A's 2.5 mm pieces: yellow
            m.geom_rgba[m.geom(f"string_g{k}").id] = (1.0, 0.85, 0.0, 1.0)
        self.fing = np.array([m.body(m.geom_bodyid[g]).name in ("left_finger", "right_finger") for g in range(m.ngeom)])
        self.rgba0 = m.geom_rgba.copy()
        self.hole = self.run.h["M08-head"]
        self.fj = [m.jnt_qposadr[m.joint(f"finger_joint{i}").id] for i in (1, 2)]
        self.rnd = {}
        self.S.end = "A"

    def at(self, t):
        k = min(int(np.searchsorted(self.t, t)), len(self.t) - 1)
        self.d.qpos[:] = self.q[k]
        mujoco.mj_forward(self.m, self.d)
        return float(self.t[k])

    def render(self, c, w, h, see=False):
        if (w, h) not in self.rnd:
            self.rnd[(w, h)] = mujoco.Renderer(self.m, h, w)
        r = self.rnd[(w, h)]
        if see:
            self.m.geom_rgba[self.fing, 3] = 0.3
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = c
        r.update_scene(self.d, camera=cam)
        img = r.render()
        self.m.geom_rgba[:] = self.rgba0
        g = r.scene.camera
        self._c = ((np.array(g[0].pos) + np.array(g[1].pos)) / 2, np.array(g[0].forward), np.array(g[0].up),
                   g[0].frustum_near, g[0].frustum_bottom, g[0].frustum_top, w, h)
        return img

    def project(self, p):
        pos, fwd, up, near, bot, top, w, h = self._c
        rel = np.asarray(p, float) - pos
        z = rel @ fwd
        if z <= 1e-6:
            return None
        x, y = (rel @ np.cross(fwd, up)) * near / z, (rel @ up) * near / z
        hw = 0.5 * (w / h) * (top - bot)
        return (w * (x / hw + 1) / 2, h * (1 - (y - (top + bot) / 2) / ((top - bot) / 2)) / 2)

    def vals(self):
        S, d = self.S, self.d
        pad, tip = S.pad(), S.tip()
        s, _ = S.arc_from_tip(pad)
        near = S.point_at_distance_from_tip(s)
        xm = d.site_xmat[S.arm.site].reshape(3, 3)
        off = xm.T @ (near - pad)                          # hand frame: x along the string, y closing, z down
        return {"tip_in_hole": float((tip - self.hole["entry"]) @ self.hole["dir"]) * 1000,
                "below": off[2] * 1000, "side": off[1] * 1000, "pad": pad, "near": near,
                "fingers": float(np.mean([d.qpos[j] for j in self.fj])) * 1000}

    def string_near(self, center, radius=0.06):
        p = self.S.string_points("A")
        return p[np.linalg.norm(p - center, axis=1) < radius]


def compose(R, t, speed, seg, top, close, ghost_top, ghost_close, s=1.0, title="", status=None):
    w, h, y0, pw, ph = int(W * s), int(H * s), int(Y0 * s), int(PW * s), int(PH * s)
    base = Image.new("RGB", (w, h), (10, 14, 24))
    base.paste(Image.fromarray(top), (0, y0))
    base.paste(Image.fromarray(close), (pw, y0))
    im = base.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    v = seg["vals"]
    for pts, dx in ((ghost_top, 0), (ghost_close, pw)):            # the string as recorded before the release
        if pts and len(pts) > 1:
            dr.line([(x + dx, y + y0) for x, y in pts], fill=CYAN + (230,), width=max(3, int(4 * s)))
    lab = seg.get("labels", {})
    for key, txt, off in lab.get("top", []):
        p = seg["anchors_top"].get(key)
        if p:
            label(dr, (p[0], p[1] + y0), txt, off, (0, y0, pw, y0 + ph), s)
    for key, txt, off in lab.get("close", []):
        p = seg["anchors_close"].get(key)
        if p:
            label(dr, (p[0] + pw, p[1] + y0), txt, off, (pw, y0, 2 * pw, y0 + ph), s)
    ft = font(21 * s, True)
    for x, tag in ((0, "TOP VIEW of M08-head"), (pw, "CLOSE-UP from the side (fingertips see-through)")):
        tw = dr.textbbox((0, 0), tag, font=ft)[2]
        dr.rounded_rectangle((x + 14 * s, y0 + 12 * s, x + 34 * s + tw, y0 + 46 * s), int(6 * s), fill=PANEL)
        dr.text((x + 24 * s, y0 + 14 * s), tag, font=ft, fill=INK)
    dr.text((28 * s, 14 * s), title, font=font(36 * s, True), fill=INK)
    dr.text((28 * s, 60 * s), "Franka Panda · Wilson Blade 98 v3 · TF7000 (two-rail model) · string hanging, no tray · 0.5 ms",
            font=font(22 * s), fill=DIM)
    if status:
        txt, col = status
        dr.rounded_rectangle((1150 * s, 18 * s, 1340 * s, 68 * s), int(8 * s), fill=col + (240,))
        dr.text((1245 * s, 43 * s), txt, font=font(26 * s, True), fill=(255, 255, 255), anchor="mm")
    bx = w - 28 * s - 470 * s
    dr.rounded_rectangle((bx, 12 * s, w - 28 * s, 88 * s), int(10 * s), fill=PANEL)
    dr.ellipse((bx + 16 * s, 26 * s, bx + 32 * s, 42 * s), fill=GREEN)
    dr.text((bx + 42 * s, 18 * s), "RECORDED MuJoCo SIMULATION", font=font(23 * s, True), fill=INK)
    spd = "hold (last recorded frame)" if speed == 0 else (f"playback {speed:.1f}×" if speed >= 1 else f"slow motion {speed:.2f}×")
    dr.text((bx + 16 * s, 52 * s), f"{spd}   ·   t = {t:.2f} s", font=font(21 * s), fill=DIM)
    yb = y0 + ph + 14 * s
    cw = 1250 * s
    dr.rounded_rectangle((24 * s, yb, 24 * s + cw, yb + 130 * s), int(10 * s), fill=PANEL)
    dr.rectangle((24 * s, yb, 30 * s, yb + 130 * s), fill=RED if seg.get("fail") else ACCENT)
    for i, c in enumerate(seg["cap"]):
        dr.text((48 * s, yb + 16 * s + 50 * s * i), c, font=font(27 * s), fill=INK)
    mx = 24 * s + cw + 18 * s
    dr.rounded_rectangle((mx, yb, w - 24 * s, yb + 196 * s), int(10 * s), fill=PANEL)
    rows = [(TIP_LABEL, f"{v['tip_in_hole']:.1f} mm"), ("string below the pad centre", f"{v['below']:.1f} mm"),
            ("string to the side", f"{v['side']:+.1f} mm"), ("finger opening (each)", f"{v['fingers']:.2f} mm")]
    for i, (a, b) in enumerate(rows):
        cx, cy = mx + 16 * s + (i % 2) * 300 * s, yb + 14 * s + (i // 2) * 80 * s
        dr.text((cx, cy), a, font=font(19 * s), fill=DIM)
        dr.text((cx, cy + 24 * s), b, font=font(26 * s, True), fill=INK)
    dr.text((24 * s, h - 34 * s), "amber = annotation  ·  cyan = the string as recorded just before the release  ·  "
            "values measured on recorded frames  ·  slow motion repeats frames (30 frames/s recording)",
            font=font(18 * s), fill=DIM)
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def make(R, segments, ghost_t, out_name, shot_name, shot_t, title, status_fn, cam_top, cam_close):
    R.at(ghost_t)
    g = R.S.string_points("A")[::-1]                        # from end A's tip
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))])
    ghost = g[arc < 0.09].copy()                             # end A's last 90 mm only (one continuous piece)

    def frame(t, speed, sg, s=1.0):
        pw, ph = int(PW * s), int(PH * s)
        v = R.vals()
        top = R.render(cam_top, pw, ph)
        gt = [p for p in (R.project(x) for x in ghost) if p]
        at = {"hole": R.project(R.hole["entry"]), "pad": R.project(v["pad"]), "near": R.project(v["near"])}
        close = R.render(cam_close, pw, ph, see=True)
        gc = [p for p in (R.project(x) for x in ghost) if p]
        ac = {"hole": R.project(R.hole["entry"]), "pad": R.project(v["pad"]), "near": R.project(v["near"])}
        seg = dict(sg, vals=v, anchors_top=at, anchors_close=ac)
        return compose(R, t, speed, seg, top, close, gt if t > ghost_t + 0.01 else None,
                       gc if t > ghost_t + 0.01 else None, s, title, status_fn(sg))

    w = imageio.get_writer(HERE / out_name, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=None,
                           output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart"], macro_block_size=1)
    n = 0
    for sg in segments:
        k = int(round(sg["secs"] * FPS))
        speed = (sg["t1"] - sg["t0"]) / sg["secs"]
        for j in range(k):
            t = R.at(sg["t0"] + (sg["t1"] - sg["t0"]) * j / max(1, k - 1))
            w.append_data(frame(t, speed, sg))
            n += 1
    w.close()
    for name, tt, sg in shot_t:
        t = R.at(tt)
        Image.fromarray(frame(t, 0, sg, s=4 / 3)).save(HERE / name)
    print(f"{out_name}: {n / FPS:.1f} s", flush=True)


def failed():
    R = Rec("six_recording_hang_start.npz")
    look = R.hole["entry"] + np.array([0.0, -0.012, 0.0])
    cam_top = (look, 0.09, 90, -88)
    cam_close = (look + np.array([0.0, -0.002, -0.001]), 0.055, 0, -6)      # looking along the closing axis (world x)
    L = {"top": [("hole", "hole M08-head", (60, 120)), ("pad", "finger-pad centre", (-360, -140))],
         "close": [("pad", "finger-pad centre", (-380, -150)), ("near", "string under the pads", (60, 120))]}
    segs = [
        dict(t0=65.4, t1=70.0, secs=4.0, labels=L, cap=["A2: the Panda pushes end A's tip into M08-head (one 31.7 mm stroke):",
                                                           "the tip goes 11 mm into the hole, no slip in the grip."]),
        dict(t0=70.0, t1=70.6, secs=4.5, labels=L, cap=["The fingers open (release). Behind the grip the string hangs down,",
                                                           "so it springs ~1 mm downward at once (cyan: its position before)."]),
        dict(t0=70.6, t1=71.367, secs=6.0, labels=L, fail=True,
             cap=["The open hand slides 14 mm back along the string. There the string sags:",
                  "it ends 3.7 mm BELOW the pad centre - lower than the fingertips (~3 mm)."]),
        dict(t0=71.367, t1=71.367, secs=3.0, labels=L, fail=True,
             cap=["The fingers then close above the string: 0 N on both fingers (run log) - the regrasp fails.",
                  "The recording ends here; the 0.5 s closing itself was not saved. The tip stayed 11.4 mm in."]),
    ]
    make(R, segs, 70.367, "video_A2_failed_regrasp.mp4",
         "screenshot_A2_failed_regrasp.png", [("screenshot_A2_failed_regrasp.png", 71.367, segs[3])],
         "Step A2, old regrasp: the fingers miss the hanging string",
         lambda sg: ("FAILED", RED) if sg.get("fail") else None, cam_top, cam_close)


if __name__ == "__main__":
    {"failed": failed}[sys.argv[1]]()
