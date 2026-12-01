"""
make_old_method_videos.py - paper videos of the OLD six-main method (reserve in the middle of the string),
rendered only from recorded MuJoCo states (nothing is re-simulated, nothing is animated by hand).

Sources (read only):
  six_mains/results/six_recording_run10.npz                 B1-A9   (5 mm string; frames before A10 only)
  six_mains/results/six_recording_run11_finetip_B13fail.npz A10-B13 (2.5 mm pieces in the last 55 mm at end A)
  six_mains/results/six_log_run11_finetip_B13fail.json      step times, B13 failure text and numbers
Each frame is drawn with the string model it was simulated with. The yellow marks on the string are a paint
colour on recorded string pieces (they move only because the recorded string moves). Numbers in the captions
(lengths along the string, string ahead of the fingers) are measured on each recorded frame.

    .venv\\Scripts\\python.exe research_videos\\old_method\\make_old_method_videos.py [--stills]

Outputs in research_videos/old_method/: video1_previous_method_M09_drawn_back.mp4, video2_B13_failure.mp4,
video3_overall_old_simulation.mp4, screenshot_*.png (2560 x 1440).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("SLIM_PADS", "vgroove")
os.environ.setdefault("FINE_PIECES", "11")
os.environ.setdefault("DT_MS", "0.5")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "six_mains"))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import six_run_fine as F  # noqa: E402  (string model patches; FT.S5 = the 5 mm model)
from six_run_fine import FT  # noqa: E402
from scene_fc import ZR, hole_world  # noqa: E402

OUT = Path(__file__).resolve().parent
RES = ROOT / "six_mains" / "results"
FPS = 30
VW, VH = 1920, 1080
SW, SH = 2560, 1440
try:
    F_T, F_M, F_S = (ImageFont.truetype("arialbd.ttf", 42), ImageFont.truetype("arial.ttf", 30),
                     ImageFont.truetype("arial.ttf", 24))
except OSError:
    F_T = F_M = F_S = ImageFont.load_default()

FOOT = ("MuJoCo physics, recorded states (string colour darkened for visibility). Simplified string: rigid 5 mm "
        "pieces + bending springs (2.5 mm near end A from step A10); no tension.")
H = {n: hole_world(n) for n in ("M07-head", "M08-head", "M09-head", "M10-head", "M07-throat", "M08-throat",
                                "M09-throat", "M10-throat")}
HEADC = (H["M08-head"]["entry"] + H["M09-head"]["entry"]) / 2
BRIDGE_B = (H["M09-throat"]["entry"] + H["M10-throat"]["entry"]) / 2
CENTER = np.array([0.0, 0.0, ZR])
OUTDIR = -H["M08-head"]["dir"]                       # from the head out over the tray


def cam(lookat, distance, azimuth, elevation):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c


# cameras: (lookat, distance, azimuth, elevation)
CAM_WIDE = (CENTER + OUTDIR * 0.45 + [0, 0, -0.05], 2.3, 205, -38)       # robot, racket, machine, tray
CAM_RACKET_TRAY = (CENTER + OUTDIR * 0.45, 1.75, 180, -68)               # racket + reserve on the tray
CAM_TOP_PORTRAIT = (CENTER + OUTDIR * 0.52, 1.75, 90, -89)              # same, top view for a half-width pane
CAM_M09_M10 = ((H["M09-head"]["entry"] + H["M10-throat"]["entry"]) / 2, 0.55, 180, -55)
CAM_BRIDGE_B = (BRIDGE_B + [0.0, 0.0, 0.0], 0.13, 300, -42)
CAM_RESERVE = (CENTER + OUTDIR * 0.55, 1.05, 180, -70)


class Scene:
    """Recorded frames of both runs, the matching models, and measurements on each frame."""

    def __init__(self):
        self.R = F.SixRunFine(F.OUT, F.OUT, "_media")             # fine-tip model (+ helpers); nothing is run
        self.R.set_side("B")
        self.S, self.m = self.R.S, self.R.S.model
        self.S5, self.m5 = FT.S5, FT.S5.model
        z10 = np.load(RES / "six_recording_run10.npz")
        z11 = np.load(RES / "six_recording_run11_finetip_B13fail.npz")
        self.log = json.loads((RES / "six_log_run11_finetip_B13fail.json").read_text())
        self.sp = {s["step"]: (s["t_start"], s["t_end"]) for s in self.log["steps"]}
        self.t_switch = self.sp["A10"][0]
        k = int(np.searchsorted(z10["t"], self.t_switch, side="right"))
        self.parts = [(z10["qpos"][:k], z10["t"][:k], self.S5), (z11["qpos"], z11["t"], self.S)]
        assert self.m.nq == z11["qpos"].shape[1] and self.m5.nq == z10["qpos"].shape[1]
        self.t_end = float(z11["t"][-1])
        for mm in (self.m, self.m5):
            mm.vis.global_.offwidth, mm.vis.global_.offheight = SW, SH
            mm.vis.quality.shadowsize = 8192
        for mm in (self.m, self.m5):                    # string drawn darker than in the run (visibility only)
            ids = [g for g in range(mm.ngeom) if mm.geom(g).name.startswith("string_g")]
            for g in ids[1:-1]:
                mm.geom_rgba[g] = (0.80, 0.0, 0.42, 1.0)
        self.rgba0 = self.m.geom_rgba.copy()
        self.rnd = {}
        self.cur = None
        self.opt = mujoco.MjvOption()

    def at(self, t):
        q, ts, sim = self.parts[0] if t < self.t_switch else self.parts[1]
        k = min(int(np.searchsorted(ts, t)), len(ts) - 1)
        sim.data.qpos[:] = q[k]
        mujoco.mj_forward(sim.model, sim.data)
        self.cur = sim
        return float(ts[k])

    def render(self, c, w=VW, h=VH):
        key = (id(self.cur.model), w, h)
        if key not in self.rnd:
            self.rnd[key] = mujoco.Renderer(self.cur.model, h, w)
        r = self.rnd[key]
        r.update_scene(self.cur.data, camera=cam(*c), scene_option=self.opt)
        return r.render()

    # ---- measurements on the current frame (fine model, run 11 frames only) ----------------------------------
    def hole_arc(self, hole):
        return self.S.arc_from_A(H[hole]["entry"])[0] * 1000

    def loop_mm(self):
        return self.R.all_loops().get("throat_loop_M09_M10", {}).get("length_mm")

    def lead_mm(self):
        """String ahead of the finger pads (end B)."""
        return self.S.arc_from_tip(self.S.pad())[0] * 1000

    def paint(self, arcs_from_A_mm, rgba=(1.0, 0.85, 0.0, 1.0), width_pieces=5):
        """Paint the fine-model string pieces at these distances from end A (in the recorded state at B13 start)."""
        m = self.m
        segs = self.S.segs                                   # piece 0 = end B
        centre_from_A = (segs.sum() - (np.cumsum(segs) - segs / 2)) * 1000
        for a in arcs_from_A_mm:
            j = int(np.argmin(np.abs(centre_from_A - a)))
            for k in range(j - width_pieces // 2, j + width_pieces // 2 + 1):
                m.geom_rgba[m.geom(f"string_g{k}").id] = rgba


# ---- captions ---------------------------------------------------------------------------------------------------
def box(dr, xy, lines, align="left", fill=(10, 14, 20, 200), pad=14):
    ws = [dr.textbbox((0, 0), t, font=f)[2] for t, f, *_ in lines]
    hs = [dr.textbbox((0, 0), t, font=f)[3] + 8 for t, f, *_ in lines]
    w, h = max(ws) + 2 * pad, sum(hs) + 2 * pad
    x, y = xy
    if align == "right":
        x -= w
    dr.rounded_rectangle((x, y, x + w, y + h), 12, fill=fill)
    yy = y + pad
    for (t, f, *col), hh in zip(lines, hs):
        dr.text((x + pad, yy), t, font=f, fill=tuple(col[0]) if col else (245, 245, 245))
        yy += hh


def caption(img, title, sub=None, right=None, failed=False, foot=FOOT, extra=None):
    im = Image.fromarray(img).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    s = im.size[0] / VW
    fT, fM, fS = [ImageFont.truetype(n, int(z * s)) for n, z in (("arialbd.ttf", 42), ("arial.ttf", 30), ("arial.ttf", 24))]
    box(dr, (int(28 * s), int(28 * s)), [(title, fT)] + ([(x, fM) for x in ([sub] if isinstance(sub, str) else sub or [])]))
    if failed:
        box(dr, (im.size[0] - int(28 * s), int(28 * s)), [("FAILED EXPERIMENT", fT, (255, 255, 255))], align="right",
            fill=(190, 25, 25, 230))
    if right:
        y0 = int((120 if failed else 28) * s)
        box(dr, (im.size[0] - int(28 * s), y0), [(x, fM) for x in right], align="right")
    if extra:
        box(dr, (int(28 * s), im.size[1] - int(200 * s)), [(x, fM) for x in extra])
    box(dr, (int(28 * s), im.size[1] - int(70 * s)), [(foot, fS)])
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def side_by_side(a, b):
    return np.concatenate([a, b], axis=1)


def writer(name):
    return imageio.get_writer(OUT / name, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=9,
                              macro_block_size=1)


def segment(sc, w, t0, t1, secs, frame_fn):
    n = max(2, int(round(secs * FPS)))
    for i in range(n):
        t = sc.at(t0 + (t1 - t0) * i / (n - 1))
        w.append_data(frame_fn(t, (t1 - t0) / secs))
    return n


# ---- video 1: the previous method - M10 is fed by drawing M09 backward ------------------------------------------
def video1(sc):
    a, b = sc.sp["B13"]
    sc.at(a + 0.01)
    a09h, a09t = sc.hole_arc("M09-head"), sc.hole_arc("M09-throat")
    a10t0, a09h0 = sc.hole_arc("M10-throat"), a09h
    loop0 = sc.loop_mm()
    sc.paint(np.linspace(a09h + 40, a09t - 40, 4))                        # 4 marks on the installed M09 string
    sc.paint(np.linspace(a09h - 500, a09h - 100, 3), rgba=(0.1, 0.9, 1.0, 1.0))   # 3 marks on the reserve near M09-head
    w = writer("video1_previous_method_M09_drawn_back.mp4")

    def frame(t, speed):
        through10 = a10t0 - sc.hole_arc("M10-throat")
        slid09 = a09h0 - sc.hole_arc("M09-head")
        loop = sc.loop_mm()
        right = [f"pulled into M10:            {through10:5.0f} mm",
                 f"M09 string drawn back:   {slid09:5.0f} mm",
                 f"M09-M10 outside loop:    {loop:5.0f} mm (start {loop0:.0f})"]
        left = sc.render(CAM_TOP_PORTRAIT, VW // 2, VH)
        rt = sc.render(CAM_M09_M10, VW // 2, VH)
        return caption(side_by_side(left, rt), "Old method, step B13: pulling end B across M10",
                       ["New string is dragged BACKWARD through the",
                        "installed M09 string (yellow marks)",
                        f"shown {speed:.0f}x faster   (t = {t:.0f} s)"], right=right,
                       extra=["left: racket + unused reserve on the tray (cyan marks)   right: M09 and M10 from above"])

    n = segment(sc, w, a, b, 19.0, frame)
    for _ in range(int(1.5 * FPS)):
        w.append_data(frame(sc.at(b), 1)); n += 1
    w.close()
    sc.m.geom_rgba[:] = sc.rgba0                                         # paint off again
    return n / FPS


# ---- video 2: the B13 failure -----------------------------------------------------------------------------------
def video2(sc):
    a, b = sc.sp["B13"]
    det = [s for s in sc.log["steps"] if s["step"] == "B13"][0]
    g = det["grip_during_pull"]
    w = writer("video2_B13_failure.mp4")
    sc.at(a + 0.01)
    loop0 = sc.loop_mm()

    def make(t_mid, title, subs):
        def frame(t, speed):
            loop, lead = sc.loop_mm(), sc.lead_mm()
            right = [f"M09-M10 outside loop:  {loop:5.1f} mm (start {loop0:.0f})",
                     f"string ahead of fingers: {lead:4.1f} mm"]
            left = sc.render(CAM_BRIDGE_B, VW // 2, VH)
            pad = sc.S.pad()
            rt = sc.render((pad, 0.05, 330, -25), VW // 2, VH)
            return caption(side_by_side(left, rt), title, subs + [f"shown {speed:.1f}x faster   (t = {t:.1f} s)"],
                           right=right, failed=True,
                           extra=["left: throat bridge between M09 and M10 (loop)   right: Panda fingertips on end B"])
        return frame

    n = segment(sc, w, a, 410.0, 5.0, make(0, "B13: the loop is used up first",
                                           ["String comes more easily from the loose", "outside loop than through M09"]))
    n += segment(sc, w, 410.0, 418.0, 5.0, make(0, "B13: the loop is pulled tight around the frame",
                                                 ["The reserve stops feeding; pulling gets hard",
                                                  f"(recorded peak pull force {g['max_pull_N']:.0f} N)"]))
    n += segment(sc, w, 418.0, b, 4.5, make(0, "B13: the string slides out of the grip",
                                            ["Only 4.6 mm of string was ahead of the", "fingers; it slid about 3 mm"]))
    fr = make(0, "B13 FAILED: string no longer held by the fingers",
              ["Only 1.6 mm of string left ahead of the pads;", "the run stopped here (last recorded state)"])
    for _ in range(int(2.5 * FPS)):
        w.append_data(fr(sc.at(b), 1)); n += 1
    w.close()
    return n / FPS


# ---- video 3: the whole old simulation --------------------------------------------------------------------------
def video3(sc):
    w = writer("video3_overall_old_simulation.mp4")
    n = 0
    labels = ["Franka Panda + slim gripper", "Wilson Blade 98 v3 (16x19) on a Tecnifibre TF7000",
              "Unused string reserve: a 3.3 m loop on the tray, held in the MIDDLE of the string"]
    for i in range(int(4.0 * FPS)):
        sc.at(0.0)
        c = list(CAM_WIDE)
        c[2] = 185 + 50 * i / (4.0 * FPS - 1)
        w.append_data(caption(sc.render(tuple(c)), "Old six-main simulation: the set-up", labels))
        n += 1
    steps = [("B1", "B3", "End B into M09-head; clamp B holds it"), ("A1", "A9", "M08 strung with end A"),
             ("A10", "A16", "M07 strung (clamp-on-M07 method)"), ("B4", "B12", "M09 strung; end B into M10"),
             ("B13", "B13", "M10 pull: FAILED (the string slipped out of the grip)")]
    for s0, s1, txt in steps:
        t0, t1 = sc.sp[s0][0], sc.sp[s1][1]
        secs = {"B13": 2.0}.get(s0, 1.7)

        def frame(t, speed, txt=txt, s0=s0):
            return caption(sc.render(CAM_RACKET_TRAY), "Old method: the string is drawn from the reserve in the middle",
                           [txt, f"shown {speed:.0f}x faster   (t = {t:.0f} s)"], failed=(s0 == "B13"))
        n += segment(sc, w, t0, t1, secs, frame)
    for _ in range(int(1.5 * FPS)):
        w.append_data(caption(sc.render(CAM_RACKET_TRAY), "Old method stopped at step B13",
                              ["4 of 6 mains strung (M07, M08, M09; M10 failed)"], failed=True)); n += 1
    w.close()
    return n / FPS


def screenshots(sc):
    a, b = sc.sp["B13"]
    shots = [
        ("screenshot_setup_overview.png", 0.0, CAM_WIDE, "Simulation set-up (old method)",
         ["Franka Panda + slim gripper, Wilson Blade 98 v3 on the TF7000, 3.3 m string with the reserve on the tray"], False),
        ("screenshot_B13_start_racket_reserve.png", a + 0.01, CAM_RACKET_TRAY, "Before B13: four mains, reserve on the tray",
         ["The unused string lies in the middle of the string, between M08-head and M09-head"], False),
        ("screenshot_B13_start_loop.png", a + 0.01, CAM_BRIDGE_B, "Before B13: M09-M10 outside loop (149 mm)", [], False),
        ("screenshot_B13_end_loop_tight.png", b, CAM_BRIDGE_B, "End of B13: the loop is pulled tight (35 mm)", [], True),
        ("screenshot_B13_end_grip.png", b, None, "End of B13: end B slides out of the fingertips",
         ["1.6 mm of string left ahead of the finger pads"], True),
    ]
    for name, t, c, title, sub, failed in shots:
        sc.at(t)
        if c is None:
            c = (sc.S.pad(), 0.05, 330, -25)
        img = sc.render(c, SW, SH)
        Image.fromarray(caption(img, title, sub, failed=failed)).save(OUT / name)
        Image.fromarray(img).save(OUT / ("raw_" + name))          # without captions, for figure layouts
        print("saved", name, flush=True)


def stills(sc):
    for nm, t, c in [("wide", 0.0, CAM_WIDE), ("racket_tray", sc.sp["B13"][0], CAM_RACKET_TRAY),
                     ("m09m10", sc.sp["B13"][0], CAM_M09_M10), ("bridge", sc.sp["B13"][1], CAM_BRIDGE_B),
                     ("grip", sc.sp["B13"][1], None)]:
        sc.at(t)
        Image.fromarray(sc.render(c or (sc.S.pad(), 0.09, 240, -35), 960, 540)).save(OUT / f"_still_{nm}.png")


if __name__ == "__main__":
    sc = Scene()
    if "--stills" in sys.argv:
        stills(sc)
        sys.exit()
    if "--test" in sys.argv:                           # one frame of each pane layout, for checking
        a, b = sc.sp["B13"]
        sc.at(a + 0.01); h9 = sc.hole_arc("M09-head"); h9t = sc.hole_arc("M09-throat")
        sc.paint(np.linspace(h9 + 40, h9t - 40, 4)); sc.paint(np.linspace(h9 - 500, h9 - 100, 3), rgba=(0.1, 0.9, 1.0, 1.0))
        for t in (a + 1, b):
            sc.at(t)
            Image.fromarray(side_by_side(sc.render(CAM_TOP_PORTRAIT, VW // 2, VH), sc.render(CAM_M09_M10, VW // 2, VH))).save(OUT / f"_test_v1_{t:.0f}.png")
        sc.m.geom_rgba[:] = sc.rgba0
        sc.at(b)
        Image.fromarray(side_by_side(sc.render(CAM_BRIDGE_B, VW // 2, VH), sc.render((sc.S.pad(), 0.05, 330, -25), VW // 2, VH))).save(OUT / "_test_v2.png")
        Image.fromarray(caption(sc.render(CAM_RACKET_TRAY), "title", ["sub"], failed=True, right=["r"])).save(OUT / "_test_v3.png")
        sys.exit()
    for fn in (video1, video2, video3):
        if "--only" in sys.argv and fn.__name__ not in sys.argv:
            continue
        print(fn.__name__, f"{fn(sc):.1f} s", flush=True)
    if "--only" not in sys.argv or "screenshots" in sys.argv:
        screenshots(sc)
