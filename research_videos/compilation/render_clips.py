r"""
render_clips.py - stage 1 of the compilation video: renders the raw footage (no text) of each section from the
RECORDED MuJoCo states, plus per-frame measurements and the screen positions of points that annotations point at.
Nothing is re-simulated; each recording is drawn with the model it was simulated with (fingertip variant, string).

    .venv\Scripts\python.exe research_videos\compilation\render_clips.py <group> [--check]

  group   source recording (read only)                                          model
  tail    six_mains/results/six_recording_tail_method_A7Tfail.npz (overview, A7T)  V-groove pads, 682-piece string
  thin    six_mains/results/test_clamp_m07_recording.npz (grip jam, A11)           original thin pad blocks, 5 mm
  vcross  six_mains/results/test_clamp_m07_vcross_recording.npz (1 ms jump, A12)   V-groove + V crossing, 5 mm
  old     six_mains/results/six_recording_run11_finetip_B13fail.npz (B13)         V-groove, 2.5 mm tip at end A

Each group runs in its own process (the fingertip variant and the string are fixed at import). Output in
research_videos/compilation/_clips/: <clip>.mp4 (1920x1080 raw frames), <clip>.json (per frame: recorded time,
playback speed, shot, measurements, annotation anchors in pixels), key_<clip>_<i>.png (2560x1440 raw stills) and
key_<clip>_<i>.json. --check: one 960x540 frame per shot with the anchors marked, for checking the cameras.
"""
import json
import os
import sys
from pathlib import Path

GROUP = sys.argv[1]
os.environ["SLIM_PADS"] = {"thin": "thin", "vcross": "vcross"}.get(GROUP, "vgroove")
os.environ.setdefault("FINE_PIECES", "11")
os.environ.setdefault("DT_MS", "0.5")
ROOT = Path(__file__).resolve().parents[2]
for p in ("six_mains", "research_videos/old_method", "research_videos/new_method"):
    sys.path.insert(0, str(ROOT / p))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

OUT = Path(__file__).resolve().parent / "_clips"
OUT.mkdir(exist_ok=True)
RES = ROOT / "six_mains" / "results"
FPS = 30
W, H = 1920, 1080
KW, KH = 2560, 1440
STRING_RGBA = (0.80, 0.0, 0.42, 1.0)       # the string drawn darker than in the runs (as in the earlier videos)
TAIL_RGBA = (1.0, 0.85, 0.0, 1.0)          # paint for the string part a section is about
FINGER_ALPHA = 0.28                        # fingertips drawn see-through in close-ups (rendering only)
CHECK = "--check" in sys.argv


def cam(lookat, distance, azimuth, elevation):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c


class Base:
    """Common part of a recording source: model, data, renderers, projection, contacts."""

    def setup(self, m, d, q, t):
        self.m, self.d, self.q, self.t = m, d, q, t
        assert q.shape[1] == m.nq, (q.shape, m.nq)
        m.vis.global_.offwidth, m.vis.global_.offheight = KW, KH
        m.vis.quality.shadowsize = 8192
        names = [m.geom(g).name for g in range(m.ngeom)]
        body = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        self.is_s = np.array([n.startswith("string_g") for n in names])
        self.is_r = np.array([n.startswith("racket") for n in names])
        self.is_f = np.array([b in ("left_finger", "right_finger") for b in body]) & ~self.is_s
        sid = np.where(self.is_s)[0]
        for g in sid[1:-1]:
            m.geom_rgba[g] = STRING_RGBA
        self.rgba0 = m.geom_rgba.copy()
        self.rnd = {}

    def at(self, t):
        k = min(int(np.searchsorted(self.t, t)), len(self.t) - 1)
        self.d.qpos[:] = self.q[k]
        mujoco.mj_forward(self.m, self.d)
        return float(self.t[k])

    def contacts(self, a_mask, b_mask):
        """Deepest overlap (mm) between geoms of the two kinds, and its position."""
        best, pos = 0.0, None
        for c in self.d.contact[:self.d.ncon]:
            g1, g2 = c.geom1, c.geom2
            if (a_mask[g1] and b_mask[g2]) or (a_mask[g2] and b_mask[g1]):
                if -c.dist * 1000 > best:
                    best, pos = -c.dist * 1000, c.pos.copy()
        return best, pos

    def render(self, c, w, h, see_through=False):
        key = (w, h)
        if key not in self.rnd:
            self.rnd[key] = mujoco.Renderer(self.m, h, w)
        r = self.rnd[key]
        if see_through:
            self.m.geom_rgba[self.is_f, 3] = FINGER_ALPHA
        r.update_scene(self.d, camera=cam(*c))
        img = r.render()
        self.m.geom_rgba[:] = self.rgba0
        self._cam = r.scene.camera[0]
        self._campos = (np.array(r.scene.camera[0].pos) + np.array(r.scene.camera[1].pos)) / 2   # mono = mid-eye
        self._wh = (w, h)
        return img

    def project(self, p):
        """Pixel position of world point p in the last rendered image (None if behind the camera)."""
        if p is None:
            return None
        c = self._cam
        w, h = self._wh
        fwd, up = np.array(c.forward), np.array(c.up)
        right = np.cross(fwd, up)
        rel = np.asarray(p, float) - self._campos
        z = rel @ fwd
        if z <= 1e-6:
            return None
        x, y = (rel @ right) * c.frustum_near / z, (rel @ up) * c.frustum_near / z
        half_w = c.frustum_width if c.frustum_width > 0 else 0.5 * (w / h) * (c.frustum_top - c.frustum_bottom)
        u = (x - c.frustum_center) / half_w
        v = (y - 0.5 * (c.frustum_top + c.frustum_bottom)) / (0.5 * (c.frustum_top - c.frustum_bottom))
        return [round(w * (u + 1) / 2, 1), round(h * (1 - v) / 2, 1)]

    def body(self, name):
        return self.d.xpos[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)].copy()

    def paint_pieces(self, idx, rgba=TAIL_RGBA):
        for k in idx:
            self.m.geom_rgba[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"string_g{k}")] = rgba
        self.rgba0 = self.m.geom_rgba.copy()


# ---- sources ---------------------------------------------------------------------------------------------------
class Src5mm(Base):
    """test_clamp_m07 recordings (5 mm string, run 10's model), with the logged per-50 ms trace."""

    def __init__(self, rec, log):
        import six_run
        self.run = six_run.SixRun(six_run.CKPT, six_run.CKPT, "_media")
        self.S = self.run.S
        z = np.load(RES / rec)
        self.setup(self.S.model, self.S.data, z["qpos"], z["t"])
        tr = json.loads((RES / log).read_text())["trace"]
        self.tr_t = np.array([e["t"] for e in tr])
        self.tr_f = np.array([e["finger_string_max_N"] for e in tr])
        self.tr_q = np.array([min(e["finger_q_mm"]) for e in tr])

    def logged(self, t):
        k = max(0, int(np.searchsorted(self.tr_t, t + 1e-6)) - 1)       # last logged sample at or before t
        return float(self.tr_f[k]), float(self.tr_q[k])

    def pad(self):
        return self.S.pad()


class SrcTail(Base):
    def __init__(self):
        import tail_method as TM
        self.TM = TM
        self.R = TM.TailRun(TM.OUT, TM.OUT, "_media")
        self.R.set_side("A")
        self.S = self.R.S
        z = np.load(RES / "six_recording_tail_method_A7Tfail.npz")
        self.setup(self.S.model, self.S.data, z["qpos"], z["t"])
        self.log = json.loads((RES / "six_log_tail_method_A7Tfail.json").read_text())
        self.sp = {s["step"]: s for s in self.log["steps"]}


class SrcOld(Base):
    def __init__(self):
        import make_old_method_videos as OV
        self.OV = OV
        self.sc = OV.Scene()
        z = np.load(RES / "six_recording_run11_finetip_B13fail.npz")
        self.S = self.sc.S
        self.setup(self.S.model, self.S.data, z["qpos"], z["t"])
        self.sp = self.sc.sp
        self.log = self.sc.log


# ---- output ----------------------------------------------------------------------------------------------------
def make_clip(src, name, shots, keys=()):
    """shots: dicts with t0, t1, secs, cam (tuple or fn(src) -> tuple), see (see-through fingers), vals(src, t) -> dict,
    anchors(src) -> {name: world point}. keys: (t, cam, see, anchors_fn) for the 2560x1440 stills."""
    if CHECK:
        for i, s in enumerate(shots):
            t = src.at((s["t0"] + s["t1"]) / 2 if s["t1"] > s["t0"] else s["t0"])
            c = s["cam"](src) if callable(s["cam"]) else s["cam"]
            img = Image.fromarray(src.render(c, 960, 540, s.get("see", False)))
            dr = ImageDraw.Draw(img)
            for k, p in (s.get("anchors", lambda _: {})(src) or {}).items():
                uv = src.project(p)
                if uv:
                    dr.ellipse((uv[0] - 6, uv[1] - 6, uv[0] + 6, uv[1] + 6), outline=(255, 170, 0), width=3)
                    dr.text((uv[0] + 8, uv[1] - 8), k, fill=(255, 255, 0))
            dr.text((10, 10), f"{name} shot {i} t={t:.2f} {json.dumps(s.get('vals', lambda *_: {})(src, t))}", fill=(255, 255, 255))
            img.save(OUT / f"_check_{name}_{i}.png")
        return
    w = imageio.get_writer(OUT / f"{name}.mp4", fps=FPS, codec="libx264", pixelformat="yuv420p", quality=None,
                           output_params=["-crf", "12", "-preset", "medium"], macro_block_size=1)
    rec = []
    for i, s in enumerate(shots):
        n = max(1, int(round(s["secs"] * FPS)))
        speed = (s["t1"] - s["t0"]) / s["secs"]
        for j in range(n):
            tt = s["t0"] + (s["t1"] - s["t0"]) * (j / (n - 1) if n > 1 else 0)
            t = src.at(tt)
            c = s["cam"](src) if callable(s["cam"]) else s["cam"]
            img = src.render(c, W, H, s.get("see", False))
            anchors = {k: src.project(p) for k, p in (s.get("anchors", lambda _: {})(src) or {}).items()}
            rec.append({"t": round(t, 3), "speed": round(speed, 3), "shot": i, "vals": s.get("vals", lambda *_: {})(src, t),
                        "anchors": anchors})
            w.append_data(img)
    w.close()
    (OUT / f"{name}.json").write_text(json.dumps(rec, default=float))
    for i, (t, c, see, anchors_fn) in enumerate(keys):
        src.at(t)
        c = c(src) if callable(c) else c
        img = src.render(c, KW, KH, see)
        Image.fromarray(img).save(OUT / f"key_{name}_{i}.png")
        (OUT / f"key_{name}_{i}.json").write_text(json.dumps(
            {"t": t, "anchors": {k: src.project(p) for k, p in (anchors_fn(src) or {}).items()}}, default=float))
    print(f"{name}: {len(rec)} frames ({len(rec) / FPS:.1f} s)", flush=True)


def r1(x, n=2):
    return None if x is None else round(float(x), n)


# ---- groups ----------------------------------------------------------------------------------------------------
def group_tail():
    src = SrcTail()
    R, S = src.R, src.S
    ZC = np.array([0.0, 0.0, 1.045])
    n = int(src.is_s.sum())
    src.paint_pieces(range(n - 52, n))                     # end A's last ~200 mm

    # overview: the robot threading M08 (steps A4-A6 of the recorded run), slow orbit
    a, b = src.sp["A4"]["t_start"], src.sp["A6"]["t_end"]
    nfr = int(6.0 * FPS)
    orbit = {"i": 0}

    def ov_cam(_):
        orbit["i"] += 1
        return (ZC + [0.02, 0.10, 0.08], 1.55, 140 + 40 * min(1.0, orbit["i"] / nfr), -28)

    def ov_anchors(s):
        return {"panda": s.body("link4"), "gripper": s.body("hand"), "racket": ZC + [0.0, -0.12, 0.0],
                "tf7000": s.body("tf7000") + [0.0, 0.0, 0.05]}

    make_clip(src, "overview", [dict(t0=a + 3, t1=b, secs=6.0, cam=ov_cam, anchors=ov_anchors)],
              keys=[(a + 12, (ZC + [0.02, 0.10, 0.08], 1.55, 160, -28), False, ov_anchors)])

    # section 5: A7T, the loose tail
    s = src.sp["A7T"]
    g = s["pull_log"]
    t_g1 = max(x["t"] for x in g if x["grip"] == 1)
    t_g2 = min(x["t"] for x in g if x["grip"] == 2)
    src.at(s["t_start"])
    a0 = R.at_hole_from_A("M08-head") * 1000
    hole = R.h["M08-throat"]

    def vals(s_, t):
        ov, _ = s_.contacts(s_.is_s, s_.is_r)
        return {"pulled_mm": r1(R.at_hole_from_A("M08-head") * 1000 - a0, 0),
                "tail_mm": r1(S.arc_from_tip(hole["entry"])[0] * 1000, 0), "overlap_mm": r1(ov)}

    def anchors(s_):
        ov, pos = s_.contacts(s_.is_s, s_.is_r)
        out = {"hand": S.pad(), "hole": hole["entry"]}
        if ov > 0.3 and pos is not None and pos[1] > 0.22:
            out["jam"] = pos
        tail = S.string_points()[::-1]
        out["tail"] = tail[min(30, len(tail) - 1)]
        return out

    over = (np.array([0.0, 0.21, 1.07]), 0.48, 140, -30)
    close = (np.array([-0.012, 0.275, 1.058]), 0.22, 205, -38)
    make_clip(src, "s5_tail", [
        dict(t0=s["t_start"] + 4.5, t1=t_g1, secs=2.0, cam=over, vals=vals, anchors=anchors),
        dict(t0=t_g1, t1=t_g2, secs=2.2, cam=over, vals=vals, anchors=anchors),
        dict(t0=t_g2, t1=s["t_end"], secs=3.8, cam=close, vals=vals, anchors=anchors),
        dict(t0=s["t_end"], t1=s["t_end"], secs=1.0, cam=close, vals=vals, anchors=anchors)],
        keys=[(s["t_end"], close, False, anchors)])


def group_thin():
    src = Src5mm("test_clamp_m07_recording.npz", "test_clamp_m07.json")

    def vals(s_, t):
        fo, _ = s_.contacts(s_.is_s, s_.is_f)
        ro, _ = s_.contacts(s_.is_s, s_.is_r)
        f, q = s_.logged(t)
        return {"string_in_finger_mm": r1(fo), "frame_overlap_mm": r1(ro), "logged_force_N": r1(f, 1), "finger_gap_mm": r1(q)}

    def anchors(s_):
        fo, pos = s_.contacts(s_.is_s, s_.is_f)
        return {"finger_contact": pos if fo > 0.2 else None, "hand": s_.pad()}

    src.at(119.9)
    p0 = src.pad()
    near = (p0 + [0, 0.004, 0.002], 0.16, 300, -35)
    close = (p0 + [0, 0.0, 0.001], 0.045, 300, -30)
    lift = (p0 + [0, 0.006, 0.010], 0.13, 300, -28)
    make_clip(src, "s1_fingertip", [
        dict(t0=119.40, t1=119.87, secs=1.4, cam=near, vals=vals, anchors=anchors),
        dict(t0=119.87, t1=120.10, secs=2.8, cam=close, see=True, vals=vals, anchors=anchors),
        dict(t0=122.30, t1=123.50, secs=3.0, cam=lift, see=True, vals=vals, anchors=anchors),
        dict(t0=123.50, t1=123.50, secs=0.8, cam=lift, see=True, vals=vals, anchors=anchors)],
        keys=[(120.0, close, True, anchors)])


def group_vcross():
    src = Src5mm("test_clamp_m07_vcross_recording.npz", "test_clamp_m07_vcross.json")
    src.at(131.80)
    ref = src.pad()

    def vals(s_, t):
        fo, _ = s_.contacts(s_.is_s, s_.is_f)
        ro, _ = s_.contacts(s_.is_s, s_.is_r)
        f, q = s_.logged(t)
        return {"hand_shift_mm": r1(np.linalg.norm(s_.pad() - ref) * 1000), "string_in_finger_mm": r1(fo),
                "frame_overlap_mm": r1(ro), "logged_force_N": r1(f, 1)}

    def anchors(s_):
        fo, pos = s_.contacts(s_.is_s, s_.is_f)
        return {"hand_before": ref, "hand": s_.pad(), "finger_contact": pos if fo > 0.2 else None}

    near = (ref + [0, -0.004, 0.003], 0.14, 300, -32)
    close = (ref + [-0.0005, -0.002, 0.001], 0.05, 300, -28)
    make_clip(src, "s2_timestep", [
        dict(t0=131.30, t1=131.80, secs=1.6, cam=near, vals=vals, anchors=anchors),
        dict(t0=131.80, t1=131.95, secs=3.4, cam=near, vals=vals, anchors=anchors),
        dict(t0=131.95, t1=132.10, secs=1.8, cam=close, see=True, vals=vals, anchors=anchors),
        dict(t0=132.10, t1=132.10, secs=1.2, cam=close, see=True, vals=vals, anchors=anchors)],
        keys=[(131.95, near, False, anchors), (132.05, close, True, anchors)])


def group_old():
    src = SrcOld()
    sc, OV = src.sc, src.OV
    a, b = sc.sp["B13"]
    sc.at(a + 0.01)
    a09h, a09t, a10t0 = sc.hole_arc("M09-head"), sc.hole_arc("M09-throat"), sc.hole_arc("M10-throat")
    loop0 = sc.loop_mm()
    sc.paint(np.linspace(a09h + 40, a09t - 40, 4))                           # 4 marks on the installed M09
    src.rgba0 = src.m.geom_rgba.copy()
    det = [s for s in sc.log["steps"] if s["step"] == "B13"][0]
    H = OV.H
    m09 = (H["M09-head"]["entry"] + H["M09-throat"]["entry"]) / 2 + [0, -0.06, 0]

    def v3(s_, t):
        return {"into_m10_mm": r1(a10t0 - sc.hole_arc("M10-throat"), 0), "m09_back_mm": r1(a09h - sc.hole_arc("M09-head"), 0),
                "loop_mm": r1(sc.loop_mm(), 0), "loop0_mm": r1(loop0, 0)}

    def an3(s_):
        return {"m09": m09, "m10": H["M10-throat"]["entry"], "hand": s_.S.pad()}

    cam3 = ((H["M09-head"]["entry"] + H["M10-throat"]["entry"]) / 2, 0.62, 180, -58)
    make_clip(src, "s3_drawback", [
        dict(t0=a + 0.5, t1=b - 6.0, secs=6.8, cam=cam3, vals=v3, anchors=an3),
        dict(t0=b - 6.0, t1=b - 6.0, secs=0.8, cam=cam3, vals=v3, anchors=an3)],
        keys=[(b - 6.0, cam3, False, an3)])

    def v4(s_, t):
        return {"loop_mm": r1(sc.loop_mm(), 1), "loop0_mm": r1(loop0, 0), "ahead_mm": r1(sc.lead_mm(), 1),
                "peak_pull_N": r1(det["grip_during_pull"]["max_pull_N"], 1)}

    def an4(s_):
        return {"loop": OV.BRIDGE_B + [0, 0.004, 0.0], "hand": s_.S.pad(), "tip": s_.S.tip()}

    bridge = OV.CAM_BRIDGE_B
    grip = lambda s_: (s_.S.pad(), 0.05, 330, -25)          # noqa: E731
    make_clip(src, "s4_slip", [
        dict(t0=a + 0.5, t1=416.0, secs=3.0, cam=bridge, vals=v4, anchors=an4),
        dict(t0=416.0, t1=b, secs=4.2, cam=grip, see=True, vals=v4, anchors=an4),
        dict(t0=b, t1=b, secs=0.8, cam=grip, see=True, vals=v4, anchors=an4)],
        keys=[(b, bridge, False, an4), (b, grip, True, an4)])


if __name__ == "__main__":
    {"tail": group_tail, "thin": group_thin, "vcross": group_vcross, "old": group_old}[GROUP]()
