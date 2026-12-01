"""
make_tail_method_videos.py - short videos of the NEW stringing method (each end pulls its own free tail), rendered
only from recorded MuJoCo states (nothing is re-simulated, nothing is animated by hand).

    .venv\\Scripts\\python.exe research_videos\\new_method\\make_tail_method_videos.py a7t_failure [--stills]

  a7t_failure  the first A7T attempt (six_mains/results/six_recording_tail_method_A7Tfail.npz,
               six_log_tail_method_A7Tfail.json): the released tail fell onto the throat and the next stroke pushed it
               until it pressed 2.11 mm into the frame (limit 0.625 mm).

Numbers in the captions are measured on each recorded frame: string pulled through M08 (from the change of the string
at M08-head, counted from end A), the deepest string-frame overlap in the frame (MuJoCo contact distance), and the
loose string between the fingers and end A. The yellow colour on end A's tail is paint on recorded pieces.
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
sys.path.insert(0, str(ROOT / "research_videos" / "old_method"))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import tail_method as TM  # noqa: E402  (the 682-piece string with 2.5 mm pieces at both ends)
from make_old_method_videos import caption, cam  # noqa: E402  (same caption style as the old-method videos)

OUT = Path(__file__).resolve().parent
RES = ROOT / "six_mains" / "results"
FPS = 30
VW, VH = 1920, 1080
FOOT = ("MuJoCo physics, recorded states (string colour darkened, end A's tail painted yellow). Simplified string: "
        "rigid pieces + bending springs; no tension. 0.5 ms time step.")
LIMIT_MM = 0.625


class Scene:
    def __init__(self, rec, log):
        self.R = TM.TailRun(TM.OUT, TM.OUT, "_media")       # model + helpers only; nothing is run
        self.R.set_side("A")
        self.S, self.m, self.d = self.R.S, self.R.S.model, self.R.S.data
        z = np.load(RES / rec)
        self.q, self.t = z["qpos"], z["t"]
        assert self.q.shape[1] == self.m.nq
        self.log = json.loads((RES / log).read_text())
        self.sp = {s["step"]: s for s in self.log["steps"]}
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = VW, VH
        self.m.vis.quality.shadowsize = 8192
        names = [self.m.geom(g).name for g in range(self.m.ngeom)]
        self.string_ids = np.array([g for g, n in enumerate(names) if n.startswith("string_g")])
        self.frame_ids = np.array([g for g, n in enumerate(names) if n.startswith("racket_col")])
        for g in self.string_ids[1:-1]:
            self.m.geom_rgba[g] = (0.80, 0.0, 0.42, 1.0)
        n = len(self.string_ids)                            # piece 0 = end B, the last piece = end A
        for k in range(n - 52, n):                          # end A's last ~200 mm (22 x 2.5 + 29 x 5 mm)
            self.m.geom_rgba[self.m.geom(f"string_g{k}").id] = (1.0, 0.85, 0.0, 1.0)
        self.is_string = np.zeros(self.m.ngeom, bool)
        self.is_string[self.string_ids] = True
        self.is_frame = np.zeros(self.m.ngeom, bool)
        self.is_frame[self.frame_ids] = True
        self.rnd = mujoco.Renderer(self.m, VH, VW // 2)
        self.marker = None

    def at(self, t):
        k = min(int(np.searchsorted(self.t, t)), len(self.t) - 1)
        self.d.qpos[:] = self.q[k]
        mujoco.mj_forward(self.m, self.d)
        return float(self.t[k])

    def overlap(self):
        """Deepest string-frame overlap in this frame (mm, >0 = overlap) and where."""
        best, pos = 0.0, None
        for c in self.d.contact[:self.d.ncon]:
            if (self.is_string[c.geom1] and self.is_frame[c.geom2]) or (self.is_string[c.geom2] and self.is_frame[c.geom1]):
                if -c.dist * 1000 > best:
                    best, pos = -c.dist * 1000, c.pos.copy()
        return best, pos

    def through_m08_mm(self, a0):
        return self.R.at_hole_from_A("M08-head") * 1000 - a0

    def tail_out_mm(self, hole):
        """End A's tail outside `hole`: string from end A's tip to the hole."""
        return self.S.arc_from_tip(self.R.h[hole]["entry"])[0] * 1000

    def render(self, c, mark=None):
        r = self.rnd
        r.update_scene(self.d, camera=cam(*c))
        if mark is not None:
            sc = r.scene
            g = sc.geoms[sc.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.006, 0, 0]), np.asarray(mark, float),
                                np.eye(3).ravel(), np.array([1.0, 0.1, 0.1, 0.55], np.float32))
            sc.ngeom += 1
        return r.render()


THROAT = np.array([0.0, 0.24, 1.07])
CAM_OVER = (THROAT + [0.0, -0.03, 0.0], 0.48, 140, -30)        # hand, throat, M08 (from the +x side, robot behind)
CAM_CLOSE = (np.array([-0.012, 0.275, 1.058]), 0.22, 205, -38)  # the throat where the tail jammed


def a7t_failure(sc, stills=False):
    s = sc.sp["A7T"]
    t0, t1 = s["t_start"], s["t_end"]
    g = s["pull_log"]
    t_g1_end = max(x["t"] for x in g if x["grip"] == 1)
    t_g2 = min(x["t"] for x in g if x["grip"] == 2)
    sc.at(t0)
    a0 = sc.R.at_hole_from_A("M08-head") * 1000
    seen = {"max": 0.0}
    deep = s["detail"]

    def frame(t, speed, phase, fail=False):
        ov, pos = sc.overlap()
        seen["max"] = max(seen["max"], ov)
        mark = pos if (fail and ov > 0.3) else None
        img = np.concatenate([sc.render(CAM_OVER), sc.render(CAM_CLOSE, mark)], axis=1)
        right = [f"t = {t:.1f} s   ({speed:.1f}x)" if speed >= 1 else f"t = {t:.2f} s   (slow motion {speed:.2f}x)",
                 f"string pulled through M08: {sc.through_m08_mm(a0):.0f} mm",
                 f"end A's tail out of M08-throat: {sc.tail_out_mm('M08-throat'):.0f} mm",
                 f"string-frame overlap now: {ov:.2f} mm (limit {LIMIT_MM})"]
        return caption(img, "New method, first try: step A7T", phase,
                       right=right, failed=fail, foot=FOOT)

    parts = [  # (from, to, video seconds, caption lines, failed?)
        (t0 + 4.5, t_g1_end, 5.0, ["End A pulls its own tail out of M08-throat (stroke 1).",
                                   "Pull force 0.16 N, no slip in the fingers: the string slides freely."], False),
        (t_g1_end, t_g2, 5.0, ["The hand lets go. The loose tail falls onto the throat,",
                               "right in line with the next stroke."], False),
        (t_g2, t1, 8.0, ["Stroke 2: the hand moves along the same line and PUSHES the loose tail.",
                         f"It buckles and jams into the throat: {deep.split(': ')[-1]} (limit {LIMIT_MM} mm)."], True),
    ]
    if stills:
        for i, tt in enumerate((t0 + 8, t_g2 - 1, t1)):
            a, b, secs, lines, fail = parts[i]
            imageio.imwrite(OUT / f"_still_a7t_failure_{i}.png", frame(sc.at(tt), (b - a) / secs, lines, fail))
        return
    w = imageio.get_writer(OUT / "video_A7T_first_try_failure.mp4", fps=FPS, codec="libx264", pixelformat="yuv420p",
                           quality=9, macro_block_size=1)
    last = None
    for a, b, secs, lines, fail in parts:
        n = int(round(secs * FPS))
        for i in range(n):
            t = sc.at(a + (b - a) * i / (n - 1))
            last = frame(t, (b - a) / secs, lines, fail)
            w.append_data(last)
    for _ in range(2 * FPS):                                   # hold the last recorded frame
        w.append_data(last)
    w.close()
    print(f"video_A7T_first_try_failure.mp4: {sum(p[2] for p in parts) + 2:.1f} s, deepest overlap seen in frames "
          f"{seen['max']:.2f} mm", flush=True)
    imageio.imwrite(OUT / "screenshot_A7T_first_try_failure.png", last)


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "a7t_failure":
        a7t_failure(Scene("six_recording_tail_method_A7Tfail.npz", "six_log_tail_method_A7Tfail.json"),
                    stills="--stills" in sys.argv)
