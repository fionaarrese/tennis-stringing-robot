"""
make_media_tfm.py - video and pictures of milestone 2 on the TF7000, rendered from the recorded physics
states (nothing is re-simulated or edited).

    .venv\\Scripts\\python.exe tf7000_mains\\make_media_tfm.py [tag]

  videos/tfm_M08_M07_on_TF7000.mp4   20-30 s: each part sped up by the factor written on the frame;
                                     the orbit at the end is a still frame (labeled)
  results/tfm_screens.png            key moments
  results/tfm_closeups.png           gripper and clamp close-ups, final loop
"""
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scene_tfm  # noqa: E402
from make_media import FONT, FONT_S, box, cam  # noqa: E402
from scene_tfm import ZR, build_spec, hole_world  # noqa: E402

RESULTS, VIDEOS = HERE / "results", HERE / "videos"
W, H = 1280, 720
FOOT = "TF7000 model (estimated inner dimensions); simplified string (rigid 5-10 mm pieces + bending springs); ideal string sensing; no tension"
HEAD8 = hole_world("M08-head")["entry"]
HEAD7 = hole_world("M07-head")["entry"]
BRIDGE = (hole_world("M08-throat")["entry"] + hole_world("M07-throat")["entry"]) / 2
CENTER = np.array([0.0, 0.0, ZR])


def load(tag):
    rec = np.load(RESULTS / f"tfm_recording{tag}.npz")
    log = json.loads((RESULTS / f"tfm_log{tag}.json").read_text())
    return rec["qpos"], rec["t"], list(zip(rec["marks_t"], [str(s) for s in rec["marks_text"]])), log


def label(img, title, sub=None, tag=None):
    im = Image.fromarray(img).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    box(dr, (24, 24), [(title, FONT)] + ([(sub, FONT_S)] if sub else []))
    if tag:
        box(dr, (im.size[0] - 24, 24), [(tag, FONT_S)], align="right")
    box(dr, (24, im.size[1] - 62), [(FOOT, FONT_S)])
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def sheet(path, title, panels):
    w, h = W // 2, H // 2
    rows = (len(panels) + 1) // 2
    out = Image.new("RGB", (W, rows * h + 56), (18, 22, 28))
    ImageDraw.Draw(out).text((20, 12), title, font=FONT, fill=(240, 240, 240))
    for i, (img, cap) in enumerate(panels):
        im = Image.fromarray(img).resize((w, h), Image.LANCZOS).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        box(ImageDraw.Draw(ov), (10, 10), [(cap, FONT_S)])
        out.paste(Image.alpha_composite(im, ov).convert("RGB"), ((i % 2) * w, 56 + (i // 2) * h))
    out.save(path)


def step_span(log, n):
    s = next(x for x in log["steps"] if x["step"] == str(n))
    return s["t_start"], s["t_end"]


# camera per part: (look-at, distance, azimuth, elevation)
CAM_OVER = (CENTER + [0.0, 0.0, -0.02], 0.95, 200, -42)
CAM_HEAD8 = (HEAD8 + [0.0, 0.01, 0.0], 0.17, 135, -30)      # from outside the head, robot side
CAM_BRIDGE = (BRIDGE + [0.0, -0.01, 0.0], 0.22, 225, -38)   # from outside the throat bridge
CAM_CLAMP = None                                  # set from the recorded jaw position
CAM_HEAD7 = (HEAD7 + [0.0, 0.01, 0.0], 0.17, 135, -30)


def main(tag=""):
    qpos, times, marks, log = load(tag)
    m = build_spec().compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    jaws = [m.body(f"tf7000_clampA_jaw{k}").id for k in (0, 1)]

    def at(t):
        k = min(int(np.searchsorted(times, t)), len(times) - 1)
        d.qpos[:] = qpos[k]
        mujoco.mj_forward(m, d)
        return k

    at(0.0)
    jaw = (d.xpos[jaws[0]] + d.xpos[jaws[1]]) / 2
    cam_clamp = (jaw + [0.0, -0.01, 0.0], 0.12, 135, -50)        # from inside the string bed

    def render(c):
        r.update_scene(d, camera=cam(*c))
        return r.render()

    def phase(t):
        p = [txt for mt, txt in marks if mt <= t + 1e-9]
        return p[-1] if p else ""

    # ---------------- video ----------------
    parts = [  # (first step, last step, camera, seconds on screen, title)
        (1, 3, CAM_HEAD8, 3.5, "M08: grasp, push through M08-head (close-up)"),
        (4, 7, CAM_OVER, 4.0, "M08: regrasp inside, pull across, push out of M08-throat"),
        (8, 9, CAM_BRIDGE, 3.0, "Turn around the throat bridge to M07-throat"),
        (10, 11, cam_clamp, 3.0, "Into M07-throat; TF7000 clamp A closes and holds the string"),
        (12, 13, CAM_OVER, 3.5, "M07: regrasp beyond the clamp, pull across (5 mm/s)"),
        (14, 14, CAM_HEAD7, 3.0, "Push out through M07-head (2 pushes)"),
        (15, 16, CAM_BRIDGE, 3.0, "Loop slack out (clamp A holds M07), release, final"),
    ]
    VIDEOS.mkdir(exist_ok=True)
    path = VIDEOS / f"tfm_M08_M07_on_TF7000{tag}.mp4"
    w = imageio.get_writer(path, fps=30, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
    for a, b, c, secs, title in parts:
        t0, t1 = step_span(log, a)[0], step_span(log, b)[1]
        n = int(secs * 30)
        speed = (t1 - t0) / secs
        for i in range(n):
            t = t0 + (t1 - t0) * i / (n - 1)
            at(t)
            w.append_data(label(render(c), title, f"{phase(t)}   -   physics, shown {speed:.0f}x faster (t = {t:.1f} s)",
                                "TF7000, turntable locked at 270 deg"))
    # still frame orbit: the final loop around the throat bridge and the clamp
    at(times[-1])
    for i in range(75):
        az = 190 + 70 * i / 74
        w.append_data(label(render((BRIDGE + [0, -0.005, 0], 0.15, az, -35)), "Final: short loop around the throat bridge",
                            "still frame, camera moving", "clamp A still closed on M07"))
    w.close()

    # ---------------- pictures ----------------
    def shot(t, c):
        at(t)
        return render(c)

    sp = {n: step_span(log, n) for n in range(1, 17)}
    sheet(RESULTS / f"tfm_screens{tag}.png", "Milestone 2 on the TF7000: key moments (physics)",
          [(shot(sp[2][1], CAM_OVER), "1  string pushed through M08-head"),
           (shot(sp[6][1], CAM_OVER), "2  M08 done: out of M08-throat"),
           (shot(sp[9][1], CAM_BRIDGE), "3  carried around the bridge to M07-throat"),
           (shot(sp[11][1], cam_clamp), "4  released: TF7000 clamp A holds M07"),
           (shot(sp[13][1], CAM_OVER), "5  M07 pulled across"),
           (shot(sp[16][1], CAM_OVER), "6  final: both mains, tip out of M07-head")])
    sheet(RESULTS / f"tfm_closeups{tag}.png", "Close-ups: slim gripper, clamp A, final loop",
          [(shot(sp[2][0] + 3.0, CAM_HEAD8), "gripper pushing into M08-head"),
           (shot(sp[11][1], cam_clamp), "clamp A closed on M07 (robot let go)"),
           (shot((sp[14][0] + sp[14][1]) / 2, CAM_HEAD7), "push out through M07-head"),
           (shot(sp[16][1], (BRIDGE + [0, -0.005, 0], 0.12, 225, -40)), "final loop around the throat bridge")])
    print("saved", path.name)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
