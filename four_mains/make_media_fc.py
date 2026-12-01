"""
make_media_fc.py - video and pictures of the four central mains on the TF7000, rendered from the
recorded physics states (nothing is re-simulated or edited).

    .venv\\Scripts\\python.exe four_mains\\make_media_fc.py [tag]

  videos/fc_four_central_mains.mp4   each part sped up by the factor written on the frame
  results/fc_screens.png             key moments
  results/fc_closeups.png            gripper, clamps, loops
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
import scene_fc  # noqa: E402
from make_media import FONT, FONT_S, box, cam  # noqa: E402
from scene_fc import ZR, build_spec, hole_world  # noqa: E402

RESULTS, VIDEOS = HERE / "results", HERE / "videos"
W, H = 1280, 720
FOOT = ("TF7000 model (estimated inner dimensions); simplified string (rigid 5 mm pieces + bending springs); "
        "ideal string sensing; no tension")
HEADC = (hole_world("M08-head")["entry"] + hole_world("M09-head")["entry"]) / 2
BRIDGE_A = (hole_world("M08-throat")["entry"] + hole_world("M07-throat")["entry"]) / 2
BRIDGE_B = (hole_world("M09-throat")["entry"] + hole_world("M10-throat")["entry"]) / 2
BRIDGE = (BRIDGE_A + BRIDGE_B) / 2
HEAD7, HEAD10 = hole_world("M07-head")["entry"], hole_world("M10-head")["entry"]
CENTER = np.array([0.0, 0.0, ZR])

CAM_OVER = (CENTER + [0.0, -0.12, -0.02], 1.15, 200, -42)
CAM_TRAY = (CENTER + [0.0, -0.45, 0.0], 1.0, 160, -55)
CAM_HEAD = (HEADC + [0.0, 0.01, 0.0], 0.17, 135, -30)
CAM_HEAD_IN = (HEADC + [0.0, 0.04, 0.0], 0.20, 45, -45)
CAM_BRIDGE_A = (BRIDGE_A + [0.0, -0.01, 0.0], 0.22, 225, -38)
CAM_BRIDGE_B = (BRIDGE_B + [0.0, -0.01, 0.0], 0.22, 315, -38)
CAM_BRIDGE = (BRIDGE + [0.0, -0.01, 0.0], 0.20, 270, -40)
CAM_HEAD7 = (HEAD7 + [0.0, 0.01, 0.0], 0.17, 135, -30)
CAM_HEAD10 = (HEAD10 + [0.0, 0.01, 0.0], 0.17, 45, -30)


def load(tag):
    rec = np.load(RESULTS / f"fc_recording{tag}.npz")
    log = json.loads((RESULTS / f"fc_log{tag}.json").read_text())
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


def main(tag=""):
    qpos, times, marks, log = load(tag)
    sp = {s["step"]: (s["t_start"], s["t_end"]) for s in log["steps"]}
    m = build_spec().compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()

    def at(t):
        k = min(int(np.searchsorted(times, t)), len(times) - 1)
        d.qpos[:] = qpos[k]
        mujoco.mj_forward(m, d)

    def jaw(key):
        return (d.xpos[m.body(f"tf7000_clamp{key}_jaw0").id] + d.xpos[m.body(f"tf7000_clamp{key}_jaw1").id]) / 2

    def render(c):
        r.update_scene(d, camera=cam(*c), scene_option=opt)
        return r.render()

    def phase(t):
        p = [txt for mt, txt in marks if mt <= t + 1e-9]
        return p[-1] if p else ""

    at(sp["B3"][1])
    cam_clampB_head = (jaw("B") + [0.0, 0.01, 0.0], 0.12, 45, -50)
    at(sp["A11"][1])
    cam_clampA = (jaw("A") + [0.0, -0.01, 0.0], 0.12, 135, -50)
    at(sp["B11"][1])
    cam_clampA10 = (jaw("A") + [0.0, -0.01, 0.0], 0.13, 45, -50)
    at(sp["C"][1])
    cam_clampB07 = (jaw("B") + [0.0, -0.01, 0.0], 0.13, 135, -50)

    parts = [  # (first step, last step, camera, seconds on screen, title)
        ("B1", "B3", CAM_HEAD, 2.5, "Start: both ends at the head. End B into M09-head; clamp B holds it"),
        ("A1", "A3", CAM_HEAD, 2.0, "End A into M08-head (the loop on the tray feeds the string)"),
        ("G", "A7", CAM_OVER, 3.0, "End A: regrasp inside, pull across, push out of M08-throat"),
        ("A8", "A11", CAM_BRIDGE_A, 2.5, "End A: around the throat bridge into M07-throat; clamp A holds"),
        ("A12", "A14", CAM_OVER, 2.5, "End A: pull across M07 and push out of M07-head"),
        ("A15", "A16", CAM_BRIDGE_A, 2.0, "End A: slack out of the first throat loop"),
        ("B4", "C", CAM_OVER, 2.5, "End B: regrasp; the clamps change jobs (B onto M07, A to M10)"),
        ("B5", "B7", CAM_OVER, 2.5, "End B: pull across M09 (the loop on the tray shrinks), out of M09-throat"),
        ("B8", "B11", CAM_BRIDGE_B, 2.5, "End B: around the throat bridge into M10-throat; clamp A holds"),
        ("B12", "B14", CAM_OVER, 2.5, "End B: pull across M10 and push out of M10-head"),
        ("B15", "B16", CAM_HEAD_IN, 2.5, "End B: draw M10 toward the head: head link and 2nd loop snug"),
    ]
    VIDEOS.mkdir(exist_ok=True)
    path = VIDEOS / f"fc_four_central_mains{tag}.mp4"
    w = imageio.get_writer(path, fps=30, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
    for a, b, c, secs, title in parts:
        if a not in sp or b not in sp:
            continue
        t0, t1 = sp[a][0], sp[b][1]
        n = int(secs * 30)
        speed = (t1 - t0) / secs
        for i in range(n):
            t = t0 + (t1 - t0) * i / (n - 1)
            at(t)
            w.append_data(label(render(c), title, f"{phase(t)}   -   physics, shown {speed:.0f}x faster (t = {t:.0f} s)",
                                "TF7000, turntable locked at 270 deg"))
    at(times[-1])
    for i in range(60):
        az = 160 + 120 * i / 59
        w.append_data(label(render((CENTER + [0, 0.02, 0], 0.55, az, -50)), "Final: the four central mains M07-M10",
                            "still frame, camera moving", "clamp B on M07, clamp A on M10, both closed"))
    w.close()

    def shot(t, c):
        at(t)
        return render(c)

    sheet(RESULTS / f"fc_screens{tag}.png", "Four central mains on the TF7000: key moments (physics)",
          [(shot(0.0, CAM_TRAY), "1  start: both ends at the head, the middle of the string on the tray"),
           (shot(sp["A7"][1], CAM_OVER), "2  M08 strung (end A)"),
           (shot(sp["A16"][1], CAM_OVER), "3  M08 + M07 strung (end A); end B still held by clamp B"),
           (shot(sp["B7"][1], CAM_OVER), "4  M09 strung (end B)"),
           (shot(sp["B14"][1], CAM_OVER), "5  M10 strung (end B)"),
           (shot(sp["B16"][1], CAM_OVER), "6  final: M07, M08, M09, M10 with one string")])
    sheet(RESULTS / f"fc_closeups{tag}.png", "Close-ups: slim gripper, clamps, loops",
          [(shot(sp["B2"][0] + 4.0, CAM_HEAD), "gripper pushing end B into M09-head"),
           (shot(sp["B3"][1], cam_clampB_head), "clamp B holds end B in M09 (head)"),
           (shot(sp["A11"][1], cam_clampA), "clamp A holds M07 (throat)"),
           (shot(sp["C"][1], cam_clampB07), "clamp B, moved onto M07 (60 mm in), holds end A's side"),
           (shot(sp["B11"][1], cam_clampA10), "clamp A, moved to M10 (throat), holds M10"),
           (shot(sp["B16"][1], CAM_BRIDGE), "final: both throat loops"),
           (shot(sp["B16"][1], (HEADC + [0, -0.005, 0], 0.12, 135, -40)), "final: the head link M08-M09"),
           (shot(sp["B16"][1], CAM_HEAD10), "final: end B out of M10-head")])
    print("saved", path.name)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
