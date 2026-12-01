"""
make_media_tf7000.py - pictures and the rotation video of the TF7000 setup (run after validate_tf7000.py).

    .venv\\Scripts\\python.exe stringing_machine\\make_media_tf7000.py

  results/tf7000_overview.png          the complete machine with the Wilson Blade mounted and the Panda
  results/tf7000_cradle_clamps.png     close-ups: rotating cradle, 6 supports, clamps, tension head
  videos/tf7000_rotation_180.mp4       the racket turning 180 deg on the machine (recorded physics states,
                                       shown in real time; the opening orbit is a still frame, labeled)
"""
import json
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
for p in (HERE, PROJECT, PROJECT / "reachability", PROJECT / "main_string"):
    sys.path.insert(0, str(p))
from make_media import FONT, FONT_M, FONT_S, box, cam  # noqa: E402
from scene_tf7000 import build_spec, hole_world, initial_state  # noqa: E402

RESULTS, VIDEOS = HERE / "results", HERE / "videos"
W, H = 1280, 720
FOOT = "TF7000 model: overall size from the manual, other dimensions estimated (see README); racket welded to the cradle"


def setup():
    rec = np.load(RESULTS / "rotation_recording.npz")
    base, h, park = tuple(rec["base"]), float(rec["rel_height"]), rec["park"]
    spec, info = build_spec(base, h, gripper="slim")
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    m.vis.quality.shadowsize = 4096
    return m, info, rec, park


def robot_geoms(m):
    link0 = m.body("link0").id
    out = []
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        while b > 0 and b != link0:
            b = m.body_parentid[b]
        if b == link0:
            out.append(g)
    return out


def label(img, title, sub=None, tag=None, foot=True):
    im = Image.fromarray(img).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    box(dr, (24, 24), [(title, FONT)] + ([(sub, FONT_S)] if sub else []))
    if tag:
        box(dr, (im.size[0] - 24, 24), [(tag, FONT_S)], align="right")
    if foot:
        box(dr, (24, im.size[1] - 62), [(FOOT, FONT_S)])
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def sheet(path, title, panels):
    w, h = W // 2, H // 2
    out = Image.new("RGB", (W, H + 56), (18, 22, 28))
    dr = ImageDraw.Draw(out)
    dr.text((20, 12), title, font=FONT, fill=(240, 240, 240))
    for i, (img, cap) in enumerate(panels):
        x, y = (i % 2) * w, 56 + (i // 2) * h
        im = Image.fromarray(img).resize((w, h), Image.LANCZOS).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        box(ImageDraw.Draw(ov), (10, 10), [(cap, FONT_S)])
        out.paste(Image.alpha_composite(im, ov).convert("RGB"), (x, y))
    out.save(path)


def pictures(m, info, park):
    zr = info["string_plane_z"]
    r = mujoco.Renderer(m, H, W)
    d, tf = initial_state(m, 90.0, park)
    rg = robot_geoms(m)
    alpha = m.geom_rgba[rg, 3].copy()

    def shot(look, dist, az, el, hide_robot=False):
        m.geom_rgba[rg, 3] = 0.0 if hide_robot else alpha
        r.update_scene(d, camera=cam(look, dist, az, el))
        img = r.render()
        m.geom_rgba[rg, 3] = alpha
        return img

    # --- overview -------------------------------------------------------------------------------------
    p1 = shot((0.05, 0.1, 0.62), 2.9, -40, -14)
    p2 = shot((0.0, 0.12, 0.62), 2.6, 0, 0)               # side view: heights
    p3 = shot((0.05, 0.1, zr), 1.9, 90, -89.5)             # top view
    p4 = shot((0.0, 0.1, zr - 0.15), 1.6, -130, -22, hide_robot=True)
    sheet(RESULTS / "tf7000_overview.png",
          f"TF7000 + Wilson Blade 98 v3 (string plane {zr:.3f} m above the floor)",
          [(p1, "complete setup, turntable locked at 90 deg"),
           (p2, "side: stand 730 + machine 350 = 1080 mm high"),
           (p3, "top: 1050 mm long, 530 mm wide foot"),
           (p4, "machine without the robot: red body fixed, black cradle turns")])
    # --- close-ups ----------------------------------------------------------------------------------
    a = hole_world("M07-throat")["exit"]
    b = hole_world("M08-head")["exit"]
    q1 = shot((0.0, 0.0, zr - 0.07), 0.75, -150, -28, hide_robot=True)
    q2 = shot(a + [0, 0.006, -0.004], 0.11, -70, -48, hide_robot=True)      # from inside the bed, toward the throat
    q3 = shot(b + [0, 0.004, -0.006], 0.13, 110, -40, hide_robot=True)      # from inside the bed, toward the head
    g = m.body("tf7000_puller").id
    q4 = shot(d.xpos[g] + [0, 0.0, -0.01], 0.45, 55, -22, hide_robot=True)   # tension head from the racket side
    sheet(RESULTS / "tf7000_cradle_clamps.png", "Rotating cradle, 6-point supports, clamps and tension head (robot hidden)",
          [(q1, "black cradle: hub, clamp rail, 6 supports"),
           (q2, "clamp A: open jaws around main M07 (throat)"),
           (q3, "clamp B on M08, head support pads behind"),
           (q4, "tension head: puller + gripper at string height")])
    single = shot((0.05, 0.08, zr - 0.12), 2.2, -35, -18)
    imageio.imwrite(RESULTS / "tf7000_hero.png", label(single, "Tecnifibre TF7000 model with the Wilson Blade 98 v3",
                                                       "turntable locked at 90 deg, Panda in its park pose"))


def video(m, info, rec):
    zr = info["string_plane_z"]
    r = mujoco.Renderer(m, H, W)
    d = mujoco.MjData(m)
    qpos, t = rec["qpos"], rec["t"]
    marks = list(zip(rec["marks_t"], [str(s) for s in rec["marks_text"]]))
    tt = m.jnt_qposadr[m.joint("tf7000_turntable").id]
    VIDEOS.mkdir(exist_ok=True)
    path = VIDEOS / "tf7000_rotation_180.mp4"
    w = imageio.get_writer(path, fps=30, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
    main_cam = ((0.0, 0.05, zr - 0.08), 1.75, -38, -24)
    # 1) still frame, camera moving (2 s)
    d.qpos[:] = qpos[0]
    mujoco.mj_forward(m, d)
    for i in range(60):
        az = -110 + 72 * i / 59
        r.update_scene(d, camera=cam(main_cam[0], main_cam[1] + 0.3 * (1 - i / 59), az, main_cam[3]))
        w.append_data(label(r.render(), "TF7000 + Wilson Blade 98 v3 + Panda", "still frame, camera moving", "turntable locked at 90 deg"))
    # 2) the recorded rotation, real time: from the start until the push test ends
    t_end = next(mt for mt, txt in marks if txt.startswith("unlock") and mt > 5.0)
    top = mujoco.Renderer(m, 300, 400)
    for k in range(len(t)):
        if t[k] > t_end:
            break
        d.qpos[:] = qpos[k]
        mujoco.mj_forward(m, d)
        phase = [txt for mt, txt in marks if mt <= t[k] + 1e-9][-1]
        r.update_scene(d, camera=cam(*main_cam))
        img = r.render()
        top.update_scene(d, camera=cam((0.0, 0.1, zr), 1.45, 90, -89.5))
        inset = top.render()
        img[H - 300 - 80:H - 80, W - 400 - 24:W - 24] = inset
        ang = math.degrees(qpos[k][tt])
        locked = "LOCKED"
        for mt, txt in marks:
            if mt <= t[k] + 1e-9 and (txt == "unlock" or txt.startswith("lock")):
                locked = "unlocked" if txt == "unlock" else "LOCKED"
        w.append_data(label(img, f"Turntable {ang:6.1f} deg   ({locked})", f"{phase}  -  real time, physics (t = {t[k]:.2f} s)",
                            "inset: top view"))
    w.close()
    return path


def main():
    m, info, rec, park = setup()
    pictures(m, info, park)
    p = video(m, info, rec)
    print("saved pictures and", p.name)


if __name__ == "__main__":
    main()
