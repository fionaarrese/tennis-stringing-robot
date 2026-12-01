"""
make_media2.py - pictures and the video for milestone 2, rendered from the recorded physics states.

    .venv\\Scripts\\python.exe two_mains\\make_media2.py [tag]    (tag = log/recording suffix, e.g. _opt1_speed5)

  results/two_mains_screens.png        key moments of the run
  results/bend_closeup_*.png           close-ups of the string bending around the outside of the frame
  videos/two_mains_M08_M07.mp4         20-30 s video. Nothing is re-simulated or edited: every frame is a
                                       recorded physics state; each part is shown sped up by the factor
                                       written on the frame; a short orbit around a still frame is labeled.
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "main_string"))
from make_media import FONT, FONT_M, FONT_S, H, W, box, cam, renderer  # noqa: E402
from scene_main import hole_world  # noqa: E402
from scene_two import build_spec  # noqa: E402

RESULTS = HERE / "results"
VIDEOS = HERE / "videos"
BRIDGE = np.array([0.011, -0.176, 0.55])          # outside of the throat bridge between M08 and M07
TOP_H = 0.12                                       # height of the orthographic top view (m)


def load(tag=""):
    rec = np.load(RESULTS / f"two_mains_recording{tag}.npz")
    log = json.loads((RESULTS / f"two_mains_log{tag}.json").read_text())
    return rec["qpos"], rec["t"], list(zip(rec["marks_t"], [str(s) for s in rec["marks_text"]])), log


def frame_at(times, t):
    return min(int(np.searchsorted(times, t)), len(times) - 1)


def set_state(model, d, q):
    d.qpos[:] = q
    mujoco.mj_forward(model, d)


def ortho_top(model, r, d, look, height):
    model.vis.global_.orthographic = 1
    model.vis.global_.fovy = height
    r.update_scene(d, camera=cam(look, 0.5, 90, -90))
    img = r.render()
    model.vis.global_.orthographic = 0
    model.vis.global_.fovy = 45
    return img


def label(img, title, tag, extra=None, foot=True):
    im = Image.fromarray(img).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    lines = [(title, FONT)] + ([(extra, FONT_S)] if extra else [])
    box(dr, (24, 24), lines)
    if tag:
        box(dr, (im.size[0] - 24, 24), [(tag, FONT_S)], align="right")
    if foot:
        box(dr, (24, im.size[1] - 70), [("simplified string (rigid 5-10 mm pieces + bending springs), simplified clamp, ideal string sensing", FONT_S)])
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def step_times(log):
    return {s["step"]: (s["t_start"], s["t_end"]) for s in log["steps"]}


# ---------------------------------------------------------------------------------------------
def pictures(model, qpos, times, log):
    st = step_times(log)
    d = mujoco.MjData(model)
    pad = model.site("pad").id
    picks = [("M08 done: string through both M08 holes", st["7"][1] - 0.05, "mid", 0.75, 200, -40),
             ("extra string pulled out of M08-throat", st["8"][1] - 0.1, "bridge", 0.30, 230, -30),
             ("tip carried around, in front of M07-throat", st["9"][1] - 0.1, "bridge", 0.16, 215, -35),
             ("tip pushed through M07-throat", st["10"][1] - 0.1, "bridge", 0.16, 215, -35),
             ("pulling M07 across the racket", (st["13"][0] + st["13"][1]) / 2, "pad", 0.45, 200, -38),
             ("both mains strung with one string", st["15"][1] - 0.05, "mid", 0.75, 200, -40)]
    imgs = []
    with renderer(model) as r:
        for title, t, target, dist, az, el in picks:
            set_state(model, d, qpos[frame_at(times, t)])
            look = {"pad": d.site_xpos[pad], "bridge": BRIDGE, "mid": np.array([0.0, 0.0, 0.55])}[target]
            r.update_scene(d, camera=cam(look, dist, az, el))
            imgs.append((title, r.render()))
        # close-ups of the bend around the frame: orthographic top view (true scale) and an oblique view
        closeups = []
        for name, t in (("before_M07_pull", st["11"][1] - 0.05), ("after_M07_pull", st["13"][1] - 0.05),
                        ("final", st["15"][1] - 0.05)):
            set_state(model, d, qpos[frame_at(times, t)])
            top = ortho_top(model, r, d, BRIDGE + [0, -0.04, 0], TOP_H)
            r.update_scene(d, camera=cam(BRIDGE, 0.09, 240, -35))
            obl = r.render()
            closeups.append((name, top, obl))
    canvas = Image.new("RGB", (2 * 640 + 30, 3 * 380 + 70), (252, 252, 251))
    dr = ImageDraw.Draw(canvas)
    dr.text((14, 12), "Milestone 2: M08 then M07 with one continuous string - MuJoCo physics run",
            font=FONT_M, fill=(11, 11, 11))
    for k, (title, img) in enumerate(imgs):
        x, y = 10 + (k % 2) * 650, 56 + (k // 2) * 380
        canvas.paste(Image.fromarray(img).resize((640, 360)), (x, y + 20))
        dr.text((x, y), f"{k + 1}. {title}", font=FONT_S, fill=(11, 11, 11))
    canvas.save(RESULTS / "two_mains_screens.png")
    titles = {"before_M07_pull": "loop outside the throat bridge after the tip went into M07-throat",
              "after_M07_pull": "after pulling M07 across: the loop has shrunk",
              "final": "final: M08-throat -> around the bridge -> M07-throat"}
    for name, top, obl in closeups:
        c = Image.new("RGB", (W * 2 + 30, H + 90), (252, 252, 251))
        dr = ImageDraw.Draw(c)
        dr.text((14, 12), "String bending around the outside of the throat bridge: " + titles[name], font=FONT_M, fill=(11, 11, 11))
        dr.text((14, 50), f"left: top view, orthographic (true scale, {TOP_H * 1000:.0f} mm tall); right: oblique close-up. Frame = blue, string = pink.",
                font=FONT_S, fill=(82, 81, 78))
        c.paste(Image.fromarray(top), (10, 85))
        c.paste(Image.fromarray(obl), (W + 20, 85))
        # 10 mm scale bar on the orthographic view (H px = TOP_H)
        L = int(round(H / TOP_H * 0.010))
        dr.rectangle([30, 85 + H - 40, 30 + L, 85 + H - 32], fill=(255, 255, 255))
        dr.text((30, 85 + H - 70), "10 mm", font=FONT_S, fill=(255, 255, 255))
        c.save(RESULTS / f"bend_closeup_{name}.png")
    print("wrote two_mains_screens.png and bend_closeup_*.png")


# ---------------------------------------------------------------------------------------------
STEP_TEXT = {"1": "M08: grasp outside, push through M08-head", "2": "M08: grasp outside, push through M08-head",
             "3": "M08: release", "4": "M08: regrasp inside", "5": "M08: pull across the racket",
             "6": "M08: push through M08-throat", "7": "M08 done: through both holes",
             "8": "Pull more string out of M08-throat", "9": "Carry the tip around the frame to M07-throat",
             "10": "Push the tip into M07-throat", "11": "Release: does the string stay?",
             "12": "Regrasp the tip inside the racket", "13": "Pull M07 across (slow pull, 5 mm/s)",
             "14": "Aim, then push through M07-head (short strokes)", "15": "Both mains done with one string"}
# (video seconds wanted for each part, camera)
PARTS = [(("1", "2", "3", "4", "5", "6", "7"), 5.0, ("pad", 0.45, 200, -38)),
         (("8",), 3.0, ("bridge", 0.30, 230, -30)),
         (("9",), 4.0, ("bridge", 0.26, 230, -32)),
         (("10", "11"), 4.0, ("bridge", 0.14, 215, -32)),
         (("12", "13"), 4.0, ("pad", 0.45, 200, -38)),
         (("14", "15"), 3.0, ("pad", 0.30, 160, -32))]


def video(model, qpos, times, log):
    VIDEOS.mkdir(exist_ok=True)
    st = step_times(log)
    summ = log["summary"]
    d = mujoco.MjData(model)
    pad = model.site("pad").id
    path = VIDEOS / "two_mains_M08_M07.mp4"
    w = imageio.get_writer(path, fps=30, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
    count = [0]

    class _Frames:                       # frames go straight to the video file (low memory)
        def append(self, f):
            w.append_data(f)
            count[0] += 1

        def extend(self, fs):
            for f in fs:
                self.append(f)
    frames = _Frames()

    def card(lines, n):
        img = Image.new("RGB", (W, H), (20, 26, 32))
        dr = ImageDraw.Draw(img)
        y = 200
        for t, f in lines:
            dr.text((80, y), t, font=f, fill=(255, 255, 255))
            y += f.size + 18
        frames.extend([np.array(img)] * n)

    card([("Milestone 2: two mains, one continuous string", FONT),
          ("M08, then around the throat bridge into M07 (Wilson Blade 98 16x19)", FONT_M),
          ("one Franka Panda + slim steel fingertips, MuJoCo physics", FONT_S),
          ("Rendered from the recorded simulation. Each part is sped up by the factor shown.", FONT_S)], 60)
    with renderer(model) as r:
        for steps, seconds, view in PARTS:
            t0, t1 = st[steps[0]][0], st[steps[-1]][1]
            i0, i1 = frame_at(times, t0), frame_at(times, t1)
            n_rec = max(1, i1 - i0)
            speed = max(1, int(math.ceil(n_rec / (seconds * 30))))
            target, dist, az, el = view
            for i in range(i0, i1, speed):
                set_state(model, d, qpos[i])
                sn = next((s for s in steps if st[s][0] <= times[i] <= st[s][1] + 1e-6), steps[-1])
                look = {"pad": d.site_xpos[pad], "bridge": BRIDGE}[target]
                r.update_scene(d, camera=cam(look, dist, az, el))
                frames.append(label(r.render(), STEP_TEXT[sn], f"physics simulation, {speed}x speed",
                                    f"step {sn} of 15"))
        # final state: camera circles the bend (the string is NOT moving: labeled)
        set_state(model, d, qpos[-1])
        for k in range(60):
            r.update_scene(d, camera=cam(BRIDGE, 0.10, 200 + k * 1.5, -30))
            frames.append(label(r.render(), "The string bends around the outside of the frame",
                                "still frame, camera moving", "M08-throat -> outside the bridge -> M07-throat"))
    ok = summ["milestone_complete"]
    card([("Result: " + ("both mains strung with one string" if ok else "NOT complete - see the log"), FONT),
          (f"steps passed: {summ['steps_ok']} / 15, grasps: {summ['number_of_grasps']}", FONT_M),
          (f"robot contacts with racket/feeder/table: {len(summ['robot_contacts_with_racket_feeder_or_table'])}", FONT_M),
          (f"deepest string-frame overlap in the contact model: {summ['deepest_string_frame_overlap']['value_mm']:.2f} mm", FONT_S),
          ("Limits: simplified string and clamp, ideal sensing, no tension, empty racket", FONT_S)], 75)
    w.close()
    print(f"wrote {path.relative_to(HERE.parent)}: {count[0]} frames, {count[0] / 30:.1f} s")


if __name__ == "__main__":
    model = build_spec().compile()
    qpos, times, marks, log = load(sys.argv[1] if len(sys.argv) > 1 else "")
    pictures(model, qpos, times, log)
    video(model, qpos, times, log)
