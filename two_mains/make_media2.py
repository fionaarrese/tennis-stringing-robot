"""
make_media2.py - pictures and the video for milestone 2, rendered from the recorded physics states.

    .venv\\Scripts\\python.exe two_mains\\make_media2.py [tag]    (tag = log/recording suffix, e.g. _v2)

  results/two_mains_screens.png        key moments of the run
  results/bend_closeup_*.png           close-ups of the string turning around the outside of the frame
  results/insertion_closeup.png        close-ups of the insertion through M07-head
  videos/two_mains_M08_M07.mp4         20-30 s video. Nothing is re-simulated or edited: every frame is a
                                       recorded physics state; each part is shown sped up by the factor
                                       written on the frame; the short orbits around a still frame are labeled.
Written for the 16-step version (v2: improved insertion + loop slack removed). The 15-step version 1
used make_media2_v1.py; its media are kept in results/backup_v1/ and videos/backup_v1/.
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
HEAD7 = hole_world("M07-head")["entry"]            # outer end of M07-head
TOP_H = 0.06                                       # height of the orthographic top view of the snug loop (m)
FOOT = "simplified string (rigid 5-10 mm pieces + bending springs), simplified clamp, ideal string sensing, no tension"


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
        box(dr, (24, im.size[1] - 70), [(FOOT, FONT_S)])
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def step_times(log):
    return {s["step"]: (s["t_start"], s["t_end"]) for s in log["steps"]}


def mark_time(marks, text):
    return next(t for t, s in marks if s == text)


def look_at(target, d, pad):
    return {"pad": d.site_xpos[pad], "bridge": BRIDGE, "head": HEAD7, "mid": np.array([0.0, 0.0, 0.55])}[target]


def sheet(path, title, sub, panels, scale_bar=None):
    """Two panels side by side under a title; scale_bar = (panel index, metres per panel height)."""
    c = Image.new("RGB", (W * 2 + 30, H + 90), (252, 252, 251))
    dr = ImageDraw.Draw(c)
    dr.text((14, 12), title, font=FONT_M, fill=(11, 11, 11))
    dr.text((14, 50), sub, font=FONT_S, fill=(82, 81, 78))
    for k, img in enumerate(panels):
        c.paste(Image.fromarray(img), (10 + k * (W + 10), 85))
    if scale_bar:
        k, height = scale_bar
        L = int(round(H / height * 0.010))
        x0 = 30 + k * (W + 10)
        dr.rectangle([x0, 85 + H - 40, x0 + L, 85 + H - 32], fill=(255, 255, 255))
        dr.text((x0, 85 + H - 70), "10 mm", font=FONT_S, fill=(255, 255, 255))
    c.save(path)


# ---------------------------------------------------------------------------------------------
def pictures(model, qpos, times, marks, log):
    st = step_times(log)
    d = mujoco.MjData(model)
    pad = model.site("pad").id
    t_push2 = mark_time(marks, "insert into M07-head: push 2")
    picks = [("M08 done: string through both M08 holes", st["7"][1] - 0.05, "mid", 0.75, 200, -40),
             ("tip carried around the frame, in front of M07-throat", st["9"][1] - 0.1, "bridge", 0.16, 215, -35),
             ("pulling M07 across the racket (slow, 5 mm/s)", (st["13"][0] + st["13"][1]) / 2, "pad", 0.45, 200, -38),
             ("M07-head: one straight push carries the tip through", t_push2 + 8.0, "head", 0.12, 160, -30),
             ("drawing M08 back: the loop shrinks", (st["15"][0] + st["15"][1]) / 2, "bridge", 0.16, 215, -35),
             ("both mains strung, loop snug against the frame", st["16"][1] - 0.05, "mid", 0.75, 200, -40)]
    imgs = []
    with renderer(model) as r:
        for title, t, target, dist, az, el in picks:
            set_state(model, d, qpos[frame_at(times, t)])
            r.update_scene(d, camera=cam(look_at(target, d, pad), dist, az, el))
            imgs.append((title, r.render()))
        canvas = Image.new("RGB", (2 * 640 + 30, 3 * 380 + 70), (252, 252, 251))
        dr = ImageDraw.Draw(canvas)
        dr.text((14, 12), "Milestone 2 (v2): M08 then M07 with one continuous string - MuJoCo physics run",
                font=FONT_M, fill=(11, 11, 11))
        for k, (title, img) in enumerate(imgs):
            x, y = 10 + (k % 2) * 650, 56 + (k // 2) * 380
            canvas.paste(Image.fromarray(img).resize((640, 360)), (x, y + 20))
            dr.text((x, y), f"{k + 1}. {title}", font=FONT_S, fill=(11, 11, 11))
        canvas.save(RESULTS / "two_mains_screens.png")
        # the loop around the outside of the throat bridge: orthographic top view (true scale) + oblique view
        for name, t, title, top_h in (
                ("before_M07_pull", st["11"][1] - 0.05, "after the tip went into M07-throat (loose loop)", 0.12),
                ("before_slack_removal", st["15"][0] + 0.5, "before the slack is taken out (step 15)", 0.12),
                ("final", st["16"][1] - 0.05, "final: the loop is snug against the frame", TOP_H)):
            set_state(model, d, qpos[frame_at(times, t)])
            top = ortho_top(model, r, d, BRIDGE + [0, -0.012 if top_h == TOP_H else -0.04, 0], top_h)
            r.update_scene(d, camera=cam(BRIDGE, 0.07, 75, -40))      # from outside the throat
            sheet(RESULTS / f"bend_closeup_{name}.png", "String turning around the outside of the throat bridge: " + title,
                  f"left: top view, orthographic (true scale, {top_h * 1000:.0f} mm tall); "
                  "right: oblique close-up from outside the throat. Frame = blue, string = pink, M07 clamp = grey.",
                  [top, r.render()], scale_bar=(0, top_h))
        # the insertion through M07-head
        panels = []
        for t in (t_push2 - 0.5, st["14"][1] - 0.05):
            set_state(model, d, qpos[frame_at(times, t)])
            r.update_scene(d, camera=cam(HEAD7 + [0, -0.012, 0], 0.10, 150, -28))
            panels.append(r.render())
        sheet(RESULTS / "insertion_closeup.png", "Insertion through M07-head: one regrasp, string lifted onto the hole axis, one slow push",
              "left: after the regrasp, before push 2 (tip already in the hole from push 1); right: end of push 2, tip out of the hole",
              panels)
    print("wrote two_mains_screens.png, bend_closeup_*.png, insertion_closeup.png")


# ---------------------------------------------------------------------------------------------
STEP_TEXT = {"1": "M08: grasp outside, push through M08-head", "2": "M08: grasp outside, push through M08-head",
             "3": "M08: release", "4": "M08: regrasp inside", "5": "M08: pull across the racket",
             "6": "M08: push through M08-throat", "7": "M08 done: through both holes",
             "8": "Pull more string out of M08-throat", "9": "Carry the tip around the frame to M07-throat",
             "10": "Push the tip into M07-throat", "11": "Release: the clamp holds M07",
             "12": "Regrasp the tip inside the racket", "13": "Pull M07 across (slow pull, 5 mm/s)",
             "14": "M07-head: aim, push, one regrasp, one slow push",
             "15": "Take the slack out: draw M08 back (clamp holds M07)",
             "16": "Both mains done with one string"}
# (steps, video seconds, camera)
PARTS = [(("1", "2", "3", "4", "5", "6", "7"), 4.5, ("pad", 0.45, 200, -38)),
         (("8", "9"), 3.0, ("bridge", 0.28, 230, -32)),
         (("10", "11"), 2.5, ("bridge", 0.14, 215, -32)),
         (("12", "13"), 3.5, ("pad", 0.45, 200, -38)),
         (("14",), 4.0, ("head", 0.11, 150, -28)),
         (("15",), 4.0, ("bridge", 0.12, 75, -40)),         # from outside the throat
         (("16",), 1.0, ("mid", 0.70, 200, -40))]


def video(model, qpos, times, marks, log):
    VIDEOS.mkdir(exist_ok=True)
    st = step_times(log)
    summ = log["summary"]
    s14 = next(s for s in log["steps"] if s["step"] == "14")
    s16 = next(s for s in log["steps"] if s["step"] == "16")
    d = mujoco.MjData(model)
    pad = model.site("pad").id
    path = VIDEOS / "two_mains_M08_M07.mp4"
    w = imageio.get_writer(path, fps=30, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
    count = [0]

    def put(f):                          # frames go straight to the video file (low memory)
        w.append_data(f)
        count[0] += 1

    def card(lines, n):
        img = Image.new("RGB", (W, H), (20, 26, 32))
        dr = ImageDraw.Draw(img)
        y = 200
        for t, f in lines:
            dr.text((80, y), t, font=f, fill=(255, 255, 255))
            y += f.size + 18
        for _ in range(n):
            put(np.array(img))

    card([("Milestone 2: two mains, one continuous string", FONT),
          ("M08, then a tight turn around the throat into M07 (Wilson Blade 98 16x19)", FONT_M),
          ("one Franka Panda + slim steel fingertips + stringing-machine clamp, MuJoCo physics", FONT_S),
          ("Rendered from the recorded simulation. Each part is sped up by the factor shown.", FONT_S)], 45)
    n_steps = len(log["steps"])
    with renderer(model) as r:
        for steps, seconds, view in PARTS:
            t0, t1 = st[steps[0]][0], st[steps[-1]][1]
            i0, i1 = frame_at(times, t0), frame_at(times, t1)
            speed = max(1, int(math.ceil(max(1, i1 - i0) / (seconds * 30))))
            target, dist, az, el = view
            for i in range(i0, i1, speed):
                set_state(model, d, qpos[i])
                sn = next((s for s in steps if st[s][0] <= times[i] <= st[s][1] + 1e-6), steps[-1])
                r.update_scene(d, camera=cam(look_at(target, d, pad), dist, az, el))
                put(label(r.render(), STEP_TEXT[sn], f"physics simulation, {speed}x speed", f"step {sn} of {n_steps}"))
        # final state, still: the camera circles the loop, then the M07-head exit (labeled: string not moving)
        set_state(model, d, qpos[-1])
        for k in range(45):
            r.update_scene(d, camera=cam(BRIDGE, 0.08, 40 + k * 2.0, -38))
            put(label(r.render(), "The string turns tightly around the outside of the frame",
                      "still frame, camera moving", "M08-throat -> along the bridge -> M07-throat"))
        for k in range(30):
            r.update_scene(d, camera=cam(HEAD7 + [0, 0.008, 0], 0.08, 120 + k * 2.0, -28))
            put(label(r.render(), "The tip is out through M07-head", "still frame, camera moving",
                      f"tip {s16['tip_out_of_M07_head_mm']:.0f} mm out of the hole"))
    ok = summ["milestone_complete"]
    loop = s16["loop"]
    card([("Result: " + ("both mains strung with one string" if ok else "NOT complete - see the log"), FONT),
          (f"steps passed: {summ['steps_ok']} / {summ['steps_total']}, robot contacts: "
           f"{len(summ['robot_contacts_with_racket_feeder_or_table'])}", FONT_M),
          (f"loop outside the frame: {loop['loop_length_mm']:.0f} mm long, {loop['loop_reaches_out_mm']:.0f} mm out "
           "(version 1: 215 mm, 87 mm out)", FONT_M),
          (f"M07-head: {s14['number_of_pushes']} pushes, {s14['number_of_regrasps']} regrasp (version 1: 6 pushes, 5 regrasps)", FONT_M),
          (f"deepest string-frame overlap in the contact model: {summ['deepest_string_frame_overlap']['value_mm']:.2f} mm "
           "(string radius 0.625 mm)", FONT_S),
          ("Limits: simplified string and clamp, ideal sensing, no tension, empty racket", FONT_S)], 60)
    w.close()
    print(f"wrote {path.relative_to(HERE.parent)}: {count[0]} frames, {count[0] / 30:.1f} s")


if __name__ == "__main__":
    model = build_spec().compile()
    qpos, times, marks, log = load(sys.argv[1] if len(sys.argv) > 1 else "")
    pictures(model, qpos, times, marks, log)
    video(model, qpos, times, marks, log)
