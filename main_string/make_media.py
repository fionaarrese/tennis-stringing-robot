"""
make_media.py - images and the demonstration video for the main-string milestone.

    .venv\\Scripts\\python.exe main_string\\make_media.py

  results/gripper_comparison.png   original Panda fingers vs new slim fingers: same pose, same
                                   ORTHOGRAPHIC camera and the same scale (with a 10 mm scale bar),
                                   in free space and pinching a main between two installed mains
  results/milestone_screens.png    six moments of the physics run (from the recording)
  results/shot_*.png               the same moments as separate images
  videos/main_string_M08.mp4       the demonstration video (rendered from the recorded physics states,
                                   nothing re-simulated or edited; speed-ups are labeled)
"""
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ms_core import Arm, Planner, Sim, pinch_rot  # noqa: E402
from scene_main import STRING_R, build_spec, dir_world, hole_world, main_line, to_world  # noqa: E402
from slim_gripper import PANDA_DIMS, SLIM_DIMS  # noqa: E402

RESULTS = HERE / "results"
VIDEOS = HERE / "videos"
W, H = 1280, 720
try:
    FONT = ImageFont.truetype("arialbd.ttf", 30)
    FONT_M = ImageFont.truetype("arial.ttf", 24)
    FONT_S = ImageFont.truetype("arial.ttf", 19)
except OSError:
    FONT = FONT_M = FONT_S = ImageFont.load_default()


def renderer(model, w=W, h=H):
    model.vis.global_.offwidth, model.vis.global_.offheight = max(w, 640), max(h, 480)
    for name in ("turntable_post", "turntable_disc"):
        model.geom_rgba[model.geom(name).id][3] = 0.0
    return mujoco.Renderer(model, h, w)


def cam(lookat, distance, azimuth, elevation, ortho=False):
    c = mujoco.MjvCamera()
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    c.orthographic = 1 if ortho else 0
    return c


def box(draw, xy, lines, align="left"):
    x, y = xy
    width = max(draw.textlength(t, font=f) for t, f in lines) + 32
    height = sum(f.size + 10 for _, f in lines) + 16
    if align == "right":
        x = x - width
    draw.rounded_rectangle([x, y, x + width, y + height], 10, fill=(15, 20, 25, 190))
    yy = y + 10
    for t, f in lines:
        draw.text((x + 16, yy), t, font=f, fill=(255, 255, 255, 255))
        yy += f.size + 10


# ---------------------------------------------------------------------------------------------
def comparison():
    """Both grippers in the same pose, seen by the same orthographic camera."""
    panels = []
    for gripper in ("panda", "slim"):
        P = Planner(gripper, mains=(7, 9))        # neighbours of M08 installed (10.8 mm away)
        model = P.model
        a, b = main_line(8)
        fwd = dir_world(b - a)
        p = to_world((a + b) / 2)
        rot = pinch_rot(fwd)
        q = None
        for seed in P.arm.seeds:
            q, pe, ae = P.arm.solve(seed, p, rot, iters=400)
            if P.arm.good(pe, ae):
                break
        closed = STRING_R if gripper == "panda" else 0.00045
        hit = P.collision(q, closed)
        d = mujoco.MjData(model)
        d.qpos[P.arm.qadr] = q
        d.qpos[P.arm.fadr] = closed
        mujoco.mj_forward(model, d)
        model.vis.global_.orthographic = 1          # the free camera uses this global flag
        # pictures only: hide the racket frame mesh and the hole markers so the fingertips are visible
        # (the frame is still in the collision check above)
        model.geom_rgba[model.geom("racket_visual").id][3] = 0.0
        opt = mujoco.MjvOption()
        opt.sitegroup[:] = 0
        with renderer(model, 640, 720) as r:
            imgs = []
            # row 1: side view along the string; row 2: from below, looking up between the mains
            for (az, el, look, extent) in ((fwd_az(fwd) + 90, 0, p + [0, 0, 0.035], 0.11),
                                           (fwd_az(fwd) + 90, 40, p, 0.06)):
                c = cam(look, 0.3, az, el)
                model.vis.global_.fovy = extent       # orthographic: visible height in meters
                r.update_scene(d, camera=c, scene_option=opt)
                top, bottom = r.scene.camera[0].frustum_top, r.scene.camera[0].frustum_bottom
                imgs.append((r.render(), 720 / (top - bottom)))
        panels.append((gripper, imgs, hit))
    fig_w, fig_h = 1300, 1560
    canvas = Image.new("RGB", (fig_w, fig_h), (252, 252, 251))
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 14), "Original Franka Panda fingers vs. new slim steel fingertips", font=FONT, fill=(11, 11, 11))
    draw.text((20, 54), "same arm pose, same orthographic camera, same scale; pinching M08 between installed mains M07 and M09 "
              "(frame hidden)",
              font=FONT_S, fill=(82, 81, 78))
    for col, (gripper, imgs, hit) in enumerate(panels):
        x0 = 10 + col * 650
        for row, (img, px_per_m) in enumerate(imgs):
            y0 = 100 + row * 730
            canvas.paste(Image.fromarray(img), (x0, y0))
            # 10 mm scale bar
            L = int(round(px_per_m * 0.010))
            draw.rectangle([x0 + 20, y0 + 690, x0 + 20 + L, y0 + 698], fill=(11, 11, 11))
            draw.text((x0 + 20, y0 + 660), "10 mm", font=FONT_S, fill=(11, 11, 11))
        dims = PANDA_DIMS if gripper == "panda" else SLIM_DIMS
        title = "ORIGINAL Panda fingers" if gripper == "panda" else "NEW slim steel fingertips"
        lines = [(title, FONT_M),
                 (f"tip width along the string: {dims['tip_width_mm']:.0f} mm", FONT_S),
                 (f"both fingers closed on the string: {dims['closed_across_mm']:.1f} mm", FONT_S),
                 (f"finger length: {dims['finger_length_mm']:.0f} mm", FONT_S)]
        if gripper == "slim":
            lines.insert(2, (f"tip thickness: {dims['tip_thickness_mm']:.0f} mm, slim length: {dims['slim_length_mm']:.0f} mm", FONT_S))
        lines.append((("collides: " + hit) if hit else "fits between the installed mains", FONT_S))
        img = canvas.convert("RGBA")
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        box(ImageDraw.Draw(overlay), (x0 + 16, 112), lines)
        canvas = Image.alpha_composite(img, overlay).convert("RGB")
        draw = ImageDraw.Draw(canvas)
    canvas.save(RESULTS / "gripper_comparison.png")
    print("wrote results/gripper_comparison.png", [(g, h) for g, _, h in panels])


def fwd_az(fwd):
    return float(np.degrees(np.arctan2(fwd[1], fwd[0])))


# ---------------------------------------------------------------------------------------------
def load_recording():
    rec = np.load(RESULTS / "main_string_recording.npz")
    return rec["qpos"], rec["t"], list(zip(rec["marks_t"], rec["marks_text"]))


def step_at(marks, t):
    cur = ""
    for mt, text in marks:
        if mt <= t + 1e-9 and str(text).startswith("STEP"):
            cur = str(text)
    return cur


def shots(model, qpos, times, marks):
    S_pad = model.site("pad").id
    tip = model.site("string_tip").id
    d = mujoco.MjData(model)
    log = json.loads((RESULTS / "main_string_log.json").read_text())
    st = {s["step"]: s for s in log["steps"]}
    picks = [("grasp outside, 15 mm from the tip", st["1"]["t_end"] - 0.1, "pad", 0.11),
             ("tip pushed through M08-head", st["2"]["t_end"] - 0.1, "pad", 0.13),
             ("regrasp inside the racket", st["4"]["t_end"] - 0.1, "pad", 0.11),
             ("pulling across (half way)", (st["5"]["t_start"] + st["5"]["t_end"]) / 2, "pad", 0.45),
             ("tip pushed through M08-throat", st["6"]["t_end"] - 0.1, "tip", 0.12),
             ("released: string through both holes", st["7"]["t_end"] - 0.05, "mid", 0.75)]
    imgs = []
    with renderer(model) as r:
        for title, t, target, dist in picks:
            i = int(np.searchsorted(times, t))
            i = min(i, len(qpos) - 1)
            d.qpos[:] = qpos[i]
            mujoco.mj_forward(model, d)
            look = (d.site_xpos[S_pad] if target == "pad" else d.site_xpos[tip] if target == "tip"
                    else np.array([0.0, 0.0, 0.55]))
            r.update_scene(d, camera=cam(look, dist, 200, -32 if dist > 0.3 else -24))
            img = r.render()
            imgs.append((title, img))
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in title.split(",")[0].split(":")[0])
            Image.fromarray(img).save(RESULTS / f"shot_{len(imgs)}_{safe}.png")
    canvas = Image.new("RGB", (2 * 640 + 30, 3 * 380 + 70), (252, 252, 251))
    dr = ImageDraw.Draw(canvas)
    dr.text((14, 12), "Main string M08, one Panda with slim fingertips - MuJoCo physics run (all steps passed)",
            font=FONT_M, fill=(11, 11, 11))
    for k, (title, img) in enumerate(imgs):
        x, y = 10 + (k % 2) * 650, 56 + (k // 2) * 380
        canvas.paste(Image.fromarray(img).resize((640, 360)), (x, y + 20))
        dr.text((x, y), f"{k + 1}. {title}", font=FONT_S, fill=(11, 11, 11))
    canvas.save(RESULTS / "milestone_screens.png")
    print("wrote results/milestone_screens.png and shot_*.png")


# ---------------------------------------------------------------------------------------------
SPEED = {"1": 2, "2": 3, "3": 3, "4": 2, "5": 4, "6": 2, "7": 3}
VIEW = {"1": ("pad", 0.12, 205, -22), "2": ("hole1", 0.16, 215, -25), "3": ("pad", 0.30, 205, -35),
        "4": ("pad", 0.13, 160, -28), "5": ("pad", 0.40, 200, -38), "6": ("hole2", 0.15, 160, -25),
        "7": ("mid", 0.75, 200, -40)}
STEP_TEXT = {"1": "1. Grasp the string outside, 15 mm from its tip", "2": "2. Push the tip through hole M08-head",
             "3": "3. Release the string", "4": "4. Regrasp the tip inside the racket",
             "5": "5. Pull the string across the racket head", "6": "6. Push the tip through hole M08-throat",
             "7": "7. Release: the string runs through both holes"}


def video(model, qpos, times, marks):
    VIDEOS.mkdir(exist_ok=True)
    log = json.loads((RESULTS / "main_string_log.json").read_text())
    summ = log["summary"]
    h1, h2 = hole_world("M08-head"), hole_world("M08-throat")
    d = mujoco.MjData(model)
    pad_site, tip_site = model.site("pad").id, model.site("string_tip").id
    frames = []

    def card(lines, n):
        img = Image.new("RGB", (W, H), (20, 26, 32))
        dr = ImageDraw.Draw(img)
        y = 220
        for t, f in lines:
            dr.text((80, y), t, font=f, fill=(255, 255, 255))
            y += f.size + 18
        for _ in range(n):
            frames.append(np.array(img))

    def label(img, step, speed, extra=None):
        im = Image.fromarray(img).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        lines = [(STEP_TEXT.get(step, ""), FONT)]
        if extra:
            lines.append((extra, FONT_S))
        box(dr, (24, 24), lines)
        tag = "still frame, camera moving" if not step else f"physics simulation, {speed}x speed"
        box(dr, (W - 24, 24), [(tag, FONT_S)], align="right")
        box(dr, (24, H - 70), [("simplified string: 10 mm rigid pieces + bending springs (see README)", FONT_S)])
        return np.array(Image.alpha_composite(im, ov).convert("RGB"))

    card([("Main string M08 - first milestone", FONT), ("one Franka Panda + new slim steel fingertips", FONT_M),
          ("MuJoCo physics: motors, gravity, contacts, friction grip", FONT_S),
          ("Rendered from the recorded simulation; speed-ups are labeled.", FONT_S)], 60)
    with renderer(model) as r:
        # 1. the new gripper (first recorded state, camera circling the hand)
        d.qpos[:] = qpos[0]
        mujoco.mj_forward(model, d)
        for k in range(75):
            r.update_scene(d, camera=cam(d.site_xpos[pad_site] + [0, 0, 0.03], 0.16, 150 + k * 1.6, -12))
            frames.append(label(r.render(), "", 1, "The new gripper: 5 x 2 mm steel tips, 22 mm slim length"))
        # 2. the run, step by step
        i = 0
        while i < len(qpos):
            t = times[i]
            step = step_at(marks, t)
            sn = step.split(":")[0].replace("STEP ", "") if step else "1"
            sp = SPEED.get(sn, 2)
            d.qpos[:] = qpos[i]
            mujoco.mj_forward(model, d)
            target, dist, az, el = VIEW.get(sn, ("pad", 0.2, 200, -30))
            look = {"pad": d.site_xpos[pad_site], "hole1": h1["exit"] * 0.5 + h1["entry"] * 0.5,
                    "hole2": h2["exit"] * 0.5 + h2["entry"] * 0.5, "mid": np.array([0.0, 0.0, 0.55])}[target]
            r.update_scene(d, camera=cam(look, dist, az, el))
            frames.append(label(r.render(), sn, sp))
            i += sp
    ok = summ["milestone_complete"]
    card([("Result" + (": all 7 steps passed" if ok else ": NOT complete"), FONT),
          (f"robot contacts with the racket: {len(summ['robot_contacts_with_racket_or_feeder'])}", FONT_M),
          (f"grasps: {summ['number_of_grasps']}, simulated time {summ['simulated_seconds']} s", FONT_M),
          ("Limits: simplified string, ideal string sensing, empty racket (first main)", FONT_S)], 75)
    path = VIDEOS / "main_string_M08.mp4"
    with imageio.get_writer(path, fps=30, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)
    print(f"wrote {path.relative_to(HERE.parent)}: {len(frames)} frames, {len(frames) / 30:.1f} s")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    comparison()
    model = build_spec("slim").compile()
    qpos, times, marks = load_recording()
    shots(model, qpos, times, marks)
    video(model, qpos, times, marks)
