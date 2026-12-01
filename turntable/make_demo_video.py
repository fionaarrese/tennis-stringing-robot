"""
make_demo_video.py - ~25 s demonstration video of the turntable result (for the report).

    .venv\\Scripts\\python.exe turntable\\make_demo_video.py

Writes to videos/:
  turntable_demo.mp4         the video (H.264, 1280x720, 30 fps)
  turntable_demo.webm        the same video as VP9 (plays inside VS Code)
  screenshot_overview.png    1920x1080: robot + racket, probe through a hole at 0 deg
  screenshot_closeup.png     1920x1080: close-up of the probe through C18+y after the 180 deg turn
  demo_log.txt               what happened at every hole (contacts, depth, off-center)

What is real and what is edited:
  - Every hole is planned with the same IK and collision checks as the turntable
    study (TurntableEvaluator.evaluate_hole) and simulated with physics
    (motors, gravity, contacts). Racket contacts are recorded for every step;
    if one happens it is written to the log and the caption says so.
  - The video is SPED UP (shown on screen), the settling pause before each hole
    is simulated but not recorded, and between holes the video CUTS: the robot
    is placed at the next start pose (moving from hole to hole is not planned yet).
  - The turntable turn is a visual animation of the racket (the racket is a
    fixed body in the simulation). During the turn the robot waits in a parking
    pose that is checked for collisions with the racket at every frame.
Nothing in the original simulations is changed.
"""
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))
from turntable_setup import (APPROACH_DIST, ARM, FAR_DIST, INSERT_SPEED, RACKET_HEIGHT,  # noqa: E402
                             SETTLE_TIME, Monitor, Segment, TurntableEvaluator, build_turntable_spec, rotz,
                             set_turntable)

OUT = PROJECT / "videos"
W, H, FPS = 1280, 720, 30
HOLES = {0: ["C03-y", "C10-y", "C16-y"], 180: ["C16+y", "C18+y", "C19+y"]}   # C19+y needs the turn (racket v3)
CLOSEUP = {"C10-y", "C19+y"}           # insertions shown from close up
SPEED = {"approach": 4.0, "insert": 4.0, "retract": 8.0}   # playback speed-up per phase
# Camera on the far side of the racket from the robot: the whole racket is in front, the robot beside it.
WIDE = dict(lookat=[0.10, -0.05, 0.45], distance=1.40, azimuth=30, elevation=-35)

try:
    FONT = ImageFont.truetype("arialbd.ttf", 30)
    FONT_SMALL = ImageFont.truetype("arial.ttf", 22)
except OSError:
    FONT = FONT_SMALL = ImageFont.load_default()


class Demo:
    def __init__(self):
        spec = build_turntable_spec(0)
        # Looks only (no physics): a smaller, darker turntable so it does not
        # catch the eye in the close-ups.
        spec.geom("turntable_disc").size = [0.05, 0.005, 0]
        for name in ("turntable_disc", "turntable_post"):
            spec.geom(name).rgba = [0.22, 0.23, 0.26, 1]
        self.model = spec.compile()
        m = self.model
        m.vis.global_.offwidth, m.vis.global_.offheight = 1920, 1080
        m.vis.quality.offsamples = 8            # smoother edges
        m.vis.quality.shadowsize = 8192         # sharper shadows
        self.data = mujoco.MjData(m)
        self.renderer = mujoco.Renderer(m, H, W)
        self.frames = []
        self.log = []
        self.markers = [i for i in range(m.nsite) if m.site(i).name.startswith("hole_")]
        self.marker_pos0 = m.site_pos[self.markers].copy()
        self.angle = 0.0

    # ----- scene ---------------------------------------------------------------
    def turn_racket(self, deg):
        lift = np.array([0.0, 0.0, RACKET_HEIGHT])
        set_turntable(self.model, deg)
        self.model.site_pos[self.markers] = (self.marker_pos0 - lift) @ rotz(deg).T + lift
        self.angle = deg

    def camera(self, lookat, distance, azimuth, elevation):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        return cam

    def closeup_camera(self, hole):
        d = np.array(hole["world"]["direction"])
        az = np.degrees(np.arctan2(d[1], d[0])) + 90
        return self.camera(hole["world"]["entry"], 0.16, az, -22)

    # ----- frames ----------------------------------------------------------------
    def grab(self, cam, caption, sub=None, speed=None, renderer=None):
        r = renderer or self.renderer
        r.update_scene(self.data, cam)
        img = Image.fromarray(r.render())
        if renderer is not None:
            return img
        draw = ImageDraw.Draw(img, "RGBA")
        lines = [(caption, FONT)] + ([(sub, FONT_SMALL)] if sub else [])
        width = max(draw.textlength(t, font=f) for t, f in lines) + 36
        height = 22 + sum(f.size + 10 for _, f in lines)
        draw.rounded_rectangle([24, 24, 24 + width, 24 + height], 10, fill=(15, 20, 25, 185))
        y = 36
        for text, font in lines:
            draw.text((42, y), text, font=font, fill=(255, 255, 255, 255))
            y += font.size + 10
        if speed:
            tag = f"{speed:g}x speed"
            tw = draw.textlength(tag, font=FONT_SMALL)
            draw.rounded_rectangle([W - tw - 60, 24, W - 24, 66], 10, fill=(15, 20, 25, 185))
            draw.text((W - tw - 42, 32), tag, font=FONT_SMALL, fill=(255, 255, 255, 255))
        self.frames.append(np.asarray(img))

    def hold(self, seconds, cam, caption, sub=None):
        mujoco.mj_forward(self.model, self.data)
        for _ in range(int(seconds * FPS)):
            self.grab(cam, caption, sub)

    # ----- one hole: plan (with checks), then simulate and record --------------------
    def do_hole(self, ev, name):
        h = next(h for h in ev.holes if h["name"] == name)
        # Like the turntable study: try a few start poses (the previous hole's pose, home, random ones)
        # and keep the first plan that also passes a physics test run. Some arm poses are close to a
        # singularity: the motors lag and the probe drifts into the wall. If none passes, the last plan
        # is recorded anyway, and the failure shows in the log and on screen.
        plan = None
        for warm in [getattr(self, "last_q", None), None] + list(ev.random_seeds[:6]):
            cand = ev.evaluate_hole(h, warm)
            if cand["level"] < 2:
                continue
            plan = cand
            if ev.verify_in_physics(h, cand["path"], cand.get("approach_path"))[0]:
                break
        if plan is None:
            self.log.append(f"{name} at {self.angle:.0f} deg: NOT DONE, planning failed")
            return None
        self.last_q = plan["path"][0]
        m, d = self.model, self.data
        qs, aq = plan["path"], plan["approach_path"]
        d.qpos[:] = 0
        d.qvel[:] = 0
        d.qpos[ARM] = aq[0]
        d.ctrl[ARM] = aq[0]
        d.ctrl[7] = 0.0
        mujoco.mj_forward(m, d)
        monitor = Monitor(m, [h])
        _, approach, through = ev.targets(h)
        push = np.linalg.norm(through - approach)
        segments = [("settle", Segment("settle", [aq[0]], SETTLE_TIME)),
                    ("approach", Segment("approach", aq, (FAR_DIST - APPROACH_DIST) / 0.02)),
                    ("insert", Segment("insert", qs, push / INSERT_SPEED, name)),
                    ("retract", Segment("retract", qs[::-1] + aq[::-1], (push + FAR_DIST - APPROACH_DIST) / 0.03))]
        wide = self.camera(**WIDE)
        caption = f"Racket at {self.angle:.0f}°  ·  cross-string hole {name}"
        for phase, seg in segments:
            speed = SPEED.get(phase)
            steps_per_frame = int(round(speed / FPS / m.opt.timestep)) if speed else None
            close = phase == "insert" and name in CLOSEUP
            cam = self.closeup_camera(h) if close else wide
            sub = {"approach": "approaching along the hole axis",
                   "insert": "close-up: rigid probe passing through the hole" if close else "pushing the probe through",
                   "retract": "pulling back"}.get(phase)
            start, k = d.time, 0
            while d.time - start < seg.duration:
                d.ctrl[ARM] = seg.q_at(d.time - start)
                mujoco.mj_step(m, d)
                monitor.update(d, seg)
                k += 1
                if steps_per_frame and k % steps_per_frame == 0:
                    self.grab(cam, caption, sub, speed)
        r = monitor.results[name]
        ok = r["max_depth"] > 0.010 and not r["contacts"] and not monitor.other_contacts
        self.log.append(f"{name} at {self.angle:.0f} deg: {'passed' if ok else 'FAILED'} - tip {r['max_depth']*1000:.1f} mm "
                        f"past the exit, max off-center {r['max_offset']*1000:.2f} mm, "
                        f"racket contacts: {len(r['contacts']) + len(monitor.other_contacts)}")
        if not ok:
            self.hold(1.0, wide, caption, "contact with the racket detected (see demo_log.txt)")
        return plan, h

    # ----- parking pose for the turn -----------------------------------------------------
    def park(self, ev):
        """Find a pose where the arm stays clear of the racket during the whole turn.
        The racket handle reaches 0.515 m from the turntable axis but the robot base
        is only 0.32 m from it, so the turning racket sweeps over the robot: the arm
        has to turn away and stay low. Candidates are checked with every racket
        collision box inflated by 2 cm, at 61 angles from 0 to 180 deg."""
        racket = [g for g in range(ev.model.ngeom) if ev.model.geom(g).name.startswith("racket_col_")]
        margin0 = ev.model.geom_margin[racket].copy()
        ev.model.geom_margin[racket] = 0.02
        home = self.model.key_qpos[0, ARM]
        found = None
        try:
            for q0 in (2.4, -2.4, 2.0, -2.0, 2.8, -2.8):
                for q1 in (0.9, 1.1, 1.3, 0.6):
                    for q3 in (-1.4, -1.0, -0.8, -1.8):
                        q = home.copy()
                        q[0], q[1], q[3] = q0, q1, q3
                        clear = True
                        for deg in np.linspace(0, 180, 61):
                            set_turntable(ev.model, deg)
                            if ev.collision(q):
                                clear = False
                                break
                        if clear:
                            found = q
                            break
                    if found is not None:
                        break
                if found is not None:
                    break
        finally:
            ev.model.geom_margin[racket] = margin0
            set_turntable(ev.model, ev.angle)
        if found is None:
            raise SystemExit("No parking pose keeps 2 cm from the turning racket")
        q = found
        self.data.qpos[:] = 0
        self.data.qvel[:] = 0
        self.data.qpos[ARM] = q
        self.data.ctrl[ARM] = q
        mujoco.mj_forward(self.model, self.data)
        self.log.append(f"parking pose for the turn {np.round(q, 2).tolist()}: at least 2 cm from the racket "
                        "at every angle 0-180 deg (61 checks)")


def main():
    OUT.mkdir(exist_ok=True)
    demo = Demo()
    wide = demo.camera(**WIDE)

    # 1) Overview: slow camera orbit around the robot and the racket.
    demo.data.qpos[ARM] = demo.model.key_qpos[0, ARM]
    mujoco.mj_forward(demo.model, demo.data)
    n = int(3.0 * FPS)
    for i in range(n):
        cam = demo.camera(WIDE["lookat"], 1.9 - 0.5 * i / n, -20 + 50 * i / n, -25 - 10 * i / n)
        demo.grab(cam, "Franka Panda + tennis racket on a turntable",
                  "goal: pass a rigid probe through the cross-string holes")

    # 2) Three holes with the racket at 0 deg.
    ev0 = TurntableEvaluator(0)
    shot_plan = None
    for name in HOLES[0]:
        res = demo.do_hole(ev0, name)
        if res and name == HOLES[0][1]:
            shot_plan = res

    # 3) Turn the racket 180 deg (robot parked, checked for collisions).
    demo.park(ev0)
    n = int(2.5 * FPS)
    for i in range(n + 1):
        u = i / n
        demo.turn_racket(180 * (u * u * (3 - 2 * u)))
        mujoco.mj_forward(demo.model, demo.data)
        demo.grab(wide, "Turntable: the racket turns 180°", "like a real stringing machine; the robot stays fixed")

    # 4) Three holes after the turn.
    ev180 = TurntableEvaluator(180)
    close_plan = None
    for name in HOLES[180]:
        res = demo.do_hole(ev180, name)
        if res and name == "C19+y":
            close_plan = res

    # 5) End card.
    counts = json.loads((HERE / "results" / "results.json").read_text())["counts"]["combined"]
    demo.hold(2.0, wide, f"Result: {counts['verified']} / 38 cross-string holes accessible",
              "one fixed Franka Panda + racket turned 0° / 180° (physics-verified, Blade 98 racket v3)")

    # Video files.
    for path, kw in [(OUT / "turntable_demo.mp4", dict(codec="libx264", pixelformat="yuv420p", quality=8)),
                     (OUT / "turntable_demo.webm", dict(codec="libvpx-vp9", pixelformat="yuv420p",
                                                        output_params=["-b:v", "3M"]))]:
        with imageio.get_writer(path, fps=FPS, macro_block_size=1, **kw) as writer:
            for f in demo.frames:
                writer.append_data(f)

    # High-quality screenshots (1920x1080), probe inside a hole.
    with mujoco.Renderer(demo.model, 1080, 1920) as big:
        for (plan, h), angle, cam_fn, fname in [
                (shot_plan, 0, lambda h: demo.camera([0.10, -0.05, 0.47], 1.25, 30, -32), "screenshot_overview.png"),
                (close_plan, 180, demo.closeup_camera, "screenshot_closeup.png")]:
            demo.turn_racket(angle)
            demo.data.qpos[:] = 0
            q = plan["path"][min(int(round((APPROACH_DIST + h["length"] / 2) * 1000)), len(plan["path"]) - 1)]
            demo.data.qpos[ARM] = q
            demo.data.qpos[7:9] = 0.001
            mujoco.mj_forward(demo.model, demo.data)
            demo.grab(cam_fn(h), "", renderer=big).save(OUT / fname)

    seconds = len(demo.frames) / FPS
    demo.log.append(f"video: {len(demo.frames)} frames, {seconds:.1f} s at {FPS} fps")
    (OUT / "demo_log.txt").write_text("\n".join(demo.log) + "\n")
    print("\n".join(demo.log))


if __name__ == "__main__":
    main()
