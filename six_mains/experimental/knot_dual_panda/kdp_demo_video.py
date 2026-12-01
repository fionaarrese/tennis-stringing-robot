r"""kdp_demo_video.py - presentation video of the short-tail dual-Panda tie-off attempt, rendered ONLY from recorded MuJoCo
states of ONE continuous run (tag _s1: H0-H4 validated, then the H5 guide opening stopped by the safety monitor).
1920x1080, 30 fps. Output research_videos/knot_dual_panda_short/ (dual_panda_knot_demo.mp4, screenshots/); refuses to
overwrite. Also writes stage-named copies of the validated checkpoints.
"""
import pickle
import shutil

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import kdp_core as C
import kdp_short as KS2

OUT = C.SIX.parent / "research_videos" / "knot_dual_panda_short"
W_, H_ = 1920, 1080
FPS = 30
CKD = C.CK


def font(sz):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, sz)
        except Exception:
            pass
    return ImageFont.load_default()


F_BIG, F_MED, F_SM = font(44), font(28), font(22)
COL = {"VALIDATED": (40, 170, 70), "FAILED": (200, 40, 40), "PARTIAL": (230, 150, 20), "ASSISTED INITIALIZATION": (60, 110, 210),
       "REPLAY": (110, 110, 110)}


def stage_of(label):
    return label.split(" ")[0]


STAGE_NAME = {"H0": "1  Panda 2 grasps the free tail", "H1": "2  Panda 2 pushes the tip under the anchor",
              "H2": "3  Panda 1 grasps the emerging tip below the frame", "H3": "4  Handoff: Panda 2 releases only after Panda 1 holds",
              "H4": "5  Panda 1 pulls the tail through, Panda 2 guides the loop", "H5": "6  Panda 2 opens its guide"}


class Sink:
    """list-like frame sink that writes each frame immediately (append, +=, len)."""

    def __init__(self, writer):
        self.w, self.n = writer, 0

    def append(self, fr):
        self.w.append_data(fr)
        self.n += 1
        if self.n % 100 == 0:
            import psutil
            avail = psutil.virtual_memory().available / 1e9
            print(f"frame {self.n}  free RAM {avail:.2f} GB", flush=True)
            if avail < 1.5:
                self.w.close()
                raise SystemExit(f"stopped cleanly at frame {self.n}: only {avail:.2f} GB RAM free")

    def __iadd__(self, frs):
        for fr in frs:
            self.append(fr)
        return self

    def __len__(self):
        return self.n

    def close(self):
        self.w.close()


def main():
    pl = KS2.placement()
    run = KS2.make_run("_demo", pl)
    m = run.m
    m.vis.global_.offwidth, m.vis.global_.offheight = W_, H_
    ren_big = mujoco.Renderer(m, 1080, 1280)
    ren_sm = mujoco.Renderer(m, 540, 640)
    d2 = mujoco.MjData(m)
    F = run.F
    with open(CKD / "states_s1.pkl", "rb") as f:
        states = pickle.load(f)
    t_h = {}
    for k in ("H0", "H1", "H2", "H3", "H4"):
        with open(CKD / f"dual_s1_after_{k}.pkl", "rb") as f:
            t_h[k] = pickle.load(f)["time"]
    t_valid = t_h["H4"]
    w = F.w
    az = float(np.degrees(np.arctan2(-w[1], -w[0])))

    def cam(look, azd, el, dist):
        c = mujoco.MjvCamera()
        c.lookat[:] = look
        c.azimuth, c.elevation, c.distance = az + azd, el, dist
        return c

    CAM_CLOSE = cam(F.O + F.v * -0.03, 0, -12, 0.24)
    CAM_KNOT = cam(F.O + F.v * -0.01 + F.w * 0.003, 25, -8, 0.10)
    CAM_OVER = cam(F.O + F.v * -0.1, 35, -30, 1.7)
    CAM_TOP = cam(F.O + F.v * -0.05, 160, -55, 0.9)

    def compose(qpos, big_cam, tag, title, sub, t_):
        d2.qpos[:] = qpos
        mujoco.mj_forward(m, d2)
        ren_big.update_scene(d2, big_cam)
        big = ren_big.render()
        ren_sm.update_scene(d2, CAM_OVER)
        s1 = ren_sm.render()
        ren_sm.update_scene(d2, CAM_TOP)
        s2 = ren_sm.render()
        img = np.zeros((H_, W_, 3), np.uint8)
        img[:, :1280] = big
        img[:540, 1280:] = s1
        img[540:, 1280:] = s2
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 1280, 96], fill=(0, 0, 0))
        dr.text((16, 8), title, font=F_MED, fill=(255, 255, 255))
        dr.text((16, 50), sub, font=F_SM, fill=(220, 220, 220))
        tw = dr.textlength(tag, font=F_MED)
        dr.rectangle([1280 - tw - 36, 104, 1268, 150], fill=COL.get(tag.split(" ")[0] if not tag.startswith("ASSISTED") else "ASSISTED INITIALIZATION",
                                                                    (90, 90, 90)))
        dr.text((1280 - tw - 22, 110), tag, font=F_MED, fill=(255, 255, 255))
        dr.rectangle([1296, 470, 1904, 530], fill=(200, 40, 40))
        dr.text((1310, 482), "PARTIAL - NO KNOT COMPLETED", font=F_MED, fill=(255, 255, 255))
        dr.rectangle([0, H_ - 40, 1280, H_], fill=(0, 0, 0))
        dr.text((16, H_ - 34), f"t = {t_:6.2f} s (simulation)   two Franka Pandas, existing slim V-groove fingers, refined elastic-plastic "
                               f"string + experimental grommet, tie-off C15-y", font=F_SM, fill=(230, 230, 230))
        dr.text((1296, 8), "overview", font=F_SM, fill=(255, 255, 255))
        dr.text((1296, 548), "tie-off from the throat side", font=F_SM, fill=(255, 255, 255))
        return np.asarray(im)

    def card(lines, n):
        im = Image.new("RGB", (W_, H_), (12, 16, 24))
        dr = ImageDraw.Draw(im)
        y = 120
        for i, (txt, f_, col) in enumerate(lines):
            dr.text((120, y), txt, font=f_, fill=col)
            y += 70 if f_ is F_BIG else 46
        a = np.asarray(im)
        return [a] * n

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "screenshots").mkdir(exist_ok=True)
    vp = OUT / "dual_panda_knot_demo.mp4"
    assert not vp.exists(), f"refusing to overwrite {vp}"
    import imageio.v2 as iio
    frames = Sink(iio.get_writer(vp, fps=FPS, quality=8, macro_block_size=8))       # streamed: frames are not kept in memory
    frames += card([("Dual-Panda tennis tie-off - short free tail (287 mm)", F_BIG, (255, 255, 255)),
                    ("PARTIAL - NO KNOT COMPLETED", F_BIG, (240, 90, 90)),
                    ("Research simulation (MuJoCo), rendered from recorded states of one continuous run", F_MED, (200, 200, 200)),
                    ("", F_SM, (0, 0, 0)),
                    ("Goal: a Parnell tie-off knot outside the frame, tied by two Pandas", F_MED, (220, 220, 220)),
                    ("Reached: push, verified two-robot handoff without springback, guided pull-through (227 -> 105 mm)", F_MED, (120, 220, 140)),
                    ("Not reached: releasing the loop guide, the hitches, tightening and load tests", F_MED, (240, 120, 120)),
                    ("", F_SM, (0, 0, 0)),
                    ("ASSISTED INITIALIZATION: the tail is pre-formed (stress-free loop above the passage, between Panda 2's open fingers).", F_SM, (150, 180, 255)),
                    ("Everything after that is robot motion under the per-step safety monitor.", F_SM, (150, 180, 255))], 6 * FPS)
    shots = {}
    last = None
    for (t_, q, label) in states:
        stg = stage_of(label)
        if t_ <= t_h["H0"] and "settle" in label:
            tag, sub = "ASSISTED INITIALIZATION", "initial tail placed by the experimenter (not robot motion); Panda 2 open around it"
        elif t_ <= t_valid + 1e-6:
            tag, sub = "VALIDATED", label
        else:
            tag, sub = "FAILED", label + "  -> safety stop: open hand pressed 1.05 N on the strand (limit 1 N)"
        frames.append(compose(q, CAM_CLOSE, tag, STAGE_NAME.get(stg, stg), sub, t_))
        last = (q, t_, label, tag, stg)
        if t_ <= t_valid + 1e-6:
            shots[stg] = (q, t_, label)
    q, t_, label, tag, stg = last
    fr = compose(q, CAM_CLOSE, "FAILED", STAGE_NAME.get(stg, stg), "frozen last recorded frame - run stopped by the safety monitor", t_)
    frames += [fr] * (3 * FPS)
    # 0.5x replay of the handoff (frames repeated, labelled)
    rep = [s for s in states if t_h["H2"] - 2.0 <= s[0] <= t_h["H3"] + 0.3]
    for (t_, q, label) in rep:
        fr = compose(q, CAM_KNOT, "REPLAY 0.5x (VALIDATED)", "Handoff close-up: Panda 1 holds below before Panda 2 opens", label, t_)
        frames += [fr, fr]
    # close-up replay of the pull-through at 1x
    rep = [s for s in states if t_h["H3"] <= s[0] <= t_valid]
    for (t_, q, label) in rep[::1]:
        frames.append(compose(q, CAM_KNOT, "REPLAY 1x (VALIDATED)", "Pull-through close-up: the loop is guided by Panda 2 (strand mouth->passage 227 -> 105 mm)", label, t_))
    frames += card([("Result: PARTIAL - NO KNOT COMPLETED", F_BIG, (240, 90, 90)),
                    ("VALIDATED (physics, safety monitor on every step):", F_MED, (120, 220, 140)),
                    ("  Panda 2 grasp 38/40 N - push 60 mm under the anchor - Panda 1 grasp below 39/39 N", F_SM, (220, 220, 220)),
                    ("  release only after Panda 1 holds: tip moved 0.04 mm (no springback) - Panda-Panda clearance 5.5 mm", F_SM, (220, 220, 220)),
                    ("  guided pull-through 122 mm at <= 6 N, slip <= 0.03 mm, frame overlap <= 0.29 mm", F_SM, (220, 220, 220)),
                    ("FAILED / NOT REACHED:", F_MED, (240, 120, 120)),
                    ("  opening the guide: the strand bears on the open finger (1.02-2.6 N > 1 N) or snaps over the frame top edge;", F_SM, (220, 220, 220)),
                    ("  gripping and walking the strand down: Panda-Panda wrist contact (stopped)", F_SM, (220, 220, 220)),
                    ("  no hitch, no Parnell / double half hitch, no tightening, no load test", F_SM, (220, 220, 220)),
                    ("Blocker: the strand must be freed from the guide next to the frame edge while the wrists are 5 mm apart", F_MED, (255, 200, 120))],
                   12 * FPS)
    frames.close()
    for stg, (q, t_, label) in shots.items():
        Image.fromarray(compose(q, CAM_CLOSE, "VALIDATED", STAGE_NAME.get(stg, stg), label, t_)).save(OUT / "screenshots" / f"{stg}_end.png")
        Image.fromarray(compose(q, CAM_KNOT, "VALIDATED", STAGE_NAME.get(stg, stg), label, t_)).save(OUT / "screenshots" / f"{stg}_end_closeup.png")
    Image.fromarray(fr).save(OUT / "screenshots" / "H5_failed_stop.png")
    print("frames", len(frames), "seconds", round(len(frames) / FPS, 1))


if __name__ == "__main__":
    main()
