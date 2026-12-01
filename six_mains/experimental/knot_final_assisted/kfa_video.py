r"""kfa_video.py - presentation video rendered ONLY from recorded MuJoCo states (states_init<tag>.pkl + states_robot<tag>.pkl)
of the final assisted Parnell at 5H. Streams frames to the encoder. Refuses to overwrite.
Output: research_videos/knot_final_assisted/parnell_final_demo.mp4 (1920x1080, 30 fps) + screenshots/.
    .venv\Scripts\python.exe ...\kfa_video.py _1
"""
import json
import pickle
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import kfa_core as K

TAG = sys.argv[1] if len(sys.argv) > 1 else "_1"
OUT = K.SIX.parent / "research_videos" / "knot_final_assisted"
W_, H_, FPS = 1920, 1080, 30


def font(sz):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, sz)
        except Exception:
            pass
    return ImageFont.load_default()


F_BIG, F_MED, F_SM = font(44), font(28), font(22)
ROBOT, HUMAN, DIAG = (40, 160, 70), (60, 110, 210), (215, 130, 20)


def classify(label):
    if label.startswith("I1"):
        return "HUMAN-ASSISTED INITIALIZATION", HUMAN, "loose Parnell placed by the experimenter (not robot-formed); robots folded, physics settling"
    if label.startswith("V DIAG"):
        return "DIAGNOSTIC ACTUATOR LOAD (not robot)", DIAG, label.replace("V DIAGNOSTIC ACTUATOR ", "standing part pulled into the bed: ")
    if label.startswith("V watch"):
        return "DIAGNOSTIC WATCH (no load, no robot)", DIAG, label
    if label.startswith("R4 watch"):
        return "BOTH ROBOTS RELEASED", ROBOT, "knot left alone - no robot contact"
    return "ROBOT ACTION (executed)", ROBOT, label


class Sink:
    def __init__(self, w):
        self.w, self.n = w, 0

    def append(self, fr):
        self.w.append_data(fr)
        self.n += 1
        if self.n % 300 == 0:
            import psutil
            avail = psutil.virtual_memory().available / 1e9
            print(f"frame {self.n} free RAM {avail:.2f} GB", flush=True)
            if avail < 1.5:
                self.w.close()
                raise SystemExit("stopped: low RAM")

    def close(self):
        self.w.close()


def main():
    res = json.loads((K.C.RES / f"run_robot{TAG}.json").read_text())
    states = []
    for nm in (f"init{TAG}", f"robot{TAG}"):
        with open(K.CK / f"states_{nm}.pkl", "rb") as f:
            states += pickle.load(f)
    run, _ = K.make_run("_video")
    m, F = run.m, run.F
    m.vis.global_.offwidth, m.vis.global_.offheight = W_, H_
    big = mujoco.Renderer(m, 1080, 1280)
    sm = mujoco.Renderer(m, 540, 640)
    d2 = mujoco.MjData(m)
    w = F.w
    az = float(np.degrees(np.arctan2(-w[1], -w[0])))

    def cam(look, azd, el, dist):
        c = mujoco.MjvCamera()
        c.lookat[:] = look
        c.azimuth, c.elevation, c.distance = az + azd, el, dist
        return c

    CAM_KNOT = cam(F.O + F.v * -0.002, 20, -18, 0.065)
    CAM_OVER = cam(F.O + F.w * 0.10 + F.v * -0.05, 35, -30, 1.6)
    CAM_SIDE = cam(F.O + F.w * 0.05, 70, -10, 0.35)

    def compose(q, tag, col, title, sub, t_):
        d2.qpos[:] = q
        mujoco.mj_forward(m, d2)
        big.update_scene(d2, CAM_KNOT)
        img = np.zeros((H_, W_, 3), np.uint8)
        img[:, :1280] = big.render()
        sm.update_scene(d2, CAM_OVER)
        img[:540, 1280:] = sm.render()
        sm.update_scene(d2, CAM_SIDE)
        img[540:, 1280:] = sm.render()
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 1280, 96], fill=(0, 0, 0))
        dr.text((16, 8), title, font=F_MED, fill=(255, 255, 255))
        dr.text((16, 52), sub[:110], font=F_SM, fill=(220, 220, 220))
        tw = dr.textlength(tag, font=F_MED)
        dr.rectangle([1280 - tw - 36, 104, 1268, 150], fill=col)
        dr.text((1280 - tw - 22, 110), tag, font=F_MED, fill=(255, 255, 255))
        dr.rectangle([0, H_ - 40, 1280, H_], fill=(0, 0, 0))
        dr.text((16, H_ - 34), f"t = {t_:6.2f} s (sim)  official 5H tie-off (M13-head), corrected EXPERIMENTAL geometry (estimated "
                               f"M12 grommet, strip, 3 mm edge)", font=F_SM, fill=(230, 230, 230))
        dr.text((1296, 8), "overview: both Pandas, racket, TF7000", font=F_SM, fill=(255, 255, 255))
        dr.text((1296, 548), "5H tie-off, side view", font=F_SM, fill=(255, 255, 255))
        return np.asarray(im)

    def card(lines, n):
        im = Image.new("RGB", (W_, H_), (12, 16, 24))
        dr = ImageDraw.Draw(im)
        y = 100
        for txt, f_, col in lines:
            f_ = {"big": F_BIG, "med": F_MED, "sm": F_SM}.get(f_, f_) if isinstance(f_, str) else f_
            col = tuple(col)
            dr.text((110, y), txt, font=f_, fill=col)
            y += 68 if f_ is F_BIG else 44
        a = np.asarray(im)
        return [a] * n

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "screenshots").mkdir(exist_ok=True)
    vp = OUT / "parnell_final_demo.mp4"
    assert not vp.exists(), f"refusing to overwrite {vp}"
    import imageio.v2 as iio
    sink = Sink(iio.get_writer(vp, fps=FPS, quality=8, macro_block_size=8))
    for fr in card(res["video_intro"], 7 * FPS):
        sink.append(fr)
    shots = {}
    for row in states:
        t_, q, label = row[0], row[1], row[2]
        tag, col, sub = classify(label)
        title = res["video_titles"].get(label.split(":")[0].split(" ")[0], label.split(":")[0])
        fr = compose(q, tag, col, title, sub, t_)
        sink.append(fr)
        shots[label.split(":")[0].split(" ")[0]] = fr
    for fr in [fr] * (3 * FPS):
        sink.append(fr)
    for fr in card(res["video_outro"], 14 * FPS):
        sink.append(fr)
    sink.close()
    for k, fr in shots.items():
        Image.fromarray(fr).save(OUT / "screenshots" / f"{k}_end.png")
    print("frames", sink.n, "->", vp)


if __name__ == "__main__":
    main()
