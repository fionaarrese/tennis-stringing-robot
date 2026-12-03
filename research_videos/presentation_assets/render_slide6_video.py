r"""render_slide6_video.py - <= 30 s knot-tying video for slide 6, rendered ONLY from recorded MuJoCo states:
  handoff   six_mains/checkpoints/knot_autonomous_final/states_a1.pkl  (H0-H5, corrected geometry, tray in place)
  feeding   six_mains/checkpoints/knot_autonomous_final/states_t3.pkl  (F1, resumed from _a1 after_H5r, tray lowered 0.35 m)
  Parnell   six_mains/checkpoints/knot_final_assisted/states_init_1.pkl + states_robot_1.pkl (human-initialised loose
            Parnell, Panda 2 tightens R1-R4, releases; frames stop before the 20 N diagnostic load)
Each scene is built exactly as its run built it (no physics stepped, no planning): a1 and the Parnell scene first, then
kaf_tray is imported (it patches the scene builder) for the t3 scene. Style as 08_main_stringing_presentation.mp4.
    .venv\Scripts\python.exe research_videos\presentation_assets\render_slide6_video.py [--preview out.png]
"""
import pickle
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
P = OUT.parents[1]
EXP = P / "six_mains" / "experimental"
for p in ("knot_autonomous_final", "knot_final_assisted", "knot_dual_panda_official", "knot_dual_panda", "knot_physics_refined"):
    sys.path.insert(0, str(EXP / p))
import kaf_run  # noqa: E402  (corrected geometry, placement)
import kdo_run as R  # noqa: E402
K = kaf_run.K
CKA = K.SIX / "checkpoints" / "knot_autonomous_final"
CKF = K.SIX / "checkpoints" / "knot_final_assisted"
W, H, FPS = 1920, 1080, 30
F_LAB = ImageFont.truetype("arialbd.ttf", 40)
F_TAG = ImageFont.truetype("arialbd.ttf", 32)
F_SUB = ImageFont.truetype("arialbd.ttf", 30)
F_SM = ImageFont.truetype("arial.ttf", 26)
F_RES = ImageFont.truetype("arialbd.ttf", 44)


def bg(h, w):
    y = np.linspace(0, 1, h)[:, None, None]
    top, bot = np.array([246, 247, 249]), np.array([222, 225, 230])
    return np.broadcast_to(top + (bot - top) * y, (h, w, 3)).astype(np.uint8)


BG = bg(H, W)


class Scene:
    def __init__(self, run):
        self.run, self.m = run, run.m
        m = self.m
        self.d = mujoco.MjData(m)
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        m.vis.quality.shadowsize = 8192
        m.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
        m.vis.headlight.diffuse[:] = [0.55, 0.55, 0.55]
        m.vis.headlight.specular[:] = [0.15, 0.15, 0.15]
        for g in range(m.ngeom):
            nm, bn = m.geom(g).name, m.body(m.geom_bodyid[g]).name
            if nm.startswith("tail_g"):
                m.geom_rgba[g] = (0.88, 0.10, 0.50, 1.0)
            elif nm.startswith("anchor_g"):
                m.geom_rgba[g] = (0.62, 0.12, 0.55, 1.0)
            elif bn.startswith("tf7000_clampA"):
                m.geom_rgba[g] = (1.0, 0.47, 0.16, 1.0)
            elif bn.startswith("tf7000_clampB"):
                m.geom_rgba[g] = (0.27, 0.88, 0.47, 1.0)
        self.floor = np.array([g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE] or [-5])
        self.ren = mujoco.Renderer(m, H, W)
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0
        F = run.F
        self.F = F
        self.az0 = float(np.degrees(np.arctan2(-F.w[1], -F.w[0])))

    def cam(self, look_uvw, azd, el, dist):
        F = self.F
        look = F.O + F.u * look_uvw[0] + F.v * look_uvw[1] + F.w * look_uvw[2]
        return (look, self.az0 + azd, el, dist)

    def draw(self, q, cs):
        m, d = self.m, self.d
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        c = mujoco.MjvCamera()
        c.lookat[:] = cs[0]
        c.azimuth, c.elevation, c.distance = cs[1], cs[2], cs[3]
        r = self.ren
        r.disable_segmentation_rendering()
        r.update_scene(d, camera=c, scene_option=self.opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        img = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera=c, scene_option=self.opt)
        seg = r.render()[:, :, 0]
        mask = (seg >= 0) & ~np.isin(seg, self.floor)
        out = BG.copy()
        out[mask] = img[mask]
        return out


def box(dr, xy, text, font, fill=(255, 255, 255), col=(30, 32, 38), outline=(70, 76, 90)):
    bb = dr.textbbox((0, 0), text, font=font)
    x, y = xy
    rect = [x, y, x + bb[2] + 40, y + bb[3] + 26]
    dr.rounded_rectangle(rect, radius=14, fill=fill, outline=outline, width=3)
    dr.text((x + 20, y + 12), text, font=font, fill=col)
    return rect


def overlay(arr, label, tag=None, sub=None, speed=None, tagcol=(255, 190, 40)):
    im = Image.fromarray(arr)
    dr = ImageDraw.Draw(im)
    y = 26
    if label:
        r = box(dr, (28, y), label, F_LAB)
        if tag:
            box(dr, (r[2] + 16, y + 4), tag, F_TAG, fill=tagcol, outline=tagcol)
        y = r[3] + 12
    if sub:
        box(dr, (28, y), sub, F_SUB, col=(40, 44, 54), outline=(255, 255, 255))
    if speed:
        s = f"recorded simulation, {speed:.0f}x speed" if speed >= 1.5 else "recorded simulation, real time"
        tw = dr.textlength(s, font=F_SM)
        dr.rounded_rectangle([W - 44 - tw, H - 60, W - 16, H - 18], radius=8, fill=(255, 255, 255))
        dr.text((W - 30 - tw, H - 54), s, font=F_SM, fill=(70, 74, 84))
    return np.asarray(im)


def load_states(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def pick(states, t0, t1, n):
    rows = [r for r in states if t0 - 1e-6 <= r[0] <= t1 + 1e-6]
    idx = np.linspace(0, len(rows) - 1, n).round().astype(int)
    return [rows[i] for i in idx], (rows[-1][0] - rows[0][0])


def sub_handoff(lab):
    if lab.startswith("H0"):
        return "Panda 2 grasps the free string"
    if lab.startswith("H1"):
        return "Panda 2 passes the tip beneath the anchor string"
    if lab.startswith("H2"):
        return "Panda 1 receives the tip (Panda 2 still holds)"
    if lab.startswith("H3"):
        return "both hold - Panda 2 eases its grip"
    return "Panda 2 releases and retreats; Panda 1 holds"


def sub_parnell(lab):
    if lab.startswith("I1"):
        return "loose Parnell placed by hand (separate experiment)"
    if lab.startswith("R1"):
        return "Panda 2 grasps the free tail"
    if lab.startswith("R2"):
        return "Panda 2 tightens the knot (up to 6 N)"
    if lab.startswith("R4 watch"):
        return "Panda 2 released - knot left alone"
    return "Panda 2 releases and retreats"


def main():
    preview = "--preview" in sys.argv
    t0 = time.time()
    # ---- scenes (order matters: kaf_tray patches the builder for the t3 scene only)
    sa = Scene(R.make_run("_v6a", R.placement()))
    sp = Scene(K.make_run("_v6p")[0])
    import kaf_tray  # noqa: F401
    st = Scene(R.make_run("_v6t", R.placement()))
    A1 = load_states(CKA / "states_a1.pkl")
    T3 = load_states(CKA / "states_t3.pkl")
    PN = load_states(CKF / "states_init_1.pkl") + load_states(CKF / "states_robot_1.pkl")
    print("scenes", round(time.time() - t0), "s; nq", sa.m.nq, st.m.nq, sp.m.nq, flush=True)

    WIDE = sa.cam((0, -0.10, 0.25), -55, -28, 1.70)
    HAND = sa.cam((0, -0.01, 0.05), -45, -25, 0.40)
    FEED = st.cam((0, 0.02, 0.07), 200, -25, 0.50)
    PARN = sp.cam((0, -0.002, 0.03), 20, -18, 0.13)
    KNOT = sp.cam((0, -0.002, 0.0), 20, -18, 0.075)

    segs = []          # (scene, rows, cam or callable, label, tag, subfn, speed, tagcol)
    rows, _ = pick(A1, 0.17, 0.84, 90)
    segs.append(("orbit", sa, rows, WIDE, "Dual-arm manipulation", None, lambda l: None, None, None))
    rows, sim = pick(A1, 0.17, 27.03, 210)
    segs.append(("plain", sa, rows, HAND, "Cooperative string handoff", "VALIDATED", sub_handoff, sim / 7.0, (120, 210, 140)))
    rows, sim = pick(T3, 27.47, 78.86, 180)
    segs.append(("plain", st, rows, FEED, "Coordinated feeding and pull-through", "PARTIAL PROGRESS",
                 lambda l: "Panda 2 feeds the loop, Panda 1 takes up - no knot formed yet", sim / 6.0, (255, 190, 40)))
    rows_i, _ = pick(PN, 0.0, 0.97, 30)
    rows_r, sim = pick(PN, 1.0, 27.50, 270)
    segs.append(("plain", sp, rows_i + rows_r, PARN, "Human-initialized knot - robotic tightening", "SEPARATE EXPERIMENT",
                 sub_parnell, (sim + 1.0) / 10.0, (130, 170, 235)))
    final_q = [r for r in PN if r[0] <= 27.50][-1]

    wr = None
    tiles = []
    if not preview:
        import imageio_ffmpeg
        wr = imageio_ffmpeg.write_frames(str(OUT / "13_knot_tying_presentation.mp4"), (W, H), fps=FPS, codec="libx264",
                                         pix_fmt_out="yuv420p", quality=None, macro_block_size=8,
                                         output_params=["-crf", "20", "-preset", "fast", "-profile:v", "high", "-level", "4.1",
                                                        "-movflags", "+faststart"])
        wr.send(None)
    n_tot = 0
    for kind, sc, rows, cs, label, tag, subf, speed, tagcol in segs:
        sel = rows if not preview else [rows[len(rows) // 2]]
        for i, r in enumerate(sel):
            c = cs
            if kind == "orbit":
                frac = (rows.index(r) if not preview else len(rows) // 2) / max(len(rows) - 1, 1)
                c = (cs[0], cs[1] - 12 + 24 * frac, cs[2], cs[3])
            fr = overlay(sc.draw(r[1], c), label, tag, subf(r[2]), speed, tagcol or (255, 190, 40))
            if preview:
                tiles.append(Image.fromarray(fr))
            else:
                wr.send(np.ascontiguousarray(fr))
                n_tot += 1
                if label.startswith("Cooperative") and r[2].startswith("H3") and not (OUT / "14_dual_panda_handoff.png").exists():
                    Image.fromarray(overlay(sc.draw(r[1], c), "Cooperative string handoff", None, "both Pandas hold the string during the handoff")).save(
                        OUT / "14_dual_panda_handoff.png")
        print(label, len(rows), "frames", round(time.time() - t0), "s", flush=True)
    # ---- final result (validated stable state after robot release, before any diagnostic load)
    arr = sp.draw(final_q[1], KNOT)
    im = Image.fromarray(overlay(arr, "Tightened Parnell after robot release", "HUMAN-INITIALIZED", None, None, (130, 170, 235)))
    dr = ImageDraw.Draw(im)
    lines = [("Robot tightening: up to 6 N", (30, 32, 38)), ("Stable under 10 N test load", (30, 32, 38)),
             ("Autonomous knot formation: ongoing", (150, 60, 20))]
    bw = max(dr.textlength(t_, font=F_RES) for t_, _ in lines) + 60
    x0, y0 = W - 40 - bw, 640
    dr.rounded_rectangle([x0, y0, W - 40, y0 + 250], radius=18, fill=(255, 255, 255), outline=(70, 76, 90), width=3)
    for i, (t_, col) in enumerate(lines):
        dr.text((x0 + 30, y0 + 24 + i * 66), t_, font=F_RES, fill=col)
    note = "Holding loads applied with a diagnostic actuator (5 N, 10 N held; slipped at 20 N)."
    tw = dr.textlength(note, font=F_SM)
    dr.rounded_rectangle([W - 44 - tw, H - 60, W - 16, H - 18], radius=8, fill=(255, 255, 255))
    dr.text((W - 30 - tw, H - 54), note, font=F_SM, fill=(70, 74, 84))
    fa = np.asarray(im)
    if preview:
        tiles.append(im)
        cols = 3
        sh = Image.new("RGB", (640 * cols, 360 * ((len(tiles) + cols - 1) // cols)), "white")
        for i, t in enumerate(tiles):
            sh.paste(t.resize((640, 360)), ((i % cols) * 640, (i // cols) * 360))
        sh.save(sys.argv[-1])
        return
    plain = Image.fromarray(sp.draw(final_q[1], KNOT))
    Image.fromarray(overlay(np.asarray(plain), "Tightened Parnell after robot release (human-initialized)", None,
                            "stable state before the diagnostic load tests")).save(OUT / "15_final_parnell_knot.png")
    for _ in range(int(3.9 * FPS)):
        wr.send(np.ascontiguousarray(fa))
        n_tot += 1
    wr.close()
    print("frames", n_tot, "duration", round(n_tot / FPS, 3), "s; final state t", final_q[0], final_q[2], round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
