r"""
make_final_demo.py - final research demonstration (2026-11-26): the complete chronological progress from the first
threading and the string division through side A (M07, M06), the clamp-role exchange, the ASSISTED end-B
initialization and side B (M09, M10 experiments).

Rendered ONLY from recorded MuJoCo states (joint positions saved by the runs; mj_forward only, nothing simulated):
  six_mains/results/six_recording_pull_through.npz, six_recording_transition_A11.npz   (initial threading, t 1.9-225.7)
  six_mains/checkpoints/<run>/frames_after_<step>.npz                                    (every later step)
Each segment states its source, status (VALIDATED / ASSISTED / DIAGNOSTIC / NOT COMPLETED) and speed-up. Branches are
never spliced as one run: side B continues from m06/after_G3 (its validated start), the M05 / M10 experiments are
separate branches and are labelled so.

Low memory: one part per process (render.sh), frames streamed to the writer, then a lossless join.
    .venv\Scripts\python.exe research_videos\final_mains_demo\make_final_demo.py parts | part <name> | join | shots | check
Output: final_mains_demo.mp4, screenshots/shot_<n>_<name>.png
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIX = ROOT / "six_mains"
sys.path.insert(0, str(SIX))
CK, RES = SIX / "checkpoints", SIX / "results"
FPS, W, H = 30, 1920, 1080
PW, PH = 960, 1080 - 150                     # each 3D panel (header 104 px, footer 46 px)
PARTS_DIR = HERE / "_parts"
SHOTS = HERE / "screenshots"
INK, DIM, BG, PANEL = (236, 239, 245), (150, 158, 176), (11, 14, 21), (25, 29, 39)
TAGC = {"VALIDATED": (70, 200, 110), "ASSISTED": (255, 150, 60), "DIAGNOSTIC": (90, 160, 255), "NOT COMPLETED": (235, 80, 80),
        "INFO": (170, 176, 190)}


def font(sz, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf", int(sz))


# ---------------------------------------------------------------------------------------------------------------
# the storyboard. seg: (source, steps, speed, section, tag, caption, focus, source label)
#   source "rec:<file>" (results recording) or "<checkpoint dir>"; steps: frames_after_<step>.npz in order
#   focus: hole name for the close-up camera, or "wide" / "throat" / "head"
# card: ("card", title, [lines], seconds, tag)
# ---------------------------------------------------------------------------------------------------------------
def storyboard(m10_extra):
    S = []
    S.append(("intro", [
        ("card", "Robotic main-string threading of a tennis racket",
         ["Franka Panda arm  +  Tecnifibre TF7000 stringing machine (two clamps on one rail)  +  racket, in MuJoCo",
          "Goal: thread the main strings automatically, from the centre outwards: M08 (centre), then side A (M07, M06, M05 ...)",
          "and side B (M09, M10, ...), with the TF7000 clamps holding the string between Panda moves.",
          "",
          "Everything shown is replayed from RECORDED simulation states (no animation, no editing of motion).",
          "Each part is labelled:  VALIDATED  |  ASSISTED (manual initialization)  |  DIAGNOSTIC (experiment)  |  NOT COMPLETED"],
         7.0, "INFO"),
        ("seg", "rec:six_recording_pull_through.npz", None, 24, "1  Setup and first threading", "VALIDATED",
         "The Panda threads the 3.3 m string's first end through the centre main M08 (pull-through run, checkpoint after_A2).",
         "wide", "results/six_recording_pull_through.npz (t 1.9-89.1 s)")]))
    S.append(("division", [
        ("seg", "rec:six_recording_transition_A11.npz", None, 24, "2  String division: threading both ends", "VALIDATED",
         "Both ends are threaded into the head (M08-head / M09-head) and the clamps take over (transition run A4P-A11).",
         "M08-head", "results/six_recording_transition_A11.npz (t 89.2-225.7 s)"),
        ("seg", "step_L", ["K1A", "K1B", "K1S", "K1C"], 10, "2  String division: end B released, clamp B moves", "VALIDATED",
         "End B is grasped outside M09-head, drawn out and laid down; clamp B moves under M08 (K1A-K1C).",
         "M08-head", "checkpoints/step_L K1A-K1C"),
        ("seg", "step_L", ["L2", "L3", "L4", "L5", "L6", "L7"], 14, "2  String division: L2-L7 pulling strokes", "VALIDATED",
         "Six validated strokes draw string through M08 until the division point is at M08 (Setting A fingertip contact from L4).",
         "M08-head", "checkpoints/step_L L2-L7"),
        ("seg", "step_L", ["LC"], 3, "2  String division: clamp B closes at M08", "VALIDATED",
         "Clamp B closes on M08 while the Panda holds; the Panda lets go; the division holds. "
         "Result: side A 1.635 m (to end A), side B 1.665 m (to end B).",
         "M08-head", "checkpoints/step_L LC (after_LC)")]))
    S.append(("sideA_M07", [
        ("seg", "m07", ["M1", "M3", "M4"], 12, "3  Side A: M07 threaded", "VALIDATED",
         "End A: grasp beyond clamp A, pull across M07, push out of M07-head (A12-A14).", "M07-head", "checkpoints/m07 M1-M4"),
        ("seg", "nhf", ["Q1", "Q2", "P4", "N2", "N3", "N4", "N5"], 10, "3  Side A: next hole first - into M06-head", "VALIDATED",
         "Long lead, carry round to M06-head, push in past clamp A's spot; clamp A moves to M06 and holds end A.",
         "M06-head", "checkpoints/nhf Q1-N5"),
        ("seg", "nhf", ["T01"], 14, "3  Side A: reserve-loop transfer", "VALIDATED",
         "The M07 reserve loop is transferred into the new M07-M06 head loop.", "M07-head", "checkpoints/nhf T01"),
        ("seg", "nhf_transfer", ["T02", "T03", "T04", "T05", "T06"], 18, "3  Side A: reserve-loop transfer (T02-T06)", "VALIDATED",
         "Five validated transfer strokes; the old loop shrinks to 102 mm.", "M07-head", "checkpoints/nhf_transfer T02-T06"),
        ("seg", "nhf_takeup", ["T07", "TC"], 6, "3  Side A: M07 take-up - PARTIALLY SEATED", "VALIDATED",
         "Adaptive take-up: M07 is threaded but only partially seated (residual loop 71.7 mm, not tensioned).",
         "M07-head", "checkpoints/nhf_takeup T07, TC")]))
    S.append(("sideA_M06", [
        ("seg", "m06", ["G1", "G2", "G3"], 12, "3  Side A: M06 threaded", "VALIDATED",
         "Grasp beyond clamp A, pull across M06, push end A out of M06-throat; clamp A holds M06 (G1-G3).",
         "M06-throat", "checkpoints/m06 G1-G3 (after_G3)"),
        ("seg", "m06", ["G4a", "G4c", "G5a"], 6, "3  Side A: M05 - NOT COMPLETED", "DIAGNOSTIC",
         "Separate branch from after_G3: tail drawn and carried to M05-throat; the push (G5b) failed - the end springs "
         "back out of M05-throat. M05 remains unresolved.", "M05-throat", "checkpoints/m06 G4a, G4c, G5a (experiment)")]))
    S.append(("exchange", [
        ("seg", "side_b", ["X1", "X2", "X3"], 3, "4  Clamp-role exchange", "VALIDATED",
         "From after_G3: clamp A leaves M06 and closes on M08 next to clamp B; clamp B opens and lowers - clamp A now "
         "holds the central division, clamp B is free for side B.", "M08-head", "checkpoints/side_b X1-X3 (after_X3)")]))
    S.append(("init", [
        ("seg", "side_b_manual", ["I1"], 12, "5  End B prepared at M09 - ASSISTED INITIALIZATION", "ASSISTED",
         "NOT a Panda action: a virtual hand (external force <= 0.3 N on end B's first 5 pieces only) draws end B from the "
         "floor into M09-head; the rest of the string moves by physics only.", "wide", "checkpoints/side_b_manual I1 (manual_end_B_initialization)")]))
    S.append(("M09", [
        ("seg", "side_b_manual", ["S9A", "S9B", "S9C"], 6, "6  Side B: M09 - grasp, clamp B, regrasp", "VALIDATED",
         "Autonomous: the Panda grasps end B outside M09-head, clamp B closes on it, the Panda regrasps beyond clamp B.",
         "M09-head", "checkpoints/side_b_manual S9A-S9C"),
        ("seg", "side_b_manual", ["S9D", "S9E"], 12, "6  Side B: M09 threaded", "VALIDATED",
         "Pull across M09 (5 mm/s) and push end B out of M09-throat; clamp B holds M09. M09 THREADED (not tensioned).",
         "M09-throat", "checkpoints/side_b_manual S9D, S9E (after_S9E)")]))
    S.append(("M10", m10_extra))
    S.append(("final", [("final",)]))
    return S


M10_DIAG = [
    ("seg", "side_b_manual", ["T10A_branch1", "T10R_branch1", "T10B_branch1"], 14, "6  Side B: M10 preparation (branch 1)", "DIAGNOSTIC",
     "Tail pulled out of M09-throat along the axis, grasped 75 mm behind the tip, reverse clamp swap (clamp B back on the "
     "division at M08, clamp A to M10-throat).", "M09-throat", "checkpoints/side_b_manual T10A/T10R/T10B_branch1"),
    ("seg", "side_b_m10", ["T10M", "T10Q", "T10N", "T10E"], 5, "6  Side B: M10 tilted insertion + clamp-A handoff", "DIAGNOSTIC",
     "9 deg down / 2.5 deg sideways entry, aim, one guarded push (tip 16 mm past clamp A), clamp A closes before the Panda "
     "lets go - this works, BUT the carry had wrapped the tail round the left throat arm, so M10 could not be pulled across.",
     "M10-throat", "checkpoints/side_b_m10 T10M-T10E (experiment)"),
    ("seg", "side_b_m10r", ["T10A_up9"], 16, "6  Side B: corrected routing - rising pull (M10 NOT COMPLETED)", "DIAGNOSTIC",
     "Redesigned T10A: strokes rising out of M09-throat keep the whole tail ABOVE the handle and both throat arms; it settles "
     "too low (1-8 mm) for a grasp at the insertion lead. M10 is not threaded.", "M09-throat", "checkpoints/side_b_m10r T10A_up9")]

FINAL_LINES = None          # filled from final_status.json (written by the M10 branch / the summary)


# ---------------------------------------------------------------------------------------------------------------
_scene = {}


def scene():
    if not _scene:
        import step_L_test as SL
        run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_final_video")        # model only; writes nothing
        m = run.S.model
        m.vis.global_.offwidth, m.vis.global_.offheight = 2560, 1440
        sg = [m.geom(f"string_g{i}").id for i in range(run.S.n)]
        for i, g in enumerate(sg):
            m.geom_rgba[g] = (0.88, 0.10, 0.50, 1.0)
        for g in range(m.ngeom):
            bn = m.body(m.geom_bodyid[g]).name
            if bn.startswith("tf7000_clampA"):
                m.geom_rgba[g] = (1.0, 0.47, 0.16, 1.0)
            elif bn.startswith("tf7000_clampB"):
                m.geom_rgba[g] = (0.27, 0.88, 0.47, 1.0)
        _scene.update(run=run, m=m, d=mujoco.MjData(m), hw=SL.scene_fc.hole_world, sg=sg, ren={})
    return _scene


def renderer(w, h):
    sc = scene()
    k = (w, h)
    if k not in sc["ren"]:
        sc["ren"][k] = mujoco.Renderer(sc["m"], h, w)
    return sc["ren"][k]


def cam(lookat, dist, az, el):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


def project(c, p, w, h):
    """World point -> pixel in a free-camera render (MuJoCo's free-camera convention)."""
    sc = scene()
    az, el = math.radians(c.azimuth), math.radians(c.elevation)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pos = np.asarray(c.lookat) - fwd * c.distance
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    v = np.asarray(p) - pos
    z = v @ fwd
    if z <= 1e-4:
        return None
    f = (h / 2) / math.tan(math.radians(sc["m"].vis.global_.fovy) / 2)
    return (w / 2 + f * (v @ right) / z, h / 2 - f * (v @ up) / z)


def cams_for(focus):
    sc = scene()
    top = cam(np.array([0.0, 0.02, 1.045]), 0.62, 0, -72)
    if focus == "wide":
        return cam(np.array([0.15, -0.35, 0.80]), 1.75, 60, -14), top
    e = np.asarray(sc["hw"](focus)["entry"])
    out = -np.asarray(sc["hw"](focus)["dir"])
    return cam(e + out * 0.03, 0.46, 60 if out[1] < 0 else 300, -40), top


def labels(dr, c, w, h, ox):
    sc = scene()
    m, d = sc["m"], sc["d"]
    f = font(20, True)
    for name, col, txt in (("tf7000_clampA_jaw0", (255, 140, 60), "clamp A"), ("tf7000_clampB_jaw0", (90, 230, 130), "clamp B")):
        p = d.xpos[m.body(name).id]
        uv = project(c, p, w, h)
        if uv is None or not (0 <= uv[0] < w and 0 <= uv[1] < h):
            continue
        x, y = uv[0] + ox, uv[1] + 104
        tx, ty = x + 40, y - 46
        dr.line([(tx, ty + 12), (x, y)], fill=col, width=3)
        dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=col)
        dr.rectangle([tx - 4, ty - 2, tx + dr.textlength(txt, font=f) + 4, ty + 24], fill=(8, 10, 16))
        dr.text((tx, ty), txt, font=f, fill=col)


def frame(q, item, t, speed):
    sc = scene()
    m, d = sc["m"], sc["d"]
    _, src, steps, sp, section, tag, caption, focus, srclab = item
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    c_left, c_right = cams_for(focus)
    rl = renderer(PW, PH)
    rl.update_scene(d, c_left)
    a = rl.render()
    rl.update_scene(d, c_right)
    b = rl.render()
    im = Image.new("RGB", (W, H), BG)
    im.paste(Image.fromarray(a), (0, 104))
    im.paste(Image.fromarray(b), (PW, 104))
    dr = ImageDraw.Draw(im)
    labels(dr, c_left, PW, PH, 0)
    labels(dr, c_right, PW, PH, PW)
    dr.rectangle([0, 0, W, 104], fill=(12, 15, 22))
    dr.text((24, 12), section, font=font(34, True), fill=INK)
    col = TAGC[tag]
    tw = dr.textlength(tag, font=font(26, True))
    dr.rounded_rectangle([W - tw - 52, 14, W - 20, 56], radius=8, fill=col)
    dr.text((W - tw - 36, 20), tag, font=font(26, True), fill=(10, 12, 16))
    fs = 22
    while fs > 15 and dr.textlength(caption, font=font(fs)) > W - 48:     # fit the caption (render 1 cut long ones)
        fs -= 1
    dr.text((24, 62 + (22 - fs) // 2), caption, font=font(fs), fill=(255, 196, 90) if tag != "ASSISTED" else (255, 150, 90))
    dr.rectangle([0, H - 46, W, H], fill=(12, 15, 22))
    dr.text((24, H - 38), f"sim t {t:7.2f} s   x{speed} speed   |   left: close-up   right: the string bed from above   |   "
                          f"source: {srclab}", font=font(20), fill=DIM)
    return im


def card(title, lines, tag, sub=None):
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 8], fill=TAGC[tag])
    dr.text((120, 150), title, font=font(56, True), fill=INK)
    if sub:
        dr.text((120, 230), sub, font=font(30), fill=DIM)
    y = 320
    for ln in lines:
        if isinstance(ln, tuple):
            txt, colr = ln
        else:
            txt, colr = ln, INK
        dr.text((120, y), txt, font=font(30, txt.isupper() and len(txt) < 40), fill=colr)
        y += 50
    return im


def final_cards():
    st = json.loads((HERE / "final_status.json").read_text())
    rows = [("Main", "Status"), *[(k, v) for k, v in st["mains"]]]
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 8], fill=TAGC["INFO"])
    dr.text((120, 90), "Result: " + st["headline"], font=font(50, True), fill=INK)
    y = 200
    for i, (a_, b_) in enumerate(rows):
        f = font(30, i == 0)
        col = INK if i == 0 else ((90, 220, 120) if "THREADED" in b_ and "NOT" not in b_ else (255, 184, 40) if "PARTIAL" in b_ or "partial" in b_ else (235, 90, 90))
        dr.text((140, y), a_, font=f, fill=INK)
        dr.text((360, y), b_, font=f, fill=col if i else INK)
        y += 56
    y += 20
    for ln in st["notes"]:
        dr.text((140, y), ln, font=font(26), fill=DIM)
        y += 40
    im2 = card("Limitations and next steps", st["limitations"], "INFO")
    return [(im, 9.0), (im2, 9.0)]


# ---------------------------------------------------------------------------------------------------------------
def load_frames(src, steps):
    if src.startswith("rec:"):
        z = np.load(RES / src[4:])
        yield z["qpos"], z["t"]
        return
    for s_ in steps:
        z = np.load(CK / src / f"frames_after_{s_}.npz")
        yield z["qpos"], z["t"]


def part_items(name):
    m10 = json.loads((HERE / "m10_segments.json").read_text()) if (HERE / "m10_segments.json").exists() else None
    for pn, items in storyboard([tuple(x) for x in m10] if m10 else M10_DIAG):
        if pn == name:
            return items
    raise SystemExit(f"no part {name}")


def render_part(name, check=False):
    PARTS_DIR.mkdir(exist_ok=True)
    items = part_items(name)
    out = PARTS_DIR / f"{name}.mp4"
    wr = None if check else imageio.get_writer(out, fps=FPS, codec="libx264", quality=9, macro_block_size=8)
    n = 0
    for it in items:
        if it[0] == "card":
            im = card(it[1], it[2], it[4])
            if check:
                im.resize((W // 2, H // 2)).save(HERE / f"check_{name}_card.png")
                continue
            arr = np.asarray(im)
            for _ in range(int(it[3] * FPS)):
                wr.append_data(arr)
                n += 1
        elif it[0] == "final":
            for im, sec in final_cards():
                if check:
                    im.resize((W // 2, H // 2)).save(HERE / f"check_final_{n}.png")
                    n += 1
                    continue
                arr = np.asarray(im)
                for _ in range(int(sec * FPS)):
                    wr.append_data(arr)
                    n += 1
        else:
            speed = it[3]
            hold = None
            for Q, T in load_frames(it[1], it[2]):
                # recordings are 30 frames per simulated second: keep every `speed`-th frame
                idx = range(0, len(T), speed) if not check else [len(T) // 2]
                for k in idx:
                    im = frame(Q[k], it, float(T[k]), speed)
                    if check:
                        im.resize((W // 2, H // 2)).save(HERE / f"check_{name}_{it[2][0] if it[2] else 'rec'}.png")
                        continue
                    hold = np.asarray(im)
                    wr.append_data(hold)
                    n += 1
                del Q, T
            if hold is not None:                                  # 1 s hold on the segment's last frame
                for _ in range(FPS):
                    wr.append_data(hold)
                    n += 1
    if wr:
        wr.close()
    print(f"part {name}: {n} frames ({n / FPS:.1f} s) -> {out.name}", flush=True)


def join():
    import imageio_ffmpeg
    names = [pn for pn, _ in storyboard([])]
    lst = PARTS_DIR / "list.txt"
    lst.write_text("".join(f"file '{(PARTS_DIR / f'{n}.mp4').as_posix()}'\n" for n in names))
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([exe, "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(HERE / "final_mains_demo.mp4")], check=True)
    print("joined", HERE / "final_mains_demo.mp4")


def shots():
    """Screenshots for slides at full 1920x1080: (part, step-or-rec, fraction of the step)."""
    SHOTS.mkdir(exist_ok=True)
    want = json.loads((HERE / "shots.json").read_text())
    for i, (pn, key, frac, nm) in enumerate(want, 1):
        for it in part_items(pn):
            if it[0] != "seg" or (key not in (it[2] or []) and not (key == "rec" and it[1].startswith("rec:"))):
                continue
            src_steps = [key] if key != "rec" else None
            for Q, T in load_frames(it[1], src_steps):
                k = int(frac * (len(T) - 1))
                frame(Q[k], it, float(T[k]), it[3]).save(SHOTS / f"shot_{i}_{nm}.png")
                del Q, T
                break
            break
    print("shots", sorted(p.name for p in SHOTS.glob("*.png")))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "parts"
    if cmd == "parts":
        print(" ".join(pn for pn, _ in storyboard([])))
    elif cmd == "part":
        render_part(sys.argv[2])
    elif cmd == "check":
        for pn, _ in storyboard([]):
            render_part(pn, check=True)
    elif cmd == "join":
        join()
    elif cmd == "shots":
        shots()
