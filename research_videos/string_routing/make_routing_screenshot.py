r"""
make_routing_screenshot.py - annotated pictures of the string's routing and the two TF7000 clamps at the end of A11
(checkpoints/transition/after_A11.pkl), rendered from that saved MuJoCo state. Nothing is simulated. All lengths are measured along the
recorded string.

    .venv\Scripts\python.exe research_videos\string_routing\make_routing_screenshot.py
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research_videos" / "adaptive_regrasp"))
sys.path.insert(0, str(ROOT / "research_videos" / "new_method"))
from make_regrasp_videos import Rec  # noqa: E402
from make_a7t_regrasp_video import font, INK, DIM, PANEL, GREEN, AMBER, RED  # noqa: E402

REC = "six_recording_transition_A11.npz"          # (only used to set up the renderer)
CKPT = ROOT / "six_mains" / "checkpoints" / "transition" / "after_A11.pkl"
W, H = 2400, 1500
PW, PH, Y0 = 1200, 1000, 110
A_COL, RES_COL, B_COL = (255, 200, 40), (170, 170, 185), (90, 200, 255)
MID_COL, TGT_COL = (255, 80, 200), (120, 255, 140)


def main():
    R = Rec(REC)
    S, run = R.S, R.run
    S.load(CKPT)                     # the saved state itself (positions, clamp commands and clamp flags)
    import mujoco
    mujoco.mj_forward(S.model, S.data)
    run.set_side("A")
    S.active = "A"
    pts = S.string_points("A")[::-1]                                   # from end A
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    L = arc[-1]
    a = lambda p: float(arc[np.argmin(np.linalg.norm(pts - p, axis=1))])  # noqa: E731
    h = run.h
    a_m08h, a_m09h = a(h["M08-head"]["entry"]), a(h["M09-head"]["entry"])
    target = L / 2 - 0.015                                             # step L's stop rule (tail_method.LINK_HALF)

    def clamp(key):
        S.active = key
        try:
            return S.jaw_center().copy(), bool(S.clamp_closed), S.clamp_string_force()
        finally:
            S.active = "A"
    cA, cB = clamp("A"), clamp("B")
    at = lambda s: pts[int(np.argmin(abs(arc - s)))]  # noqa: E731
    marks = [("end A (tip)", pts[0], A_COL, f"0 mm"),
             ("clamp A (movable tip holder), CLOSED" if cA[1] else "clamp A, open", cA[0], GREEN,
              f"{a(cA[0]) * 1000:.0f} mm, {cA[2]:.0f} N/jaw"),
             ("M07-throat", h["M07-throat"]["entry"], INK, f"{a(h['M07-throat']['entry']) * 1000:.0f} mm"),
             ("M08-throat", h["M08-throat"]["entry"], INK, f"{a(h['M08-throat']['entry']) * 1000:.0f} mm"),
             ("M08-head", h["M08-head"]["entry"], INK, f"{a_m08h * 1000:.0f} mm"),
             ("M09-head", h["M09-head"]["entry"], INK, f"{a_m09h * 1000:.0f} mm"),
             ("clamp B, CLOSED on end B" if cB[1] else "clamp B, open", cB[0], RED,
              f"{a(cB[0]) * 1000:.0f} mm, {cB[2]:.0f} N/jaw"),
             ("end B (tip)", pts[-1], B_COL, f"{L * 1000:.0f} mm"),
             ("string MIDPOINT", at(L / 2), MID_COL, f"{L / 2 * 1000:.0f} mm"),
             ("should reach M08-head after step L", at(target), TGT_COL, f"{target * 1000:.0f} mm")]

    def sections():
        return [(pts[(arc <= a_m08h)], A_COL), (pts[(arc >= a_m08h) & (arc <= a_m09h)], RES_COL), (pts[arc >= a_m09h], B_COL)]

    views = [("Top view: the racket's throat-to-head centre (string plane)", (np.array([0.0, 0.07, 1.045]), 0.78, -90, -90),
              [0, 1, 2, 3, 4, 5, 6, 7]),
             ("Angled view: where the unused middle of the string hangs", (np.array([-0.08, -0.25, 0.55]), 2.3, -150, -22),
              [0, 4, 5, 6, 8, 9])]
    base = Image.new("RGB", (W, H), (10, 14, 24))
    shots = []
    for i, (name, cam, which) in enumerate(views):
        img = R.render(cam, PW, PH)
        lines = [([R.project(p) for p in sec], col) for sec, col in sections()]
        mk = [(marks[k], R.project(marks[k][1])) for k in which]
        shots.append((i, name, lines, mk))
        base.paste(Image.fromarray(img), (i * PW, Y0))
    im = base.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    for i, name, lines, mk in shots:
        x0 = i * PW
        for pl, col in lines:
            q = [(p[0] + x0, p[1] + Y0) for p in pl if p and 0 <= p[0] < PW and 0 <= p[1] < PH]
            if len(q) > 1:
                dr.line(q, fill=tuple(col[:3]) + (170,), width=4)
        placed = []
        for (lab, p, col, val), pp in mk:
            if not pp or not (0 <= pp[0] < PW and 0 <= pp[1] < PH):
                continue
            x, y = pp[0] + x0, pp[1] + Y0
            dr.ellipse((x - 9, y - 9, x + 9, y + 9), outline=col, width=4)
            ty = y - 40
            while any(abs(ty - t) < 46 and abs(x - u) < 330 for u, t in placed):
                ty += 48
            placed.append((x, ty))
            right = x - x0 < PW * 0.55
            tx = x + 22 if right else x - 22
            f1, f2 = font(22, True), font(19)
            t1 = dr.textbbox((0, 0), lab, font=f1)[2]
            t2 = dr.textbbox((0, 0), "from end A: " + val, font=f2)[2]
            wbox = max(t1, t2) + 20
            bx = tx if right else tx - wbox
            dr.rounded_rectangle((bx, ty, bx + wbox, ty + 50), 8, fill=tuple(PANEL[:3]) + (225,))
            dr.text((bx + 10, ty + 3), lab, font=f1, fill=col)
            dr.text((bx + 10, ty + 27), "from end A: " + val, font=f2, fill=DIM)
            dr.line([(x, y), (bx if right else bx + wbox, ty + 25)], fill=tuple(col[:3]) + (200,), width=2)
        f = font(26, True)
        dr.rounded_rectangle((x0 + 12, Y0 + 10, x0 + 24 + dr.textbbox((0, 0), name, font=f)[2], Y0 + 48), 8, fill=PANEL)
        dr.text((x0 + 18, Y0 + 13), name, font=f, fill=INK)
    dr.line([(PW, Y0), (PW, Y0 + PH)], fill=(80, 90, 110), width=3)
    dr.text((28, 14), "String routing and clamps after A11 (saved MuJoCo state, checkpoint after_A11)", font=font(40, True), fill=INK)
    dr.text((28, 64), f"one {L * 1000:.0f} mm test string; lengths measured along the string from end A", font=font(24), fill=DIM)
    yb = Y0 + PH + 18
    dr.rounded_rectangle((24, yb, W - 24, H - 20), 12, fill=PANEL)
    leg = [(A_COL, f"end A's side, threaded: end A -> M07 (clamp A) -> loop -> M08 -> M08-head = {a_m08h * 1000:.0f} mm"),
           (RES_COL, f"unused middle, not yet given to either side: M08-head -> M09-head = {(a_m09h - a_m08h) * 1000:.0f} mm "
                     f"(hangs down beside the machine; {int((pts[:, 2] < 0.002).sum())} pieces rest on the floor)"),
           (B_COL, f"end B's side: M09-head -> end B = {(L - a_m09h) * 1000:.0f} mm (only end B's tip, held by clamp B)"),
           (MID_COL, f"midpoint ({L / 2 * 1000:.0f} mm from each end) is in the hanging middle part, not at the racket. "
                     f"Step L stops when the point {target * 1000:.0f} mm from end A reaches M08-head "
                     f"(needs {(target - a_m08h) * 1000:.0f} mm more through M08)")]
    for j, (col, txt) in enumerate(leg):
        dr.rectangle((48, yb + 26 + 72 * j, 88, yb + 36 + 72 * j), fill=col)
        dr.text((104, yb + 14 + 72 * j), txt, font=font(25), fill=INK)
    out = HERE / "screenshot_string_routing_after_A11.png"
    Image.alpha_composite(im, ov).convert("RGB").save(out)
    print(out, flush=True)


if __name__ == "__main__":
    main()
