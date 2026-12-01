r"""
make_division_video.py - short video (Nov 2026, ~45 s, 1920x1080): the string division completed.
  L6 release with the 15 mm opening -> L7 pre-settling, settling, final 46.5 mm stroke -> LC: clamp B centred, raised,
  closed while the Panda holds, the Panda lets go, the division holds.
Rendered ONLY from recorded MuJoCo states: six_recording_stepL_A5.npz (validated checkpoint chain; frames up to
t 494.73 come from the saved checkpoints through after_L6, the rest from run _stepL_A5 resumed from after_L6).
Memory-efficient like make_progress_video.py: one part per process (render_division.sh), frames streamed, then a
lossless join. Commands: parts | part <name> | join | shots | preview [i,j]
Output: string_division_complete.mp4 (+ division_screenshot_*.png, 2560x1440)
"""
import subprocess
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

import make_progress_video as MP
import progress_lib as PL
from progress_lib import font, INK, DIM, BG, CYAN, GREEN, AMBER, CLAMPB, PANEL

HERE = PL.HERE
FPS, W, H = MP.FPS, MP.W, MP.H

SEG = [
    ("1  L6 release with the wider opening", "A5", 477.97, 479.6, 5.0, "groove_cam", "side_hand_cam", "l6_close",
     ["L6 (checkpoint after_L6): after the 152.1 mm stroke the fingers open 15 mm each (planner-checked first).",
      "Slow motion: the freed string recoils into the wider slot - no finger contact (0.0 N on the loose string)."],
     "VAL", {"release": True, "wide": True, "feed": True}),
    ("2  L7: let the loop's motion subside first", "A5", 479.6, 512.77, 4.0, "LOOPSIDE", "WIDE", "close",
     ["Lift, retreat over M08-throat, then the robot holds still (pre-settling, new): the 1.24 m loop's RMS speed",
      "went 12.9 -> 18.5 (a frame contact) -> 3.8 mm/s; after 18.0 s it was <= 5 mm/s twice -> the 10 s check starts."],
     "VAL", {"feed": True, "move": True}),
    ("3  L7: settling check passed, string-tracking grasp", "A5", 512.77, 521.33, 3.5, "close", "hand_follow", "WIDE",
     ["Unchanged settling rule passed in 3 s: near the grasp 2.86 mm/s (< 5), clearances 48.8 / 28.1 mm (>= 10).",
      "The hand comes down beside the string; the grooves are lined up with it (white = grooves, green = string)."],
     "VAL", {"feed": True, "track": True, "move": True}),
    ("3  L7: the fingers close (slow motion)", "A5", 521.0, 521.85, 3.0, "hand_follow", "close", "WIDE",
     ["Grasp closes at t 521.33 (30.1 / 29.9 N)."], "VAL", {"feed": True, "track": True}),
    ("4  L7: final stroke to the division point", "A5", 521.85, 529.87, 4.5, "close", "HEAD", "WIDE",
     ["Final stroke along the hole axis (rise 20 deg): 46.5 mm fed, slip 0.07 mm, max pull 0.16 N, fingers <= 2.6 deg",
      "off the string. It stops while still holding at 1,634.8 mm from end A (target 1,635.0 mm, tolerance 1 mm).",
      "Green dot = the division point, now at M08-head."], "VAL", {"feed": True, "track": True, "move": True}),
    ("5  LC: clamp B centred and raised around the string", "A5", 529.87, 532.17, 4.0, "HEAD", "close", "TOP",
     ["Checked before moving: clamp B shifted 4.38 mm to centre on the string; raised and open it clears the racket by",
      "25.1 mm and the string by 1.1 mm. It rises around the M08 string under M08-head without touching anything."],
     "VAL", {"feed": True, "move": True, "labels": True}),
    ("5  LC: clamp B closes while the Panda holds (slow motion)", "A5", 532.0, 532.8, 3.5, "HEAD", "close", "TOP",
     ["Clamp B closes on M08 with the string still held by the Panda: squeeze 27.9 N, string at the jaws 1,591.8 mm",
      "from end A."], "VAL", {"feed": True, "labels": True}),
    ("6  LC: the Panda lets go", "A5", 533.07, 536.97, 3.0, "close", "HEAD", "WIDE",
     ["The Panda opens (5.6 mm per finger, validated LC release) and lifts 50 mm - no string contact (0.0 N)."],
     "VAL", {"feed": True, "move": True}),
    ("6  LC: clamp B alone holds the division", "A5", 536.97, 539.87, 3.5, "HEAD", "close", "TOP",
     ["Watched 3 s with clamp B alone: the division moved 0.00 mm at M08-head and 0.00 mm in the jaws (limit 1 mm);",
      "squeeze still 27.9 N. Side A (end A -> M08-head) 1,635.4 mm, side B (M08-head -> end B) 1,664.6 mm."],
     "VAL", {"feed": True, "labels": True}),
]


def title_card(s=1.0):
    im = Image.new("RGB", (int(W * s), int(H * s)), BG)
    dr = ImageDraw.Draw(im)
    dr.text((110 * s, 300 * s), "String division complete", font=font(64 * s, True), fill=INK)
    dr.text((110 * s, 392 * s), "L6 release  ·  final stroke  ·  clamp B secures the division on M08", font=font(34 * s), fill=CYAN)
    for i, ln in enumerate(["Recorded MuJoCo simulation (0.5 ms timestep, unchanged physics and safety limits).",
                            "One validated checkpoint chain: ... after_L5 -> L6 (after_L6) -> L7 (after_L7) -> LC (after_LC).",
                            "L6 comes from run _stepL_A4; L7 and LC from run _stepL_A5, resumed from after_L6."]):
        dr.text((110 * s, (490 + 44 * i) * s), ln, font=font(25 * s), fill=DIM)
    return np.array(im)


def summary_card(s=1.0):
    im = Image.new("RGB", (int(W * s), int(H * s)), BG)
    dr = ImageDraw.Draw(im)
    dr.text((80 * s, 50 * s), "Result: the string is divided and clamped", font=font(44 * s, True), fill=INK)
    rows = [("Side A: end A -> M08-head", "1,635.4 mm  (target 1,635.0, +0.4 mm)"),
            ("Side B: M08-head -> end B", "1,664.6 mm"),
            ("String fed through M08", "965.0 of 965 mm, 7 validated strokes"),
            ("Clamp B on M08", "closed, 27.9 N; moved 0.00 mm in 3 s alone"),
            ("Clamp A on end A's tip", "28.8 N; tip moved 0.02 mm since L2"),
            ("Final stroke (L7)", "46.5 mm, slip 0.07 mm, max pull 0.16 N"),
            ("Robot", "no solid collisions; 0.0 N on the loose string"),
            ("Max string-frame overlap", "0.337 mm (limit 0.625 mm)")]
    for i, (a, b) in enumerate(rows):
        y = (150 + 66 * i) * s
        dr.rounded_rectangle((80 * s, y - 8 * s, 1840 * s, y + 48 * s), int(8 * s), fill=PANEL)
        dr.text((110 * s, y + 4 * s), a, font=font(26 * s), fill=DIM)
        dr.text((1810 * s, y + 2 * s), b, font=font(28 * s, True), fill=GREEN if i < 4 else INK, anchor="ra")
    dr.text((80 * s, 720 * s), "Changes that made it work (each user-approved, physics and limits unchanged): Setting A fingertip",
            font=font(23 * s), fill=DIM)
    dr.text((80 * s, 754 * s), "contact (from L4), retreat + sideways pull lines (from L6), 15 mm release (from L6), pre-settling (from L7).",
            font=font(23 * s), fill=DIM)
    dr.text((80 * s, 820 * s), "Final checkpoint: six_mains/checkpoints/step_L/after_LC.pkl.  Next mains: awaiting approval.",
            font=font(26 * s, True), fill=AMBER)
    return np.array(im)


SEGDIR = HERE / "_segments_division"
PARTS = ["title"] + [f"{i:02d}" for i in range(len(SEG))] + ["summary"]


def render_part(name):
    SEGDIR.mkdir(exist_ok=True)
    out, tmp = SEGDIR / f"{name}.mp4", SEGDIR / f"{name}.part.mp4"
    if out.exists():
        print(f"part {name}: exists, skipped", flush=True)
        return
    wr = imageio.get_writer(tmp, **MP.ENC)
    n = 0
    if name in ("title", "summary"):
        img = title_card() if name == "title" else summary_card()
        for _ in range(int((4 if name == "title" else 8) * FPS)):
            wr.append_data(img)
            n += 1
    else:
        seg = SEG[int(name)]
        t0, t1, secs = seg[2], seg[3], seg[4]
        nf = int(round(secs * FPS))
        speed = 0 if t1 == t0 else (t1 - t0) / secs
        for j in range(nf):
            wr.append_data(MP.frame(seg, t0 + (t1 - t0) * j / max(1, nf - 1), speed))
            n += 1
    wr.close()
    tmp.replace(out)
    print(f"part {name}: {n} frames ({n / FPS:.1f} s)", flush=True)


def join():
    import imageio_ffmpeg
    missing = [p for p in PARTS if not (SEGDIR / f"{p}.mp4").exists()]
    if missing:
        raise SystemExit(f"missing parts: {missing}")
    lst = SEGDIR / "parts.txt"
    lst.write_text("".join(f"file '{p}.mp4'" + chr(10) for p in PARTS))
    out = HERE / "string_division_complete.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    print(f"joined {len(PARTS)} parts -> {out}", flush=True)


SHOTS = [("division_screenshot_1_final_stroke.png", 4, 527.0), ("division_screenshot_2_clamp_B_closed.png", 6, 532.8),
         ("division_screenshot_3_division_held.png", 8, 539.8)]


def shots():
    for name, si, t in SHOTS:
        Image.fromarray(MP.frame(SEG[si], t, 1.0, s=4 / 3)).save(HERE / name)
        print("shot", name, flush=True)
    Image.fromarray(summary_card(s=4 / 3)).save(HERE / "division_screenshot_4_result.png")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "parts":
        print(" ".join(PARTS))
    elif arg == "part":
        render_part(sys.argv[2])
    elif arg == "join":
        join()
    elif arg == "shots":
        shots()
    elif arg == "preview":
        idx = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else range(len(SEG))
        for i in idx:
            seg = SEG[i]
            Image.fromarray(MP.frame(seg, (seg[2] + seg[3]) / 2, 1.0, s=0.5)).save(HERE / f"_dpreview_{i:02d}.png")
            print("preview", i, flush=True)
        Image.fromarray(summary_card(0.5)).save(HERE / "_dpreview_summary.png")
    else:
        raise SystemExit("usage: make_division_video.py parts | part <name> | join | shots | preview [i,j]")
