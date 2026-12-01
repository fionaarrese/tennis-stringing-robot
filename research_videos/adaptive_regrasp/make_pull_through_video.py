r"""
make_pull_through_video.py - research video of step A2 as PUSH THROUGH + PULL THROUGH (six_mains/pull_through_test.py),
rendered only from the recorded MuJoCo states (nothing re-simulated or animated by hand). For comparison with
video_A2_failed_regrasp.mp4 (same views, same style).

    .venv\Scripts\python.exe research_videos\adaptive_regrasp\make_pull_through_video.py

Phase times come from the run's own phase marks; the numbers in the captions come from its log
(six_mains/results/six_log_pull_through.json).
"""
import json
import sys

import numpy as np

import make_regrasp_videos as V
from make_regrasp_videos import Rec, make, RED, GREEN, ACCENT  # noqa: F401

V.TIP_LABEL = "tip past the hole's inner end"


class PTRec(Rec):
    def vals(self):
        v = super().vals()
        h = self.hole
        v["tip_in_hole"] = float((self.S.tip() - h["exit"]) @ h["dir"]) * 1000       # shown as: tip past inner end
        return v


def main():
    log = json.loads((V.RES / "six_log_pull_through.json").read_text())
    a2 = next(s for s in log["steps"] if s["step"] == "A2")
    if not a2["ok"]:
        sys.exit("A2 did not pass - this video is only for the successful pull-through")
    R = PTRec("six_recording_pull_through.npz")
    z = np.load(V.RES / "six_recording_pull_through.npz")
    marks = list(zip(z["marks_t"].tolist(), [str(x) for x in z["marks_text"]]))

    def mark(prefix):
        return next(t for t, s in marks if s.startswith(prefix))

    t_push, t_rel = mark("A2: push the tip through"), mark("A2: release outside")
    t_in, t_pull = mark("A2: move inside"), mark("A2: pull the string through")
    t_end = float(R.t[-1])
    p, rl, g, pl, res = a2["push"], a2["release"], a2["inside_grasp"], a2["pull"], a2["result"]
    look = (R.hole["entry"] + R.hole["exit"]) / 2
    cam_top = (look, 0.13, 90, -88)
    cam_close = (look + np.array([0.0, 0.0, -0.001]), 0.075, 0, -6)
    L = {"top": [("hole", "M08-head (outside)", (-380, 130)), ("pad", "finger-pad centre", (60, -140))],
         "close": [("pad", "finger-pad centre", (60, -150))]}
    f = min(g["finger_force_N"].values())
    segs = [
        dict(t0=t_push, t1=t_rel, secs=5.0, labels=L,
             cap=[f"1  Push: the Panda holds end A {p['grip_from_tip_at_start_mm']:.0f} mm behind the tip and pushes "
                  f"{p['hand_moved_mm']:.0f} mm in one stroke.",
                  f"The tip comes out {p['tip_past_exit_mm']:.1f} mm inside the racket; largest bow "
                  f"{p['largest_bow_mm']:.2f} mm, slip {p['slip_in_grip_mm']:.2f} mm."]),
        dict(t0=t_rel, t1=t_in, secs=3.5, labels=L,
             cap=["2  Release outside and lift the open fingers. The string is left alone:",
                  f"the tip stays in the hole (moved back {rl['tip_moved_back_mm']:.2f} mm)."]),
        dict(t0=t_in, t1=t_pull, secs=5.0, labels=L,
             cap=["3  The hand moves over the frame to the inside (far from the head support posts),",
                  f"comes down beside the exposed tip and closes: {f:.0f} N per finger, tip {g['tip_ahead_of_pad_mm']:.0f} mm ahead of the pads."]),
        dict(t0=t_pull, t1=t_end, secs=4.5, labels=L,
             cap=[f"4  Pull through: the hand pulls {pl['hand_moved_mm']:.0f} mm along the hole; "
                  f"{pl['string_drawn_through_mm']:.1f} mm of string comes through.",
                  f"Largest pull force {pl['max_pull_force_N']:.2f} N, slip {pl['slip_in_grip_mm']:.2f} mm. "
                  f"Tip now {res['tip_inside_racket_mm']:.0f} mm inside the racket."]),
        dict(t0=t_end, t1=t_end, secs=2.5, labels=L, ok=True,
             cap=["A2 done without any regrasp near the support posts:",
                  "push just through, take the tip inside, pull - as a human stringer does."]),
    ]
    make(R, segs, t_rel, "video_A2_pull_through.mp4",
         "screenshot_A2_pull_through.png",
         [("screenshot_A2_pull_through_1_pushed.png", t_rel, segs[0]),
          ("screenshot_A2_pull_through_2_inside_grasp.png", t_pull, segs[2]),
          ("screenshot_A2_pull_through_3_pulled.png", t_end, segs[4])],
         "Step A2, pull-through: push the tip just through, grasp inside, pull",
         lambda sg: ("SUCCESS", GREEN) if sg.get("ok") else None, cam_top, cam_close)


if __name__ == "__main__":
    main()
