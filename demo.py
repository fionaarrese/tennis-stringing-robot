r"""demo.py - single entry point (wraps the project scripts; nothing is re-simulated).

    .venv\Scripts\python.exe demo.py status                 what is validated / assisted / not achieved
    .venv\Scripts\python.exe demo.py list                   replayable steps of the four-main stringing
    .venv\Scripts\python.exe demo.py replay [--step S9E]    MuJoCo replay of the four-main stringing (starts at L2)
    .venv\Scripts\python.exe demo.py knot-list              replayable segments of the bimanual overhand experiment
    .venv\Scripts\python.exe demo.py replay-knot [--seg 9]  MuJoCo replay of the bimanual overhand experiment (video 21d)
    .venv\Scripts\python.exe demo.py check                  verification: imports, replay data, checkpoints (no physics)
    .venv\Scripts\python.exe demo.py video [mains|presentation|knot]   play a pre-rendered video

The replay viewers only re-pose RECORDED MuJoCo states (mj_forward); they never step physics. Data: docs/DATA.md.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
KNOT = "six_mains/experimental/knot_simple_overhand/replay_knot.py"
VIDEOS = {"mains": "research_videos/final_mains_demo/final_mains_demo.mp4",
          "presentation": "research_videos/presentation_assets/08_main_stringing_presentation.mp4",
          "knot": "research_videos/presentation_assets/21d_bimanual_overhand_near_frame_progress.mp4"}
STATUS = """
FOUR-MAIN ROBOTIC STRINGING (one Franka Panda + TF7000 clamps, one continuous 3.3 m string)
  ROBOT, validated   : initial threading, string division (965 mm, 7 strokes), clamp B secures the midpoint,
                       side A: M07 (PARTIALLY SEATED, 71.7 mm loop), reserve-loop transfer, M06,
                       clamp-role exchange, side B: M09
  ASSISTED           : end-B preparation into M09-head (virtual hand <= 0.3 N on 5 pieces, step I1)
  NOT ACHIEVED       : remaining mains, cross strings, string TENSIONING (no main is tensioned)

BIMANUAL OVERHAND KNOT ON ONE MAIN (two Franka Pandas, selected experiment kbg_c3 = video 21d)
  ASSISTED           : open, unthreaded 80 mm loop and open grippers placed by hand (initial state)
  ROBOT              : tip passage through the loop, correct-side handoff, cooperative pull-through,
                       single-strand loop grasp at the crossing, active positioning toward the grommet,
                       bimanual tightening (knot extent ~30 mm, knot centre ~51 mm from the hole at the 6 N step)
  NOT ACHIEVED       : compact closed knot, release of both robots, post-release stability, holding load

All results are MuJoCo simulation; no hardware validation.
"""


def run(args):
    return subprocess.call([PY, *args], cwd=ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("list")
    r = sub.add_parser("replay")
    r.add_argument("--step", default="L2")
    r.add_argument("--speed", type=float, default=1.0)
    sub.add_parser("knot-list")
    rk = sub.add_parser("replay-knot")
    rk.add_argument("--seg", type=int, default=1)
    rk.add_argument("--speed", type=float, default=1.0)
    sub.add_parser("check")
    v = sub.add_parser("video")
    v.add_argument("name", nargs="?", default="mains", choices=sorted(VIDEOS))
    a = ap.parse_args()
    if a.cmd == "status":
        print(STATUS)
        return 0
    if a.cmd == "list":
        return run(["six_mains/replay_viewer.py", "--list"])
    if a.cmd == "replay":
        return run(["six_mains/replay_viewer.py", "--step", a.step, "--speed", str(a.speed)])
    if a.cmd == "knot-list":
        return run([KNOT, "--list"])
    if a.cmd == "replay-knot":
        return run([KNOT, "--seg", str(a.seg), "--speed", str(a.speed)])
    if a.cmd == "video":
        p = ROOT / VIDEOS[a.name]
        if not p.exists():
            print(f"missing {p.relative_to(ROOT)}: download the video from the GitHub Release (docs/DATA.md)")
            return 1
        os.startfile(str(p)) if os.name == "nt" else subprocess.call(["xdg-open", str(p)])
        return 0
    if a.cmd == "check":
        tests = [["tests/check_imports.py"], ["tests/check_replay_data.py"], ["tests/smoke_load_checkpoint.py"],
                 ["tests/check_knot_kbg.py"], [KNOT, "--check"]]
        res = {" ".join(t): run(t) for t in tests}
        print("\nSUMMARY")
        for t, rc in res.items():
            print(("  PASS  " if rc == 0 else "  FAIL  ") + t)
        return 0 if all(rc == 0 for rc in res.values()) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
