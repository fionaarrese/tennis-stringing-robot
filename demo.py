r"""demo.py - single entry point for the presentation (wraps the existing scripts; nothing is re-simulated).

    .venv\Scripts\python.exe demo.py status            what is validated / assisted / unfinished
    .venv\Scripts\python.exe demo.py list              all replayable steps of the validated main stringing
    .venv\Scripts\python.exe demo.py replay            open the MuJoCo replay viewer (starts at L2, string division)
    .venv\Scripts\python.exe demo.py replay --step S9E start at a given step (e.g. LC, M4, T06, X3, S9E)
    .venv\Scripts\python.exe demo.py check             lightweight verification (imports, models, checkpoints, replay data)
    .venv\Scripts\python.exe demo.py video [mains|parnell|dual|handoff]   play a pre-rendered video

The replay viewer only re-poses RECORDED MuJoCo states (mj_forward); it never steps physics. Data: docs/DATA.md.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
VIDEOS = {"mains": "research_videos/final_mains_demo/final_mains_demo.mp4",
          "parnell": "research_videos/knot_final_assisted/parnell_final_demo.mp4",
          "dual": "research_videos/knot_dual_panda_short/dual_panda_knot_demo.mp4",
          "handoff": "research_videos/knot_dual_panda/dual_handoff_diagnostic.mp4"}
STATUS = """
MAIN STRINGING (one Panda + TF7000 clamps, one continuous 3.3 m string)
  AUTONOMOUS, validated : initial threading, string division (965 mm, 7 strokes), clamp B secures the division,
                          M07 (partially seated, 71.7 mm loop), reserve-loop transfer, M06, clamp-role exchange, M09
  HUMAN-ASSISTED        : end-B preparation into M09-head (virtual hand <= 0.3 N on 5 pieces, step I1)
  NOT COMPLETED         : M05, M10, remaining mains, cross strings, string TENSIONING (no main is tensioned)
KNOT RESEARCH (two Pandas, experimental)
  HUMAN-INITIALIZED + ROBOT-TIGHTENED : loose Parnell placed by hand; Panda 2 tightens to 6 N, releases;
                                        holds 5 N and 10 N test loads, FAILS at 20 N
  ROBOT-FORMED (partial)              : under-anchor crossing, dual-Panda handoff, one feed cycle (S 290 -> 216 mm)
  NOT ACHIEVED (ongoing)              : autonomous half hitch / Parnell (pull-through needs S <= 50 mm)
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
    if a.cmd == "video":
        p = ROOT / VIDEOS[a.name]
        if not p.exists():
            print(f"missing {p.relative_to(ROOT)}: download the video from the GitHub Release (docs/DATA.md)")
            return 1
        os.startfile(str(p)) if os.name == "nt" else subprocess.call(["xdg-open", str(p)])
        return 0
    if a.cmd == "check":
        tests = ["tests/check_imports.py", "tests/check_replay_data.py", "tests/smoke_load_checkpoint.py",
                 "tests/smoke_knot_checkpoint.py"]
        res = {t: run([t]) for t in tests}
        print("\nSUMMARY")
        for t, rc in res.items():
            print(("  PASS  " if rc == 0 else "  FAIL  ") + t)
        return 0 if all(rc == 0 for rc in res.values()) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
