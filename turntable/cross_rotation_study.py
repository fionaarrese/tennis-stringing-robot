"""
cross_rotation_study.py - can ONE fixed Panda do all 38 cross-string holes
if the racket is turned 180 degrees on a turntable?

    .venv\\Scripts\\python.exe turntable\\cross_rotation_study.py

For racket angle 0 deg and 180 deg, every cross-string hole gets the 3-level
test (plus the approach check, see turntable_setup.py):
  level 1  IK-reachable: probe aligned with the hole, straight push through
  level 2  collision-free: also no contacts while approaching and pushing
  level 3  verified: approach + push simulated with physics, zero racket contacts
Then the two angles are combined: a hole is "accessible" if it is verified at
either angle.

Writes to turntable/results/:
  summary.md, results.json, cross_rotation_map.png, shot_*.png
and the scenes turntable/scene_turntable_0deg.xml and scene_turntable_180deg.xml.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from turntable_setup import RACKET_HEIGHT, ROBOT_BASE  # noqa: E402

RESULTS = HERE / "results"
ANGLES = [0, 180]


def run_angle(angle):
    from turntable_setup import TurntableEvaluator
    return angle, TurntableEvaluator(angle).report()


def counts(report):
    lv = [r["level"] for r in report]
    return {"ik_reachable": sum(v >= 1 for v in lv), "collision_free": sum(v >= 2 for v in lv),
            "verified": sum(v >= 3 for v in lv), "unreachable": sum(v == 0 for v in lv)}


def main():
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    with Pool(2) as pool:
        reports = dict(pool.map(run_angle, ANGLES))
    print(f"Tested 38 cross holes at {ANGLES} deg in {time.time() - t0:.0f} s")

    names = [r["name"] for r in reports[0]]
    by_name = {a: {r["name"]: r for r in reports[a]} for a in ANGLES}
    combined = []
    for n in names:
        best = max((by_name[a][n] for a in ANGLES), key=lambda r: r["level"])
        combined.append({**best, "verified_at": [a for a in ANGLES if by_name[a][n]["level"] == 3]})

    data = {"robot_base": ROBOT_BASE, "racket_height": RACKET_HEIGHT,
            "reports": {str(a): reports[a] for a in ANGLES}, "combined": combined,
            "counts": {**{f"{a}deg": counts(reports[a]) for a in ANGLES}, "combined": counts(combined)}}
    (RESULTS / "results.json").write_text(json.dumps(data, indent=1))
    write_summary(data, names, by_name, combined)
    print((RESULTS / "summary.md").read_text())


def write_summary(data, names, by_name, combined):
    c = data["counts"]
    only0 = sum(r["verified_at"] == [0] for r in combined)
    only180 = sum(r["verified_at"] == [180] for r in combined)
    both = sum(len(r["verified_at"]) == 2 for r in combined)
    L = ["# Cross-string holes with a turntable (one fixed Panda)", "",
         f"Robot base fixed at ({ROBOT_BASE[0]:+.2f}, {ROBOT_BASE[1]:+.2f}) m from the head center; "
         f"racket flat, {RACKET_HEIGHT:.2f} m above the robot base; racket turned around its head center.", "",
         "| Racket angle | IK-reachable | Collision-free (approach + push) | Verified in physics | Unreachable |",
         "|---|---|---|---|---|"]
    for key, label in [("0deg", "0 deg"), ("180deg", "180 deg (turned)"), ("combined", "**0 or 180 deg**")]:
        k = c[key]
        L.append(f"| {label} | {k['ik_reachable']}/38 | {k['collision_free']}/38 | **{k['verified']}/38** | "
                 f"{k['unreachable']}/38 |")
    L += ["", f"Verified only at 0 deg: {only0} · only at 180 deg: {only180} · at both: {both} · "
              f"at neither: {38 - only0 - only180 - both}", "",
          "| Hole | 0 deg | 180 deg | Accessible |", "|---|---|---|---|"]
    word = {3: "verified", 2: "collision-free, failed physics", 1: "reachable, collides", 0: "unreachable"}
    for n, comb in zip(names, combined):
        cells = []
        for a in ANGLES:
            r = by_name[a][n]
            cells.append(word[r["level"]] + (f" ({r['reason']})" if r["level"] < 3 and r["reason"] else ""))
        L.append(f"| {n} | {cells[0]} | {cells[1]} | {'yes' if comb['verified_at'] else '**no**'} |")
    (RESULTS / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
