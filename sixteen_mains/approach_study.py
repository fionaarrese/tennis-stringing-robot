r"""
approach_study.py - for every motion reach_all16.py found blocked on the TF7000 (racket at 270 deg),
search for a variant the Panda + slim gripper can do: other turntable angles, the hand rolled about the
string (fingers tilted instead of side by side), and the distances of reach_alternatives.py.
Kinematic check only (IK + collision checks every 1-2 mm against racket, TF7000 with clamps lowered,
tray, installed mains and loops), the same planner as fc_run.py. Physics must confirm what passes here.

    .venv\Scripts\python.exe sixteen_mains\approach_study.py   -> results/approach_study.json
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "four_mains"))
import reach_all16 as R  # noqa: E402
import reach_alternatives as RA  # noqa: E402
import scene_fc  # noqa: E402
from main_string_run import CLOSED_PLAN, WALL_CLEAR  # noqa: E402
from ms_core import pinch_rot  # noqa: E402

RESULTS = HERE / "results"
ANGLES = [270.0, 255.0, 285.0, 240.0, 300.0, 90.0]
ROLLS = [0.0, 30.0, -30.0, 60.0, -60.0]


def rolled(rot, deg):
    a = math.radians(deg)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    return rot @ rx


def variants(item, motion):
    """(description, start, target, rot-without-roll) candidates for one blocked motion."""
    H = scene_fc.hole_world
    at = RA.at
    out = []
    if motion.startswith(("1", "6")):
        h = H(item["first"] if motion.startswith("1") else item["next_first"])
        f = h["dir"]
        for lead in (0.038, 0.030, 0.025):
            p = at(h["entry"] - f * lead)
            out.append((f"hand {lead*1000:.0f} mm in front of the hole", p, p, pinch_rot(f)))
    elif motion.startswith("4"):
        F, S = H(item["first"]), H(item["second"])
        u = S["exit"] - F["exit"]
        u /= np.linalg.norm(u)
        for c in (0.004, 0.006, 0.008):
            out.append((f"fingers stop {c*1000:.0f} mm before the hole", at(S["exit"] - u * 0.030), at(S["exit"] - u * c), pinch_rot(u)))
    elif motion.startswith("5"):
        S = H(item["second"])
        so = -S["dir"]
        for c in (WALL_CLEAR + 0.002, 0.010, 0.015):
            for up in (35.0, 60.0, 85.0):
                d = so * math.cos(math.radians(up)) + [0, 0, math.sin(math.radians(up))]
                p = at(S["entry"] + so * c)
                out.append((f"grasp {c*1000:.0f} mm outside, pull {up:.0f} deg up", p, p + d * 0.066, pinch_rot(so)))
    elif motion.startswith(("2", "3")):
        F, S = H(item["first"]), H(item["second"])
        u = S["exit"] - F["exit"]
        u /= np.linalg.norm(u)
        if motion.startswith("2"):
            p = at(F["exit"] + u * 0.0225)
            out.append(("as fc_run", p, p, pinch_rot(u)))
        else:
            out.append(("as fc_run", at(F["exit"] + u * 0.0225), at(S["exit"] - u * 0.030), pinch_rot(u)))
    return out


def main():
    rep = json.loads((HERE.parent / "four_mains" / "results" / "reach_all16.json").read_text())
    order = R.wilson_order()
    blocked = [(k, item, m["motion"]) for k, item in enumerate(order)
               for m in rep["mains"][k]["motions"] if not m["ok"]]
    found = {}
    t0 = time.time()
    for angle in ANGLES:
        scene_fc.ANGLE = angle
        todo = [(k, it, mo) for k, it, mo in blocked if (it["main"], mo) not in found]
        if not todo:
            break
        for k in sorted({k for k, _, _ in todo}):
            P = R.planner_with(order[:k])
            for _, item, mo in [x for x in todo if x[0] == k]:
                finger = CLOSED_PLAN if not mo.startswith("2") else RA.OPEN
                for roll in ROLLS:
                    hit = None
                    for desc, start, target, rot in variants(item, mo):
                        ok, why = RA.feasible(P, start, target, finger, rolled(rot, roll))
                        if ok:
                            hit = {"turntable_deg": angle, "hand_roll_deg": roll, "variant": desc}
                            break
                    if hit:
                        found[(item["main"], mo)] = hit
                        print(f"{item['main']} {mo}: OK with {hit}  ({time.time()-t0:.0f} s)", flush=True)
                        break
    scene_fc.ANGLE = 270.0
    rows = []
    for k, item, mo in blocked:
        rows.append({"main": item["main"], "motion": mo, "solution": found.get((item["main"], mo))})
        if (item["main"], mo) not in found:
            print(f"{item['main']} {mo}: no solution among the variants searched", flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "approach_study.json").write_text(json.dumps(
        {"angles": ANGLES, "hand_rolls_deg": ROLLS, "blocked_motions": rows}, indent=1))


if __name__ == "__main__":
    main()
