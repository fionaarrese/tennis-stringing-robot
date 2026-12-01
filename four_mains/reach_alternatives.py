"""
reach_alternatives.py - for every motion that reach_all16.py found blocked, search for the nearest
variant of that motion the Panda with the slim gripper CAN do (same planner, same obstacles: racket,
TF7000, installed strings, tray), so that each problem comes with a measured way around it.

    .venv\\Scripts\\python.exe four_mains\\reach_alternatives.py      -> results/reach_alternatives.json

Searched variants (kinematic check only, like reach_all16.py):
  1 insert / 6 carry (hand outside the frame, string end pointing into the hole): how far in front of the
      hole the hand must stay (lead 38 mm in fc_run.py), and whether a horizontal approach along the hole
      axis (instead of coming down from 80 mm above) helps
  4 push out (inside the racket, toward the second hole): how close to the hole the fingers can come
      (4 mm in fc_run.py); the string stub ahead of the fingers must then be that long
  5 pull out (outside the second hole): how far out the hand must grasp (6 mm in fc_run.py)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reach_all16 as R  # noqa: E402
import scene_fc  # noqa: E402
from ms_core import Failure, pinch_rot  # noqa: E402
from main_string_run import CLOSED_PLAN, OPEN, WALL_CLEAR  # noqa: E402
from scene_fc import hole_world  # noqa: E402


def at(p):
    p = np.array(p, float)
    p[2] = scene_fc.ZR
    return p


def feasible(P, start, target, finger, rot, from_above=True, back=None):
    """The motion from a pose 80 mm above `start` (or, if not from_above, from `back`, a point at the same
    height farther out along the approach), straight to `start`, then to `target`."""
    if from_above:
        q = R.hover_q(P, start, rot, finger if finger >= OPEN else OPEN)
        if q is None:
            return False, "no collision-free arm pose above the start"
    else:
        q = None
        for seed in [P.arm.home] + P.arm.seeds:
            qq, pe, ae = P.arm.solve(seed, back, rot, iters=400)
            if P.arm.good(pe, ae) and P.collision(qq, finger) is None:
                q = qq
                break
        if q is None:
            return False, "no collision-free arm pose at the approach point"
    try:
        qs = P.line(q, start, rot, finger, "to the start")
        if np.linalg.norm(target - start) > 1e-6:
            P.line(qs[-1], target, rot, finger, "motion")
    except Failure as e:
        return False, str(e)
    return True, None


def search_outside(P, hole, finger):
    """Hand outside the frame in front of `hole`, pointing into it."""
    h = hole_world(hole)
    f, rot = h["dir"], pinch_rot(h["dir"])
    res = {}
    for lead in (0.038, 0.030, 0.025, 0.045, 0.055, 0.070, 0.090):
        p = at(h["entry"] - f * lead)
        ok, why = feasible(P, p, p, finger, rot)
        if ok:
            res["from_above_ok_at_lead_mm"] = round(lead * 1000)
            break
    else:
        res["from_above_ok_at_lead_mm"] = None
    for lead in (0.038, 0.030, 0.025, 0.045):
        p = at(h["entry"] - f * lead)
        ok, why = feasible(P, p, p, finger, rot, from_above=False, back=at(h["entry"] - f * (lead + 0.08)))
        if ok:
            res["horizontal_along_axis_ok_at_lead_mm"] = round(lead * 1000)
            break
    else:
        res["horizontal_along_axis_ok_at_lead_mm"] = None
        res["horizontal_problem"] = why
    return res


def search_push_out(P, item):
    F, S = hole_world(item["first"]), hole_world(item["second"])
    u = S["exit"] - F["exit"]
    u /= np.linalg.norm(u)
    rot = pinch_rot(u)
    start = at(S["exit"] - u * 0.030)
    for c in (0.004, 0.006, 0.008, 0.010, 0.012, 0.015, 0.018, 0.022, 0.026, 0.030):
        ok, why = feasible(P, start, at(S["exit"] - u * c), CLOSED_PLAN, rot)
        if ok:
            return {"fingers_can_reach_mm_before_the_hole": round(c * 1000)}
    return {"fingers_can_reach_mm_before_the_hole": None, "problem": why}


def search_pull_out(P, item):
    S = hole_world(item["second"])
    so = -S["dir"]
    rot = pinch_rot(so)
    d = so * np.cos(np.radians(35)) + [0, 0, np.sin(np.radians(35))]
    for c in (WALL_CLEAR + 0.002, 0.010, 0.015, 0.020, 0.030, 0.040):
        p = at(S["entry"] + so * c)
        ok, why = feasible(P, p, p + d * 0.066, CLOSED_PLAN, rot)
        if ok:
            return {"grasp_ok_mm_outside_the_hole": round(c * 1000)}
    return {"grasp_ok_mm_outside_the_hole": None, "problem": why}


def main():
    rep = json.loads((R.RESULTS / "reach_all16.json").read_text())
    order = R.wilson_order()
    out = []
    for k, item in enumerate(order):
        res = rep["mains"][k]
        bad = [m["motion"] for m in res["motions"] if not m["ok"]]
        if not bad:
            continue
        P = R.planner_with(order[:k])
        alt = {"main": item["main"], "blocked": bad}
        for b in bad:
            if b.startswith("1"):
                alt["1 insert"] = search_outside(P, item["first"], CLOSED_PLAN)
            elif b.startswith("6"):
                alt["6 carry"] = search_outside(P, item["next_first"], CLOSED_PLAN)
            elif b.startswith("4"):
                alt["4 push out"] = search_push_out(P, item)
            elif b.startswith("5"):
                alt["5 pull out"] = search_pull_out(P, item)
            elif b.startswith(("2", "3")):
                alt[b] = "not searched"
        print(json.dumps(alt), flush=True)
        out.append(alt)
    (R.RESULTS / "reach_alternatives.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
