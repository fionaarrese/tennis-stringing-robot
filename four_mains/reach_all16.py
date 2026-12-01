"""
reach_all16.py - can the robot do the motions of OUR stringing method for all 16 mains, on the TF7000
(racket at 270 deg, robot at (-0.30, +0.10), as in fc_run.py), without hitting the racket, the machine,
the tray or the strings already installed?

    .venv\\Scripts\\python.exe four_mains\\reach_all16.py       -> results/reach_all16.json

Kinematic check only (IK + collision checks in the planning model, every 1-2 mm along each straight
motion; no physics, no string): the same planner that fc_run.py uses before every motion. For each main,
in the order a real stringer uses (Wilson: start at the head with the two centre mains, then outward,
alternating sides: M08, M09, M07, M10, M06, M11, ... M01, M16), the motions are those of milestone 2:
  each motion from a collision-free pose 80 mm above its start, straight down, then:
  1 insert:   push the end into the first hole from outside (hand from 35/38 mm in front to 4 mm in front)
  2 regrasp:  come down open inside the racket 22 mm beyond the first hole
  3 pull:     pull along the main to 30 mm before the second hole
  4 push out: push to 4 mm before the second hole
  5 pull out: grasp the end outside the second hole and pull it 66 mm out, 35 deg upward (as step A8)
  6 carry:    carry the end around the frame to 38 mm in front of the next main's first hole on that side
The strings installed before each main are added as obstacles (straight mains in the string plane, and
short snug loops 10 mm outside the frame between neighbouring holes). Both clamps are lowered out of
the way (a clamp's place depends on the stringer's choice; the clamps are checked in fc_run.py).
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scene_fc  # noqa: E402
import ms_core  # noqa: E402
from ms_core import Failure, pinch_rot  # noqa: E402
from main_string_run import CLOSED_PLAN, OPEN, WALL_CLEAR  # noqa: E402
from scene_fc import hole_world  # noqa: E402
import fc_run  # noqa: E402

RESULTS = HERE / "results"
LEFT = [8, 7, 6, 5, 4, 3, 2, 1]
RIGHT = [9, 10, 11, 12, 13, 14, 15, 16]


def wilson_order():
    order = []
    for i in range(8):
        for side in (LEFT, RIGHT):
            k = side[i]
            first, second = ("head", "throat") if i % 2 == 0 else ("throat", "head")
            nxt = side[i + 1] if i < 7 else None
            order.append({"main": f"M{k:02d}", "first": f"M{k:02d}-{first}", "second": f"M{k:02d}-{second}",
                          "next_first": None if nxt is None else f"M{nxt:02d}-{second}"})
    return order


def capsule(body, name, a, b, r=0.000625):
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b], size=[r, 0, 0],
                  rgba=[1, 0.4, 0.7, 1], contype=3, conaffinity=3)


def planner_with(installed):
    spec = scene_fc.build_spec(with_string=False)
    body = spec.worldbody.add_body(name="installed")
    for i, item in enumerate(installed):
        h1, h2 = hole_world(item["first"]), hole_world(item["second"])
        capsule(body, f"main_{item['main']}", h1["exit"], h2["exit"])
        capsule(body, f"main_{item['main']}_in1", h1["entry"], h1["exit"])
        capsule(body, f"main_{item['main']}_in2", h2["entry"], h2["exit"])
        if item.get("next_first") and any(x["first"] == item["next_first"] for x in installed):
            n = hole_world(item["next_first"])
            out = -h2["dir"]
            pts = [h2["entry"], h2["entry"] + out * 0.010, n["entry"] + out * 0.010, n["entry"]]
            for j in range(3):
                capsule(body, f"main_{item['main']}_loop{j}", pts[j], pts[j + 1])
    # the head link between the two centre mains
    if len(installed) >= 2:
        a, b = hole_world("M08-head"), hole_world("M09-head")
        out = -a["dir"]
        pts = [a["entry"], a["entry"] + out * 0.010, b["entry"] + out * 0.010, b["entry"]]
        for j in range(3):
            capsule(body, f"main_headlink{j}", pts[j], pts[j + 1])
    P = fc_run.FCPlanner.__new__(fc_run.FCPlanner)
    P.model = spec.compile()
    m = P.model
    P.arm = ms_core.Arm(m)
    P.cdata = mujoco.MjData(m)
    link0 = m.body("link0").id
    P.robot = {b for b in range(m.nbody) if m.body_rootid[b] == link0}
    P.base, P.floor = link0, m.geom("floor").id
    d = mujoco.MjData(m)
    scene_fc.machine_state(m, d)
    for k in "AB":
        d.qpos[m.jnt_qposadr[m.joint(f"tf7000_clamp{k}_lift").id]] = scene_fc.LIFT_DOWN
    d.qpos[m.jnt_qposadr[m.joint("fc_guide_drop").id]] = scene_fc.GUIDE_DROP
    P.template = d.qpos.copy()
    P.strings_on = 1          # installed strings are obstacles: fine joint-path checks (fc_run.FCPlanner)
    return P


def hover_q(P, p, rot, finger):
    """A collision-free arm pose with the pad 80 mm above p (several IK start guesses)."""
    for seed in [P.arm.home] + P.arm.seeds:
        q, pe, ae = P.arm.solve(seed, p + np.array([0, 0, 0.08]), rot, iters=400)
        if P.arm.good(pe, ae) and P.collision(q, finger) is None:
            return q
    return None


def check_main(P, item):
    """Each motion is checked on its own: from a collision-free pose 80 mm above its start, straight
    down to the start, then the motion itself (IK + collision checks every 1-2 mm). The transfer moves
    between motions are not checked (in fc_run.py they are planned the same way, from above)."""
    F, S = hole_world(item["first"]), hole_world(item["second"])
    fwd = F["dir"]                                   # hole axis (outside the racket)
    u = S["exit"] - F["exit"]                        # the string line inside the racket (the outer holes are
    u = u / np.linalg.norm(u)                        # drilled at an angle to it)
    rot, rot_in = pinch_rot(fwd), pinch_rot(u)
    lead = 0.035 if item["first"].endswith("head") else 0.038
    z = scene_fc.ZR

    def at(p):
        p = np.array(p, float)
        p[2] = z
        return p

    def motion(name, start, target, finger, rot_=rot):
        q = hover_q(P, start, rot_, finger if finger >= OPEN else OPEN)
        if q is None:
            return {"motion": name, "ok": False, "problem": "no collision-free arm pose above the start"}
        try:
            qs = P.line(q, start, rot_, finger, name + " (down to the start)")
            if np.linalg.norm(target - start) > 1e-6:
                P.line(qs[-1], target, rot_, finger, name)
        except Failure as e:
            return {"motion": name, "ok": False, "problem": str(e)}
        return {"motion": name, "ok": True, "problem": None}

    mo = [motion("1 insert", at(F["entry"] - fwd * lead), at(F["entry"] - fwd * WALL_CLEAR), CLOSED_PLAN),
          motion("2 regrasp inside", at(F["exit"] + u * 0.0225), at(F["exit"] + u * 0.0225), OPEN, rot_in),
          motion("3 pull along the main", at(F["exit"] + u * 0.0225), at(S["exit"] - u * 0.030), CLOSED_PLAN, rot_in),
          motion("4 push out", at(S["exit"] - u * 0.030), at(S["exit"] - u * WALL_CLEAR), CLOSED_PLAN, rot_in)]
    so = -S["dir"]                                   # out of the second hole, along its axis
    mo.append(motion("5 pull out", at(S["entry"] + so * (WALL_CLEAR + 0.002)),
                     at(S["entry"] + so * (WALL_CLEAR + 0.002)) + (so * np.cos(np.radians(35)) + [0, 0, np.sin(np.radians(35))]) * 0.066,
                     CLOSED_PLAN, pinch_rot(so)))
    if item["next_first"]:
        N = hole_world(item["next_first"])
        f2 = N["dir"]
        mo.append(motion("6 carry to the next main", at(N["entry"] - f2 * 0.038), at(N["entry"] - f2 * 0.038),
                         CLOSED_PLAN, pinch_rot(f2)))
    return mo


def main():
    order = wilson_order()
    out, installed = [], []
    for item in order:
        P = planner_with(installed)
        mo = check_main(P, item)
        ok = all(x["ok"] for x in mo)
        out.append({**item, "all_motions_ok": ok, "motions": mo, "installed_before": len(installed)})
        print(f"{item['main']} ({item['first']} -> {item['second']}): {'OK' if ok else 'PROBLEM'}"
              + ("" if ok else "  " + "; ".join(f"{x['motion']}: {x['problem']}" for x in mo if not x["ok"])), flush=True)
        installed.append(item)
    RESULTS.mkdir(exist_ok=True)
    summary = {"mains_all_motions_ok": sum(x["all_motions_ok"] for x in out), "mains_total": len(out),
               "setup": {"turntable_deg": scene_fc.ANGLE, "robot_base": list(scene_fc.ROBOT_BASE),
                         "clamps": "lowered out of the way", "method": "milestone-2 motions, kinematic check"}}
    (RESULTS / "reach_all16.json").write_text(json.dumps({"summary": summary, "mains": out}, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
