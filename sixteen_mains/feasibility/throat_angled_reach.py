r"""
throat_angled_reach.py - kinematic search (IK + collision checks, as reach_all16.py) for the throat holes of
mains 4 and 5 on both sides, where the throat arm crosses the hole axis 12 mm (4T) and 24 mm (5T) outside
the hole: a string held straight along the axis would have to pass through the frame there.

Idea: hold the string at an ANGLE, coming down from above the throat arm (pitch) and/or turned toward the
open throat (yaw). The fingers pinch the string between their flat pads; the hand may also be turned about
the pinch axis (the string then crosses the pads diagonally) and rolled about the string.

  insert  (5T, 12T):  string end pointing into the hole along d = pitched/yawed hole axis; the hand pushes
                      along d until the fingers are `stop` mm from the hole entry. The straight stub between
                      fingers and hole must not pass through the frame (ray check).
  pull out (4T, 13T): the end, pushed out of the hole from inside, sticks out along the hole axis; the hand
                      grasps it c mm outside (pad turned about the pinch axis by `tilt`) and pulls it out and
                      up at `up` degrees, 66 mm.
    .venv\Scripts\python.exe sixteen_mains\feasibility\throat_angled_reach.py   -> results/throat_angled_reach.json
"""
import itertools
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "four_mains"))
import reach_all16 as R  # noqa: E402
import reach_alternatives as RA  # noqa: E402
import scene_fc  # noqa: E402
from main_string_run import CLOSED_PLAN  # noqa: E402

OUT = HERE / "results"


def string_rot(x, roll_deg=0.0, tilt_deg=0.0):
    """Hand frame: x along the string, y = pinch axis (horizontal before roll), z = approach (down-ish).
    roll: about the string; tilt: about the pinch axis (string crosses the pads diagonally)."""
    x = np.asarray(x, float) / np.linalg.norm(x)
    y = -np.cross([0, 0, 1.0], x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    Rm = np.column_stack([x, y, z])
    a, b = math.radians(roll_deg), math.radians(tilt_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return Rm @ rx @ ry


def tilted(f, pitch_deg, yaw_deg, centre_sign):
    """Hole direction f (into the racket) turned: the string comes down from above (pitch) and from the
    side of the racket's centre line (yaw > 0)."""
    p, y = math.radians(pitch_deg), math.radians(yaw_deg) * centre_sign
    c, s = math.cos(y), math.sin(y)
    fy = np.array([c * f[0] - s * f[1], s * f[0] + c * f[1], 0.0])
    return fy * math.cos(p) + np.array([0, 0, -math.sin(p)])


def ray_clear(P, p0, v, L):
    """Does the straight string from p0 along v (length L) stay clear of the racket and machine?"""
    m, d = P.model, P.cdata
    d.qpos[:] = P.template
    mujoco.mj_kinematics(m, d)
    gid = np.zeros(1, np.int32)
    side = np.cross(v, [0, 0, 1.0])
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0, 0])
    up = np.cross(side, v)
    for off in (np.zeros(3), side * 0.0007, -side * 0.0007, up * 0.0007, -up * 0.0007):
        dist = mujoco.mj_ray(m, d, p0 + off, v, None, 1, -1, gid)
        if 0 <= dist < L and not m.body(m.geom_bodyid[gid[0]]).name.startswith(("link", "hand", "left_f", "right_f")):
            return False, m.geom(int(gid[0])).name
    return True, None


def search_insert(P, hole, log):
    """For each string angle whose stub is clear of the frame: can the hand push to `stop` mm from the hole?
    The easiest (20 mm) is tried first; smaller stops only if that works."""
    h = scene_fc.hole_world(hole)
    f = h["dir"]
    cs = -np.sign(h["entry"][0])            # +1: toward the racket centre line
    found = []
    for pitch, yaw in itertools.product((0, 20, 35, 50, 65), (0, 20, -20)):
        d = tilted(f, pitch, yaw, cs)
        ok_stub, why = ray_clear(P, h["entry"] - d * 0.0005, -d, 0.040)
        if not ok_stub:
            log(f"  {hole} pitch {pitch} yaw {yaw}: string stub would pass through {why}")
            continue
        best = None
        for stop in (0.020, 0.012, 0.008):
            hit = None
            for roll, tilt in ((0, 0), (30, 0), (-30, 0), (0, 30), (0, -30), (60, 0), (-60, 0)):
                ok, why = RA.feasible(P, h["entry"] - d * (stop + 0.015), h["entry"] - d * stop, CLOSED_PLAN,
                                      string_rot(d, roll, tilt))
                if ok:
                    hit = (roll, tilt)
                    break
            if not hit:
                break
            best = {"pitch_deg": pitch, "yaw_toward_centre_deg": yaw, "fingers_stop_mm_from_hole": round(stop * 1000),
                    "hand_roll_deg": hit[0], "pad_tilt_deg": hit[1]}
        log(f"  {hole} pitch {pitch} yaw {yaw}: {best if best else 'hand blocked (last: ' + str(why) + ')'}")
        if best:
            found.append(best)
    return found


def search_pull_out(P, hole, log):
    """Grasp the end c mm outside the hole (hand rolled about the string / pads tilted), then pull 66 mm out
    and up. The grasp pose is checked first; the pull directions only for grasps that work."""
    h = scene_fc.hole_world(hole)
    so = -h["dir"]
    found = []
    rots = [(r, t) for r in (0, 30, -30, 60, -60, 90, -90) for t in (0, 30, -30, 60, -60)]
    for c in (0.005, 0.007, 0.009):
        p = h["entry"] + so * c
        grasps = [(r, t) for r, t in rots if RA.feasible(P, p, p, CLOSED_PLAN, string_rot(so, r, t))[0]]
        log(f"  {hole} grasp {c * 1000:.0f} mm outside: {len(grasps)} of {len(rots)} hand poses reach it {grasps[:6]}")
        for up in (45, 60, 75, 88):
            dpull = so * math.cos(math.radians(up)) + np.array([0, 0, math.sin(math.radians(up))])
            for r, t in grasps:
                ok, why = RA.feasible(P, p, p + dpull * 0.066, CLOSED_PLAN, string_rot(so, r, t))
                if ok:
                    found.append({"grasp_mm_outside": round(c * 1000), "pull_up_deg": up, "hand_roll_deg": r, "pad_tilt_deg": t})
                    log(f"  {hole} grasp {c * 1000:.0f} mm, pull {up} deg up: OK with roll {r}, tilt {t}")
                    break
    return found


def main():
    order = R.wilson_order()
    idx = {it["main"]: k for k, it in enumerate(order)}
    rep = {}
    t0 = time.time()

    def log(x):
        print(f"{x}  ({time.time() - t0:.0f} s)", flush=True)

    todo = [(m, h, k) for m, h, k in (("M05", "M05-throat", "insert"), ("M04", "M04-throat", "pull_out"),
                                      ("M12", "M12-throat", "insert"), ("M13", "M13-throat", "pull_out"))
            if len(sys.argv) < 2 or m in sys.argv[1:]]
    for main, hole, kind in todo:
        P = R.planner_with(order[:idx[main]])
        res = search_insert(P, hole, log) if kind == "insert" else search_pull_out(P, hole, log)
        rep[f"{main} {kind} {hole}"] = res
        log(f"{main} {kind} at {hole}: {len(res)} solutions")
        OUT.mkdir(exist_ok=True)
        (OUT / "throat_angled_reach.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
