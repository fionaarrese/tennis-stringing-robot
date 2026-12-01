r"""
a9_carry_feasibility.py - planner-only study (no physics) of a new ENDING for the A9 carry (2026-11-12).

Starting state: the real after_A8 checkpoint (transition_test.py; loop of string between M08-throat and the fingers
235.9 mm). The validated "up and around" beginning is kept (the straight string swings up around M08-throat to 60 deg).

  OLD ending (failed: tip 6 mm above M07-throat, free end turned 11 deg in the fingers): the hand turns 180 deg through
      the M07 side (-x) while it moves over the throat, then goes down in front of M07-throat. Measured result: the
      loop lay FLAT and SIDEWAYS (to x = -71 mm, over the M07 side).
  NEW ending ("outside, low"): the hand turns 180 deg through the OTHER side (+x, away from M07) while it stays above
      the OUTSIDE of the loop (TURN_OUT mm outside the throat, TURN_UP mm high); then it comes down and in to the
      point above M07-throat and down in front of it - the loop should hang as an upright U below the string plane,
      outside the frame, as it did in the validated tray run (tip aimed to 0.0 mm).

For both: IK and collisions of every waypoint (the runs' planner: racket, TF7000 incl. both clamps, supports, robot
itself), smallest distance of the hand / fingers / wrist to clamp A (the tip holder at M07-throat), to clamp B and to
the racket frame, and the pad's distance to M08-throat's outer end (it must never exceed the loop, and should never
grow - then no string has to slide through M08 either way).
Output: results/a9_carry_feasibility.json

    .venv\Scripts\python.exe six_mains\a9_carry_feasibility.py
"""
import json
import math

import mujoco
import numpy as np

import transition_test as TT
from transition_test import TM, THT, CLOSED_PLAN, _mat, _quat, _slerp

TURN_OUT, TURN_UP = 0.110, 0.150        # new ending: where the hand finishes its turn (outside, high)
LOW_UP = 0.025                          # variant C: down to this height (above the string plane) outside, then in
STEP, TURN_STEP = TT.CARRY_STEP, TT.CARRY_TURN_DEG
OUTFILE = TM.RESULTS / "a9_carry_feasibility.json"


def segs(keys):
    wps = []
    for (pa, Ra), (pb, Rb) in zip(keys[:-1], keys[1:]):
        ang = math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))
        n = max(1, int(math.ceil(max(np.linalg.norm(pb - pa) / STEP, ang / TURN_STEP))))
        for k in range(1, n + 1):
            wps.append((pa + (pb - pa) * k / n, _mat(_slerp(_quat(Ra), _quat(Rb), k / n))))
    return wps


def up_arc(run, p0, R0, L):
    E = run.h["M08-throat"]["entry"]
    out = -run.h["M08-throat"]["dir"]
    z = np.array([0, 0, 1.0])
    e = math.radians(TT.UP_ELEV_DEG)
    r0 = float(np.linalg.norm(p0 - E))
    e0 = math.asin(np.clip((p0 - E)[2] / r0, -1, 1))
    n = max(1, int(math.ceil((L - TT.UP_SLACK) * abs(e - e0) / STEP)))
    return [(E + (r0 + (L - TT.UP_SLACK - r0) * k / n) * (math.cos(e0 + (e - e0) * k / n) * out
                                                           + math.sin(e0 + (e - e0) * k / n) * z), R0)
            for k in range(1, n + 1)]


def yaw(R, deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]]) @ R


def new_ending(run, start, R0, R1, pre, variant, side=-90):
    """B: turn (same side as the old ending - the other side hits a wrist limit) while moving to TURN_OUT outside /
    TURN_UP high, then straight to above M07-throat.  C: as B, then first DOWN outside the frame to LOW_UP, then IN
    to above M07-throat at that low height."""
    E = run.h["M08-throat"]["entry"]
    out = -run.h["M08-throat"]["dir"]
    z = np.array([0, 0, 1.0])
    xo = (pre - E) * np.array([1.0, 0, 0])
    pt = E + out * TURN_OUT + z * TURN_UP + xo
    mid = (start + pt) / 2
    keys = [(start, R0), (mid, yaw(R0, side)), (pt, R1)]
    if variant == "C":
        keys.append((E + out * TURN_OUT + z * LOW_UP + xo, R1))
        keys.append((pre + z * (LOW_UP - float((pre - E)[2])) , R1))
    if variant == "B":
        keys.append((pre + z * 0.05, R1))
    return segs(keys)


def clearances(run, q_list):
    """Smallest distance (mm) of hand / fingers / wrist links to clamp A, clamp B and the racket frame, over q_list."""
    P = run.P
    m, d = P.model, P.cdata
    robot = [g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot and m.geom_contype[g] | m.geom_conaffinity[g]
             and m.body(m.geom_bodyid[g]).name in ("hand", "left_finger", "right_finger", "link7", "link6")]
    names = [m.geom(g).name for g in range(m.ngeom)]
    bodies = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
    groups = {"clamp A (tip holder, M07-throat)": [g for g in range(m.ngeom) if "clampA" in bodies[g] or "clampA" in names[g]],
              "clamp B (fixed, M09-head)": [g for g in range(m.ngeom) if "clampB" in bodies[g] or "clampB" in names[g]],
              "racket frame": [g for g in range(m.ngeom) if names[g].startswith("racket_col_")]}
    best = {k: (1e9, None) for k in groups}
    ft = np.zeros(6)
    for i, q in enumerate(q_list):
        d.qpos[:] = 0
        d.qpos[P.arm.qadr] = q
        d.qpos[P.arm.fadr] = CLOSED_PLAN
        for adr, name in P.mjoints:
            d.qpos[adr] = P.template[adr]
        mujoco.mj_forward(m, d)
        hand = d.xpos[m.body("hand").id]
        for k, gs in groups.items():
            near = [g for g in gs if np.linalg.norm(d.geom_xpos[g] - hand) < 0.30]
            for g2 in near:
                for g1 in robot:
                    dist = mujoco.mj_geomDistance(m, d, g1, g2, 0.10, ft)
                    if dist < best[k][0]:
                        best[k] = (dist, i)
    return {k: (None if v[1] is None else {"min_mm": round(v[0] * 1000, 1), "at_waypoint": v[1] + 1}) for k, v in best.items()}


def check(run, label, wps, q0, rot, pre, L):
    P = run.P
    E = run.h["M08-throat"]["entry"]
    dist = [float(np.linalg.norm(p - E)) * 1000 for p, _ in wps] + [float(np.linalg.norm(pre - E)) * 1000]
    res = {"waypoints": len(wps) + 1, "loop_mm": round(L * 1000, 1),
           "pad_to_M08_throat_mm": {"start": round(dist[0], 1), "max": round(max(dist), 1), "end": round(dist[-1], 1)},
           "never_longer_than_loop": bool(max(dist) <= L * 1000),
           "distance_never_grows": bool(all(b <= a + 0.5 for a, b in zip(dist[:-1], dist[1:])))}
    q, qs = q0, []
    try:
        for k, (p, R) in enumerate(wps):
            q = P.line(q, p, R, CLOSED_PLAN, f"{label} waypoint {k + 1}")[-1]
            qs.append(q)
        qs += P.line(q, pre, rot, CLOSED_PLAN, f"{label}: down in front of M07-throat")
        res["IK_and_collisions"] = "ok"
    except THT.Failure as e:
        res["IK_and_collisions"] = str(e)
    res["clearance"] = clearances(run, qs[::2])
    hand_x = [R[:, 0] for _, R in wps]
    res["hand_x_axis_mid_turn_points"] = "+x (away from M07)" if max(h[0] for h in hand_x) > 0.5 else "-x (toward M07)"
    return res


def main():
    run = TT.TransitionRun(TT.OUT, TT.OUT, "_feasibility")
    S, P = run.S, run.P
    S.load(TT.OUT / "after_A8.pkl")
    run.set_side("A")
    S.active = "A"
    P.sync(S)
    q0 = S.q_cmd.copy()
    R0 = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
    c = run.grip_chord()
    rot, x, tip_goal, pre = run.a9_targets(c)
    L = run._loop()
    out = {"start": "checkpoints/transition/after_A8.pkl (real A8 end)", "loop_mm": round(L * 1000, 1),
           "free_end_in_hand_deg": run.chord_angles(c)}
    old, _ = run.carry_waypoints(S.pad().copy(), R0, rot, pre, L, turn=-1)
    out["OLD ending (failed run)"] = check(run, "old", old, q0, rot, pre, L)
    arc = up_arc(run, S.pad().copy(), R0, L)
    for v, name in (("B", "NEW B: turn high above the outside, then down in front of M07"),
                    ("C", "NEW C: turn high above the outside, down OUTSIDE first, then in low to M07")):
        new = arc + new_ending(run, arc[-1][0], R0, rot, pre, v)
        out[name] = check(run, name[:5], new, q0, rot, pre, L)
        out[name]["turn_point_mm_from_M08_throat"] = {"out": TURN_OUT * 1000, "up": TURN_UP * 1000}
    try:
        new = arc + new_ending(run, arc[-1][0], R0, rot, pre, "B", side=+90)
        out["NEW B, other turning side"] = {"IK_and_collisions": check(run, "B-other", new, q0, rot, pre, L)["IK_and_collisions"]}
    except Exception as e:  # noqa: BLE001
        out["NEW B, other turning side"] = str(e)
    OUTFILE.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
