r"""
clamp_B_transfer_feasibility.py - planner / geometry only (no physics) check of moving TF7000 clamp B from end B (in
M09-head, where it has held end B since step B3) onto M08 at the head, where it would become the fixed central clamp
that locks the division of the string after step L (2026-11-13). Start: the real checkpoints/transition/after_A11.pkl.
Machine joint positions are set directly in a copy of the state for each check; nothing is stepped or saved.

  1. A-side compatibility: with clamp B closed on M08 (at several depths inside the head) can the Panda still do
     A13 / A14 on M07 (pinch on M07, pushing the tip out through M07-head ends WALL_CLEAR = 4 mm from its inner end)?
     For each clamp B position: the closest point to M07-head the closed fingers can reach collision-free.
  2. End B under control: the Panda grasps end B's string just OUTSIDE M09-head (first point >= 13 mm from any other
     string), clamp B opens and lowers, the Panda draws end B back out of M09-head and lowers it to hang beside the
     machine, then lets go. IK and collisions with the string as an obstacle.
  3. Clamp B's path (open, lowered under the string plane, across 10.8 mm, raised around M08): smallest distance of
     clamp B to the racket frame, to clamp A, to the robot, and to every string piece except the one it closes on.

    .venv\Scripts\python.exe six_mains\clamp_B_transfer_feasibility.py
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

import transition_test as TT
from transition_test import TM, THT, CLOSED_PLAN, OPEN
from step_L_feasibility import goto_q, place_strings
from main_string_run import WALL_CLEAR
import tip_holder_test as THT0

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "four_mains"))
import scene_fc  # noqa: E402

OUTFILE = TM.RESULTS / "clamp_B_transfer_feasibility.json"
DEPTHS = (0.011, 0.030, 0.060, 0.100)        # clamp B jaw centre from M08-head's inner end (m)
JAW_OPEN, JAW_CLOSED = 0.0, 0.00156          # jaw joint positions (after_A10: open; after_A11: closed on the string)
PULL_OUT = 0.080                             # draw end B this far back out of M09-head (it is 55 mm in)


def setup():
    run = TT.TransitionRun(TT.OUT, TT.OUT, "_clampB_feasibility")
    S = run.S
    S.load(TT.OUT / "after_A11.pkl")
    run.set_side("A")
    S.active = "A"
    return run


def jadr(S, name):
    return S.model.jnt_qposadr[S.model.joint(name).id]


def set_clamp(S, key, rail=None, cross=None, lift=None, jaws=None):
    d = S.data
    for j, v in (("rail", rail), ("cross", cross), ("lift", lift)):
        if v is not None:
            d.qpos[jadr(S, f"tf7000_clamp{key}_{j}")] = v
    if jaws is not None:
        for k in (0, 1):
            d.qpos[jadr(S, f"tf7000_clamp{key}_jaw{k}")] = jaws
    mujoco.mj_forward(S.model, d)


def clamp_geoms(S, key):
    m = S.model
    return [g for g in range(m.ngeom) if f"clamp{key}" in m.body(m.geom_bodyid[g]).name and
            (m.geom_contype[g] | m.geom_conaffinity[g])]


def min_dist(S, g1s, g2s, distmax=0.05):
    m, d = S.model, S.data
    ft, best = np.zeros(6), (distmax, None)
    for a in g1s:
        for b in g2s:
            v = mujoco.mj_geomDistance(m, d, a, b, distmax, ft)
            if v < best[0]:
                best = (v, (m.geom(a).name, m.geom(b).name))
    return round(best[0] * 1000, 2), best[1]


def a_side_check(run, q0, label, main="M07"):
    """Closed pinch on `main` moving the WHOLE way from beyond the throat-side clamp (y = +120 mm) toward its head hole
    (A13 pull, then A14 push; for M09 the same path of end B's side): closest reachable point to the head hole."""
    S, P = run.S, run.P
    h7h = run.h[f"{main}-head"]
    u = -h7h["dir"]                                     # toward M07-head (racket -y)
    rot = TT.TILTED_ROT(u, 0.0)[0]
    x7 = h7h["entry"][0]
    z = h7h["entry"][2]
    start = np.array([x7, 0.120, z])
    P.sync(S)
    try:
        q = goto_q(P, q0, start + [0, 0, 0.06], rot, OPEN, f"{label}: above M07")
        q = P.line(q[-1], start, rot, OPEN, f"{label}: down onto M07")[-1]
    except THT.Failure as e:
        return {"start": str(e)}
    goal_from_wall = WALL_CLEAR
    reach, why = None, None
    for d_wall in np.arange(goal_from_wall, 0.080, 0.002):
        p = np.array([x7, h7h["exit"][1] + h7h["dir"][1] * d_wall, z])
        try:
            P.line(q, p, rot, CLOSED_PLAN, f"{label}: along M07 toward M07-head")
            reach = d_wall
            break
        except THT.Failure as e:
            why = why or f"{round(d_wall * 1000)} mm: {e}"
    return {"closest_pad_to_M07_head_inner_end_mm": None if reach is None else round(reach * 1000),
            "A14_needs_mm": round(WALL_CLEAR * 1000), "A14_ok": bool(reach is not None and reach <= WALL_CLEAR + 1e-9),
            "first_refusal": why}


def end_B_grasp(run, q0):
    """Grasp end B's string just outside M09-head, draw it back out of the head, lower it, let go."""
    S, P = run.S, run.P
    h9 = run.h["M09-head"]
    out = -h9["dir"]                                    # outward from the head (racket -y)
    pts = S.string_points("A")                          # from end B
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    best, tried = None, []
    for s in np.arange(0.060, 0.400, 0.004):
        i = int(np.argmin(abs(arc - s)))
        p = pts[i]
        if float((p - h9["entry"]) @ out) < 0.008:      # still in or at the hole
            continue
        others = pts[np.abs(arc - s) > THT0.OWN_ARC]
        dmin = float(np.min(np.linalg.norm(others - p, axis=1)))
        if dmin >= THT0.FINGER_CLEAR:
            t = pts[min(i + 2, len(pts) - 1)] - pts[max(i - 2, 0)]     # along the string, away from end B
            t = t / np.linalg.norm(t)
            hz = np.array([t[0], t[1], 0.0])
            hz = hz / np.linalg.norm(hz) if np.linalg.norm(hz) > 0.2 else out.copy()
            rot_try = TT.T2.tilted_rot(hz, float(np.clip(math.degrees(math.asin(np.clip(-t[2], -1, 1))), -40, 40)))[0]
            try:
                P.sync(S, [S.pad(), p])
                qq = goto_q(P, q0, p + [0, 0, 0.06], rot_try, OPEN, "probe")
                P.line(qq[-1], p, rot_try, OPEN, "probe")
                best = (p, s, dmin, t)
                break
            except THT.Failure as e:
                tried.append(f"{round(s * 1000)} mm from end B: {e}")
    if best is None:
        return {"grasp": "no reachable point within 400 mm of end B outside M09-head is 13 mm clear of other string",
                "tried": tried[:6] + tried[-3:], "n_tried": len(tried)}, q0
    p, s, dmin, t = best
    horiz = np.array([t[0], t[1], 0.0])
    slope = math.degrees(math.asin(np.clip(-t[2], -1, 1)))
    res = {"refused_closer_points": len(tried), "grasp_from_end_B_mm": round(s * 1000), "outside_M09_head_mm": round(float((p - h9["entry"]) @ out) * 1000, 1),
           "clearance_to_other_string_mm": round(dmin * 1000, 1), "string_slope_down_deg": round(slope, 1)}
    tilt = float(np.clip(slope, -40.0, 40.0))
    if np.linalg.norm(horiz) < 0.2:
        horiz = out.copy()
    horiz /= np.linalg.norm(horiz)
    rot, _ = TT.T2.tilted_rot(horiz, tilt)
    res["finger_tilt_deg"] = round(tilt, 1)
    qs = []
    try:
        P.sync(S, [S.pad(), p + [0, 0, 0.06]])
        qs += goto_q(P, q0, p + [0, 0, 0.06], rot, OPEN, "end B: above the grasp point")
        P.sync(S, [S.pad(), p])
        qs += P.line(qs[-1], p, rot, OPEN, "end B: fingers down beside the string")
        res["grasp"] = "ok"
        # clamp B opens and lowers before end B is drawn out
        set_clamp(S, "B", jaws=JAW_OPEN, lift=scene_fc.LIFT_DOWN)
        a_g = float(arc[int(np.argmin(np.linalg.norm(pts - p, axis=1)))])
        place_strings(run, lambda sA: sA > S.length - a_g - 0.040)     # end B's piece moves with the hand
        e1 = p + out * PULL_OUT
        qs += P.line(qs[-1], e1, rot, CLOSED_PLAN, "end B: draw it back out of M09-head")
        e2 = e1 + np.array([0, 0, -0.15])
        qs += P.line(qs[-1], e2, rot, CLOSED_PLAN, "end B: lower it beside the head")
        P.sync(S, [e2])
        qs += P.line(qs[-1], e2 + out * 0.03, rot, OPEN, "end B: let go and move away")
        res["draw_out_lower_release"] = "ok"
        res["end_B_after_draw_out_mm_outside_M09_head"] = round((PULL_OUT - 0.055) * 1000)
    except THT.Failure as e:
        res.setdefault("grasp", "ok")
        res["draw_out_lower_release"] = str(e)
    finally:
        set_clamp(S, "B", jaws=JAW_CLOSED, lift=0.0)
    return res, (qs[-1] if qs else q0)


def end_B_inside(run, q0):
    """Grasp end B INSIDE the racket beyond clamp B (validated B4: pad centre 12 mm beyond the jaws, fingers along
    M09), hold it while clamp B opens, lowers and moves across; then let go and lift."""
    S, P = run.S, run.P
    h9 = run.h["M09-head"]
    u = h9["dir"]                                       # into the racket along M09
    jc = (S.data.xpos[S.jaw_body_ids["B"][0]] + S.data.xpos[S.jaw_body_ids["B"][1]]) / 2
    pts = S.string_points("A")                          # from end B
    want = jc + u * (0.003 + 0.012)
    i = int(np.argmin(np.linalg.norm(pts - want, axis=1)))
    p = pts[i]
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    others = pts[np.abs(arc - arc[i]) > THT0.OWN_ARC]
    dmin = float(np.min(np.linalg.norm(others - p, axis=1)))
    rot = TT.TILTED_ROT(u, 0.0)[0]
    res = {"grasp_from_end_B_mm": round(float(arc[i]) * 1000, 1), "pad_beyond_clamp_B_jaws_mm": 12,
           "string_ahead_of_pad_centre_mm": round(float(arc[i]) * 1000, 1),
           "nearest_other_string_mm": round(dmin * 1000, 1), "open_fingers_clear": bool(dmin >= THT0.FINGER_CLEAR)}
    qs = []
    try:
        P.sync(S, [S.pad(), p + [0, 0, 0.06]])
        qs += goto_q(P, q0, p + [0, 0, 0.06], rot, OPEN, "end B inside: above")
        P.sync(S, [S.pad(), p])
        qs += P.line(qs[-1], p, rot, OPEN, "end B inside: fingers down beside M09")
        res["grasp"] = "ok"
    except THT.Failure as e:
        res["grasp"] = str(e)
        return res, q0
    # closed fingers on end B while clamp B moves to M08 at 11 mm: clearance hand <-> clamp B along its path
    S.data.qpos[S.arm.qadr] = qs[-1]
    S.data.qpos[S.arm.fadr] = CLOSED_PLAN
    mujoco.mj_forward(S.model, S.data)
    res["hand_vs_clamp_B_path_mm"] = None
    m = S.model
    robot = [g for g in range(m.ngeom) if m.geom_bodyid[g] in S.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
    rail0 = float(S.data.qpos[jadr(S, "tf7000_clampB_rail")])
    cross0 = float(S.data.qpos[jadr(S, "tf7000_clampB_cross")])
    x_t, y_t = scene_fc._clamp_spot("M08-head", 0.011)
    worst = (1.0, None)
    for r_, c_, l_ in ([(rail0, cross0, scene_fc.LIFT_DOWN * k / 4) for k in range(5)] +
                       [(rail0, cross0 + (y_t - cross0) * k / 6, scene_fc.LIFT_DOWN) for k in range(1, 7)] +
                       [(x_t, y_t, scene_fc.LIFT_DOWN * (1 - k / 4)) for k in range(1, 5)]):
        set_clamp(S, "B", rail=r_, cross=c_, lift=l_, jaws=JAW_OPEN)
        v = min_dist(S, clamp_geoms(S, "B"), robot)
        if v[0] < worst[0] * 1000:
            worst = (v[0] / 1000, v[1])
    set_clamp(S, "B", rail=rail0, cross=cross0, lift=0.0, jaws=JAW_CLOSED)
    res["hand_vs_clamp_B_path_mm"] = {"min_mm": round(worst[0] * 1000, 2), "pair": worst[1]}
    try:
        P.sync(S, [p])
        P.line(qs[-1], p + [0, 0, 0.04], rot, OPEN, "end B inside: let go and lift")
        res["release_and_lift"] = "ok"
    except THT.Failure as e:
        res["release_and_lift"] = str(e)
    return res, qs[-1]


def clamp_path(run, q_robot, depth):
    """Clamp B open: lower, across to M08, along the rail to `depth`, raise. Distances along the way."""
    S = run.S
    m = S.model
    rail0 = float(S.data.qpos[jadr(S, "tf7000_clampB_rail")])
    cross0 = float(S.data.qpos[jadr(S, "tf7000_clampB_cross")])
    x_t, y_t = scene_fc._clamp_spot("M08-head", depth)
    S.data.qpos[S.arm.qadr] = q_robot
    cg = clamp_geoms(S, "B")
    racket = [g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col_")]
    clampA = clamp_geoms(S, "A")
    robot = [g for g in range(m.ngeom) if m.geom_bodyid[g] in S.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
    sg = {m.geom(f"string_g{i}").id: i for i in range(len(S.string_points("A")) - 1)}
    a_m08h = S.arc_from_A(run.h["M08-head"]["entry"])[0]
    n = len(sg)
    jc_t = None
    path = ([("lower", rail0, cross0, scene_fc.LIFT_DOWN * k / 4) for k in range(5)] +
            [("across", rail0, cross0 + (y_t - cross0) * k / 6, scene_fc.LIFT_DOWN) for k in range(1, 7)] +
            [("along", rail0 + (x_t - rail0) * k / 6, y_t, scene_fc.LIFT_DOWN) for k in range(1, 7)] +
            [("raise", x_t, y_t, scene_fc.LIFT_DOWN * (1 - k / 4)) for k in range(1, 5)])
    rows = []
    for ph, r_, c_, l_ in path:
        set_clamp(S, "B", rail=r_, cross=c_, lift=l_, jaws=JAW_OPEN)
        pts = S.string_points("A")
        jc = (S.data.xpos[S.jaw_body_ids["B"][0]] + S.data.xpos[S.jaw_body_ids["B"][1]]) / 2
        # string pieces it may touch: everything except the M08 piece it is raised around (only when raised)
        arcA = {g: (n - i) * 0 for g, i in sg.items()}
        near = [g for g in sg if np.linalg.norm(S.data.geom_xpos[g] - jc) < 0.06]
        rows.append({"phase": ph, "rail": round(r_, 4), "cross": round(c_, 4), "lift_mm": round(l_ * 1000, 1),
                     "racket_mm": min_dist(S, cg, racket)[0], "clamp_A_mm": min_dist(S, cg, clampA)[0],
                     "robot_mm": min_dist(S, cg, robot)[0], "string_mm": min_dist(S, cg, near)[0] if near else None,
                     "string_piece": (min_dist(S, cg, near)[1] or [None, None])[1] if near else None})
        jc_t = jc
    # raised around M08: where is the M08 string between the open jaws?
    pts = S.string_points("A")
    j0, j1 = (S.data.xpos[b].copy() for b in S.jaw_body_ids["B"])
    jx = (j1 - j0) / np.linalg.norm(j1 - j0)
    u = run.h["M08-head"]["dir"]
    sel = pts[(np.abs((pts - jc_t) @ u) <= 0.003) & (np.linalg.norm(pts - jc_t, axis=1) < 0.010)]
    free = float(np.linalg.norm(j1 - j0)) / 2 - 0.002 - 0.000625
    side = (sel - jc_t) @ jx if len(sel) else np.array([np.nan])
    set_clamp(S, "B", rail=rail0, cross=cross0, lift=0.0, jaws=JAW_CLOSED)
    return {"depth_from_M08_head_inner_end_mm": round(depth * 1000), "joint_targets": {"rail": round(x_t, 4), "cross": round(y_t, 4)},
            "path": rows,
            "min_racket_mm": min(r["racket_mm"] for r in rows), "min_clamp_A_mm": min(r["clamp_A_mm"] for r in rows),
            "min_robot_mm": min(r["robot_mm"] for r in rows),
            "min_string_mm_while_lowered_or_moving": min((r["string_mm"] for r in rows[:-1] if r["string_mm"] is not None), default=None),
            "raised_M08_string_sideways_off_jaw_centre_mm": [round(float(np.nanmin(side)) * 1000, 2), round(float(np.nanmax(side)) * 1000, 2)],
            "open_jaw_free_space_each_side_mm": round(free * 1000, 2)}


def main():
    run = setup()
    S, P = run.S, run.P
    P.sync(S)
    q0 = S.q_cmd.copy()
    rail0 = float(S.data.qpos[jadr(S, "tf7000_clampB_rail")])
    cross0 = float(S.data.qpos[jadr(S, "tf7000_clampB_cross")])
    out = {"start": "checkpoints/transition/after_A11.pkl (no physics in this study)",
           "clamp_B_now": {"rail": round(rail0, 4), "cross": round(cross0, 4), "holds": "end B, 30.75 mm from its tip, 11 mm inside M09-head"}}
    # 1. A-side compatibility
    comp = {"clamp B as now (on end B, M09-head, 11 mm), along M07": a_side_check(run, q0, "now")}
    for dpt in DEPTHS:
        x_t, y_t = scene_fc._clamp_spot("M08-head", dpt)
        set_clamp(S, "B", rail=x_t, cross=y_t, lift=0.0, jaws=JAW_CLOSED)
        for main in ("M07", "M09"):
            comp[f"clamp B on M08, {round(dpt * 1000)} mm inside the head, along {main}"] = a_side_check(run, q0, f"M08 {dpt}", main)
    set_clamp(S, "B", rail=rail0, cross=cross0, lift=0.0, jaws=JAW_CLOSED)
    out["A13_A14_with_clamp_B_on_M08"] = comp
    # 2. end B
    eb, q_after = end_B_grasp(run, q0)
    out["end_B_control_outside_draw_out"] = eb
    out["end_B_control_inside_grasp"], _ = end_B_inside(run, q0)
    # 3. clamp path
    out["clamp_B_path"] = [clamp_path(run, q_after, dpt) for dpt in DEPTHS]
    OUTFILE.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
