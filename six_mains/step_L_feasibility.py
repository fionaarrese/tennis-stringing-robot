r"""
step_L_feasibility.py - planner-only comparison (no physics) of two ways to feed end A's remaining string through
M08 while clamp A holds the tip in M07-throat (2026-11-13). Start: the real checkpoints/transition/after_A11.pkl.

  Option A, PUSH from inside the racket: grasp the M08 string inside the frame, push it toward M08-throat (the fed
      string leaves M08-throat into the loop; the string behind the fingers is drawn in through M08-head), open,
      slide back, regrasp; repeat.
  Option B, PULL from outside (the existing step L, tip_holder_test3/4): grasp the loop's M08 leg just outside
      M08-throat (first point >= 13 mm from any other string), pull along the line from the hole to the grasp point
      up to 150 mm, lay the pulled string aside below the racket, release, regrasp at the hole; repeat.

For the FIRST stroke of each option, from the real string state: IK and collisions with the same planner the runs use
(racket, TF7000 incl. both clamps, supports, robot itself) with the STRING as an obstacle - every piece except the
string the fingers hold or are meant to be beside; smallest distance of hand / fingers / wrist to clamp A, clamp B and
the frame; bend angles of the string at M08-head and M08-throat (friction); for A the free (unsupported) length ahead
of the fingers vs. the buckling length; for B whether the string beyond the grip (toward the clamped tip) stays slack.
Later strokes are estimated from the first (the string's shape after a stroke needs physics).

    .venv\Scripts\python.exe six_mains\step_L_feasibility.py
"""
import json
import math

import mujoco
import numpy as np

import transition_test as TT
import tip_holder_test4 as T4
import tip_holder_test as THT0
from transition_test import TM, THT, CLOSED_PLAN, OPEN
from a9_carry_feasibility import clearances
from main_string_run import WALL_CLEAR
import scene_main

OUTFILE = TM.RESULTS / "step_L_feasibility.json"
EI = 0.1917 * 0.0025                 # N m^2: string joint stiffness x piece length (the model's bending stiffness)
MU = scene_main.RACKET_FRICTION      # string on the frame holes (model value)
FINGER_HALF = 0.009                  # finger half length along the string (tip_holder_test3)
A_GRASP_FROM_THROAT = (0.040, 0.060, 0.080, 0.100, 0.130, 0.160, 0.200)   # option A grasp points (m from M08-throat's inner end)
A_PUSH_FORCES = (0.05, 0.15, 0.5, 1.0, 2.0)                                # N, for the buckling table


def setup():
    run = TT.TransitionRun(TT.OUT, TT.OUT, "_stepL_feasibility")
    S = run.S
    S.load(TT.OUT / "after_A11.pkl")
    run.set_side("A")
    S.active = "A"
    run.grasp_log = []
    return run


def place_strings(run, skip):
    """Planner obstacle capsules on every string piece pair except where skip(arc_from_A_mid) is true."""
    S, P = run.S, run.P
    P.sync(run.S)                                            # machine joints; no string
    m = P.model
    pts = S.string_points("A")[::-1]                         # from end A
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    a, b = pts[0:-2:2], pts[2::2]
    mid_arc = (arc[0:-2:2] + arc[2::2]) / 2
    k = 0
    for i in range(len(a)):
        if skip(mid_arc[i]) or k >= P.ncap:
            continue
        g = P.caps[k]
        m.geom_pos[g] = (a[i] + b[i]) / 2
        q = np.zeros(4)
        v = b[i] - a[i]
        mujoco.mju_quatZ2Vec(q, v / np.linalg.norm(v))
        m.geom_quat[g] = q
        k += 1
    P.strings_on = k
    return k


def goto_q(P, q0, p, rot, finger, label):
    """Planner.goto returns [(kind, joint path), ...]: flatten to one joint path."""
    return [q for _, qs in P.goto(q0, p, rot, finger, label) for q in qs]


def bend_deg(v, w):
    return round(math.degrees(math.acos(np.clip(v @ w / np.linalg.norm(v) / np.linalg.norm(w), -1, 1))), 1)


def hole_bends(run):
    """Angle between the string just outside each hole and the hole axis (deg)."""
    S = run.S
    out = {}
    for name in ("M08-head", "M08-throat", "M07-throat"):
        h = run.h[name]
        a_e = S.arc_from_A(h["entry"])[0]
        p_out = S.point_at_distance_from_tip(S.arc_from_tip(h["entry"])[0] + (0.015 if name != "M08-head" else -0.015)) \
            if False else None
        pts = S.string_points("A")[::-1]
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        side = +1 if name == "M08-head" else -1          # outside M08-head: further from end A; outside a throat: nearer
        if name == "M07-throat":
            side = +1
        i0 = int(np.argmin(abs(arc - a_e)))
        i1 = int(np.argmin(abs(arc - (a_e + side * 0.015))))
        out[name] = {"string_outside_vs_hole_axis_deg": bend_deg(pts[i1] - pts[i0], -h["dir"])}
    return out


def capstan(theta_deg):
    return round(math.exp(MU * math.radians(theta_deg)), 2)


def euler_len(force, K):
    """Free length (mm) at which a straight string of stiffness EI buckles under this push force."""
    return round(math.pi / K * math.sqrt(EI / force) * 1000, 0)


def option_B(run, q0, mode="lay"):
    """mode: 'lay' = the existing pull_tail stroke (pull, lay the string aside below the racket, release);
    'in_place' = pull, then release where the hand is and lift; 'axis' = as 'in_place' but grip and pull along
    M08-throat's axis (no bend at the hole)."""
    S, P = run.S, run.P
    run.grasp_log = []
    hole = "M08-throat"
    h = run.h[hole]
    so = -h["dir"]
    res = {}
    S.arc_window = S.arc_from_tip(h["entry"])[0] + 0.03
    try:
        g = run.grasp_target(hole)
        rot = run.grasp_rot(hole, so)
        a_g_tip = S.arc_from_tip(g)[0]
    finally:
        S.arc_window = None
    res["grasp"] = {**run.last_grasp, "grip_and_pull_slope_down_deg": round(run._tilt, 1)}
    x = run._pull_line
    if mode == "axis":
        rot, x = TT.TILTED_ROT(so, 0.0)
        run._tilt = 0.0
    stroke = TM.TAIL_STROKE
    if run._tilt > 0:
        stroke = min(stroke, T4.MAX_DROP / math.sin(math.radians(run._tilt)))
    res["stroke_mm"] = round(stroke * 1000)
    res["pull_line_vs_M08_throat_axis_deg"] = bend_deg(x, so)
    a_g = S.arc_from_A(g)[0]
    a_m08t = run.at_hole_from_A(hole)
    a_m07 = run.at_hole_from_A("M07-throat")
    qs, ok = [], "ok"
    try:
        P.sync(S, [S.pad(), g + [0, 0, 0.06]])
        qs += goto_q(P, q0, g + [0, 0, 0.06], rot, OPEN, "B: above the grasp point")
        P.sync(S, [S.pad(), g])
        qs += P.line(qs[-1], g, rot, OPEN, "B: fingers down beside the M08 leg")
        # closed: the held piece and M08 move with the hand; everything else is an obstacle
        place_strings(run, lambda s: s > a_g - 0.040)
        end = g + x * stroke
        qs += P.line(qs[-1], end, rot, CLOSED_PLAN, "B: pull along the hole->grasp line")
        mid = target = end
        if mode != "lay":
            P.sync(S, [end])
            qs += P.line(qs[-1], end + [0, 0, 0.03], rot, OPEN, "B: release in place and lift")
            raise StopIteration
        # lay aside (tail_method.lay_tail_aside), with the held string length after the stroke
        held = (a_m08t - a_g) + stroke
        v = TM.LAY_DIR[0] * np.array([1.0, 0, 0]) + TM.LAY_DIR[1] * so + TM.LAY_DIR[2] * np.array([0, 0, 1.0])
        target = h["entry"] + v / np.linalg.norm(v) * max(0.10, held - TM.LAY_SLACK)
        mid = (end + target) / 2 + [0, 0, 0.06]
        qs += P.line(qs[-1], mid, rot, CLOSED_PLAN, "B: carry the pulled string over the throat arm")
        qs += P.line(qs[-1], target, rot, CLOSED_PLAN, "B: lower it beside the racket")
        P.sync(S, [target])
        qs += P.line(qs[-1], target + [0, 0, 0.03], rot, OPEN, "B: release and lift")
        res["lay_aside_point_mm_from_M08_throat"] = round(float(np.linalg.norm(target - h["entry"])) * 1000, 1)
    except StopIteration:
        pass
    except THT.Failure as e:
        ok = str(e)
    res["IK_and_collisions_with_string_as_obstacle"] = ok
    res["clearance"] = clearances(run, qs[::2]) if qs else None
    # the string from the grip to M07-throat (toward the clamped tip) has a fixed length while the grip holds it:
    # the hand must stay closer to M07-throat than that, or it pulls on the tip
    beyond = a_g - a_m07
    path = [g + x * stroke * t for t in np.linspace(0, 1, 11)]
    if ok == "ok":
        path += [mid, target]
    far = max(float(np.linalg.norm(p - run.h["M07-throat"]["entry"])) for p in path)
    res["tip_side"] = {"string_from_grip_to_M07_throat_mm": round(beyond * 1000, 1),
                       "hand_farthest_from_M07_throat_mm": round(far * 1000, 1),
                       "slack_left_mm": round((beyond - far) * 1000, 1), "pulls_on_the_tip": bool(far >= beyond)}
    fed = stroke                                              # pulled along the line from the hole: 1:1
    res["string_fed_per_grip_mm"] = round(fed * 1000)
    res["grip_from_M08_throat_along_string_mm"] = round((a_m08t - a_g) * 1000)
    res["free_unsupported_string"] = "none in compression: the string between M08-throat and the fingers is in tension"
    return res


def option_A(run, q0):
    S, P = run.S, run.P
    ht, hh = run.h["M08-throat"], run.h["M08-head"]
    u = -ht["dir"]                                            # push direction: toward M08-throat (racket +y)
    rot = TT.TILTED_ROT(u, 0.0)[0]
    a_t_in = S.arc_from_A(ht["exit"])[0]                      # M08-throat inner end, from end A
    a_h_in = S.arc_from_A(hh["exit"])[0]
    pts = S.string_points("A")[::-1]
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    inside = lambda s: a_t_in - 0.002 <= s <= a_h_in + 0.002  # noqa: E731  (the M08 string inside the frame)
    rows = []
    for s in A_GRASP_FROM_THROAT:
        a_g = a_t_in + s
        g = S.point_at_distance_from_tip(S.arc_from_tip(ht["exit"])[0] + s) if False else None
        i = int(np.argmin(abs(arc - a_g)))
        g = pts[i]
        others = pts[~np.array([inside(v) for v in arc])]
        dmin = float(np.min(np.linalg.norm(others - g, axis=1)))
        row = {"grasp_mm_from_M08_throat_inner_end": round(s * 1000), "nearest_other_string_mm": round(dmin * 1000, 1),
               "open_fingers_clear_of_other_string": bool(dmin >= THT0.FINGER_CLEAR)}
        try:
            P.sync(S, [S.pad(), g + [0, 0, 0.06]])
            q = goto_q(P, q0, g + [0, 0, 0.06], rot, OPEN, "A: above the M08 string inside")[-1]
            P.sync(S, [S.pad(), g])
            q = P.line(q, g, rot, OPEN, "A: fingers down beside M08")[-1]
            row["grasp"] = "ok"
        except THT.Failure as e:
            row["grasp"] = str(e)
            rows.append(row)
            continue
        # push: closed fingers; the M08 string inside moves with them, everything else is an obstacle
        place_strings(run, inside)
        best, qs_best = None, None
        for end in np.arange(WALL_CLEAR, s, 0.002):            # the push ends `end` before the inner end of the hole
            p_end = ht["exit"] - u * end
            p_end = np.array([g[0], p_end[1], g[2]])
            try:
                qs = P.line(q, p_end, rot, CLOSED_PLAN, "A: push toward M08-throat")
                best, qs_best = end, qs
                break
            except THT.Failure as e:
                row.setdefault("first_refusal", f"{round(end * 1000)} mm: {e}")
        if best is None:
            row["push"] = "no collision-free push"
            rows.append(row)
            continue
        stroke = s - best
        row.update({"push_ends_mm_from_hole": round(best * 1000), "stroke_mm": round(stroke * 1000),
                    "free_length_ahead_of_fingers_at_start_mm": round((s - FINGER_HALF) * 1000),
                    "strokes_for_965_mm": math.ceil(0.965 / stroke) if stroke > 0 else None})
        try:                                                    # open, slide back along the string (string obstacle)
            P.sync(S, [g, p_end])
            P.line(qs_best[-1], g, rot, OPEN, "A: slide back open")
            row["slide_back"] = "ok"
        except THT.Failure as e:
            row["slide_back"] = str(e)
        row["clearance"] = clearances(run, qs_best[::2])
        rows.append(row)
    buck = {f"{f} N": {"K=0.7 (held by the fingers, guided by the hole)": euler_len(f, 0.7),
                       "K=2 (held by the fingers, free ahead)": euler_len(f, 2.0)} for f in A_PUSH_FORCES}
    return {"grasp_points": rows, "buckling_length_mm_by_push_force": buck,
            "push_line_vs_M08_throat_axis_deg": 0.0}


def main():
    run = setup()
    S, P = run.S, run.P
    P.sync(S)
    q0 = S.q_cmd.copy()
    a_head = run.at_hole_from_A("M08-head")
    target = S.length / 2 - TM.LINK_HALF
    pts = S.string_points("A")[::-1]
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    reserve = pts[(arc > a_head + 0.02) & (arc < S.length - 0.06)]
    out = {"start": "checkpoints/transition/after_A11.pkl (real A11 end; no physics in this study)",
           "string_to_feed_through_M08_mm": round((target - a_head) * 1000, 1),
           "now": run.snap(),
           "reserve_beyond_M08_head": {"length_mm": round((S.length - a_head) * 1000), "lowest_z_m": round(float(reserve[:, 2].min()), 4),
                                       "on_the_floor_pieces": int((reserve[:, 2] < 0.002).sum())},
           "main_spacing_mm": round(abs(run.h["M08-throat"]["entry"][0] - run.h["M07-throat"]["entry"][0]) * 1000, 1),
           "hole_bends": hole_bends(run), "racket_friction_mu": MU,
           "string_bending_stiffness_EI_Nm2": EI}
    out["option_B_pull_outside"] = option_B(run, q0, "lay")
    out["option_B_release_in_place"] = option_B(run, q0, "in_place")
    out["option_B_pull_along_hole_axis"] = option_B(run, q0, "axis")
    run.grasp_log = []
    out["option_A_push_inside"] = option_A(run, q0)
    hb = out["hole_bends"]
    th_head = hb["M08-head"]["string_outside_vs_hole_axis_deg"]
    th_B = out["option_B_pull_outside"]["pull_line_vs_M08_throat_axis_deg"]
    out["friction_capstan_factor_exp_mu_theta"] = {
        "M08-head bend (both options)": {"deg": th_head, "factor": capstan(th_head)},
        "M08-throat bend, B (pull line vs hole axis)": {"deg": th_B, "factor": capstan(th_B)},
        "M08-throat bend, A (push along the axis)": {"deg": 0.0, "factor": 1.0}}
    OUTFILE.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
