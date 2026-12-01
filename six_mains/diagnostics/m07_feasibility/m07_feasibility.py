r"""
m07_feasibility.py - PLANNER ONLY (no physics: mj_step is disabled in this process, nothing is saved except the JSON
next to this file). Main M07 from the validated checkpoints/step_L/after_LC.pkl (2026-11-20).

Two-clamp strategy kept: clamp B stays closed on M08 (30 mm inside M08-head, the division); clamp A is the movable
tip holder; the Panda never lets go of the working string unless clamp A holds it.

Planned sequence (validated motions reused, names as in run 11 / six_run):
  M1  (A12) the Panda grasps end A INSIDE the bed, pad centre 5.5 mm beyond clamp A's jaws (fine-tip validated)
  M2        clamp A opens (stays raised around M07: the string slides through the open jaws during the pull)
  M3  (A13) pull across M07 toward M07-head, closed pinch along M07, to 4 mm (WALL_CLEAR) from M07-head's inner end
  M4  (A14) push the end out through M07-head (aimed pushes; before every release clamp A closes on M07, after
            every regrasp it opens) until the end is 30 mm outside M07-head
  M5  (new at a head hole; = step L's validated stroke) hand over hand at M07-head: grasp outside the hole,
            pull <= 150 mm along a planner-chosen line, clamp A closes, wide release (15 mm), lift, retreat,
            pre-settle + settle check, regrasp; until the throat loop M08->M07 is snug (last pull force-limited 1 N)
  M6        clamp A holds M07; the Panda lets go of the tail. For M06: clamp A moves (lowered) to M06-head, 11 mm
Checks: IK + collisions (racket, TF7000 incl. both clamps and head supports, robot itself, the string as obstacle),
clearances, clamp paths, string routing (side B near M07-head), loop vs robot.

    .venv\Scripts\python.exe six_mains\diagnostics\m07_feasibility\m07_feasibility.py
"""
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import step_L_test as SL  # noqa: E402
import transition_test as TT  # noqa: E402
from transition_test import THT, CLOSED_PLAN, OPEN  # noqa: E402
from step_L_feasibility import goto_q, place_strings  # noqa: E402
from a9_carry_feasibility import clearances  # noqa: E402
from clamp_B_transfer_feasibility import set_clamp, clamp_geoms, min_dist, jadr  # noqa: E402
from main_string_run import WALL_CLEAR  # noqa: E402
import tip_holder_test as THT0  # noqa: E402
from tf7000 import JAW, _clamp_spot  # noqa: E402

scene_fc = SL.scene_fc
_STEP = mujoco.mj_step


def _no_step(*a, **k):
    raise RuntimeError("mj_step is forbidden in this planner-only study")


mujoco.mj_step = _no_step

BEYOND = 0.0055               # A12 pad centre beyond clamp A's jaws (validated, six_run_fine / test D2)
PAD_HALF = 0.0025
M07H_MAX_FREE = 0.034         # A14: regrasp at most this far behind the end of the push (two_mains_run)
END_OUT = 0.030               # A14 target: end 30 mm outside M07-head (six_run END_OUT_TARGET)
STROKE = 0.150
HEADINGS = (0, -15, -30, -45, 15, 30)      # deg off M07-head's outward axis; negative = toward -x (away from side B)
RISES = (20, 30, 10, 40)
GRASP_OUT = (0.012, 0.016, 0.020)          # grasp outside M07-head (the end is 30 mm out after A14)
LIFT = 0.050


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def setup():
    run = SL.StepLRun(SL.OUT, HERE / "sandbox_out_never_written", "_m07plan")
    S = run.S
    extra = S.load(SL.OUT / "after_LC.pkl")
    run.notes, run.flags = extra["notes"], extra["flags"]
    run.clamp_of = extra.get("clamp_of", {"A": "A", "B": "B"})
    run.side = None
    run.set_side(extra["side"])
    run.use(*extra["use"])
    run.grasp_log = []
    return run


def arcs(S):
    pts = S.string_points("A")[::-1]
    return pts, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def place_segments(P, segs):
    """Planner obstacle capsules (10 mm) on the given list of (a, b) segments (predicted string)."""
    m = P.model
    m.geom_pos[P.caps] = [0, 0, -5.0]
    k = 0
    for a, b in segs:
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / 0.010)))
        for i in range(n):
            if k >= P.ncap:
                break
            p0, p1 = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
            g = P.caps[k]
            m.geom_pos[g] = (p0 + p1) / 2
            q = np.zeros(4)
            mujoco.mju_quatZ2Vec(q, unit(p1 - p0))
            m.geom_quat[g] = q
            k += 1
    P.strings_on = k
    return k


def poly_segs(pts, sel):
    idx = np.nonzero(sel)[0]
    out = []
    for i in idx[:-1]:
        if i + 1 in idx:
            out.append((pts[i], pts[i + 1]))
    return out


def robot_geoms(P):
    m = P.model
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]


def pdist(P, q, finger, g1s, g2s, distmax=0.10):
    """Smallest distance between two geom groups in the planner model, arm at q (machine from the template)."""
    m, d = P.model, P.cdata
    d.qpos[:] = P.template
    d.qpos[P.arm.qadr] = q
    d.qpos[P.arm.fadr] = finger
    mujoco.mj_forward(m, d)
    ft, best = np.zeros(6), (distmax, None)
    for a in g1s:
        for b in g2s:
            v = mujoco.mj_geomDistance(m, d, a, b, distmax, ft)
            if v < best[0]:
                best = (v, (m.geom(a).name, m.geom(b).name))
    return round(best[0] * 1000, 1), best[1]


def p_clamp_geoms(P, key):
    m = P.model
    return [g for g in range(m.ngeom) if f"clamp{key}" in m.body(m.geom_bodyid[g]).name and
            (m.geom_contype[g] | m.geom_conaffinity[g])]


def clear(run, qs):
    c = clearances(run, qs[::3] + [qs[-1]])
    return {"clamp A": c["clamp A (tip holder, M07-throat)"], "clamp B (on M08, fixed)": c["clamp B (fixed, M09-head)"],
            "racket frame": c["racket frame"]}


def segs_cross_xy(p, q, a, b):
    """2D segment intersection (xy); returns the parameter along p->q or None."""
    r, s = q[:2] - p[:2], b[:2] - a[:2]
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return None
    w = a[:2] - p[:2]
    t = (w[0] * s[1] - w[1] * s[0]) / den
    u = (w[0] * r[1] - w[1] * r[0]) / den
    return (t, u) if 0 <= t <= 1 and 0 <= u <= 1 else None


def main():
    t_wall = time.time()
    run = setup()
    S, P = run.S, run.P
    P.sync(S)
    q0 = S.q_cmd.copy()
    H = {n: scene_fc.hole_world(n) for n in ("M07-throat", "M07-head", "M08-throat", "M08-head", "M06-head",
                                              "M06-throat", "M09-head")}
    h7t, h7h = H["M07-throat"], H["M07-head"]
    fwd = h7t["dir"]                                   # along M07, throat -> head (world -y)
    out_h = -h7h["dir"]                                # outward at M07-head (world -y)
    pts, arc = arcs(S)
    a_m07t, a_m08t, a_m08h = (S.arc_from_A(H[n]["entry"])[0] for n in ("M07-throat", "M08-throat", "M08-head"))
    S.active = "A"
    jcA = (S.data.xpos[S.jaw_body_ids["A"][0]] + S.data.xpos[S.jaw_body_ids["A"][1]]) / 2
    jcB = (S.data.xpos[S.jaw_body_ids["B"][0]] + S.data.xpos[S.jaw_body_ids["B"][1]]) / 2
    beyond = float((pts[0] - jcA) @ fwd - JAW[1])
    R = {"start": "checkpoints/step_L/after_LC.pkl (read only; mj_step disabled; nothing saved)", "t": round(S.data.time, 3)}
    side_B = arc > a_m08h + 0.002
    m08_bed = (arc > a_m08t + 0.013) & (arc < a_m08h - 0.013)
    R["state"] = {
        "clamp_A": {"closed": bool(S.closed["A"]), "jaw_centre_mm": (jcA * 1000).round(1).tolist(),
                    "string_beyond_jaws_mm": round(beyond * 1000, 1)},
        "clamp_B": {"closed": bool(S.closed["B"]), "jaw_centre_mm": (jcB * 1000).round(1).tolist(),
                    "from_M08_head_inner_end_mm": round(float((jcB - H["M08-head"]["exit"]) @ H["M08-head"]["dir"]) * 1000, 1)},
        "loop_M08_M07_mm": round((a_m08t - a_m07t) * 1000, 1), "end_A_to_M08_head_mm": round(a_m08h * 1000, 1),
        "side_B_mm": round((arc[-1] - a_m08h) * 1000, 1),
        "side_B_nearest_to_M07_head_entry_mm": round(float(np.linalg.norm(pts[side_B] - h7h["entry"], axis=1).min()) * 1000, 1)}
    # M08 bed slack (the snug pull at the end draws on M08 between M08-throat and clamp B)
    jb_arc = S.arc_from_A(jcB)[0]
    R["state"]["M08_between_throat_and_clamp_B"] = {
        "string_mm": round((jb_arc - a_m08t) * 1000, 1),
        "straight_mm": round(float(np.linalg.norm(jcB - H["M08-throat"]["entry"])) * 1000, 1)}

    # ---------------- M1 (A12): grasp inside, beyond clamp A, while clamp A holds -----------------------------
    r1 = {"string_beyond_jaws_mm": round(beyond * 1000, 1), "pad_centre_beyond_jaws_mm": BEYOND * 1000,
          "string_ahead_of_pad_edge_mm": round((beyond - BEYOND - PAD_HALF) * 1000, 1),
          "rule": "needs >= 1 mm ahead of the pad edge (six_run_fine.s12)"}
    want = jcA + fwd * (JAW[1] + BEYOND)
    i_g = int(np.argmin(np.linalg.norm(pts - want, axis=1)))
    g = pts[i_g]
    rot = TT.TILTED_ROT(fwd, 0.0)[0]
    others = pts[np.abs(arc - arc[i_g]) > THT0.OWN_ARC]
    r1["nearest_other_string_mm"] = round(float(np.min(np.linalg.norm(others - g, axis=1))) * 1000, 1)
    q_grasp = None
    try:
        P.sync(S, [S.pad(), g])
        qs = goto_q(P, q0, g + [0, 0, 0.06], rot, OPEN, "M1: above end A inside the bed")
        P.sync(S, [S.pad(), g])
        qs += P.line(qs[-1], g, rot, OPEN, "M1: fingers down beside end A, beyond clamp A")
        hit = P.collision(qs[-1], CLOSED_PLAN)
        r1["IK_and_collisions"] = "ok" if hit is None else f"close: {hit}"
        r1["clearance"] = clear(run, qs)
        q_grasp = qs[-1]
    except THT.Failure as e:
        r1["IK_and_collisions"] = str(e)
    R["M1_A12_grasp_beyond_clamp_A"] = r1

    # ---------------- M2: clamp A opens with the Panda holding ----------------------------------------------
    r2 = {}
    sg = [S.model.geom(f"string_g{i}").id for i in range(len(pts) - 1)]
    near = [gid for gid in sg if np.linalg.norm(S.data.geom_xpos[gid] - jcA) < 0.06]
    r2["closed_jaws_to_string_mm"] = min_dist(S, clamp_geoms(S, "A"), near)[0]
    j0 = float(S.data.qpos[jadr(S, "tf7000_clampA_jaw0")])
    set_clamp(S, "A", jaws=0.0)
    r2["open_jaws_to_string_mm"], r2["open_jaws_nearest_pair"] = min_dist(S, clamp_geoms(S, "A"), near)
    P.sync(S)
    if q_grasp is not None:
        r2["open_clamp_A_to_closed_hand_mm"] = pdist(P, q_grasp, CLOSED_PLAN, robot_geoms(P), p_clamp_geoms(P, "A"))
    set_clamp(S, "A", jaws=j0)
    r2["string_control"] = "the Panda holds end A (M1) before clamp A opens; open jaws stay raised around M07"
    R["M2_clamp_A_opens"] = r2

    # ---------------- M3 (A13): pull across M07 to 4 mm from M07-head ----------------------------------------
    r3 = {}
    set_clamp(S, "A", jaws=0.0)
    P.sync(S)
    end3 = h7h["exit"] - fwd * WALL_CLEAR
    end3 = np.array([g[0], end3[1], g[2]])
    q_a13 = None
    if q_grasp is not None:
        place_strings(run, lambda s: s < a_m07t + 0.04)           # held / moving: end A, M07 and the loop leg
        try:
            qs = P.line(q_grasp, end3, rot, CLOSED_PLAN, "M3: pull across M07")
            r3["IK_and_collisions"] = "ok"
            r3["hand_travel_mm"] = round(float(np.linalg.norm(end3 - g)) * 1000, 1)
            r3["clearance"] = clear(run, qs)
            r3["closed_hand_to_clamp_B_mm"] = min(pdist(P, q, CLOSED_PLAN, robot_geoms(P), p_clamp_geoms(P, "B"))[0]
                                                  for q in qs[::4] + [qs[-1]])
            q_a13 = qs[-1]
        except THT.Failure as e:
            r3["IK_and_collisions"] = str(e)
        r3["string_drawn_into_M07_mm"] = r3.get("hand_travel_mm")
        r3["end_into_M07_head_hole_after_mm"] = round((float((end3 - h7h["exit"]) @ fwd) + beyond - BEYOND) * 1000, 1)
    R["M3_A13_pull_across_M07"] = r3

    # ---------------- M4 (A14): push the end out of M07-head (regrasps behind the end; clamp A holds meanwhile) --
    r4 = {"rule": "before each release clamp A closes on M07 (string along the axis through its jaws), after each "
                  "regrasp it opens"}
    # predicted string: M07 straight on its axis from the throat entry to the end; obstacles: M08 bed + side B
    segs_fixed = poly_segs(pts, side_B | m08_bed)
    jc_off = jcA - (h7t["entry"] + fwd * float((jcA - h7t["entry"]) @ fwd))
    r4["clamp_A_jaw_centre_off_M07_axis_mm"] = round(float(np.linalg.norm(jc_off[:2])) * 1000, 2)
    rows = []
    for back in (0.010, 0.020, M07H_MAX_FREE):
        p = h7h["exit"] - fwd * (WALL_CLEAR + back)
        p = np.array([g[0], p[1], g[2]])
        row = {"regrasp_mm_behind_push_end": round(back * 1000)}
        try:
            place_segments(P, segs_fixed)
            qq = goto_q(P, q_a13 if q_a13 is not None else q0, p + [0, 0, 0.03], rot, OPEN, "M4: lift / above regrasp")
            qq += P.line(qq[-1], p, rot, OPEN, "M4: fingers down beside M07")
            qq += P.line(qq[-1], end3, rot, CLOSED_PLAN, "M4: push toward M07-head")
            hit = P.collision(qq[-1], 0.015)
            row.update({"IK_and_collisions": "ok", "wide_release_15mm_at_push_end": hit or "ok",
                        "clearance": clear(run, qq)})
        except THT.Failure as e:
            row["IK_and_collisions"] = str(e)
        rows.append(row)
    r4["regrasp_and_push"] = rows
    r4["pushes_needed_estimate"] = "end at ~4 mm into the 13.6 mm hole after A13 -> 30 mm out: ~40 mm, 2 regrasps (<= 34 mm free)"
    R["M4_A14_push_out_of_M07_head"] = r4

    # ---------------- M5: hand over hand at M07-head ------------------------------------------------------
    r5 = {"string_to_draw_through_M07_mm": None}
    tail0 = h7h["entry"] + out_h * END_OUT
    m07_pred = [(h7t["entry"], h7h["entry"])]
    obst = segs_fixed + m07_pred
    sbp = pts[side_B]
    sb_arc = arc[side_B] - a_m08h
    grasps = []
    q_best = None
    for d_out in GRASP_OUT:
        gp = h7h["entry"] + out_h * d_out
        rot_o = TT.TILTED_ROT(out_h, 0.0)[0]
        row = {"grasp_out_of_M07_head_mm": round(d_out * 1000),
               "nearest_side_B_mm": round(float(np.linalg.norm(sbp - gp, axis=1).min()) * 1000, 1),
               "open_finger_rule_13mm": None}
        row["open_finger_rule_13mm"] = bool(row["nearest_side_B_mm"] >= THT0.FINGER_CLEAR * 1000)
        try:
            place_segments(P, [s for s in obst if min(np.linalg.norm(np.asarray(s[0]) - gp), np.linalg.norm(np.asarray(s[1]) - gp)) > 0.02])
            qq = goto_q(P, q0, gp + [0, 0, 0.06], rot_o, OPEN, "M5: above the grasp point outside M07-head")
            qq += P.line(qq[-1], gp, rot_o, OPEN, "M5: fingers down beside the end")
            hit = P.collision(qq[-1], CLOSED_PLAN)
            row["approach"] = "ok" if hit is None else f"close: {hit}"
            row["clearance"] = clear(run, qq)
            q_g = qq[-1]
        except THT.Failure as e:
            row["approach"] = str(e)
            grasps.append(row)
            continue
        cands = []
        for hd in HEADINGS:
            for rise in RISES:
                c = math.radians(hd)
                hz = unit(out_h * math.cos(c) + np.array([1.0, 0, 0]) * math.sin(c))    # +hd = toward +x
                dirn = hz * math.cos(math.radians(rise)) + np.array([0, 0, math.sin(math.radians(rise))])
                endp = gp + dirn * STROKE
                cand = {"heading_deg": hd, "rise_deg": rise}
                try:
                    place_segments(P, segs_fixed + [(h7t["entry"], h7h["exit"])])     # tail moves with the hand
                    rot_p = SL.rot_along(dirn)
                    qa = P.line(q_g, gp, rot_p, CLOSED_PLAN, "M5: fingers turn along the pull line")
                    qs = P.line(qa[-1], endp, rot_p, CLOSED_PLAN, "M5: pull out of M07-head")
                    wide = next((w for w in (0.015, 0.012, 0.010) if P.collision(qs[-1], w) is None), None)
                    if wide is None:
                        raise THT.Failure("no collision-free wide release")
                    place_segments(P, segs_fixed + m07_pred + [(h7h["entry"], endp)])
                    ql = P.line(qs[-1], endp + [0, 0, LIFT], rot_p, OPEN, "M5: lift the open hand")
                    qr = goto_q(P, ql[-1], gp + [0, 0, 0.06], rot_o, OPEN, "M5: back over the hole (retreat/regrasp)")
                    # string routing: does the pulled tail cross side B in plan view? (hole -> release point)
                    crossing = None
                    for k in range(len(sbp) - 1):
                        if sb_arc[k] > 0.8:
                            break
                        x = segs_cross_xy(h7h["entry"], endp, sbp[k], sbp[k + 1])
                        if x is not None:
                            pz = h7h["entry"][2] + (endp[2] - h7h["entry"][2]) * x[0]
                            crossing = {"side_B_mm_from_M08_head": round(sb_arc[k] * 1000), "tail_above_side_B_mm":
                                        round((pz - sbp[k][2]) * 1000, 1)}
                            break
                    cand.update({"ok": True, "wide_release_mm": round(wide * 1000), "crosses_side_B_in_plan": crossing,
                                 "hand_min_to_side_B_mm": round(min(float(np.linalg.norm(sbp - P.arm.fk(q)[0], axis=1).min())
                                                                    for q in qs[::3] + ql) * 1000, 1),
                                 "capstan_factor_at_hole": round(math.exp(0.30 * math.radians(math.degrees(math.acos(
                                     float(np.clip(dirn @ out_h, -1, 1)))))), 2),
                                 "clearance": clear(run, qa + qs + ql + qr)})
                    if q_best is None and crossing is None:
                        q_best = (qs[-1], cand)
                except THT.Failure as e:
                    cand.update({"ok": False, "why": str(e)[:160]})
                cands.append(cand)
        row["pull_lines"] = cands
        row["ok_lines"] = sum(c["ok"] for c in cands)
        row["ok_lines_not_crossing_side_B"] = sum(c["ok"] and c["crosses_side_B_in_plan"] is None for c in cands)
        grasps.append(row)
    r5["grasps"] = grasps
    loop_now = a_m08t - a_m07t
    drawn_before = (r3.get("hand_travel_mm") or 0) / 1000 + 0.045
    r5["string_to_draw_through_M07_mm"] = round((loop_now - 0.100) * 1000)
    r5["of_which_by_A13_A14_mm"] = round(drawn_before * 1000)
    r5["head_strokes_estimate"] = math.ceil((loop_now - 0.100 - drawn_before) / STROKE) + 1
    r5["tail_outside_M07_head_at_the_end_mm"] = round((a_m08h - 0.3528 - 0.3508 - 0.100) * 1000)
    R["M5_hand_over_hand_at_M07_head"] = r5

    # ---------------- loop vs robot ---------------------------------------------------------------------
    loop_pts = pts[(arc > a_m07t) & (arc < a_m08t)]
    head_work = [h7h["entry"] + out_h * 0.016 + np.array([0, 0, z]) for z in (0.0, 0.06)]
    R["loop"] = {"length_now_mm": round(loop_now * 1000, 1),
                 "nearest_loop_point_to_head_work_area_mm": round(float(min(np.linalg.norm(loop_pts - p, axis=1).min()
                                                                            for p in head_work)) * 1000, 1),
                 "loop_lowest_z_m": round(float(loop_pts[:, 2].min()), 3),
                 "loop_on_floor_pieces": int((loop_pts[:, 2] < 0.003).sum()),
                 "nearest_loop_point_to_clamp_A_jaws_mm": round(float(np.linalg.norm(loop_pts - jcA, axis=1).min()) * 1000, 1)}

    # ---------------- M6: clamp A holds M07; reposition for M06 ------------------------------------------
    r6 = {}
    rail0, cross0 = float(S.data.qpos[jadr(S, "tf7000_clampA_rail")]), float(S.data.qpos[jadr(S, "tf7000_clampA_cross")])
    r6["clamp_A_now_rail_cross"] = [round(rail0, 4), round(cross0, 4)]
    r6["holds_M07_where_it_is"] = {"jaw_centre_off_M07_axis_mm": R["M4_A14_push_out_of_M07_head"]["clamp_A_jaw_centre_off_M07_axis_mm"],
                                   "note": "the M07 string runs through clamp A's jaws for the whole sequence"}
    xt, yt = _clamp_spot("M06-head", 0.011)
    path = ([("lower", rail0, cross0, scene_fc.LIFT_DOWN * k / 4) for k in range(5)] +
            [("across", rail0, cross0 + (yt - cross0) * k / 4, scene_fc.LIFT_DOWN) for k in range(1, 5)] +
            [("along", rail0 + (xt - rail0) * k / 16, yt, scene_fc.LIFT_DOWN) for k in range(1, 17)] +
            [("raise", xt, yt, scene_fc.LIFT_DOWN * (1 - k / 4)) for k in range(1, 5)])
    racket = [gg for gg in range(P.model.ngeom) if P.model.geom(gg).name.startswith("racket_col_")]
    # predicted string after M07: M08 bed, side B, M07 on its axis, tail out of M07-head
    place_segments(P, segs_fixed + m07_pred + [(h7h["entry"], h7h["entry"] + out_h * 0.15 + [0, 0, -0.05])])
    caps = [int(c) for c in P.caps[:P.strings_on]]
    tmpl = P.template.copy()
    adr = {n: P.model.jnt_qposadr[P.model.joint(f"tf7000_clampA_{n}").id] for n in ("rail", "cross", "lift", "jaw0", "jaw1")}
    rows = []
    for ph, rr, cc, ll in path:
        P.template[adr["rail"]], P.template[adr["cross"]], P.template[adr["lift"]] = rr, cc, ll
        P.template[adr["jaw0"]] = P.template[adr["jaw1"]] = 0.0
        ca = p_clamp_geoms(P, "A")
        rows.append({"phase": ph, "rail": round(rr, 4), "cross": round(cc, 4), "lift_mm": round(ll * 1000, 1),
                     "racket_mm": pdist(P, q0, OPEN, ca, racket)[0], "clamp_B_mm": pdist(P, q0, OPEN, ca, p_clamp_geoms(P, "B"))[0],
                     "string_mm": pdist(P, q0, OPEN, ca, caps)[0], "robot_parked_mm": pdist(P, q0, OPEN, ca, robot_geoms(P))[0]})
    P.template[:] = tmpl
    r6["move_to_M06_head_11mm"] = {"target_rail_cross": [round(xt, 4), round(yt, 4)], "path": rows,
                                   "min_racket_mm": min(x["racket_mm"] for x in rows),
                                   "min_clamp_B_mm": min(x["clamp_B_mm"] for x in rows),
                                   "min_string_mm_lowered_or_moving": min(x["string_mm"] for x in rows[:-1]),
                                   "raised_at_target_string_mm": rows[-1]["string_mm"],
                                   "min_robot_parked_mm": min(x["robot_parked_mm"] for x in rows)}
    R["M6_clamp_A_hold_and_reposition"] = r6
    set_clamp(S, "A", jaws=j0)
    R["wall_s"] = round(time.time() - t_wall, 1)
    (HERE / "m07_feasibility.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float)[:60000])


if __name__ == "__main__":
    main()
