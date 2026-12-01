r"""
nhf_feasibility.py - PLANNER ONLY (mj_step disabled; reads checkpoints/m07/after_M5a.pkl; writes only
nhf_feasibility.json next to this file). Next-hole-first for M07 -> M06 (2026-11-22).

Sequence checked (validated primitives in brackets):
  N1 grasp the 215 mm tail near its tip (A1/A8 regrip: 20-47 mm behind the tip)             [six_run s8 / carry_to]
  N2 carry the tip around to M06-head, hand turned 180 deg, end aimed at the hole            [A9 carry_to]
  N3 short pushes into M06-head, slide back 15 mm with the fingers at the normal opening,
     regrasp (clamp A stays CLOSED on M07 the whole time, so the string is always held)      [A10 s10]
     until the end is past clamp A's future jaws on M06 (>= the depth that clears clamp B)
  N4 clamp A opens on M07, lowers, moves to M06 at depth D, rises, closes (the Panda holds)   [K1C clamp move]
  N5 the Panda releases at the push end (narrow opening), lifts                               [A11 / M4 release]
  N6 hand over hand at M07-head on the new loop M07-head -> M06-head (clamp A keeps the tip)  [step L / M5 strokes]
  N7 M06: grasp beyond clamp A (clamp closed), clamp opens, pull across M06 to M06-throat     [A12 / A13 = M1 / M3]
  N8 push the end out of M06-throat (regrasps behind the end; clamp A closes at each release) [A14 = M4]
Not simulated: the shape of the new loop after the Panda lets go (modelled as straight legs for a range of
slopes), friction, settling.

    .venv\Scripts\python.exe six_mains\diagnostics\next_hole_first\nhf_feasibility.py
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
import m07_feasibility as F  # noqa: E402  (disables mj_step)
from m07_feasibility import (TT, THT, CLOSED_PLAN, OPEN, goto_q, place_segments, place_strings, poly_segs, clear,
                             pdist, p_clamp_geoms, robot_geoms, unit, WALL_CLEAR, _clamp_spot, scene_fc, JAW)  # noqa: E402
import step_L_test as SL  # noqa: E402
import tip_holder_test as THT0  # noqa: E402

CK = SL.CKPT / "m07" / "after_M5a.pkl"
BEYOND = 0.0055
SLIDE = 0.015
PAST_JAWS = 0.012                 # end this far beyond clamp A's jaws on M06 (after_LC had 13.7 mm on M07)
STROKE = 0.135
LIFT = 0.050
RACKET = None


def load(run, path):
    S = run.S
    extra = S.load(path)
    run.notes, run.flags = extra["notes"], extra["flags"]
    run.clamp_of = extra.get("clamp_of", {"A": "A", "B": "B"})
    run.side = None
    run.set_side(extra["side"])
    run.use(*extra["use"])


def adr(P):
    return {n: P.model.jnt_qposadr[P.model.joint(f"tf7000_clampA_{n}").id] for n in ("rail", "cross", "lift", "jaw0", "jaw1")}


def set_A(P, rail, cross, lift, jaw):
    a = adr(P)
    P.template[a["rail"]], P.template[a["cross"]], P.template[a["lift"]] = rail, cross, lift
    P.template[a["jaw0"]] = P.template[a["jaw1"]] = jaw


def leg(entry, out, straight, drop_deg, side_deg=0.0, length=0.25):
    """Predicted string leg: straight out of the hole for `straight`, then a line dropping drop_deg below horizontal
    (turned side_deg toward -x)."""
    p1 = entry + out * straight
    c = math.radians(side_deg)
    hz = unit(out * math.cos(c) + np.array([-1.0, 0, 0]) * math.sin(c))
    d = hz * math.cos(math.radians(drop_deg)) + np.array([0, 0, -math.sin(math.radians(drop_deg))])
    p2 = p1 + d * length
    return [(entry, p1)] + [(p1 + d * length * k / 6, p1 + d * length * (k + 1) / 6) for k in range(6)]


def seg_dist(p, segs):
    best = 9.0
    for a, b in segs:
        a, b = np.asarray(a), np.asarray(b)
        v = b - a
        t = float(np.clip((p - a) @ v / max(v @ v, 1e-12), 0, 1))
        best = min(best, float(np.linalg.norm(a + v * t - p)))
    return best


def try_(fn):
    try:
        return fn()
    except (THT.Failure, F.mujoco.FatalError) as e:
        return {"ok": False, "why": str(e)[:170]}


def main():
    t0 = time.time()
    run = F.setup()
    load(run, CK)
    S, P = run.S, run.P
    S.active = "A"
    P.sync(S)
    q0 = S.q_cmd.copy()
    tmpl0 = P.template.copy()
    names = ("M05-throat", "M06-head", "M06-throat", "M07-head", "M07-throat", "M08-head", "M08-throat")
    H = {n: scene_fc.hole_world(n) for n in names}
    h6, h6t, h7h, h7t = H["M06-head"], H["M06-throat"], H["M07-head"], H["M07-throat"]
    f6 = h6["dir"]                        # +y: into M06-head, along M06 toward the throat
    out7 = -h7h["dir"]                    # -y: out of M07-head
    out6 = -h6["dir"]
    pts, arc = F.arcs(S)
    a7h, a7t, a8t, a8h = (S.arc_from_A(H[n]["entry"])[0] for n in ("M07-head", "M07-throat", "M08-throat", "M08-head"))
    side_B_sel = arc > a8h + 0.002
    m08_bed = (arc > a8t + 0.013) & (arc < a8h - 0.013)
    m07_bed = (arc > a7h + 0.013) & (arc < a7t - 0.013)
    segs_B, segs_m08, segs_m07 = poly_segs(pts, side_B_sel), poly_segs(pts, m08_bed), poly_segs(pts, m07_bed)
    loop_sel = (arc > a7t + 0.013) & (arc < a8t - 0.013)
    segs_loop = poly_segs(pts, loop_sel)
    fixed = segs_m08 + segs_B + segs_m07 + segs_loop
    racket = [g for g in range(P.model.ngeom) if P.model.geom(g).name.startswith("racket_col_")]
    a = adr(P)
    railA0, crossA0, jawA0 = (float(S.data.qpos[S.model.jnt_qposadr[S.model.joint(f"tf7000_clampA_{n}").id]])
                              for n in ("rail", "cross", "jaw0"))
    R = {"start": str(CK.relative_to(SL.CKPT.parent)), "t": round(S.data.time, 3), "planner_only": True,
         "tail_out_of_M07_head_mm": round(a7h * 1000, 1), "throat_loop_mm": round((a8t - a7t) * 1000, 1),
         "clamp_A_now": {"rail": round(railA0, 4), "cross": round(crossA0, 4), "jaw": round(jawA0, 5)}}

    # ---- clamp A on M06: depth sweep (raised, jaws closed / open) ------------------------------------------
    rows = []
    m07_caps = place_segments(P, segs_m07)
    caps07 = [int(c) for c in P.caps[:m07_caps]]
    for depth in (0.060, 0.0625, 0.065, 0.0675, 0.070, 0.075, 0.080, 0.090):
        xt, yt = _clamp_spot("M06-head", depth)
        row = {"depth_mm": round(depth * 1000, 1)}
        for jaw, k in ((jawA0, "closed"), (0.0, "open")):
            set_A(P, xt, yt, 0.0, jaw)
            ca = p_clamp_geoms(P, "A")
            row[f"{k}_to_clamp_B_mm"] = pdist(P, q0, OPEN, ca, p_clamp_geoms(P, "B"))[0]
            row[f"{k}_to_M07_string_mm"] = pdist(P, q0, OPEN, ca, caps07)[0]
            row[f"{k}_to_racket_mm"] = pdist(P, q0, OPEN, ca, racket)[0]
        rows.append(row)
    P.template[:] = tmpl0
    R["clamp_A_depth_on_M06"] = rows
    ok_d = [r["depth_mm"] for r in rows if min(r["closed_to_clamp_B_mm"], r["open_to_clamp_B_mm"]) >= 3.0
            and r["open_to_M07_string_mm"] >= 1.0]
    D = (min(ok_d) if ok_d else 70.0) / 1000
    xD, yD = _clamp_spot("M06-head", D)
    jcD = np.array([xD, yD, h6["entry"][2]])           # jaw centre (racket xy ~ world xy here; checked below)
    R["chosen_depth_mm"] = round(D * 1000, 1)
    tip_need = float((jcD - h6["exit"]) @ f6) + JAW[1] + PAST_JAWS
    R["end_needed_past_M06_head_inner_end_mm"] = round(tip_need * 1000, 1)
    R["string_into_M06_needed_from_entry_mm"] = round((tip_need + float(np.linalg.norm(h6["exit"] - h6["entry"]))) * 1000, 1)

    # ---- N1: grasp the tail near its tip ------------------------------------------------------------------
    n1 = []
    q_g, lead_g = None, None
    rot_t = TT.TILTED_ROT(out7, 0.0)[0]
    for lead in (0.047, 0.035, 0.025):
        i = int(np.argmin(abs(arc - lead)))
        g = pts[i]
        row = {"behind_tip_mm": round(lead * 1000), "point_mm": (g * 1000).round(1).tolist(),
               "nearest_other_string_mm": round(float(np.linalg.norm(pts[np.abs(arc - lead) > THT0.OWN_ARC] - g, axis=1).min()) * 1000, 1)}
        try:
            place_strings(run, lambda s: s < lead + 0.03)
            qs = goto_q(P, q0, g + [0, 0, 0.06], rot_t, OPEN, "N1 above")
            place_strings(run, lambda s: s < lead + 0.03)
            qs += P.line(qs[-1], g, rot_t, OPEN, "N1 down")
            hit = P.collision(qs[-1], CLOSED_PLAN)
            row["result"] = "ok" if hit is None else f"close: {hit}"
            if hit is None and q_g is None:
                q_g, lead_g = qs[-1], lead
            row["clearance"] = clear(run, qs)
        except (THT.Failure, F.mujoco.FatalError) as e:
            row["result"] = str(e)[:170]
        n1.append(row)
    R["N1_grasp_near_tip"] = n1

    # ---- N2 + N3: carry around to M06-head, pushes ---------------------------------------------------------
    rot6 = TT.TILTED_ROT(f6, 0.0)[0]
    # the M07 leg during the pushes: straight out of M07-head (the tail is stiff: after_M5a it is level for 215 mm),
    # then dropping into the loop; several shapes
    shapes = [(0.06, 30), (0.04, 45), (0.10, 20), (0.03, 70)]
    n23 = {"lead_mm": None if lead_g is None else round(lead_g * 1000)}
    if q_g is not None:
        pre = h6["entry"] - f6 * (lead_g + 0.006)
        limit = h6["entry"] - f6 * WALL_CLEAR
        res = {}
        for st, dr in shapes:
            key = f"M07_leg_straight_{round(st * 1000)}mm_then_{dr}deg_down"
            obst = fixed + leg(h7h["entry"], out7, st, dr)

            def carry():
                place_segments(P, fixed)                       # the tail moves with the hand
                qq = goto_q(P, q_g, pre + [0, 0, 0.05], rot6, CLOSED_PLAN, "N2 carry around (hand turns 180 deg)")
                place_segments(P, obst)
                qq += P.line(qq[-1], pre, rot6, CLOSED_PLAN, "N2 lower the end in front of M06-head")
                qp = P.line(qq[-1], limit, rot6, CLOSED_PLAN, "N3 push 1")
                out = {"ok": True, "carry_clearance": clear(run, qq), "push_clearance": clear(run, qp)}
                # regrasp cycle at the wall: normal opening, slide back 15 mm, close, push again
                qs = P.line(qp[-1], limit - f6 * SLIDE, rot6, OPEN, "N3 slide back (normal opening)")
                hit = P.collision(qs[-1], CLOSED_PLAN)
                qs2 = P.line(qs[-1], limit, rot6, CLOSED_PLAN, "N3 push again")
                out["regrasp_cycle"] = "ok" if hit is None else f"close: {hit}"
                out["regrasp_clearance"] = clear(run, qs + qs2)
                out["open_release_at_wall"] = {f"{w * 1000:.1f}": P.collision(qp[-1], w) or "ok"
                                               for w in (0.0035, 0.0045, 0.0056, 0.010)}
                out["hand_to_M07_leg_mm"] = round(min(seg_dist(P.arm.fk(q)[0], leg(h7h["entry"], out7, st, dr))
                                                      for q in qp + qs) * 1000, 1)
                out["hand_to_side_B_mm"] = round(min(seg_dist(P.arm.fk(q)[0], segs_B) for q in qq[-3:] + qp + qs) * 1000, 1)
                res["_q_end"] = qp[-1]
                return out
            res[key] = try_(carry)
        q_push_end = res.pop("_q_end", None)
        n23["shapes"] = res
        n23["pushes_estimate"] = math.ceil((tip_need + 0.0138 + 0.006 - lead_g + WALL_CLEAR) / SLIDE) + 1
    else:
        q_push_end = None
    R["N2_N3_carry_and_push_into_M06_head"] = n23

    # ---- N4: clamp A moves M07 -> M06 (depth D) while the Panda holds at the push end ------------------------
    n4 = {}
    if q_push_end is not None:
        m06_str = [(h6["entry"] - f6 * 0.02, h6["exit"] + f6 * tip_need)]
        place_segments(P, fixed + m06_str + leg(h7h["entry"], out7, 0.06, 30))
        caps = [int(c) for c in P.caps[:P.strings_on]]
        L = scene_fc.LIFT_DOWN
        path = ([("open+lower", railA0, crossA0, L * k / 4, 0.0) for k in range(5)] +
                [("across", railA0, crossA0 + (yD - crossA0) * k / 6, L, 0.0) for k in range(1, 7)] +
                [("along", railA0 + (xD - railA0) * k / 24, yD, L, 0.0) for k in range(1, 25)] +
                [("raise", xD, yD, L * (1 - k / 4), 0.0) for k in range(1, 5)] + [("close", xD, yD, 0.0, jawA0)])
        rows = []
        for ph, rr, cc, ll, jw in path:
            set_A(P, rr, cc, ll, jw)
            ca = p_clamp_geoms(P, "A")
            rows.append({"phase": ph, "rail": round(rr, 4), "cross": round(cc, 4), "lift_mm": round(ll * 1000, 1),
                         "racket_mm": pdist(P, q_push_end, CLOSED_PLAN, ca, racket)[0],
                         "clamp_B_mm": pdist(P, q_push_end, CLOSED_PLAN, ca, p_clamp_geoms(P, "B"))[0],
                         "string_mm": pdist(P, q_push_end, CLOSED_PLAN, ca, caps)[0],
                         "robot_mm": pdist(P, q_push_end, CLOSED_PLAN, ca, robot_geoms(P))[0]})
        n4 = {"note": "rail/cross are clamp-A joint targets; the clamp passes LOWERED under the bed",
              "min_racket_mm": min(r["racket_mm"] for r in rows), "min_clamp_B_mm": min(r["clamp_B_mm"] for r in rows),
              "min_string_mm_while_lowered": min(r["string_mm"] for r in rows if r["lift_mm"] < -1),
              "string_mm_raised_closed": rows[-1]["string_mm"], "min_robot_mm": min(r["robot_mm"] for r in rows),
              "worst_rows": sorted(rows, key=lambda r: min(r["racket_mm"], r["clamp_B_mm"], r["robot_mm"]))[:4]}
        # jaw centre at the target (world), and where the string axis is
        set_A(P, xD, yD, 0.0, jawA0)
        S_q = S.data.qpos.copy()
        S.data.qpos[S.model.jnt_qposadr[S.model.joint("tf7000_clampA_rail").id]] = xD
        S.data.qpos[S.model.jnt_qposadr[S.model.joint("tf7000_clampA_cross").id]] = yD
        F.mujoco.mj_kinematics(S.model, S.data)
        jc = (S.data.xpos[S.jaw_body_ids["A"][0]] + S.data.xpos[S.jaw_body_ids["A"][1]]) / 2
        n4["jaw_centre_world_mm"] = (jc * 1000).round(1).tolist()
        n4["jaw_centre_off_M06_axis_mm"] = round(float(np.linalg.norm((jc - h6["entry"]) - f6 * ((jc - h6["entry"]) @ f6))) * 1000, 2)
        jcD = jc
        S.data.qpos[:] = S_q
        F.mujoco.mj_kinematics(S.model, S.data)
    R["N4_clamp_A_to_M06"] = n4

    # ---- N5: release at the push end, lift -----------------------------------------------------------------
    n5 = {}
    if q_push_end is not None:
        set_A(P, xD, yD, 0.0, jawA0)
        place_segments(P, fixed + [(h6["entry"] - f6 * 0.02, h6["exit"] + f6 * tip_need)] + leg(h7h["entry"], out7, 0.06, 30))
        for w in (0.0035, 0.0045, 0.0056):
            def rel(w=w):
                hit = P.collision(q_push_end, w)
                if hit:
                    return {"ok": False, "why": str(hit)}
                p = P.arm.fk(q_push_end)[0]
                ql = P.line(q_push_end, p + [0, 0, 0.03], rot6, w, "N5 lift")
                return {"ok": True, "clearance": clear(run, ql)}
            n5[f"{w * 1000:.1f}_mm"] = try_(rel)
    R["N5_release_at_M06_head"] = n5

    # ---- N6: hand over hand at M07-head on the loop M07-head -> M06-head --------------------------------------
    n6 = []
    legs7 = [(0.03, 10), (0.03, 30), (0.02, 50)]
    legs6 = [(0.02, 30, 0), (0.02, 50, 0), (0.02, 70, 0), (0.03, 30, 30)]
    set_A(P, xD, yD, 0.0, jawA0)
    q_up = None
    for s7, d7 in legs7:
        for s6, d6, sd6 in legs6:
            L7 = leg(h7h["entry"], out7, s7, d7)
            L6 = leg(h6["entry"], out6, s6, d6, sd6)
            row = {"M07_leg": f"{round(s7 * 1000)} mm straight, {d7} deg down",
                   "M06_leg": f"{round(s6 * 1000)} mm straight, {d6} deg down, {sd6} deg toward -x"}
            # grasp point: first point along the M07 leg >= 13 mm from the M06 leg and side B
            gp = None
            for s in np.arange(0.012, 0.100, 0.004):
                p = None
                acc = 0.0
                for a_, b_ in L7:
                    ln = float(np.linalg.norm(np.asarray(b_) - np.asarray(a_)))
                    if acc + ln >= s:
                        p = np.asarray(a_) + (np.asarray(b_) - np.asarray(a_)) * (s - acc) / ln
                        break
                    acc += ln
                dm = min(seg_dist(p, L6), seg_dist(p, segs_B))
                if dm >= THT0.FINGER_CLEAR:
                    gp = (p, s, dm)
                    break
            if gp is None:
                row["grasp"] = "no point within 100 mm of M07-head is 13 mm clear of the M06 leg and side B"
                n6.append(row)
                continue
            p, s, dm = gp
            row.update({"grasp_along_leg_mm": round(s * 1000), "clear_of_other_string_mm": round(dm * 1000, 1)})
            t = unit(p - h7h["entry"]) if s > 0.02 else out7
            hz = unit(np.array([t[0], t[1], 0.0]))
            slope = math.degrees(math.asin(float(np.clip(-t[2], -1, 1))))
            rot_g = TT.T2.tilted_rot(hz, float(np.clip(slope, -40, 40)))[0]
            try:
                place_segments(P, fixed + [x for x in L6] + [x for x in L7 if min(np.linalg.norm(np.asarray(x[0]) - p), np.linalg.norm(np.asarray(x[1]) - p)) > 0.02])
                qq = goto_q(P, q_push_end if q_push_end is not None else q0, p + [0, 0, 0.06], rot_g, OPEN, "N6 above")
                qq += P.line(qq[-1], p, rot_g, OPEN, "N6 down beside the M07 leg")
                hit = P.collision(qq[-1], CLOSED_PLAN)
                if hit:
                    raise THT.Failure(f"close: {hit}")
                row["approach"] = "ok"
            except (THT.Failure, F.mujoco.FatalError) as e:
                row["approach"] = str(e)[:170]
                n6.append(row)
                continue
            oks = []
            for hd in (0, -15, 15, -30, 30):
                for rise in (20, 10, 30):
                    c = math.radians(hd)
                    hz2 = unit(out7 * math.cos(c) + np.array([1.0, 0, 0]) * math.sin(c))
                    dirn = hz2 * math.cos(math.radians(rise)) + np.array([0, 0, math.sin(math.radians(rise))])
                    endp = p + dirn * STROKE
                    try:
                        place_segments(P, fixed + L6)
                        rp = SL.rot_along(dirn)
                        qa = P.line(qq[-1], p, rp, CLOSED_PLAN, "N6 turn along the line")
                        qs = P.line(qa[-1], endp, rp, CLOSED_PLAN, "N6 stroke")
                        w = next((w for w in (0.015, 0.012, 0.010, 0.0056) if P.collision(qs[-1], w) is None), None)
                        if w is None:
                            raise THT.Failure("no release opening")
                        place_segments(P, fixed + L6 + [(h7h["entry"], endp)])
                        P.line(qs[-1], endp + [0, 0, LIFT], rp, w, "N6 lift")
                        cross6 = min(seg_dist(endp - dirn * STROKE * k / 8, L6) for k in range(9))
                        oks.append({"heading": hd, "rise": rise, "release_mm": round(w * 1000, 1),
                                    "pull_line_min_to_M06_leg_mm": round(cross6 * 1000, 1)})
                    except (THT.Failure, F.mujoco.FatalError):
                        pass
            row["pull_lines_ok"] = len(oks)
            row["best_lines"] = sorted(oks, key=lambda o: -o["pull_line_min_to_M06_leg_mm"])[:3]
            if q_up is None and oks:
                q_up = qq[-1]
            n6.append(row)
    R["N6_strokes_at_M07_head_on_the_new_loop"] = n6

    # ---- N7: M06 - grasp beyond clamp A (closed), pull across to M06-throat ------------------------------------
    n7 = {}
    g7 = jcD + f6 * (JAW[1] + BEYOND)
    g7[2] = h6["entry"][2]
    m06_in = [(h6["entry"] - f6 * 0.02, g7 + f6 * (PAST_JAWS - BEYOND))]
    loop_head = leg(h7h["entry"], out7, 0.03, 40) + leg(h6["entry"], out6, 0.02, 50)
    set_A(P, xD, yD, 0.0, jawA0)
    rot7 = TT.TILTED_ROT(f6, 0.0)[0]

    def a12():
        place_segments(P, fixed + loop_head + [s_ for s_ in m06_in if np.linalg.norm(np.asarray(s_[1]) - g7) > 0.03])
        qq = goto_q(P, q0, g7 + [0, 0, 0.06], rot7, OPEN, "N7 above M06 beyond clamp A")
        qq += P.line(qq[-1], g7, rot7, OPEN, "N7 down")
        hit = P.collision(qq[-1], CLOSED_PLAN)
        out = {"ok": hit is None, "close": hit or "ok", "clearance": clear(run, qq),
               "closed_hand_to_clamp_A_mm": pdist(P, qq[-1], CLOSED_PLAN, robot_geoms(P), p_clamp_geoms(P, "A"))[0],
               "closed_hand_to_clamp_B_mm": pdist(P, qq[-1], CLOSED_PLAN, robot_geoms(P), p_clamp_geoms(P, "B"))[0],
               "open_hand_to_M07_bed_string_mm": round(min(seg_dist(P.arm.fk(q)[0], segs_m07) for q in qq[-4:]) * 1000, 1),
               "pad_beyond_jaws_mm": BEYOND * 1000}
        set_A(P, xD, yD, 0.0, 0.0)
        end = h6t["exit"] - f6 * WALL_CLEAR
        end = np.array([g7[0], end[1], g7[2]])
        place_segments(P, fixed + loop_head)
        qs = P.line(qq[-1], end, rot7, CLOSED_PLAN, "N7 pull across M06")
        out["pull_across"] = {"ok": True, "hand_travel_mm": round(float(np.linalg.norm(end - g7)) * 1000, 1),
                              "clearance": clear(run, qs),
                              "closed_hand_to_M07_string_mm_min": round(min(seg_dist(P.arm.fk(q)[0], segs_m07) for q in qs[::3]) * 1000, 1)}
        out["_q"] = qs[-1]
        return out
    n7 = try_(a12)
    q_a13 = n7.pop("_q", None) if isinstance(n7, dict) else None
    R["N7_M06_grasp_beyond_clamp_A_and_pull_across"] = n7

    # ---- N8: push out of M06-throat -------------------------------------------------------------------
    n8 = []
    if q_a13 is not None:
        set_A(P, xD, yD, 0.0, jawA0)
        end3 = h6t["exit"] - f6 * WALL_CLEAR
        end3 = np.array([g7[0], end3[1], g7[2]])
        for back in (0.010, 0.020, 0.034):
            p = end3 - f6 * back
            def push(p=p, back=back):
                place_segments(P, fixed + loop_head)
                qq = goto_q(P, q_a13, p + [0, 0, 0.03], rot7, OPEN, "N8 above regrasp")
                qq += P.line(qq[-1], p, rot7, OPEN, "N8 down")
                qq += P.line(qq[-1], end3, rot7, CLOSED_PLAN, "N8 push toward M06-throat")
                return {"ok": True, "regrasp_behind_mm": round(back * 1000),
                        "release_at_push_end": {f"{w * 1000:.1f}": P.collision(qq[-1], w) or "ok" for w in (0.003, 0.0056, 0.010, 0.015)},
                        "clearance": clear(run, qq)}
            n8.append(try_(push))
    R["N8_push_out_of_M06_throat"] = n8

    # ---- string budget -------------------------------------------------------------------------------------
    side_A = a8h
    bed = lambda n: float(np.linalg.norm(H[f"{n}-head"]["entry"] - H[f"{n}-throat"]["entry"]))
    R["string_budget_mm"] = {
        "side_A_from_M08_head_entry": round(side_A * 1000, 1),
        "M08_entry_to_entry": round(bed("M08") * 1000, 1), "M07_entry_to_entry": round(bed("M07") * 1000, 1),
        "M06_entry_to_entry": round(bed("M06") * 1000, 1),
        "left_beyond_M06_throat_if_loops_snug_25mm_each": round((side_A - bed("M08") - bed("M07") - bed("M06") - 0.050) * 1000, 1),
        "left_beyond_M06_throat_if_loops_100mm_each": round((side_A - bed("M08") - bed("M07") - bed("M06") - 0.200) * 1000, 1)}
    P.template[:] = tmpl0
    R["wall_s"] = round(time.time() - t0, 1)
    (HERE / "nhf_feasibility.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float)[:50000])


if __name__ == "__main__":
    main()
