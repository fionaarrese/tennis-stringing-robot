r"""
test_throat.py - feasibility tests (a) and (b) in physics: the throat holes of mains 4 and 5, where the
frame's throat arm crosses the hole axis 12 mm (4T) / 24 mm (5T) outside the hole.

(a) insert  M05-throat (or M12):  the string end is held in front of the hole at an ANGLE (coming down from
    above the throat arm, `pitch`, and turned toward the open throat, `yaw`), pushed into the hole in
    short strokes (push - release - slide back - regrasp, as milestone 1) until 30 mm is inside the racket,
    released, and then regrasped inside and pulled 60 mm along the main (does the usual method go on?).
(b) pull out M04-throat (or M13): the string runs from M04-head across the racket; the robot pushes the
    end out of M04-throat from inside (fingers stop `stop` mm before the hole) until it sticks `c+4` mm out,
    then grasps it outside with the angled hand found by throat_angled_reach.py and pulls it out and up.

    .venv\Scripts\python.exe sixteen_mains\feasibility\test_throat.py insert M05 <pitch> <yaw> <stop_mm> <roll> <tilt>
    .venv\Scripts\python.exe sixteen_mains\feasibility\test_throat.py pullout M04 <c_mm> <up_deg> <roll> <tilt> [push_stop_mm]
"""
import math
import sys

import numpy as np

import rig
from rig import Rig, scene_fc
from main_string_run import APPROACH_SPEED, CLOSED_PLAN, OPEN, PUSH_SPEED, SLIDE_BACK, WALL_CLEAR
from ms_core import Failure, pinch_rot
from throat_angled_reach import string_rot, tilted

INSIDE_TARGET = 0.030
NARROW = scene_fc.STRING_R + 0.0002   # finger opening (each side) for releases next to the frame: 0.2 mm from the string


def aim(R, line_pt, axis, label, tol=0.0003, tries=3):
    """Move the hand so that the string end lies on the line through line_pt along axis (as step B9:
    the gripped string pivots a little in the fingers, so the hand corrects for where the end really is)."""
    S = R.S
    offs = []
    for _ in range(tries):
        off = S.tip() - line_pt
        off -= axis * (off @ axis)
        offs.append(round(float(np.linalg.norm(off)) * 1000, 2))
        if np.linalg.norm(off) < tol:
            break
        R.line(S.pad() - off, CLOSED_PLAN, f"{label}: aim the end at the hole", APPROACH_SPEED / 2)
        S.wait(0.3, f"{label}: hold")
    return offs


def stroke_push(R, axis, pad_limit, progress, target, label, max_strokes=14, aim_at=None):
    """Push strokes along `axis` until progress() >= target (the fingers end at pad_limit). aim_at: a point
    on the hole axis; before each push that starts with the end still outside, the end is aimed at it."""
    S = R.S
    strokes = R.partial.setdefault("strokes", [])
    for k in range(max_strokes):
        if aim_at is not None and progress() < 0:
            R.partial.setdefault("aim_offsets_mm", []).append(aim(R, aim_at, axis, label))
        arc0, tip0, pad0, pen0 = R.grip_point_arc(), S.tip(), S.pad(), S.max_pen["value"]
        S.mark(f"{label}: push {k + 1}")
        R.line(pad_limit, CLOSED_PLAN, f"{label}: push {k + 1}", PUSH_SPEED)
        st = {"pad_moved_mm": round(float((S.pad() - pad0) @ axis) * 1000, 2),
              "tip_moved_mm": round(float((S.tip() - tip0) @ axis) * 1000, 2),
              "slip_in_grip_mm": round(abs(R.grip_point_arc() - arc0) * 1000, 3),
              "progress_mm": round(progress() * 1000, 1), "max_bend_deg": S.max_bend_deg(),
              "overlap_mm": round(-S.max_pen["value"] * 1000, 3)}
        strokes.append(st)
        if S.max_pen["value"] < min(pen0, -0.000625):
            raise Failure(f"{label}: push {k + 1}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
        if progress() >= target - 0.001:
            return strokes
        tip_before = S.tip()
        if R.use_clamp and not S.clamp_closed:
            S.clamp(True, "clamp closes")
        S.fingers(NARROW, f"{label}: release (fingers open a little)", 0.4)
        R.line(S.pad() - axis * SLIDE_BACK, NARROW, f"{label}: slide back along the string (open)", APPROACH_SPEED)
        g = R.grasp(f"{label}: regrasp")
        st["string_moved_while_not_held_mm"] = round(float((S.tip() - tip_before) @ axis) * 1000, 2)
        st["regrasp_force_N"] = g["finger_force_N"]
    raise Failure(f"{label}: target not reached after {max_strokes} pushes")


# ---------------------------------------------------------------------------------------------------
def test_insert(main, pitch, yaw, stop, roll, tilt):
    hole, other = f"{main}-throat", f"{main}-head"
    h = scene_fc.hole_world(hole)
    f = h["dir"]
    cs = -np.sign(h["entry"][0])
    d = tilted(f, pitch, yaw, cs)                       # the string's direction into the hole
    lead = stop + 0.015                                 # fingers start 15 mm (one stroke) farther out
    tip0 = h["entry"] - d * 0.004
    grip = h["entry"] - d * lead
    # behind the hand the string goes on along -d for 60 mm, then away from the racket at that height
    # (in a test setup the string must not start inside the handle: it rises 120 mm, then runs away)
    # As in the real sequence, the string comes from the previous main (M06 for M05, M11 for M12): it runs
    # through that main from its head hole, out of its throat hole, and in a loop up to the hand.
    prev = f"M{int(main[1:]) + (1 if int(main[1:]) < 9 else -1):02d}"
    ph, pt = scene_fc.hole_world(f"{prev}-head"), scene_fc.hole_world(f"{prev}-throat")
    back = h["entry"] - d * (lead + 0.020)
    P0 = pt["entry"] - pt["dir"] * 0.012
    z = np.array([0, 0, 1.0])
    P1, P2 = P0 - pt["dir"] * 0.030 + z * 0.045, back - d * 0.030 + z * 0.030
    loop = [(1 - t) ** 3 * P0 + 3 * (1 - t) ** 2 * t * P1 + 3 * (1 - t) * t ** 2 * P2 + t ** 3 * back
            for t in np.linspace(0, 1, 60)]
    path = [ph["entry"] - ph["dir"] * 0.10, ph["entry"], ph["exit"], pt["exit"], pt["entry"]] + loop + [grip, tip0]
    if pitch >= 15:
        # steep approach: the hand is high above the frame; the string behind it simply runs on along -d for
        # 60 mm and then away from the racket at that height (first set-up; it starts cleanly)
        b2 = h["entry"] - d * (lead + 0.06)
        path = [b2 - np.array([f[0], f[1], 0.0]) * 0.25, b2, grip, tip0]
    L = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    R = Rig(round(L - 0.003, 3), f"throat_insert_{main}_p{pitch}_y{yaw}_s{stop * 1000:.0f}")
    S = R.S
    R.lower_clamps()
    R.place_string(path)
    R.use(hole, other)
    rot = string_rot(d, roll, tilt)
    R.notes["setup"] = {"pitch_deg": pitch, "yaw_toward_centre_deg": yaw, "fingers_stop_mm": stop * 1000,
                        "hand_roll_deg": roll, "pad_tilt_deg": tilt}

    def progress():
        return float((S.tip() - h["entry"]) @ f)

    def t1():
        r = R.hold_start(grip, rot)
        S.wait(0.5, "hold")
        r["tip_in_front_of_hole_mm"] = round(-progress() * 1000, 1)
        off = S.tip() - h["entry"]
        r["tip_off_hole_axis_mm"] = round(float(np.linalg.norm(off - f * (off @ f))) * 1000, 2)
        return r

    def t2():
        strokes = stroke_push(R, d, h["entry"] - d * stop, progress, h["length"] + INSIDE_TARGET, f"insert into {hole}",
                              aim_at=h["entry"])
        return {"strokes": strokes, "aim_offsets_mm": R.partial.get("aim_offsets_mm"), "tip_inside_racket_mm": round((progress() - h["length"]) * 1000, 1),
                "string_in_hole_max_offset_mm": R.through(hole)}

    def t3():
        R.release("release")
        R.lift_away(0.06)
        p0 = progress()
        S.wait(2.0, "string left alone")
        tip = S.tip()
        u = R.h[other]["exit"] - h["exit"]
        u /= np.linalg.norm(u)
        return {"tip_moved_back_while_released_mm": round((p0 - progress()) * 1000, 2),
                "tip_inside_racket_mm": round((progress() - h["length"]) * 1000, 1),
                "tip_height_vs_string_plane_mm": round(float(tip[2] - scene_fc.ZR) * 1000, 1),
                "tip_direction_vs_main_deg": round(math.degrees(math.acos(np.clip(S.tip_dir() @ u, -1, 1))), 1),
                "string_in_hole_max_offset_mm": R.through(hole)}

    def t4():
        u = R.h[other]["exit"] - h["exit"]
        u /= np.linalg.norm(u)
        R.rot = pinch_rot(u)
        r = R.grasp_string_near(h["exit"] + u * 0.0225, "regrasp inside")
        a0, tp = R.grip_point_arc(), S.tip()
        R.line(S.pad() + u * 0.060, CLOSED_PLAN, "pull along the main", 0.02)
        r["pulled_tip_mm"] = round(float((S.tip() - tp) @ u) * 1000, 1)
        r["slip_mm"] = round(abs(R.grip_point_arc() - a0) * 1000, 3)
        r["string_in_hole_max_offset_mm"] = R.through(hole)
        return r

    return R.report(f"insert at {hole}, angled", [("hold the end in front of the hole (angled)", t1),
                                                 ("push it into the hole (short strokes)", t2),
                                                 ("release, does it stay?", t3),
                                                 ("regrasp inside and pull 60 mm along the main", t4)])


# ---------------------------------------------------------------------------------------------------
def test_pull_out(main, c, up, roll, tilt, push_stop=0.006):
    hole, first = f"{main}-throat", f"{main}-head"
    h, hf = scene_fc.hole_world(hole), scene_fc.hole_world(first)
    u = h["exit"] - hf["exit"]
    u /= np.linalg.norm(u)                              # the string line inside the racket (head -> throat)
    so = -h["dir"]                                      # out of the throat hole along its axis
    tip0 = h["exit"] - u * 0.012
    grip = tip0 - u * 0.030
    path = [hf["entry"] - hf["dir"] * 0.20, hf["entry"], hf["exit"], grip, tip0]
    L = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    R = Rig(round(L - 0.003, 3), f"throat_pullout_{main}_c{c * 1000:.0f}_up{up}")
    S = R.S
    R.lower_clamps()
    R.place_string(path)
    R.use(first, hole)
    R.notes["setup"] = {"grasp_mm_outside": c * 1000, "pull_up_deg": up, "hand_roll_deg": roll, "pad_tilt_deg": tilt,
                        "push_fingers_stop_mm_before_hole": push_stop * 1000}

    def out_of_hole():
        return float((S.tip() - h["entry"]) @ so)

    def t1():
        r = R.hold_start(grip, pinch_rot(u))
        # as the four-main run (push_until_on_axis): the gripped string is first put on the hole's axis and
        # pushed along it (the outer holes are drilled at an angle to the main: 6 deg at M04-throat)
        R.rot = pinch_rot(so)
        on_axis = h["exit"] - so * float((h["exit"] - S.pad()) @ so)
        R.line(on_axis, CLOSED_PLAN, "string onto the hole axis", APPROACH_SPEED / 2)
        strokes = stroke_push(R, so, h["exit"] - so * push_stop, out_of_hole, c + 0.004, f"push out of {hole}",
                              aim_at=None)
        r.update({"strokes": strokes, "tip_out_of_hole_mm": round(out_of_hole() * 1000, 1),
                  "string_in_hole_max_offset_mm": R.through(hole)})
        return r

    def t2():
        R.release("release")
        R.lift_away(0.06)
        S.wait(1.0, "string left alone")
        tip = S.tip()
        r = {"tip_out_of_hole_mm": round(out_of_hole() * 1000, 1),
             "tip_position_rel_hole_mm": np.round((tip - h["entry"]) * 1000, 1).tolist()}
        if c > 0.012:
            # 'far' variant: the end was pushed past the throat arm and went where the arm guided it. Grasp
            # it where it really lies, 8 mm behind the tip, with any hand pose the planner can reach.
            s_g = 0.008
            p = S.point_at_distance_from_tip(s_g)
            dloc = S.point_at_distance_from_tip(s_g - 0.003) - S.point_at_distance_from_tip(s_g + 0.003)
            tried = []
            for rl, tl in [(rr, tt) for rr in (0, 30, -30, 60, -60, 90, -90) for tt in (0, 30, -30)]:
                R.rot = string_rot(dloc, rl, tl)
                try:
                    r.update(R.grasp_string_near(p, f"grasp the end where it lies (roll {rl}, tilt {tl})"))
                    r["hand_pose"] = {"roll": rl, "tilt": tl}
                    break
                except Failure as e:
                    tried.append(str(e)[:80])
                    if S.finger_opening() < OPEN - 1e-4:
                        R.release("open")
            else:
                raise Failure(f"no hand pose reaches the end where it lies ({len(tried)} tried; first: {tried[0]})")
        else:
            R.rot = string_rot(so, roll, tilt)
            r.update(R.grasp_string_near(h["entry"] + so * c, f"grasp the end {c * 1000:.0f} mm outside {hole}"))
        r["grip_point_from_tip_mm"] = round(R.grip_point_arc() * 1000, 1)
        return r

    def t3():
        a = math.radians(up)
        dpull = so * math.cos(a) + np.array([0, 0, math.sin(a)])
        a0, m0 = R.grip_point_arc(), R.material_at(first)
        R.line(S.pad() + dpull * 0.066, CLOSED_PLAN, f"pull out of {hole} ({up} deg up)", 0.02)
        return {"string_drawn_through_mm": round(abs(R.material_at(first) - m0) * 1000, 1),
                "slip_mm": round(abs(R.grip_point_arc() - a0) * 1000, 3),
                "tip_out_of_hole_mm": round(out_of_hole() * 1000, 1),
                "string_in_hole_max_offset_mm": R.through(hole), "max_bend_deg": S.max_bend_deg()}

    return R.report(f"pull out at {hole}", [("push the end out of the hole from inside", t1),
                                           ("grasp it outside (angled hand)", t2), ("pull it out and up", t3)])


if __name__ == "__main__":
    kind, main = sys.argv[1], sys.argv[2]
    a = [float(x) for x in sys.argv[3:]]
    if kind == "insert":
        test_insert(main, a[0], a[1], a[2] / 1000, a[3], a[4])
    else:
        test_pull_out(main, a[0] / 1000, a[1], a[2], a[3], *(x / 1000 for x in a[4:5]))
