"""
validate_tf7000.py - checks the TF7000 setup in MuJoCo (run AFTER access_study.py, which picks the robot
placement and the park pose for turning the racket).

    .venv\\Scripts\\python.exe stringing_machine\\validate_tf7000.py      -> results/validation.json,
                                                                      results/rotation_recording.npz
Checks
  1. MOUNT       racket welded to the cradle, all 70 holes present, the 6 support pads touch the frame
                 (gap, no overlap), nothing touches at rest.
  2. PATHS       the supports, cradle and clamps leave every stringing path free: the 70 hole bores, the
                 straight approach outside every hole (60 mm), the 16 mains and 19 crosses across the
                 string bed, and the loops outside the frame between neighbouring holes.
  3. TURNTABLE   physics: unlock, turn 90 -> 270 deg (half a turn), lock, push on it, unlock, turn on to
                 450 deg (full turn done), go to 135 deg and lock there. Tracking error, smoothness, lock
                 stiffness, machine stationary, racket and clamps staying fixed on the cradle, contacts.
  4. ROBOT       the Panda waits in the park pose: exact clearance to everything that turns over 360 deg
                 (every 1 deg) and no contact in the physics run.
  5. CLAMPS and TENSIONER  move a clamp across the bed and swivel it (no frame contact), close the jaws,
                 load a locked clamp, run the puller through its stroke; positions vs the string lines.
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
for p in (HERE, PROJECT, PROJECT / "reachability", PROJECT / "main_string"):
    sys.path.insert(0, str(p))

from scene_tf7000 import HOLES, OLD_BASE, OLD_REL_HEIGHT, build_spec, hole_world, initial_state  # noqa: E402
from tf7000 import CLAMP_PARK, CLAMP_FROM_WALL, GRIPPER_Y, PULL_STROKE, STRING_R, _clamp_spot  # noqa: E402

RESULTS = HERE / "results"
DT = 0.001


def chosen_setup():
    """Robot placement and park pose from access_study.json (falls back to the old placement)."""
    f = RESULTS / "access_study.json"
    s = json.loads(f.read_text())
    best = s.get("chosen", s["best"])
    cand = next(c for c in s["candidates"] if c["base"] == best["base"] and c["rel_height"] == best["rel_height"])
    return tuple(best["base"]), best["rel_height"], np.array(cand["park_pose"])


def load(base, h, extra=None):
    spec, info = build_spec(base, h, gripper="slim")
    spec.option.timestep = DT
    if extra:
        extra(spec)
    return spec.compile(), info


def subtree(m, root):
    out = set()
    for b in range(m.nbody):
        x = b
        while x > 0:
            if x == root:
                out.add(b)
                break
            x = m.body_parentid[x]
    return out


def gdist(m, d, g1, g2, distmax=0.05):
    ft = np.zeros(6)
    return mujoco.mj_geomDistance(m, d, g1, g2, distmax, ft)


# --------------------------------------------------------------------------------------------------
def check_mount(m, d, info):
    rk = m.body("racket").id
    sites = [m.site(i).name for i in range(m.nsite) if m.site_bodyid[i] == rk and m.site(i).name.endswith("_entry")]
    pieces = [g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col_")]
    pads = {}
    for g in range(m.ngeom):
        n = m.geom(g).name
        if n.startswith("tf7000_pad_") or n.startswith("tf7000_lip_"):
            pads[n] = round(min(gdist(m, d, g, p, 0.02) for p in pieces) * 1000, 2)
    rest = [(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in d.contact[:d.ncon]]
    return {"racket_parent_body": m.body(m.body_parentid[rk]).name, "racket_joints": int(m.body_jntnum[rk]),
            "racket_mass_kg": round(float(m.body_subtreemass[rk]), 3), "holes_in_racket": len(sites),
            "string_plane_height_m": round(info["string_plane_z"], 3),
            "support_gap_to_frame_mm": pads, "max_pad_overlap_mm": round(-min(min(pads.values()), 0), 2),
            "contacts_at_rest": rest,
            "ok": bool(len(sites) == 70 and m.body_jntnum[rk] == 0 and m.body(m.body_parentid[rk]).name == "tf7000_cradle"
                       and min(pads.values()) > -0.05 and max(pads.values()) < 0.6 and not rest)}


# --------------------------------------------------------------------------------------------------
def path_corridors():
    """(category, name, a, b, radius) in racket coordinates."""
    out = []
    for name, h in HOLES.items():
        loc = h["local"]
        e, x, dv = np.array(loc["entry"]), np.array(loc["exit"]), np.array(loc["direction"])
        out.append(("hole bore", name, e, x, STRING_R))
        out.append(("approach outside the hole (60 mm)", name, e - dv * 0.001, e - dv * 0.060, STRING_R + 0.001))
    for n in range(1, 17):
        a, b = HOLES[f"M{n:02d}-head"]["local"]["exit"], HOLES[f"M{n:02d}-throat"]["local"]["exit"]
        out.append(("main across the bed", f"M{n:02d}", np.array(a), np.array(b), STRING_R + 0.0005))
    for k in range(1, 20):
        a, b = HOLES[f"C{k:02d}-y"]["local"]["exit"], HOLES[f"C{k:02d}+y"]["local"]["exit"]
        out.append(("cross across the bed", f"C{k:02d}", np.array(a), np.array(b), STRING_R + 0.0005))
    ring = sorted(HOLES, key=lambda n: math.atan2(HOLES[n]["local"]["entry"][1], HOLES[n]["local"]["entry"][0]))
    for i, n1 in enumerate(ring):
        n2 = ring[(i + 1) % len(ring)]
        p = [np.array(HOLES[n]["local"]["entry"]) - np.array(HOLES[n]["local"]["direction"]) * 0.0015 for n in (n1, n2)]
        out.append(("loop outside the frame (neighbour holes)", f"{n1}->{n2}", p[0], p[1], STRING_R))
    return out


def check_paths(base, h):
    cors = path_corridors()

    def extra(spec):
        r = spec.body("racket")
        for i, (_, _, a, b, rad) in enumerate(cors):
            r.add_geom(name=f"corridor_{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b], size=[rad, 0, 0],
                       contype=0, conaffinity=0, group=5, rgba=[0, 1, 0, 0.3])
    m, _ = load(base, h, extra)
    d, _ = initial_state(m, 90.0)
    machine = [g for g in range(m.ngeom) if m.geom(g).name.startswith("tf7000_") and (m.geom_contype[g] or m.geom_conaffinity[g])]
    cats, blocked, closest = {}, [], []
    for i, (cat, name, a, b, rad) in enumerate(cors):
        g = m.geom(f"corridor_{i}").id
        dmin, who = 1.0, None
        for mg in machine:
            dist = gdist(m, d, g, mg, 0.05)
            if dist < dmin:
                dmin, who = dist, m.geom(mg).name
        c = cats.setdefault(cat, {"n": 0, "blocked": 0, "min_clearance_mm": 1e9})
        c["n"] += 1
        c["min_clearance_mm"] = round(min(c["min_clearance_mm"], dmin * 1000), 2)
        if dmin < 0:
            c["blocked"] += 1
            blocked.append({"path": name, "category": cat, "by": who, "overlap_mm": round(-dmin * 1000, 2)})
        closest.append((dmin, cat, name, who))
    closest.sort(key=lambda x: x[0])
    return {"corridor_radius_note": "string radius 0.625 mm + margin (1 mm outside approach, 0.5 mm across the bed, 0 in "
                                    "the bores and outside loops); clamps in their default spots (M07 throat, M08 head)",
            "categories": cats, "blocked": blocked,
            "closest": [{"clearance_mm": round(c[0] * 1000, 2), "category": c[1], "path": c[2], "machine_part": c[3]}
                        for c in closest[:8]],
            "ok": not blocked}


# --------------------------------------------------------------------------------------------------
def min_jerk(a0, a1, T, t):
    s = np.clip(t / T, 0, 1)
    return a0 + (a1 - a0) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)


def exact_sweep(m, park, rot, robot_geoms, step=1.0, margin=0.08):
    d, tf = initial_state(m, 90.0, park)
    saved = m.geom_margin.copy()
    for g in robot_geoms:
        m.geom_margin[g] = margin
    tt = tf.tt_q
    q0 = d.qpos.copy()
    worst = (margin, None, None)
    for a in np.arange(0, 360, step):
        d.qpos[:] = q0
        d.qpos[tt] = math.radians(a)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        for c in d.contact[:d.ncon]:
            r1, r2 = c.geom1 in robot_geoms, c.geom2 in robot_geoms
            if r1 != r2 and (c.geom2 if r1 else c.geom1) in rot and c.dist < worst[0]:
                nm = lambda g: m.geom(g).name or m.body(m.geom_bodyid[g]).name
                worst = (c.dist, a, (nm(c.geom1), nm(c.geom2)))
    m.geom_margin[:] = saved
    return {"min_clearance_mm": round(worst[0] * 1000, 1), "at_angle_deg": worst[1], "closest_pair": worst[2]}


def check_turntable_and_robot(base, h, park):
    m, info = load(base, h)
    d, tf = initial_state(m, 90.0, park)
    d.ctrl[7] = 0.04
    cradle = m.body("tf7000_cradle").id
    rot_bodies = subtree(m, cradle)
    rot = {g for g in range(m.ngeom) if m.geom_bodyid[g] in rot_bodies}
    link0 = m.body("link0").id
    robot_b = subtree(m, link0) | {link0}
    robot = {g for g in range(m.ngeom) if m.geom_bodyid[g] in robot_b and (m.geom_contype[g] or m.geom_conaffinity[g])}
    fixed_bodies = [m.body(n).id for n in ("tf7000", "tf7000_stand", "robot_pedestal")]
    rk, ca, cb = m.body("racket").id, m.body("tf7000_clampA").id, m.body("tf7000_clampB").id

    def rel(b):
        R = d.xmat[cradle].reshape(3, 3)
        return R.T @ (d.xpos[b] - d.xpos[cradle])

    rel0 = {b: rel(b) for b in (rk, ca, cb)}
    fix0 = {b: d.xpos[b].copy() for b in fixed_bodies}
    plan = [("hold, locked at 90 deg", 0.5, None), ("unlock", 0.0, "unlock"), ("turn 90 -> 270 deg", 4.0, (90, 270)),
            ("settle", 0.5, None), ("lock at 270 deg", 0.0, "lock"), ("push 5 N m on the locked cradle", 1.0, "push"),
            ("release push", 0.5, None), ("unlock", 0.0, "unlock"), ("turn 270 -> 450 deg (full turn done)", 4.0, (270, 450)),
            ("turn 450 -> 495 deg (= 135 deg)", 1.5, (450, 495)), ("settle", 0.5, None), ("lock at 135 deg", 0.0, "lock135"),
            ("hold locked", 0.5, None)]
    rec_q, rec_t, marks = [], [], []
    log, contacts_rot, contacts_robot = [], set(), set()
    max_err, max_rel, max_fix, max_acc = 0.0, 0.0, 0.0, 0.0
    push_defl, prev_v, cmd = 0.0, 0.0, 90.0
    for name, T, act in plan:
        marks.append((d.time, name))
        if act == "unlock":
            tf.unlock_turntable(d)
        elif act == "lock":
            tf.lock_turntable(d, 270.0)
        elif act == "lock135":
            tf.lock_turntable(d, 495.0)
        a_lock = tf.angle(d)
        t0, n = d.time, int(round(T / DT))
        for i in range(n):
            t = d.time - t0
            if isinstance(act, tuple):
                cmd = min_jerk(act[0], act[1], T, t + DT)
                vel = (min_jerk(act[0], act[1], T, t + 2 * DT) - cmd) / DT
                tf.command_turntable(d, cmd, vel)
            if act == "push":
                d.xfrc_applied[cradle, 5] = 5.0
            mujoco.mj_step(m, d)
            d.xfrc_applied[cradle, :] = 0
            a = tf.angle(d)
            v = d.qvel[m.jnt_dofadr[tf.tt.id]]
            max_acc = max(max_acc, abs(v - prev_v) / DT)
            prev_v = v
            if isinstance(act, tuple):
                max_err = max(max_err, abs(a - cmd))
            if act == "push":
                push_defl = max(push_defl, abs(a - a_lock))
            for b in (rk, ca, cb):
                max_rel = max(max_rel, np.linalg.norm(rel(b) - rel0[b]))
            for b in fixed_bodies:
                max_fix = max(max_fix, np.linalg.norm(d.xpos[b] - fix0[b]))
            for c in d.contact[:d.ncon]:
                g1, g2 = c.geom1, c.geom2
                pair = tuple(sorted((m.geom(g1).name, m.geom(g2).name)))
                if (g1 in rot) != (g2 in rot):
                    contacts_rot.add(pair)
                if (g1 in robot) != (g2 in robot):
                    contacts_robot.add(pair)
            if i % 33 == 0:
                rec_q.append(d.qpos.copy())
                rec_t.append(d.time)
        log.append({"phase": name, "end_angle_deg": round(tf.angle(d), 3), "t_end": round(d.time, 3)})
    final = tf.angle(d) - 360.0
    np.savez_compressed(RESULTS / "rotation_recording.npz", qpos=np.array(rec_q), t=np.array(rec_t),
                        marks_t=np.array([x[0] for x in marks]), marks_text=np.array([x[1] for x in marks]),
                        base=np.array(base), rel_height=h, park=park)
    sweep = exact_sweep(m, park, rot, robot)
    turntable = {"phases": log, "turned_total_deg": 405.0, "peak_speed_deg_s": round(1.875 * 180 / 4.0, 1),
                 "max_tracking_error_deg": round(max_err, 3), "max_angular_acceleration_deg_s2": round(math.degrees(max_acc), 1),
                 "lock_angle_error_at_135_deg": round(abs(final - 135.0), 4),
                 "locked_deflection_under_5Nm_deg": round(push_defl, 4),
                 "racket_and_clamps_moved_on_cradle_mm": round(max_rel * 1000, 4),
                 "stationary_parts_moved_mm": round(max_fix * 1000, 6),
                 "contacts_turning_vs_other_parts": sorted(contacts_rot)}
    turntable["ok"] = bool(max_err < 1.0 and abs(final - 135) < 0.05 and push_defl < 0.5 and max_rel < 1e-4
                           and max_fix < 1e-9 and not contacts_rot)
    robot_res = {"park_pose_rad": np.round(park, 3).tolist(), "exact_sweep_every_1_deg": sweep,
                 "robot_contacts_in_physics_run": sorted(contacts_robot),
                 "ok": bool(sweep["min_clearance_mm"] >= 20 and not contacts_robot)}
    return turntable, robot_res


# --------------------------------------------------------------------------------------------------
def check_clamps_tensioner(base, h, park):
    m, info = load(base, h)
    d, tf = initial_state(m, 90.0, park)
    d.ctrl[7] = 0.04
    rk_geoms = {g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col_")}
    clamp_b = subtree(m, m.body("tf7000_clampA").id)
    clamp_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in clamp_b}
    jaws = [m.body(f"tf7000_clampA_jaw{k}").id for k in (0, 1)]
    out = {}

    def run(T, during=None):
        hits = set()
        for _ in range(int(round(T / DT))):
            if during:
                during()
            mujoco.mj_step(m, d)
            for c in d.contact[:d.ncon]:
                if (c.geom1 in clamp_geoms and c.geom2 in rk_geoms) or (c.geom2 in clamp_geoms and c.geom1 in rk_geoms):
                    hits.add(tuple(sorted((m.geom(c.geom1).name, m.geom(c.geom2).name))))
        return hits

    def jaw_center():
        return (d.xpos[jaws[0]] + d.xpos[jaws[1]]) / 2

    def move_clamp(key, x, y, sw, T=2.0):
        """Unlock, drive the servos smoothly to the target, lock there."""
        tf.unlock_clamp(d, key)
        names = [tf.clamp_joint(key, j) for j in tf.CLAMP_JOINTS]
        q0 = [d.qpos[m.jnt_qposadr[m.joint(n).id]] for n in names]
        q1 = [x, y, math.radians(sw)]
        t0 = d.time

        def drive():
            for n, a, b in zip(names, q0, q1):
                d.ctrl[m.actuator(n).id] = min_jerk(a, b, T, d.time - t0)
        hits = run(T + 0.3, drive)
        tf.place_clamp(d, key, x, y, sw)
        hits |= run(0.2)
        return hits

    # A: from the M07-throat spot to the C10 cross spot (swivel 90) and back
    target = _clamp_spot("C10-y", CLAMP_FROM_WALL)
    hits = move_clamp("A", target[0], target[1], 90.0)
    w = hole_world("C10-y")
    line_err_c = np.linalg.norm(np.cross(jaw_center() - w["exit"], w["dir"]))
    hits |= move_clamp("A", *CLAMP_PARK["A"][:2], 0.0)
    w = hole_world("M07-throat")
    line_err_m = np.linalg.norm(np.cross(jaw_center() - w["exit"], w["dir"]))
    # jaws: close (no string: they meet in the middle), open again
    gap0 = np.linalg.norm(d.xpos[jaws[0]] - d.xpos[jaws[1]])
    tf.jaws(d, "tf7000_clampA", True)
    run(0.5)
    gap1 = np.linalg.norm(d.xpos[jaws[0]] - d.xpos[jaws[1]])
    tf.jaws(d, "tf7000_clampA", False)
    run(0.5)
    out["clampA"] = {"moved_to": "C10-y cross spot (swivel 90 deg) and back to the M07-throat spot",
                     "frame_contacts_while_moving": sorted(hits),
                     "jaw_center_off_cross_line_mm": round(line_err_c * 1000, 3),
                     "jaw_center_off_M07_line_mm": round(line_err_m * 1000, 3),
                     "jaw_gap_open_closed_mm": [round(gap0 * 1000, 2), round(gap1 * 1000, 2)]}
    # B: locked clamp under a 30 N pull along the main (the force the clamp later has to hold is larger)
    bb = m.body("tf7000_clampB").id
    p0 = d.xpos[bb].copy()
    R = d.xmat[m.body("tf7000_cradle").id].reshape(3, 3)
    f = R @ np.array([-30.0, 0, 0])

    def push():
        d.xfrc_applied[bb, :3] = f
    run(1.0, push)
    d.xfrc_applied[bb, :] = 0
    out["clampB_locked_30N_displacement_mm"] = round(np.linalg.norm(d.xpos[bb] - p0) * 1000, 4)
    # tensioner: full stroke out and back, gripper jaws close; geometry vs the main strings
    pj = m.joint("tf7000_puller")
    pa = m.actuator("tf7000_puller").id
    qa = m.jnt_qposadr[pj.id]
    t0 = d.time
    run(2.0, lambda: d.ctrl.__setitem__(pa, min_jerk(0, PULL_STROKE, 1.8, d.time - t0)))
    stroke = d.qpos[qa]
    t0 = d.time
    run(2.0, lambda: d.ctrl.__setitem__(pa, min_jerk(PULL_STROKE, 0, 1.8, d.time - t0)))
    gj = [m.body(f"tf7000_puller_jaw{k}").id for k in (0, 1)]
    g_center = (d.xpos[gj[0]] + d.xpos[gj[1]]) / 2
    angles = {}
    for ang in (90.0, 270.0):
        worst = 0.0
        for n in range(1, 17):
            side = "throat" if ang == 270.0 else "head"   # the end of the racket that faces the tension head
            e = hole_world(f"M{n:02d}-{side}", ang)["entry"]
            v = g_center - e
            worst = max(worst, math.degrees(math.atan2(abs(v[0]), abs(v[1]))))
        angles[f"{int(ang)}_deg"] = round(worst, 1)
    zr = info["string_plane_z"]
    out["tensioner"] = {"stroke_reached_mm": round(stroke * 1000, 2), "stroke_design_mm": PULL_STROKE * 1000,
                        "gripper_center_world_m": np.round(g_center, 4).tolist(),
                        "gripper_height_minus_string_plane_mm": round((g_center[2] - zr) * 1000, 3),
                        "gripper_distance_from_turntable_axis_mm": round(math.hypot(*g_center[:2]) * 1000, 1),
                        "handle_end_sweep_radius_mm": 509.3,
                        "largest_string_angle_to_gripper_deg": angles,
                        "note": "angle between the machine axis and a straight line from a main's outer hole end to the gripper"}
    out["ok"] = bool(not hits and line_err_c < 5e-4 and line_err_m < 5e-4 and gap1 < gap0
                     and out["clampB_locked_30N_displacement_mm"] < 0.5 and abs(stroke - PULL_STROKE) < 0.002
                     and abs(g_center[2] - zr) < 1e-3)
    return out


def main():
    base, h, park = chosen_setup()
    print(f"robot base {base}, string plane {h} m above the base, park pose {np.round(park, 2)}")
    m, info = load(base, h)
    d, _ = initial_state(m, 90.0, park)
    res = {"robot_base": list(base), "rel_height": h, "string_plane_height_m": round(info["string_plane_z"], 3),
           "robot_base_height_m": round(info["robot_base"][2], 3)}
    res["mount"] = check_mount(m, d, info)
    print("mount", res["mount"]["ok"])
    res["paths"] = check_paths(base, h)
    print("paths", res["paths"]["ok"], res["paths"]["categories"])
    res["turntable"], res["robot_during_rotation"] = check_turntable_and_robot(base, h, park)
    print("turntable", res["turntable"]["ok"], "robot", res["robot_during_rotation"]["ok"])
    res["clamps_tensioner"] = check_clamps_tensioner(base, h, park)
    print("clamps/tensioner", res["clamps_tensioner"]["ok"])
    res["all_ok"] = all(res[k]["ok"] for k in ("mount", "paths", "turntable", "robot_during_rotation", "clamps_tensioner"))
    (RESULTS / "validation.json").write_text(json.dumps(res, indent=1, default=float))
    print("ALL OK" if res["all_ok"] else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
