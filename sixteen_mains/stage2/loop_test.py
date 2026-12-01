r"""
loop_test.py - Stage 2, test A: does a finer string model (2.5 mm pieces instead of 5 mm) change the behaviour
that stopped step A10 in the six-main run (results: six_mains run 9, run 10, test_clamp_m08)?

The SAME test is run twice, only the piece length differs (same bending stiffness E*I, same weight per metre,
same radius, friction, contact settings; string_model.add_string_pieces). Start: run 10's real string shape just
before A10 (extract_a9_shape.py): the string comes from 60 mm inside M08 (held there: M08 slid < 1 mm in
run 10's A10), out of M08-throat, hangs in the 186 mm outside loop and comes back to the hand, gripped 41 mm
behind the tip, the tip 6 mm in front of M07-throat. Clamp A waits open inside M07, as in the run. Then exactly
the six-main A10 method (s10: aim, push, release, slide back 15 mm, centre the open fingers on the string,
regrasp, onto the axis, push), with the same limits, and two extra measurements:
  T1  hold still 7 s (as long as a clamp move): does the string stay in the grip?
  T2  push 1
  T3  release and watch 2 s: spring-back of the string at the fingers, tip moving back, loop height
  T4  regrasp and push until 30 mm inside (A10's target), or failure
Measured every 20 ms: loop highest / lowest point (above the string bed), the gripped string's distance from the
pad centre, slip in the grip, finger opening and finger-string force, string-frame overlap.

    .venv\Scripts\python.exe sixteen_mains\stage2\loop_test.py 5       (5 mm pieces, the current model)
    .venv\Scripts\python.exe sixteen_mains\stage2\loop_test.py 2.5     (2.5 mm pieces)
    .venv\Scripts\python.exe sixteen_mains\stage2\loop_test.py 2.5 0.5 (2.5 mm pieces, 0.5 ms time step)
    -> stage2/results/loop_test_seg<seg>mm.json (+ recording)
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "feasibility"))
seg_mm = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
dt_ms = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0       # optional: physics time step (ms)
import rig  # noqa: E402
from rig import Rig, scene_fc  # noqa: E402

scene_fc.SEG = seg_mm / 1000
rig.OUT = HERE / "results"
from main_string_run import APPROACH_SPEED, CLOSED_PLAN, INSIDE_EXPOSED, OPEN, PUSH_SPEED, WALL_CLEAR  # noqa: E402
from ms_core import Failure  # noqa: E402
import slim_gripper  # noqa: E402  (SLIM_PADS=thin: the original thin face blocks, results before 2026-11-03)

SLIDE_BACK = 0.015         # six_run.A10_SLIDE_BACK
HOLD_S = 7.0
WATCH_S = 2.0
GRIP_CRUSH_N = 300.0       # six_run.GRIP_CRUSH_N


def main():
    z = np.load(HERE / "results" / "a9_shape_run10.npz")
    path = z["path_tail_to_tip"]
    keep = np.concatenate([[True], np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6])
    path = path[keep]
    L = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    # a whole number of pieces with the tip exactly where it was: the tail end is extended a little along the main
    n = int(np.ceil(L / scene_fc.SEG - 1e-6))
    t = path[0] - path[1]
    path = np.vstack([path[0] + t / np.linalg.norm(t) * (n * scene_fc.SEG - L + 1e-5), path[1:]])
    tag = (f"loop_test_seg{seg_mm:g}mm" + (f"_dt{dt_ms:g}ms" if dt_ms != 1.0 else "")
           + slim_gripper.PAD_SUFFIX)
    R = Rig(round(n * scene_fc.SEG, 5), tag, anchor_tail=True)
    S, m, d = R.S, R.S.model, R.S.data
    m.opt.timestep = dt_ms / 1000
    R.place_string(path)
    R.use("M07-throat", "M07-head")
    h, u = R.head, R.fwd
    R.notes["setup"] = {"piece_mm": seg_mm, "time_step_ms": dt_ms, "pieces": S.n, "string_mm": round(S.length * 1000, 1),
                        "start": "run 10 after A9 (extract_a9_shape.py)", "tail": "held 60 mm inside M08",
                        "fingertip_face_blocks": slim_gripper.PAD_MODEL}
    R.notes["tail_anchor_error_mm"] = round(R.anchor_tail_here() * 1000, 3)
    fing = S.finger_geoms["left"] | S.finger_geoms["right"]
    f6 = np.zeros(6)
    trace = []
    ZR = scene_fc.ZR

    def grip_offset():
        """Distance of the string from the pad centre, across the string (mm; xyz), where the pad is."""
        s, _ = S.arc_from_tip(S.pad())
        off = S.point_at_distance_from_tip(s) - S.pad()
        off -= u * (off @ u)
        return off

    def loop_pts():
        pts = S.string_points("A")[::-1]
        cum = np.arange(len(pts)) * scene_fc.SEG
        g = R.grip_point_arc()
        a8 = S.arc_from_A(R.h["M08-throat"]["entry"])[0]
        return pts[(cum > g + 0.010) & (cum < a8)]

    def progress():
        return float((S.tip() - h["entry"]) @ u)

    def sample(label):
        lp = loop_pts()
        fmax = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in fing and c.geom2 in S.string_geoms) or (c.geom2 in fing and c.geom1 in S.string_geoms):
                mujoco.mj_contactForce(m, d, i, f6)
                fmax = max(fmax, float(f6[0]))
        trace.append({"t": round(d.time, 3), "label": label,
                      "loop_high_mm": round(float(lp[:, 2].max() - ZR) * 1000, 2) if len(lp) else None,
                      "loop_low_mm": round(float(lp[:, 2].min() - ZR) * 1000, 2) if len(lp) else None,
                      "string_off_pad_centre_mm": round(float(np.linalg.norm(grip_offset())) * 1000, 2),
                      "grip_point_from_tip_mm": round(R.grip_point_arc() * 1000, 2),
                      "finger_q_mm": [round(float(d.qpos[m.jnt_qposadr[m.joint(f"finger_joint{k}").id]]) * 1000, 3) for k in (1, 2)],
                      "finger_string_max_N": round(fmax, 1), "tip_progress_mm": round(progress() * 1000, 2),
                      "overlap_in_step_mm": round(-S.max_pen["value"] * 1000, 3)})

    orig = S.step

    def step(label):
        orig(label)
        if S._k % 20 == 0:
            sample(label)

    S.step = step

    def crush_check(name):
        q = [float(d.qpos[m.jnt_qposadr[m.joint(f"finger_joint{k}").id]]) for k in (1, 2)]
        fmax = max([t["finger_string_max_N"] for t in trace[-3:]] + [0])
        if min(q) < -0.00005 or fmax > GRIP_CRUSH_N:
            raise Failure(f"{name}: the string is jammed in the fingertips (finger {min(q) * 1000:.3f} mm, {fmax:.0f} N)")

    def window(t0):
        rows = [r for r in trace if r["t"] >= t0]
        if not rows:
            return {}
        hi = [r["loop_high_mm"] for r in rows if r["loop_high_mm"] is not None]
        return {"loop_high_max_mm": max(hi) if hi else None, "loop_high_end_mm": rows[-1]["loop_high_mm"],
                "loop_low_end_mm": rows[-1]["loop_low_mm"],
                "string_off_pad_centre_max_mm": max(r["string_off_pad_centre_mm"] for r in rows),
                "string_off_pad_centre_end_mm": rows[-1]["string_off_pad_centre_mm"],
                "finger_string_max_N": max(r["finger_string_max_N"] for r in rows),
                "finger_q_min_mm": min(min(r["finger_q_mm"]) for r in rows)}

    def t0_start():
        """Test set-up (as rig.hold_start, one change): the drawn shape is the real, bent loop, so the piece under
        the fingers (not the tip) is held while it settles and while the fingers close; then it is let go.
        (rig.hold_start lets go of the held tip before closing: the bent loop sprang ~95 mm through the open
        fingers - first try of this test.)"""
        P = R.P
        g = S.point_at_distance_from_tip(float(z["grip_from_tip"]))
        R.rot = z["rot"]
        P.sync(S)
        for seed in [P.arm.home] + P.arm.seeds:
            q, pe, ae = P.arm.solve(seed, g + [0, 0, 0.08], R.rot, iters=600)
            if not P.arm.good(pe, ae) or P.collision(q, OPEN) is not None:
                continue
            try:
                q = P.line(q, g, R.rot, OPEN, "start pose")[-1]
            except Failure:
                continue
            if P.collision(q, OPEN) is None:
                break
        else:
            raise Failure("no collision-free start pose")
        S.set_start(q)
        S.data.qpos[S.arm.fadr] = OPEN
        S.finger_cmd = OPEN
        mujoco.mj_forward(m, d)
        k = int(np.argmin(np.linalg.norm(d.xpos[S.string_bodies] - S.pad(), axis=1)))
        e = m.equality("rig_tiphold").id
        m.eq_obj2id[e] = S.string_bodies[k]
        R.anchor_tail_here("rig_tiphold", m.body(S.string_bodies[k]).name)     # before any time step
        S.fingers(OPEN, "open", 0.3, ramp=0.0)
        S.wait(1.0, "start shape settles (piece under the fingers held by the test rig)")
        r = R.grasp("start: close on the string")
        d.eq_active[e] = 0
        S.wait(0.5, "test rig lets go: the robot holds the string")
        sample("start")
        r["held_piece"] = k
        r["start"] = trace[-1]
        return r

    def t1_hold():
        t0, a0 = d.time, R.grip_point_arc()
        S.wait(HOLD_S, "hold still (as long as a clamp move)")
        crush_check("hold still")
        return {"slip_in_grip_mm": round(abs(R.grip_point_arc() - a0) * 1000, 3), **window(t0)}

    def t2_push1():
        t0 = d.time
        r = R.partial
        offs = []
        for _ in range(3):
            off = S.tip() - h["entry"]
            off -= u * (off @ u)
            offs.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < 0.0003:
                break
            R.line(S.pad() - off, CLOSED_PLAN, "aim the end at the hole", APPROACH_SPEED / 2)
            S.wait(0.3, "hold")
        r["aim_offsets_mm"] = offs
        a0, tip0, pad0 = R.grip_point_arc(), S.tip(), S.pad()
        R.line(h["entry"] - u * WALL_CLEAR, CLOSED_PLAN, "push 1", PUSH_SPEED)
        r.update({"pad_moved_mm": round(float((S.pad() - pad0) @ u) * 1000, 2),
                  "tip_moved_mm": round(float((S.tip() - tip0) @ u) * 1000, 2),
                  "slip_in_grip_mm": round(abs(R.grip_point_arc() - a0) * 1000, 3),
                  "tip_inside_hole_entry_mm": round(progress() * 1000, 1), **window(t0)})
        if S.max_pen["value"] < -0.000625:
            raise Failure(f"push 1: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
        crush_check("push 1")
        return r

    def t3_release_watch():
        t0, p0 = d.time, progress()
        R.release("release")
        off_release = grip_offset()
        S.wait(WATCH_S, "watch the released string")
        off = grip_offset()
        r = {"string_off_pad_centre_right_after_release_mm": np.round(off_release * 1000, 2).tolist(),
             "string_off_pad_centre_after_2s_xyz_mm": np.round(off * 1000, 2).tolist(),
             "spring_back_at_fingers_mm": round(float(np.linalg.norm(off)) * 1000, 2),
             "tip_moved_back_mm": round((p0 - progress()) * 1000, 2), **window(t0)}
        if S.max_pen["value"] < -0.000625:
            raise Failure(f"release: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
        return r

    def t4_finish():
        t0 = d.time
        target = h["length"] + INSIDE_EXPOSED
        r = R.partial
        strokes = r.setdefault("strokes", [])
        for k in range(2, 10):
            st = {}
            R.line(S.pad() - u * SLIDE_BACK, OPEN, "slide back along the string (open)", APPROACH_SPEED)
            off = grip_offset()
            st["string_off_pad_centre_before_regrasp_mm"] = round(float(np.linalg.norm(off)) * 1000, 2)
            if np.linalg.norm(off) > 0.0003:
                R.line(S.pad() + off, OPEN, "open fingers onto the string", APPROACH_SPEED / 2)
            st["regrasp_force_N"] = R.grasp("regrasp")["finger_force_N"]
            p = S.pad()
            on_axis = h["entry"] + u * float((p - h["entry"]) @ u)
            st["grip_off_axis_before_mm"] = round(float(np.linalg.norm(p - on_axis)) * 1000, 2)
            if st["grip_off_axis_before_mm"] > 0.3:
                R.line(on_axis, CLOSED_PLAN, "string onto the hole axis", APPROACH_SPEED / 2)
            a0, tip0, pad0, pen0 = R.grip_point_arc(), S.tip(), S.pad(), S.max_pen["value"]
            R.line(h["entry"] - u * WALL_CLEAR, CLOSED_PLAN, f"push {k}", PUSH_SPEED)
            st.update({"pad_moved_mm": round(float((S.pad() - pad0) @ u) * 1000, 2),
                       "tip_moved_mm": round(float((S.tip() - tip0) @ u) * 1000, 2),
                       "slip_in_grip_mm": round(abs(R.grip_point_arc() - a0) * 1000, 3),
                       "tip_inside_hole_entry_mm": round(progress() * 1000, 1),
                       "overlap_mm": round(-S.max_pen["value"] * 1000, 3)})
            strokes.append(st)
            if S.max_pen["value"] < min(pen0, -0.000625):
                raise Failure(f"push {k}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
            if st["tip_moved_mm"] < 0.6 * st["pad_moved_mm"]:
                raise Failure(f"push {k}: the string does not follow the hand (slips or buckles)")
            crush_check(f"push {k}")
            if progress() >= target - 0.001:
                r.update(window(t0))
                return r
            p1 = progress()
            R.release("release")
            S.wait(0.5, "released")
            st["spring_back_at_fingers_mm"] = round(float(np.linalg.norm(grip_offset())) * 1000, 2)
            st["tip_moved_back_mm"] = round((p1 - progress()) * 1000, 2)
        raise Failure("target not reached after 9 pushes")

    out = R.report(tag, [("start: grasp 41 mm behind the tip (run 10 A9 shape)", t0_start),
                         ("hold still 7 s", t1_hold), ("push 1", t2_push1),
                         ("release and watch 2 s", t3_release_watch), ("regrasp and push to 30 mm inside", t4_finish)])
    out["trace"] = trace
    out["notes"] = R.notes
    (rig.OUT / f"{tag}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
