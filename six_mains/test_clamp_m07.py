r"""
test_clamp_m07.py - feasibility test (not the six-main run): insert end A into M07-throat with ONE push, let TF7000
clamp A hold the string in M07 before the robot lets go, regrasp inside the racket beyond the clamp jaws and
pull the string across (the six-main A11-A13 steps, unchanged).

Why: in every A10 attempt the first push was clean; the failures came from the second push, after the robot had
let go and regrasped the string OUTSIDE the frame (runs 4-10). With the 41 mm grip of run 10, push 1 already
carries the end ~24 mm beyond M07-throat's inner end, past clamp A's jaws (8-14 mm inside), so the clamp can take
over and the second outside push is not needed.

Starts from run 10's state after step A9 (checkpoints/run10_grip41_pull110/after_A9.pkl, read only):
  A10a  push 1 into M07-throat (exactly A10's first stroke: aim the end at the hole, push to 4 mm from the wall)
  A11   clamp A closes on M07, the robot lets go (step A11 as in the six-main run: release, back 10 mm, open
        wide, lift 50 mm, watch 2 s)
  A12   regrasp inside, beyond the clamp: pads 5.5 mm beyond the jaws (the four-main A12 value: the only one
        that leaves string ahead of the fingers here); the clamp opens once the robot holds the string
  A13   pull the string across the racket along M07 (as the six-main A13)
Same limits as the run: 0.625 mm string-frame overlap, robot contacts, grip-jam check after every step.
Checkpoints go to checkpoints/test_clamp_m07/ (the run's checkpoints are not touched).

    .venv\Scripts\python.exe six_mains\test_clamp_m07.py    -> results/test_clamp_m07.json (+ recording)
"""
import json
import time

import mujoco
import numpy as np

import six_run
from six_run import JAW, RESULTS, SixRun
import fc_run  # noqa: E402  (on the path once six_run is imported)
from ms_core import Failure
import main_string_run as m1
from main_string_run import APPROACH_SPEED, CLOSED_PLAN, WALL_CLEAR
import slim_gripper  # SLIM_PADS=thin: the original thin face blocks (results before 2026-11-03)

SRC = six_run.CKPT / "run10_grip41_pull110"
SUFFIX = slim_gripper.PAD_SUFFIX
OUT_CKPT = six_run.CKPT / ("test_clamp_m07" + SUFFIX)
BEYOND = 0.0055
STEPLOG = False     # True: log every physics step of A12 to results/test_clamp_m07<suffix>_A12_steps.npz
EXTRA = {}          # extra entries for the result file (test_clamp_m07_finetip.py)
STEPLOG_STEPS = ("A12",)   # steps logged when STEPLOG
MONITOR = False     # True: per step, the largest finger-string and jaw-string contact forces, arm joint speed and
                    # solver iterations over every physics step (spikes between the 50-step samples)
DT_STEPS = {}       # physics time step (s) per step, e.g. {"A12": 0.0005}; steps not named keep the current one
STOP_AFTER = None   # e.g. "A12": stop after that step


def peak_memory_mb():
    """Peak working set of this process (Windows), MB."""
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] +                    [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                   "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                   "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    c = PMC(); c.cb = ctypes.sizeof(c)
    k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = wintypes.HANDLE
    f = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    f.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    f(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.PeakWorkingSetSize / 2 ** 20)


def main():
    t0 = time.time()
    R = SixRun(load_dir=SRC, save_dir=OUT_CKPT, tag="_test_clamp_m07" + SUFFIX)
    S, m, d = R.S, R.S.model, R.S.data
    ex = S.load(SRC / "after_A9.pkl")
    R.log, R.grasp_count, R.notes = [], ex["grasp_count"], ex["notes"]
    R.flags, R.clamp_of = ex["flags"], ex.get("clamp_of", {"A": "A", "B": "B"})
    R.side = None
    R.set_side(ex["side"])
    R.use(*ex["use"])
    R.rot = d.site_xmat[S.arm.site].reshape(3, 3).copy()
    h, u = R.head, R.fwd
    fing = S.finger_geoms["left"] | S.finger_geoms["right"]
    f6 = np.zeros(6)
    trace = []

    def beyond_jaws():
        """String end beyond the far end of clamp A's jaws (mm), along M07."""
        return float((S.tip() - S.jaw_center()) @ u - JAW[1]) * 1000

    def sample(label):
        pts = S.string_points("A")[::-1]
        a8 = S.arc_from_A(R.h["M08-throat"]["entry"])[0]
        a7 = S.arc_from_A(h["entry"])[0]
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])   # (pieces may differ in length)
        loop = pts[(cum > a7 + 0.002) & (cum < a8)]
        fmax = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in fing and c.geom2 in S.string_geoms) or (c.geom2 in fing and c.geom1 in S.string_geoms):
                mujoco.mj_contactForce(m, d, i, f6)
                fmax = max(fmax, float(f6[0]))
        S.active = "A"
        trace.append({"t": round(d.time, 2), "label": label, "tip_progress_mm": round(R.tip_progress() * 1000, 2),
                      "end_beyond_jaws_mm": round(beyond_jaws(), 2),
                      "loop_high_mm": round(float(loop[:, 2].max() - six_run.scene_fc.ZR) * 1000, 1) if len(loop) else None,
                      "clamp_A_squeeze_N": S.clamp_string_force(), "finger_string_max_N": round(fmax, 1),
                      "finger_q_mm": [round(float(d.qpos[m.jnt_qposadr[m.joint(f"finger_joint{k}").id]]) * 1000, 3) for k in (1, 2)],
                      "overlap_in_step_mm": round(-S.max_pen["value"] * 1000, 3)})

    orig = S.step

    steplog = []                                    # every physics step of A12 (diagnostic, see STEPLOG)

    def step(label):
        orig(label)
        if S._k % 50 == 0:
            sample(label)
        if MONITOR:
            n = d.ncon
            if n:
                g = d.contact.geom[:n]
                str1, str2 = S.string_mask[g[:, 0]], S.string_mask[g[:, 1]]
                fs = (S.finger_mask[g[:, 0]] & str2) | (S.finger_mask[g[:, 1]] & str1)
                js = (jaw_mask[g[:, 0]] & str2) | (jaw_mask[g[:, 1]] & str1)
                for i in np.nonzero(fs | js)[0]:
                    mujoco.mj_contactForce(m, d, int(i), f6)
                    key = "finger" if fs[i] else "jaw"
                    if f6[0] > mon[key][0]:
                        mon[key] = (float(f6[0]), round(d.time, 4))
            w = float(np.abs(d.qvel[S.arm.dadr]).max())
            if w > mon["arm"][0]:
                mon["arm"] = (w, round(d.time, 4))
            mon["iters"] = max(mon["iters"], int(d.solver_niter[0]))
            mon["n"] += 1
        if STEPLOG and log_on[0]:
            fmax = 0.0
            for i in range(d.ncon):
                c = d.contact[i]
                if (c.geom1 in fing and c.geom2 in S.string_geoms) or (c.geom2 in fing and c.geom1 in S.string_geoms):
                    mujoco.mj_contactForce(m, d, i, f6)
                    fmax = max(fmax, float(f6[0]))
            steplog.append([d.time, *S.pad(), *d.qpos[S.arm.fadr], fmax, S.clamp_string_force() or 0.0,
                            float(d.solver_niter[0]), float(d.nefc), *d.qpos[S.arm.qadr], *d.ctrl[S.act[:7]]])

    S.step = step
    jaw_mask = np.zeros(m.ngeom, bool)
    jaw_mask[list(S.jaw_geom_ids["A"])] = True
    mon = {}

    def a10a():
        """A10's first stroke (six_run.SixRun.s10, k = 0), then stop with the string still held."""
        r = R.partial
        corr = []
        for _ in range(3):
            off = S.tip() - h["entry"]
            off -= u * (off @ u)
            corr.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < 0.0003:
                break
            R.line(S.pad() - off, CLOSED_PLAN, "insert into M07-throat: aim the end at the hole", APPROACH_SPEED / 2)
            S.wait(0.3, "hold")
        arc0, tip0, pad0 = R.grip_point_arc(), S.tip(), S.pad()
        S.mark("insert into M07-throat: push 1")
        R.line(h["entry"] - u * WALL_CLEAR, CLOSED_PLAN, "insert into M07-throat: push 1", m1.PUSH_SPEED)
        r.update({"aim_offsets_mm": corr, "pad_moved_mm": round(float((S.pad() - pad0) @ u) * 1000, 2),
                  "tip_moved_mm": round(float((S.tip() - tip0) @ u) * 1000, 2),
                  "slip_in_grip_mm": round(abs(R.grip_point_arc() - arc0) * 1000, 3), "max_bend_deg": S.max_bend_deg(),
                  "tip_inside_racket_mm": round((R.tip_progress() - h["length"]) * 1000, 1),
                  "end_beyond_clamp_jaws_mm": round(beyond_jaws(), 1)})
        if S.max_pen["value"] < -0.000625:
            raise Failure(f"push 1: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
        if r["tip_moved_mm"] < 0.6 * r["pad_moved_mm"]:
            raise Failure("push 1: the string does not follow the hand")
        if beyond_jaws() < 0:
            raise Failure("push 1: the end has not passed clamp A's jaws")
        return r

    def a11():
        S.active = "A"
        R.use_clamp, R.keep_clamp = True, False        # release() closes clamp A first (as after every A10 stroke)
        r = R.s11()
        r["end_beyond_clamp_jaws_mm"] = round(beyond_jaws(), 1)
        hi = [x["loop_high_mm"] for x in trace if x["t"] >= r_t0[0] and x["loop_high_mm"] is not None]
        r["loop_high_max_mm"] = max(hi) if hi else None
        return r

    def a12():
        space = beyond_jaws()
        pad_half = 2.5                                  # slim fingertip: 5 mm along the string
        r = {"gripping_space_beyond_jaws_mm": round(space, 1),
             "pad_centre_beyond_jaws_mm": BEYOND * 1000,
             "planned_gap_pad_to_jaws_mm": round(BEYOND * 1000 - pad_half, 1),
             "planned_string_ahead_of_pad_edge_mm": round(space - BEYOND * 1000 - pad_half, 1)}
        if r["planned_string_ahead_of_pad_edge_mm"] < 1.0:
            raise Failure(f"regrasp beyond the clamp: only {space:.1f} mm of string beyond the jaws "
                          f"(needs {BEYOND * 1000 + pad_half + 1:.1f} mm)")
        old = fc_run.REGRASP_BEYOND_JAW
        fc_run.REGRASP_BEYOND_JAW = BEYOND
        try:
            r.update(R.regrasp_beyond_clamp())
        finally:
            fc_run.REGRASP_BEYOND_JAW = old
        r["clamp_A_open_after_grasp"] = not S.closed["A"]
        return r

    def a13():
        r = R.pull_across_main()
        r["tip_out_of_M07_head_mm"] = round(R.out_of("M07-head") * 1000, 1)
        return r

    r_t0 = [0.0]
    log_on = [False]
    sample("start (run 10 after A9)")
    for num, name, fn in [("A10a", "end A: ONE push into M07-throat, past clamp A", a10a),
                          ("A11", "end A: clamp A closes on M07, release", a11),
                          ("A12", "end A: regrasp inside, 5.5 mm beyond clamp A", a12),
                          ("A13", "end A: pull the string across the racket (M07)", a13)]:
        S.new_step_overlap()
        r_t0[0] = d.time
        log_on[0] = num in STEPLOG_STEPS
        if num in DT_STEPS:
            m.opt.timestep = DT_STEPS[num]
        mon.update(finger=(0.0, None), jaw=(0.0, None), arm=(0.0, None), iters=0, n=0)
        ok = R.step(num, name, fn)
        R.log[-1]["time_step_ms"] = m.opt.timestep * 1000
        if MONITOR:
            R.log[-1]["every_physics_step"] = {
                "physics_steps": mon["n"], "max_finger_string_force_N": [round(mon["finger"][0], 1), mon["finger"][1]],
                "max_jaw_string_force_N": [round(mon["jaw"][0], 1), mon["jaw"][1]],
                "max_arm_joint_speed_rad_s": [round(mon["arm"][0], 3), mon["arm"][1]], "max_solver_iterations": mon["iters"]}
        R.log[-1]["max_string_frame_overlap_mm_in_step"] = round(-S.max_pen["value"] * 1000, 3)
        R.log[-1]["max_overlap_at"] = S.max_pen
        print("   ", json.dumps(R.log[-1], default=float)[:2500], flush=True)
        if not ok or num == STOP_AFTER:
            break
    out = {"source": str(SRC / "after_A9.pkl"), "fingertip_face_blocks": slim_gripper.PAD_MODEL, "steps": R.log, "robot_contacts": S.robot_hits,
           "string_touches": S.string_hits, "trace": trace, "wall_s": round(time.time() - t0),
           "peak_memory_MB": peak_memory_mb()}
    out.update(EXTRA)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"test_clamp_m07{SUFFIX}.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(RESULTS / f"test_clamp_m07{SUFFIX}_recording.npz", qpos=np.array(S.frames, np.float32),
                        t=np.array(S.frame_times[-len(S.frames):]),
                        marks_t=np.array([x[0] for x in S.phase_marks]), marks_text=np.array([x[1] for x in S.phase_marks]))
    if STEPLOG and steplog:
        np.savez_compressed(RESULTS / f"test_clamp_m07{SUFFIX}_{'_'.join(STEPLOG_STEPS)}_steps.npz", steps=np.array(steplog),
                            columns=np.array(["t", "pad_x", "pad_y", "pad_z", "finger1", "finger2", "finger_string_max_N",
                                              "clamp_N", "solver_iters", "nefc"] + [f"q{k}" for k in range(1, 8)]
                                             + [f"ctrl{k}" for k in range(1, 8)]))
    print("wall", out["wall_s"], "s", flush=True)


if __name__ == "__main__":
    main()
