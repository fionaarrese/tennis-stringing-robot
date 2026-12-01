r"""
six_run_fine.py - the six-main run (six_run.py) continued with the configuration validated in Stage 2 test E
(sixteen_mains/stage2/RESULTS.md, 2026-11-04):
  * string: the last 55 mm at end A in 2.5 mm pieces (22 pieces instead of 11 x 5 mm), the rest 5 mm; same
    material (E, density, friction, contact softness), bending spring E*I / mean piece length, one continuous
    string (test_clamp_m07_finetip.py, unchanged)
  * physics time step 0.5 ms for every step (1 ms was unreliable in every string-handling step)
  * end A into M07 with the clamp-on-M07 method of test_clamp_m07.py (unchanged):
      A10  ONE push into M07-throat, the end passes clamp A's jaws
      A11  clamp A closes on M07, the robot lets go (wide release, lift, watch 2 s)
      A12  regrasp inside, pads 5.5 mm beyond clamp A's jaws (clamp A opens once the robot holds the string)
      A13  pull the string across the racket (M07)
  * all other steps exactly as six_run.py (B4-B16, K6, A17-A25, K11, B17-B25), Wilson's order
Starts from run 10's saved state after A9 (checkpoints/run10_grip41_pull110/after_A9.pkl, read only; steps
B1-B3, A1-A9 of run 10 were done with the 5 mm string at 1 ms). Checkpoints go to checkpoints/run11_finetip/
after every step, plus after_main_<name>.pkl when a main string is finished.

Extra monitoring (per step, over EVERY physics step): largest finger-string and jaw-string contact force, arm
joint speed, solver iterations, wall time, peak memory. A finger-string or jaw-string contact force above
GRIP_CRUSH_N (300 N = 10 x the 30 N grip) on any physics step stops the run (a numerical contact event, as the
hidden 26 kN spike of test E's run M). Same limits as before: 0.625 mm string-frame overlap, grip-crush check,
robot contacts.

    .venv\Scripts\python.exe six_mains\six_run_fine.py --from A10 --to A10          (short checks)
    .venv\Scripts\python.exe six_mains\six_run_fine.py --from A11 --load-dir six_mains\checkpoints\run11_finetip
"""
import os

os.environ.setdefault("SLIM_PADS", "vgroove")
os.environ.setdefault("FINE_PIECES", "11")
os.environ.setdefault("DT_MS", "0.5")

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import test_clamp_m07_finetip as FT  # noqa: E402  (patches the string model: fine end A; builds the 5 mm model S5)
import test_clamp_m07 as T  # noqa: E402
import six_run  # noqa: E402
from six_run import CKPT, GRIP_CRUSH_N, JAW, RESULTS, SixRun  # noqa: E402
import fc_run  # noqa: E402
import slim_gripper  # noqa: E402
import main_string_run as m1  # noqa: E402
from main_string_run import APPROACH_SPEED, CLOSED_PLAN, WALL_CLEAR  # noqa: E402
from ms_core import Failure  # noqa: E402

SRC = CKPT / "run10_grip41_pull110"
OUT = CKPT / "run11_finetip"
TAG = "_run11_finetip"
DT = FT.DT
BEYOND = 0.0055                       # A12: pad centre beyond clamp A's jaws (test_clamp_m07.BEYOND)
assert slim_gripper.PAD_MODEL == "vgroove" and FT.FINE_PIECES == 11 and DT == 0.0005, "not the validated setup"


# ---- loading: a 5 mm checkpoint (run 10) is converted, a fine-tip checkpoint (this run) is loaded as is -------
def load_any(self, path):
    with open(path, "rb") as f:
        n_state = len(pickle.load(f)["state"])
    if n_state == mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION):
        extra = FT._load(self, path)
        self.model.opt.timestep = DT
        self.loaded_from = "fine-tip checkpoint (loaded unchanged)"
    else:
        extra = FT.load_converted(self, path)     # sets the time step
        self.loaded_from = "5 mm checkpoint, converted"
    return extra


fc_run.FCSim.load = load_any


def arc_from_tip(self, p):
    """FCSim.arc_from_tip with arc_window measured along the string (the original counts 5 mm pieces, which
    with the fine end A would search only 55 mm instead of 100 mm). Same result whenever the closest point lies
    inside the shorter window (A12 of test E)."""
    pts = self.string_points()[::-1]
    a, ab = pts[:-1], np.diff(pts, axis=0)
    L = np.linalg.norm(ab, axis=1)
    if self.arc_window is not None:
        n = int(np.searchsorted(np.cumsum(L), self.arc_window)) + 2
        a, ab, L = a[:n], ab[:n], L[:n]
    u = np.clip(np.einsum("ij,ij->i", p - a, ab) / (L * L), 0, 1)
    dist = np.linalg.norm(a + ab * u[:, None] - p, axis=1)
    k = int(np.argmin(dist))
    return float(L[:k].sum() + u[k] * L[k]), float(dist[k])


fc_run.FCSim.arc_from_tip = arc_from_tip


# ---------------------------------------------------------------------------------------------------
class SixRunFine(SixRun):
    STEPS = [(n, {"A10": "end A: ONE push into M07-throat, past clamp A",
                  "A11": "end A: clamp A closes on M07, release",
                  "A12": "end A: regrasp inside, 5.5 mm beyond clamp A"}.get(n, name), "a13_m07" if n == "A13" else fn)
             for n, name, fn in SixRun.STEPS]

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        S, m = self.S, self.S.model
        m.opt.timestep = DT
        self.jaw_mask = np.zeros(m.ngeom, bool)
        self.jaw_mask[list(S.jaw_geom_ids["A"] | S.jaw_geom_ids["B"])] = True
        self.mon = None
        orig, f6 = S.step, np.zeros(6)
        d = S.data

        def step(label):
            orig(label)
            mon = self.mon
            if mon is None:
                return
            n = d.ncon
            if n:
                g = d.contact.geom[:n]
                s1, s2 = S.string_mask[g[:, 0]], S.string_mask[g[:, 1]]
                fs = (S.finger_mask[g[:, 0]] & s2) | (S.finger_mask[g[:, 1]] & s1)
                js = (self.jaw_mask[g[:, 0]] & s2) | (self.jaw_mask[g[:, 1]] & s1)
                for i in np.nonzero(fs | js)[0]:
                    mujoco.mj_contactForce(m, d, int(i), f6)
                    key = "finger" if fs[i] else "jaw"
                    if f6[0] > mon[key][0]:
                        mon[key] = (float(f6[0]), round(d.time, 4))
                    if f6[0] > GRIP_CRUSH_N:
                        raise Failure(f"force spike: {key}-string contact {f6[0]:.0f} N at t = {d.time:.4f} s "
                                      f"(limit {GRIP_CRUSH_N:.0f} N on any physics step), during '{label}'")
            w = float(np.abs(d.qvel[S.arm.dadr]).max())
            if w > mon["arm"][0]:
                mon["arm"] = (w, round(d.time, 4))
            mon["iters"] = max(mon["iters"], int(d.solver_niter[0]))
            mon["n"] += 1

        S.step = step
        save = S.save

        def save_and_mark(path, extra=None):
            save(path, extra)
            num = path.stem.removeprefix("after_")
            if num in self.MAIN_DONE and self.log and self.log[-1]["ok"]:
                shutil.copy(path, path.parent / f"after_main_{self.MAIN_DONE[num]}.pkl")

        S.save = save_and_mark

    # ---- the clamp-on-M07 method (test_clamp_m07.py, unchanged) -----------------------------------------
    def beyond_jaws(self):
        """String end beyond the far end of clamp A's jaws (mm), along M07."""
        self.S.active = "A"
        return float((self.S.tip() - self.S.jaw_center()) @ self.fwd - JAW[1]) * 1000

    def s10(self):
        """test_clamp_m07 A10a: A10's first stroke, then stop with the string still held."""
        S, h, u = self.S, self.head, self.fwd
        r = self.partial
        corr = []
        for _ in range(3):
            off = S.tip() - h["entry"]
            off -= u * (off @ u)
            corr.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < 0.0003:
                break
            self.line(S.pad() - off, CLOSED_PLAN, "insert into M07-throat: aim the end at the hole", APPROACH_SPEED / 2)
            S.wait(0.3, "hold")
        arc0, tip0, pad0 = self.grip_point_arc(), S.tip(), S.pad()
        S.mark("insert into M07-throat: push 1")
        self.line(h["entry"] - u * WALL_CLEAR, CLOSED_PLAN, "insert into M07-throat: push 1", m1.PUSH_SPEED)
        r.update({"aim_offsets_mm": corr, "pad_moved_mm": round(float((S.pad() - pad0) @ u) * 1000, 2),
                  "tip_moved_mm": round(float((S.tip() - tip0) @ u) * 1000, 2),
                  "slip_in_grip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3), "max_bend_deg": S.max_bend_deg(),
                  "tip_inside_racket_mm": round((self.tip_progress() - h["length"]) * 1000, 1),
                  "end_beyond_clamp_jaws_mm": round(self.beyond_jaws(), 1)})
        if S.max_pen["value"] < -0.000625:
            raise Failure(f"push 1: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
        if r["tip_moved_mm"] < 0.6 * r["pad_moved_mm"]:
            raise Failure("push 1: the string does not follow the hand")
        if self.beyond_jaws() < 0:
            raise Failure("push 1: the end has not passed clamp A's jaws")
        return r

    def s11(self):
        self.S.active = "A"
        self.use_clamp, self.keep_clamp = True, False       # release() closes clamp A first
        r = super().s11()
        r["end_beyond_clamp_jaws_mm"] = round(self.beyond_jaws(), 1)
        return r

    def s12(self):
        space = self.beyond_jaws()
        pad_half = 2.5                                       # slim fingertip: 5 mm along the string
        r = {"gripping_space_beyond_jaws_mm": round(space, 1), "pad_centre_beyond_jaws_mm": BEYOND * 1000,
             "planned_gap_pad_to_jaws_mm": round(BEYOND * 1000 - pad_half, 1),
             "planned_string_ahead_of_pad_edge_mm": round(space - BEYOND * 1000 - pad_half, 1)}
        if r["planned_string_ahead_of_pad_edge_mm"] < 1.0:
            raise Failure(f"regrasp beyond the clamp: only {space:.1f} mm of string beyond the jaws "
                          f"(needs {BEYOND * 1000 + pad_half + 1:.1f} mm)")
        old = fc_run.REGRASP_BEYOND_JAW
        fc_run.REGRASP_BEYOND_JAW = BEYOND
        try:
            r.update(self.regrasp_beyond_clamp())
        finally:
            fc_run.REGRASP_BEYOND_JAW = old
        r["clamp_A_open_after_grasp"] = not self.S.closed["A"]
        return r

    def a13_m07(self):
        """test_clamp_m07 A13 (only A13: pull_across_main also serves A22, B13 (via b13), B22)."""
        self.S.active = "A"
        r = self.pull_across_main()
        r["tip_out_of_M07_head_mm"] = round(self.out_of("M07-head") * 1000, 1)
        return r

    # ---- per-step monitoring ------------------------------------------------------------------------------
    def step(self, number, name, fn):
        self.mon = {"finger": (0.0, None), "jaw": (0.0, None), "arm": (0.0, None), "iters": 0, "n": 0}
        t0 = time.time()
        try:
            ok = super().step(number, name, fn)
        finally:
            mon, self.mon = self.mon, None
        e = self.log[-1]
        e["time_step_ms"] = self.S.model.opt.timestep * 1000
        e["wall_seconds_step"] = round(time.time() - t0, 1)
        e["peak_memory_MB"] = T.peak_memory_mb()
        e["every_physics_step"] = {
            "physics_steps": mon["n"], "max_finger_string_force_N": [round(mon["finger"][0], 1), mon["finger"][1]],
            "max_jaw_string_force_N": [round(mon["jaw"][0], 1), mon["jaw"][1]],
            "max_arm_joint_speed_rad_s": [round(mon["arm"][0], 3), mon["arm"][1]], "max_solver_iterations": mon["iters"]}
        print(f"    [{number}] ok={ok} wall {e['wall_seconds_step']} s, mem {e['peak_memory_MB']} MB, "
              f"overlap {round(-self.S.max_pen['value'] * 1000, 3)} mm, monitor {json.dumps(e['every_physics_step'])}",
              flush=True)
        return ok

    def run(self, start="A10", stop="B25", start_state=None):
        return super().run(start, stop, start_state)

    # ---- result files: the recording holds frames of two string models (5 mm before A10, fine tip after) -----
    def finish(self):
        S = self.S
        nq = S.model.nq
        rec = S.recording

        def recording_fine(*dirs):
            qs, old = [], []
            for c in S.chunks:
                p = next((dd / c for dd in dirs if (dd / c).exists()), None)
                q = np.load(p)["qpos"] if p is not None else None
                (qs if q is not None and q.shape[1] == nq else old).append(q if q is not None and q.shape[1] == nq else c)
            if S.frames:
                qs.append(np.array(S.frames, np.float32))
            q = np.concatenate(qs) if qs else np.zeros((0, nq), np.float32)
            self.notes["recording"] = {"fine_tip_frames": len(q), "earlier_5mm_chunks_not_included": old}
            return q, np.array(S.frame_times[-len(q):]) if len(q) else np.zeros(0)

        S.recording = recording_fine
        self.notes["string_model"] = {"conversion_at_A10": FT.CONVERSION, "fine_pieces_at_end_A": 2 * FT.FINE_PIECES,
                                      "fine_piece_mm": 2.5, "other_pieces_mm": 5.0, "time_step_ms": DT * 1000,
                                      "pads": slim_gripper.PAD_MODEL, "source": str(SRC / "after_A9.pkl"),
                                      "peak_memory_MB": T.peak_memory_mb()}
        try:
            return super().finish()
        finally:
            S.recording = rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="A10")
    ap.add_argument("--to", dest="stop", default="B25")
    ap.add_argument("--load-dir", default=str(SRC))
    ap.add_argument("--save-dir", default=str(OUT))
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    t0 = time.time()
    run = SixRunFine(a.load_dir, a.save_dir, a.tag)
    summary = run.run(a.start, a.stop)
    print("loaded:", getattr(run.S, "loaded_from", None), flush=True)
    print(json.dumps(summary, indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB")
