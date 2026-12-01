r"""
rig.py - a physics TEST RIG for the 16-main feasibility tests: the real robot, slim gripper, TF7000 and
racket of four_mains (FCRun / FCSim / FCPlanner, unchanged), with a test string of chosen length whose
start shape is chosen per test. Not part of the stringing run: each test starts from a hand-made
situation (for example "the string end is held in front of M05-throat") instead of the full sequence
before it, so that one difficult motion can be tried in minutes. Everything after the start is physics:
the robot moves the string only by friction in its fingers.

Settings as planned for the 16-main run: Newton solver, noslip 10, 1 ms time step.
"""
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "four_mains"))
import scene_fc  # noqa: E402

scene_fc.NOSLIP_ITERATIONS = 10
import fc_run  # noqa: E402
from fc_run import FCRun  # noqa: E402
from main_string_run import OPEN  # noqa: E402
from ms_core import Failure  # noqa: E402
from string_model import resample, set_string_shape  # noqa: E402

OUT = HERE / "results"
ALL_HOLES = [f"M{k:02d}-{e}" for k in range(1, 17) for e in ("head", "throat")]


class Rig(FCRun):
    def __init__(self, length, tag, anchor_tail=False):
        """anchor_tail: end B's first piece can be held fixed (a weld to the world, switched on by
        anchor_tail_here()): a stand-in for 'the previous main is held by the machine clamp'."""
        scene_fc.L_TOT = length
        build = scene_fc.build_spec

        def build_with_anchor(with_string=True, **kw):
            spec = build(with_string=with_string, **kw)
            if with_string:
                if anchor_tail:
                    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name="rig_anchor", name1="world", name2="string_0",
                                      objtype=mujoco.mjtObj.mjOBJ_BODY, active=False, solref=[0.002, 1])
                # test set-up only: holds the working end still while the drawn start shape settles
                spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name="rig_tiphold", name1="world",
                                  name2=f"string_{scene_fc.n_seg() - 1}", objtype=mujoco.mjtObj.mjOBJ_BODY,
                                  active=False, solref=[0.002, 1])
            return spec

        scene_fc.build_spec = build_with_anchor
        try:
            super().__init__(load_dir=OUT / "ckpt", save_dir=OUT / "ckpt", tag=tag)
        finally:
            scene_fc.build_spec = build
        self.h.update({n: scene_fc.hole_world(n) for n in ALL_HOLES})
        self.tag = tag
        self.t_wall0 = time.time()
        self.partial = {}

    def step(self, number, name, fn):
        """As FCRun.step, plus (2026-11-03) the 0.625 mm string-frame overlap limit over the whole step."""
        def checked():
            r = fn()
            if self.S.max_pen["value"] < -0.000625:
                raise Failure(f"{name}: string-frame overlap {-self.S.max_pen['value'] * 1000:.2f} mm "
                              f"(limit 0.625 mm) at t = {self.S.max_pen.get('t')} s, during '{self.S.max_pen.get('where')}'")
            return r
        return super().step(number, name, checked)

    def lower_clamps(self):
        S = self.S
        for k in "AB":
            name = f"tf7000_clamp{k}_lift"
            S.tf.set_lock(S.data, name, True, scene_fc.LIFT_DOWN)
            S.data.qpos[S.model.jnt_qposadr[S.model.joint(name).id]] = scene_fc.LIFT_DOWN
            S.data.ctrl[S.model.actuator(name).id] = scene_fc.LIFT_DOWN
        guide = "fc_guide_drop"
        S.tf.set_lock(S.data, guide, True, scene_fc.GUIDE_DROP)
        S.data.qpos[S.model.jnt_qposadr[S.model.joint(guide).id]] = scene_fc.GUIDE_DROP
        S.data.ctrl[S.model.actuator(guide).id] = scene_fc.GUIDE_DROP
        mujoco.mj_forward(S.model, S.data)

    def place_string(self, path_tail_to_tip):
        """Lay the string along a polyline from end B (tail) to end A (the working end, 'tip')."""
        pts = resample(np.asarray(path_tail_to_tip, float), scene_fc.SEG)
        n = self.S.n
        if len(pts) < n + 1:
            raise ValueError(f"path too short: {len(pts) - 1} pieces for {n}")
        pts = pts[-(n + 1):]                          # keep the tip end exactly where it was drawn
        set_string_shape(self.S.model, self.S.data, pts)
        self.S.end, self.S.active = "A", "A"
        self.side = "A"

    def anchor_tail_here(self, eq="rig_anchor", body="string_0"):
        """Fix end B's first piece where it lies now; returns the constraint error (m) after switching on."""
        m, d = self.S.model, self.S.data
        e = m.equality(eq).id
        b = m.body(body).id
        m.eq_data[e, :] = 0
        m.eq_data[e, 3:6] = d.xpos[b]               # pose of body 2 (string_0) in body 1 (world)
        m.eq_data[e, 6:10] = d.xquat[b]
        m.eq_data[e, 10] = 1.0
        d.eq_active[e] = 1
        mujoco.mj_forward(m, d)
        rows = [i for i in range(d.nefc) if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and d.efc_id[i] == e]
        return float(np.abs(d.efc_pos[rows]).max())

    def hold_start(self, grip_point, rot):
        """Robot starts with the open fingers around the string at grip_point (test start), then grasps."""
        S, P = self.S, self.P
        self.rot = rot
        self.P.sync(S)
        last = None
        for opening in (OPEN, scene_fc.STRING_R + 0.0004, scene_fc.STRING_R + 0.0002):     # normal opening, else just wider than the string
            for seed in [P.arm.home] + P.arm.seeds:
                # as the reach search: a free pose 80 mm above, then straight down (picks the same arm posture)
                q, pe, ae = P.arm.solve(seed, grip_point + [0, 0, 0.08], rot, iters=600)
                if not P.arm.good(pe, ae) or P.collision(q, opening) is not None:
                    continue
                try:
                    q = P.line(q, grip_point, rot, opening, "start pose")[-1]
                except Failure as e:
                    last = str(e)
                    continue
                last = P.collision(q, opening)
                if last is None:
                    S.set_start(q)
                    S.data.qpos[S.arm.fadr] = opening       # (the model's fingers start closed, inside the string)
                    S.finger_cmd = opening
                    mujoco.mj_forward(S.model, S.data)
                    S.fingers(opening, "open", 0.3, ramp=0.0)
                    # test set-up: the drawn start shape settles for 1 s with the end held still (then let go)
                    e = S.model.equality("rig_tiphold").id
                    self.anchor_tail_here("rig_tiphold", f"string_{S.n - 1}")
                    S.wait(1.0, "start shape settles (end held by the test rig)")
                    S.data.eq_active[e] = 0                 # let go first: a rigidly held end + closing fingers = force spike
                    r = self.grasp("start: close on the string")
                    r["start_finger_opening_mm"] = round(opening * 1000, 2)
                    return r
        raise Failure(f"no collision-free start pose for the hand ({last})")

    def park_start(self, rot):
        """Robot starts 15 cm above the string's working end, open (as the four-main run)."""
        S, P = self.S, self.P
        self.rot = rot
        g0 = S.point_at_distance_from_tip(0.015)
        for seed in [P.arm.home] + P.arm.seeds:
            q, pe, ae = P.arm.solve(seed, g0 + [0, 0, 0.15], rot, iters=600)
            if P.arm.good(pe, ae) and P.collision(q, OPEN) is None:
                S.set_start(q)
                S.data.qpos[S.arm.fadr] = OPEN
                S.finger_cmd = OPEN
                mujoco.mj_forward(S.model, S.data)
                S.fingers(OPEN, "open", 0.3, ramp=0.0)
                return
        raise Failure("no start pose")

    def report(self, name, steps_fn):
        """Run steps_fn() (a list of (name, function)) with the four-main bookkeeping and write a JSON log."""
        ok_all = True
        for i, (sname, fn) in enumerate(steps_fn):
            self.S.new_step_overlap()
            ok = self.step(f"T{i + 1}", sname, fn)
            self.log[-1]["max_string_frame_overlap_mm_in_step"] = round(-self.S.max_pen["value"] * 1000, 3)
            print("        " + json.dumps({k: v for k, v in self.log[-1].items() if k not in ("strokes", "pull_log", "chunks")},
                                          default=float)[:900], flush=True)
            if not ok:
                ok_all = False
                break
        S = self.S
        out = {"test": name, "all_steps_ok": ok_all, "simulated_s": round(S.data.time, 1),
               "wall_s": round(time.time() - self.t_wall0, 1),
               "wall_s_per_simulated_s": round((time.time() - self.t_wall0) / max(S.data.time, 1e-6), 1),
               "string_m": round(S.length, 3),
               "deepest_string_frame_overlap_mm": round(-S.deepest_overlap()["value"] * 1000, 3),
               "deepest_overlap_where": S.deepest_overlap(),
               "robot_contacts_with_racket_machine_tray_or_floor": S.robot_hits,
               "robot_touches_of_the_string_away_from_its_grip": S.string_hits,
               "unstable": S.unstable, "steps": self.log}
        OUT.mkdir(exist_ok=True)
        (OUT / f"{self.tag}.json").write_text(json.dumps(out, indent=1, default=float))
        q = np.array(S.frames, np.float32)
        np.savez_compressed(OUT / f"{self.tag}_recording.npz", qpos=q, t=np.array(S.frame_times[-len(q):]),
                            marks_t=np.array([m[0] for m in S.phase_marks]),
                            marks_text=np.array([m[1] for m in S.phase_marks]))
        print(json.dumps({k: v for k, v in out.items() if k != "steps"}, default=float, indent=1), flush=True)
        return out
