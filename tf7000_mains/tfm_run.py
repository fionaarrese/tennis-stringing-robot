"""
tfm_run.py - milestone 2 (M08 then M07 with one continuous string) repeated on the TF7000.

    .venv\\Scripts\\python.exe tf7000_mains\\tfm_run.py              (whole sequence, 16 steps)
    .venv\\Scripts\\python.exe tf7000_mains\\tfm_run.py --from 9     (continue from the saved state after step 8)

The 16 steps, the IK, the collision-aware planner and the physics execution are milestone 2's version 2
(two_mains/two_mains_run.py, tm_core.py, main_string/ms_core.py), used unchanged. This file only:
  * builds the planning and physics models from scene_tfm.py (TF7000, racket at 270 deg, string plane
    1.045 m, robot on its pedestal); every hole position is read from the new scene;
  * replaces the temporary clamp of milestone 2 by TF7000 clamp A (same open/close/force logic);
  * makes the planner check the robot against every machine part (cradle, 6 supports, both clamps,
    tension head, body) with the machine in its real state (turntable 270 deg, clamps at their spots);
  * counts robot contacts with the machine and the pedestal as collisions, and records the deepest
    string-machine overlap (e.g. string pressed into a clamp jaw) next to the string-frame overlap;
  * converts milestone 2's loop / frame measurements, which were written in the old world frame.
The pull speed of step 13 is 5 mm/s, as in milestone 2 version 2.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))
import scene_tfm  # noqa: E402  (sets up the paths and the clamp spots)

import ms_core  # noqa: E402
import tm_core  # noqa: E402
import two_mains_run as tm  # noqa: E402
from main_string_run import CLOSED_PLAN, OPEN  # noqa: E402,F401
from scene_main import hole_world as m2_hole_world  # noqa: E402
from scene_tfm import ZR, hole_world, machine_state, to_m2_frame  # noqa: E402
from tf7000 import JAW  # noqa: E402

RESULTS, CKPT = HERE / "results", HERE / "checkpoints"
tm_core.build_spec = scene_tfm.build_spec          # the milestone-2 classes now build the TF7000 scene
tm.RESULTS = RESULTS                               # (milestone-2 files are never written)
PULL_SPEED_M07 = 0.005


class TFPlanner(tm_core.Planner):
    def __init__(self):
        super().__init__()
        d = mujoco.MjData(self.model)
        machine_state(self.model, d)
        self.template = d.qpos.copy()               # machine joints as they really are

    def collision(self, q, finger):
        m, d = self.model, self.cdata
        d.qpos[:] = self.template
        d.qpos[self.arm.qadr] = q
        d.qpos[self.arm.fadr] = finger
        mujoco.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = b1 in self.robot, b2 in self.robot
            if r1 and r2:
                return f"robot hits itself ({m.body(b1).name} / {m.body(b2).name})"
            if r1 or r2:
                other = c.geom2 if r1 else c.geom1
                part = m.body(b1 if r1 else b2).name
                if other == self.floor:
                    if self.base not in (b1, b2):
                        return f"{part} hits the floor"
                    continue
                name = m.geom(other).name
                what = ("racket frame" if name.startswith("racket_col_") else
                        "string feeder" if name.startswith("feeder") else
                        f"TF7000 part {name[7:]}" if name.startswith("tf7000_") else name)
                return f"{part.replace('_', ' ')} hits the {what}"
        return None


class TFSim(tm_core.Sim):
    def __init__(self):
        # tm_core.Sim.__init__ without its lookup of the old temporary clamp (replaced below by TF7000 clamp A)
        self.segs = np.array(scene_tfm.piece_lengths())
        self.n = len(self.segs)
        self.length = float(self.segs.sum())
        self.model = scene_tfm.build_spec(segs=list(self.segs)).compile()
        m = self.model
        self.data = mujoco.MjData(m)
        mujoco.mj_forward(m, self.data)
        self.arm = ms_core.Arm(m)
        self.act = np.array([m.actuator(f"actuator{i}").id for i in range(1, 9)])
        link0 = m.body("link0").id
        self.robot = {b for b in range(m.nbody) if m.body_rootid[b] == link0}
        self.base = link0
        self.string_bodies = [m.body(f"string_{i}").id for i in range(self.n)]
        self.string_geoms = {m.geom(f"string_g{i}").id for i in range(self.n)}
        self.racket_geoms = {g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col_")}
        self.feeder_geoms = {g for g in range(m.ngeom) if m.geom(g).name.startswith("feeder_wall")}
        self.clamp_closed = False
        self.grip_force = 30.0
        self.grip_track = None
        self.finger_geoms = {"left": {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("left_finger").id},
                             "right": {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("right_finger").id}}
        self.floor = m.geom("floor").id
        self.tip_site = m.site("string_tip").id
        self.frames, self.frame_times, self.phase_marks = [], [], []
        self.next_frame = 0.0
        self.robot_hits, self.events = [], []
        self.q_cmd, self.finger_cmd = None, 0.0
        self.max_pen = {"value": 0.0, "where": None}
        self.unstable = False
        self.robot_mask = np.zeros(m.nbody, bool)
        self.robot_mask[list(self.robot)] = True
        self.string_mask = np.zeros(m.ngeom, bool)
        self.string_mask[list(self.string_geoms)] = True
        self.racket_mask = np.zeros(m.ngeom, bool)
        self.racket_mask[list(self.racket_geoms)] = True
        self.tf = machine_state(m, self.data)
        machine = {g for g in range(m.ngeom) if (m.geom(g).name.startswith("tf7000_") or m.geom(g).name == "robot_pedestal")
                   and (m.geom_contype[g] or m.geom_conaffinity[g])}
        self.feeder_geoms |= machine                 # robot touching any of these = collision
        self.machine_mask = np.zeros(m.ngeom, bool)
        self.machine_mask[[g for g in machine if m.geom(g).name.startswith("tf7000_")]] = True
        self.clamp_act = [m.actuator(f"tf7000_clampA_jaw{k}").id for k in (0, 1)]
        self.jaw_geoms = {m.geom(f"tf7000_clampA_jaw{k}").id for k in (0, 1)}
        self.jaw_bodies = [m.body(f"tf7000_clampA_jaw{k}").id for k in (0, 1)]
        self.max_pen_machine = {"value": 0.0, "where": None}

    def _check_contacts(self, label):
        m, d = self.model, self.data
        if d.ncon == 0:
            return
        g = d.contact.geom[:d.ncon]
        b = m.geom_bodyid[g]
        r = self.robot_mask[b]
        hit = r[:, 0] ^ r[:, 1]
        if not hit.any():
            return
        for k in np.nonzero(hit)[0]:
            other = g[k, 1] if r[k, 0] else g[k, 0]
            if other in self.racket_geoms or other in self.feeder_geoms or (other == self.floor and self.base not in b[k]):
                what = "racket" if other in self.racket_geoms else (m.geom(other).name or "floor")
                text = f"{m.body(b[k, 0] if r[k, 0] else b[k, 1]).name} touches the {what}"
                if not self.robot_hits or self.robot_hits[-1]["what"] != text:
                    self.robot_hits.append({"what": text, "during": label, "t": round(d.time, 3)})

    def _check_penetration(self, label):
        super()._check_penetration(label)
        m, d = self.model, self.data
        if d.ncon == 0:
            return
        g = d.contact.geom[:d.ncon]
        sm = (self.string_mask[g[:, 0]] & self.machine_mask[g[:, 1]]) | (self.string_mask[g[:, 1]] & self.machine_mask[g[:, 0]])
        if sm.any():
            dist = d.contact.dist[:d.ncon][sm]
            k = int(np.argmin(dist))
            if dist[k] < self.max_pen_machine["value"]:
                gg = g[sm][k]
                self.max_pen_machine = {"value": float(dist[k]), "where": label, "t": round(d.time, 3),
                                        "part": m.geom(gg[1] if self.string_mask[gg[0]] else gg[0]).name}

    def clamp_string_force(self):
        m, d = self.model, self.data
        f, tot = np.zeros(6), 0.0
        for i, c in enumerate(d.contact[:d.ncon]):
            if (c.geom1 in self.jaw_geoms and c.geom2 in self.string_geoms) or (c.geom2 in self.jaw_geoms and c.geom1 in self.string_geoms):
                mujoco.mj_contactForce(m, d, i, f)
                tot += f[0]
        return round(tot / 2, 1)

    def jaw_center(self):
        return (self.data.xpos[self.jaw_bodies[0]] + self.data.xpos[self.jaw_bodies[1]]) / 2

    def save(self, path, extra=None):
        extra = dict(extra or {}, max_pen_machine=self.max_pen_machine)
        super().save(path, extra)

    def load(self, path):
        extra = super().load(path)
        self.max_pen_machine = extra.get("max_pen_machine", self.max_pen_machine)
        return extra


class Run(tm.Run):
    def __init__(self, grip=30.0, load_dir=CKPT, save_dir=CKPT, tag=""):
        self.P, self.S = TFPlanner(), TFSim()
        self.grip = grip
        self.load_dir, self.save_dir, self.tag = Path(load_dir), Path(save_dir), tag
        self.regrip_mid = False
        self.pull_speed = PULL_SPEED_M07
        self.h = {n: hole_world(n) for n in ("M08-head", "M08-throat", "M07-throat", "M07-head")}
        self.use("M08-head", "M08-throat")
        self.log, self.grasp_count, self.notes = [], 0, {}
        self.use_clamp = False
        self.keep_clamp = False

    # milestone-2 measurements written in the old world frame: map the string into that frame
    def loop_info(self):
        S = self.S
        pts = to_m2_frame(S.string_points())
        a8 = S.length - S.arc_from_tip(self.h["M08-throat"]["entry"])[0]
        a7 = S.length - S.arc_from_tip(self.h["M07-throat"]["entry"])[0]
        cum = np.concatenate([[0], np.cumsum(S.segs)])
        sel = pts[(cum >= min(a8, a7) - 1e-9) & (cum <= max(a8, a7) + 1e-9)]
        face_y = (m2_hole_world("M08-throat")["entry"][1] + m2_hole_world("M07-throat")["entry"][1]) / 2
        if len(sel) == 0:
            return {"loop_length_mm": round((a7 - a8) * 1000, 1)}
        return {"loop_length_mm": round((a7 - a8) * 1000, 1),
                "loop_reaches_out_mm": round(float(face_y - sel[:, 1].min()) * 1000, 1),
                "loop_highest_above_racket_plane_mm": round(float(sel[:, 2].max() - 0.55) * 1000, 1)}

    def inside_frame_samples(self):
        pts = to_m2_frame(self.S.string_points())
        holes = [m2_hole_world(f"M{n:02d}-throat") for n in (6, 7, 8, 9, 10)]
        n_in = 0
        for a, b in zip(pts[:-1], pts[1:]):
            if max(a[1], b[1]) < -0.180 or min(a[1], b[1]) > -0.160 or min(abs(a[0]), abs(b[0])) > 0.04:
                continue
            for t in np.linspace(0, 1, 11):
                p = a + (b - a) * t
                lo = -0.1758 if abs(p[0]) < 0.011 else -0.1747
                hi = -0.1636 if abs(p[0]) < 0.011 else -0.1624
                if lo + 0.0003 < p[1] < hi - 0.0003 and abs(p[2] - 0.55) < 0.0103:
                    if not any(abs(p[0] - h["entry"][0]) < 0.002 and abs(p[2] - 0.55) < 0.002 for h in holes):
                        n_in += 1
        return n_in

    def s11(self):
        r = super().s11()
        r["clamp"] = "TF7000 clamp A"
        return r

    def s12(self):
        c, d = self.S.jaw_center(), self.h["M07-throat"]["dir"]
        r = self.grasp_string_near(c + d * (JAW[1] + 0.0055), "regrasp inside, beyond clamp A")
        r["tip_ahead_of_fingers_mm"] = round(self.grip_point_arc() * 1000, 1)
        return r

    def s16(self):
        r = super().s16()
        r["clamp"] = "TF7000 clamp A"
        r["turntable_angle_deg"] = round(self.S.tf.angle(self.S.data), 4)
        return r

    def finish(self):
        summary = super().finish()
        S = self.S
        summary["deepest_string_machine_overlap"] = {**S.max_pen_machine, "value_mm": round(-S.max_pen_machine["value"] * 1000, 3)}
        summary["setup"] = {"machine": "TF7000 (stringing_machine/)", "turntable_deg": scene_tfm.ANGLE,
                            "string_plane_height_m": round(ZR, 3), "robot_base": list(scene_tfm.ROBOT_BASE),
                            "clamp": "TF7000 clamp A on M07, 11 mm inside the throat"}
        for old, new in (("two_mains_log", "tfm_log"), ("two_mains_recording", "tfm_recording")):
            ext = ".json" if old.endswith("log") else ".npz"
            src = RESULTS / f"{old}{self.tag}{ext}"
            if src.exists():
                shutil.move(src, RESULTS / f"{new}{self.tag}{ext}")
        f = RESULTS / f"tfm_log{self.tag}.json"
        data = json.loads(f.read_text())
        data["summary"] = summary
        f.write_text(json.dumps(data, indent=1, default=float))
        return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--to", dest="stop", type=int, default=16)
    ap.add_argument("--load-dir", default=str(CKPT))
    ap.add_argument("--save-dir", default=str(CKPT))
    ap.add_argument("--tag", default="")
    ap.add_argument("--snug-grip-mm", type=float, default=20.0,
                    help="step 15: grip M08 this far (+ 4 mm wall clearance) inside the throat hole (milestone 2: 20)")
    a = ap.parse_args()
    tm.SNUG_GRIP_FROM_WALL = a.snug_grip_mm / 1000
    t0 = time.time()
    run = Run(30.0, a.load_dir, a.save_dir, a.tag)
    summary = run.run(a.start, a.stop)
    print(json.dumps(summary, indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s")
