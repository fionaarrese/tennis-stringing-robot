"""
fc_run.py - the four central mains of the Wilson Blade 98 16x19 (M08, M07, M09, M10) on the TF7000,
with ONE continuous 1.82 m string whose both ends are simulated.

    .venv\\Scripts\\python.exe four_mains\\fc_run.py                 (whole sequence)
    .venv\\Scripts\\python.exe four_mains\\fc_run.py --from B5       (continue from the state saved after the step before B5)

Wilson's instructions (racket_v3/reference/wilson_blade98_16x19_2019.pdf): "Start mains at head", the two
arrows on the two centre mains at the head, mains skip 8H/8T, tie off mains at 5H. So the string is used
from its middle: end A goes in at M08-head (1H left), end B at M09-head (1H right); each end then strings
its own side outward: A: M08 (H->T), around the throat bridge, M07 (T->H), ...; B: M09 (H->T), M10 (T->H), ...

Order in this simulation (the step names say which end the robot works with):
  B1-B3   end B into M09-head; TF7000 clamp B holds it (both ends must go into the head first, and end B
          must stay put while end A pulls string past it)
  A1-A16  end A: M08 then M07 -- the 16 steps of milestone 2 (two_mains_run.py / tf7000_mains), unchanged
          (G after A3: the start guide drops away once both ends are in the head)
  B4-B16  end B: M09 then M10 -- the same steps mirrored to the other side; clamp B moves to M10 (C, after B4);
          step B15 takes the slack out of the second throat loop AND the head link by drawing M10 toward the
          head (the slack leaves through M10-head, end B's free end)
A real stringer alternates sides while tensioning (M08, M09, M07, M10, ...). Without tension the order
only changes when each piece of string slides, not the path the string ends up in (see README).

Everything is physics: the string is one object; the robot moves it only by friction in its fingers;
nothing is teleported or created. Each grasp is planned from where the string really is (ideal camera).
Every robot motion is planned with IK + collision checks against the racket, the TF7000 (in its current
state: clamp positions are re-read before every plan), the tray and the start guide, then executed in
physics, where touching anything (including another part of the string) is recorded.
"""
import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scene_fc  # noqa: E402  (paths)

import ms_core  # noqa: E402
import tfm_run  # noqa: E402   (milestone 2 on the TF7000: its Run/Sim/Planner are reused)
import two_mains_run as tm  # noqa: E402
import main_string_run as m1  # noqa: E402
from main_string_run import (APPROACH_SPEED, CLOSED_PLAN, FIRST_GRIP_FROM_TIP, INSIDE_EXPOSED, OPEN,  # noqa: E402
                             OUTSIDE_TARGET, PULL_SPEED, WALL_CLEAR)
from ms_core import Failure, pinch_rot  # noqa: E402
from scene_fc import hole_world  # noqa: E402
from tf7000 import JAW  # noqa: E402

scene_fc.park_clamps()                 # (tfm_run's scene sets milestone 2's clamp spots on import)
RESULTS, CKPT = HERE / "results", HERE / "checkpoints"
tm.RESULTS = RESULTS
tm.SNUG_GRIP_FROM_WALL = 0.035         # milestone 2 on the TF7000, final version (--snug-grip-mm 35)
HOLES8 = ["M07-head", "M07-throat", "M08-throat", "M08-head", "M09-head", "M09-throat", "M10-throat", "M10-head"]
A15_PULL_UP_DEG = 10.0                 # A15: pull direction above the horizontal (attempt 4: 35 deg as step A8 lifted
                                       # ~0.9 m of the head link into a 10 cm high arch, where B4 grasped it by mistake)
A15_SNUG_FORCE = 1.0                   # A15: stop pulling at 1 N (at 1.3 N, loop 46 mm, a string piece slipped into a
                                       # seam of the frame's collision shape at M08-throat: 2.8 mm overlap, try 8)
B_INSIDE_PAST_CLAMP = 0.015            # B10: push until the tip is this far past clamp B's jaws
WIDE_OPEN = scene_fc.STRING_R + 0.005  # A11/B11: fingers open this wide (each) before lifting away (see README)
REGRASP_BEYOND_JAW = 0.0055           # B4/B12: finger pads this far beyond the clamp jaws' end (--regrasp-beyond-mm).
                                       # With noslip, 5.5 mm (finger edge 3 mm from the jaw) crushed the string
                                       # against clamp B's jaw in B4 (results/review_2026-11-01.md)
GRIP_AWAY_PIECES = 6                   # finger contact > 30 mm (along the string) from the grip = "other string"


# =====================================================================================================
class FCPlanner(tfm_run.TFPlanner):
    """The milestone-2 planner (IK + collision checks every 1-2 mm) in this folder's scene, plus:
      * machine joints (clamp positions, lifts, start guide) are copied from physics before every plan;
      * the STRING as an obstacle: for moves with open fingers, short capsules (10 mm long, string radius
        + 1.5 mm margin) are laid along the string where it really is in physics, except within
        STRING_FREE_RADIUS of where the fingers start and end (where they are meant to be beside the
        string). Attempt 4: a joint-space move planned without the string swept the hand through the
        M08 string and flung it out of its holes. Moves that hold the string are planned without it
        (the held string moves with the hand)."""
    STRING_FREE_RADIUS = 0.020

    def __init__(self):
        spec = scene_fc.build_spec(with_string=False)
        m0 = spec.compile()
        link0 = m0.body("link0").id
        robot_names = {m0.body(b).name for b in range(m0.nbody) if m0.body_rootid[b] == link0}
        others = [m0.body(b).name for b in range(m0.nbody) if m0.body(b).name not in robot_names]
        holder = spec.worldbody.add_body(name="plan_strings")
        self.ncap = scene_fc.n_seg() // 2
        for k in range(self.ncap):
            holder.add_geom(name=f"plan_str{k}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=[0, 0, -5.0],
                            size=[scene_fc.STRING_R + 0.0015, scene_fc.SEG, 0], contype=1, conaffinity=1,
                            rgba=[1, 0.5, 0.8, 0.3])
        for name in others:
            spec.add_exclude(bodyname1="plan_strings", bodyname2=name or "world")
        self.model = spec.compile()
        m = self.model
        self.arm = ms_core.Arm(m)
        self.cdata = mujoco.MjData(m)
        self.robot = {b for b in range(m.nbody) if m.body_rootid[b] == m.body("link0").id}
        self.base = m.body("link0").id
        self.floor = m.geom("floor").id
        d = mujoco.MjData(m)
        scene_fc.machine_state(m, d)
        self.template = d.qpos.copy()
        self.mjoints = [(m.jnt_qposadr[j], m.joint(j).name) for j in range(m.njnt)
                        if m.joint(j).name.startswith(("tf7000_", "fc_"))]
        self.caps = np.array([m.geom(f"plan_str{k}").id for k in range(self.ncap)])
        self.strings_on = 0

    def sync(self, sim, free_near=None):
        """Machine joints as they are in physics now; the string as an obstacle if free_near is a list of
        points (string within STRING_FREE_RADIUS of them is left out), else no string."""
        for adr, name in self.mjoints:
            self.template[adr] = sim.data.qpos[sim.model.jnt_qposadr[sim.model.joint(name).id]]
        m = self.model
        m.geom_pos[self.caps] = [0, 0, -5.0]
        self.strings_on = 0
        if free_near is None:
            return
        pts = sim.string_points("A")
        a, b = pts[0:-2:2], pts[2::2]
        c = (a + b) / 2
        keep = np.ones(len(c), bool)
        for q in free_near:
            keep &= np.linalg.norm(c - np.asarray(q), axis=1) > self.STRING_FREE_RADIUS
        for k in np.nonzero(keep)[0][:self.ncap]:
            g = self.caps[k]
            m.geom_pos[g] = c[k]
            quat = np.zeros(4)
            v = b[k] - a[k]
            mujoco.mju_quatZ2Vec(quat, v / np.linalg.norm(v))
            m.geom_quat[g] = quat
            self.strings_on += 1

    def joint_path(self, q0, q1, finger):
        """Milestone 1's joint-space path, checked every 0.004 rad (about 3 mm at the hand) when the string
        is an obstacle (milestone 1: every 0.02 rad, up to ~16 mm at the hand - a 4 mm string fits between)."""
        step = 0.004 if self.strings_on else ms_core.JOINT_STEP
        n = max(2, int(math.ceil(np.max(np.abs(q1 - q0)) / step)) + 1)
        qs = [q0 + (q1 - q0) * u for u in np.linspace(0, 1, n)]
        for q in qs:
            hit = self.collision(q, finger)
            if hit:
                return None, hit
        return qs[::max(1, int(round(ms_core.JOINT_STEP / step)))] + ([qs[-1]] if (n - 1) % 5 else []), None

    def collision(self, q, finger):
        hit = super().collision(q, finger)
        if hit:
            hit = (hit.replace("fc_tray_top", "string tray").replace("fc_tray_body", "string tray")
                   .replace("fc_shelf_top", "low shelf").replace("fc_guide_wall", "start guide wall ")
                   .replace("plan_str", "string (piece pair ") )
        return hit


# =====================================================================================================
class FCSim(tfm_run.TFSim):
    """Physics with the 1.82 m string. `end` = which string end the robot is working with: all the
    milestone-1/2 string measurements ('tip', 'distance from the tip', ...) then refer to that end."""

    def __init__(self):
        self.n = scene_fc.n_seg()
        self.segs = np.full(self.n, scene_fc.SEG)
        self.length = float(self.segs.sum())
        self.model = scene_fc.build_spec().compile()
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
        self.grip_force, self.grip_track = 30.0, None
        self.finger_geoms = {"left": {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("left_finger").id},
                             "right": {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("right_finger").id}}
        self.floor = m.geom("floor").id
        self.tip_site, self.tail_site = m.site("string_tip").id, m.site("string_tail").id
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
        self.tf = scene_fc.machine_state(m, self.data)
        obstacles = {g for g in range(m.ngeom) if (m.geom(g).name.startswith(("tf7000_", "fc_tray_top", "fc_tray_body", "fc_shelf_top", "fc_guide_wall"))
                                                   or m.geom(g).name == "robot_pedestal")
                     and (m.geom_contype[g] or m.geom_conaffinity[g])}
        self.feeder_geoms = obstacles               # robot touching any of these = collision (as milestone 2)
        self.machine_mask = np.zeros(m.ngeom, bool)
        self.machine_mask[[g for g in obstacles if m.geom(g).name.startswith("tf7000_")]] = True
        self.jaw_act = {k: [m.actuator(f"tf7000_clamp{k}_jaw{j}").id for j in (0, 1)] for k in "AB"}
        self.jaw_geom_ids = {k: {m.geom(f"tf7000_clamp{k}_jaw{j}").id for j in (0, 1)} for k in "AB"}
        self.jaw_body_ids = {k: [m.body(f"tf7000_clamp{k}_jaw{j}").id for j in (0, 1)] for k in "AB"}
        self.closed = {"A": False, "B": False}
        self.active = "A"
        self.end = "A"
        self.max_pen_machine = {"value": 0.0, "where": None}
        # robot vs string bookkeeping
        self.finger_mask = np.zeros(m.ngeom, bool)
        self.finger_mask[list(self.finger_geoms["left"] | self.finger_geoms["right"])] = True
        self.robot_geom_mask = self.robot_mask[m.geom_bodyid]
        self.piece_of_geom = np.full(m.ngeom, -1)
        for i in range(self.n):
            self.piece_of_geom[m.geom(f"string_g{i}").id] = i
        self.string_hits = []
        self.chunks = []
        self.max_pen_total = {"value": 0.0, "where": None}    # deepest over the whole run (max_pen: this step)

    # ---- which clamp / which end ----------------------------------------------------------------------
    @property
    def clamp_act(self):
        return self.jaw_act[self.active]

    @property
    def jaw_geoms(self):
        return self.jaw_geom_ids[self.active]

    @property
    def jaw_bodies(self):
        return self.jaw_body_ids[self.active]

    @property
    def clamp_closed(self):
        return self.closed[self.active]

    @clamp_closed.setter
    def clamp_closed(self, v):
        self.closed[self.active] = bool(v)

    def string_points(self, end=None):
        d = self.data
        pts = d.xpos[self.string_bodies] - d.xmat[self.string_bodies].reshape(-1, 3, 3)[:, :, 2] * (scene_fc.SEG / 2)
        pts = np.vstack([pts, d.site_xpos[self.tip_site]])
        return pts if (end or self.end) == "A" else pts[::-1].copy()

    def tip(self):
        return self.data.site_xpos[self.tip_site if self.end == "A" else self.tail_site].copy()

    def tip_dir(self):
        if self.end == "A":
            return self.data.xmat[self.string_bodies[-1]].reshape(3, 3)[:, 2].copy()
        return -self.data.xmat[self.string_bodies[0]].reshape(3, 3)[:, 2].copy()

    arc_window = None          # if set (m): only the string within this distance of the working end is searched

    def arc_from_tip(self, p):
        """Vectorized version of milestone 1's arc_from_tip (same result); see arc_window."""
        pts = self.string_points()[::-1]
        if self.arc_window is not None:
            pts = pts[:int(self.arc_window / scene_fc.SEG) + 2]
        a, ab = pts[:-1], np.diff(pts, axis=0)
        L = np.linalg.norm(ab, axis=1)
        u = np.clip(np.einsum("ij,ij->i", p - a, ab) / (L * L), 0, 1)
        dist = np.linalg.norm(a + ab * u[:, None] - p, axis=1)
        k = int(np.argmin(dist))
        return float(L[:k].sum() + u[k] * L[k]), float(dist[k])

    def point_at_distance_from_tip(self, s):
        pts = self.string_points()[::-1]
        L = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(L)])
        k = min(int(np.searchsorted(cum, s, side="right")) - 1, len(L) - 1)
        if k < 0:
            return pts[0].copy()
        return pts[k] + (pts[k + 1] - pts[k]) * (s - cum[k]) / L[k]

    def arc_from_A(self, p):
        """(distance along the string from end A, distance of p from the string) - independent of `end`."""
        e, self.end = self.end, "A"
        try:
            return self.arc_from_tip(p)
        finally:
            self.end = e

    # ---- robot touching other parts of the string -----------------------------------------------------
    def _check_strings(self, label):
        m, d = self.model, self.data
        if d.ncon == 0:
            return
        g = d.contact.geom[:d.ncon]
        rs = (self.robot_geom_mask[g[:, 0]] & self.string_mask[g[:, 1]]) | (self.robot_geom_mask[g[:, 1]] & self.string_mask[g[:, 0]])
        if not rs.any():
            return
        pad = self.data.site_xpos[self.arm.site]
        dist = np.linalg.norm(d.xpos[self.string_bodies] - pad, axis=1)
        grip = int(np.argmin(dist))
        for k in np.nonzero(rs)[0]:
            rg = g[k, 0] if self.robot_geom_mask[g[k, 0]] else g[k, 1]
            sg = g[k, 1] if rg == g[k, 0] else g[k, 0]
            piece = int(self.piece_of_geom[sg])
            if self.finger_mask[rg] and abs(piece - grip) <= GRIP_AWAY_PIECES and dist[grip] < 0.01:
                continue
            text = (f"{m.body(m.geom_bodyid[rg]).name} touches the string {piece * 5} mm from end B "
                    f"({'finger, away from its grip' if self.finger_mask[rg] else 'robot body'})")
            last = self.string_hits[-1] if self.string_hits else None
            if last is None or last["during"] != label or last["part"] != m.body(m.geom_bodyid[rg]).name:
                self.string_hits.append({"what": text, "part": m.body(m.geom_bodyid[rg]).name, "during": label,
                                         "t": round(d.time, 3), "piece": piece})

    def step(self, label):
        super().step(label)
        if self._k % 10 == 0:
            self._check_strings(label)

    # ---- machine actions (the robot holds still meanwhile) --------------------------------------------
    def move_joint(self, name, goal, duration, label, lock=True):
        """Unlock a machine joint, move its servo smoothly (min-jerk) to `goal`, lock it there."""
        m, d = self.model, self.data
        a = m.actuator(name).id
        start = float(d.qpos[m.jnt_qposadr[m.joint(name).id]])
        self.tf.set_lock(d, name, False)
        t0 = d.time
        while d.time - t0 < duration + 0.3:
            u = min(1.0, (d.time - t0) / duration)
            s = u ** 3 * (10 - 15 * u + 6 * u * u)
            d.ctrl[a] = start + (goal - start) * s
            d.ctrl[self.act[:7]] = self.q_cmd
            self.step(label)
        if lock:
            self.tf.set_lock(d, name, True, goal)

    # ---- checkpoints: the recording is written in chunks (low RAM, no repeated copies) ---------------
    def save(self, path, extra=None):
        m, d = self.model, self.data
        if self.frames:
            chunk = path.parent / f"frames_{path.stem}.npz"
            np.savez_compressed(chunk, qpos=np.array(self.frames, np.float32), t=np.array(self.frame_times[-len(self.frames):]))
            self.chunks.append(chunk.name)
            self.frames = []
        size = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION)
        state = np.zeros(size)
        mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        keep = {k: getattr(self, k) for k in ("frame_times", "phase_marks", "next_frame", "robot_hits", "events", "q_cmd",
                                              "finger_cmd", "max_pen", "closed", "active", "end", "grip_force",
                                              "max_pen_machine", "string_hits", "chunks", "_k", "max_pen_total")}
        keep["eq_data"] = m.eq_data.copy()
        keep["ctrl"] = d.ctrl.copy()
        with open(path, "wb") as f:
            pickle.dump({"state": state, "keep": keep, "extra": extra}, f)

    def load(self, path):
        with open(path, "rb") as f:
            c = pickle.load(f)
        m, d = self.model, self.data
        k = c["keep"]
        m.eq_data[:] = k.pop("eq_data")
        mujoco.mj_setState(m, d, c["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
        d.ctrl[:] = k.pop("ctrl")
        mujoco.mj_forward(m, d)
        for key, v in k.items():
            setattr(self, key, v)
        self.frames = []
        self.model.actuator_forcerange[self.act[7]] = [-2 * self.grip_force, 2 * self.grip_force]
        return c["extra"]

    def new_step_overlap(self):
        """Overlap checks are per step: fold this step's deepest overlap into the run total, then reset."""
        if self.max_pen["value"] < self.max_pen_total["value"]:
            self.max_pen_total = dict(self.max_pen)
        self.max_pen = {"value": 0.0, "where": None}

    def deepest_overlap(self):
        return self.max_pen if self.max_pen["value"] < self.max_pen_total["value"] else self.max_pen_total

    def recording(self, *dirs):
        qs = [np.load(next(dd / c for dd in dirs if (dd / c).exists()))["qpos"] for c in self.chunks]
        if self.frames:
            qs.append(np.array(self.frames, np.float32))
        return np.concatenate(qs), np.array(self.frame_times)


# =====================================================================================================
class FCRun(tfm_run.Run):
    def __init__(self, load_dir=CKPT, save_dir=CKPT, tag=""):
        self.P, self.S = FCPlanner(), FCSim()
        self.grip = 30.0
        self.load_dir, self.save_dir, self.tag = Path(load_dir), Path(save_dir), tag
        self.regrip_mid = False
        self.pull_speed = tfm_run.PULL_SPEED_M07
        self.h = {n: hole_world(n) for n in HOLES8}
        self.log, self.grasp_count, self.notes = [], 0, {}
        self.flags = {"A": {"use_clamp": False, "keep_clamp": False}, "B": {"use_clamp": False, "keep_clamp": False}}
        self.clamp_of = {"A": "A", "B": "B"}      # which TF7000 clamp serves which string end (swapped in step C)
        self.side = None
        self.set_side("B")

    # ---- side (end A or end B) -------------------------------------------------------------------------
    def set_side(self, side):
        if self.side is not None:
            self.flags[self.side] = {"use_clamp": self.use_clamp, "keep_clamp": self.keep_clamp}
        self.side = side
        self.S.end, self.S.active = side, self.clamp_of[side]
        self.use_clamp, self.keep_clamp = self.flags[side]["use_clamp"], self.flags[side]["keep_clamp"]
        if side == "A":
            self.use("M08-head", "M08-throat")
        else:
            self.use("M09-head", "M09-throat")

    # ---- motions: re-read the machine state before planning ------------------------------------------
    def _sync(self, target, finger):
        """Open fingers: plan with the string as an obstacle (except near the start and the target)."""
        free = [self.S.pad(), np.asarray(target)] if finger >= OPEN - 1e-9 else None
        self.P.sync(self.S, free)

    def line(self, target, finger, label, speed):
        self._sync(target, finger)
        return super().line(target, finger, label, speed)

    def goto(self, target, finger, label):
        self._sync(target, finger)
        return super().goto(target, finger, label)

    def pose_path(self, waypoints, finger, label, speed):
        self.P.sync(self.S)
        return super().pose_path(waypoints, finger, label, speed)

    # ---- measurements --------------------------------------------------------------------------------
    def loop_info(self):
        if self.side == "A":
            return super().loop_info()
        return self.throat_loop("M09", "M10")

    def throat_loop(self, c, o):
        """String between {c}-throat and {o}-throat outside the throat bridge (world frame)."""
        S = self.S
        hc, ho = self.h[f"{c}-throat"], self.h[f"{o}-throat"]
        return self._outside_loop(hc, ho)

    def head_link(self):
        """The string between M08-head and M09-head outside the head (the middle of the string)."""
        return self._outside_loop(self.h["M08-head"], self.h["M09-head"])

    def _outside_loop(self, h1, h2):
        S = self.S
        a1, d1 = S.arc_from_A(h1["entry"])
        a2, d2 = S.arc_from_A(h2["entry"])
        pts = S.string_points("A")[::-1]                   # from end A, like arc_from_A
        cum = np.arange(len(pts)) * scene_fc.SEG
        lo, hi = min(a1, a2), max(a1, a2)
        sel = pts[(cum >= lo - 1e-9) & (cum <= hi + 1e-9)]
        out = -h1["dir"]
        face = (h1["entry"] + h2["entry"]) / 2
        r = {"length_mm": round((hi - lo) * 1000, 1)}
        if len(sel):
            r["reaches_out_mm"] = round(float(((sel - face) @ out).max()) * 1000, 1)
            r["highest_above_string_plane_mm"] = round(float(sel[:, 2].max() - scene_fc.ZR) * 1000, 1)
        if max(d1, d2) > 0.003:
            r["note"] = "the string is not at both hole entries"
        return r

    def all_loops(self):
        return {"throat_loop_M08_M07": self.throat_loop("M08", "M07"), "head_link_M08_M09": self.head_link(),
                "throat_loop_M09_M10": self.throat_loop("M09", "M10")}

    def hole_order(self, names=None):
        out = {}
        for n in names or HOLES8:
            h = self.h[n]
            s, dist = self.S.arc_from_A((h["entry"] + h["exit"]) / 2)
            out[n] = round(s * 1000, 1) if dist < 0.0025 else None
        return out

    # ---- extra steps -----------------------------------------------------------------------------------
    def g_drop_guide(self):
        S = self.S
        S.mark("start guide drops into the tray")
        S.move_joint("fc_guide_drop", scene_fc.GUIDE_DROP, 1.0, "start guide drops into the tray")
        S.wait(0.5, "start guide down")
        return {"guide_height_mm": round(float(S.data.qpos[S.model.jnt_qposadr[S.model.joint("fc_guide_drop").id]]) * 1000, 2),
                "head_link": self.head_link()}

    def move_clamp(self, key, spot, hole, rail_s=3.0, center_on_string=False):
        """An OPEN clamp is lowered under the string bed, moved to `spot` (racket x, y) and raised again."""
        S = self.S
        x, y = spot
        S.mark(f"clamp {key} moves to {hole[:3]} (lowered under the strings)")
        S.move_joint(f"tf7000_clamp{key}_lift", scene_fc.LIFT_DOWN, 0.8, f"clamp {key}: lower")
        S.move_joint(f"tf7000_clamp{key}_cross", y, 1.5, f"clamp {key}: across to {hole[:3]}")
        S.move_joint(f"tf7000_clamp{key}_rail", x, rail_s, f"clamp {key}: along the racket")
        extra = {}
        if center_on_string:
            # like a stringer, centre the jaws on the string where it really lies (closing on a string 1.2 mm
            # off centre pushed it sideways into the hole edge: 0.86 mm overlap, first try of the new A15)
            m, d = S.model, S.data
            jc = (d.xpos[S.jaw_body_ids[key][0]] + d.xpos[S.jaw_body_ids[key][1]]) / 2
            pts = S.string_points("A")
            near = pts[int(np.argmin(np.linalg.norm(pts[:, :2] - jc[:2], axis=1)))]
            j = m.joint(f"tf7000_clamp{key}_cross")
            axis = d.xmat[m.jnt_bodyid[j.id]].reshape(3, 3) @ m.jnt_axis[j.id]
            shift = float((near - jc)[:2] @ axis[:2])
            extra[f"clamp_{key}_shifted_onto_the_string_mm"] = round(shift * 1000, 2)
            S.move_joint(f"tf7000_clamp{key}_cross", y + shift, 0.5, f"clamp {key}: centre on the string")
        S.move_joint(f"tf7000_clamp{key}_lift", 0.0, 0.8, f"clamp {key}: raise around {hole[:3]}")
        jc = (S.data.xpos[S.jaw_body_ids[key][0]] + S.data.xpos[S.jaw_body_ids[key][1]]) / 2
        h = self.h[hole]
        off = jc - h["exit"]
        return {f"clamp_{key}_jaw_center_from_{hole}_inner_end_mm": round(float(off @ h["dir"]) * 1000, 1),
                f"clamp_{key}_jaw_center_off_{hole[:3]}_axis_mm":
                    round(float(np.linalg.norm(off - h["dir"] * (off @ h["dir"]))) * 1000, 2),
                f"clamp_{key}_touched_string_or_frame": self._clamp_contacts(key), **extra}

    def c_move_clamp_b(self):
        """The two clamps change jobs, so that end B gets a clamp 11 mm inside M10-throat, like milestone 2
        (with clamp B 60 mm inside M10, the first try of B10 failed: the end had not reached that clamp
        when the robot let go between pushes, and the loop sprang 47 mm of string back out of M10). Both
        clamp bases slide on the same rail, so they can never pass each other; the swap avoids that:
          1 clamp B (open) goes from M09 at the head onto M07, 60 mm inside the throat, centred on the
            string, and closes: it now holds end A's side;
          2 clamp A opens (M07 stays held by clamp B), slides sideways under the strings to M10, 11 mm
            inside the throat (open): it now serves end B (B10-B15)."""
        S = self.S
        r = {}
        S.active = "B"
        r.update(self.move_clamp("B", scene_fc._clamp_spot("M07-throat", scene_fc.CLAMP_B_M07_FROM_WALL), "M07-throat",
                                 center_on_string=True))
        S.clamp(True, "clamp B closes on M07")
        r["clamp_B_squeeze_on_M07_N"] = S.clamp_string_force()
        S.active = "A"
        S.clamp(False, "clamp A opens (M07 is held by clamp B)")
        r.update(self.move_clamp("A", scene_fc._clamp_spot("M10-throat", scene_fc.CLAMP_A_M10_FROM_WALL), "M10-throat"))
        self.clamp_of = {"A": "B", "B": "A"}
        S.active = "A"
        self.use_clamp, self.keep_clamp = True, False
        return r

    def _clamp_contacts(self, key):
        m, d = self.S.model, self.S.data
        names = set()
        for c in d.contact[:d.ncon]:
            for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if m.geom(g).name.startswith(f"tf7000_clamp{key}") and (o in self.S.string_geoms or o in self.S.racket_geoms):
                    names.add(m.geom(o).name.split("_")[0])
        return sorted(names)

    def _release_wide_and_lift(self):
        """Release, move the open hand 10 mm back along the string (away from the frame: opening wide right at
        the frame made a finger touch the throat bridge), open the fingers wide, then lift: lifting with the fingers only 1.5 mm from the
        string dragged the loop string up against the outer edge of the throat hole (first run: 0.64 mm
        string-frame overlap during the lift in A11; milestone 2 on the TF7000 had 0.574 mm there)."""
        self.release("release")
        self.line(self.S.pad() - self.fwd * 0.010, OPEN, "move back from the frame along the string (open)",
                  APPROACH_SPEED)
        self.S.fingers(WIDE_OPEN, "open the fingers wide", 0.4)
        self.line(self.S.pad() + [0, 0, 0.05], WIDE_OPEN, "lift", APPROACH_SPEED)
        self.S.fingers(OPEN, "fingers back to the normal opening", 0.3)

    def lift_away(self, dz, label="lift away"):
        """Straight lift (shorter if the arm cannot reach that high: after A15 it is stretched out beyond
        the head). Attempt 4 used a joint-space move over the racket instead; planned without the string,
        it swept the hand through the M08 string. Now no swing: if no lift is possible, stay."""
        for h in (dz, dz / 2, dz / 4):
            try:
                self.line(self.S.pad() + [0, 0, h], OPEN, label, APPROACH_SPEED)
                return f"straight, {h * 1000:.0f} mm"
            except Failure:
                continue
        return "no lift possible: the hand stays where it is (already clear of the string)"

    def s16(self):
        """Milestone 2's step 16 (release and check both mains) with lift_away()."""
        self.release("final release")
        lift = self.lift_away(0.08)
        self.S.wait(2.0, "string left alone")
        missing = [n for n, v in self.hole_order(HOLES8[:4]).items() if v is None]
        if missing:
            raise Failure(f"the string no longer runs through {', '.join(missing)}")
        return {"tip_out_of_M07_head_mm": round(self.tip_past_throat_outside() * 1000, 1),
                "max_offset_from_hole_axis_mm": {n: self.through(n) for n in HOLES8[:4]},
                "hole_positions_along_string_from_end_A_mm": self.hole_order(HOLES8[:4]),
                "loop": self.loop_info(), "string_inside_frame_samples": self.inside_frame_samples(),
                "max_bend_deg": self.S.max_bend_deg(), "clamp_closed": self.S.clamp_closed,
                "clamp_squeeze_N": self.S.clamp_string_force(), "clamp": "TF7000 clamp A",
                "turntable_angle_deg": round(self.S.tf.angle(self.S.data), 4), "lift": lift}

    def s11(self):
        """Milestone 2's step 11 (clamp A holds M07, the robot lets go) with the wide release."""
        self._release_wide_and_lift()
        p0 = self.tip_progress()
        self.S.wait(tm.STAY_WAIT, "string left alone")
        return {"tip_moved_back_while_released_mm": round((p0 - self.tip_progress()) * 1000, 2),
                "clamp_squeeze_N": self.S.clamp_string_force(), "clamp": "TF7000 clamp A",
                "tip_inside_racket_mm": round((self.tip_progress() - self.head["length"]) * 1000, 1),
                "string_in_M07_throat_max_offset_mm": self.through("M07-throat"), "loop": self.loop_info(),
                "release": "fingers opened wide before lifting"}

    def draw_toward_head(self, main, r, max_grips=4, stop_force=None):
        """Milestone 2's loop-tightening draw, on main `main` (M07 or M10) toward its head end: grip it
        inside the racket just beyond the active clamp (flat pad face, string first put on the hole axis),
        draw at 5 mm/s in 10 / 2 mm increments, stop at 2 N or when the loops stop getting shorter. The
        slack leaves through the head hole of `main`, where the string's free end is. The active clamp is
        open while drawing; if another grip is needed it closes on `main` in between."""
        S = self.S
        ht, hh = self.h[f"{main}-throat"], self.h[f"{main}-head"]
        toward = ht["dir"]
        self.rot = pinch_rot(toward)
        rows, grips = [], []
        stop = None
        S.start_grip_track(toward)
        try:
            for g_i in range(max_grips):
                label = f"grasp {main} inside, beyond the clamp"
                on = self._clamp_on(main)
                anchor = S.jaw_center() if on else ht["exit"] + toward * 0.011
                s_g, _ = S.arc_from_tip(anchor + toward * (JAW[1] + 0.0055 + 0.004))
                gpt = S.point_at_distance_from_tip(s_g) + [0, 0, tm.FLAT_GRIP_OFFSET]
                self.goto(gpt + [0, 0, 0.06], OPEN, label + ": move above the string")
                self.line(gpt, OPEN, label + ": fingers down beside the string", APPROACH_SPEED)
                g = self.grasp(label + ": close")
                if on and S.clamp_closed:
                    S.clamp(False, "clamp opens")
                p = S.pad()
                on_axis = ht["exit"] + toward * float((p - ht["exit"]) @ toward) + [0, 0, tm.FLAT_GRIP_OFFSET]
                grips.append({"grip_force_N": g["finger_force_N"],
                              f"grip_off_{main}_axis_before_mm": round(float(np.linalg.norm(p - on_axis)) * 1000, 2)})
                self.line(on_axis, CLOSED_PLAN, f"bring the {main} string onto its hole axis", APPROACH_SPEED / 2)
                if g_i == 0 and getattr(self, "_before_draw", None):
                    r.update(self._before_draw())
                pad0, arc0 = S.pad(), self.grip_point_arc()
                head0 = S.arc_from_A(hh["entry"])[0]
                while True:
                    lp = self.all_loops()
                    tot = sum(v["length_mm"] for v in lp.values())
                    f = float(S.grip_detail()["pull"] @ toward)
                    rows.append({"grip": g_i + 1, "drawn_mm": round(float((S.pad() - pad0) @ toward) * 1000, 1),
                                 "pull_force_N": round(f, 2), **{k: v["length_mm"] for k, v in lp.items()}, "_tot": tot})
                    if f >= (stop_force or tm.SNUG_FORCE):
                        stop = f"pull force reached {stop_force or tm.SNUG_FORCE} N"
                        break
                    if len(rows) > 5 and rows[-6]["grip"] == g_i + 1 and rows[-6]["_tot"] - tot < 0.5:
                        stop = "the loops stopped getting shorter"
                        break
                    room = float((hh["exit"] - S.pad()) @ toward) - WALL_CLEAR - 0.02
                    if room < 0.003:
                        break
                    stepl = 0.010 if tot > 2 * tm.SNUG_FINE_BELOW else 0.002
                    self.line(S.pad() + toward * min(stepl, room), CLOSED_PLAN,
                              f"draw {main} toward the head: slack out", tm.SNUG_SPEED)
                    if min(S.finger_string_contacts().values()) < m1.MIN_GRIP_N:
                        raise Failure("snug: lost the grip")
                    if S.max_pen["value"] < -0.000625:
                        raise Failure(f"snug: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
                grips[-1]["slip_in_grip_mm"] = round(abs(self.grip_point_arc() - arc0) * 1000, 2)
                grips[-1][f"string_drawn_out_through_{main}_head_mm"] = round(abs(S.arc_from_A(hh["entry"])[0] - head0) * 1000, 1)
                if stop:
                    break
                if self._clamp_on(main):
                    S.clamp(True, f"clamp closes on {main}")
                self.release("release to grip again farther back")
                self.line(S.pad() + [0, 0, 0.03], OPEN, "lift", APPROACH_SPEED)
            else:
                raise Failure(f"snug: the loops were still not snug after {max_grips} grips")
        finally:
            for x in rows:
                x.pop("_tot", None)
            r["pull_log"] = rows[::max(1, len(rows) // 25)] + rows[-3:]
            r["grips"] = grips
            r["grip_during_pull"] = S.stop_grip_track()
        r["stopped_because"] = stop
        r["loops_snug_held"] = self.all_loops()
        return stop

    def _clamp_on(self, main):
        """Is the active clamp's jaw pair on this main (within 2 mm of its line)?"""
        h = self.h[f"{main}-throat"]
        off = self.S.jaw_center() - h["exit"]
        return float(np.linalg.norm(off - h["dir"] * (off @ h["dir"]))) < 0.002

    def _relax_and_leave(self, r):
        S = self.S
        S.wait(1.0, "hold the snug loops")
        S.set_grip_force(tm.RELAX_FORCE, "relax the grip slowly", ramp=tm.RELAX_TIME)
        S.wait(0.5, "relax the grip slowly")
        self.release("release")
        S.set_grip_force(self.grip, "fingers open", ramp=0.1)
        self.line(S.pad() + [0, 0, 0.05], OPEN, "lift away", APPROACH_SPEED)
        S.wait(2.0, "string left alone")
        r["after_release"] = self.all_loops()

    def s15(self):
        """End A's loop around the throat bridge (M08-throat -> M07-throat): take the slack out.
        Milestone 2 (clamp A holds M07) drew M08 back toward M08-head from INSIDE the racket, pushing the
        slack out through M08-head into its free feeder. Here M08-head leads to the rest of the string
        (the loop on the tray) and the pushed string did not come out: an untensioned 0.3 m span of string
        buckles under about 0.05 N, and the M08 string rose into a 10 cm arc and, when the grip relaxed,
        sprang back into the frame wall between M08- and M09-throat (first run, 1.18 mm overlap). Moving
        clamp A onto M08 instead failed twice (see README). So here the robot PULLS instead of pushing:
        clamp A keeps holding M07; the robot grips the string 35 mm outside M08-head (where end A was first grasped; gripping 18 mm out levered it into the hole edge: 0.73 mm)
        and pulls it out of the head, outward and 10 deg upward (just enough for the fingertips to clear the
        tray), slowly (5 mm/s), until the
        pull force reaches 1 N or the loop stops getting shorter; M08 is under tension the whole time.
        The slack joins the loop of string on the tray (end B uses it later). Then milestone 2's slow
        release (grip force down over 3 s)."""
        S = self.S
        r = self.partial
        self.release("release the M07 string (clamp A holds M07)")
        self.line(S.pad() + [0, 0, 0.05], OPEN, "lift", APPROACH_SPEED)
        r["loop_before"] = self.loop_info()
        r["tip_out_of_M07_head_after_release_mm"] = round(self.tip_past_throat_outside() * 1000, 1)
        self.keep_clamp = True
        self.use("M08-head", "M08-throat")
        h8 = self.head
        out = -self.fwd
        up = math.radians(A15_PULL_UP_DEG)
        pull_dir = out * math.cos(up) + np.array([0, 0, math.sin(up)])
        g = self.grasp_string_near(h8["entry"] + out * (WALL_CLEAR + 0.031), "grasp the string 35 mm outside M08-head")
        r["grip_force_N"] = g["finger_force_N"]
        m8, pad0, arc0 = self.material_at("M08-throat"), S.pad(), self.grip_point_arc()
        S.start_grip_track(pull_dir)
        rows = []
        try:
            while True:
                li = self.loop_info()
                f = float(S.grip_detail()["pull"] @ pull_dir)
                rows.append({"pulled_mm": round(float(np.linalg.norm(S.pad() - pad0)) * 1000, 1), "pull_force_N": round(f, 2),
                             "loop_length_mm": li["loop_length_mm"], "loop_reaches_out_mm": li.get("loop_reaches_out_mm")})
                if f >= A15_SNUG_FORCE:
                    r["stopped_because"] = f"pull force reached {A15_SNUG_FORCE} N"
                    break
                if len(rows) > 5 and rows[-6]["loop_length_mm"] - li["loop_length_mm"] < 0.5:
                    r["stopped_because"] = "the loop stopped getting shorter"
                    break
                if np.linalg.norm(S.pad() - pad0) > 0.20:
                    raise Failure("snug the loop: pulled 200 mm and the loop is still not snug")
                stepl = 0.010 if li["loop_length_mm"] > tm.SNUG_FINE_BELOW else 0.002
                self.line(S.pad() + pull_dir * stepl, CLOSED_PLAN, "pull M08 out of the head: loop slack out", tm.SNUG_SPEED)
                if min(S.finger_string_contacts().values()) < m1.MIN_GRIP_N:
                    raise Failure("snug the loop: lost the grip")
                if S.max_pen["value"] < -0.000625:
                    raise Failure(f"snug the loop: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
        finally:
            r["pull_log"] = rows[::max(1, len(rows) // 25)] + rows[-3:]
            r["grip_during_pull"] = S.stop_grip_track()
        r["string_drawn_through_M08_throat_toward_the_head_mm"] = round(abs(self.material_at("M08-throat") - m8) * 1000, 1)
        r["slip_in_grip_mm"] = round(abs(self.grip_point_arc() - arc0) * 1000, 2)
        r["loop_snug_held"] = self.loop_info()
        S.wait(1.0, "hold the snug loop")
        m8h, loop_h = self.material_at("M08-throat"), self.loop_info()
        S.set_grip_force(tm.RELAX_FORCE, "relax the grip slowly", ramp=tm.RELAX_TIME)
        S.wait(0.5, "relax the grip slowly")
        self.release("release")
        S.set_grip_force(self.grip, "fingers open", ramp=0.1)
        self.line(S.pad() + [0, 0, 0.05], OPEN, "lift away", APPROACH_SPEED)
        S.wait(2.0, "string left alone")
        after = self.loop_info()
        r["after_release"] = {"loop": after, "loop_grew_back_mm": round(after["loop_length_mm"] - loop_h["loop_length_mm"], 1)}
        self.use("M07-throat", "M07-head")
        self.rot = pinch_rot(-self.fwd)            # the hand stays turned as it is (it pulled toward -M07 direction)
        r["tip_out_of_M07_head_mm"] = round(self.tip_past_throat_outside() * 1000, 1)
        return r

    # ---- end B: milestone-2 steps mirrored to M09 / M10 -------------------------------------------------
    def b1(self):
        self.set_side("B")
        return self.s1()

    def b2(self):
        return self.s2()

    def b3(self):
        """Clamp B closes on the string inside M09-head, then the robot lets go (as A11 with clamp A)."""
        self.use_clamp = True
        r = self.s3()
        r["clamp_B_squeeze_N"] = self.S.clamp_string_force()
        r["tip_inside_racket_mm"] = round((self.tip_progress() - self.head["length"]) * 1000, 1)
        self.keep_clamp = True                 # clamp B holds end B while the robot strings M08 and M07
        return r

    def to_A(self):
        self.set_side("A")
        return None

    def b4(self):
        self.set_side("B")
        self.keep_clamp = False
        c, d = self.S.jaw_center(), self.h["M09-head"]["dir"]
        self.S.arc_window = 0.08                 # only end B's own string (attempt 4 grasped another part)
        try:
            r = self.grasp_string_near(c + d * (JAW[1] + REGRASP_BEYOND_JAW), "regrasp inside, beyond clamp B")
        finally:
            self.S.arc_window = None
        r["tip_ahead_of_fingers_mm"] = round(self.grip_point_arc() * 1000, 1)
        r["clamp_B_open"] = not self.S.clamp_closed
        return r

    def b5(self):
        sp, self.pull_speed = self.pull_speed, PULL_SPEED          # as A5 (20 mm/s)
        m8 = self.material_at("M08-head")
        try:
            r = self.pull_across("pull across M09")
        finally:
            self.pull_speed = sp
        r["A_string_slid_through_M08_head_mm"] = round((self.material_at("M08-head") - m8) * 1000, 1)
        r["head_link"] = self.head_link()
        return r

    def b6(self):
        return self.s6()

    def b7(self):
        r = self.s7()
        r["head_link"] = self.head_link()
        return r

    def b8(self):
        """As A8: pull more string out of M09-throat for the loop around the throat bridge."""
        S = self.S
        self.use("M09-head", "M09-throat")
        want = self.throat["entry"] + self.fwd * (WALL_CLEAR + 0.002)
        r = self.grasp_string_near(want, "grasp the tip outside the throat")
        m09_0, tip0 = self.material_at("M09-head"), S.tip()
        a0 = self.grip_point_arc()
        S.mark("pull string out of M09-throat")
        self.line(S.pad() + self.fwd * tm.PULL_OUT_FLAT, CLOSED_PLAN, "pull string out of M09-throat", PULL_SPEED)
        slip_a = abs(self.grip_point_arc() - a0)
        self.release("release to regrip")
        self.line(S.pad() + [0, 0, 0.03], OPEN, "lift", APPROACH_SPEED)
        g = self.grasp_string_near(S.point_at_distance_from_tip(tm.M07_GRIP), "regrip farther from the tip")
        up = math.radians(tm.PULL_OUT_UP_DEG)
        d = self.fwd * math.cos(up) + np.array([0, 0, math.sin(up)])
        a1 = self.grip_point_arc()
        self.line(S.pad() + d * tm.PULL_OUT_UP, CLOSED_PLAN, "pull string out of M09-throat (up)", PULL_SPEED)
        r.update({"grip_point_from_tip_mm": round(a0 * 1000, 1),
                  "pulled_mm": round(float(np.linalg.norm(S.tip() - tip0)) * 1000, 1),
                  "slip_in_grip_mm": round((slip_a + abs(self.grip_point_arc() - a1)) * 1000, 3),
                  "string_slid_into_M09_head_mm": round((self.material_at("M09-head") - m09_0) * 1000, 1),
                  "string_out_of_M09_throat_mm": round(S.arc_from_tip(self.throat["entry"])[0] * 1000, 1),
                  "max_bend_deg": S.max_bend_deg(), "head_link": self.head_link(),
                  "regrip_point_from_tip_mm": round(a1 * 1000, 1), "regrip_force_N": g["finger_force_N"]})
        return r

    def b9(self):
        """As A9: carry the tip around (hand turns 180 deg) to just outside M10-throat, pointing into it."""
        S = self.S
        h10 = self.h["M10-throat"]
        fwd10 = h10["dir"]
        lead = self.grip_point_arc()
        pre = h10["entry"] - fwd10 * (lead + tm.PRE_GAP)
        S.mark("carry the tip around the frame")
        self.use("M10-throat", "M10-head")
        self.goto(pre + np.array([0, 0, 0.05]), CLOSED_PLAN, "carry the tip around (hand turns 180 deg)")
        self.line(pre, CLOSED_PLAN, "lower the tip in front of M10-throat", APPROACH_SPEED)
        S.wait(0.5, "hold in front of M10-throat")
        corrections = []
        for _ in range(2):
            off = S.tip() - h10["entry"]
            off -= fwd10 * (off @ fwd10)
            corrections.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < 0.0003:
                break
            self.line(S.pad() - off, CLOSED_PLAN, "aim the tip at the hole", APPROACH_SPEED)
            S.wait(0.3, "hold in front of M10-throat")
        tip = S.tip()
        axis_off = tip - h10["entry"]
        axis_off -= fwd10 * (axis_off @ fwd10)
        return {"grip_point_from_tip_mm": round(lead * 1000, 1), "aim_offsets_before_correction_mm": corrections,
                "tip_in_front_of_hole_mm": round(float((h10["entry"] - tip) @ fwd10) * 1000, 1),
                "tip_off_hole_axis_mm": round(float(np.linalg.norm(axis_off)) * 1000, 2),
                "tip_direction_vs_hole_deg": round(math.degrees(math.acos(np.clip(S.tip_dir() @ fwd10, -1, 1))), 1),
                "loop": self.loop_info(), "max_bend_deg": S.max_bend_deg(),
                "string_inside_frame_samples": self.inside_frame_samples()}

    def b10(self):
        """As A10, but clamp B sits farther in (60 mm): push until the tip is 15 mm past its jaws."""
        S = self.S
        self.use_clamp = True
        jc = S.jaw_center()
        past = float((jc - self.head["exit"]) @ self.fwd) + JAW[1] + B_INSIDE_PAST_CLAMP
        target = self.head["length"] + past
        strokes = self.push_until_on_axis(self.head, target, "insert into M10-throat")
        return {"strokes": strokes, "tip_inside_racket_mm": round((self.tip_progress() - self.head["length"]) * 1000, 1),
                "clamp_B_jaws_from_inner_wall_mm": round(float((jc - self.head["exit"]) @ self.fwd) * 1000, 1),
                "loop": self.loop_info()}

    def push_until_on_axis(self, h, target_progress, label, max_strokes=10):
        """Milestone 1's push strokes (push - release - slide back open - regrasp), with milestone 2's
        step-14 fix after every regrasp: the gripped string is first moved onto the hole axis, and the
        push runs along the axis (attempt 4: regrasped 4 mm above the axis, push 2 drove the string into
        the outer edge of M10-throat, 2.5 mm overlap)."""
        S, u = self.S, h["dir"]
        limit = h["entry"] - u * WALL_CLEAR
        strokes = self.partial.setdefault("strokes", [])
        for k in range(max_strokes):
            p = S.pad()
            on_axis = h["entry"] + u * float((p - h["entry"]) @ u)
            off = float(np.linalg.norm(p - on_axis))
            if off > 0.0003:
                self.line(on_axis, CLOSED_PLAN, f"{label}: string onto the hole axis", APPROACH_SPEED / 2)
            arc0, tip0, pad0 = self.grip_point_arc(), S.tip(), S.pad()
            pen0 = S.max_pen["value"]
            S.mark(f"{label}: push {k + 1}")
            self.line(limit, CLOSED_PLAN, f"{label}: push {k + 1}", m1.PUSH_SPEED)
            st = {"grip_off_axis_before_mm": round(off * 1000, 2),
                  "pad_moved_mm": round(float((S.pad() - pad0) @ u) * 1000, 2),
                  "tip_moved_mm": round(float((S.tip() - tip0) @ u) * 1000, 2),
                  "slip_in_grip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3), "max_bend_deg": S.max_bend_deg()}
            strokes.append(st)
            if S.max_pen["value"] < min(pen0, -0.000625):          # a new, significant overlap during this push
                raise Failure(f"{label}: push {k + 1}: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
            if self.tip_progress() >= target_progress - 0.001:
                return strokes
            tip_before = S.tip()
            self.release(f"{label}: release")
            self.line(S.pad() - u * m1.SLIDE_BACK, OPEN, f"{label}: slide back along the string (open)", APPROACH_SPEED)
            g = self.grasp(f"{label}: regrasp")
            st["string_moved_while_not_held_mm"] = round(float((S.tip() - tip_before) @ u) * 1000, 2)
            st["regrasp_force_N"] = g["finger_force_N"]
        raise Failure(f"{label}: target not reached after {max_strokes} pushes")

    def b11(self):
        self._release_wide_and_lift()
        p0 = self.tip_progress()
        self.S.wait(tm.STAY_WAIT, "string left alone")
        return {"tip_moved_back_while_released_mm": round((p0 - self.tip_progress()) * 1000, 2),
                "clamp_squeeze_N": self.S.clamp_string_force(), "clamp": f"TF7000 clamp {self.S.active}",
                "tip_inside_racket_mm": round((self.tip_progress() - self.head["length"]) * 1000, 1),
                "string_in_M10_throat_max_offset_mm": self.through("M10-throat"), "loop": self.loop_info()}

    def b12(self):
        c, d = self.S.jaw_center(), self.h["M10-throat"]["dir"]
        self.S.arc_window = 0.1                 # only end B's own string (attempt 4 grasped another part)
        try:
            r = self.grasp_string_near(c + d * (JAW[1] + REGRASP_BEYOND_JAW), "regrasp inside, beyond the clamp")
        finally:
            self.S.arc_window = None
        r["tip_ahead_of_fingers_mm"] = round(self.grip_point_arc() * 1000, 1)
        return r

    def b13(self):
        m9 = self.material_at("M09-head")
        m8 = self.material_at("M08-head")
        r = self.s13()
        r["string_slid_into_M09_head_mm"] = round((self.material_at("M09-head") - m9) * 1000, 1)
        r["A_string_slid_through_M08_head_mm"] = round((self.material_at("M08-head") - m8) * 1000, 1)
        r["head_link"] = self.head_link()
        return r

    def b14(self):
        """As A14. The regrasps search only the 120 mm of string next to end B (attempt 2: a regrasp near
        M10-head picked up the M09 string, 10.7 mm away, which was nearer than the sagging end)."""
        self.S.arc_window = 0.12
        try:
            r = self.s14()
        finally:
            self.S.arc_window = None
        r["head_link"] = self.head_link()
        return r

    def b15(self):
        """Take the slack out of the second throat loop (M09-throat -> M10-throat) and of the head link
        (M08-head -> M09-head). End B is the free end, outside M10-head, so the slack leaves there: clamp A
        holds M08 (end A's side), the robot draws M10 toward M10-head with milestone 2's slow force-limited
        draw (clamp B open while drawing), then clamp B closes on M10 and holds the snug loops, and the
        grip is released slowly."""
        S = self.S
        r = self.partial
        self.release("release the M10 string (clamp B holds M10)")
        self.line(S.pad() + [0, 0, 0.05], OPEN, "lift", APPROACH_SPEED)
        r["loops_before"] = self.all_loops()
        r["tip_out_of_M10_head_after_release_mm"] = round(self.tip_past_throat_outside() * 1000, 1)
        # stop at 1 N, as A15 (attempt 4: at 1.8 N, with the head link caught at ~195 mm, the second throat
        # loop was pulled down to 55 mm and cut 1.3 mm into the edge of M09-throat)
        self.draw_toward_head("M10", r, max_grips=6, stop_force=A15_SNUG_FORCE)
        S.clamp(True, "clamp closes on M10")
        self.keep_clamp = True
        self._relax_and_leave(r)
        r["clamp_squeeze_on_M10_N"] = S.clamp_string_force()
        self.use("M10-throat", "M10-head")
        return r

    def b16(self):
        self.release("final release")
        self.lift_away(0.08)
        self.S.wait(2.0, "string left alone")
        S = self.S
        missing = [n for n, v in self.hole_order().items() if v is None]
        if missing:
            raise Failure(f"the string does not run through {', '.join(missing)}")
        S.end = "A"
        tipA = float((S.tip() - self.h["M07-head"]["entry"]) @ -self.h["M07-head"]["dir"])
        S.end = "B"
        tipB = float((S.tip() - self.h["M10-head"]["entry"]) @ -self.h["M10-head"]["dir"])
        clamp = {}
        for k in "AB":
            S.active = k
            clamp[k] = {"closed": S.clamp_closed, "squeeze_N": S.clamp_string_force()}
        S.active = "B"
        return {"end_A_out_of_M07_head_mm": round(tipA * 1000, 1), "end_B_out_of_M10_head_mm": round(tipB * 1000, 1),
                "max_offset_from_hole_axis_mm": {n: self.through(n) for n in HOLES8},
                "hole_positions_along_string_from_end_A_mm": self.hole_order(),
                "loops": self.all_loops(), "string_inside_frame_samples_throat_bridge": self.inside_frame_samples(),
                "max_bend_deg": S.max_bend_deg(), "clamps": clamp,
                "turntable_angle_deg": round(S.tf.angle(S.data), 4)}

    # ---- sequence ------------------------------------------------------------------------------------
    STEPS = ([("B1", "end B: grasp the string outside, 15 mm from end B", "b1"),
              ("B2", "end B: insert it through M09-head", "b2"),
              ("B3", "end B: clamp B closes in M09, release", "b3")] +
             [(f"A{n}", f"end A: {name}", fn) for n, name, fn in tm.Run.STEPS[:3]] +
             [("G", "start guide drops away (both ends are in the head)", "g_drop_guide")] +
             [(f"A{n}", f"end A: {name}", fn) for n, name, fn in tm.Run.STEPS[3:]] +
             [("B4", "end B: regrasp inside, beyond clamp B (clamp B opens)", "b4"),
              ("C", "clamps change jobs: B onto M07, A to M10 (throat)", "c_move_clamp_b"),
              ("B5", "end B: pull the string across the racket (M09)", "b5"),
              ("B6", "end B: insert it through M09-throat", "b6"),
              ("B7", "end B: release and check M09", "b7"),
              ("B8", "end B: pull more string out of M09-throat (slack for the loop)", "b8"),
              ("B9", "end B: carry it around the frame to M10-throat", "b9"),
              ("B10", "end B: insert it through M10-throat, past the clamp", "b10"),
              ("B11", "end B: release (clamp A holds M10)", "b11"),
              ("B12", "end B: regrasp inside, beyond the clamp", "b12"),
              ("B13", "end B: pull the string across the racket (M10)", "b13"),
              ("B14", "end B: insert it through M10-head", "b14"),
              ("B15", "take the slack out of the 2nd throat loop and the head link", "b15"),
              ("B16", "release and check the four mains", "b16")])

    def start_pose(self):
        self.set_side("B")
        super().start_pose()

    def step(self, number, name, fn):
        side = "A" if number.startswith("A") else "B" if number.startswith(("B", "C")) else self.side
        if side != self.side:
            self.set_side(side)
        self.S.new_step_overlap()
        return super().step(number, name, fn)

    def run(self, start="B1", stop="B16", start_state=None):
        ids = [s[0] for s in self.STEPS]
        i0, i1 = ids.index(start), ids.index(stop)
        if i0 == 0:
            with open(start_state, "rb") as f:          # settle_start.py: the string at rest, t = 0
                c = pickle.load(f)
            mujoco.mj_setState(self.S.model, self.S.data, c["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(self.S.model, self.S.data)
            self.notes["start_state"] = c["extra"]["check"]
            self.start_pose()
        else:
            extra = self.S.load(self.load_dir / f"after_{ids[i0 - 1]}.pkl")
            self.log, self.grasp_count, self.notes = extra["log"], extra["grasp_count"], extra["notes"]
            self.flags, side = extra["flags"], extra["side"]
            self.clamp_of = extra.get("clamp_of", {"A": "A", "B": "B"})
            self.side = None
            self.set_side(side)
            self.use(*extra["use"])
            self.rot = self.S.data.site_xmat[self.S.arm.site].reshape(3, 3).copy()   # the hand as it really is
            print(f"continuing from the saved state after step {ids[i0 - 1]} (t = {self.S.data.time:.1f} s)", flush=True)
        for number, name, fn in self.STEPS[i0:i1 + 1]:
            ok = self.step(number, name, getattr(self, fn))
            self.log[-1]["max_string_frame_overlap_mm_in_step"] = round(-self.S.max_pen["value"] * 1000, 3)
            self.log[-1]["max_string_frame_overlap_mm_so_far"] = round(-self.S.deepest_overlap()["value"] * 1000, 3)
            self.log[-1]["robot_string_touches_so_far"] = len(self.S.string_hits)
            print(f"        {json.dumps({k: v for k, v in self.log[-1].items() if k not in ('strokes', 'chunks', 'pull_log')}, default=float)[:700]}",
                  flush=True)
            if not ok:
                break
            self.flags[self.side] = {"use_clamp": self.use_clamp, "keep_clamp": self.keep_clamp}
            self.save_dir.mkdir(parents=True, exist_ok=True)
            self.S.save(self.save_dir / f"after_{number}.pkl",
                        extra={"log": self.log, "grasp_count": self.grasp_count, "notes": self.notes,
                               "flags": self.flags, "side": self.side, "use": (self.first, self.second),
                               "clamp_of": self.clamp_of})
        return self.finish()

    def finish(self):
        S = self.S
        done = [e for e in self.log if e["ok"]]
        final = self.log[-1]
        holes = final.get("hole_positions_along_string_from_end_A_mm")
        order_ok = bool(holes) and all(holes[n] is not None for n in HOLES8) and \
            all(holes[a] < holes[b] for a, b in zip(HOLES8[:-1], HOLES8[1:]))
        summary = {"four_central_mains_complete": bool(len(done) == len(self.STEPS) and order_ok and not S.robot_hits
                                                       and not S.unstable),
                   "steps_ok": len(done), "steps_total": len(self.STEPS),
                   "string_runs_through_the_eight_holes_in_order": order_ok,
                   "robot_contacts_with_racket_machine_tray_or_floor": S.robot_hits,
                   "robot_touches_of_the_string_away_from_its_grip": S.string_hits,
                   "deepest_string_frame_overlap": {**S.deepest_overlap(), "value_mm": round(-S.deepest_overlap()["value"] * 1000, 3)},
                   "deepest_string_machine_overlap": {**S.max_pen_machine, "value_mm": round(-S.max_pen_machine["value"] * 1000, 3)},
                   "number_of_grasps": self.grasp_count, "simulated_seconds": round(S.data.time, 1),
                   "string": {"pieces": S.n, "length_m": round(S.length, 3), "piece_length_mm": scene_fc.SEG * 1000},
                   "setup": {"machine": "TF7000 (stringing_machine/)", "turntable_deg": scene_fc.ANGLE,
                             "string_plane_height_m": round(scene_fc.ZR, 3), "robot_base": list(scene_fc.ROBOT_BASE),
                             "clamps": "A on M07 11 mm inside the throat (end A), later on M10 11 mm inside the throat (end B); B on M09 11 mm inside the head (holds end B), later on M07 60 mm inside the throat (holds end A's side)"}}
        out = {"summary": summary, "steps": self.log, "events": S.events, "notes": self.notes}
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"fc_log{self.tag}.json").write_text(json.dumps(out, indent=1, default=float))
        q, t = S.recording(self.save_dir, self.load_dir)
        np.savez_compressed(RESULTS / f"fc_recording{self.tag}.npz", qpos=q, t=t,
                            marks_t=np.array([m[0] for m in S.phase_marks]),
                            marks_text=np.array([m[1] for m in S.phase_marks]))
        return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="B1")
    ap.add_argument("--to", dest="stop", default="B16")
    ap.add_argument("--load-dir", default=str(CKPT))
    ap.add_argument("--save-dir", default=str(CKPT))
    ap.add_argument("--start-state", default=str(CKPT / "start_state.pkl"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--noslip", type=int, default=0, help="MuJoCo noslip iterations (0 = first four-main run)")
    ap.add_argument("--regrasp-beyond-mm", type=float, default=5.5, help="B4/B12 grip distance beyond the clamp jaws")
    ap.add_argument("--solver", default="newton", choices=["newton", "pgs"])
    a = ap.parse_args()
    scene_fc.NOSLIP_ITERATIONS = a.noslip
    scene_fc.SOLVER = a.solver
    REGRASP_BEYOND_JAW = a.regrasp_beyond_mm / 1000
    t0 = time.time()
    run = FCRun(a.load_dir, a.save_dir, a.tag)
    summary = run.run(a.start, a.stop, Path(a.start_state))
    print(json.dumps(summary, indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s")
