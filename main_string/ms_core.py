"""
ms_core.py - IK, collision-aware planning and physics execution for the main-string milestone.

Two models of the same scene are used:
  * the PLANNING model has no string. Every planned motion is checked in it for collisions of the
    robot with the racket, the feeder, the table and itself (the string is a moving object, so its
    contact with the fingers is judged in physics, not in planning);
  * the PHYSICS model has the string. Every planned motion is executed there with the Panda's
    position-controlled motors, gravity and contacts, and everything that happens is measured.

The string position used for planning a grasp is read from the physics simulation, as a perfect
camera would see it (a simplification: no vision system is modeled).
"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from scene_main import N_SEG, STRING_R, build_spec  # noqa: E402
from stringing_experiment import Segment  # noqa: E402

STEP = 0.001                 # IK every 1 mm along straight lines
CHECK_EVERY = 2              # collision check every 2 mm
MAX_POS_ERR = 0.0005
MAX_ANG_ERR = math.radians(0.5)
JOINT_STEP = 0.02
FPS = 30


class Failure(Exception):
    pass


def pinch_rot(forward):
    """Hand pointing straight down; string along the hand x axis (across the finger pads)."""
    x = np.asarray(forward, float)
    x = x - x[2] * np.array([0, 0, 1.0])
    x /= np.linalg.norm(x)
    z = np.array([0, 0, -1.0])
    return np.column_stack([x, np.cross(z, x), z])


class Arm:
    """IK of the finger-pad point (site 'pad') of one Panda."""

    def __init__(self, model):
        self.model = model
        jids = [model.joint(f"joint{i}").id for i in range(1, 8)]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.fadr = np.array([model.jnt_qposadr[model.joint(f"finger_joint{i}").id] for i in (1, 2)])
        self.lower, self.upper = model.jnt_range[jids, 0].copy(), model.jnt_range[jids, 1].copy()
        self.site = model.site("pad").id
        self.home = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
        rng = np.random.default_rng(0)
        self.seeds = [self.home] + [rng.uniform(self.lower, self.upper) for _ in range(16)]
        self.data = mujoco.MjData(model)

    def fk(self, q):
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, q0, pos, rot, iters=250, damping=0.01):
        m, d = self.model, self.data
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        q = q0.copy()
        for _ in range(iters):
            p, R = self.fk(q)
            ep = pos - p
            er = 0.5 * sum(np.cross(R[:, i], rot[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 1e-5 and np.linalg.norm(er) < 1e-4:
                break
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, jacp, jacr, self.site)
            J = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])
            Jp = J.T @ np.linalg.inv(J @ J.T + damping ** 2 * np.eye(6))
            dq = Jp @ np.concatenate([ep, er]) + (np.eye(7) - Jp @ J) @ (0.05 * (self.home - q))
            q = np.clip(q + dq, self.lower, self.upper)
        p, R = self.fk(q)
        c = np.clip((np.trace(R.T @ rot) - 1) / 2, -1, 1)
        return q, float(np.linalg.norm(pos - p)), math.acos(c)

    @staticmethod
    def good(perr, aerr):
        return perr < MAX_POS_ERR and aerr < MAX_ANG_ERR


class Planner:
    """Collision-aware planning in the string-free planning model."""

    def __init__(self, gripper="slim", **scene_kw):
        self.model = build_spec(gripper, with_string=False, **scene_kw).compile()
        self.arm = Arm(self.model)
        self.cdata = mujoco.MjData(self.model)
        m = self.model
        link0 = m.body("link0").id
        self.robot = {b for b in range(m.nbody) if m.body_rootid[b] == link0}
        self.base = link0
        self.floor = m.geom("floor").id

    def collision(self, q, finger):
        m, d = self.model, self.cdata
        d.qpos[:] = 0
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
                        return f"{part} hits the table"
                    continue
                name = m.geom(other).name
                what = ("racket frame" if name.startswith("racket_col_") else
                        "string feeder" if name.startswith("feeder") else
                        f"installed string {name}" if name.startswith(("main_", "cross_")) else name)
                return f"{part.replace('_', ' ')} hits the {what}"
        return None

    def line(self, q0, p1, rot, finger, label):
        """Straight line of the pad point from where it is now to p1. Returns the joint path."""
        a = self.arm
        p0 = a.fk(q0)[0]
        n = max(2, int(math.ceil(np.linalg.norm(p1 - p0) / STEP)) + 1)
        qs, q = [], q0.copy()
        for i, u in enumerate(np.linspace(0, 1, n)):
            q, pe, ae = a.solve(q, (1 - u) * p0 + u * p1, rot)
            if not a.good(pe, ae):
                raise Failure(f"{label}: IK cannot follow the straight line ({pe*1000:.1f} mm, {math.degrees(ae):.1f} deg)")
            qs.append(q)
            if i % CHECK_EVERY == 0 or i == n - 1:
                hit = self.collision(q, finger)
                if hit:
                    raise Failure(f"{label}: {hit}")
        return qs

    def joint_path(self, q0, q1, finger):
        n = max(2, int(math.ceil(np.max(np.abs(q1 - q0)) / JOINT_STEP)) + 1)
        qs = [q0 + (q1 - q0) * u for u in np.linspace(0, 1, n)]
        for q in qs:
            hit = self.collision(q, finger)
            if hit:
                return None, hit
        return qs, None

    def goto(self, q0, p, rot, finger, label, via_up=0.10):
        """Joint-space move to a pose with the pad at p: several IK start guesses, each with a
        collision-checked joint path; if none works, go to a point above p first and come down."""
        a = self.arm
        last = "no IK solution"
        for target, down in ((p, False), (p + [0, 0, via_up], True)):
            for seed in [q0] + a.seeds:
                q, pe, ae = a.solve(seed, target, rot, iters=400)
                if not a.good(pe, ae):
                    continue
                hit = self.collision(q, finger)
                if hit:
                    last = hit
                    continue
                qs, hit = self.joint_path(q0, q, finger)
                if qs is None:
                    last = hit
                    continue
                parts = [("joint", qs)]
                if down:
                    parts.append(("line", self.line(q, p, rot, finger, label + " (down)")))
                return parts
        raise Failure(f"{label}: no collision-free way there (last problem: {last})")


class Sim:
    """The physics model with the string. Executes planned joint paths and measures everything."""

    def __init__(self, gripper="slim", grip_force=30.0, **scene_kw):
        self.model = build_spec(gripper, grip_force=grip_force, **scene_kw).compile()
        m = self.model
        self.data = mujoco.MjData(m)
        mujoco.mj_forward(m, self.data)
        self.arm = Arm(m)
        self.act = np.array([m.actuator(f"actuator{i}").id for i in range(1, 9)])
        link0 = m.body("link0").id
        self.robot = {b for b in range(m.nbody) if m.body_rootid[b] == link0}
        self.base = link0
        self.string_bodies = [m.body(f"string_{i}").id for i in range(N_SEG)]
        self.string_geoms = {m.geom(f"string_g{i}").id for i in range(N_SEG)}
        self.racket_geoms = {g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col_")}
        self.feeder_geoms = {g for g in range(m.ngeom) if m.geom(g).name.startswith("feeder_wall")}
        self.finger_geoms = {"left": {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("left_finger").id},
                             "right": {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("right_finger").id}}
        self.floor = m.geom("floor").id
        self.tip_site = m.site("string_tip").id
        self.frames, self.frame_times, self.phase_marks = [], [], []
        self.next_frame = 0.0
        self.robot_hits = []
        self.events = []
        self.q_cmd = None
        self.finger_cmd = 0.0

    # ---- string state ---------------------------------------------------------------------
    def string_points(self):
        """Centerline points of the string from the tail to the tip (segment ends)."""
        d = self.data
        pts = []
        for b in self.string_bodies:
            R = d.xmat[b].reshape(3, 3)
            pts.append(d.xpos[b] - R[:, 2] * 0.005)
        pts.append(d.site_xpos[self.tip_site].copy())
        return np.array(pts)

    def tip(self):
        return self.data.site_xpos[self.tip_site].copy()

    def tip_dir(self):
        return self.data.xmat[self.string_bodies[-1]].reshape(3, 3)[:, 2].copy()

    def point_at_distance_from_tip(self, s):
        """World point on the string centerline, s meters back from the tip (measured along it)."""
        pts = self.string_points()[::-1]
        acc = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            L = np.linalg.norm(b - a)
            if acc + L >= s:
                return a + (b - a) * (s - acc) / L
            acc += L
        return pts[-1]

    def arc_from_tip(self, p):
        """Distance along the string from the tip to the string point closest to p, and that distance."""
        pts = self.string_points()[::-1]
        best, acc = (1e9, 0.0), 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b - a
            L = np.linalg.norm(ab)
            u = np.clip((p - a) @ ab / (L * L), 0, 1)
            dist = np.linalg.norm(a + ab * u - p)
            if dist < best[0]:
                best = (dist, acc + u * L)
            acc += L
        return best[1], best[0]

    def finger_string_contacts(self):
        m, d = self.model, self.data
        out = {"left": 0.0, "right": 0.0}
        f = np.zeros(6)
        for i, c in enumerate(d.contact[:d.ncon]):
            g1, g2 = c.geom1, c.geom2
            for side, gs in self.finger_geoms.items():
                if (g1 in gs and g2 in self.string_geoms) or (g2 in gs and g1 in self.string_geoms):
                    mujoco.mj_contactForce(m, d, i, f)
                    out[side] += f[0]
        return out

    def pad(self):
        return self.data.site_xpos[self.arm.site].copy()

    def finger_opening(self):
        return float(np.mean(self.data.qpos[self.arm.fadr]))

    # ---- stepping ----------------------------------------------------------------------------
    def _check_contacts(self, label):
        m, d = self.model, self.data
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = b1 in self.robot, b2 in self.robot
            if not (r1 or r2):
                continue
            other = c.geom2 if r1 else c.geom1
            if other in self.racket_geoms or other in self.feeder_geoms or (other == self.floor and self.base not in (b1, b2)):
                what = "racket" if other in self.racket_geoms else "feeder" if other in self.feeder_geoms else "table"
                hit = f"{m.body(b1 if r1 else b2).name} touches the {what}"
                if not self.robot_hits or self.robot_hits[-1]["what"] != hit:
                    self.robot_hits.append({"what": hit, "during": label, "t": round(d.time, 3)})

    def step(self, label):
        mujoco.mj_step(self.model, self.data)
        self._check_contacts(label)
        if self.data.time >= self.next_frame:
            self.frames.append(self.data.qpos.copy())
            self.frame_times.append(self.data.time)
            self.next_frame += 1.0 / FPS

    def mark(self, text):
        self.phase_marks.append((self.data.time, text))
        self.events.append({"t": round(self.data.time, 2), "event": text})

    def set_start(self, q):
        self.data.qpos[self.arm.qadr] = q
        self.data.ctrl[self.act[:7]] = q
        self.q_cmd = q.copy()
        mujoco.mj_forward(self.model, self.data)

    def run_path(self, qs, duration, label, settle=0.0):
        seg = Segment(label, qs, duration)
        t0 = self.data.time
        while self.data.time - t0 < duration + settle:
            self.data.ctrl[self.act[:7]] = seg.q_at(self.data.time - t0)
            self.step(label)
        self.q_cmd = np.array(qs[-1])

    def fingers(self, opening, label, wait=0.4, ramp=0.3):
        """opening = target opening of EACH finger (GRASP_CMD = squeeze with the grip force).
        The command moves smoothly over `ramp` seconds, like a real gripper's limited finger speed
        and force build-up; slamming the fingers shut in one step shoots the light string out."""
        start = self.finger_cmd
        t0 = self.data.time
        while self.data.time - t0 < max(wait, ramp):
            u = min(1.0, (self.data.time - t0) / ramp) if ramp > 0 else 1.0
            self.data.ctrl[self.act[7]] = start + (opening - start) * u
            self.data.ctrl[self.act[:7]] = self.q_cmd
            self.step(label)
        self.finger_cmd = opening

    def wait(self, t, label):
        t0 = self.data.time
        while self.data.time - t0 < t:
            self.data.ctrl[self.act[:7]] = self.q_cmd
            self.step(label)
