"""
reachability_core.py - checks, hole by hole, whether the Panda can pass the probe
through the flat racket from a given robot base position.

Every hole gets one of three levels (each one includes the previous one):

  1. IK-REACHABLE      The probe can be placed 30 mm in front of the hole,
                       pointing exactly along the hole axis, AND pushed in a
                       straight line until its tip is 25 mm past the exit.
                       Every 1 mm step must be solved by inverse kinematics
                       within 0.5 mm and 0.5 deg, inside the joint limits.
  2. COLLISION-FREE    Level 1, and at every step of that straight push no part
                       of the robot or probe touches the racket, the floor, or
                       the robot itself (checked with MuJoCo's collision detection).
  3. VERIFIED          Level 2, and the push was actually SIMULATED with physics
                       (motors, gravity, contacts): the probe went through with
                       zero contacts with the racket.

When a hole is not reachable, diagnose() explains why:
  - "reach":        even ignoring the probe direction, the hand cannot get there
  - "joint limits": it would work if the joints could turn further
  - "orientation":  the hand gets there, but cannot point the probe along the hole
  - "insertion path": the start pose works but the straight push does not
  - "collision":    reachable, but the robot/probe hits something

This reuses the IK solver, Segment and Monitor from stringing_experiment.py.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "racket"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_scene import PROBE_RADIUS  # noqa: E402
from horizontal_setup import build_horizontal_spec, horizontal_holes, place  # noqa: E402
from stringing_experiment import (APPROACH_DIST, ARM, INSERT_SPEED, MAX_IK_ERROR,  # noqa: E402
                                  PASS_DIST, RETRACT_SPEED, SETTLE_TIME, STEP, IK, Monitor, Segment)

MAX_ANGLE_ERROR_DEG = 0.5
SHOULDER_HEIGHT = 0.333      # joint 2 of the Panda is 0.333 m above its base
PANDA_REACH = 0.855          # nominal reach of the Panda (from Franka's datasheet)


def tool_blocked_by_racket(hole):
    """Robot-independent check: when the probe is fully pushed through this hole,
    do the probe, the fingers or the hand overlap the racket itself?
    The hole axis lies in the racket plane, so this is a 2D check in that plane.
    Behind the hole (going outward along its axis, measured from the entry):
      0 - 63 mm    the probe (2 mm wide, + 2 mm margin)
      63 - 106 mm  the gripper fingers (about 24 mm wide)
      106 - 166 mm the hand (about 64 mm thick when its wide side is turned
                   vertical, which is its slimmest way to face the racket)
    If any of that overlaps the frame, NO robot, from ANY position, can do this
    hole with this straight probe."""
    import generate_racket as g
    c = np.array(hole["local"]["center"][:2])
    n = -np.array(hole["local"]["direction"][:2])            # outward
    t = np.array([-n[1], n[0]])
    entry_d = hole["length"] - g.FRAME_WALL / 2               # entry distance from the center
    for d0, d1, half_width in [(0.005, 0.063, 0.003), (0.063, 0.106, 0.012), (0.106, 0.166, 0.032)]:
        for s in np.arange(entry_d + d0, entry_d + d1, 0.002):
            for off in np.linspace(-half_width, half_width, 7):
                if g.in_material(c + n * s + t * off):
                    return True
    return False


class FlexibleIK(IK):
    """Same IK as the experiment, but orientation and/or joint limits can be switched
    off. Only used to find out WHY a hole is unreachable."""

    def __init__(self, model, use_orientation=True, use_limits=True):
        super().__init__(model)
        self.use_orientation = use_orientation
        if not use_limits:
            self.lower = np.full(7, -np.inf)
            self.upper = np.full(7, np.inf)

    def solve(self, target_pos, target_dir, q_start, iterations=200, damping=0.01):
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        q = q_start.copy()
        for _ in range(iterations):
            pos, z_axis = self.tip_pose(q)
            pos_err = target_pos - pos
            rot_err = np.cross(z_axis, target_dir) if self.use_orientation else np.zeros(3)
            if np.linalg.norm(pos_err) < 1e-5 and np.linalg.norm(rot_err) < 1e-4:
                break
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.tip)
            J = np.vstack([jacp[:, ARM], jacr[:, ARM] * (1.0 if self.use_orientation else 0.0)])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(6))
            dq = J_pinv @ np.concatenate([pos_err, rot_err]) + (np.eye(7) - J_pinv @ J) @ (0.05 * (self.q_rest - q))
            q = np.clip(q + dq, self.lower, self.upper)
        pos, z_axis = self.tip_pose(q)
        angle = np.degrees(np.arccos(np.clip(z_axis @ target_dir, -1, 1)))
        return q, np.linalg.norm(target_pos - pos), angle


class Evaluator:
    def __init__(self, n_random_seeds=11, height=None, base=None):
        # The model is built once; set_config() can move the base / racket later.
        # (height/base here only matter for where the hole MARKERS are drawn.)
        kwargs = {k: v for k, v in (("height", height), ("base", base)) if v is not None}
        self.model = build_horizontal_spec(**kwargs).compile()
        m = self.model
        self.ik = IK(m)
        self.ik_position_only = FlexibleIK(m, use_orientation=False)
        self.ik_no_limits = FlexibleIK(m, use_limits=False)
        self.cdata = mujoco.MjData(m)
        self.home = m.key_qpos[0, ARM].copy()
        rng = np.random.default_rng(0)
        self.random_seeds = [rng.uniform(m.jnt_range[:7, 0], m.jnt_range[:7, 1]) for _ in range(n_random_seeds)]
        link0 = m.body("link0").id
        self.robot_bodies = {b for b in range(m.nbody) if m.body_rootid[b] == link0}
        self.link0 = link0
        self.racket_geoms = {g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col_")}
        self.probe_geom = m.geom("probe").id
        self.floor_geom = m.geom("floor").id
        self.base = None
        self.height = None

    # ----- setup -----------------------------------------------------------
    def set_config(self, base, height):
        place(self.model, base, height)
        self.base = np.array([base[0], base[1], 0.0])
        self.height = height
        self.holes = horizontal_holes(height)

    @staticmethod
    def targets(h):
        d = np.array(h["world"]["direction"])
        approach = np.array(h["world"]["entry"]) - d * APPROACH_DIST
        through = np.array(h["world"]["exit"]) + d * PASS_DIST
        return d, approach, through

    def good(self, err, ang):
        return err < MAX_IK_ERROR and ang < MAX_ANGLE_ERROR_DEG

    # ----- IK helpers ------------------------------------------------------
    def aligned_solutions(self, target, d, seeds, iterations=300, stop_after=None):
        sols = []
        for seed in seeds:
            q, err, ang = self.ik.solve(target, d, seed, iterations=iterations)
            if self.good(err, ang):
                if all(np.linalg.norm(q - s) > 0.2 for s in sols):   # keep only different poses
                    sols.append(q)
                if stop_after and len(sols) >= stop_after:
                    break
        return sols

    def straight_push(self, q0, p0, p1, d):
        """IK for every 1 mm of the straight line p0 -> p1 with the probe along d."""
        n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / STEP)) + 1)
        qs, q, worst_err, worst_ang = [], q0, 0.0, 0.0
        for u in np.linspace(0, 1, n):
            q, err, ang = self.ik.solve((1 - u) * p0 + u * p1, d, q)
            worst_err, worst_ang = max(worst_err, err), max(worst_ang, ang)
            qs.append(q)
        return qs, self.good(worst_err, worst_ang)

    # ----- collisions --------------------------------------------------------
    def collision(self, q):
        """None if the robot in pose q touches nothing; otherwise a short description."""
        m, d = self.model, self.cdata
        d.qpos[:] = 0
        d.qpos[ARM] = q
        # Fingers closed on the 2 mm probe: each finger 1 mm from the center.
        # (Fully closed fingers would touch each other and count as a false "self-collision".)
        d.qpos[7:9] = PROBE_RADIUS
        mujoco.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            g1, g2 = c.geom1, c.geom2
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            r1, r2 = b1 in self.robot_bodies, b2 in self.robot_bodies
            if (g1 in self.racket_geoms and r2) or (g2 in self.racket_geoms and r1):
                return "probe hits the frame" if self.probe_geom in (g1, g2) else "arm/hand hits the racket"
            if self.floor_geom in (g1, g2) and (r1 or r2) and self.link0 not in (b1, b2):
                return "arm hits the floor/table"
            if r1 and r2:
                return "robot hits itself"
        return None

    def first_collision(self, qs):
        for q in qs[::2] + [qs[-1]]:   # every 2 mm along the push
            hit = self.collision(q)
            if hit:
                return hit
        return None

    # ----- diagnosis -----------------------------------------------------------
    def diagnose(self, approach, d):
        seeds = [self.home] + self.random_seeds[:6]

        def hand_gets_there(seed):
            _, err, _ = self.ik_position_only.solve(approach, d, seed, 300)
            return err < MAX_IK_ERROR

        if not any(hand_gets_there(s) for s in seeds):
            shoulder = self.base + [0, 0, SHOULDER_HEIGHT]
            dist = np.linalg.norm(approach - shoulder)
            return "reach", f"hand cannot get there ({dist:.2f} m from the shoulder)"
        if any(self.good(*self.ik_no_limits.solve(approach, d, s, 300)[1:3]) for s in seeds):
            return "joint limits", "possible only if the joints could turn further"
        return "orientation", "hand gets there but cannot point the probe along the hole"

    # ----- the full test for one hole ----------------------------------------------
    def evaluate_hole(self, h, warm=None):
        d, approach, through = self.targets(h)
        seeds = ([warm] if warm is not None else []) + [self.home] + self.random_seeds
        sols = self.aligned_solutions(approach, d, seeds, stop_after=4)
        if not sols:
            kind, why = self.diagnose(approach, d)
            return {"level": 0, "reason": kind, "detail": why}
        ik_ok_path, collision_reason = None, None
        for q0 in sols:
            qs, ok = self.straight_push(q0, approach, through, d)
            if not ok:
                continue
            hit = self.first_collision(qs)
            if hit is None:
                return {"level": 2, "path": qs}
            ik_ok_path, collision_reason = qs, hit
        if ik_ok_path is not None:
            return {"level": 1, "reason": "collision", "detail": collision_reason, "path": ik_ok_path}
        return {"level": 0, "reason": "insertion path", "detail": "start pose works but the straight push does not"}

    def verify_in_physics(self, h, qs):
        """Simulate the push with the real controller (like stringing_experiment.py),
        starting from the approach pose. Returns True if the probe went 10+ mm past
        the exit without touching the racket."""
        m = self.model
        data = mujoco.MjData(m)
        data.qpos[ARM] = qs[0]
        data.ctrl[ARM] = qs[0]
        data.ctrl[7] = 0.0
        mujoco.mj_forward(m, data)
        monitor = Monitor(m, [h])
        _, approach, through = self.targets(h)
        for seg in (Segment("settle", [qs[0]], SETTLE_TIME),
                    Segment("insert", qs, np.linalg.norm(through - approach) / INSERT_SPEED, h["name"])):
            start = data.time
            while data.time - start < seg.duration:
                data.ctrl[ARM] = seg.q_at(data.time - start)
                mujoco.mj_step(m, data)
                monitor.update(data, seg)
        r = monitor.results[h["name"]]
        ok = r["max_depth"] > 0.010 and not r["contacts"] and not monitor.other_contacts
        return ok, r["max_offset"]

    # ----- quick screening used by the base-position search ---------------------------
    def quick_mask(self):
        """Fast and approximate: only checks the aligned START pose of every hole
        (few IK attempts). Returns a bit mask: bit i = hole i looks reachable."""
        mask, warm = 0, None
        for i, h in enumerate(self.holes):
            d, approach, _ = self.targets(h)
            seeds = ([warm] if warm is not None else []) + [self.home] + self.random_seeds[:2]
            for s in seeds:
                q, err, ang = self.ik.solve(approach, d, s, iterations=150)
                if self.good(err, ang):
                    mask |= 1 << i
                    warm = q
                    break
        return mask

    def full_report(self, verify=True):
        """All three levels for every hole, from the current configuration."""
        out, warm = [], None
        for h in self.holes:
            r = self.evaluate_hole(h, warm)
            entry = {"name": h["name"], "level": r["level"], "reason": r.get("reason"), "detail": r.get("detail")}
            if r["level"] == 2:
                warm = r["path"][0]
                if verify:
                    ok, offset = self.verify_in_physics(h, r["path"])
                    if ok:
                        entry["level"] = 3
                        entry["max_offset_mm"] = round(offset * 1000, 3)
                    else:
                        entry["reason"], entry["detail"] = "physics", "contact or did not pass in the physics simulation"
            out.append(entry)
        return out
