"""
access_study.py - can the Panda still reach the racket now that it sits on the TF7000, and where should
the robot stand? (one CPU core, one model, candidates evaluated one after the other)

    .venv\\Scripts\\python.exe stringing_machine\\access_study.py            -> results/access_study.json

For every candidate robot placement (base x, y and the height of the string plane above the base):
  1. HOLES: the same hole test as the reachability study (reachability_core.py): the rigid probe is
     placed 30 mm in front of the hole along its axis and pushed straight through to 25 mm past the
     exit (IK every 1 mm, 0.5 mm / 0.5 deg), and every pose is checked for collisions - now also with
     the machine (supports, clamps, cradle, tension head) and the robot's own pedestal.
     Mains are tried with the turntable at 90 and 270 deg, crosses at 0 and 180 deg (the best counts).
  2. PARK POSE: is there an arm pose in which the whole racket + cradle + clamps can turn 360 deg
     without coming closer than 30 mm to the robot? (the handle end sweeps a 509 mm radius).
The best candidate is then checked in PHYSICS: every reachable hole's approach + push is simulated
with the turntable locked, and any contact of the robot or probe counts as a failure.
"""
import itertools
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
for p in (HERE, PROJECT, PROJECT / "reachability", PROJECT / "main_string"):
    sys.path.insert(0, str(p))

from build_scene import PROBE_RADIUS  # noqa: E402
from horizontal_setup import base_yaw, yaw_quat  # noqa: E402
from reachability_core import Evaluator  # noqa: E402
from scene_tf7000 import HOLES, OLD_BASE, OLD_REL_HEIGHT, build, hole_world, initial_state  # noqa: E402
from stringing_experiment import APPROACH_DIST, ARM, INSERT_SPEED, IK, PASS_DIST, SETTLE_TIME, Segment  # noqa: E402

RESULTS = HERE / "results"
XS, YS, HS = (0.30, 0.38, 0.46), (-0.10, 0.0), (0.45, 0.55, 0.65)
ANGLES = {"M": (90.0, 270.0), "C": (0.0, 180.0)}
PARK_CLEARANCE = 0.030
SWEEP_STEP = 1            # deg, exact sweep of the chosen park pose


class MachineEvaluator(Evaluator):
    """reachability_core.Evaluator on the TF7000 model (probe gripper), robot base movable."""

    def __init__(self, n_random_seeds=11):
        _, m, info = build(gripper="probe")
        self.model, self.info = m, info
        self.ik = IK(m)
        self.cdata = mujoco.MjData(m)
        self.home = m.key_qpos[0, ARM].copy()
        rng = np.random.default_rng(0)
        self.random_seeds = [rng.uniform(m.jnt_range[:7, 0], m.jnt_range[:7, 1]) for _ in range(n_random_seeds)]
        self.link0 = m.body("link0").id
        self.robot_bodies = {b for b in range(m.nbody) if m.body_rootid[b] == self.link0}
        self.probe_geom = m.geom("probe").id
        rot_root = m.body("tf7000_cradle").id
        self.rotating = {g for g in range(m.ngeom) if self._under(m.geom_bodyid[g], rot_root)}
        self.robot_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in self.robot_bodies
                            and (m.geom_contype[g] or m.geom_conaffinity[g])}
        self.is_robot = np.zeros(m.ngeom, bool)
        self.is_robot[list(self.robot_geoms)] = True
        self.is_rot = np.zeros(m.ngeom, bool)
        self.is_rot[list(self.rotating)] = True
        self.zr = info["string_plane_z"]
        self.ped = m.geom("robot_pedestal").id
        self.angle = None

    def _under(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.model.body_parentid[b]
        return False

    # --- placement -------------------------------------------------------------------------------
    def set_base(self, x, y, rel_height):
        m = self.model
        bz = self.zr - rel_height
        m.body_pos[self.link0] = [x, y, bz]
        m.body_quat[self.link0] = yaw_quat(base_yaw(x, y))
        m.geom_pos[self.ped] = [x, y, bz / 2]
        m.geom_size[self.ped][2] = bz / 2
        self.base = np.array([x, y, bz])

    def set_angle(self, angle):
        self.angle = angle
        d, _ = initial_state(self.model, angle)
        self.q_machine = d.qpos.copy()

    def hole(self, name):
        w = hole_world(name, self.angle)
        return {"name": name, "world": {"entry": w["entry"].tolist(), "exit": w["exit"].tolist(),
                                        "center": w["center"].tolist(), "direction": w["dir"].tolist()}}

    # --- collisions: robot/probe against EVERYTHING else -----------------------------------------
    def collision(self, q):
        m, d = self.model, self.cdata
        d.qpos[:] = self.q_machine
        d.qpos[ARM] = q
        d.qpos[7:9] = PROBE_RADIUS
        mujoco.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            g1, g2 = c.geom1, c.geom2
            r1, r2 = g1 in self.robot_geoms, g2 in self.robot_geoms
            if r1 and r2:
                return "robot hits itself"
            if r1 or r2:
                other = m.geom(g2 if r1 else g1).name
                who = "probe" if self.probe_geom in (g1, g2) else "arm/hand"
                if other.startswith("racket_col_"):
                    return f"{who} hits the frame"
                return f"{who} hits {other}"
        return None

    def diagnose(self, approach, d):
        return "reach/orientation", "no aligned IK solution from 13 starts"

    # --- park pose for turning the racket --------------------------------------------------------
    def sweep_clearance(self, q, step=SWEEP_STEP, margin=0.06):
        """Smallest distance between the robot and the turning parts over a 360 deg turn, and the
        smallest distance to the fixed parts (None if anything touches)."""
        m, d = self.model, self.cdata
        saved = m.geom_margin.copy()
        for g in self.robot_geoms:
            m.geom_margin[g] = margin
        worst_rot, worst_fix = margin, margin
        tt = m.jnt_qposadr[m.joint("tf7000_turntable").id]
        try:
            for a in np.arange(0, 360, step):
                d.qpos[:] = self.q_machine
                d.qpos[tt] = math.radians(a)
                d.qpos[ARM] = q
                d.qpos[7:9] = PROBE_RADIUS
                mujoco.mj_kinematics(m, d)          # collision detection only (no constraint solver)
                mujoco.mj_collision(m, d)
                if d.ncon == 0:
                    continue
                g = d.contact.geom[:d.ncon]
                dist = d.contact.dist[:d.ncon]
                r1, r2 = self.is_robot[g[:, 0]], self.is_robot[g[:, 1]]
                if np.any(r1 & r2 & (dist < 0)):
                    return -1.0, -1.0
                one = r1 ^ r2
                if not one.any():
                    continue
                other = np.where(r1, g[:, 1], g[:, 0])
                rot = one & self.is_rot[other]
                fix = one & ~self.is_rot[other]
                if rot.any():
                    worst_rot = min(worst_rot, dist[rot].min())
                if fix.any():
                    worst_fix = min(worst_fix, dist[fix].min())
        finally:
            m.geom_margin[:] = saved
        return worst_rot, worst_fix

    # The turning parts sweep a solid of revolution around the turntable axis. Its profile in the
    # (radius, height) plane is computed once from points sampled in every turning collision geom;
    # the clearance of a robot pose is then the distance of the robot's collision points from that
    # profile (2 mm grid). Fast enough to search hundreds of poses; the chosen pose is re-checked
    # exactly with MuJoCo's collision detection every 1 deg (sweep_clearance).
    def _swept_profile(self, cell=0.002):
        m = self.model
        d, _ = initial_state(m, 90.0)
        z0, z1, rmax = self.zr - 0.20, self.zr + 0.10, 0.70
        nz, nr = int((z1 - z0) / cell) + 1, int(rmax / cell) + 1
        occ = np.zeros((nz, nr), bool)
        for g in self.rotating:
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            pts = geom_points(m, d, g, 0.003)
            r = np.hypot(pts[:, 0], pts[:, 1])
            iz = np.clip(((pts[:, 2] - z0) / cell).astype(int), 0, nz - 1)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                # small convex frame pieces (vertices only): fill their whole height and radius range
                occ[iz.min():iz.max() + 1, int(r.min() / cell):int(r.max() / cell) + 1] = True
                continue
            for k in np.unique(iz):
                sel = iz == k
                occ[k, int(r[sel].min() / cell):int(r[sel].max() / cell) + 1] = True
        oz, orr = np.nonzero(occ)
        cz, cr = np.mgrid[0:nz, 0:nr]
        dist = np.full((nz, nr), np.inf)
        for i in range(0, len(oz), 500):                       # brute-force distance transform
            dz = cz[..., None] - oz[None, None, i:i + 500]
            dr = cr[..., None] - orr[None, None, i:i + 500]
            dist = np.minimum(dist, np.sqrt(dz * dz + dr * dr).min(-1))
        self.prof = (z0, cell, nz, nr, dist * cell, occ)

    def profile_clearance(self, q):
        m, d = self.model, self.cdata
        if not hasattr(self, "prof"):
            self._swept_profile()
        z0, cell, nz, nr, dist, _ = self.prof
        d.qpos[:] = self.q_machine
        d.qpos[ARM] = q
        d.qpos[7:9] = PROBE_RADIUS
        mujoco.mj_forward(m, d)
        if any((c.geom1 in self.robot_geoms) != (c.geom2 in self.robot_geoms) or
               (c.geom1 in self.robot_geoms and c.geom2 in self.robot_geoms) for c in d.contact[:d.ncon]):
            return -1.0
        pts = np.vstack([geom_points(m, d, g, 0.01) for g in self.robot_geoms])
        r = np.hypot(pts[:, 0], pts[:, 1])
        fz = (pts[:, 2] - z0) / cell
        iz, ir = np.clip(fz.astype(int), 0, nz - 1), np.clip((r / cell).astype(int), 0, nr - 1)
        extra = np.maximum(0, np.maximum(-fz, fz - (nz - 1))) * cell
        return float((dist[iz, ir] + extra).min()) - cell      # minus one cell: conservative

    def find_park(self):
        """Search arm poses (shoulder/elbow/wrist pitch) for the largest clearance to the turning parts."""
        best = (-9.0, None)
        for q2, q4, q6 in itertools.product(np.linspace(-1.7, 0.6, 12), np.linspace(-3.0, -0.2, 12), np.linspace(0.3, 3.7, 9)):
            q = np.array([0, q2, 0, q4, 0, q6, 0.785])
            c = self.profile_clearance(q)
            if c > best[0]:
                best = (c, q)
        if best[1] is None:
            return best[0], None, (-1.0, -1.0)
        rot, fix = self.sweep_clearance(best[1], step=1)
        return best[0], best[1], (rot, fix)


def geom_points(m, d, g, spacing):
    """Points filling a collision geom (world frame): mesh vertices, or a grid inside boxes/cylinders/capsules."""
    t = m.geom_type[g]
    R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        k = m.geom_dataid[g]
        a, n = m.mesh_vertadr[k], m.mesh_vertnum[k]
        local = m.mesh_vert[a:a + n]
    else:
        s = m.geom_size[g]
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            half = s
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            half = np.array([s[0], s[0], s[1]])
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            half = np.array([s[0], s[0], s[1] + s[0]])
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            half = np.array([s[0]] * 3)
        else:
            return np.zeros((0, 3))
        axes = [np.linspace(-h, h, max(3, int(h / spacing) * 2 + 1)) for h in half]   # odd: includes the center
        local = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        if t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            local = local[np.hypot(local[:, 0], local[:, 1]) <= s[0] + 1e-9]
    return local @ R.T + p


def evaluate_candidate(ev, x, y, h, holes=None):
    ev.set_base(x, y, h)
    holes = holes or list(HOLES)
    out, t0 = {}, time.time()
    warm = {}
    for name in holes:
        best = None
        for angle in ANGLES[name[0]]:
            ev.set_angle(angle)
            hd = ev.hole(name)
            r = ev.evaluate_hole(hd, warm.get(angle))
            entry = {"angle": angle, "level": r["level"], "reason": r.get("reason"), "detail": r.get("detail")}
            if r["level"] == 2:
                warm[angle] = r["path"][0]
                entry["path"] = r["path"]
            if best is None or entry["level"] > best["level"]:
                best = entry
            if best["level"] == 2:
                break
        out[name] = best
    ev.set_angle(90.0)
    score, q_park, (rot, fix) = ev.find_park()
    rot = min(rot, score) if q_park is not None else rot
    n2 = sum(v["level"] == 2 for v in out.values())
    return {"base": [x, y], "rel_height": h, "robot_base_z": round(ev.zr - h, 3),
            "holes_collision_free": n2, "mains_ok": sum(v["level"] == 2 for k, v in out.items() if k[0] == "M"),
            "crosses_ok": sum(v["level"] == 2 for k, v in out.items() if k[0] == "C"),
            "park_pose": None if q_park is None else np.round(q_park, 3).tolist(),
            "park_clearance_turning_mm": round(rot * 1000, 1), "park_clearance_fixed_mm": round(fix * 1000, 1),
            "park_profile_clearance_mm": round(score * 1000, 1),
            "park_ok": bool(rot >= PARK_CLEARANCE and fix >= 0.0), "seconds": round(time.time() - t0, 1),
            "holes": out}


def verify_physics(ev, cand):
    """Simulate approach (from 30 mm out) + push for every collision-free hole, turntable locked."""
    m = ev.model
    ev.set_base(*cand["base"], cand["rel_height"])
    res = {}
    for name, hd in cand["holes"].items():
        if hd["level"] != 2:
            continue
        ev.set_angle(hd["angle"])
        d, tf = initial_state(m, hd["angle"], arm_q=hd["path"][0])
        d.qpos[7:9] = PROBE_RADIUS
        d.ctrl[7] = 0.0
        h = ev.hole(name)
        _, approach, through = Evaluator.targets(h)
        segs = [Segment("settle", [hd["path"][0]], SETTLE_TIME),
                Segment("insert", hd["path"], np.linalg.norm(through - approach) / INSERT_SPEED, name)]
        tip = m.site("probe_tip").id
        dirv, exit_ = np.array(h["world"]["direction"]), np.array(h["world"]["exit"])
        contacts, depth, tt0 = set(), -1.0, tf.angle(d)
        for seg in segs:
            t0 = d.time
            while d.time - t0 < seg.duration:
                d.ctrl[ARM] = seg.q_at(d.time - t0)
                mujoco.mj_step(m, d)
                for c in d.contact[:d.ncon]:
                    # robot/probe against anything that is NOT the robot (the closed fingers touching
                    # each other is not a collision; the reachability study ignored it the same way)
                    if (c.geom1 in ev.robot_geoms) != (c.geom2 in ev.robot_geoms):
                        nm = lambda g: m.geom(g).name or f"{m.body(m.geom_bodyid[g]).name} (geom {g})"
                        contacts.add(tuple(sorted((nm(c.geom1), nm(c.geom2)))))
                depth = max(depth, (d.site_xpos[tip] - exit_) @ dirv)
        res[name] = {"ok": bool(depth > 0.010 and not contacts), "tip_past_exit_mm": round(depth * 1000, 1),
                     "contacts": sorted(contacts)[:3], "turntable_moved_deg": round(abs(tf.angle(d) - tt0), 4)}
    return res


def main():
    ev = MachineEvaluator()
    cands = [(*OLD_BASE, OLD_REL_HEIGHT)] + [c for c in itertools.product(XS, YS, HS) if c != (*OLD_BASE, OLD_REL_HEIGHT)]
    out = {"candidates": []}
    for i, (x, y, h) in enumerate(cands):
        r = evaluate_candidate(ev, x, y, h)
        print(f"[{i + 1}/{len(cands)}] base ({x:.2f}, {y:.2f}) h {h:.2f}: {r['holes_collision_free']}/70 "
              f"(M {r['mains_ok']}, C {r['crosses_ok']}), park {r['park_clearance_turning_mm']} mm "
              f"/ fixed {r['park_clearance_fixed_mm']} mm  ({r['seconds']} s)", flush=True)
        out["candidates"].append(r)
        slim = {k: v for k, v in out.items()}
        slim["candidates"] = [{k: v for k, v in c.items() if k != "holes"} | {
            "holes": {n: {k: v for k, v in hv.items() if k != "path"} for n, hv in c["holes"].items()}}
            for c in out["candidates"]]
        (RESULTS / "access_study.json").write_text(json.dumps(slim, indent=1))
    ok = [c for c in out["candidates"] if c["park_ok"]] or out["candidates"]
    best = max(ok, key=lambda c: (c["holes_collision_free"], -abs(c["rel_height"] - OLD_REL_HEIGHT),
                                  -math.dist(c["base"], OLD_BASE)))
    old = out["candidates"][0]
    print("best:", best["base"], best["rel_height"], best["holes_collision_free"])
    phys = verify_physics(ev, best)
    phys_old = verify_physics(ev, old) if old is not best else phys
    slim["best"] = {"base": best["base"], "rel_height": best["rel_height"], "physics": phys,
                    "physics_ok": sum(v["ok"] for v in phys.values())}
    slim["old"] = {"base": old["base"], "rel_height": old["rel_height"], "physics": phys_old,
                   "physics_ok": sum(v["ok"] for v in phys_old.values())}
    (RESULTS / "access_study.json").write_text(json.dumps(slim, indent=1))
    print(f"physics: best {slim['best']['physics_ok']}/{len(phys)}, old {slim['old']['physics_ok']}/{len(phys_old)}")


def reverify():
    """Re-run only the physics check for the chosen and the old placement (their hole paths are
    recomputed, because the json does not store them)."""
    f = RESULTS / "access_study.json"
    slim = json.loads(f.read_text())
    ev = MachineEvaluator()
    for key in ("best", "old"):
        b = slim[key]
        cand = evaluate_candidate(ev, *b["base"], b["rel_height"])
        phys = verify_physics(ev, cand)
        b["physics"], b["physics_ok"] = phys, sum(v["ok"] for v in phys.values())
        print(key, b["base"], b["rel_height"], f"{b['physics_ok']}/{len(phys)}", flush=True)
    f.write_text(json.dumps(slim, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "reverify":
        reverify()
    elif len(sys.argv) > 1 and sys.argv[1] == "quick":
        ev = MachineEvaluator()
        t = time.time()
        r = evaluate_candidate(ev, *OLD_BASE, OLD_REL_HEIGHT, holes=["M08-head", "M08-throat", "C10-y", "M01-throat"])
        print(time.time() - t, {k: (v["level"], v["angle"], v["reason"], v["detail"]) for k, v in r["holes"].items()},
              r["park_pose"], r["park_clearance_turning_mm"], r["park_clearance_fixed_mm"])
    else:
        main()
