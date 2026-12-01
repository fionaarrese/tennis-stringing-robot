"""
stringing_experiment.py - first experiment: pass the rigid probe through racket holes.

By default the robot visits every hole whose opening faces up (with the racket
standing on its edge, that is the row of cross-string holes on the top side).

Run with the viewer:     .venv\\Scripts\\python.exe stringing_experiment.py
Run without a window:    .venv\\Scripts\\python.exe stringing_experiment.py --headless
Only some holes:         .venv\\Scripts\\python.exe stringing_experiment.py --holes C05+y,C06+y
(--headless runs as fast as possible and is how the results were checked automatically.)

What happens, for every hole:
  1. APPROACH: move the probe tip to a point 30 mm outside the hole, already
     pointing along the hole axis.
  2. INSERT: push the tip in a straight line along the axis, through the frame,
     until it is 25 mm past the exit (slowly).
  3. RETRACT: pull it back out the same way, then go to the next hole.

How the robot is controlled (no learning, just geometry):
  - Before moving, we PLAN: every path is cut into 1 mm steps and inverse
    kinematics (IK) finds the 7 joint angles for each step. Planning in small
    steps is what makes the insertion a straight line; moving the joints
    directly from start to end would curve the tip sideways into the frame.
  - Then we EXECUTE: the Panda's position actuators are given those joint
    angles over time, and the physics simulation does the rest. Contacts
    between the racket and anything else are recorded every time step.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from build_scene import build_model, load_holes

APPROACH_DIST = 0.030    # start the insertion this far outside the hole entry
PASS_DIST = 0.025        # end the insertion this far past the hole exit
SAFE_DIST = 0.120        # first waypoint, well away from the racket
FREE_SPEED = 0.05        # m/s for moves in free space
INSERT_SPEED = 0.010     # m/s while going through the hole
RETRACT_SPEED = 0.020
SETTLE_TIME = 0.5        # pause before each insertion so the arm stops shaking
STEP = 0.001             # path resolution for IK (1 mm)
MAX_IK_ERROR = 0.0005    # skip a hole if IK cannot reach its path within 0.5 mm

ARM = slice(0, 7)        # the 7 arm joints are the first 7 entries of qpos / ctrl
GRIPPER_CLOSED = 0.0


# ---------------------------------------------------------------------------
# Inverse kinematics
# ---------------------------------------------------------------------------
class IK:
    """Damped least-squares IK for the probe tip: position + probe direction.

    We only ask the probe to POINT along the hole axis (2 rotation constraints),
    so the rotation of the hand around the probe is free. The leftover freedom
    (the Panda has 7 joints, the task needs 5) is used to stay close to the
    'home' posture, which keeps the arm away from awkward configurations.
    """

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)       # separate scratch copy, never simulated
        self.tip = model.site("probe_tip").id
        self.q_rest = model.key_qpos[0, ARM].copy()
        self.lower = model.jnt_range[:7, 0]
        self.upper = model.jnt_range[:7, 1]
        self.data.qpos[:] = model.key_qpos[0]

    def tip_pose(self, q):
        self.data.qpos[ARM] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.tip].copy(), self.data.site_xmat[self.tip].reshape(3, 3)[:, 2].copy()

    def solve(self, target_pos, target_dir, q_start, iterations=200, damping=0.01):
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        q = q_start.copy()
        for _ in range(iterations):
            pos, z_axis = self.tip_pose(q)
            pos_err = target_pos - pos
            rot_err = np.cross(z_axis, target_dir)   # rotation that turns z_axis toward target_dir
            if np.linalg.norm(pos_err) < 1e-5 and np.linalg.norm(rot_err) < 1e-4:
                break
            mujoco.mj_comPos(self.model, self.data)  # needed by the Jacobian
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.tip)
            J = np.vstack([jacp[:, ARM], jacr[:, ARM]])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(6))
            null_space = np.eye(7) - J_pinv @ J
            dq = J_pinv @ np.concatenate([pos_err, rot_err]) + null_space @ (0.05 * (self.q_rest - q))
            q = np.clip(q + dq, self.lower, self.upper)
        pos, z_axis = self.tip_pose(q)
        angle = np.degrees(np.arccos(np.clip(z_axis @ target_dir, -1, 1)))
        return q, np.linalg.norm(target_pos - pos), angle


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
class Segment:
    """One motion: a list of joint configurations to go through in `duration` seconds."""

    def __init__(self, name, qs, duration, hole_id=None):
        self.name, self.qs, self.duration, self.hole_id = name, np.array(qs), duration, hole_id

    def q_at(self, tau):
        """Joint targets at time tau within the segment (smooth start and stop)."""
        u = min(max(tau / self.duration, 0.0), 1.0)
        u = u * u * (3 - 2 * u)                       # smoothstep: zero speed at both ends
        x = u * (len(self.qs) - 1)
        i = min(int(x), len(self.qs) - 2) if len(self.qs) > 1 else 0
        if len(self.qs) == 1:
            return self.qs[0]
        f = x - i
        return (1 - f) * self.qs[i] + f * self.qs[i + 1]


def cartesian_line(ik, q_start, p0, d0, p1, d1):
    """IK for evenly spaced points on the straight line p0 -> p1 (direction blended d0 -> d1)."""
    n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / STEP)) + 1)
    qs, q, worst = [], q_start, 0.0
    for u in np.linspace(0, 1, n):
        d = (1 - u) * d0 + u * d1
        q, pos_err, ang_err = ik.solve((1 - u) * p0 + u * p1, d / np.linalg.norm(d), q)
        worst = max(worst, pos_err)
        qs.append(q)
    return qs, worst


def plan(model, holes):
    ik = IK(model)
    segments = []
    q = model.key_qpos[0, ARM].copy()

    first = holes[0]
    d = np.array(first["world"]["direction"])
    safe = np.array(first["world"]["entry"]) - d * SAFE_DIST
    q_safe, err, ang = ik.solve(safe, d, q, iterations=2000)
    print(f"  safe point: IK error {err*1000:.3f} mm, {ang:.3f} deg")
    segments.append(Segment("home -> safe point", [q, q_safe], 4.0))
    q = q_safe
    prev_p, prev_d = safe, d

    skipped = []
    for h in holes:
        d = np.array(h["world"]["direction"])
        approach = np.array(h["world"]["entry"]) - d * APPROACH_DIST
        through = np.array(h["world"]["exit"]) + d * PASS_DIST

        qs, err1 = cartesian_line(ik, q, prev_p, prev_d, approach, d)
        qs_in, err2 = cartesian_line(ik, qs[-1], approach, d, through, d)
        worst = max(err1, err2)
        if worst > MAX_IK_ERROR:
            # The arm cannot follow this path accurately: do not even try,
            # a wrong path could swing the probe into the racket.
            print(f"  hole {h['name']}: SKIPPED, the robot cannot reach it accurately "
                  f"(IK error {worst*1000:.1f} mm)")
            skipped.append(h["name"])
            continue
        segments.append(Segment(f"move to hole {h['name']}", qs, max(1.0, np.linalg.norm(approach - prev_p) / FREE_SPEED)))
        segments.append(Segment(f"settle at hole {h['name']}", [qs[-1]], SETTLE_TIME))
        segments.append(Segment(f"insert hole {h['name']}", qs_in, np.linalg.norm(through - approach) / INSERT_SPEED, h["name"]))
        qs_out = qs_in[::-1]
        segments.append(Segment(f"retract hole {h['name']}", qs_out, np.linalg.norm(through - approach) / RETRACT_SPEED))
        print(f"  hole {h['name']}: worst IK error {worst*1000:.3f} mm")
        q, prev_p, prev_d = qs_out[-1], approach, d
    return segments, skipped


# ---------------------------------------------------------------------------
# Execution + monitoring
# ---------------------------------------------------------------------------
class Monitor:
    """Records racket contacts and how well the probe is centered in each hole."""

    def __init__(self, model, holes):
        self.model = model
        self.racket_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("racket_col_")}
        self.tip = model.site("probe_tip").id
        self.holes = {h["name"]: h for h in holes}
        self.results = {h["name"]: {"contacts": set(), "max_offset": 0.0, "max_depth": -1.0} for h in holes}
        self.other_contacts = set()

    def update(self, data, segment):
        for c in data.contact[:data.ncon]:
            if c.geom1 in self.racket_geoms or c.geom2 in self.racket_geoms:
                pair = tuple(sorted([self.model.geom(c.geom1).name, self.model.geom(c.geom2).name]))
                if segment.hole_id is not None:
                    self.results[segment.hole_id]["contacts"].add(pair)
                else:
                    self.other_contacts.add((segment.name,) + pair)
        if segment.hole_id is None:
            return
        h = self.holes[segment.hole_id]["world"]
        d, center, exit_ = np.array(h["direction"]), np.array(h["center"]), np.array(h["exit"])
        tip = data.site_xpos[self.tip]
        z = data.site_xmat[self.tip].reshape(3, 3)[:, 2]
        r = self.results[segment.hole_id]
        r["max_depth"] = max(r["max_depth"], (tip - exit_) @ d)
        if (tip - center) @ d > -0.006:   # probe is inside the hole: measure off-center distance
            point = tip - z * ((tip - center) @ d) / (z @ d)   # probe axis at the hole's middle plane
            r["max_offset"] = max(r["max_offset"], np.linalg.norm(point - center))

    def report(self):
        print("\nResults")
        print("  hole    | went through | tip past exit | max off-center | racket contacts")
        all_ok = True
        for hid, r in self.results.items():
            through = r["max_depth"] > 0.010
            ok = through and not r["contacts"]
            all_ok &= ok
            print(f"  {hid:7s} |     {'yes' if through else 'NO '}      |   {r['max_depth']*1000:6.1f} mm   |"
                  f"    {r['max_offset']*1000:5.2f} mm    | {len(r['contacts'])} {'' if ok else sorted(r['contacts'])[:3]}")
        if self.other_contacts:
            all_ok = False
            print("  Racket contacts outside insertions:", sorted(self.other_contacts)[:5])
        if getattr(self, "skipped", None):
            all_ok = False
            print(f"  Skipped (out of reach): {', '.join(self.skipped)}")
        print("  SUCCESS: all holes passed without touching the frame" if all_ok else "  Some holes FAILED")
        return all_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="run without a window, as fast as possible")
    parser.add_argument("--offset-mm", type=float, default=0.0,
                        help="aim this many mm beside the holes on purpose (to check that collisions are detected)")
    parser.add_argument("--holes", default="up",
                        help='"up" = every hole whose opening faces up (default), '
                             'or a comma-separated list of hole names, e.g. C05+y,C06+y')
    args = parser.parse_args()

    spec, model = build_model()
    data = mujoco.MjData(model)
    hole_info = load_holes()
    if args.holes == "up":
        # With the racket standing on its edge, these are the cross holes on the top side.
        holes = [h for h in hole_info["holes"] if h["world"]["direction"][2] < -0.8]
    else:
        names = args.holes.split(",")
        holes = [h for h in hole_info["holes"] if h["name"] in names]
        missing = set(names) - {h["name"] for h in holes}
        if missing:
            raise SystemExit(f"Unknown hole names: {sorted(missing)} (see racket/hole_data.json)")
    holes.sort(key=lambda h: h["world"]["entry"][0])   # go along the racket, nearest to the robot first
    print(f"Target holes ({len(holes)}): {', '.join(h['name'] for h in holes)}")
    if args.offset_mm:
        # Shift every target across the frame (along the racket's z axis).
        across = np.zeros(3)
        mujoco.mju_rotVecQuat(across, [0, 0, 1.0], hole_info["racket_pose_in_world"]["quat"])
        for h in holes:
            for key in ("entry", "exit", "center"):
                h["world"][key] = (np.array(h["world"][key]) + across * args.offset_mm / 1000).tolist()
        print(f"WARNING: aiming {args.offset_mm} mm beside the holes on purpose")

    print("Planning (inverse kinematics along every path)...")
    segments, skipped = plan(model, holes)
    total = sum(s.duration for s in segments)
    print(f"Plan ready: {len(segments)} segments, {total:.1f} s of motion")

    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.ctrl[ARM] = model.key_qpos[0, ARM]
    data.ctrl[7] = GRIPPER_CLOSED
    mujoco.mj_forward(model, data)
    monitor = Monitor(model, [h for h in holes if h["name"] not in skipped])
    monitor.skipped = skipped

    def run(viewer=None):
        for seg in segments:
            if viewer is not None:
                print(" ", seg.name)
            seg_start = data.time
            while data.time - seg_start < seg.duration:
                step_start = time.time()
                data.ctrl[ARM] = seg.q_at(data.time - seg_start)
                mujoco.mj_step(model, data)
                monitor.update(data, seg)
                if viewer is not None:
                    if not viewer.is_running():
                        return
                    viewer.sync()
                    time.sleep(max(0.0, model.opt.timestep - (time.time() - step_start)))

    if args.headless:
        run()
        monitor.report()
        return

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = np.mean([h["world"]["entry"] for h in holes], axis=0)
        viewer.cam.distance = 0.6
        viewer.cam.azimuth = 120
        viewer.cam.elevation = -15
        time.sleep(1.0)
        run(viewer)
        monitor.report()
        print("Close the window to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
