"""
bend_test.py - can the simplified string bend around the racket frame without passing through it?

A test rig for the STRING MODEL, not the robot sequence. A 0.27 m string is placed through M08-throat
and M07-throat with a loose loop outside the throat bridge (the loop a stringer makes between main
1T and main 2T). Both ends are then pulled slowly toward the head (10 mm/s, like the robot's pulls) by
two test handles attached to the string ends, until the pulling force reaches 6 N (what the slim
gripper can hold) or the ends have moved 150 mm. For each piece length we record, along the way:
  * the pulling force (string tension) and how far the loop still stands off the frame
  * the deepest overlap between string and frame in the contact model (penetration)
  * whether any part of the string centerline got inside solid frame material (passed through)
  * the sharpest bend between two pieces

    .venv\\Scripts\\python.exe two_mains\\bend_test.py [piece lengths in mm, default 10 5 2.5]
Writes results/bend_test.json and pictures. Runs one model at a time (small memory use).
"""
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "main_string"))
from scene_main import build_spec as build_base, hole_world  # noqa: E402
from string_model import add_string, resample, set_string_shape  # noqa: E402

RESULTS = HERE / "results"
HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
PULL_SPEED = 0.010
MAX_FORCE = 6.0
MAX_TRAVEL = 0.150


SETTLE = 1.5             # s: the ends are held still while the bending stiffness rises from 10 % to 100 %


def loop_path():
    """Straight legs through both holes to 16 mm outside the bridge, then a wide loop tilted 60 deg up
    out of the racket plane (so it clears the throat arms)."""
    a, b = hole_world("M08-throat"), hole_world("M07-throat")
    x8, x7, z = a["entry"][0], b["entry"][0], a["entry"][2]
    y_out = -0.192
    side = np.array([np.cos(np.radians(60)), 0, np.sin(np.radians(60))])
    pts = [np.array([x8, -0.10, z]), np.array([x8, y_out, z])]
    P0, P3 = np.array([x8, y_out, z]), np.array([x7, y_out, z])
    P1 = P0 + np.array([0, -0.06, 0]) - 0.04 * side * np.array([1, 0, -1])
    P2 = P3 + np.array([0, -0.06, 0]) + 0.04 * side
    for t in np.linspace(0, 1, 200)[1:]:
        pts.append((1 - t) ** 3 * P0 + 3 * (1 - t) ** 2 * t * P1 + 3 * (1 - t) * t ** 2 * P2 + t ** 3 * P3)
    pts.append(np.array([x7, -0.10, z]))
    return np.array(pts)


class Rig:
    def __init__(self, seg):
        path = resample(loop_path(), seg)
        self.n = len(path) - 1
        spec = build_base(with_string=False, feeder=False)
        add_string(spec, seg, self.n, path[0], path[1] - path[0])
        # test handles: kinematic (mocap) points, each tied to one string end by a ball-joint-like constraint
        spec.body("string_0").add_site(name="tail_end", pos=[0, 0, -seg / 2])
        for name, site in (("handle_tail", "tail_end"), ("handle_tip", "string_tip")):
            spec.worldbody.add_body(name=name, mocap=True).add_site(name=name + "_s", size=[0.001, 0, 0])
            spec.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, name=name, name1=name + "_s", name2=site,
                              objtype=mujoco.mjtObj.mjOBJ_SITE, solref=[0.005, 1])
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        m, d = self.m, self.d
        qadr = [m.jnt_qposadr[m.joint(f"joint{i}").id] for i in range(1, 8)]
        d.qpos[qadr] = HOME
        d.ctrl[:7] = HOME
        set_string_shape(m, d, path)
        self.seg = seg
        self.bodies = [m.body(f"string_{i}").id for i in range(self.n)]
        self.sgeoms = {m.geom(f"string_g{i}").id for i in range(self.n)}
        self.rgeoms = {g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col_")}
        self.tip = m.site("string_tip").id
        self.handles = [m.body("handle_tail").mocapid[0], m.body("handle_tip").mocapid[0]]
        self.eqs = [m.equality("handle_tail").id, m.equality("handle_tip").id]
        self.start = [d.site_xpos[m.site("tail_end").id].copy(), d.site_xpos[self.tip].copy()]
        for h, p in zip(self.handles, self.start):
            d.mocap_pos[h] = p
        mujoco.mj_forward(m, d)
        self.h8, self.h7 = hole_world("M08-throat"), hole_world("M07-throat")

    def points(self):
        d = self.d
        pts = [d.xpos[b] - d.xmat[b].reshape(3, 3)[:, 2] * self.seg / 2 for b in self.bodies]
        pts.append(d.site_xpos[self.tip].copy())
        return np.array(pts)

    def forces(self):
        d = self.d
        out = []
        for e in self.eqs:
            rows = [i for i in range(d.nefc) if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and d.efc_id[i] == e]
            out.append(float(np.linalg.norm(d.efc_force[rows])) if rows else 0.0)
        return out

    def inside_solid(self, pts):
        """Count 0.5 mm samples of the centerline that lie inside the bridge but not in either hole."""
        inside = 0
        lo, hi = max(self.h8["entry"][1], self.h7["entry"][1]), min(self.h8["exit"][1], self.h7["exit"][1])
        for a, b in zip(pts[:-1], pts[1:]):
            for t in np.linspace(0, 1, max(2, int(self.seg / 0.0005))):
                p = a + (b - a) * t
                if lo + 0.0003 < p[1] < hi - 0.0003 and abs(p[2] - 0.55) < 0.0103:
                    if not any(abs(p[0] - h["entry"][0]) < 0.002 and abs(p[2] - 0.55) < 0.002 for h in (self.h8, self.h7)):
                        inside += 1
        return inside

    def measure(self):
        m, d = self.m, self.d
        pts = self.points()
        face_y = (self.h8["entry"][1] + self.h7["entry"][1]) / 2
        pen = 0.0
        for c in d.contact[:d.ncon]:
            if (c.geom1 in self.sgeoms and c.geom2 in self.rgeoms) or (c.geom2 in self.sgeoms and c.geom1 in self.rgeoms):
                pen = min(pen, c.dist)
        dd = np.diff(pts, axis=0)
        dd /= np.linalg.norm(dd, axis=1)[:, None]
        bend = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", dd[:-1], dd[1:]), -1, 1))).max()
        return {"loop_reaches_out_mm": round(float(face_y - pts[:, 1].min()) * 1000, 1),
                "deepest_penetration_mm": round(-pen * 1000, 3),
                "samples_inside_solid_frame": self.inside_solid(pts),
                "sharpest_bend_deg": round(float(bend), 1)}

    def run(self):
        m, d = self.m, self.d
        out, worst = [], {"deepest_penetration_mm": 0.0, "samples_inside_solid_frame": 0}
        balls = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL and m.joint(j).name.startswith("string")]
        k_full = m.jnt_stiffness[balls].copy()
        while d.time < SETTLE:
            m.jnt_stiffness[balls] = k_full * (0.1 + 0.9 * min(1.0, d.time / (SETTLE - 0.5)))
            d.ctrl[:7] = HOME
            mujoco.mj_step(m, d)
        m.jnt_stiffness[balls] = k_full
        t_pull = d.time
        next_log = d.time
        while True:
            travel = (d.time - t_pull) * PULL_SPEED
            for h, p in zip(self.handles, self.start):
                d.mocap_pos[h] = p + np.array([0, travel, 0])
            d.ctrl[:7] = HOME
            mujoco.mj_step(m, d)
            if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                out.append({"pulled_mm": round(travel * 1000, 1), "unstable": True})
                break
            if d.time >= next_log:
                next_log += 0.5
                r = {"pulled_mm": round(travel * 1000, 1), "tension_N": [round(f, 2) for f in self.forces()]}
                r.update(self.measure())
                worst["deepest_penetration_mm"] = max(worst["deepest_penetration_mm"], r["deepest_penetration_mm"])
                worst["samples_inside_solid_frame"] = max(worst["samples_inside_solid_frame"], r["samples_inside_solid_frame"])
                out.append(r)
                print("   ", r, flush=True)
                if max(self.forces()) > MAX_FORCE or travel > MAX_TRAVEL:
                    break
        return out, worst


def snapshot(rig, path):
    m = rig.m
    m.vis.global_.orthographic = 1
    m.vis.global_.fovy = 0.07
    m.vis.global_.offwidth, m.vis.global_.offheight = 900, 900
    r = mujoco.Renderer(m, 900, 900)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.011, -0.19, 0.55]
    cam.distance, cam.azimuth, cam.elevation = 0.5, 90, -90
    r.update_scene(rig.d, cam)
    from PIL import Image
    Image.fromarray(r.render()).save(path)
    r.close()


def main():
    RESULTS.mkdir(exist_ok=True)
    segs = [float(s) / 1000 for s in sys.argv[1:]] or [0.010, 0.005, 0.0025]
    path = RESULTS / "bend_test.json"
    for seg in segs:
        t = time.time()
        rig = Rig(seg)
        print(f"piece length {seg * 1000:.1f} mm ({rig.n} pieces)", flush=True)
        snapshot(rig, RESULTS / f"bend_test_{seg * 1000:.1f}mm_start.png")
        log, worst = rig.run()
        snapshot(rig, RESULTS / f"bend_test_{seg * 1000:.1f}mm_end.png")
        res = json.loads(path.read_text()) if path.exists() else {}
        res[f"{seg * 1000:.1f} mm pieces"] = {"pieces": rig.n, "worst": worst, "log": log,
                                              "wall_seconds": round(time.time() - t, 1)}
        path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
