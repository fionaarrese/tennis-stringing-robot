"""
settle_start.py - the starting state of the four-mains run: the string laid out by hand before the robot
starts (both ends 20 mm in front of the two centre head holes, the rest a loop on the tray).

A bent elastic string does not stay in an arbitrary shape: left alone it springs into its own relaxed
shape. So the start shape (start_shape_points) is only a first guess. Here the string is let go in
physics with both ends held (the last 5 cm at each end, which lie in the start guide) until it stops
moving; that relaxed state is the experiment's t = 0. During this setup only: an artificial drag on the string (its
speeds are scaled by 0.995 every millisecond, to come to rest quickly) and a frictionless tray (so friction cannot hold a half-relaxed shape). Then
everything is set back to the experiment values and the string is watched for 2 s with the ends free,
to check that it really lies still. Nothing in this setup is part of the robot's task.

    .venv\\Scripts\\python.exe four_mains\\settle_start.py       -> checkpoints/start_state.pkl
"""
import json
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scene_fc  # noqa: E402
from string_model import set_string_shape  # noqa: E402

CKPT, RESULTS = HERE / "checkpoints", HERE / "results"
HOLD_PIECES = 10                   # pieces held at each end during the setup (50 mm, inside the start guide)
SETTLE_S, VEL_KEEP, CHECK_S = 35.0, 0.995, 5.0     # setup: string speeds x0.995 every 1 ms (drag)


def string_dofs(m, pieces):
    q, v = [], []
    for i in pieces:
        b = m.body(f"string_{i}").id
        for j in range(m.body_jntnum[b]):
            jid = m.body_jntadr[b] + j
            nq = {0: 7, 1: 4}[int(m.jnt_type[jid])]
            nv = {0: 6, 1: 3}[int(m.jnt_type[jid])]
            q += list(range(m.jnt_qposadr[jid], m.jnt_qposadr[jid] + nq))
            v += list(range(m.jnt_dofadr[jid], m.jnt_dofadr[jid] + nv))
    return np.array(q), np.array(v)


def settle(m, d, arm_q, log=print):
    n = scene_fc.n_seg()
    scene_fc.machine_state(m, d)
    arm = [m.jnt_qposadr[m.joint(f"joint{i}").id] for i in range(1, 8)]
    d.qpos[arm] = arm_q
    d.ctrl[[m.actuator(f"actuator{i}").id for i in range(1, 8)]] = arm_q
    fadr = [m.jnt_qposadr[m.joint(f"finger_joint{i}").id] for i in (1, 2)]
    d.qpos[fadr] = 0.002125
    d.ctrl[m.actuator("actuator8").id] = 0.002125
    pts = scene_fc.start_shape_points()
    set_string_shape(m, d, pts)
    hq, hv = string_dofs(m, list(range(HOLD_PIECES)) + list(range(n - HOLD_PIECES - (n % 10), n)))
    held = d.qpos[hq].copy()
    sdofs = string_dofs(m, range(n))[1]
    tray = m.geom("fc_tray_top").id
    fric0 = m.geom_friction[tray].copy()
    m.geom_friction[tray, 0] = 0.0
    tipA, tipB = m.site("string_tip").id, m.site("string_tail").id
    hist = []
    steps = int(SETTLE_S / m.opt.timestep)
    for k in range(steps):
        mujoco.mj_step(m, d)
        d.qpos[hq], d.qvel[hv] = held, 0.0
        d.qvel[sdofs] *= VEL_KEEP
        if k % 1000 == 999:
            sp = np.abs(d.qvel[sdofs]).max()
            hist.append({"t": round(d.time, 1), "max_string_dof_speed": float(sp)})
            log(f"  setup t={d.time:.1f}s  max string joint speed {sp:.4f}")
    mujoco.mj_forward(m, d)
    m.geom_friction[tray] = fric0
    d.qvel[:] = 0.0
    a0, b0 = d.site_xpos[tipA].copy(), d.site_xpos[tipB].copy()
    pts0 = string_points(m, d)
    for k in range(int(CHECK_S / m.opt.timestep)):
        mujoco.mj_step(m, d)
    pts1 = string_points(m, d)
    check = {"ends_free_for_s": CHECK_S,
             "end_A_moved_mm": round(float(np.linalg.norm(d.site_xpos[tipA] - a0)) * 1000, 3),
             "end_B_moved_mm": round(float(np.linalg.norm(d.site_xpos[tipB] - b0)) * 1000, 3),
             "largest_string_point_motion_mm": round(float(np.linalg.norm(pts1 - pts0, axis=1).max()) * 1000, 3),
             "loop_extent_m": {"x": [round(float(pts1[:, 0].min()), 3), round(float(pts1[:, 0].max()), 3)],
                               "y": [round(float(pts1[:, 1].min()), 3), round(float(pts1[:, 1].max()), 3)],
                               "z": [round(float(pts1[:, 2].min()), 4), round(float(pts1[:, 2].max()), 4)]}}
    d.time = 0.0
    return {"history": hist, "check": check}


def string_points(m, d):
    n = scene_fc.n_seg()
    pts = [d.xpos[m.body(f"string_{i}").id] - d.xmat[m.body(f"string_{i}").id].reshape(3, 3)[:, 2] * scene_fc.SEG / 2
           for i in range(n)]
    pts.append(d.site_xpos[m.site("string_tip").id].copy())
    return np.array(pts)


def save_state(m, d, path, extra=None):
    size = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION)
    state = np.zeros(size)
    mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    with open(path, "wb") as f:
        pickle.dump({"state": state, "extra": extra}, f)


if __name__ == "__main__":
    arm_q = np.array(json.loads(sys.argv[1])) if len(sys.argv) > 1 else np.array([0, -0.6, 0, -2.4, 0, 1.9, 0.785])
    m = scene_fc.build_spec().compile()
    d = mujoco.MjData(m)
    info = settle(m, d, arm_q)
    print(json.dumps(info["check"], indent=1))
    CKPT.mkdir(exist_ok=True)
    save_state(m, d, CKPT / "start_state.pkl", info)
