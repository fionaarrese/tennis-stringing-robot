r"""
analyse_release.py - frame-by-frame reconstruction of the L6 release that stopped (run _stepL_A3, 2026-11-16), from the
recorded states only (results/six_recording_stepL_A3.npz, 30 frames/s; nothing simulated). For every frame from the
end of the stroke to the stop (t 479.039): finger opening, pad position, the string around the released grip in the
hand frame (x = groove line, y = closing axis toward the LEFT finger, z = toward the fingertips), exact distances
finger <-> string (mj_geomDistance on the recorded geometry), the finger geometry in the hand frame.
Writes release_analysis.json here.

    .venv\Scripts\python.exe six_mains\diagnostics\release_L6\analyse_release.py
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import step_L_test as SL  # noqa: E402

RES = HERE.parents[1] / "results"
z = np.load(RES / "six_recording_stepL_A3.npz")
Q, T = z["qpos"], z["t"]
run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_relan")
S, m, d = run.S, run.S.model, run.S.data
S.end = "A"
fingers = {"right": sorted(S.finger_geoms["right"]), "left": sorted(S.finger_geoms["left"])}
fingers = {k: [g for g in v if m.geom_contype[g] | m.geom_conaffinity[g]] for k, v in fingers.items()}
hand_g = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "hand" and (m.geom_contype[g] | m.geom_conaffinity[g])]
sg = np.array([m.geom(f"string_g{i}").id for i in range(S.n)])
fadr = [m.jnt_qposadr[m.joint(f"finger_joint{i}").id] for i in (1, 2)]
ft = np.zeros(6)
T_REL = 477.979                       # fingers start to open (run log: option1_last_release.t_release)
e8, uu, ww = run._throat_frame()


def at(k):
    d.qpos[:] = Q[k]
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d) if False else None


def hand_frame():
    return S.pad().copy(), d.site_xmat[S.arm.site].reshape(3, 3).copy()


def nearest(gs, pieces):
    best = (1.0, None, None)
    for a in gs:
        for i in pieces:
            b = sg[i]
            if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) > 0.05:
                continue
            dist = mujoco.mj_geomDistance(m, d, a, int(b), best[0], ft)
            if dist < best[0]:
                best = (dist, i, ft[:3].copy())
    return best


ks = [k for k in range(len(T)) if 477.0 <= T[k] <= T[-1] + 1e-9]
rows = []
pieces = list(range(440, 482))
at(ks[0])
p_ref, R_ref = hand_frame()
for k in ks:
    at(k)
    p, R = hand_frame()
    pts = S.string_points("A")
    loc = (pts[pieces] - p) @ R
    row = {"t": round(float(T[k]), 4), "since_open_s": round(float(T[k]) - T_REL, 3),
           "finger_opening_mm": [round(float(d.qpos[a]) * 1000, 2) for a in fadr],
           "pad_moved_mm (u,w,z)": [round(float((p - p_ref) @ uu) * 1000, 2), round(float((p - p_ref) @ ww) * 1000, 2),
                                   round(float((p - p_ref)[2]) * 1000, 2)],
           "piece460_hand_xyz_mm": [round(float(v) * 1000, 2) for v in loc[pieces.index(460)]],
           "piece460_world_moved_mm (u,w,z)": None}
    for name, gs in (("right", fingers["right"]), ("left", fingers["left"]), ("hand", hand_g)):
        dist, i, wp = nearest(gs, pieces)
        row[f"{name}_finger_gap_mm" if name != "hand" else "palm_gap_mm"] = round(dist * 1000, 2)
        row[f"{name}_nearest_piece"] = i
        if name == "right" and wp is not None:
            row["right_contact_point_hand_xyz_mm"] = [round(float(v) * 1000, 1) for v in (wp - p) @ R]
    rows.append(row)
# string velocity at piece 460 (world and relative to the right finger), last frames
for a, b in zip(rows[:-1], rows[1:]):
    pass
at(ks[0])
q460 = []
for k in ks:
    at(k)
    q460.append(S.string_points("A")[460].copy())
q460 = np.array(q460)
for r, q in zip(rows, q460):
    r["piece460_world_moved_mm (u,w,z)"] = [round(float((q - q460[0]) @ uu) * 1000, 1), round(float((q - q460[0]) @ ww) * 1000, 1),
                                           round(float((q - q460[0])[2]) * 1000, 1)]
# finger geometry in the hand frame (at the stop)
at(ks[-1])
p, R = hand_frame()
geo = {}
for name, gs in fingers.items():
    corners = []
    for g in gs:
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        hs = m.geom_size[g]
        Rg = d.geom_xmat[g].reshape(3, 3)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    corners.append(d.geom_xpos[g] + Rg @ (hs * [sx, sy, sz]))
    c = (np.array(corners) - p) @ R * 1000
    geo[name] = {"x_mm": [round(c[:, 0].min(), 1), round(c[:, 0].max(), 1)], "y_mm": [round(c[:, 1].min(), 1), round(c[:, 1].max(), 1)],
                 "z_mm (+ = toward fingertips)": [round(c[:, 2].min(), 1), round(c[:, 2].max(), 1)]}
out = {"frames": rows, "finger_box_extent_hand_frame_at_stop": geo, "t_open": T_REL,
       "hand_axes_world_at_release": {k: np.round(R_ref[:, i], 3).tolist() for i, k in enumerate("xyz")}}
(HERE / "release_analysis.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(geo))
for r in rows[::3] + rows[-4:]:
    print(json.dumps({k: r[k] for k in ("t", "since_open_s", "finger_opening_mm", "pad_moved_mm (u,w,z)", "piece460_hand_xyz_mm",
                                        "piece460_world_moved_mm (u,w,z)", "right_finger_gap_mm", "left_finger_gap_mm", "palm_gap_mm",
                                        "right_nearest_piece")}, default=float))
print("contact point (hand frame) at stop:", rows[-1].get("right_contact_point_hand_xyz_mm"))
