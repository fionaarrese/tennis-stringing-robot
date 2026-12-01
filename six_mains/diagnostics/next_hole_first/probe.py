r"""probe.py - PLANNER ONLY (mj_step disabled; reads checkpoints, writes probe.json here). State of the M07 checkpoints
for the next-hole-first study: tip, tail, side B in front of M06-head, clamps, hole geometry M05/M06/M07."""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
import m07_feasibility as F  # noqa: E402  (disables mj_step)
import step_L_test as SL  # noqa: E402

scene_fc = SL.scene_fc
M07 = SL.CKPT / "m07"


def load(run, path):
    S = run.S
    extra = S.load(path)
    run.notes, run.flags = extra["notes"], extra["flags"]
    run.clamp_of = extra.get("clamp_of", {"A": "A", "B": "B"})
    run.side = None
    run.set_side(extra["side"])
    run.use(*extra["use"])
    return extra


def mm(v):
    return (np.asarray(v) * 1000).round(1).tolist()


def main():
    run = F.setup()
    S = run.S
    H = {n: scene_fc.hole_world(n) for n in ("M05-head", "M06-head", "M06-throat", "M07-head", "M07-throat",
                                              "M08-head", "M08-throat")}
    R = {"holes": {n: {"entry_mm": mm(h["entry"]), "exit_mm": mm(h["exit"]), "dir": np.round(h["dir"], 3).tolist(),
                       "bore_mm": round(float(np.linalg.norm(h["exit"] - h["entry"])) * 1000, 1)} for n, h in H.items()}}
    R["M06_bed_head_exit_to_throat_exit_mm"] = round(float(np.linalg.norm(H["M06-head"]["exit"] - H["M06-throat"]["exit"])) * 1000, 1)
    R["M07head_to_M06head_entry_mm"] = round(float(np.linalg.norm(H["M07-head"]["entry"] - H["M06-head"]["entry"])) * 1000, 1)
    for ck in ("after_M4", "after_M5a", "after_M5b"):
        load(run, M07 / f"{ck}.pkl")
        S.active = "A"
        pts, arc = F.arcs(S)                        # from end A's tip
        a7h = S.arc_from_A(H["M07-head"]["entry"])[0]
        a7t = S.arc_from_A(H["M07-throat"]["entry"])[0]
        a8t = S.arc_from_A(H["M08-throat"]["entry"])[0]
        a8h = S.arc_from_A(H["M08-head"]["entry"])[0]
        tail = pts[arc < a7h]
        side_B = pts[arc > a8h + 0.002]
        e6, o6 = H["M06-head"]["entry"], -H["M06-head"]["dir"]
        front = [e6 + o6 * d for d in (0.0, 0.01, 0.02, 0.03, 0.045, 0.06)]
        jc = {k: (S.data.xpos[S.jaw_body_ids[k][0]] + S.data.xpos[S.jaw_body_ids[k][1]]) / 2 for k in "AB"}
        z = np.load(M07 / f"frames_{ck}.npz")
        Q = z["qpos"]
        # tip speed over the last 1 s of recorded frames (positions of string body 0 / tip via forward kinematics)
        d2 = mujoco.MjData(S.model)
        tips = []
        for k in (-31, -1):
            d2.qpos[:] = Q[k]
            mujoco.mj_kinematics(S.model, d2)
            tips.append(d2.xpos[S.model.body(f"string_{S.n - 1}").id].copy())
        R[ck] = {"t": round(S.data.time, 3), "tip_mm": mm(pts[0]),
                 "tail_out_of_M07_head_mm": round(a7h * 1000, 1),
                 "throat_loop_M08_M07_mm": round((a8t - a7t) * 1000, 1),
                 "side_A_total_from_M08_head_mm": round(a8h * 1000, 1),
                 "tail_lowest_z_m": round(float(tail[:, 2].min()), 3), "tail_tip_below_hole_mm": round(float(H["M07-head"]["entry"][2] - pts[0][2]) * 1000, 1),
                 "tail_samples_mm": [mm(p) for p in tail[::10]],
                 "side_B_to_M06_head_front_points_mm": [round(float(np.linalg.norm(side_B - p, axis=1).min()) * 1000, 1) for p in front],
                 "tail_to_M06_head_front_points_mm": [round(float(np.linalg.norm(tail - p, axis=1).min()) * 1000, 1) for p in front],
                 "clamp_A": {"closed": bool(S.closed["A"]), "jaw_centre_mm": mm(jc["A"])},
                 "clamp_B": {"closed": bool(S.closed["B"]), "jaw_centre_mm": mm(jc["B"])},
                 "hand_pad_mm": mm(S.pad()), "fingers": float(S.data.qpos[S.model.jnt_qposadr[S.model.joint("finger_joint1").id]]),
                 "string_end_body_last_1s_move_mm": round(float(np.linalg.norm(tips[1] - tips[0])) * 1000, 1),
                 "which_end_is_body_last": mm(tips[1])}
    (HERE / "probe.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps({k: v for k, v in R.items()}, indent=1, default=float)[:20000])


if __name__ == "__main__":
    main()
