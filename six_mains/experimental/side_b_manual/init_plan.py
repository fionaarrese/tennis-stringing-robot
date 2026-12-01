r"""init_plan.py - PLANNER ONLY (no mj_step). MANUAL END-B INITIALIZATION (user-approved, 2026-11-25): the path along
which a virtual hand (external force on end B's first pieces only) draws end B from the floor to M09-head and inserts
it along the hole axis. Reports, for every 5 mm of the path, the clearance of a probe (the real string radius) to every
solid: racket, TF7000 (incl. clamps), tray, floor, the Panda (as it stands at side_b/after_X3).
    .venv\Scripts\python.exe six_mains\experimental\side_b_manual\init_plan.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first"):
    sys.path.insert(0, str(p))
import m07_feasibility as F  # noqa: E402  (mj_step disabled)
import m06_test as M6  # noqa: E402
from loop_access import load  # noqa: E402

mj = F.mujoco
R_STR = 0.000625
DEPTH = 0.0536                 # insertion past M09-head's entry (the validated K1A / B3 depth)
PRE = 0.120                    # straight run along the axis before the entry
Z_LIFT = 0.0                   # extra height of the transfer leg above the string plane


def waypoints(E, u, tipB, z_plane):
    far = E - u * PRE
    lift = np.array([tipB[0], tipB[1], z_plane + Z_LIFT])
    above_far = np.array([far[0], far[1], z_plane + Z_LIFT])
    return [("lift", tipB, lift), ("transfer", lift, above_far), ("to_axis", above_far, far),
            ("approach", far, E - u * 0.010), ("insert", E - u * 0.010, E + u * DEPTH)]


def main():
    run = M6.M06Run(str(M6.OUT), str(HERE / "never_written"), "_dry")
    load(run, SIX / "checkpoints" / "side_b" / "after_X3.pkl")
    S = run.S
    m = S.model
    d = mj.MjData(m)
    d.qpos[:] = S.data.qpos
    mj.mj_forward(m, d)
    h9 = run._rl_h("M09-head")
    E, X, u = np.asarray(h9["entry"]), np.asarray(h9["exit"]), np.asarray(h9["dir"])
    pts = S.string_points("A")
    tipB = pts[0].copy()
    strg = set(S.string_geoms)
    groups = {"racket": [], "TF7000": [], "robot": [], "floor": [], "other": []}
    for g in range(m.ngeom):
        if g in strg or not (m.geom_contype[g] | m.geom_conaffinity[g]):
            continue
        nm = m.geom(g).name or ""
        bn = m.body(m.geom_bodyid[g]).name
        if nm.startswith("racket"):
            groups["racket"].append(g)
        elif bn.startswith("tf7000") or nm.startswith("tf7000"):
            groups["TF7000"].append(g)
        elif m.geom_bodyid[g] in S.robot:
            groups["robot"].append(g)
        elif nm == "floor":
            groups["floor"].append(g)
        else:
            groups["other"].append(g)
    # probe: a free sphere geom is not available in the compiled model -> distance from the point to each geom with
    # mj_geomDistance against a tiny temporary: use the string geom string_g0 moved to the probe point
    probe = m.geom("string_g0").id
    body0 = m.geom_bodyid[probe]
    rows = []
    ft = np.zeros(6)
    path = waypoints(E, u, tipB, float(E[2]))
    for name, a, b in path:
        n = max(2, int(np.linalg.norm(b - a) / 0.005) + 1)
        for s in np.linspace(0, 1, n):
            p = a + (b - a) * s
            d.xpos[body0] = p                      # geom_xpos is what mj_geomDistance reads
            d.geom_xpos[probe] = p
            row = {"leg": name, "p_mm": np.round(p * 1000, 1).tolist()}
            for gname, G in groups.items():
                best, who = 0.05, None
                for g in G:
                    if np.linalg.norm(d.geom_xpos[g] - p) - m.geom_rbound[g] > 0.06:
                        continue
                    v = mj.mj_geomDistance(m, d, probe, g, 0.05, ft)
                    if v < best:
                        best, who = v, m.geom(g).name
                row[gname] = (round((best + float(m.geom_size[probe][0]) - R_STR) * 1000, 1), who)
            rows.append(row)
    summ = {}
    for name, *_ in path:
        rr = [r for r in rows if r["leg"] == name]
        summ[name] = {g: min((r[g] for r in rr), key=lambda x: x[0]) for g in groups}
    out = {"checkpoint": "side_b/after_X3", "end_B_xyz_mm": np.round(tipB * 1000, 1).tolist(),
           "M09_head_entry_mm": np.round(E * 1000, 1).tolist(), "M09_head_dir": np.round(u, 4).tolist(),
           "M09_head_channel_mm": round(float((X - E) @ u) * 1000, 1), "probe_geom_radius_mm": float(m.geom_size[probe][0]) * 1000,
           "waypoints_mm": [[n, np.round(a * 1000, 1).tolist(), np.round(b * 1000, 1).tolist()] for n, a, b in path],
           "min_clearance_per_leg_mm": summ,
           "side_B_string_mm": round(float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) * 1000 - run.at_hole_from_A("M08-head") * 1000, 1),
           "string_hole_M08_head_mm": np.round(np.asarray(run._rl_h("M08-head")["entry"]) * 1000, 1).tolist()}
    print(json.dumps(out, indent=1, default=str))
    (HERE / "init_plan.json").write_text(json.dumps({**out, "rows": rows}, indent=1, default=str))


if __name__ == "__main__":
    main()
