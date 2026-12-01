r"""kpr_core_analysis.py - post-run analysis of the knot CORE (tail from the hole mouth to 4 pieces past the last designed
knot crossing; the free end beyond it swings and is excluded) from the saved stage checkpoints: core crossings vs the
design, core max speed, slip through the grommet, permanent curvature."""
import json, pickle, sys
import numpy as np, mujoco
import kpr_test as T, kpr_geom as G
RUNS = [("combined_g", "_hh1"), ("dhh_g", "_2"), ("parnell_g", "_1")]
STAGES = ["init", "after_S0", "after_S1", "after_S2", "after_S3", "after_S4"]
out = {}
for var, tag in RUNS:
    t = T.Test(var, tag)
    m, d = t.m, t.d
    t.metrics("init")
    design = t._cross
    nin = int(np.argmin(np.linalg.norm(t.pts0 - t.F.hole["entry"], axis=1)))
    core_last = max(c["piece"] for c in design if abs(c["dW_mm"]) < 5) + 4
    def core(cr):
        return [(("A" if c["with"] == "anchor" else "T") + ("+" if c["tail_is"] == "over" else "-")) for c in cr
                if c["piece"] <= core_last and (c["with"] == "anchor" or int(c["with"].split()[-1]) <= core_last)
                and abs(c["dW_mm"]) < 5]
    sig_design = core(design)
    rows = []
    for st in STAGES:
        f = T.CK / f"{var}{tag}_{st}.pkl"
        if not f.exists():
            continue
        s = pickle.load(open(f, "rb"))
        d.qpos[:], d.qvel[:], m.qpos_spring[:] = s["qpos"], s["qvel"], s["qpos_spring"]
        mujoco.mj_forward(m, d)
        r = t.metrics(st)
        sig = core(t._cross)
        v = 0.0
        f6 = np.zeros(6)
        for g in t.tg[nin:core_last + 1]:
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g], f6, 0)
            v = max(v, float(np.linalg.norm(f6[3:])))
        vt = 0.0
        for g in t.tg[core_last + 1:]:
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g], f6, 0)
            vt = max(vt, float(np.linalg.norm(f6[3:])))
        st_, vb = t.plast.plastic_angle(m)
        rows.append({"stage": st, "t": r["t"], "core_signature": sig, "core_matches_design": sig == sig_design,
                     "slip_mm_vs_init": None, "arc_inner_to_mouth_mm": r["arc_inner_to_mouth_mm"],
                     "core_speed_mm_s": round(v * 1000, 1), "free_end_speed_mm_s": round(vt * 1000, 1),
                     "max_new_plastic_rotation_deg": round(float(vb.max()), 1)})
    a0 = rows[0]["arc_inner_to_mouth_mm"]
    for r in rows:
        r["slip_mm_vs_init"] = round(r["arc_inner_to_mouth_mm"] - a0, 2)
    out[var + tag] = {"design_core_signature": sig_design, "core_last_piece": core_last, "stages": rows}
    print(var + tag, sig_design)
    for r in rows:
        print("  ", r["stage"], r["core_matches_design"], r["core_signature"] if not r["core_matches_design"] else "", "slip", r["slip_mm_vs_init"],
              "core v", r["core_speed_mm_s"], "free end v", r["free_end_speed_mm_s"], "plastic", r["max_new_plastic_rotation_deg"])
(T.RES / "core_analysis.json").write_text(json.dumps(out, indent=1, default=str))
