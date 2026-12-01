import json, numpy as np
import kfa_core as K, kfa_robot as KR
C = K.C
run, pl = K.make_run("_scan"); K.park_arms(run)
K.load(run, K.CK / "loose_parnell_settled_1.pkl")
out = {}
for k in (1, 2):
    for w in (25, 35, 45, 60, 80, 130, 170, 210):
        g, td = KR.point_on_tail_at_W(run, w)
        plan, rej = KR.plan_grasp(run, k, g, td)
        top = sorted(rej.items(), key=lambda kv: -kv[1])[:3]
        out[f"P{k} W{w}"] = {"ok": plan is not None, "local": run.loc(g), "rej": top}
        print(k, w, plan is not None, run.loc(g), top, flush=True)
(K.C.RES / "scan_grasp.json").write_text(json.dumps(out, indent=1, default=str))
