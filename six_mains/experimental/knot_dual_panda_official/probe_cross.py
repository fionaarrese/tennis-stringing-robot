"""where the descending (passage-side) tail leg crosses the anchor level: local U at V = 0 and V = +1.25 (anchor top)."""
import os, sys, numpy as np, mujoco
os.environ.setdefault("KDO_LEAD", "130")
import kdo_core as O, kdo_run as R
C = O.C
pl = R.placement(); run = R.make_run("_pc", pl)
for tag, ck in [a.split(":") for a in sys.argv[1:]]:
    run.load(ck, tag=tag); mujoco.mj_forward(run.m, run.d)
    F = run.F
    tl = F.local(run.tail()) * 1000
    an = F.local(run.pts("anchor")) * 1000
    # last downward crossing of V = 0 (passage-side leg)
    idx = [i for i in range(len(tl) - 1) if tl[i, 1] >= 0 > tl[i + 1, 1]]
    out = []
    for i in idx:
        t = tl[i, 1] / (tl[i, 1] - tl[i + 1, 1]); p = tl[i] + (tl[i + 1] - tl[i]) * t; out.append(np.round(p, 1).tolist())
    # anchor near the crossing: anchor point with min |U - Ucross|
    j = int(np.argmin(np.abs(an[:, 0] - out[-1][0]))) if out else 0
    s = run.status("p", quiet=True)
    print(f"{tag} {ck}: V=0 crossings {out}  anchor there {np.round(an[j],1).tolist()}  anchor U range {an[:,0].min():.1f}..{an[:,0].max():.1f} "
          f"sig {s['signature']} tip {s['tip_local_mm']}", flush=True)
