import os, sys, numpy as np
site = sys.argv[1]; os.environ["KDO_SITE"] = site
import kdo_core as O
C = O.C
F = C.KS.Frame()
loc = lambda x: np.round(F.local(np.atleast_2d(x))[0] * 1000, 1)
h = F.hole_true
d = np.asarray(h["dir"]); dl = F.local(F.O + d / np.linalg.norm(d))[0]
print(site, "holes", C.KS.HOLE_T, C.KS.HOLE_A0, C.KS.HOLE_A1, "P0 world", np.round(F.O, 3), "u", np.round(F.u, 3), "w", np.round(F.w, 3))
print("  tie hole entry", loc(h["entry"]), "exit", loc(h["exit"]), "bore dir local (U,V,W)", np.round(dl, 2), "(U>0 = toward the anchor's far hole)")
print("  anchor h0", loc(F.h0_true["entry"] if hasattr(F, "h0_true") else F.h0["entry"]), "h1", loc(F.h1["entry"]))
