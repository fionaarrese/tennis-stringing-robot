"""
run_solidworks_v3.py - build the v3 racket in SolidWorks (needs SolidWorks installed) and export it.

    .venv\\Scripts\\python.exe racket_v3\\run_solidworks_v3.py

Runs solidworks/v3/make_racket_v3.swb through the SolidWorks COM API. Only files in solidworks/v3/
are written; the v2 part in solidworks/ is not touched.
"""
import time
from pathlib import Path

import pythoncom
import win32com.client

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "solidworks" / "v3"
MACRO = OUT / "make_racket_v3.swb"

sw = win32com.client.Dispatch("SldWorks.Application")
sw.Visible = True
sw.CloseAllDocuments(True)          # an open previous version would keep its files locked
for f in OUT.glob("racket_v3_solidworks*"):
    f.unlink()
err = win32com.client.VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)
t0 = time.time()
ok = sw.RunMacro2(str(MACRO), "", "main", 1, err)
print(f"RunMacro2 returned {ok}, error code {err.value}, {time.time() - t0:.0f} s")
doc = sw.ActiveDoc
feat, cuts, extr = doc.FirstFeature, 0, 0
while feat is not None:
    t = feat.GetTypeName2
    cuts += t == "ICE" and feat.Name.startswith("Cut")
    extr += feat.Name.startswith(("Boss", "Extrude"))
    feat = feat.GetNextFeature
print(f"features: {extr} extrusions, {cuts} hole cuts")
for f in sorted(OUT.glob("racket_v3_solidworks*")):
    print("wrote", f.name, f.stat().st_size, "bytes")
