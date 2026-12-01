r"""
fine_string_throat.py - Stage 2, test 1: does a more flexible string model (2.5 mm pieces instead of 5 mm)
bend through the angled / blocked throat holes without unrealistic penetration into the frame?

Same physics tests as sixteen_mains/feasibility/test_throat.py (same robot, gripper, approaches, limits), but
the test string is made of 2.5 mm pieces (in the full run only the last ~10 cm at each end would be fine;
the short test string is all 'end'). Same bending stiffness E*I and the same real weight per metre; the
piece mass scale keeps the per-piece mass of milestone 1, as for the 5 mm pieces (string_model.mass_scale).
Results go to stage2/results/ (the feasibility results are not overwritten).

    .venv\Scripts\python.exe sixteen_mains\stage2\fine_string_throat.py insert M05 35 0 8 30 0
    .venv\Scripts\python.exe sixteen_mains\stage2\fine_string_throat.py pullout M04 40 60 0 0 6
    (add  seg=<mm>  as the last argument to choose another piece length, default 2.5)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "feasibility"))
import rig  # noqa: E402
from rig import scene_fc  # noqa: E402

seg = 2.5
args = [a for a in sys.argv[1:] if not a.startswith("seg=")]
for a in sys.argv[1:]:
    if a.startswith("seg="):
        seg = float(a[4:])
scene_fc.SEG = seg / 1000
rig.OUT = HERE / "results" / f"seg{seg:g}mm"
import test_throat  # noqa: E402

if __name__ == "__main__":
    kind, main = args[0], args[1]
    a = [float(x) for x in args[2:]]
    if kind == "insert":
        test_throat.test_insert(main, a[0], a[1], a[2] / 1000, a[3], a[4])
    else:
        test_throat.test_pull_out(main, a[0] / 1000, a[1], a[2], a[3], *(x / 1000 for x in a[4:5]))
