"""check_replay_data.py - replay availability check (no physics, no window).

Every step the replay viewer offers must have its frames file, and each file must open with the joint-position array the
viewer reads. Also checks the two recordings used by the final video and the validated checkpoints in the data pack.

    .venv\\Scripts\\python.exe tests\\check_replay_data.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "six_mains"))


def main():
    import replay_viewer as RV           # importing only builds the step table (no window, no model)
    pack = (ROOT / "docs" / "audit" / "pack_mains.txt").read_text().split()
    missing = [p for p in pack if not (ROOT / p).exists()]
    bad, frames = [], 0
    for g, s, f in RV.STEPS:
        try:
            with np.load(f) as z:
                q = z["qpos"] if "qpos" in z.files else z[z.files[0]]
                frames += len(q)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{g}/{s}: {type(e).__name__} {e}")
    print(f"replay steps available: {len(RV.STEPS)} (frames {frames}, {frames / 30 / 60:.1f} min of simulated time)")
    print(f"data pack files present: {len(pack) - len(missing)}/{len(pack)}")
    for m in missing[:10]:
        print("MISSING", m)
    for b in bad[:10]:
        print("UNREADABLE", b)
    sys.exit(1 if (missing or bad or not RV.STEPS) else 0)


if __name__ == "__main__":
    main()
