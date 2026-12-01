"""
generate_racket.py - the ACTIVE simulation racket is v3 (Wilson Blade 98 16x19 v9 reconstruction).

    .venv\\Scripts\\python.exe racket\\generate_racket.py

This file is a small adapter. The real generator is racket_v3/generate_racket_v3.py (see the
reference sources and the validation in racket_v3/). Running this file rebuilds v3 and copies its
outputs into racket/, where the simulations load them from:
  racket/racket_visual.stl, racket/racket_collision.json, racket/hole_data.json

Older scripts import a few names from here (oval_outline, in_material, BUTT_X, ...); they are
provided below with v3 geometry.

Previous versions: v1 in backups/v1_simple_racket/, v2 in backups/v2_blade_like/.
"""
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "racket_v3"
sys.path.insert(0, str(V3))

import generate_racket_v3 as v3  # noqa: E402
from generate_racket_v3 import (BEAM, BED_DENSE, BED_NORMAL, BUTT_X, FOOTPRINT_LOOPS, FRAME_WIDTH,  # noqa: E402,F401
                                HOLE_DIAMETER, RACKET_POS, RACKET_X_IN_WORLD, RACKET_Y_IN_WORLD, TIP_X,
                                in_material, point_in_polygon, polygon_area, x_from_tip)

VERSION = 3
FRAME_WALL = FRAME_WIDTH                           # frame width in the string plane (sides)
FRAME_DEPTH = BEAM                                 # 20.6 mm
HEAD_LENGTH = TIP_X - float(v3.RING_OUTER[:, 0].min())
HANDLE_TOP_X = x_from_tip(v3.GRIP_START_FROM_TIP)  # start of the grip
HANDLE_LENGTH = HANDLE_TOP_X - BUTT_X
HANDLE_WIDTH = 0.0345                              # grip width (photo)


def oval_outline(offset, n=720):
    """String-bed outline shifted `offset` outward (offset = FRAME_WALL/2 ~ middle of the side frame)."""
    idx = np.linspace(0, len(BED_DENSE), n, endpoint=False).astype(int)
    return BED_DENSE[idx] + BED_NORMAL[idx] * offset


def outline_loops():
    """All loops of the racket outline in the string plane (outside, string bed, throat opening)."""
    return FOOTPRINT_LOOPS


def throat_arm_corners(side):
    """v1/v2 drew separate throat arms; in v3 the throat is part of outline_loops()."""
    return np.zeros((0, 2))


def main():
    v3.main()
    for name in ("racket_visual.stl", "racket_collision.json", "hole_data.json"):
        shutil.copy2(V3 / name, HERE / name)
    print("Copied the v3 racket into racket/ (the active simulation racket).")


if __name__ == "__main__":
    main()
