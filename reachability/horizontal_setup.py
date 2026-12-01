"""
horizontal_setup.py - the racket lying FLAT, as on a real stringing machine.

This does not change any of the original files. It takes the vertical scene
from build_scene.build_spec() (same Panda, same racket, same 70 holes, same
probe, same collision model) and only moves things:
  - the racket is rotated to lie flat (string plane horizontal),
  - the hole markers are placed at the new hole positions,
  - the robot base can be put anywhere around the racket.

World layout used here (all in meters):
  - The racket head center is at (0, 0, height). The racket's own axes are
    the world axes: +x toward the tip of the head, +y across, +z up.
  - The robot base stands on the floor (z = 0) at (base_x, base_y), turned
    so that it faces the head center.
  - "height" = how high the racket is above the surface the robot stands on.

The "current" setup is the same relative placement as the vertical scene:
robot 0.45 m in front of the head center, on the tip side, racket 0.25 m up.
"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from build_scene import build_spec, load_holes  # noqa: E402  (reuse the original scene builder)

CURRENT_BASE = (0.45, 0.0)      # robot base (x, y) relative to the head center
CURRENT_HEIGHT = 0.25           # racket height above the robot's floor


def base_yaw(base_x, base_y):
    """Turn the robot so its front (+x of link0) points at the head center."""
    return math.atan2(-base_y, -base_x)


def yaw_quat(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def horizontal_holes(height=CURRENT_HEIGHT):
    """The 70 holes with 'world' coordinates for the flat racket.
    Local racket coordinates stay exactly the same; world = local + (0, 0, height)."""
    holes = []
    for h in load_holes()["holes"]:
        h2 = {k: v for k, v in h.items() if k != "world"}
        loc = h["local"]
        lift = np.array([0.0, 0.0, height])
        h2["world"] = {
            "center": (np.array(loc["center"]) + lift).tolist(),
            "entry": (np.array(loc["entry"]) + lift).tolist(),
            "exit": (np.array(loc["exit"]) + lift).tolist(),
            "direction": list(loc["direction"]),
        }
        holes.append(h2)
    return holes


def build_horizontal_spec(height=CURRENT_HEIGHT, base=CURRENT_BASE):
    spec = build_spec()

    # Racket: lying flat, head center at (0, 0, height).
    racket = spec.body("racket")
    racket.pos = [0.0, 0.0, height]
    racket.quat = [1.0, 0.0, 0.0, 0.0]

    # Remove things that were placed for the vertical racket.
    spec.delete(spec.geom("stand"))
    for site in list(spec.sites):
        if site.name.startswith("hole_"):
            spec.delete(site)
    spec.delete(spec.camera("hole_view"))

    # New hole markers (green = entry, red = exit), same as the vertical scene.
    for h in horizontal_holes(height):
        spec.worldbody.add_site(name=f"hole_{h['name']}_entry", pos=h["world"]["entry"],
                                size=[0.0025, 0, 0], rgba=[0.1, 0.9, 0.1, 0.8])
        spec.worldbody.add_site(name=f"hole_{h['name']}_exit", pos=h["world"]["exit"],
                                size=[0.0015, 0, 0], rgba=[0.9, 0.1, 0.1, 0.8])

    # A post under the handle, like the clamp of a stringing machine (looks only, no physics).
    spec.worldbody.add_geom(name="stand", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                            pos=[-0.42, 0.0, (height - 0.013) / 2], size=[0.02, (height - 0.013) / 2, 0],
                            rgba=[0.5, 0.5, 0.5, 1], contype=0, conaffinity=0)

    # Robot base.
    link0 = spec.body("link0")
    link0.pos = [base[0], base[1], 0.0]
    link0.quat = yaw_quat(base_yaw(*base))

    spec.worldbody.add_camera(name="top_view", pos=[0.0, 0.0, height + 1.6], xyaxes=[1, 0, 0, 0, 1, 0])
    return spec


def place(model, base, height):
    """Move the robot base and the racket height in an already compiled model.
    (Much faster than rebuilding the model; used by the base-position search.)"""
    model.body_pos[model.body("link0").id] = [base[0], base[1], 0.0]
    model.body_quat[model.body("link0").id] = yaw_quat(base_yaw(*base))
    model.body_pos[model.body("racket").id] = [0.0, 0.0, height]


def save_scene(path, height=CURRENT_HEIGHT, base=CURRENT_BASE):
    spec = build_horizontal_spec(height, base)
    spec.compile()
    Path(path).write_text(spec.to_xml())


if __name__ == "__main__":
    out = PROJECT / "reachability" / "scene_horizontal_current.xml"
    save_scene(out)
    print(f"Saved {out.relative_to(PROJECT)}")
