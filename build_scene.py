"""
build_scene.py - puts the Franka Panda, the tennis racket and the probe into one MuJoCo model.

We do NOT edit any file inside mujoco_menagerie. Instead we load the original
Panda scene with MjSpec (MuJoCo's Python model editor) and add things to it:
  - the racket (visual mesh with real holes + box collision pieces), fixed in the world
  - green/red marker spheres at the entry/exit of all the racket holes
  - a thin rigid cylinder (the "probe" = tip of the tennis string) attached to the hand

Use it two ways:
  1) from another script:   from build_scene import build_model
  2) run it directly:       .venv\\Scripts\\python.exe build_scene.py
     -> writes scene_racket.xml, which you can open with
        .venv\\Scripts\\python.exe -m mujoco.viewer --mjcf=scene_racket.xml
"""
import json
from pathlib import Path

import mujoco
import numpy as np

from racket.generate_racket import BUTT_X, HANDLE_TOP_X, HANDLE_WIDTH

PROJECT = Path(__file__).resolve().parent
PANDA_DIR = PROJECT / "mujoco_menagerie" / "franka_emika_panda"
RACKET_DIR = PROJECT / "racket"

# Probe = tip of the tennis string (rigid, for now)
PROBE_RADIUS = 0.001     # 2 mm diameter -> 1 mm clearance in a 4 mm hole
PROBE_LENGTH = 0.100
PROBE_START = 0.095      # where the probe starts, measured from the hand along its z axis
                         # (the fingertips are about 0.10 m from the hand)

# Collision "teams" (bit masks). Two geoms touch if one's contype matches the
# other's conaffinity. The probe (2) touches the racket (3) but not the robot (1),
# so the fingers holding the probe do not fight with it.
ROBOT_BITS = 1
PROBE_BITS = 2
RACKET_BITS = 3


def load_holes():
    return json.loads((RACKET_DIR / "hole_data.json").read_text())


def build_spec():
    spec = mujoco.MjSpec.from_file(str(PANDA_DIR / "scene.xml"))
    # Absolute mesh folder, so the saved XML works from any directory.
    spec.meshdir = str(PANDA_DIR / "assets")

    # The real Panda controller cancels gravity internally. MuJoCo's equivalent
    # is "gravcomp": without it the arm sags a few millimeters under its own
    # weight, which is more than our 1 mm clearance.
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1.0

    hole_info = load_holes()
    pose = hole_info["racket_pose_in_world"]

    # ---- Racket (a body with no joint = welded to the world) ----
    spec.add_mesh(name="racket_visual", file=str(RACKET_DIR / "racket_visual.stl"))
    spec.add_material(name="racket_paint", rgba=[0.08, 0.15, 0.45, 1], specular=0.5)
    racket = spec.worldbody.add_body(name="racket", pos=pose["pos"], quat=pose["quat"])
    racket.add_geom(name="racket_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="racket_visual",
                    material="racket_paint", contype=0, conaffinity=0, group=2)

    collision = json.loads((RACKET_DIR / "racket_collision.json").read_text())
    for b in collision["boxes"]:
        racket.add_geom(name="racket_col_" + b["name"], type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=b["pos"], quat=b["quat"], size=b["size"],
                        contype=RACKET_BITS, conaffinity=RACKET_BITS,
                        group=3, rgba=[0.9, 0.3, 0.3, 0.5])
    # Convex pieces (used where holes go through the throat arms): small
    # meshes given only by their corner points.
    for piece in collision.get("convex_pieces", []):
        spec.add_mesh(name="racket_piece_" + piece["name"],
                      uservert=np.array(piece["vertices"]).flatten().tolist())
        racket.add_geom(name="racket_col_" + piece["name"], type=mujoco.mjtGeom.mjGEOM_MESH,
                        meshname="racket_piece_" + piece["name"],
                        contype=RACKET_BITS, conaffinity=RACKET_BITS,
                        group=3, rgba=[0.9, 0.3, 0.3, 0.5])

    # Stand under the handle (just so the racket is not floating; no physics).
    handle_center = np.zeros(3)
    mujoco.mju_rotVecQuat(handle_center, [(BUTT_X + HANDLE_TOP_X) / 2, 0, 0], pose["quat"])
    handle_center += pose["pos"]
    stand_height = handle_center[2] - HANDLE_WIDTH / 2
    spec.worldbody.add_geom(name="stand", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                            pos=[handle_center[0], handle_center[1], stand_height / 2],
                            size=[0.02, stand_height / 2, 0],
                            rgba=[0.5, 0.5, 0.5, 1], contype=0, conaffinity=0)

    # ---- Hole markers (sites never collide; they are only drawn) ----
    # Green = entry (outside of the frame), red = exit (inside of the head).
    for h in hole_info["holes"]:
        w = h["world"]
        spec.worldbody.add_site(name=f"hole_{h['name']}_entry", pos=w["entry"], size=[0.0025, 0, 0],
                                rgba=[0.1, 0.9, 0.1, 0.8])
        spec.worldbody.add_site(name=f"hole_{h['name']}_exit", pos=w["exit"], size=[0.0015, 0, 0],
                                rgba=[0.9, 0.1, 0.1, 0.8])

    # ---- Probe, rigidly attached to the hand ----
    hand = spec.body("hand")
    probe = hand.add_body(name="probe", pos=[0, 0, PROBE_START], gravcomp=1.0)
    probe.add_geom(name="probe", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   pos=[0, 0, PROBE_LENGTH / 2], size=[PROBE_RADIUS, PROBE_LENGTH / 2, 0],
                   mass=0.005, rgba=[1.0, 0.8, 0.1, 1],
                   contype=PROBE_BITS, conaffinity=PROBE_BITS)
    probe.add_site(name="probe_tip", pos=[0, 0, PROBE_LENGTH], size=[0.0015, 0, 0],
                   rgba=[1, 0, 1, 1])

    # A camera looking at the racket head from the side, slightly from above.
    head = np.array(pose["pos"])
    spec.worldbody.add_camera(name="hole_view", pos=head + [0, -0.55, 0.30],
                              xyaxes=[1, 0, 0, 0, 0.48, 0.88])
    return spec


def build_model():
    spec = build_spec()
    return spec, spec.compile()


if __name__ == "__main__":
    spec, model = build_model()
    out = PROJECT / "scene_racket.xml"
    out.write_text(spec.to_xml())
    print(f"Model OK: {model.nbody} bodies, {model.ngeom} geoms, {model.nu} actuators")
    print(f"Saved {out.name}. Open it with:")
    print(r"  .venv\Scripts\python.exe -m mujoco.viewer --mjcf=scene_racket.xml")
