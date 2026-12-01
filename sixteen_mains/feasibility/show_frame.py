r"""show_frame.py <recording.npz> <string_m> <time_s> <out.png> [lookat_hole] [azimuth] [elevation] [distance]
Renders one recorded frame of a feasibility test (for checking the set-ups and for the report)."""
import sys
import numpy as np
import mujoco
from PIL import Image
import rig
from rig import scene_fc

rec, L, t, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
hole = sys.argv[5] if len(sys.argv) > 5 else "M05-throat"
az, el, dist = (float(x) for x in (sys.argv[6:9] if len(sys.argv) > 8 else (60, -35, 0.25)))
scene_fc.L_TOT = L
spec = scene_fc.build_spec()
spec.visual.global_.offwidth = 1600
spec.visual.global_.offheight = 1200
m = spec.compile()
d = mujoco.MjData(m)
r = np.load(rec)
k = int(np.argmin(np.abs(r["t"] - t)))
d.qpos[:] = r["qpos"][k]
mujoco.mj_forward(m, d)
ren = mujoco.Renderer(m, 1200, 900)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = scene_fc.hole_world(hole)["entry"]
cam.azimuth, cam.elevation, cam.distance = az, el, dist
ren.update_scene(d, cam)
Image.fromarray(ren.render()).save(out)
print("frame t =", r["t"][k])
