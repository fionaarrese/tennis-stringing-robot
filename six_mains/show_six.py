r"""show_six.py <recording.npz> <time_s> <out.png> [lookat_hole] [azimuth elevation distance]  - one frame of the six-main run."""
import sys
import numpy as np
import mujoco
from PIL import Image
import six_run
from six_run import scene_fc

rec, t, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
hole = sys.argv[4] if len(sys.argv) > 4 else "M08-head"
az, el, dist = (float(x) for x in (sys.argv[5:8] if len(sys.argv) > 7 else (90, -60, 0.35)))
spec = scene_fc.build_spec()
spec.visual.global_.offwidth, spec.visual.global_.offheight = 1600, 1200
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
