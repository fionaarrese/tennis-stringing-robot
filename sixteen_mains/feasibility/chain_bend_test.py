r"""
chain_bend_test.py - does the faster string model (sub-chains of 5 pieces instead of 10) behave like the
current one? Test rig for the STRING MODEL only (no robot), one model at a time.

How the string is built (two_mains/string_model.py): rigid 5 mm pieces joined by springy ball joints;
every CHAIN-th joint is instead a rigid weld between two sub-chains (that is what makes it fast). With
CHAIN = 10, 1 joint in 10 is rigid (over long lengths the string is ~11 % stiffer than the real E*I); with
CHAIN = 5, 1 in 5 (~25 % stiffer). Variants "5c" and "10c" compensate: the springy joints are made softer
by (CHAIN-1)/CHAIN, so that the overall bending stiffness equals the real E*I.

Tests (each variant):
  1 cantilever: 0.30 m of string held horizontally at one end, sagging under its real weight. Theory for
    a uniform beam: w L^4 / (8 E I) (small deflections). Measures the overall bending stiffness.
  2 loop tightening: the string runs through M08-throat and M07-throat with a loose loop outside the
    throat bridge (as after step A14); both ends are drawn toward the head at 5 mm/s (as A15) until the
    pull reaches 1 N or 100 mm. Pull force vs. travel, loop length/height, deepest string-frame overlap,
    sharpest bend, and the computing time per simulated second (noslip 10, Newton, 1 ms).

    .venv\Scripts\python.exe sixteen_mains\feasibility\chain_bend_test.py   -> results/chain_bend_test.json
"""
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "four_mains"))
import scene_fc  # noqa: E402
import string_model as SM  # noqa: E402
from string_model import STRING_E, STRING_R, add_string_pieces, resample, set_string_shape  # noqa: E402

OUT = HERE / "results"
SEG = 0.005
EI = STRING_E * math.pi * STRING_R ** 4 / 4
W = SM.STRING_DENSITY * math.pi * STRING_R ** 2 * 9.81          # real weight per metre (N/m)
DAMP_X = 1.0
VARIANTS = [("10", 10, False), ("5", 5, False), ("5c", 5, True), ("10c", 10, True)]


def compensate(m, prefix, chain):
    """Springy joints softer by (chain-1)/chain: the same compliance per length as a string with no rigid welds."""
    for j in range(m.njnt):
        if m.joint(j).name.startswith(f"{prefix}_j"):
            m.jnt_stiffness[j] *= (chain - 1) / chain


def ends_handles(spec):
    spec.body("string_0").add_site(name="tail_end", pos=[0, 0, -SEG / 2])
    for name, site in (("handle_tail", "tail_end"), ("handle_tip", "string_tip")):
        spec.worldbody.add_body(name=name, mocap=True).add_site(name=name + "_s", size=[0.001, 0, 0])
        spec.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, name=name, name1=name + "_s", name2=site,
                          objtype=mujoco.mjtObj.mjOBJ_SITE, solref=[0.005, 1])


def eq_force(m, d, name):
    eid = m.equality(name).id
    rows = [i for i in range(d.nefc) if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and d.efc_id[i] == eid]
    return float(np.linalg.norm(d.efc_force[rows])) if rows else 0.0


# ---------------------------------------------------------------------------------------------------
def cantilever(chain, comp):
    """In the real scene (same solver settings as the run), in free air beside the machine."""
    L = 0.30
    spec = scene_fc.build_spec(with_string=False)
    spec.option.noslip_iterations = 10
    n = int(round(L / SEG))
    p0 = np.array([0.45, -0.60, 1.40])
    add_string_pieces(spec, [SEG] * n, p0, [1, 0, 0], chain=chain)
    q0 = SM.mat2quat(SM._rot_between(np.array([0, 0, 1.0]), np.array([1.0, 0, 0])))
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name="hold", name1="world", name2="string_0",
                      objtype=mujoco.mjtObj.mjOBJ_BODY, solref=[0.002, 1],
                      data=[0, 0, 0, *(p0 + [SEG / 2, 0, 0]), *q0, 1])
    m = spec.compile()
    if comp:
        compensate(m, "string", chain)
    sd = [m.jnt_dofadr[j] + k for j in range(m.njnt) if m.joint(j).name.startswith("string_j") for k in range(3)]
    m.dof_damping[sd] *= DAMP_X
    d = mujoco.MjData(m)
    scene_fc.machine_state(m, d)
    tip = m.site("string_tip").id
    hist = []
    k = 0
    while d.time < 15.0:
        mujoco.mj_step(m, d)
        k += 1
        if k % 100 == 0:
            hist.append(p0[2] - d.site_xpos[tip][2])
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            return {"unstable": True}
    sag = float(np.mean(hist[-40:]))                  # mean over the last 4 s (any slow swing averages out)
    theory = W * (L - SEG) ** 4 / (8 * EI)
    return {"tip_sag_mm": round(sag * 1000, 2), "uniform_beam_theory_mm": round(theory * 1000, 2),
            "ratio_to_theory": round(sag / theory, 3), "swing_last_4s_mm": round((max(hist[-40:]) - min(hist[-40:])) * 1000, 2)}


# ---------------------------------------------------------------------------------------------------
def loop_path():
    """Wide relaxed loop in the string plane outside the throat bridge, from M08-throat to M07-throat
    (a bulb about 60 mm out; the throat arm is 77 mm out on these axes)."""
    a, b = scene_fc.hole_world("M08-throat"), scene_fc.hole_world("M07-throat")
    f = a["dir"]
    out = -f
    side = (b["entry"] - a["entry"]) / np.linalg.norm(b["entry"] - a["entry"])
    P0, P3 = a["entry"] + out * 0.002, b["entry"] + out * 0.002
    P1, P2 = P0 + out * 0.075 - side * 0.025, P3 + out * 0.075 + side * 0.025
    pts = [a["exit"] + f * 0.10, a["exit"], a["entry"]]
    for t in np.linspace(0, 1, 120):
        pts.append((1 - t) ** 3 * P0 + 3 * (1 - t) ** 2 * t * P1 + 3 * (1 - t) * t ** 2 * P2 + t ** 3 * P3)
    pts += [b["entry"], b["exit"], b["exit"] + f * 0.10]
    return np.array(pts)


def loop_tighten(chain, comp):
    path = resample(loop_path(), SEG)
    n = len(path) - 1
    spec = scene_fc.build_spec(with_string=False)
    spec.option.noslip_iterations = 10
    add_string_pieces(spec, [SEG] * n, path[0], path[1] - path[0], chain=chain)
    ends_handles(spec)
    m = spec.compile()
    if comp:
        compensate(m, "string", chain)
    d = mujoco.MjData(m)
    scene_fc.machine_state(m, d)
    for k in "AB":                                   # clamps out of the way
        d.qpos[m.jnt_qposadr[m.joint(f"tf7000_clamp{k}_lift").id]] = scene_fc.LIFT_DOWN
    set_string_shape(m, d, path)
    hs = {k: m.body(k).mocapid[0] for k in ("handle_tail", "handle_tip")}
    p0 = {"handle_tail": path[0].copy(), "handle_tip": path[-1].copy()}
    for k, i in hs.items():
        d.mocap_pos[i] = p0[k]
    mujoco.mj_forward(m, d)
    f = scene_fc.hole_world("M08-throat")["dir"]
    sg = np.array([m.geom(g).name.startswith("string_g") for g in range(m.ngeom)])
    rg = np.array([m.geom(g).name.startswith("racket_col_") for g in range(m.ngeom)])
    bodies = [m.body(f"string_{i}").id for i in range(n)]
    face = (scene_fc.hole_world("M08-throat")["entry"] + scene_fc.hole_world("M07-throat")["entry"]) / 2

    def loop_measure():
        pts = d.xpos[bodies]
        outside = (pts - face) @ (-f)
        sel = outside > 0
        return {"loop_length_mm": round(float(sel.sum() * SEG * 1000), 1),
                "reaches_out_mm": round(float(outside.max() * 1000), 1),
                "height_mm": round(float((pts[sel, 2] - scene_fc.ZR).max() * 1000), 1) if sel.any() else 0}

    def bend():
        R = d.xmat[bodies].reshape(-1, 3, 3)[:, :, 2]
        return float(np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", R[:-1], R[1:]), -1, 1))).max())

    rows, pen, t_wall = [], 0.0, 0.0
    settle, speed = 1.0, 0.005
    stop = None
    k = 0
    while True:
        travel = max(0.0, d.time - settle) * speed
        for name, i in hs.items():
            d.mocap_pos[i] = p0[name] + f * travel
        tw = time.perf_counter()
        mujoco.mj_step(m, d)
        t_wall += time.perf_counter() - tw
        k += 1
        if d.ncon:
            g = d.contact.geom[:d.ncon]
            sr = (sg[g[:, 0]] & rg[g[:, 1]]) | (sg[g[:, 1]] & rg[g[:, 0]])
            if sr.any() and d.time > 0.2:            # (after the first 0.2 s: the drawn start shape is not exact)
                pen = min(pen, float(d.contact.dist[:d.ncon][sr].min()))
        if k % 250 == 0:
            F = 0.5 * (eq_force(m, d, "handle_tail") + eq_force(m, d, "handle_tip"))
            rows.append({"t": round(d.time, 2), "drawn_mm": round(travel * 1000, 1), "pull_N": round(F, 3), **loop_measure(),
                         "max_bend_deg": round(bend(), 1)})
            if d.time > settle + 0.5 and F >= 1.0:
                stop = "pull reached 1 N"
                break
            if travel >= 0.060:
                stop = "drawn 60 mm"
                break
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            stop = "UNSTABLE"
            break
    return {"stopped_because": stop, "final": rows[-1], "deepest_string_frame_overlap_mm": round(-pen * 1000, 3),
            "computing_s_per_simulated_s": round(t_wall / d.time, 2), "pieces": n,
            "curve": rows[::max(1, len(rows) // 20)]}


def main():
    OUT.mkdir(exist_ok=True)
    rep = {"EI_Nm2": EI, "weight_N_per_m": W, "variants": {}}
    only = sys.argv[1:] or [v[0] for v in VARIANTS]
    for name, chain, comp in VARIANTS:
        if name not in only:
            continue
        t0 = time.time()
        r = {"chain": chain, "stiffness_compensated": comp, "cantilever": cantilever(chain, comp)}
        print(name, "cantilever", r["cantilever"], flush=True)
        r["loop_tightening"] = loop_tighten(chain, comp)
        print(name, "loop", {k: v for k, v in r["loop_tightening"].items() if k != "curve"}, f"({time.time()-t0:.0f} s)", flush=True)
        rep["variants"][name] = r
        (OUT / "chain_bend_test.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
