r"""kpr_test.py - refined-knot-physics validation (2026-11-27). Variants (ablation):
  base_5mm     elastic, 5 mm pieces (= baseline material; straight rest)       [previous Phase-1 = this, not repeated]
  plastic_5mm  A only
  fine_el      B only (1.5 mm in the knot region, elastic, straight rest)
  combined     A + B
    .venv\Scripts\python.exe six_mains\experimental\knot_physics_refined\kpr_test.py combined [--check]
Protocol (normal physics; only the listed external loads):
  S0 settle 1 s | S1 tip pull 5/10/20 N (0.3 s ramp + 0.4 s hold each; standing part held by the clamp weld)
  S2 release 0.2 s + 1 s watch | S3 clamp weld OFF, inner end pulled into the bed 5/10/20 N (0.3 s + 1 s each)
  S4 unload 0.2 s + 2 s watch
Per-step monitor: string-string (pieces > 4 mm of arc apart, tail-anchor), string-racket, string-machine overlap vs 0.625 mm,
robot contact, NaN. Saves to checkpoints/knot_physics_refined/ and results/ here only.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kpr_scene as KS  # noqa: E402
import kpr_model as KM  # noqa: E402
import kpr_geom as G  # noqa: E402

SIX = HERE.parents[1]
CK = SIX / "checkpoints" / "knot_physics_refined"
RES = HERE / "results"
OVERLAP = 0.000625
VARIANTS = {"base_5mm": dict(fine=0.0, plastic=False), "plastic_5mm": dict(fine=0.0, plastic=True),
            "fine_el": dict(fine=0.0015, plastic=False), "combined": dict(fine=0.0015, plastic=True),
            "combined_g": dict(fine=0.0015, plastic=True, grommet=True),
            "parnell_g": dict(fine=0.0015, plastic=True, grommet=True, knot="parnell", fine_len=0.150),
            "dhh_g": dict(fine=0.0015, plastic=True, grommet=True, knot="double_half_hitch", fine_len=0.140)}
EXPECTS = {"half_hitch": ["T-", "A-", "A+", "T+"]}
EXPECT = ["T-", "A-", "A+", "T+"]


class Stop(Exception):
    pass


class Test:
    def __init__(self, variant, tag=""):
        self.variant, self.tag = variant, tag
        v = VARIANTS[variant]
        F = self.F = KS.Frame()
        self.knot = v.get("knot", "half_hitch")
        self.pts0 = KS.tail_points(F, fine_seg=v["fine"], fine_len=v.get("fine_len", 0.100), knot=self.knot)
        self.expect = EXPECTS.get(self.knot)
        self.apts0 = KS.chords_var(KS.anchor_curve(F), lambda a: KS.ANCHOR_SEG)
        m, d, J = self.m, self.d, self.J = KS.build(F, self.pts0, self.apts0, v["fine"], v["plastic"], grommet=v.get("grommet", False))
        self.plast = KM.Plasticity(m, J) if v["plastic"] else None
        self.tg, self.ag = self._geoms("tail"), self._geoms("anchor")
        self.n = len(self.tg)
        segs = np.linalg.norm(np.diff(self.pts0, axis=0), axis=1)
        self.arc_c = {g: a for g, a in zip(self.tg, np.cumsum(segs) - segs / 2)}
        asegs = np.linalg.norm(np.diff(self.apts0, axis=0), axis=1)
        self.arc_c.update({g: 10 + a for g, a in zip(self.ag, np.cumsum(asegs) - asegs / 2)})
        self.str = set(self.tg) | set(self.ag)
        self.tset = set(self.tg)
        self.racket = {g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col")}
        self.gromm = {g for g in range(m.ngeom) if m.geom(g).name.startswith("grommet_")}
        rb = {b for b in range(m.nbody) if any(k in m.body(b).name for k in ("link", "hand", "finger"))}
        self.robot = {g for g in range(m.ngeom) if m.geom_bodyid[g] in rb}
        self.tip_body = m.body(f"tail_{self.n - 1}").id
        self.in_body = m.body("tail_0").id
        self.eq_clamp = m.equality("kpr_clamp").id
        self.dir_tip = KS.unit(self.pts0[-1] - self.pts0[-2])
        self.din = KS.unit(F.hole["dir"])
        self.mon = {"max_ss_overlap_mm": 0.0, "max_ss_where": None, "max_racket_overlap_mm": 0.0, "max_machine_overlap_mm": 0.0,
                    "max_ss_force_N": 0.0, "max_racket_force_N": 0.0, "max_speed_mm_s": 0.0,
                    "max_grommet_overlap_mm": 0.0, "max_grommet_force_N": 0.0, "max_racket_where": None}
        self.log, self.f6, self._v = [], np.zeros(6), 0.0

    def _geoms(self, p):
        out, i = [], 0
        while True:
            try:
                out.append(self.m.geom(f"{p}_g{i}").id)
            except KeyError:
                return out
            i += 1

    def pts(self, prefix):
        m, d = self.m, self.d
        gs = self.tg if prefix == "tail" else self.ag
        P = []
        for g in gs:
            z = d.geom_xmat[g].reshape(3, 3)[:, 2]
            P.append(d.geom_xpos[g] - z * m.geom_size[g][1])
        g = gs[-1]
        P.append(d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1])
        return np.array(P)

    # ---------------------------------------------------------------------------------------------------------------
    def gaps(self, T, A):
        """min surface gaps: tail-tail (> 4 mm of arc apart), tail-anchor."""
        segs = np.linalg.norm(np.diff(T, axis=0), axis=1)
        arc = np.cumsum(segs) - segs / 2
        D = G.seg_dist(T, T) - 2 * KM.R
        ii = np.arange(len(arc))
        far = (np.abs(arc[:, None] - arc[None]) > 0.004) & (np.abs(ii[:, None] - ii[None]) > 1)
        tt = float(D[far].min()) if far.any() else 1.0
        ta = float((G.seg_dist(T, A) - 2 * KM.R).min())
        return round(tt * 1000, 3), round(ta * 1000, 3)

    def metrics(self, label):
        F, d = self.F, self.d
        T, A = self.pts("tail"), self.pts("anchor")
        nin = int(np.argmin(np.linalg.norm(T - F.hole["entry"], axis=1)))
        LA = F.local(A)[:, 2]
        out_i = np.nonzero(LA > -2.5e-3)[0]                     # the anchor's outside span only (not its legs in the holes)
        Ao = A[out_i[0]:out_i[-1] + 1]
        tp = G.topology(F, T, Ao, first=max(nin - 1, 0))
        self._cross = tp["crossings"]
        tt, ta = self.gaps(T[max(nin - 1, 0):], A)
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(T, axis=0), axis=1))])
        sm = np.linspace(0, arc[-1], 6000)
        Pm = np.column_stack([np.interp(sm, arc, T[:, k]) for k in range(3)])
        at_mouth = float(sm[np.argmin(np.linalg.norm(Pm - F.hole["entry"], axis=1))])
        L = F.local(T) * 1000
        near = np.nonzero((np.abs(L[:, 0]) < 7) & (np.hypot(L[:, 1], L[:, 2]) < 2.2))[0]
        r = {"label": label, "t": round(float(d.time), 4), "signature": tp["signature"], "topology_ok": tp["signature"] == (self.expect or self.sig0),
             "tail_tail_gap_mm": tt, "tail_anchor_gap_mm": ta, "arc_inner_to_mouth_mm": round(at_mouth * 1000, 2),
             "pieces_touching_anchor": len(near), "wrap_U_mm": round(float(L[near, 0].mean()), 2) if len(near) else None,
             "tip_local_mm": np.round(L[-1], 1).tolist(), "energy_pot_J": round(float(d.energy[0]), 5),
             "energy_kin_J": round(float(d.energy[1]), 6), "speed_mm_s": round(self._v * 1000, 2)}
        if self.plast:
            st, vb = self.plast.plastic_angle(self.m)
            r.update(plastic_dissipated_J=round(self.plast.dissipated, 5), max_elastic_moment_Nm=round(self.plast.max_elastic_moment, 4),
                     yield_events=self.plast.yield_events, max_new_plastic_rotation_deg=round(float(vb.max()), 1),
                     max_permanent_curvature_per_mm=round(float(np.max(np.radians(st) / (self.J.lm * 1000))), 3))
        else:
            e = np.linalg.norm(self.J.elastic(self.m, d), axis=1)
            r.update(max_elastic_moment_Nm=round(float((self.J.k * e).max()), 4))
        return r

    def step(self, label):
        m, d = self.m, self.d
        mujoco.mj_step(m, d)
        if self.plast:
            self.plast.update(m, d)
        if not np.all(np.isfinite(d.qpos)):
            raise Stop(f"NaN during '{label}'")
        mo = self.mon
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = c.geom1, c.geom2
            sa, sb = a in self.str, b in self.str
            if not (sa or sb):
                continue
            ov = -c.dist
            if sa and sb:
                same = (a in self.tset) == (b in self.tset)
                if same and abs(self.arc_c[a] - self.arc_c[b]) < 0.004:
                    continue
                mujoco.mj_contactForce(m, d, i, self.f6)
                mo["max_ss_force_N"] = max(mo["max_ss_force_N"], round(float(self.f6[0]), 3))
                if ov * 1000 > mo["max_ss_overlap_mm"]:
                    mo["max_ss_overlap_mm"] = round(ov * 1000, 3)
                    mo["max_ss_where"] = [m.geom(a).name, m.geom(b).name, label, round(float(d.time), 4)]
                if ov > OVERLAP:
                    raise Stop(f"string-string overlap {ov * 1000:.3f} mm ({m.geom(a).name}/{m.geom(b).name}) at t {d.time:.4f} during '{label}'")
            else:
                o, s_ = (b, a) if sa else (a, b)
                if o in self.robot:
                    raise Stop(f"robot contact {m.body(m.geom_bodyid[o]).name} with {m.geom(s_).name} during '{label}'")
                if o in self.racket or o in self.gromm:
                    mujoco.mj_contactForce(m, d, i, self.f6)
                    fk = "max_racket_force_N" if o in self.racket else "max_grommet_force_N"
                    mo[fk] = max(mo[fk], round(float(self.f6[0]), 3))
                key = "max_racket_overlap_mm" if o in self.racket else ("max_grommet_overlap_mm" if o in self.gromm else "max_machine_overlap_mm")
                if key == "max_racket_overlap_mm" and ov * 1000 > mo[key]:
                    mo["max_racket_where"] = [m.geom(o).name, m.geom(s_).name, np.round(self.F.local(c.pos)[0] * 1000, 1).tolist(), label]
                mo[key] = max(mo[key], round(ov * 1000, 3))
                if ov > OVERLAP:
                    raise Stop(f"string-{key.split('_')[1]} overlap {ov * 1000:.3f} mm on {m.geom(o).name} "
                               f"by {m.geom(s_).name} at t {d.time:.4f} during '{label}'")
        if d.time - getattr(self, "_tv", -1) > 0.01:
            self._tv = d.time
            v = 0.0
            for g in self.tg[::2]:
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g], self.f6, 0)
                v = max(v, float(np.linalg.norm(self.f6[3:])))
            self._v = v
            mo["max_speed_mm_s"] = max(mo["max_speed_mm_s"], round(v * 1000, 1))

    def run_for(self, T, label, f_tip=(0, 0), f_in=(0, 0), quiet=False):
        d = self.d
        n = int(round(T / KS.DT))
        for k in range(n):
            s = (k + 1) / n
            d.xfrc_applied[self.tip_body, :3] = self.dir_tip * (f_tip[0] + (f_tip[1] - f_tip[0]) * s)
            d.xfrc_applied[self.in_body, :3] = self.din * (f_in[0] + (f_in[1] - f_in[0]) * s)
            self.step(label)
            if self.rec is not None and k % 50 == 0:
                self.frame(label, f_tip[0] + (f_tip[1] - f_tip[0]) * s, f_in[0] + (f_in[1] - f_in[0]) * s)
        r = self.metrics(label)
        r["f_tip_N"], r["f_inner_N"], r["monitor"] = f_tip[1], f_in[1], dict(self.mon)
        self.log.append(r)
        if not quiet:
            print(json.dumps({k: r.get(k) for k in ("label", "t", "signature", "tail_anchor_gap_mm", "tail_tail_gap_mm",
                                                     "arc_inner_to_mouth_mm", "wrap_U_mm", "speed_mm_s", "max_elastic_moment_Nm",
                                                     "plastic_dissipated_J")}, default=str),
                  "| ss", self.mon["max_ss_overlap_mm"], self.mon["max_ss_force_N"], "rk", self.mon["max_racket_overlap_mm"],
                  "gr", self.mon["max_grommet_overlap_mm"], self.mon["max_grommet_force_N"], flush=True)
        return r

    rec = None

    def frame(self, label, ft, fi):
        from PIL import Image, ImageDraw
        img = Image.fromarray(self.shot("", out=True))
        dr = ImageDraw.Draw(img)
        txt = [f"REFINED STRING MODEL (experimental) - ASSISTED INITIALIZATION: knot placed by hand, NOT tied by the robot",
               f"t = {self.d.time:5.2f} s   {label}   tip pull {ft:4.1f} N   standing-part load {fi:4.1f} N",
               f"{self.knot.replace('_', ' ')} + experimental grommet, plastic bending + 1.5 mm pieces | crossings: {' '.join(self.log[-1]['signature']) if self.log else ''}"]
        for i, t_ in enumerate(txt):
            dr.rectangle([0, 18 * i, 1280, 18 * i + 17], fill=(0, 0, 0))
            dr.text((6, 18 * i + 2), t_, fill=(255, 255, 255))
        self.rec.append(np.asarray(img))

    def save(self, name):
        CK.mkdir(parents=True, exist_ok=True)
        d, m = self.d, self.m
        with open(CK / f"{self.variant}{self.tag}_{name}.pkl", "wb") as f:
            pickle.dump({"qpos": d.qpos.copy(), "qvel": d.qvel.copy(), "time": d.time, "eq_active": d.eq_active.copy(),
                         "qpos_spring": m.qpos_spring.copy(), "variant": self.variant, "pts0": self.pts0, "apts0": self.apts0}, f)
        self.shot(name)

    def shot(self, name, out=None):
        try:
            import imageio.v2 as iio
            m, d = self.m, self.d
            if not hasattr(self, "_ren"):
                self._ren = mujoco.Renderer(m, 480, 640)
            RES.mkdir(parents=True, exist_ok=True)
            imgs = []
            for el, dist in ((-12, 0.045), (-75, 0.05)):
                cam = mujoco.MjvCamera()
                cam.lookat[:] = self.F.O + self.F.v * -0.004 + self.F.u * -0.004
                w = self.F.w
                cam.azimuth = float(np.degrees(np.arctan2(-w[1], -w[0])))
                cam.elevation, cam.distance = el, dist
                self._ren.update_scene(d, cam)
                imgs.append(self._ren.render().copy())
            img = np.concatenate(imgs, axis=1)
            if out is not None:
                return img
            iio.imwrite(RES / f"{self.variant}{self.tag}_{name}.png", img)
        except Exception as e:
            print("screenshot skipped:", repr(e)[:160])

    sig0 = None

    def check(self):
        m, d = self.m, self.d
        T = self.pts0
        segs = np.linalg.norm(np.diff(T, axis=0), axis=1)
        mass = sum(m.body_mass[m.geom_bodyid[g]] for g in self.tg)
        net = sum(m.body_mass[m.geom_bodyid[g]] * (1 - m.body_gravcomp[m.geom_bodyid[g]]) for g in self.tg)
        bend = KS_bend(self.pts0)
        r = self.metrics("init")
        if self.expect is None:
            self.sig0 = r["signature"]               # designed knot: checked below and in the report, then held to it
        fg = G.frame_gap(m, d, self.tg + self.ag)
        over = [(m.geom(c.geom1).name, m.geom(c.geom2).name, round(-c.dist * 1000, 3)) for c in d.contact[:d.ncon]
                if (c.geom1 in self.str or c.geom2 in self.str) and c.dist < 0]
        info = {"variant": self.variant, "tail_pieces": self.n, "tail_length_mm": round(float(segs.sum()) * 1000, 1),
                "piece_lengths_mm": sorted({round(float(s) * 1000, 2) for s in segs}),
                "fine_pieces": int(np.sum(segs < 0.004)), "anchor_pieces": len(self.ag),
                "tail_inertial_mass_g": round(mass * 1000, 2), "tail_net_weight_g": round(net * 1000, 3),
                "real_weight_g_(1380 kg/m3, cylinder)": round(1380 * np.pi * KM.R ** 2 * segs.sum() * 1000, 3),
                "joint_stiffness_Nm_per_rad": [round(float(self.J.k.min()), 4), round(float(self.J.k.max()), 4)],
                "EI_check_k_times_lmean": round(float(np.max(np.abs(self.J.k * self.J.lm - KM.EI)) / KM.EI), 6),
                "max_bend_deg": round(float(bend.max()), 1), "M_p_Nm": round(KM.M_P, 4), "tau_kv_ms": round(KM.TAU_KV * 1000, 3),
                "topology": r["signature"], "tail_tail_gap_mm": r["tail_tail_gap_mm"], "tail_anchor_gap_mm": r["tail_anchor_gap_mm"],
                "frame_gap_mm": round(fg[0] * 1000, 3) if fg[1] is not None else None,
                "frame_gap_geom": m.geom(fg[1]).name if fg[1] is not None else None, "overlaps_at_t0": over,
                "max_elastic_moment_Nm_t0": r["max_elastic_moment_Nm"]}
        print(json.dumps(info, default=str))
        return info

    def run(self, f_tight=(5.0, 10.0, 20.0), f_hold=(5.0, 10.0, 20.0)):
        t0 = time.time()
        out = {"variant": self.variant, "init": self.check()}
        self.log.append(self.metrics("init"))
        self.save("init")
        try:
            for k in range(10):
                self.run_for(0.1, f"S0 settle {100 * (k + 1)} ms", quiet=k < 9)
                if not self.log[-1]["topology_ok"]:
                    raise Stop(f"knot topology changed during the settle at t {self.d.time:.2f} s: {self.log[-1]['signature']}")
            self.save("after_S0")
            prev = 0.0
            for F_ in f_tight:
                self.run_for(0.3, f"S1 tighten ramp {F_:.0f} N", f_tip=(prev, F_))
                self.run_for(0.4, f"S1 tighten hold {F_:.0f} N", f_tip=(F_, F_))
                prev = F_
            self.save("after_S1")
            self.run_for(0.2, "S2 release ramp", f_tip=(prev, 0))
            self.run_for(1.0, "S2 watch")
            self.save("after_S2")
            self.d.eq_active[self.eq_clamp] = 0
            prev = 0.0
            for L_ in f_hold:
                self.run_for(0.3, f"S3 load ramp {L_:.0f} N", f_in=(prev, L_))
                self.run_for(1.0, f"S3 load hold {L_:.0f} N", f_in=(L_, L_))
                prev = L_
            self.save("after_S3")
            self.run_for(0.2, "S4 unload ramp", f_in=(prev, 0))
            for k in range(4):
                self.run_for(0.5, f"S4 watch {k + 1}")
            self.save("after_S4")
            out["completed"] = True
        except Stop as e:
            out["completed"], out["stop"] = False, str(e)
            print("STOP", e)
            self.log.append(self.metrics("at stop"))
            self.save("at_stop")
        out.update(runtime_s=round(time.time() - t0, 1), monitor=self.mon, log=self.log)
        if self.rec:
            import imageio.v2 as iio
            vd = HERE.parents[2] / "research_videos" / "knot_physics_refined"
            vd.mkdir(parents=True, exist_ok=True)
            iio.mimwrite(vd / f"knot_{self.variant}{self.tag}.mp4", self.rec, fps=20, quality=8, macro_block_size=16)
            out["video"] = str(vd / f"knot_{self.variant}{self.tag}.mp4")
        RES.mkdir(parents=True, exist_ok=True)
        (RES / f"kpr_{self.variant}{self.tag}.json").write_text(json.dumps(out, indent=1, default=str))
        print("DONE", out["completed"], out.get("stop", ""), out["runtime_s"], "s")
        return out


def KS_bend(P):
    d = np.diff(P, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    return np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--tag", default="")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tight", default="5,10,20")
    ap.add_argument("--hold", default="5,10,20")
    a = ap.parse_args()
    t = Test(a.variant, a.tag)
    if __import__("os").environ.get("KPR_RECORD"):
        t.rec = []
    t.check() if a.check else t.run(tuple(float(x) for x in a.tight.split(",")), tuple(float(x) for x in a.hold.split(",")))
