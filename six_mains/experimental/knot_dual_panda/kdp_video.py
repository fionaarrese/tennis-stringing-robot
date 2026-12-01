r"""kdp_video.py - renders the diagnostic handoff video from RECORDED MuJoCo states (separate from physics):
states_h2 (H0 grasp, H1 push by Panda 2, H2 Panda 1 grasps below) up to the end of H2, then states_f3 (F3: Panda 2 releases
only after Panda 1 holds - no springback - backs off, regrasps the grommet-side leg; F4 feed stopped on Panda 1 grip slip).
Output research_videos/knot_dual_panda/dual_handoff_diagnostic.mp4 (refuses to overwrite).
"""
import pickle

import kdp_core as C
import kdp_run as KR


def main():
    pl = KR.placement()
    run = KR.make_run("_video", pl)
    with open(C.CK / "states_h2.pkl", "rb") as f:
        a = pickle.load(f)
    with open(C.CK / "states_f3.pkl", "rb") as f:
        b = pickle.load(f)
    with open(C.CK / "dual_h2_after_H2.pkl", "rb") as f:
        t_h2 = pickle.load(f)["time"]
    states = [s for s in a if s[0] <= t_h2 + 1e-6] + [s for s in b if s[0] > t_h2 + 1e-6]
    states = states[::2]
    KR.render(run, states, C.VID / "dual_handoff_diagnostic.mp4", fps=10,
              title="DIAGNOSTIC (partial): two Pandas - push, secure receive, release without springback, loop regrasp; "
                    "pull-through NOT completed")
    print("frames", len(states))


if __name__ == "__main__":
    main()
