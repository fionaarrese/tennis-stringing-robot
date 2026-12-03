r"""kbd_side.py - where does the free tail pass THROUGH the loop? Spanning surface = fan of triangles from the loop centroid
over the closed loop strand (loop_idx pieces); segment-triangle intersections along the free tail (works for a non-planar,
collapsed loop). Reports the threading piece index vs the piece Panda 1 / Panda 2 hold.  python kbd_side.py <ck> [geo]"""
import json, sys
import numpy as np
import kbo_core as B, ksho_core as S, kbc_probe as KP, kbd_run as KD
K, C = S.K, S.C


def seg_tri(p, q, a, b, c):
    e1, e2, d = b - a, c - a, q - p
    h = np.cross(d, e2); det = e1 @ h
    if abs(det) < 1e-12:
        return None
    f = 1 / det; s = p - a; u = f * (s @ h)
    if u < 0 or u > 1:
        return None
    qq = np.cross(s, e1); v = f * (d @ qq)
    if v < 0 or u + v > 1:
        return None
    t = f * (e2 @ qq)
    return t if 0 <= t <= 1 else None


def threading(run, lo_hi=None):
    P = run.pts("tail")
    i0, i1 = lo_hi or run.loop_idx
    loop = P[i0:i1 + 1]
    c = loop.mean(0)
    hits = []
    for j in range(run.free_idx, len(P) - 1):
        for m in range(len(loop)):
            a, b = loop[m], loop[(m + 1) % len(loop)]
            if seg_tri(P[j], P[j + 1], c, a, b) is not None:
                hits.append(j)
                break
    return hits


if __name__ == "__main__":
    C.CK = K.CK = S.M.CK = S.CK
    geo = B.install(**json.loads(sys.argv[2] if len(sys.argv) > 2 else '{"HOOK_U": -0.265}'))
    run, _ = S.make_run("_side"); K.park_arms(run); KP.setup(run, geo)
    L0 = run.G.local(run.pts0) * 1000
    run.free_idx = run.tail_idx + int(np.argmin(L0[run.tail_idx:, 0])) + 12
    K.load(run, S.CK / f"{sys.argv[1]}.pkl")
    P = run.pts("tail"); L = run.G.local(P) * 1000
    h = threading(run)
    out = {"ck": sys.argv[1], "det": S.knot_state(run)["determinant"], "n_pieces": len(P), "free_idx": run.free_idx,
           "threading_pieces": [(j, L[j].round(1).tolist()) for j in h],
           "p1_piece": KD.piece_at_pad(run, 1) if run.A[1].holding else None, "p2_piece": KD.piece_at_pad(run, 2) if run.A[2].holding else None}
    print("SIDE", json.dumps(out), flush=True)


def thread_index_det(run, step=3):
    """material index where the free tail has passed through the loop: smallest piece i such that the string from the hole to
    piece i alone is already an overhand (knot determinant 3, majority of 3 projections). No spanning surface needed."""
    P = run.pts("tail")
    q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    i0 = int(np.argmax(q >= run.sho["marks_m"]["outside"]))

    def det_upto(i):
        ds = [S.knot_determinant(P[i0:i + 1], pr)[0] for pr in ((0.31, 0.47, 0.83), (0.62, -0.21, 0.75), (-0.4, 0.55, 0.73))]
        return max(set(ds), key=ds.count)
    if det_upto(len(P) - 1) != 3:
        return None
    prev = None
    for i in range(run.free_idx, len(P), step):
        if det_upto(i) == 3:
            for j in range(max(run.free_idx, i - step + 1), i + 1):
                if det_upto(j) == 3:
                    return j
        prev = i
    return len(P) - 1


def thread_index_fast(run, lo=None):
    """bisection version of thread_index_det, scanning from `lo` (default: end of the original loop strand) so it stays valid
    after the hook bend has passed through the loop. det(string cut at i) is 1 before the threading point and 3 after it."""
    P = run.pts("tail")
    q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    i0 = int(np.argmax(q >= run.sho["marks_m"]["outside"]))

    def det_upto(i):
        ds = [S.knot_determinant(P[i0:i + 1], pr)[0] for pr in ((0.31, 0.47, 0.83), (0.62, -0.21, 0.75), (-0.4, 0.55, 0.73))]
        return max(set(ds), key=ds.count)
    a = (run.loop_idx[1] + 5) if lo is None else lo
    b = len(P) - 1
    if det_upto(b) != 3:
        return None
    if det_upto(a) == 3:
        return a
    while b - a > 1:
        m = (a + b) // 2
        if det_upto(m) == 3:
            b = m
        else:
            a = m
    return b
