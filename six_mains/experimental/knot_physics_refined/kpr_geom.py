r"""kpv_geom.py - knot geometry checks shared by the Phase-1 builder and the physics test (PLANNER / ANALYSIS ONLY).

clearances(tail, anchor)     min surface gap tail-tail (pieces >= 2 apart) and tail-anchor (capsule axes sampled)
topology(F, tail, anchor)    crossings in the view from outside the frame (along -W): which string is over (larger W),
                             ordered along the tail, plus the tail's winding angle about the anchor axis
frame_gap(m, d, geoms)       min gap string capsule -> racket collision pieces (mj_geomDistance)
"""
import numpy as np
import mujoco

R = 0.000625


def _samples(pts, k=11):
    a, b = pts[:-1], pts[1:]
    t = np.linspace(0, 1, k)
    return a[:, None, :] + (b - a)[:, None, :] * t[None, :, None]          # (n, k, 3)


def seg_dist(P, Q):
    """Approximate axis-axis distance for every pair of pieces of polylines P (n+1 pts) and Q (m+1 pts)."""
    sp, sq = _samples(P), _samples(Q)
    d = np.linalg.norm(sp[:, None, :, None, :] - sq[None, :, None, :, :], axis=-1)
    return d.min(axis=(2, 3))                                             # (n, m)


def clearances(tail, anchor, first=0):
    D = seg_dist(tail[first:], tail[first:])
    n = len(D)
    i, j = np.triu_indices(n, 2)
    dd = D[i, j] - 2 * R
    k = int(np.argmin(dd))
    DA = seg_dist(tail[first:], anchor) - 2 * R
    ka = np.unravel_index(int(np.argmin(DA)), DA.shape)
    return {"tail_tail_gap_mm": round(float(dd[k]) * 1000, 3), "tail_tail_pair": [int(i[k]) + first, int(j[k]) + first],
            "tail_anchor_gap_mm": round(float(DA[ka]) * 1000, 3), "tail_anchor_piece": int(ka[0]) + first}


def _cross2(p, r, q, s):
    rxs = r[0] * s[1] - r[1] * s[0]
    if abs(rxs) < 1e-15:
        return None
    qp = q - p
    t = (qp[0] * s[1] - qp[1] * s[0]) / rxs
    u = (qp[0] * r[1] - qp[1] * r[0]) / rxs
    if 0 <= t < 1 and 0 <= u < 1:
        return t, u
    return None


def topology(F, tail, anchor, first=0, last=None, arc0=0.0, near=0.0125):
    """Crossings seen from outside the frame (projection on U-V, W toward the viewer). Each crossing: tail piece, the
    other strand (anchor or tail piece), and 'over'/'under' for the tail strand at that piece."""
    T = F.local(tail)
    A = F.local(anchor)
    last = len(T) - 1 if last is None else last
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(tail, axis=0), axis=1))])
    out = []
    for i in range(first, last):
        p, r = T[i, :2], T[i + 1, :2] - T[i, :2]
        for j in range(len(A) - 1):
            x = _cross2(p, r, A[j, :2], A[j + 1, :2] - A[j, :2])
            if x:
                wt = T[i, 2] + (T[i + 1, 2] - T[i, 2]) * x[0]
                wa = A[j, 2] + (A[j + 1, 2] - A[j, 2]) * x[1]
                out.append({"arc_mm": round((arc[i] + x[0] * np.linalg.norm(tail[i + 1] - tail[i]) - arc0) * 1000, 1),
                            "piece": i, "with": "anchor", "tail_is": "over" if wt > wa else "under",
                            "dW_mm": round((wt - wa) * 1000, 2)})
        for j in range(i + 2, last):
            x = _cross2(p, r, T[j, :2], T[j + 1, :2] - T[j, :2])
            if x:
                wi = T[i, 2] + (T[i + 1, 2] - T[i, 2]) * x[0]
                wj = T[j, 2] + (T[j + 1, 2] - T[j, 2]) * x[1]
                out.append({"arc_mm": round((arc[i] + x[0] * np.linalg.norm(tail[i + 1] - tail[i]) - arc0) * 1000, 1),
                            "piece": i, "with": f"tail piece {j}", "tail_is": "over" if wi > wj else "under",
                            "dW_mm": round((wi - wj) * 1000, 2)})
                out.append({"arc_mm": round((arc[j] + x[1] * np.linalg.norm(tail[j + 1] - tail[j]) - arc0) * 1000, 1),
                            "piece": j, "with": f"tail piece {i}", "tail_is": "over" if wj > wi else "under",
                            "dW_mm": round((wj - wi) * 1000, 2)})
    out.sort(key=lambda c: c["arc_mm"])
    far = [c for c in out if abs(c["dW_mm"]) >= near * 1000]       # strands far apart where they cross in the view:
    out = [c for c in out if abs(c["dW_mm"]) < near * 1000]         # not part of the knot (an open end over the frame)
    ang = np.unwrap(np.arctan2(T[first:last + 1, 2], T[first:last + 1, 1]))
    return {"crossings": out, "signature": [("A" if c["with"] == "anchor" else "T") + ("+" if c["tail_is"] == "over" else "-")
                                            for c in out], "far_crossings": len(far),
            "winding_about_anchor_deg": round(float(np.degrees(ang[-1] - ang[0])), 1)}


def frame_gap(m, d, gids, solids=None, cut=0.01):
    if solids is None:
        solids = [g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col")]
    ft = np.zeros(6)
    best = (1.0, None, None)
    for g in gids:
        for s in solids:
            if np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[s]) - m.geom_rbound[g] - m.geom_rbound[s] > cut:
                continue
            v = mujoco.mj_geomDistance(m, d, g, s, cut, ft)
            if v < best[0]:
                best = (v, g, s)
    return best
