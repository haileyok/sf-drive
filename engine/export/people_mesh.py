"""Meshes of people made finer for the engine: Loop subdivision that keeps the seams of the pictures, smooth normals across them. Used by people_her.py."""
import numpy as np


def weld(V, eps=1e-6):
    """one number per place: corners split only for their pictures (seams) share it"""
    q = np.round(V / eps).astype(np.int64)
    _, pid, = np.unique(q, axis=0, return_inverse=True)
    return pid.ravel()


def normals(V, F, pid=None, ref=None):
    """area-weighted normals of the corners, the same on both sides of a seam. ref: normals the corners had before (n,3): the winding need not say
    where the front is (CONTRACT.md), they do"""
    pid = np.arange(len(V)) if pid is None else pid
    g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if ref is not None:
        g *= np.where((g * ref[F].sum(1)).sum(1) < 0, -1.0, 1.0)[:, None]
        # corners in one place that face away from each other (the two sides of a thin hem) stay apart
        m = np.zeros((pid.max() + 1, 3))
        np.add.at(m, pid, ref)
        pid = np.unique(pid * 2 + ((ref * m[pid]).sum(1) < 0), return_inverse=True)[1].ravel()
    acc = np.zeros((pid.max() + 1, 3))
    for j in range(3):
        np.add.at(acc, pid[F[:, j]], g)
    n = acc[pid]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def loop(V, F, U, keep=None):
    """one step of Loop subdivision. V (n,3) corners, F (m,3), U (n,k) what goes with each corner (uv; interpolated, never smoothed).
    Places are smoothed over the welded mesh, so a seam of the pictures does not open; edges with one face (or more than two) are kept as creases.
    keep: corners (bool, n) that stay where they are (where something else is joined on). Returns V, F, U and, for each new corner, the two old
    corners it lies between (the same twice for an old one)"""
    pid = weld(V)
    P = np.zeros((pid.max() + 1, 3))
    P[pid] = V
    G = pid[F]                                                     # faces on places
    e = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1)
    opp = np.concatenate([G[:, 2], G[:, 0], G[:, 1]])
    ue, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    inner = cnt == 2
    # edge points
    osum = np.zeros((len(ue), 3))
    np.add.at(osum, inv, P[opp])
    E = np.where(inner[:, None], .375 * (P[ue[:, 0]] + P[ue[:, 1]]) + .125 * osum, .5 * (P[ue[:, 0]] + P[ue[:, 1]]))
    # old points
    n = len(P)
    nb_sum, nb_cnt = np.zeros((n, 3)), np.zeros(n)
    for a, b in ((0, 1), (1, 0)):
        np.add.at(nb_sum, ue[:, a], P[ue[:, b]])
        np.add.at(nb_cnt, ue[:, a], 1)
    bd = ~inner
    bd_sum, bd_cnt = np.zeros((n, 3)), np.zeros(n)
    for a, b in ((0, 1), (1, 0)):
        np.add.at(bd_sum, ue[bd, a], P[ue[bd, b]])
        np.add.at(bd_cnt, ue[bd, a], 1)
    k = np.maximum(nb_cnt, 1)
    beta = np.where(k > 3, 3 / (8 * k), 3 / 16)
    Pn = (1 - k * beta)[:, None] * P + beta[:, None] * nb_sum
    on_bd = bd_cnt > 0
    Pn[on_bd] = np.where((bd_cnt[on_bd] == 2)[:, None], .75 * P[on_bd] + .125 * bd_sum[on_bd], P[on_bd])
    if keep is not None:
        fixed = np.zeros(n, bool)
        fixed[pid[keep]] = True
        Pn[fixed] = P[fixed]
    # new corners: the old ones, and one per edge of the corners (so that edges of a seam get one on each side)
    ce = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    uce, cinv = np.unique(ce, axis=0, return_inverse=True)
    cinv = cinv.ravel()
    place_of = np.zeros(len(uce), np.int64)
    place_of[cinv] = inv                                           # which edge of places each corner edge lies on
    nv = len(V)
    V2 = np.concatenate([Pn[pid], E[place_of]])
    U2 = np.concatenate([U, .5 * (U[uce[:, 0]] + U[uce[:, 1]])])
    src = np.concatenate([np.c_[np.arange(nv), np.arange(nv)], uce])
    m = len(F)
    ab, bc, ca = (cinv[i * m:(i + 1) * m] + nv for i in range(3))
    a, b, c = F[:, 0], F[:, 1], F[:, 2]
    F2 = np.concatenate([np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]])
    return V2, F2, U2, src


def slim(F, groups, target, V, keep=None, favour=None):
    """fewer triangles that look the same from 1.5 m: quadric edge collapse (pymeshlab) in each group of triangles (a material) by itself, its border
    and every seam of its uv kept (corners are split there already, so a seam is a border too), the corners that stay where they were, so that
    their normal, uv and word stay theirs. groups: an id per triangle; target: triangles in all, shared out by each group's count (a group in
    `keep` stays whole; one in `favour` keeps that many times its share, as far as it has triangles). Returns the triangles left (numbers of the same
    corners) and their groups"""
    import pymeshlab as ml
    groups = np.asarray(groups); keep = set(keep or ()); ids = list(dict.fromkeys(groups.tolist()))
    favour = favour or {}; count = {g: int((groups == g).sum()) for g in ids}
    fixed = sum(count[g] for g in ids if g in keep); free = sum(count[g] * favour.get(g, 1.) for g in ids if g not in keep)
    share = max(target - fixed, 0) / max(free, 1)
    for _ in range(4):                                        # a favoured group that would keep more than it has stays whole, its rest shared out
        whole = [g for g in ids if g not in keep and share * favour.get(g, 1.) >= 1]
        free = sum(count[g] * favour.get(g, 1.) for g in ids if g not in keep and g not in whole)
        share = max(target - fixed - sum(count[g] for g in whole), 0) / max(free, 1)
    outF, outG = [], []
    for g in ids:
        f = F[groups == g]
        if g in keep or share * favour.get(g, 1.) >= 1 or len(f) < 64:
            outF.append(f); outG += [g] * len(f); continue
        u, inv = np.unique(f, return_inverse=True); lf = inv.reshape(-1, 3)
        code = np.stack([u & 255, (u >> 8) & 255, (u >> 16) & 255, np.full(len(u), 255)], 1) / 255.
        ms = ml.MeshSet(verbose=False); ms.add_mesh(ml.Mesh(vertex_matrix=V[u].astype(np.float64), face_matrix=lf.astype(np.int32), v_color_matrix=code))
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=max(int(len(f) * share * favour.get(g, 1.)), 16), qualitythr=.4, preserveboundary=True, boundaryweight=3.,
                                                    preservenormal=True, preservetopology=True, optimalplacement=False, planarquadric=True, autoclean=False)
        q = ms.current_mesh(); c = np.round(q.vertex_color_matrix() * 255).astype(np.int64); back = c[:, 0] | (c[:, 1] << 8) | (c[:, 2] << 16)
        nf = back[q.face_matrix()]
        outF.append(nf); outG += [g] * len(nf)
    return np.vstack(outF), np.array(outG)
