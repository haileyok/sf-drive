"""BVH files as turns and places in the page's axes (x to her right, y up, z where she looks; metres)."""
import re
import numpy as np


def qmul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0); bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def qinv(q): return q * np.array([-1, -1, -1, 1.])


def rot(q, v):
    u = q[..., :3]; t = 2 * np.cross(u, v); return v + q[..., 3:] * t + np.cross(u, t)


def between(a, b):
    """shortest turn that takes direction a to b"""
    a, b = a / np.linalg.norm(a, axis=-1, keepdims=True), b / np.linalg.norm(b, axis=-1, keepdims=True); q = np.concatenate([np.cross(a, b), 1 + (a * b).sum(-1, keepdims=True)], -1); return q / np.linalg.norm(q, axis=-1, keepdims=True)


def axis(v, a):
    a = np.asarray(a)[..., None] / 2; return np.concatenate([np.sin(a) * np.broadcast_to(v, a.shape[:-1] + (3,)), np.cos(a)], -1)


class Bvh:
    """q (frames, joints, 4): turns against the parent; root (frames, 3); off (joints, 3); names, parent, dt"""
    def __init__(s, path):
        names, parent, off, order, stack = [], [], [], [], []; end = False; f = open(path)
        for line in f:
            w = line.split()
            if not w: continue
            if w[0] in ("ROOT", "JOINT"): names.append(w[1]); parent.append(stack[-1] if stack else -1); end = False
            elif w[0] == "End": end = True
            elif w[0] == "{": stack.append(len(names) - 1 if not end else -9)
            elif w[0] == "}": stack.pop(); end = False
            elif w[0] == "OFFSET" and not end: off.append([float(x) for x in w[1:4]])
            elif w[0] == "CHANNELS": order.append(w[2:])
            elif w[0] == "Frames:": n = int(w[1])
            elif w[0] == "Frame": s.dt = float(w[2]); break
        d = np.array(f.read().split(), float).reshape(n, -1); s.names, s.parent = names, parent; m = np.array([-1, 1, 1.]) * .01; s.off = np.array(off) * m; s.root = d[:, :3] * m; k = 3; qs = []; A = dict(Xrotation=[1, 0, 0], Yrotation=[0, 1, 0], Zrotation=[0, 0, 1])
        for o in order:
            q = np.tile([0, 0, 0, 1.], (n, 1))
            for c in o:
                if c.endswith("rotation"): q = qmul(q, axis(np.array(A[c], float), np.radians(d[:, k])))
                k += c.endswith("rotation")
            qs.append(q * [1, -1, -1, 1])                      # the mirror turns the turns
        s.q = np.stack(qs, 1)

    def world(s):
        g, p = np.zeros_like(s.q), np.zeros(s.q.shape[:2] + (3,))
        for j, a in enumerate(s.parent):
            if a < 0: g[:, j], p[:, j] = s.q[:, j], s.root
            else: g[:, j] = qmul(g[:, a], s.q[:, j]); p[:, j] = p[:, a] + rot(g[:, a], np.broadcast_to(s.off[j], p[:, a].shape))
        return g, p
