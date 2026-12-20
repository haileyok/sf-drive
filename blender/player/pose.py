"""The bones of a person in numpy: poses and skinning, for clothes that hang on a moving body"""
import numpy as np
from person import WORK


def rot(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); t = np.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


class Rig:
    def __init__(s, name):
        D = np.load(f"{WORK}/{name}_rig.npz"); s.names = [str(k) for k in D["names"]]; s.parent, s.joint, s.end, s.W = D["parent"], D["joint"], D["end"], D["W"].astype(np.float64); s.i = {k: i for i, k in enumerate(s.names)}
        s.order = []; todo = list(range(len(s.names)))
        while todo:
            for k in list(todo):
                if s.parent[k] < 0 or s.parent[k] in s.order: s.order.append(k); todo.remove(k)

    def pose(s, turns, move=(0, 0, 0)):
        """turns: bone -> matrix in world axes round its joint, on top of the parent. Returns (n,3,4)"""
        M = np.zeros((len(s.names), 3, 4))
        for i in s.order:
            R = turns.get(s.names[i], np.eye(3)); p = s.joint[i]; L = np.hstack([R, (p - R @ p)[:, None]])
            if s.parent[i] < 0: L[:, 3] += move; M[i] = L
            else: P = M[s.parent[i]]; M[i, :, :3] = P[:, :3] @ L[:, :3]; M[i, :, 3] = P[:, :3] @ L[:, 3] + P[:, 3]
        return M

    def skin(s, v, W, M, n=None):
        T = np.tensordot(W, M, 1); o = np.einsum("nij,nj->ni", T[:, :, :3], v) + T[:, :, 3]
        if n is None: return o
        m = np.einsum("nij,nj->ni", T[:, :, :3], n); return o, m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
