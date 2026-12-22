"""Clay pictures on the CPU: z-buffered triangles in grey, lit by a low sun and the sky, for checking shapes without the graphics card.

  python clay.py <out.png> x,z,eye,yaw,pitch[,fov] <file.sfm[:dx,dz]> ...      yaw 0 = north, clockwise; pitch down is negative; eye above the ground
"""
from __future__ import annotations

import sys

import numba
import numpy as np
from PIL import Image

sys.path.insert(0, __file__.rsplit("/", 4)[0] + "/pipeline")
import sfm  # noqa: E402


@numba.njit(parallel=False, cache=True)
def raster(P, F, C, w, h, zb, img):
    """P: (n, 3) camera space (x right, y up, z forward), F: (m, 3), C: (m, 3) colours."""
    f = 0.5 * w
    for t in range(F.shape[0]):
        a, b, c = F[t, 0], F[t, 1], F[t, 2]
        za, zbb, zc = P[a, 2], P[b, 2], P[c, 2]
        if za < 0.05 or zbb < 0.05 or zc < 0.05:
            continue
        xa, ya = w / 2 + f * P[a, 0] / za, h / 2 - f * P[a, 1] / za
        xb, yb = w / 2 + f * P[b, 0] / zbb, h / 2 - f * P[b, 1] / zbb
        xc, yc = w / 2 + f * P[c, 0] / zc, h / 2 - f * P[c, 1] / zc
        x0, x1 = int(max(min(xa, xb, xc), 0)), int(min(max(xa, xb, xc) + 1, w - 1))
        y0, y1 = int(max(min(ya, yb, yc), 0)), int(min(max(ya, yb, yc) + 1, h - 1))
        if x0 > x1 or y0 > y1:
            continue
        d = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya)
        if abs(d) < 1e-12:
            continue
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + 0.5, y + 0.5
                l1 = ((xb - px) * (yc - py) - (xc - px) * (yb - py)) / d
                l2 = ((xc - px) * (ya - py) - (xa - px) * (yc - py)) / d
                l3 = 1 - l1 - l2
                if l1 < 0 or l2 < 0 or l3 < 0:
                    continue
                iz = l1 / za + l2 / zbb + l3 / zc
                if iz > zb[y, x]:
                    zb[y, x] = iz
                    img[y, x, 0] = C[t, 0]
                    img[y, x, 1] = C[t, 1]
                    img[y, x, 2] = C[t, 2]


def render(meshes, cam, w=1600, h=900, sun=(0.55, 0.45, -0.7), tint=None):
    """meshes: [(V world (n, 3), F, rgb)]. cam: x, z, eye height above y0, yaw, pitch, fov, y0."""
    x, z, ye, yaw, pitch, fov = cam
    yaw, pitch = np.radians(yaw), np.radians(pitch)
    fwd = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
    right = np.array([np.cos(yaw), 0, -np.sin(yaw)])
    up = np.cross(fwd, right)
    up = -up if up[1] < 0 else up
    s = np.array(sun, float); s /= np.linalg.norm(s)
    zb = np.zeros((h, w)); img = np.zeros((h, w, 3), np.float32)
    img[:] = np.array([0.62, 0.72, 0.86], np.float32)
    k = np.tan(np.radians(fov) / 2)
    for V, F, rgb in meshes:
        Q = V - [x, ye, z]
        P = np.column_stack([Q @ right / k, Q @ up / k, Q @ fwd]).astype(np.float64)
        A, B, Cc = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        n = np.cross(B - A, Cc - A); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        view = (A + B + Cc) / 3 - [x, ye, z]
        n[(n * view).sum(1) > 0] *= -1                               # towards the eye
        lam = np.clip(n @ s, 0, 1) * 0.75 + 0.25 * (0.5 + 0.5 * n[:, 1])
        col = (np.asarray(rgb, np.float32)[None, :] * lam[:, None]).astype(np.float32)
        raster(P, F.astype(np.int64), col, w, h, zb, img)
    return Image.fromarray((np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))


COLORS = dict(asphalt=(0.30, 0.30, 0.31), curb=(0.75, 0.74, 0.70), sidewalk=(0.68, 0.67, 0.64), walk=(0.70, 0.69, 0.66), joint=(0.35, 0.34, 0.32),
              soil=(0.35, 0.26, 0.18), path=(0.60, 0.58, 0.55), lot=(0.55, 0.53, 0.50), grass=(0.35, 0.50, 0.30), structure=(0.65, 0.64, 0.62),
              tactile=(0.85, 0.70, 0.20), paint_white=(0.95, 0.95, 0.95), paint_yellow=(0.95, 0.78, 0.15), rail=(0.5, 0.5, 0.55))

if __name__ == "__main__":
    out, cam = sys.argv[1], [float(v) for v in sys.argv[2].split(",")]
    meshes = []
    for a in sys.argv[3:]:
        f, _, off = a.partition(":")
        o = [float(v) for v in off.split(",")] if off else [0, 0]
        for m in sfm.read(f):
            V = np.asarray(m["position"], float) + [o[0], 0, o[1]]
            meshes.append((V, np.asarray(m["index"]), COLORS.get(m["material"], (0.6, 0.6, 0.6))))
    # eye over the ground under the camera: the highest surface within a metre
    allV = np.concatenate([V for V, _, _ in meshes])
    near = np.hypot(allV[:, 0] - cam[0], allV[:, 2] - cam[1]) < 1.5
    y0 = np.median(allV[near, 1]) if near.any() else 0
    cam6 = (cam[0], cam[1], y0 + cam[2], cam[3], cam[4], cam[5] if len(cam) > 5 else 70)
    render(meshes, cam6).save(out)
    print("y0", round(float(y0), 2))
