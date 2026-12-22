"""Where the small sprigs go that take the place of a tree's big leaf cards (part props, ring A; props_leaves.mjs builds them).

A leaf sheet (leaves_<kind>_albedo.png with its _sheet.json) has small sprigs ('fan', 15 to 30 cm), side shoots ('side') and whole masses of leaves
('mass', about a metre). Near the camera a mass reads as one flat card. For each side and mass cell this finds the leafy part of its picture and
lays out sprigs over it: k-means over the opaque pixels gives one point per sprig, so that the sprigs cover the same leaf area as the picture did,
and a second k-means gathers them in fives on twig ends, which are joined to the cell's foot (x = y = 0 in the sheet's metres) as a little tree.

stdin: {"albedo", "sheet", "out", "layouts", "size"}: size is the sprigs' size against their own cell (they are drawn smaller than the sheet has them).
stdout / out: {"cutoff", "cells": [{"type", "tag", "r": [u0, v0, u1, v1] with v down, "x0", "x1", "y0", "y1", "area",
  "layouts": [{"ends": [[x, y, parent]], "fans": [[x, y, end]]}]}]} in the sheet's metres (y up from the foot); parent -1 is the foot.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def kmeans(pts, w, k, rng, iters=25):
    k = max(1, min(k, len(pts)))
    c = pts[rng.choice(len(pts), k, replace=False, p=w / w.sum())]
    for _ in range(iters):
        d = ((pts[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                c[j] = (pts[m] * w[m, None]).sum(0) / w[m].sum()
    d = ((pts[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    return c, d.argmin(1)


def layout(pts, w, n, rng):
    fans, _ = kmeans(pts, w, n, rng)
    m = max(1, round(n / 5))
    ends, lab = kmeans(fans, np.ones(len(fans)), m, rng)
    order = np.argsort(np.hypot(ends[:, 0], ends[:, 1]))
    rank = np.empty(len(ends), int)
    rank[order] = np.arange(len(ends))
    out_ends = []
    for i, e in enumerate(order):
        here = ends[e]
        best, bc = -1, np.hypot(*here)  # the foot
        for j in order[:i]:
            d = np.hypot(*(here - ends[j]))
            cost = d + 0.25 * np.hypot(*ends[j])
            if cost < bc and np.hypot(*ends[j]) < np.hypot(*here):
                best, bc = int(rank[j]), cost
        out_ends.append([float(here[0]), float(here[1]), best])
    return {"ends": out_ends, "fans": [[float(f[0]), float(f[1]), int(rank[lab[i]])] for i, f in enumerate(fans)]}


def main():
    job = json.load(sys.stdin)
    out = Path(job["out"])
    if out.exists():
        sys.stdout.write(out.read_text())
        return
    sheet = json.load(open(job["sheet"]))
    img = Image.open(job["albedo"]).convert("RGBA")
    W, H = img.size
    alpha = np.asarray(img)[:, :, 3].astype(np.float32) / 255.0
    cutoff = sheet.get("cutoff", 0.5)
    size = job.get("size", 0.85)
    fans = [c for c in sheet["cells"] if c["type"] == "fan" and c["tag"] != "dead"]
    fan_area = float(np.mean([c["area"] for c in fans])) * size * size
    rng = np.random.default_rng(int(sheet.get("key", "1")[:8], 16))
    cells = []
    for c in sheet["cells"]:
        u0, v0, u1, v1 = c["uv"]
        r = [u0, 1 - v1, u1, 1 - v0]
        e = {"type": c["type"], "tag": c["tag"], "r": r, "x0": c["x0"], "x1": c["x1"], "y0": c["y0"], "y1": c["y1"], "area": c["area"]}
        if c["type"] in ("side", "mass") and c["x1"] > c["x0"]:
            px0, px1 = int(r[0] * W), int(np.ceil(r[2] * W))
            py0, py1 = int(r[1] * H), int(np.ceil(r[3] * H))
            a = alpha[py0:py1, px0:px1]
            step = max(1, round(min(a.shape) / 90))
            a = a[::step, ::step]
            ys, xs = np.nonzero(a > cutoff)
            if len(xs) >= 8:
                # pixel -> sheet metres: x along u, y up (row 0 is the top of the cell, y1)
                gx = c["x0"] + (xs + 0.5) / a.shape[1] * (c["x1"] - c["x0"])
                gy = c["y1"] - (ys + 0.5) / a.shape[0] * (c["y1"] - c["y0"])
                pts = np.stack([gx, gy], 1)
                wts = a[ys, xs]
                n = max(2, round(c["area"] / fan_area * 1.05))
                e["layouts"] = [layout(pts, wts, n, rng) for _ in range(job.get("layouts", 3))]
        cells.append(e)
    text = json.dumps({"cutoff": cutoff, "fan_area": fan_area, "cells": cells})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
