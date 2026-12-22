"""Polished granite for the plinths of the Financial District's edge (engine/export/houses.ts, fidi): three stones, each one block 1.2 m across and as high as the
plinth, its joint along the left edge. Crystals of feldspar, quartz and mica in sizes that granite has (2 to 12 mm), packed, with a few veins; the detail map is
flat but for the joint, and the polish rough 0.1 to 0.2 (duller on the mica).
Writes granite_{black,red,grey}_c.webp and granite_d.png into ~/scratch-ref/sf-drive/engine/cache/houses_tex. Run: uv run --with numpy --with pillow --with scipy python -I houses_granite_tex.py"""
import os
import numpy as np
from PIL import Image

OUT = os.path.expanduser("~/scratch-ref/sf-drive/engine/cache/houses_tex")
W, H = 1536, 1024          # 1.2 m x 0.8 m at 1.25 mm a pixel (the plinth's height maps to the picture's)
rng = np.random.default_rng(7)

# stones: the minerals' colours (sRGB) and their shares
STONES = {
    "black": [((16, 16, 18), 0.68), ((30, 30, 33), 0.22), ((52, 52, 56), 0.07), ((92, 90, 86), 0.03)],
    "red": [((150, 74, 62), 0.5), ((122, 58, 50), 0.22), ((36, 30, 30), 0.16), ((150, 140, 134), 0.12)],
    "grey": [((150, 150, 148), 0.45), ((180, 178, 172), 0.25), ((52, 52, 54), 0.15), ((112, 110, 106), 0.15)],
}

def cells(seed):
    """A Voronoi of crystals: for every pixel the nearest of many points of mixed sizes (a cheap packing), as an index and the distance to the edge."""
    r = np.random.default_rng(seed)
    n = 26000
    pts = np.stack([r.uniform(0, W, n), r.uniform(0, H, n)], 1)
    from scipy.spatial import cKDTree  # noqa: E402  (scipy is asked for in the run line when needed)
    t = cKDTree(pts)
    yy, xx = np.mgrid[0:H, 0:W]
    q = np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float32)
    d, i = t.query(q, k=2)
    return i[:, 0].reshape(H, W), (d[:, 1] - d[:, 0]).reshape(H, W)

idx, edge = cells(3)
for name, mins in STONES.items():
    cols = np.array([m[0] for m in mins], np.float32)
    share = np.array([m[1] for m in mins]); share = share / share.sum()
    which = rng.choice(len(mins), size=idx.max() + 1, p=share)
    jitter = rng.normal(0, 4, (idx.max() + 1, 3))
    img = cols[which[idx]] + jitter[idx]
    # crystal edges a touch darker, a faint cloud over the whole block, a vein or two
    img *= (0.9 + 0.1 * np.clip(edge / 2.5, 0, 1))[..., None]
    yy, xx = np.mgrid[0:H, 0:W]
    cloud = np.zeros((H, W), np.float32)
    for k in range(4):
        f = 2 ** k
        cloud += np.sin(xx / W * 6.28 * f * 1.3 + rng.uniform(0, 6)) * np.sin(yy / H * 6.28 * f + rng.uniform(0, 6)) / f
    img *= (1 + 0.04 * cloud)[..., None]
    for _ in range(2):
        y0, a = rng.uniform(0, H), rng.uniform(-0.3, 0.3)
        d = np.abs(yy - (y0 + a * xx + 18 * np.sin(xx / 140 + rng.uniform(0, 6))))
        img = img * (1 - 0.25 * np.exp(-(d / 2.0) ** 2))[..., None] + 0.25 * np.exp(-(d / 2.0) ** 2)[..., None] * cols[-1]
    # the joint: 4 mm of dark mortar along the left edge
    img[:, :3] = (35, 33, 32)
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(OUT, f"granite_{name}_c.webp"), quality=92)

# detail: normal flat (the joint a groove), roughness polished, a little duller on the crystal edges
det = np.zeros((H, W, 4), np.uint8)
det[..., 0] = 128; det[..., 1] = 128
rough = 0.12 + 0.06 * (1 - np.clip(edge / 2.5, 0, 1))
rough[:, :3] = 0.8
det[..., 0][:, 0] = 60; det[..., 0][:, 3] = 196
det[..., 2] = np.clip(rough * 255, 0, 255).astype(np.uint8)
det[..., 3] = 0
Image.fromarray(det, "RGBA").save(os.path.join(OUT, "granite_d.png"))
print("written", OUT)
