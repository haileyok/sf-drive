"""What the city sounds like where: a small map for the ear.   town_map.py <WORK> <public/data> <out folder> [picture.png]

Squares of 32 m over the whole map (its extent: pipeline/common.py), one byte for each of the layers below, then places of things that make a noise of their own, sorted by square.
From: height and surface maps, how much sky the street sees (skyvis), OpenStreetMap (streets, trolley wires, cable car tracks, tunnels, bars), crowns of trees (lidar), signals."""
import json, os, pickle, struct, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage, spatial
sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import CORE, MARGIN, ll_to_xz

WORK, DATA, OUT = (a + "/" for a in sys.argv[1:4]); C = 32; X0, Z0 = int(CORE[0]), int(CORE[1]); METRES = int(CORE[2] - CORE[0]); N = METRES // C; HALF = METRES // 2; Image.MAX_IMAGE_PIXELS = None
assert CORE[3] - CORE[1] == METRES and N * C == METRES, "the map is a square"
LAYERS = ["close", "towers", "near", "roar", "green", "high", "wires", "cable", "bars", "bay", "peak"]
FULL = dict(near=2.823, roar=1.563, bars=.893)       # what counts as 1: two (bars: one) squares in a hundred between the Castro and the Bay had more; the same however large the map gets
BRIDGE = [round(float(v)) for v in ll_to_xz(-122.4783, 37.8199)]                 # the foghorns: in the middle of the Golden Gate, off the map


def cells(a, f=np.nanmean):
    """a map with row 0 in the south -> one value for each square"""
    k = a.shape[0] // N; return f(a[:N * k, :N * k].reshape(N, k, N, k), axis=(1, 3))


def soft(a, metres): return ndimage.gaussian_filter(a.astype(float), metres / C, mode="nearest")


sky = np.load(WORK + "skyvis.npy"); surf = np.asarray(Image.open(DATA + "surface.png"))[::-1]; assert surf.shape == (METRES, METRES)
h = json.load(open(DATA + "height.json")); H = (h["base"] + h["scale"] * np.frombuffer(open(DATA + "height.bin", "rb").read(), "<u2").reshape(h["nz"], h["nx"])); o = int((X0 - h["x0"]) / h["step"]), int((Z0 - h["z0"]) / h["step"]); H = H[o[1]:o[1] + HALF, o[0]:o[0] + HALF]; assert h["step"] == 2 and H.shape == (HALF, HALF)
s2 = surf[::2, ::2]; walk = (s2 != 8) & (s2 != 6); L = {}
w = cells(walk.astype(float), np.mean); L["close"] = np.clip(1 - soft(cells(np.where(walk, sky, 0), np.mean), 24) / np.maximum(soft(w, 24), .05), 0, 1) * np.clip(soft(w, 24) * 6, 0, 1)
crown = np.load(WORK + "canopy.npy"); dsm = np.load(WORK + "dsm.npy")
# these two lie on the lidar's grid: 1 m, row 0 in the south, a margin on every side
at = np.arange(HALF) * 2 + int(MARGIN) + 1; D = np.nan_to_num(dsm[np.ix_(at, at)], nan=0) - H; T = crown[np.ix_(at, at)]
print("lidar over the ground on roads, median", round(float(np.median(D[s2 == 1])), 2))
L["towers"] = np.clip(soft(cells(np.where(s2 == 8, np.clip(D, 0, 250), 0), np.mean), 60) / 40, 0, 1)
L["green"] = np.clip(soft(cells(((s2 == 4) * 1. + (T > 3) * .8), np.mean), 40) * 1.5, 0, 1)
hc = cells(H, np.mean); L["high"] = np.clip((hc - soft(hc, 380)) / 40 + np.clip(hc - 60, 0, 150) / 200, 0, 1)
L["peak"] = np.clip((hc - 170) / 90, 0, 1)                                       # Twin Peaks and the ridge to the mast: nothing between here and the ocean
# ---- lanes: how much drives there, by the street's class
P = pickle.load(open(WORK + "streets/osm.pkl", "rb")); busy = {"motorway": 5, "motorway_link": 2, "trunk": 2.4, "trunk_link": 1.2, "primary": 1.6, "secondary": 1.0, "tertiary": .55, "busway": .3, "residential": .13, "unclassified": .2, "service": .03, "living_street": .03}
road = np.zeros((N + 40, N + 40)); wire, cab = [], []


def along(p, step=8.):
    p = np.asarray(p, float); out = []
    for a, b in zip(p[:-1], p[1:]): n = max(1, int(np.hypot(*(b - a)) / step)); out += [a + (b - a) * i / n for i in range(n)]
    return np.array(out) if out else np.zeros((0, 2))


for e in P["drive"]:
    q = along(e["p"]); k = busy.get(e["t"].get("highway"), .1) * (1.3 if e["t"].get("name") in ("Market Street", "Van Ness Avenue", "Octavia Boulevard", "Franklin Street", "Gough Street", "Fell Street", "Oak Street") else 1)
    i = ((q - (X0, Z0)) // C + 20).astype(int); ok = ((i >= 0) & (i < N + 40)).all(1); np.add.at(road, (i[ok, 1], i[ok, 0]), k * 8 / C)
    if e["t"].get("trolley_wire") == "yes": wire.append(q)
for e in P["rail"]:
    if e["t"].get("gauge") == "1067" and e["t"]["railway"] == "tram": cab.append(along(e["p"]))
    elif e["t"].get("electrified") == "contact_line" and e["t"]["railway"] == "tram": wire.append(along(e["p"]))
flat = lambda a, m: ndimage.gaussian_filter(a, m / C)[20:-20, 20:-20]
near = flat(road, 34); roar = flat(road, 260) + .8 * flat(road, 520); L["near"] = np.clip((near / FULL["near"]) ** .6, 0, 1); L["roar"] = np.clip(roar / FULL["roar"], 0, 1)
mid = np.stack(np.meshgrid(X0 + (np.arange(N) + .5) * C, Z0 + (np.arange(N) + .5) * C), -1)
gone = lambda pts, reach: np.exp(-(np.maximum(spatial.cKDTree(np.concatenate(pts)).query(mid.reshape(-1, 2))[0].reshape(N, N) - 14, 0) / reach) ** 1.5)
L["wires"] = gone(wire, 26.); L["cable"] = gone(cab, 34.)
poi = pickle.load(open(WORK + "bld_osm.pkl", "rb"))["pois"]; inn = np.array([(q["geom"].centroid.x, q["geom"].centroid.y, {"nightclub": 3, "bar": 3, "pub": 3, "restaurant": 1, "cafe": 0}[q["tags"]["amenity"]]) for q in poi if q["tags"].get("amenity") in ("bar", "pub", "restaurant", "nightclub", "cafe")])
g = np.zeros((N, N)); i = ((inn[:, :2] - (X0, Z0)) // C).astype(int); ok = ((i >= 0) & (i < N)).all(1); inn, i = inn[ok], i[ok]; np.add.at(g, (i[:, 1], i[:, 0]), .4 + inn[:, 2] / 2); g = soft(g, 30); L["bars"] = np.clip(g / FULL["bars"], 0, 1)
water = cells((s2 == 6).astype(float), np.mean); L["bay"] = np.clip(soft(np.where((mid.sum(2) > -30) | (mid[..., 0] > 1500), water, 0), 170) * 2.2, 0, 1)
# ---- places: crossings with a signal for people (its group is asked for its light), bars, bends of the cable
heads = [(q["x"], q["z"], str(q["group"])) for q in json.load(open(DATA + "signals.json"))["heads"] if q["kind"] == "signal_head_ped"]; groups = sorted({q[2] for q in heads}); num = {q: k for k, q in enumerate(groups)}
posts = np.array([(x, z, num[q]) for x, z, q in heads]); posts = posts[(posts[:, 0] > X0) & (posts[:, 0] < X0 + N * C) & (posts[:, 1] > Z0) & (posts[:, 1] < Z0 + N * C)]


# ---- tunnels: where a way goes in. 1: cars, 2: trains
ends = [(np.asarray(e["p"], float)[k], np.asarray(e["p"], float)[[1, -2][k]], along(e["p"], 4.).shape[0] * 4, kind) for kind, of in ((1, "drive"), (2, "rail")) for e in P[of] if e["t"].get("tunnel") == "yes" for k in (0, -1)]
day = spatial.cKDTree(np.array([e["p"][k] for of in ("drive", "rail") for e in P[of] if e["t"].get("tunnel") in (None, "no") for k in (0, -1)], float)); mouths = []
for p, _, long, kind in ends:
    if long < 60 or day.query(p)[0] > .5: continue
    for m in mouths:
        if m[2] == kind and np.hypot(m[0] - p[0], m[1] - p[1]) < 25: m[3].append(p); break
    else: mouths.append([p[0], p[1], kind, [p]])
mouths = np.array([(*np.mean(m[3], 0), m[2]) for m in mouths]); mouths = mouths[((mouths[:, :2] > (X0, Z0)) & (mouths[:, :2] < (X0 + METRES, Z0 + METRES))).all(1)]; print("mouths", mouths.round().astype(int).tolist())
mast = next(q for q in json.load(open(DATA + "landmarks.json"))["landmarks"] if q["name"] == "sutro_tower")


def sorted_by_square(p):
    k = ((p[:, 1] - Z0) // C * N + (p[:, 0] - X0) // C).astype(int); o = np.argsort(k, kind="stable"); first = np.searchsorted(k[o], np.arange(N * N + 1)); return p[o], first


parts, head = [], {"n": N, "cell": C, "x0": X0, "z0": Z0, "layers": LAYERS, "bridge": BRIDGE, "mast": [round(mast["x"]), round(mast["z"])], "groups": groups}
raster = np.stack([np.round(L[k] * 255).astype(np.uint8) for k in LAYERS]); parts.append(raster.tobytes())
for name, p in (("posts", posts), ("bars", inn), ("mouths", mouths)):
    q, first = sorted_by_square(p); head[name] = len(q); parts += [np.round(np.c_[q[:, 0] - X0, q[:, 1] - Z0, q[:, 2]] * (8, 8, 1)).astype("<u2").tobytes(), first.astype("<u2").tobytes()]
    assert len(q) < 65536 and METRES * 8 < 65536
os.makedirs(OUT, exist_ok=True); j = json.dumps(head, separators=(",", ":")).encode(); j += b" " * (-(len(j) + 4) % 4); body = struct.pack("<I", len(j)) + j + b"".join(parts); open(OUT + "map.raw", "wb").write(body); print(len(body) >> 10, "KB;", len(posts), "posts,", len(inn), "bars;", {k: round(float(L[k].mean()), 2) for k in LAYERS})
if len(sys.argv) > 4:
    pic = Image.new("L", (N * 3 * 6 + 50, N * 3 * 2 + 10))
    for k in range(len(LAYERS)): pic.paste(Image.fromarray(raster[k][::-1]).resize((N * 3, N * 3), 0), (k % 6 * (N * 3 + 10), k // 6 * (N * 3 + 10)))
    pic.save(sys.argv[4])
