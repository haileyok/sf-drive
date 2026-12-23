"""Treasure Island and Yerba Buena Island's houses, for the far land: the two hangars and the old exposition's buildings, the barracks and the
new towers (Isle House, 22 storeys), the rows of flats; storeys of windows as bands, some of them lit at night.

  island_terrain.py treasure 3250 2950 5150 6050 4 first, then  tools/b4.sh treasure_island.py [--look 0,1] [--fast] [--count]
Outlines and heights from OpenStreetMap (far/far_osm.json; storeys x 3.2 m where it gives storeys, by kind where it gives neither); the ground
from the USGS 1 m model. The bridge's towers are the bridge's."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blocks import *  # noqa
from shapely.geometry import Polygon as SP
from shapely.geometry.polygon import orient

FAR = SCRATCH / "work/landmarks/far"
OSM = json.loads((FAR / "far_osm.json").read_text())["treasure"]
T = np.load(FAR / "treasure_terrain.npz")
HG, TX0, TZ0, TS = T["h"], float(T["x0"]), float(T["z0"]), float(T["step"])
BLD = [q for q in OSM if ("building" in q["tags"] or "building:part" in q["tags"]) and q["pts"][0] == q["pts"][-1] and len(q["pts"]) > 3
       and SP(q["pts"]).is_valid and SP(q["pts"]).area > 12]
CX = sum(SP(q["pts"]).centroid.x for q in BLD) / len(BLD)
CZ = sum(SP(q["pts"]).centroid.y for q in BLD) / len(BLD)
S = Site("treasure_island", CX, CZ, 0.0, 0.0, "OpenStreetMap, USGS 1 m elevation")
KIND = {"hangar": 20.0, "house": 7.0, "detached": 7.0, "apartments": 13.0, "residential": 10.0, "condominium": 16.0, "garage": 3.5, "shed": 3.0,
        "industrial": 9.0, "warehouse": 9.0, "school": 8.0, "church": 10.0, "roof": 4.0}
TINTS = [col("#d8d2c4"), col("#cfc5b0"), col("#bdb8ad"), col("#e0dcd2"), col("#c8b9a0"), col("#a9a59c")]
WALL = lambda: plain("treasure_wall", "#ffffff", .8, 0)
BAND = lambda: plain("treasure_rooms_windows", "#2a2e31", .1, 0)
LIT = lambda: plain("treasure_window_glow", "#2a2e31", .1, 0, "#ffd9a8", 1.0)


def M2(p):
    return (-(p[0] - CX), -(p[1] - CZ))


def hw(x, z):
    i, k = int(np.clip(round((x - TX0) / TS), 0, HG.shape[1] - 1)), int(np.clip(round((z - TZ0) / TS), 0, HG.shape[0] - 1))
    v = HG[max(0, k - 1):k + 2, max(0, i - 1):i + 2]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else 2.0


def height(t):
    try:
        return float(str(t["height"]).replace("m", "").split()[0])
    except (KeyError, ValueError, IndexError):
        pass
    if "building:levels" in t:
        try:
            return float(t["building:levels"]) * 3.2 + 1.0
        except ValueError:
            pass
    return KIND.get(t.get("building", ""), 6.0)


def house(B, q, k):
    t = q["tags"]
    h = height(t)
    if h > 90:                                          # the bridge's towers
        return
    r = list(orient(SP([M2(p) for p in q["pts"][:-1]]).buffer(0), 1).exterior.coords)[:-1]
    if len(r) < 3:
        return
    g = [hw(*p) for p in q["pts"]]
    lo, z0 = min(g) - 2.0, float(np.median(g))
    z1 = z0 + h
    rng = random.Random(q["id"])
    tint = TINTS[rng.randrange(len(TINTS))]
    hangar = t.get("building") == "hangar"
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        if math.hypot(b[0] - a[0], b[1] - a[1]) < .4:
            continue
        w = Wall(B, a, b)
        with B.paint(tint, .03):
            w.rect(0, w.L, lo, z1, WALL(), 0.0)
        if hangar or w.L < 4 or h < 4:
            continue
        n = max(1, int((h - 1.0) / 3.2))
        st = (h - 1.0) / n
        with B.paint((1, 1, 1), 0):                     # each storey's band of windows; some lit after dark
            m = max(1, round((w.L - 1.2) / 6.0))
            du = (w.L - 1.2) / m
            for s in range(n):
                za = z0 + 1.0 + s * st + st * .3
                for j in range(m):                      # a flat's worth of windows at a time
                    w.rect(.6 + j * du, .6 + (j + 1) * du, za, za + st * .45, LIT() if rng.random() < .25 else BAND(), .03)
    with B.paint(raw("#7d7b76") if not hangar else raw("#6e706f"), .04):
        B.flat([r], z1, M.roof)


def build(B):
    for k, q in enumerate(BLD):
        house(B, q, k)


def far(B):
    build(B)


def eye(x, z, h, tx, tz, th, fov, night=0):
    return ((-(x - CX), -(z - CZ), h), (-(tx - CX), -(tz - CZ), th), fov, night)


# from the Embarcadero by the Ferry Building, three kilometres; from the bridge's deck over Yerba Buena; at night from the Embarcadero
EYES = [eye(1500.0, 2900.0, 8.0, CX, CZ, 10.0, 20), eye(3700.0, 3400.0, 60.0, CX, CZ, 5.0, 45), eye(1500.0, 2900.0, 8.0, CX, CZ, 10.0, 20, 1)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        b = CM("x")
        b.fine = True
        build(b)
        log("all", sum(len(q) - 2 for q in b.f), len(BLD))
        sys.exit()
    if flag("look"):
        ob = built(S, build, ao=False, fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    publish(S, build, far, [(-40, 20, 2500, (0, 0, 20), 45)], footprint=None, extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=1500)
