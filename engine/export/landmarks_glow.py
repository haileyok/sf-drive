"""Light at night for the landmarks that are not heroes (landmarks_prep.py): what glows in the scripts gets a luminance, and lamps that stand for it.

- A material whose name says it glows (aviation, lamp, globe, bulb, neon colours, sign, letters, dial, crown ...) gets `emit` in cd/m2 for the night.
  Where it lights its surroundings, one point lamp per cluster of its triangles (2 m cells, coarser where there are too many) with the flux of the
  glowing surface (pi * L * area), flags lit (the lamp stands for it) and nocast (the lamp sits inside the globe or behind the sign). Very large
  glowing faces high up (Salesforce's crown, the domes' skylights, the roof sign) only glow: they light nothing near anyone.
- Floodlights the buildings have at night: City Hall's dome and drum, the Ferry Building's tower; placed from the model's own heights.
Materials the hero scripts gave an engine part of their own (landmarks_engine.py) are left alone.
"""
from __future__ import annotations

import re

import numpy as np

# pattern on the material name: (cd/m2, colour as kelvin or linear rgb, lamps?, share of the surface's flux the lamp gives: the scripts' neon tubes
# and aviation globes are drawn fatter than the real glass, so their full flux would be several times too much[, most lumens one piece may give:
# the luminance comes down for the material where its typical piece is drawn large])
# glows whose picture moves (family drift): speed along u and v in map widths per second, the second layer's shift; Salesforce's crown goes round
# once in about four minutes, a patch on it at about 0.6 m/s
DRIFT = {r"salesforce_tower_crown_glow": (0.0042, 0.0, 0.37)}
RULES = [
    (r"aviation", 3000, (1.0, 0.04, 0.02), True, 0.4, 400),
    (r"crown_glow", 80, 5200, False, 0),                      # Salesforce: soft patches of light, the brightest 80 cd/m2, the mean about 10
    (r"emporium_light|sfmoma_light", 120, 3200, False, 0),
    (r"palace_sign", 500, 3000, False, 0),
    (r"dial_glow", 400, 3600, True, 1),
    # neon: 1000..2000 cd/m2 for a camera set for the street; the scripts' tubes are about twice as thick as real 15 mm glass
    (r"red_glow", 1500, (1.0, 0.07, 0.04), True, 0.15),
    (r"blue_glow", 1500, (0.10, 0.28, 1.0), True, 0.15),
    (r"white_glow", 1500, 4600, True, 0.15),
    (r"bulb_glow", 1500, 2600, True, 1, 120),
    # lit panels: their picture is the emissive map, so letters stay black; the white of the panel comes to about 300 cd/m2, a poster box's to 200
    (r"posters_glow", 230, 4000, True, 1),
    (r"sign_glow|letters_glow|name_glow|board_glow", 400, 4000, True, 1),
    (r"ceiling_glow", 200, 3500, True, 1),
    (r"window_glow", 40, 3200, False, 0),                     # lit windows far off (a room behind a curtain); they light nothing near anyone
    (r"lens_glow", 20000, 3000, False, 1),                     # lamp heads whose light the landmark gives itself (landmarks_decks.py)
    # a lamp gives what a real one does, about 2500 lm at most: where a script drew its globe or lantern large, it shines less than 1500
    (r"lamp_glow|globe_glow|lantern_glow|can_glow|spot_glow|light_glow", 1500, 2900, True, 1, 2500),
]


def kelvin_rgb(k):
    """linear rgb of a black body (Tanner Helland's fit, then to linear), brightest channel 1"""
    t = k / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * np.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * np.log(t - 10) - 305.0447927307)
    c = np.clip(np.array([r, g, b]) / 255.0, 0, 1)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c / c.max()


def colour(c):
    return kelvin_rgb(c) if np.isscalar(c) else np.asarray(c, float) / max(c)


def rule(name):
    for pat, lum, col, lamps, share, *cap in RULES:
        if re.search(pat, name):
            return lum, colour(col), lamps, share, (cap[0] if cap else None)
    return None


def pieces(tri):
    """label of the connected piece of each triangle (corners shared to the millimetre)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, vid = np.unique(np.round(tri.reshape(-1, 3) * 1000).astype(np.int64), axis=0, return_inverse=True)
    vid = vid.ravel().reshape(-1, 3)
    n = int(vid.max()) + 1
    e = np.concatenate([vid[:, [0, 1]], vid[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    return lab[vid[:, 0]]


LUM = {}           # material index -> the luminance it was given (a material shared by landmarks keeps the first one's)


_PIC = {}


def emissive_of(ref):
    """the emissive picture for a material whose colour picture is `ref` ("src:/path/<sheet>_c.webp"): the sheet's own _e map where it has one
    (only what really shines is light in it: a marquee's boards, not its painted band), else the colour picture itself"""
    if not isinstance(ref, str) or not ref.startswith("src:"):
        return None
    if ref.endswith("_c.webp"):
        from pathlib import Path
        e = ref[:-7] + "_e.webp"
        if Path(e[4:]).exists():
            return e
    return ref


def picture(ref):
    """linear luminance of a picture (a quarter of its size), None where it cannot be read"""
    if ref not in _PIC:
        try:
            from PIL import Image
            a = np.asarray(Image.open(ref[4:]).convert("RGB").reduce(4), np.float32) / 255.0
            a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
            _PIC[ref] = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        except OSError:
            _PIC[ref] = None
    return _PIC[ref]


def emit_of(lum, rgb):
    return (lum / (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) * rgb).round(2).tolist()


def clusters(cen, area, nrm, cap=32):
    """triangles (centres, areas, normals times area) -> [(centre, area, normal sum)], at most cap, on cells of 2 m and coarser"""
    g = 2.0
    while True:
        key = np.floor(cen / g).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        if inv.max() + 1 <= cap or g > 64:
            break
        g *= 2
    k = inv.max() + 1
    A = np.bincount(inv, area, k)
    C = np.stack([np.bincount(inv, cen[:, d] * area, k) for d in range(3)], 1) / np.maximum(A, 1e-9)[:, None]
    N = np.stack([np.bincount(inv, nrm[:, d], k) for d in range(3)], 1)
    return [(C[q], A[q], N[q]) for q in range(k) if A[q] > 1e-4]


def glow(name, W, gm, MATS, infos, fresh, uv=None):
    """W: corners of the landmark's triangles in scene coordinates (3 a triangle), gm: material per triangle (index into MATS), infos: material
    index -> the script's info, fresh: material indices this pass may still set. Returns the lamps."""
    tri = W.reshape(-1, 3, 3)
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cr, axis=1) / 2
    cen = tri.mean(1)
    lights = []
    for k in np.unique(gm):
        m = MATS[k]
        if (infos.get(int(k)) or {}).get("engine"):
            continue
        r = rule(m["name"])
        if not r:
            continue
        lum, rgb, lamps, share, cap = r
        sel = gm == k
        if cap and int(k) not in LUM:
            lab = pieces(tri[sel])
            A = np.bincount(lab, area[sel])
            lum = min(lum, cap / (np.pi * float(np.median(A[A > 0])) * share))
        lum = LUM.setdefault(int(k), lum)
        em = None
        if m.get("color"):                         # a lit panel with a picture: its emissive map keeps the letters black; the lamps give what it shines
            e = emissive_of(m["color"])
            if e:
                m["emissive"] = e
                em = picture(e)
        if int(k) in fresh:
            m["emit"], m["when"] = emit_of(lum, rgb), "night"
            for pat, (su, sv, off) in DRIFT.items():          # moving pictures: wgsl/surfaces/drift.wgsl
                if re.search(pat, m["name"]):
                    m["family"], m["p"] = "drift", [0.0, 0.0, su, sv, off] + [0.0] * 7
            m["flags"] = sorted(set(m.get("flags", [])) | ({"lit", "nocast"} if lamps else {"lit"}))
            fresh.discard(int(k))
        if not lamps:
            continue
        a_ = area[sel]
        if em is not None and uv is not None:
            q = uv.reshape(-1, 3, 2)[sel].mean(1) % 1.0
            hh, ww = em.shape
            a_ = a_ * em[np.clip((q[:, 1] * hh).astype(int), 0, hh - 1), np.clip((q[:, 0] * ww).astype(int), 0, ww - 1)]
        if not (a_ > 1e-4).any():
            continue
        # the ceiling of a shop window's box: a lamp for each box, in its middle and bright, or it hangs in the pillar between two of them and lights neither
        box = "ceiling_glow" in m["name"]
        if box:
            lab = pieces(tri[sel])
            groups = [(np.average(cen[sel][lab == q], axis=0, weights=a_[lab == q]), a_[lab == q].sum() * 2.5, (cr[sel] / 2)[lab == q].sum(0) * 2.5) for q in np.unique(lab) if a_[lab == q].sum() > 1e-3]
        else:
            groups = clusters(cen[sel][a_ > 1e-4], a_[a_ > 1e-4], (cr[sel] / 2)[a_ > 1e-4])
        for c, a, n in groups:
            ln = np.linalg.norm(n)
            off = n / ln * 0.25 if ln > 0.5 * a else np.zeros(3)          # a flat sign: the lamp a little in front of it; a globe: in its middle
            lights.append(dict(kind="point", pos=[round(float(v), 3) for v in c + off], radius=round(float(np.clip(np.sqrt(a / (4 * np.pi)), 0.03, 0.15 if box else 0.5)), 3),
                               lumens=round(float(np.clip(np.pi * lum * a * share, 30, 40000))), color=[round(float(v), 4) for v in rgb], when="night",
                               why=f"{m['name']} of {name}"))
    return lights + floods(name, W)


def top_at(W, x, z, below, r=1.0):
    """the highest corner within r of (x, z) under the height `below`"""
    s = (np.abs(W[:, 0] - x) < r) & (np.abs(W[:, 2] - z) < r) & (W[:, 1] < below)
    return float(W[s, 1].max()) if s.any() else None


def spot(pos, aim, angle, lumens, kelvin, why):
    d = np.asarray(aim, float) - pos
    return dict(kind="spot", pos=[round(float(v), 3) for v in pos], dir=[round(float(v), 5) for v in d / np.linalg.norm(d)], radius=0.12, angle=list(angle),
                lumens=lumens, color=[round(float(v), 4) for v in kelvin_rgb(kelvin)], when="night", why=why)


def floods(name, W):
    out = []
    if name == "city_hall":
        hi = W[W[:, 1] > 80]
        ax = hi[:, [0, 2]].mean(0)
        # the dome from the entablature over the colonnade (r 16): 16 lamps aimed at the lantern's foot; the colonnade from its platform
        for q in range(16):
            a = (q + 0.5) / 16 * 2 * np.pi
            u = np.array([np.cos(a), np.sin(a)])
            x, z = ax + 16.0 * u
            y = top_at(W, x, z, 80.0, 0.6)
            if y is None:
                continue
            tx, tz = ax + 3.0 * u
            out.append(spot(np.array([x, y + 0.3, z]), [tx, y + 16.5, tz], (22, 40), 14000, 3000, "floodlight on the dome of city_hall"))
        for q in range(12):
            a = q / 12 * 2 * np.pi
            u = np.array([np.cos(a), np.sin(a)])
            x, z = ax + 17.8 * u
            y = top_at(W, x, z, 64.0, 0.6)
            if y is None:
                continue
            tx, tz = ax + 16.6 * u
            out.append(spot(np.array([x, y + 0.3, z]), [tx, y + 12.0, tz], (14, 30), 6000, 3000, "uplight on the colonnade of city_hall"))
    if name == "ferry_building":
        hi = W[W[:, 1] > 40]
        ax = hi[:, [0, 2]].mean(0)
        # the tower: two lamps before each face, on the roof at its foot, up the shaft to the clock and above
        for f in range(4):
            a = f * np.pi / 2
            u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            for s in (-2.2, 2.2):
                x, z = ax + 7.6 * u + s * v
                y = top_at(W, x, z, 32.0, 0.6)
                if y is None:
                    continue
                tx, tz = ax + 4.4 * u + s * 0.4 * v
                out.append(spot(np.array([x, y + 0.3, z]), [tx, y + 18.0, tz], (16, 32), 9000, 2900, "floodlight on the tower of ferry_building"))
    if name == "golden_gate":
        # the towers lit from below: on each pier and on the roadway, before both faces of each leg, narrow beams up the legs to the saddles
        hi = W[W[:, 1] > 215, :][:, [0, 2]]
        m = hi.mean(0)
        d = np.linalg.svd(hi - m, full_matrices=False)[2][0]
        p = np.array([-d[1], d[0]])
        side = (hi - m) @ d > 0
        for sel in (side, ~side):
            ax = hi[sel].mean(0)
            for sg in (-1, 1):
                for t in (-13.7, 13.7):
                    for y0, up, ang in ((14.0, 200.0, (6, 14)), (79.0, 140.0, (8, 18))):
                        a, b = ax + sg * 17.0 * d + t * p, ax + sg * 5.5 * d + t * p
                        out.append(spot(np.array([a[0], y0, a[1]]), [b[0], y0 + up, b[1]], ang, 150000, 2700, "floodlight on a tower of golden_gate"))
    return out
