"""One pole, not two: the sources give a sign its own post although it hangs on the lamp half a step away, and some rows several times.

  tidy(rows)                                      rows of all kinds in world metres, as streets.py gathers them; says how many of what
  SF_OUT=<public/data> python streets_tidy.py     the same for finished tiles (data/props); writes only those that change

  1. of rows that are the same in every number one stays
  2. a sign post within 0.55 m of a lamp, a mast, a signal or another sign post goes; its signs and names hang on that one
  3. of two lamps of a kind within 9 m that light the same side of a street one goes, its signs hang on the other: each sign in the city's list has its own reading of where its pole is
  4. every sign and name hangs in front of its pole and not inside it, and none hangs over another
  5. a lamp that stands in a signal or a mast steps aside along the kerb, and so does what stands low there (meters, hydrants, bins ...) where a pole goes through it"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree

from streets_signs import SIZE

# half a pole's width where signs hang; the biggest at the foot of Path of Gold, whose signs hang at eye level
R = {"signal_post": .057, "signal_pole": .068, "signal_mast": .135, "signal_mast_lamp": .137, "lamp_cobra": .136, "lamp_cobra_tall": .115, "lamp_cobra_double": .114, "lamp_acorn": .06,
     "lamp_golden_triangle": .08, "lamp_dragon": .145, "lamp_path_of_gold": .16, "muni_pole": .136, "utility_pole": .20, "sign_post": .031}
FOOT = {"lamp_path_of_gold": .45, "lamp_golden_triangle": .30, "lamp_dragon": .28, "signal_mast": .26, "signal_mast_lamp": .26, "utility_pole": .20, "lamp_cobra_tall": .24, "signal_pole": .19}
LOW = {"meter": .12, "hydrant": .17, "hydrant_awss": .20, "bin": .32, "bike_rack": .10, "paystation": .22, "bus_stop_pole": .06, "fire_alarm_box": .12, "bollard": .10, "mailbox": .30}
NEAR, TWIN = .55, 9.0
ALIKE = {"lamp_cobra_tall": "lamp_cobra", "lamp_cobra_double": "lamp_cobra", "lamp_wood_arm": "lamp_cobra"}


def turn(a):
    return abs((a + np.pi) % (2 * np.pi) - np.pi)


def tidy(rows):
    said = Counter()
    for k in rows:
        seen, keep = set(), []
        for r in rows[k]:
            q = (*(round(v, 2) for v in r[:4]), *map(str, r[4:]))
            if q in seen:
                said["the same twice", k] += 1
                continue
            seen.add(q); keep.append(r)
        rows[k] = keep
    # ---- lamps that stand in another pole
    solid = [(r[0], r[2], R[k]) for k in ("signal_post", "signal_pole", "signal_mast", "signal_mast_lamp", "utility_pole", "muni_pole") for r in rows.get(k, [])]
    tree = cKDTree([q[:2] for q in solid])
    for k in ("lamp_cobra", "lamp_cobra_tall", "lamp_cobra_double", "lamp_acorn"):
        for r in rows.get(k, []):
            d, m = tree.query([r[0], r[2]])
            if d < R[k] + solid[m][2] + .02:
                a = np.array([np.cos(r[3]), -np.sin(r[3])]); v = np.array([r[0], r[2]]) - solid[m][:2]
                q = max((np.array(solid[m][:2]) + a * s for s in (.85, -.85)), key=lambda q: (tree.query(q)[0] > .5, a @ v * (a @ (q - solid[m][:2])) >= 0))
                r[0], r[2] = float(q[0]), float(q[1])
                said["lamps that stood in another pole", k] += 1
    # ---- poles
    poles = [(k, r) for k in R for r in rows.get(k, [])]
    xz = np.array([(r[0], r[2]) for _, r in poles])
    tree = cKDTree(xz)
    to = {}                                        # sign post -> what holds its signs now
    order = sorted((n for n, (k, _) in enumerate(poles) if k == "sign_post"), key=lambda n: (poles[n][1][5] == 1, poles[n][1][:3]))  # the tall ones stay longest
    for n in order:
        near = [m for m in tree.query_ball_point(xz[n], NEAR) if m != n and m not in to]
        if near:
            m = min(near, key=lambda m: (poles[m][0] == "sign_post", np.hypot(*(xz[m] - xz[n]))))
            to[n] = m
            said["posts that another pole replaces", poles[m][0]] += 1
    # ---- one lamp where the list of signs has the same pole twice, a few steps apart; the one that carries more stays
    hang = [(r[0], r[2]) for k in ("sign", "street_blade") for r in rows.get(k, [])]
    load_ = [len(l) for l in cKDTree(hang).query_ball_point(xz, .5)] if hang else [0] * len(poles)
    lamps = [n for n, (k, _) in enumerate(poles) if k.startswith("lamp_")]
    for i, j in sorted(cKDTree(xz[lamps]).query_pairs(TWIN), key=lambda t: float(np.hypot(*(xz[lamps[t[0]]] - xz[lamps[t[1]]])))) if lamps else ():
        n, m = sorted((lamps[i], lamps[j]), key=lambda n: (load_[n], -n))
        if n in to or m in to or ALIKE.get(poles[n][0], poles[n][0]) != ALIKE.get(poles[m][0], poles[m][0]):
            continue
        v, h = xz[n] - xz[m], poles[m][1][3]
        d, bend, across = np.hypot(*v), turn(poles[n][1][3] - h), abs(v @ np.array([np.sin(h), np.cos(h)]))  # its arm points across the street
        if not (d < 3 or bend < 1.3 and d < 6 or bend < .6 and across < 2.5):
            continue
        to[n] = m; load_[m] += load_[n]
        said["lamps that stood there twice", poles[n][0]] += 1
    # and nowhere more than three within 12 m, whatever way they face
    near = cKDTree(xz[lamps]).query_ball_point(xz[lamps], 12) if lamps else []
    for i in sorted(range(len(lamps)), key=lambda i: (load_[lamps[i]], i)):
        l = [lamps[j] for j in near[i] if j != i and lamps[j] not in to]
        if lamps[i] not in to and len(l) > 2:
            m = min(l, key=lambda m: float(np.hypot(*(xz[m] - xz[lamps[i]]))))
            to[lamps[i]] = m; load_[m] += load_[lamps[i]]
            said["lamps in a crowd", poles[lamps[i]][0]] += 1
    gone = {id(poles[n][1]) for n in to}
    for k in {poles[n][0] for n in to}:
        rows[k] = [r for r in rows[k] if id(r) not in gone]

    def last(n):
        while n in to:
            n = to[n]
        return n
    # ---- what hangs on them
    held = defaultdict(list)
    for kind in ("sign", "street_blade"):
        for r in rows.get(kind, []):
            p, f = np.array([r[0], r[2]]), np.array([np.sin(r[3]), np.cos(r[3])])
            near = tree.query_ball_point(p, .5)
            if not near:
                said["without a pole", kind] += 1
                continue
            def off(m):  # how badly the pole fits: it stands behind the sign (a name on a post: in it)
                v = p - xz[m]; a = v @ f
                return abs(v @ np.array([f[1], -f[0]])) * 2 + abs(a - (R[poles[m][0]] + .02 if kind == "sign" or r[5] else 0)) + (.05 if last(m) != m else 0) * 0
            m = min(near, key=lambda m: (round(off(m), 2), m))
            held[last(m)].append((kind, r, last(m) != m))
    drop = set()
    for m, l in held.items():
        k, pole = poles[m]
        for kind, r, moved in l:
            f = np.array([np.sin(r[3]), np.cos(r[3])]); a = (np.array([r[0], r[2]]) - xz[m]) @ f
            if kind == "street_blade" and k != "sign_post" and r[5] == 0:
                r[5] = 1                           # the kind that reaches out from a pole instead of sitting on a post
                said["names clamped to a pole", k] += 1
            want = (0 if kind == "street_blade" and r[5] == 0 else R[k] + (.015 if kind == "sign" else .028))
            if moved or a < want - .012:
                if not moved:
                    said["hung inside the pole", k, kind] += 1
                r[0], r[2] = (float(v) for v in xz[m] + f * want)
        # none over another: those that were here first keep their place, the others go below them, or above if there is no room
        done = []
        for kind, r, moved in sorted(l, key=lambda t: (t[2], -t[1][1])):
            h = (.30 if r[5] else .20) if kind == "street_blade" else SIZE.get(r[5], .6)
            same = [(y, q) for y, q, a, w in done if turn(a - r[3]) < .5 or (kind == w == "street_blade")]
            free = lambda y: all(abs(y - z) > (h + q) / 2 - .01 for z, q in same)
            if (moved or kind == "sign" and k == "sign_post" and any(t[2] for t in l)) and not free(r[1]):
                low = pole[1] + 1.5 + h / 2; top = pole[1] + (3.0 if k == "sign_post" else 4.2)
                tries = sorted((z + s * ((h + q) / 2 + .03) for z, q in same for s in (-1, 1)), key=lambda y: (y > r[1], abs(y - r[1])))
                y = next((y for y in tries if low < y < top and free(y)), None)
                if y is None:
                    drop.add(id(r)); said["no room left", kind] += 1
                    continue
                r[1] = float(y); said["moved up or down", kind] += 1
            done.append((r[1], h, r[3], kind))
    for kind in ("sign", "street_blade"):
        rows[kind] = [r for r in rows.get(kind, []) if id(r) not in drop]
    # ---- what stands low
    for k, w in LOW.items():
        for r in rows.get(k, []):
            for m in sorted(tree.query_ball_point([r[0], r[2]], .8)):
                if m in to or poles[m][0] == "sign_post" and k in ("bus_stop_pole", "bike_rack"):
                    continue
                need = w + FOOT.get(poles[m][0], R[poles[m][0]]) + .06
                v = np.array([r[0], r[2]]) - xz[m]
                if np.hypot(*v) >= need:
                    continue
                along = np.array([np.cos(r[3]), -np.sin(r[3])]); a, b = v @ along, v - (v @ along) * along
                q = xz[m] + b + along * (np.sqrt(max(need ** 2 - b @ b, 0)) + .02) * (1 if a >= 0 else -1)
                r[0], r[2] = float(q[0]), float(q[1])
                said["stepped aside", k] += 1
                break
    return said


def load(out):
    """finished tiles -> rows in world metres, and what `save` needs to know"""
    from common import TILE
    rows, old, where = defaultdict(list), {}, {}
    for f in sorted((out / "props").glob("*_*.json")):
        i, j = (int(v) for v in f.stem.split("_"))
        old[i, j] = json.loads(f.read_text())
        for k, l in old[i, j].items():
            for r in l:
                q = [r[0] + i * TILE, r[1], r[2] + j * TILE, *r[3:]]
                where[id(q)] = i, j, r, q
                rows[k].append(q)
    return rows, (old, where)


def save(out, rows, keep):
    """writes the tiles that are another now; rows that nobody touched stay as they were, to the letter"""
    from common import TILE
    old, where = keep
    new = {t: {k: [] for k in d} for t, d in old.items()}
    for k, l in rows.items():
        for q in l:
            i, j, r, _ = where[id(q)]
            if abs(q[0] - r[0] - i * TILE) > .001 or abs(q[2] - r[2] - j * TILE) > .001 or abs(q[1] - r[1]) > .001 or q[3:] != r[3:]:
                i, j = int(np.floor(q[0] / TILE)), int(np.floor(q[2] / TILE))
                r = [round(q[0] - i * TILE, 2), round(q[1], 2), round(q[2] - j * TILE, 2), *q[3:]]
            new.setdefault((i, j), {}).setdefault(k, []).append(r)
    n = 0
    for (i, j), d in new.items():
        d = {k: l for k, l in d.items() if l or k in old.get((i, j), {}) and not old[i, j][k]}
        if d != old.get((i, j)):
            f = out / "props" / f"{i}_{j}.json"; t = f.with_suffix(f".{os.getpid()}.tmp")
            t.write_text(json.dumps(d, separators=(",", ":"))); os.replace(t, f); n += 1
    return n


if __name__ == "__main__":
    from common import OUT
    rows, keep = load(OUT)
    for what, n in sorted(tidy(rows).items(), key=lambda t: str(t[0])):
        print(n, *what)
    print(save(OUT, rows, keep), "tiles written")
