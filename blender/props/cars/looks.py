"""Seeded kits: which wheels, rack, trim, dirt, damage, plate and stickers a car gets. looks(body, i) is always the same for the same i."""
import zlib
import numpy as np
import bodies

VARIANT = ["sedan", "compact", "crossover", "suv", "ev", "wedge", "pickup", "van", "city", "boxy", "minivan"]  # order of BODY in pipeline/streets_cars.py
RIMS = dict(sedan="split5 ten multi five cover yspoke", compact="cover split5 seven yspoke multi", crossover="five split5 yspoke seven multi", suv="six five split5 seven", ev="turbine multi yspoke", wedge="split5 cover2 turbine",
            pickup="six five steel seven", van="steel cover2 steel cover", city="turbine cover five seven", boxy="cover cover2 steel seven", minivan="seven split5 cover2 multi")
FINISH = ["silverpaint", "silverpaint", "alloy", "gunmetal", "blackrim"]


def look(body, i):
    r = np.random.default_rng(zlib.crc32(f"{body}{i}".encode()))
    pick = lambda a: a[int(r.integers(len(a)))]
    s = bodies.BODIES[body]
    kinds = RIMS[body].split()
    k = dict(seed=int(r.integers(1 << 30)), rim=kinds[i % len(kinds)], rim_finish=pick(FINISH), dirt=round(float(r.uniform(.15, .95)), 2), fit=round(float(r.uniform(.7, 1.6)), 2),
             plate="0" + "".join(pick("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(3)) + "".join(str(r.integers(10)) for _ in range(3)), frame=pick(["black", "black", "chrome", "gloss"]), steer=round(float(r.normal(0, 7)), 1))
    if k["rim"] == "steel":
        k["rim_finish"] = pick(["black", "black", "silverpaint"])
    if k["rim"].startswith("cover"):
        k["rim_finish"] = pick(["silverpaint", "silverpaint", "alloy"])
    k["trim"] = "chrome" if body in ("boxy",) or r.random() < .35 else "black"
    if r.random() < .22:
        k["shade"] = pick(["foil", "foil", "cream"])
    if r.random() < .12 and body != "van":
        k["tint"] = True
    if body in ("crossover", "suv", "minivan"):
        if r.random() < .7:
            k["rails"] = pick(["black", "silverpaint", "chrome"])
    if body not in ("pickup", "van", "ev") and r.random() < .22:
        k["bars"] = pick(["black", "silverpaint"])
        if r.random() < .5:
            k["box"] = pick(["black", "gunmetal"])
    if body == "van":
        k["trim"] = "black"
        if i % 2 == 0:
            k["bars"], k["ladder"] = "silverpaint", "alloy"
    z = next(p[1] for p in s["plates"] if p[3] > 0)
    st, top = [], s["lay"]["bumper_r"][2][1]
    if r.random() < .55:  # residents' permit, low on the left
        st.append((int(r.integers(2)), .52 * s["w"] / .9, round(z if z < top else top - .055, 3), .062, float(r.normal(0, 1.5))))
    for _ in range(int(r.choice([0, 0, 0, 1, 1, 2, 4]))):
        w, h, u = float(r.uniform(.08, .12)), z + float(r.uniform(-.03, .09)), float(r.choice([-1, 1]) * r.uniform(.24, .50) * s["w"] / .9)
        if abs(h - top) < w / 2 + .015:  # not across the gap above the bumper
            h = top + w / 2 + .015
        if all(np.hypot(u - q[1], h - q[2]) > (w + q[3]) * .72 for q in st):
            st.append((int(r.integers(2, 16)), round(u, 3), round(h, 3), w, float(r.normal(0, 3))))
    k["stickers"] = st
    y0, y1 = s["axle_f"] + .75, s["axle_r"] - .55
    if r.random() < .14:
        k["dent"] = (pick("LR"), round(float(r.uniform(y0, y1)), 2), round(s["lay"]["sill"] + float(r.uniform(.12, .32)), 2), round(float(r.uniform(.07, .15)), 3), round(float(r.uniform(.008, .020)), 4))
    if r.random() < .07:
        k["patch"] = (pick(["door_f", "door_r", "fender", "hood"]) + "." + pick("LR"), round(float(r.uniform(.35, .8)), 2))
    return k


def moving(body):
    """the one look a body has in the traffic: nothing that tells it from the others at once, and no sun shade"""
    k = look(body, 90 + VARIANT.index(body))
    for q in ("shade", "box", "tint", "patch", "dent") + (() if body == "van" else ("bars",)):
        k.pop(q, None)
    k["dirt"] = round(.15 + .55 * k["dirt"], 2)
    return k


if __name__ == "__main__":
    import json, sys
    print(json.dumps(moving(sys.argv[1]) if sys.argv[2] == "drive" else look(sys.argv[1], int(sys.argv[2]))))
