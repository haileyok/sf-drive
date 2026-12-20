"""Seeded kits: which wheels, rack, trim, dirt, damage, plate and stickers a car gets. looks(body, i) is always the same for the same i."""
import zlib
import numpy as np
import bodies

VARIANT = ["sedan", "compact", "crossover", "suv", "ev", "wedge", "pickup", "van", "city", "boxy", "minivan", "coupe"]  # order of BODY in pipeline/streets_cars.py; the coupe only drives
RIMS = dict(sedan="split5 ten multi five cover yspoke", compact="cover split5 seven yspoke multi", crossover="five split5 yspoke seven multi", suv="six five split5 seven", ev="turbine multi yspoke", wedge="split5 cover2 turbine",
            pickup="six five steel seven", van="steel cover2 steel cover", city="turbine cover five seven", boxy="cover cover2 steel seven", minivan="seven split5 cover2 multi", coupe="ten split5 multi yspoke")
# cabs and company cars among the parked ones: (body, look) -> scheme in livery.py
COMPANY = {("van", 4): "parcel", ("van", 5): "flowers", ("van", 6): "plumbing", ("van", 7): "bakery", ("van", 8): "linen", ("van", 9): "electric", ("sedan", 5): "cab_yellow", ("crossover", 4): "cab_lantern", ("minivan", 3): "cab_yellow"}
MOVING = {"cab": ("sedan", "cab_yellow"), "cab2": ("crossover", "cab_lantern"), "cab3": ("minivan", "cab_lantern"), "van1": ("van", "parcel"), "van2": ("van", "bakery"), "van3": ("van", "electric"), "van4": ("van", "linen")}
WALK_IN = {"step1": "parcel", "step2": "ice"}
DRIVE = VARIANT[:-1] + ["sport"] + list(MOVING) + ["bus"] + list(WALK_IN) + ["coupe"]  # car.v<n> in the traffic
# the look that stands for all of its body in the distance: nothing on the roof, silver wheels, nothing behind the windscreen
PLAIN = dict(sedan=2, compact=1, crossover=1, suv=3, ev=1, wedge=1, pickup=2, van=1, city=1, boxy=1, minivan=1)
BARE = {("sedan", 1)}  # one roof box is enough for a body
# how many of the parked cars that fall on such a look keep it (`share` in the manifest, props.ts): a street has few of them
SHARE = dict(livery=.07, box=.12, cover=.14, sport=.25, coupe=.5)
FINISH = ["silverpaint", "silverpaint", "alloy", "gunmetal", "blackrim"]


BUSES = [dict(number="7305", plate="1204417"), dict(number="7341", plate="1311862", signs=dict(front="22 POTRERO HILL", side="22 POTRERO HILL", rear="22"))]


GUESTS = {("boxy", 3): "sport", ("boxy", 4): "coupe"}  # rare bodies that park where the boxy cars do


def look(body, i):
    if (body, i) in GUESTS:
        b = GUESTS[body, i]
        return look(b, 0) if b != "sport" else dict(seed=917, rim="split5", rim_finish="blackrim", rim_tris=3200, dirt=.45, fit=.8, cap="blackrim", plate="0TKV528", frame="gloss", steer=-7)
    if body == "bus":
        return dict(seed=700 + i, rim="steel", rim_finish="silverpaint", dirt=.45, fit=1.6, cap="steel", **BUSES[i % len(BUSES)])
    if body == "step":
        return dict(seed=720 + i, rim="steel", rim_finish="silverpaint", dirt=(.35, .5)[i % 2], fit=1.8, cap="black", livery=list(WALK_IN.values())[i % 2], shirt=[(.03, .045, .10), (.02, .11, .18)][i % 2], plate=("4KLN208", "8DTR613")[i % 2])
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
    if i == PLAIN.get(body):
        for q in ("shade", "box", "bars", "ladder", "tint", "patch", "dent"):
            k.pop(q, None)
        k["rim_finish"], k["dirt"] = "silverpaint", round(.25 + .3 * k["dirt"], 2)
    if (body, i) in BARE:
        k.pop("box", None), k.pop("bars", None)
    return company(body, k, COMPANY[body, i]) if (body, i) in COMPANY else k


def share(body, info):
    """1 for an ordinary car; vans of companies are ordinary"""
    k = info["look"]
    return next((v for q, v in SHARE.items() if k.get(q) or info["body"] == q), 1) if body != "van" else 1


def company(body, k, name):
    """nothing on the roof, no family stickers, steel wheels or covers"""
    for q in ("shade", "box", "tint", "patch", "rails") + (("bars",) if body != "van" else ()):
        k.pop(q, None)
    if body == "van" and name not in ("electric", "plumbing"):
        k.pop("bars", None), k.pop("ladder", None)
    k["stickers"], k["livery"] = [], name
    if "cover2" in RIMS[body] and k["rim"] != "steel" or name.startswith("cab"):
        k["rim"], k["rim_finish"] = "cover2", "silverpaint"
    return k


def moving(body):
    """the one look a body has in the traffic: nothing that tells it from the others at once, and no sun shade"""
    if body in WALK_IN:
        return look("step", list(WALK_IN).index(body))
    if body == "sport":  # the player's: well kept
        return dict(seed=911, rim="fan", rim_finish="silverpaint", rim_tris=5200, dirt=.10, fit=.45, cap="gunmetal", plate="0GRP417", frame="black", shirt=(.035, .045, .075))
    if body in MOVING:
        b, name = MOVING[body]
        k = company(b, look(b, 90 + DRIVE.index(body)), name)
        k["dirt"] = round(.15 + .4 * k["dirt"], 2)
        return k
    k = look(body, 90 + DRIVE.index(body))
    for q in ("shade", "box", "tint", "patch", "dent") + (() if body == "van" else ("bars",)):
        k.pop(q, None)
    k["dirt"] = round(.15 + .55 * k["dirt"], 2)
    return k


if __name__ == "__main__":
    import json, sys
    print(json.dumps(moving(sys.argv[1]) if sys.argv[2] == "drive" else look(sys.argv[1], int(sys.argv[2]))))
