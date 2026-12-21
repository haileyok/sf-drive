"""One person from their line in the table: body, clothes from the inside out, shoes, hair -> a list of pieces, kept in WORK/made/<name>.pkl
    py make.py <name> ..."""
import copy, os, pickle, sys, time
import numpy as np
import garments as G
from extras import add, around, body, button, clear, collar, cord, even, eyes, glasses, hood, lining, lip, neckband, note, puffed, rollneck, rows, shirtcollar, sill, solid, which
from forms import Wearer, smooth
from hair import beard, hair, wisps
from looks import LOOKS, MOODS, TYPES
from mh import Person, WORK, norm, normals
from shoes import barefoot, shoes
import things
from swing import fitted
import wraps


def finished(w, q, line):
    """rims, bands, collars, thickness"""
    note(q); q["top"], q["low"] = q["A"][:, 5].max(), q["A"][:, 5].min(); names = [which(q, r, w) for r in q["rims"]]; q["rimnames"] = names; th = line.get("edge", .004)
    for r, nm in zip(q["rims"], names):
        if nm == "neck" and any(line.get(k) is not None for k in ("neckband", "roll", "shirt", "stand")): print("      neck opening evened out by up to %.0f mm" % (even(q, r, w) * 1e3))
    q["sill"] = sill(q, w)
    for r, nm in zip(q["rims"], names):
        k0 = len(q["x"])
        if nm == "neck" and line.get("neckband"): neckband(q, r, **line["neckband"]); clear(q, w, k0, line["neckband"].get("thick", .0022))
        elif nm == "neck" and line.get("roll"): rollneck(q, r, w, **line["roll"]); clear(q, w, k0, .001)
        elif nm == "neck" and line.get("hood"): hood(q, r, w=w, **line["hood"]); clear(q, w, k0, .001)
        elif nm == "neck" and line.get("shirt") is not None: shirtcollar(q, r, w, **line["shirt"]); clear(q, w, k0, .0008)
        elif nm == "front" and line.get("collar"): collar(q, r, w, **line["collar"]); lip(q, r, th, .03); clear(q, w, k0, .001)
        elif nm == "neck" and line.get("stand"): neckband(q, r, w=w, **line["stand"]); clear(q, w, k0, line["stand"].get("thick", .0022))
        else: lip(q, r, th, .035 if nm in ("hem", "front") else .022)
    return q


def head(w, L, P):
    """hair, beard and what the head wears; the skin learns where hair grows out of it. Gives back the hair and the hats"""
    h = g = None
    if L.get("hair"): h = hair(w, L["hair"][0], over=[p for p in P[2:] if p["part"] in (2, 3) and p["kind"] != "lining" and L["hair"][0] in ("long", "wavy", "curly", "tail", "lob", "braids", "locs")], **L["hair"][1]); h["paint"] = ("hair", L["hair"][2] if len(L["hair"]) > 2 else {}); P.append(h); short = L["hair"][0] in ("short", "crop", "swept", "pixie", "afro"); g = wisps(h, **(dict(wide=300, width=.0017, over=.006, rng=(.45, .8), loose=160) if L["hair"][0] == "afro" else dict(wide=190, width=.0024, over=.007, rng=(.25, .6), loose=26) if short else {}))
    hats = [q for t in L.get("things", ()) if t["what"] in ("cap", "beanie", "hard") for q in things.hat(w, t["what"], **{k: v for k, v in t.items() if k != "what"})]
    if hats and L.get("hair"): g = things.pressed(h, g, hats)
    if L.get("beard"): q = beard(w, P[0], **L["beard"]); q["paint"] = ("hair", L["hair"][2] if len(L.get("hair") or ()) > 2 else {}); P.append(q)
    if L.get("hair") and g: g["paint"] = ("wisps", h["paint"][1]); P.append(g)
    if h: x = P[0]["x"]; H = h["head"]; up = x[:, 1] > H.ey - .11; o = np.full(len(x), -.05); o[up] = np.where(H.scalp(x[up]) > .3, H.scalp(x[up], far=True), np.minimum(H.scalp(x[up], far=True), -.001)); P[0]["scalp"] = o; c = np.mean(L["tint"].get("hair") or [[.1] * 3]); P[0]["paint"]["root"] = float(.62 * np.clip(1 - c / .42, .12, 1))
    return h, hats


def socks(L):
    """dark ones in leather shoes, light or grey ones in the others; (colour, how high)"""
    k = sum(ord(c) * 7 ** i for i, c in enumerate(L["name"])); return ((.030, .031, .038), .25) if L["shoes"][0] in ("dress", "loafer", "chelsea", "boot") else (((.56, .55, .53), (.045, .046, .050), (.56, .55, .53), (.24, .24, .25))[k % 4], (.150, .205)[k // 4 % 2])


def make(L):
    t0 = time.time(); T = next(t for t in TYPES if t["name"] == L["body"]); w = Wearer(Person(more=tuple(T.get("more", ())) + MOODS[L.get("mood", "calm")] + tuple(L.get("face", ())), **(T["body"] | L.get("as", {})))); P = [body(w), eyes(w)]; P[0]["paint"] = dict(L.get("skin", {}), man=T["body"]["sex"] > .5, age=L.get("age", 30), vary=sum(ord(c) * 31 ** i for i, c in enumerate(L["name"]))); inner = []
    if L.get("shoes"):
        on = shoes(w, L["shoes"][0]); barefoot(P[0], on); P[0]["paint"]["sock"] = L.get("socks") or socks(L)
        for s in on: note(s); s["paint"] = ("shoe", L["shoes"][1]); P.append(s); inner.append({k: s[k] for k in ("x", "n", "x0", "n0", "x1", "n1")})
    for g in L["wear"]:
        below = any(p.get("tall") for p in P); close = next((v for k, v in (("collar", (.011 + .009 * below, (.060, .030, .020))), ("shirt", (.005, (-.012, .014, .017))), ("roll", (.004, (-.016, .012, .016))), ("hood", (.013 + .006 * below, (-.045, .008, .012))), ("stand", (.010 + .008 * below, (-.020, .012, .015)))) if g.get(k) is not None), None)      # what stands round the neck sits close to it, with room for a collar worn below
        q = getattr(G, g["cut"])(w, inner=inner, **(({} if close is None or g["cut"] != "top" else dict(snug=close[0], rise=close[1])) | g["fit"])); q["tall"] = any(g.get(k) is not None for k in ("shirt", "roll", "hood", "stand")); w.below = below
        if g["cut"] in ("top", "skirt"): q = fitted(w, L, q, [p for p in P if p["part"] in (0, 2, 4)])
        if g.get("puff"): q = puffed(q, **g["puff"])
        inner.append({k: q[k].copy() for k in ("x", "n", "x0", "n0", "x1", "n1")} | dict(free=g.get("free", False))); q = finished(w, q, g); q["paint"] = (g["cloth"], g.get("look", {})); q["part"] = g.get("part", q["part"])
        if g.get("lined", g["fit"].get("front") is not None): l = lining(q, g.get("edge", .004)); l["paint"] = g.get("inside", q["paint"]); P.append(l)
        s = q.pop("sill", None)
        if s: s |= dict(paint=(g["cloth"], g.get("look", {}) | dict(zip_=False)), part=q["part"], top=q["top"], low=q["low"]); P.append(s)          # the cloth itself, in its own shade: black would be a hole
        P.append(q)
        if g.get("buttons"):
            B = []
            for y in g["buttons"]["y"]:
                on = (q["A"][:, 2] == 0) & (np.abs(q["A"][:, 5] - y) < .006) & (q["A"][:, 6] > .03) & (q["A"][:, 4] * g["buttons"].get("side", 1) > 0); i = np.flatnonzero(on); j = i[np.argmin(np.abs(np.abs(q["A"][i, 4]) - np.abs(q["A"][i, 4]).min() - .022))]; B.append(button(q, q["x"][j], g["buttons"].get("r", .0105)))
            b = solid(B, "plain", 8 if g["buttons"].get("metal") else q["part"]); b["paint"] = ("plain", dict(colour=g["buttons"].get("colour", (.03, .02, .015)), rough=.35)); P.append(b)
        if g.get("cords"):
            z = q["x"][(np.abs(q["x"][:, 0]) < .06) & (q["A"][:, 2] == 0)]; T_ = w.P.J["neck"][1] - .055; c = [cord(q, [sg * .038, T_, z[np.abs(z[:, 1] - T_) < .02][:, 2].max()], g["cords"].get("long", .17) * (1 + .12 * sg), side=sg, seed=sg) for sg in (-1, 1)]; b = solid(c, "plain", q["part"]); b["paint"] = ("plain", dict(colour=g["cords"].get("colour", (.55, .54, .51)), rough=.85)); P.append(b)
        print("   ", g["cut"], g["cloth"], names(q), "%.0f s" % (time.time() - t0), flush=True)
    h, hats = head(w, L, P)
    for t in L.get("things", ()):
        r = {k: v for k, v in t.items() if k != "what"}
        P += hats if t["what"] in ("cap", "beanie", "hard") else things.headphones(w, h, **r) if t["what"] == "headphones" else (wraps.KIND | things.KIND)[t["what"]](w, P, **r)
    if L.get("glasses"):
        g, l = glasses(w, P[0], **L["glasses"]); b = solid(g, "frame", 8); b["paint"] = ("plain", dict(colour=L["glasses"].get("colour", (.03, .022, .018)), rough=.32)); P.append(b)
        if l: b = solid(l, "lens", 8); b["paint"] = ("plain", dict(colour=(.012, .012, .013), rough=.12)); P.append(b)
    d = dict(look=L, pieces=P, J=w.P.J, J0=w.P.J0, wearer=dict(J=w.J, crotch=w.crotch)); os.makedirs(WORK + "made", exist_ok=True)
    for p in P: [p.pop(a, None) for a in ("_t", "head", "plane", "over")]
    pickle.dump(d, open(WORK + f"made/{L['name']}.pkl", "wb")); print(L["name"], "made in %.0f s:" % (time.time() - t0), {p["kind"]: len(p["f"]) for p in P}); return d


def names(q): return q.get("rimnames")


def draft(d):
    """a quick picture without paint"""
    import quick
    out = WORK + "look/"; C = dict(skin=(.55, .38, .30), eye=(.6, .6, .6), hair=(.08, .045, .025), jeans=(.05, .07, .13), sneaker=(.6, .6, .58), plain=(.03, .02, .02)); K = {2: (.55, .52, .45), 3: (.30, .20, .11), 4: (.05, .07, .13), 5: (.5, .5, .48)}; parts = [(p["x"], p["f"], C.get(p["kind"], K.get(p["part"], (.3, .3, .3)))) for p in d["pieces"]]; ps = []
    for i, (e, a, fv, s) in enumerate((((.5, 1.1, 4.4), (0, .88, 0), 25, (420, 800)), ((3.4, 1.2, 2.8), (0, .88, 0), 25, (420, 800)), ((-1., 1.2, -4.3), (0, .88, 0), 25, (420, 800)), ((.45, 1.45, 1.5), (0, 1.38, 0), 27, (560, 800)))): quick.shot(out + f"d_{d['look']['name']}{i}.png", parts, e, a, fv, s); ps.append(out + f"d_{d['look']['name']}{i}.png")
    quick.row(ps, out + f"draft_{d['look']['name']}.png")


if __name__ == "__main__":
    for n in sys.argv[1:]: draft(make(next(l for l in LOOKS if l["name"] == n)))
