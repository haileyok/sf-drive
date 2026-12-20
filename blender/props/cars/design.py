"""Flat views of a body with a 10 cm grid and every outline drawn on it: python design.py <body> <out.png> [views]"""
import sys, math
import numpy as np
from PIL import ImageDraw
import surf, look, bodies, outline
name, out = sys.argv[1], sys.argv[2]
views = sys.argv[3].split(",") if len(sys.argv) > 3 else ["side", "front", "rear", "top"]
s = bodies.BODIES[name]
b = surf.Body(s)
v, f = surf.mesh(b, .012)
n = b.normal(v)
D = 400.
ims = []
for w in views:
    L, H = (5.2, 1.8) if w in ("side", "top") else (2.1, 1.8)
    px = 300 if w in ("side", "top") else 420
    W, Hh = int(L * px), int(H * px)
    C = np.array([0, s["l"] / 2, .8])
    az, el = {"side": (90, 0), "front": (0, 0), "rear": (180, 0), "top": (90, 89.99)}.get(w, (float(w) if w.lstrip("-").replace(".", "").isdigit() else 0, 0))
    im = look.render(v, f, n, np.zeros(len(f), int), {0: ((.33, .36, .4), "paint")}, az=az, el=el, dist=D, fov=2 * math.degrees(math.atan(L / 2 / D)), W=W, H=Hh, at=C, mode="paint")
    d = ImageDraw.Draw(im)
    a = math.radians(az)

    def at(u, z):
        return (W / 2 + (u - uc) * sg * px, Hh / 2 - (z - .8) * px)
    if w == "top":  # Y to the right, X downwards = car's left side at the bottom
        def at(x, y):
            return (W / 2 + (y - C[1]) * px, Hh / 2 + x * px)
    uc, sg = (C[1] * math.sin(a), 1) if w != "rear" else (0, -1)
    for k in range(-10, 60):
        c = (90, 200, 120) if k % 5 == 0 else (70, 90, 80)
        if w == "top":
            d.line([at(-1, k / 10), at(1, k / 10)], c); d.line([at(k / 10, -1), at(k / 10, 6)], c)
        else:
            d.line([at(k / 10, 0), at(k / 10, 1.8)], c); d.line([at(-2, k / 10), at(6, k / 10)], c)
        if k % 5 == 0:
            d.text(at(-.95, k / 10) if w == "top" else at(k / 10, .02), f"{k/10}", (255, 255, 0))
    for nm, r in getattr(bodies, "regions")(name).items():
        vw = r["view"]
        ang = outline.VIEWS.get(vw, vw) if isinstance(vw, str) else vw
        show = (w == "top" and ang is None) or (w not in ("top", "rear") and ang is not None and abs(ang - az) < 1) or (w == "rear" and vw == "front" and r.get("back")) 
        if w == "front" and r.get("back"): show = False
        if not show:
            continue
        P = [at(*q) for q in r["poly"]]
        d.line(P + [P[0]], (255, 90, 60) if r.get("kind") != "glass" else (60, 160, 255), 2)
        if w in ("front", "rear", "top"):
            P = [at(-q[0], q[1]) for q in r["poly"]]; d.line(P + [P[0]], (255, 90, 60), 1)
        d.text(P[0], nm, (255, 255, 255))
    ims.append(im)
from PIL import Image
Wm = max(i.size[0] for i in ims)
rows, y = [], 0
S = Image.new("RGB", (Wm, sum(i.size[1] for i in ims)))
x = 0; rowh = 0
for i in ims:
    if x + i.size[0] > Wm:
        x = 0; y += rowh; rowh = 0
    S.paste(i, (x, y)); x += i.size[0]; rowh = max(rowh, i.size[1])
S.crop((0, 0, Wm, y + rowh)).save(out)
