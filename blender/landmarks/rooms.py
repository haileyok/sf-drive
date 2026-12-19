"""Lit interiors behind landmark windows, seen by an orthographic camera that looks slightly up (as from the street).

  blender -b -P blender/landmarks/rooms.py        -> WORK/landmarks/rooms/{office_NN,room_NN,hall}.npy (linear RGB)

office_NN  one floor of an office tower, 24 m wide (period, so it tiles), window height 2.8 m; textures.py packs 16 of them
room_NN    one sash window, 1.2 x 2.4 m, of a hotel or an old office building (textures.py adds curtains and blinds)
hall       a lobby, 24 x 6 m
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "props"))
from kit import *  # noqa
import random

OUT = WORK / "landmarks/rooms"
OUT.mkdir(parents=True, exist_ok=True)


def mat(c, rough=.7, emit=0.0, metal=0.0):
    k = f"m{tuple(round(v, 3) for v in c)}{rough}{emit}{metal}"
    m = bpy.data.materials.get(k)
    if m:
        return m
    m = bpy.data.materials.new(k)
    _ = m.node_tree or setattr(m, "use_nodes", True)
    b = bsdf(m)
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = (*c, 1)
        b.inputs["Emission Strength"].default_value = emit
    m["slot"] = True
    return m


def kelvin(t):
    return {2700: (1, .55, .23), 3000: (1, .62, .32), 3500: (1, .74, .48), 4000: (1, .83, .64), 5000: (1, .94, .87), 6000: (.95, .97, 1)}[t]


def shot(path, w, h, tilt, px, z0=0.0, spp=128):
    s = bpy.context.scene
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    s.collection.objects.link(cam)
    s.camera = cam
    a = math.radians(tilt)
    c = Vector((0, 0, z0 + h / 2))
    f = Vector((0, math.cos(a), math.sin(a)))
    cam.location = c - f * 30
    cam.rotation_euler = f.to_track_quat("-Z", "Y").to_euler()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = w
    cam.data.clip_start = 29.99 - h  # the window plane; walls below it are cut away
    s.render.resolution_x, s.render.resolution_y = int(w * px), int(round(h * math.cos(a) * px))
    s.cycles.samples = spp
    s.cycles.max_bounces = 6
    s.view_settings.view_transform = "Raw"
    s.render.image_settings.file_format = "OPEN_EXR"
    s.render.filepath = str(path.with_suffix(".exr"))
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(str(path.with_suffix(".exr")))
    im.colorspace_settings.name = "Non-Color"
    a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(a)
    np.save(path, a.reshape(im.size[1], im.size[0], 4)[::-1, :, :3])
    path.with_suffix(".exr").unlink()
    log(path.name, im.size[:], float(a.mean()))


def dark_world():
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    _ = w.node_tree or setattr(w, "use_nodes", True)
    next(n for n in w.node_tree.nodes if n.type == "BACKGROUND").inputs["Color"].default_value = (0, 0, 0, 1)


def office(i):
    r = random.Random(900 + i)
    reset()
    dark_world()
    B = Builder("o")
    P, H, D = 24.0, 2.8, r.choice((8.0, 10.0, 12.0))
    kind = "full" if i < 6 else "half" if i < 9 else "few" if i < 12 else "dark"
    T = {0: 5000, 1: 4000, 2: 5000, 3: 4000, 4: 3000, 5: 3500}.get(i, r.choice((3000, 3500, 4000, 4000, 5000)))
    col = kelvin(T)
    wallc = r.choice(((.72, .71, .68), (.62, .64, .66), (.74, .70, .62), (.55, .6, .62)))
    # shell: three periods, so that light and side views continue past the edge of the picture
    B.box((0, D / 2, -.05), (3 * P, D, .1), mat(r.choice(((.12, .13, .15), (.2, .18, .16), (.1, .12, .11)))), faces="Z")
    B.box((0, D / 2, H + .05), (3 * P, D, .1), mat((.78, .78, .76)), faces="z")
    B.box((0, D + .05, H / 2), (3 * P, .1, H), mat(wallc), faces="y")
    zones = 8  # of 3 m
    on = [True] * zones
    if kind == "half":
        a = r.randrange(zones)
        on = [((k - a) % zones) < 4 + r.randrange(2) for k in range(zones)]
    elif kind == "few":
        a = r.sample(range(zones), r.choice((1, 2)))
        on = [k in a for k in range(zones)]
    elif kind == "dark":
        on = [False] * zones
    style = r.choice(("troffer", "strip", "down")) if i else "troffer"
    walls = sorted(r.sample(range(zones), r.choice((0, 1, 2, 3)))) if kind == "full" else [k for k in range(zones) if on[k] != on[k - 1]]
    objs = []
    for z in range(zones):
        x0 = -P / 2 + z * 3
        objs.append(("light", x0, on[z]))
        if z in walls:
            objs.append(("wall", x0, r.uniform(4, D)))
        for k in range(2):
            if r.random() < .75:
                objs.append(("desk", x0 + .4 + k * 1.5 + r.uniform(0, .3), r.uniform(.8, 3.4), r.random()))
        if r.random() < .4:
            objs.append(("cab", x0 + r.uniform(0, 2), D - .3, r.uniform(1, 2.1)))
        if r.random() < .35:
            objs.append(("pic", x0 + r.uniform(.3, 1.6), D - .03, r.random()))
    for o in objs:
        for p in (-P, 0, P):
            x = o[1] + p
            if o[0] == "light":
                e = mat(col, 1, 9.0 if o[2] else .02)
                if style == "troffer":
                    for y in np.arange(1.2, D - .5, 2.4):
                        B.box((x + 1.5, y, H - .01), (.6, 1.2, .02), e, faces="z")
                elif style == "strip":
                    for y in np.arange(1.0, D - .5, 2.0):
                        B.box((x + 1.5, y, H - .03), (2.96, .12, .05), mat(col, 1, 26.0 if o[2] else .02), faces="zyYxX")
                else:
                    for y in np.arange(.8, D - .4, 1.5):
                        for k in (.75, 2.25):
                            B.box((x + k, y, H - .01), (.2, .2, .02), mat(col, 1, 55.0 if o[2] else .02), faces="z")
            elif o[0] == "wall":
                B.box((x, o[2] / 2 + .1, H / 2), (.12, o[2], H), mat(wallc))
            elif o[0] == "desk":
                dk = mat((.45, .34, .22) if o[3] < .5 else (.6, .6, .6), .4)
                B.box((x + .7, o[2], .73), (1.4, .7, .04), dk)
                B.box((x + .7, o[2] + .33, .4), (1.4, .03, .7), dk)
                B.box((x + .7, o[2] + .1, 1.05), (.6, .04, .36), mat((.02, .02, .025), .3))
                if o[3] > .6:
                    B.box((x + .7, o[2] + .075, 1.05), (.55, .01, .31), mat((.55, .75, 1), 1, 1.2), faces="Yy")
                B.box((x + .7, o[2] - .7, .75), (.5, .1, .7), mat((.05, .05, .06)))
                B.box((x + .7, o[2] - .5, .45), (.5, .45, .08), mat((.05, .05, .06)))
            elif o[0] == "cab":
                B.box((x + .5, o[2], o[3] / 2), (1.0, .45, o[3]), mat((.4, .4, .42), .4))
            elif o[0] == "pic":
                B.box((x + .6, o[2], 1.55), (1.1, .03, .8), mat(tuple(.15 + .6 * r.random() for _ in range(3))), faces="y")
    if kind == "dark":  # a lit corridor door far inside and an exit sign
        x = r.uniform(-P / 2 + 2, P / 2 - 3)
        B.box((x, D - .06, 1.05), (.9, .02, 2.1), mat(kelvin(3500), 1, .9), faces="y")
        B.box((x, D - .1, 2.35), (.4, .02, .16), mat((.1, 1, .25), 1, 2.0), faces="y")
    # columns
    for k in (-1, 0, 1):
        for x in (-P / 4, P / 4):
            B.box((x + k * P, 2.2, H / 2), (.7, .7, H), mat((.7, .7, .68)))
    B.finish(merge=0)
    shot(OUT / f"office_{i:02d}.npy", P, H, 14, 2048 / P, spp=192)


def room(i):
    r = random.Random(500 + i)
    reset()
    dark_world()
    B = Builder("r")
    w, h = 1.2, 2.4
    W, H, D = r.uniform(2.6, 4), 2.9, r.uniform(3, 4.5)
    X = r.uniform(-.7, .7)
    z0 = -.7
    wall = r.choice(((.72, .66, .52), (.66, .68, .62), (.7, .58, .46), (.6, .66, .7), (.76, .73, .68), (.5, .42, .36), (.62, .5, .5)))
    m = mat(wall)
    B.box((X, D / 2, z0 - .05), (W, D, .1), mat((.25, .15, .09)), faces="Z")
    B.box((X, D / 2, z0 + H + .05), (W, D, .1), mat((.8, .79, .76)), faces="z")
    B.box((X, D + .05, z0 + H / 2), (W, .1, H), m, faces="y")
    B.box((X - W / 2 - .05, D / 2, z0 + H / 2), (.1, D, H), m, faces="X")
    B.box((X + W / 2 + .05, D / 2, z0 + H / 2), (.1, D, H), m, faces="x")
    col = kelvin(r.choice((2700, 2700, 3000, 3000, 3500, 4000)))
    k = r.random()
    if k < .45:
        B.sphere((X + r.uniform(-.4, .4), D * .5, z0 + H - .5), .16, mat(col, 1, 26), 16, 8)
    elif k < .8:
        x = X + r.choice((-1, 1)) * (W / 2 - .45)
        B.lathe([(.2, 0), (.13, .28)], mat(col, 1, 26), 16, (x, D * .7, z0 + 1.35))
        B.box((x, D * .7, z0 + .7), (.03, .03, 1.4), mat((.2, .15, .1)))
    else:
        B.box((X, D * .4, z0 + H - .02), (.6, 1.2, .04), mat(col, 1, 9), faces="z")
    for _ in range(r.choice((1, 2))):
        B.box((X + r.uniform(-W / 3, W / 3), D - .03, z0 + 1.6), (r.uniform(.4, .8), .04, r.uniform(.4, .7)), mat(tuple(.1 + .5 * r.random() for _ in range(3))), faces="y")
    B.box((X + r.uniform(-.8, .8), D - .4, z0 + .5), (r.uniform(.8, 1.6), .7, r.uniform(.6, 1.6)), mat(r.choice(((.2, .12, .07), (.3, .3, .32), (.35, .2, .14)))))
    B.finish(merge=0)
    shot(OUT / f"room_{i:02d}.npy", w, h, 10, 160, spp=128)


def hall():
    r = random.Random(3)
    reset()
    dark_world()
    B = Builder("h")
    P, H, D = 24.0, 6.0, 12.0
    B.box((0, D / 2, -.05), (3 * P, D, .1), mat((.35, .3, .24), .2), faces="Z")
    B.box((0, D / 2, H + .05), (3 * P, D, .1), mat((.8, .76, .68)), faces="z")
    B.box((0, D + .05, H / 2), (3 * P, .1, H), mat((.62, .55, .44)), faces="y")
    c = kelvin(3000)
    for k in (-1, 0, 1):
        for j in range(4):
            x = k * P - 9 + j * 6
            B.lathe([(.42, 0), (.42, .3), (.33, .4), (.29, 5.4), (.45, 5.8), (.45, 6)], mat((.72, .67, .57), .4), 16, (x, 3.5, 0))
            B.lathe([(.42, 0), (.42, .3), (.33, .4), (.29, 5.4), (.45, 5.8), (.45, 6)], mat((.72, .67, .57), .4), 16, (x, 9, 0))
            B.sphere((x + 3, 6, 4.2), .42, mat(c, 1, 18), 16, 8)
            B.box((x + 3, 6, 5.3), (.03, .03, 1.5), mat((.2, .15, .08)))
            for z in (0,):
                B.box((x + 3, D - .02, 1.5), (1.8, .05, 3.0), mat((.22, .13, .07), .4), faces="y")
            B.box((x, 3.05, 2.7), (.16, .1, .5), mat(c, 1, 22))
    B.finish(merge=0)
    shot(OUT / "hall.npy", P, H, 10, 2048 / P, spp=256)


only = flag("only")
for i in range(16):
    if not only or only == f"o{i}":
        office(i)
for i in range(32):
    if not only or only == f"r{i}":
        room(i)
if not only or only == "hall":
    hall()
