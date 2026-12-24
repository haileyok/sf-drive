"""Single figures for the numbers of houses, ten of each make. pipeline/items_numbers.py puts the city's real numbers together from them.

A figure of metal or wood near by has its front edge broken (bevelled): a bare extruded letter read as a block of foam. Far away it is
the plain letter of itemkit. Wear stays low on all of them: a letter has points only on its outline, so wear spread over its whole face
in blotches; what wears is the paint on the edges, and grime gathers low on the face instead."""
import bmesh
import bpy
import numpy as np
from itemkit import SCRATCH, Mat, kind, lin, rrect
from itemparts import screw
from recipes_wall import raised, slab

STYLES = [  # metres from figure to figure; items_numbers.py has the same list
    .074, .075, .080, .098, .066, .084, .080, .080, .070, .084, .108, .056, .080, .072]


def _font(name):
    return next(d / f"{name}{e}.ttf" for d in (SCRATCH / "raw/items/fonts", SCRATCH / "raw/facades/fonts") for e in ("", "-Regular") if (d / f"{name}{e}.ttf").exists())


def _glyph(k, c, font, depth, bev, res):
    """points and faces of one figure one unit high, its back at z = 0 and its face at z = depth (in heights), the front edge cut off by bev;
    no back: it is against the wall or on pins close to it"""
    key = ("glyph", c, font, round(depth, 4), round(bev, 4), res)
    if key in k.cache:
        return k.cache[key]
    cu = bpy.data.curves.new("t", "FONT")
    cu.font = bpy.data.fonts.load(str(_font(font)), check_existing=True)
    cu.body, cu.resolution_u, cu.fill_mode = c, res, "BOTH"
    o = bpy.data.objects.new("t", cu)
    bpy.context.scene.collection.objects.link(o)

    def mesh():
        me = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        b = bmesh.new()
        b.from_mesh(me)
        bmesh.ops.triangulate(b, faces=b.faces)
        b.normal_update()
        V = np.array([v.co[:] for v in b.verts], float)
        F = [[v.index for v in f.verts] for f in b.faces if f.normal.z > -.3]
        b.free()
        o.to_mesh_clear()
        return V, F
    V, _ = mesh()
    h = float(np.ptp(V[:, 1]))      # the figure's own height in font units
    b = bev * h
    cu.extrude, cu.bevel_depth, cu.bevel_resolution, cu.offset = max(depth * h / 2 - b, 1e-5), b, 0, -b
    V, F = mesh()
    bpy.data.objects.remove(o)
    lo, hi = V.min(0), V.max(0)
    V = (V - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) / h
    used = np.unique(np.concatenate([np.asarray(f) for f in F]))
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    k.cache[key] = V[used], [[int(remap[i]) for i in f] for f in F]
    return k.cache[key]


def figure(k, c, font, size, depth, m, y=0.0, bev=.001, x=0.0, z=0.0, rot=0.0, tint=None):
    """a raised figure `size` high whose back stands `y` off the wall (negative: towards the street); near by its front edge is bevelled.
    tint(V) in the figure's own frame (x right, y up, z out of the wall, metres) gives each point its colour"""
    if k.lod or bev <= 0:
        raised(k, c, font, size, depth, m, x, z, y, rot)
        return
    for res in (4, 3, 2):      # the finest curves that stay within the kind's budget
        V, F = _glyph(k, c, font, depth / size, min(bev, depth * .45) / size, res)
        if len(F) <= 600:
            break
    n = len(k.parts)
    with k.at(x, y, z, rx=90):
        with k.at(rz=rot):
            k.add(V * size, F, m, sharp=35, solid=False, tint=tint)
    for p in k.parts[n:]:
        p["text"] = float(size)


def grimy(c, size, low=.72, top=1.0, axis=1):
    """a tint: grime gathers on the lower part and fades out upwards (rain runs down and splashes up); axis = which coordinate is up"""
    c = lin(c)
    return lambda V: c * np.clip(low + (top - low) * (V[:, axis:axis + 1] / size + .5), 0, 1.2)


@kind("digit", 10 * len(STYLES), {}, "house number", mount=(1.5, 1.8), budget=700, coarse=60)
def digit(k):
    """look = 10 x make + figure; the makes: 0 brass, 1 black iron on pins, 2 painted tiles, 3 steel on pins, 4 stickers in gold on black, 5 white wood, 6 bronze, 7 red wood, 8 enamel, 9 brass of 1925,
    10 large and plain, 11 white stickers, 12 green, 13 grey typewriter"""
    st, c = k.n // 10, str(k.n % 10)
    tilt = k.u(-1.6, 1.6) if st not in (2, 8) else k.u(-.6, .6)      # put up by hand, one figure at a time
    dz = k.u(-.0012, .0012)

    def pins(m, x, z, y=.012, r=.002):
        for s in (-1, 1):
            k.tube([(x * s, 0, z * s + dz), (x * s, -y, z * s + dz)], r, m, 5, detail=True)
    if st == 0:  # cast brass, darkened, the polish only left where hands and rain rub
        figure(k, c, "DMSerifDisplay", .10, .0065, Mat("steel", "#9a7a45", .38, wear=.08, dirt=.55, var=.09, dust=.6, scale=3), -.0018, .0008, 0, dz, tilt, grimy("#9a7a45", .10, .62))
    elif st == 1:  # powder-coated iron on pins, gone a little grey in the sun
        m = Mat("paint", "#1f1f20", .55, wear=.06, dirt=.45, var=.06, dust=.5, fade=.18)
        figure(k, c, "Oswald", .12, .007, m, -.013, .0009, 0, dz, tilt), pins(m, .010, .03)
    elif st == 2:  # a painted tile in a run of them, held by a strip of iron above and below
        t = Mat("ceramic", lin("#e6dcc4") * k.u(.93, 1.03), .1, wear=0, dirt=.35, var=.05, dust=.6)
        b = Mat("ceramic", "#22408a", .12, wear=0, dirt=.15, var=.08)
        f = Mat("paint", "#1d1c1a", .6, wear=.05, dirt=.5, var=.08, dust=.7)
        with k.at(0, 0, dz, ry=tilt):
            slab(k, .078, .106, .008, t, 0, 0, -.0012, .0022, div=(2, 1, 3), inset=.004, tint=grimy(t.tint, .106, .84, 1.02, 2))
            raised(k, c, "PlayfairDisplay", .062, .0006, b, 0, .002, -.0092)
            for zz in (-.043, .043):  # the painted border: a band and a fine line
                slab(k, .07, .003, .0005, b, 0, zz, -.0092, 0)
                slab(k, .07, .0008, .0004, b, 0, zz - np.sign(zz) * .0035, -.0092, 0)
        for zz in (-.06, .06):  # the strips run on from tile to tile
            slab(k, .0805, .012, .013, f, 0, zz, 0, .0012)
    elif st == 3:  # brushed steel on pins
        m = Mat("steel", "#b9bbba", .34, wear=.04, dirt=.35, var=.05, dust=.5)
        figure(k, c, "Anton", .15, .0035, m, -.016, .0006, 0, dz, tilt), pins(m, .012, .04, .017, .003)
    elif st == 4:  # stickers from the hardware shop: gold film on a black card, the card faded and one corner lifting
        bk = Mat("plastic", "#1b1b1d", .45, wear=0, dirt=.35, fade=.3, var=.06)
        g = Mat("film", "#c39a45", .28, metal=.7, wear=.05, dirt=.25, var=.06)
        lift = k.u(.0015, .005) if k.chance(.5) else 0
        with k.at(0, 0, dz, ry=tilt), k.warp(lambda P: P - np.outer(np.clip((P[:, 0] - .016) / .014, 0, 1) * np.clip((P[:, 2] - .03) / .016, 0, 1), (0, lift, 0))):
            with k.at(rx=90):
                k.prism(rrect(.06, .092, .004, 2), 0, .0012, bk, .0003, steps=2)
            raised(k, c, "ArchivoBlack", .064, .0006, g, 0, 0, -.0012)
    elif st == 5:  # sawn from a board, painted white over and over; grey where it is low
        figure(k, c, "AbrilFatface", .11, .009, Mat("wood_paint", "#e4dfd2", .55, wear=.06, dirt=.6, var=.05, dust=.7), -.0012, .0006, 0, dz, tilt, grimy("#e4dfd2", .11, .76))
    elif st == 6:  # oiled bronze, nearly brown
        figure(k, c, "BebasNeue", .13, .007, Mat("steel", "#5e4a34", .42, wear=.06, dirt=.4, var=.1, dust=.5, scale=3), -.004, .001, 0, dz, tilt)
        pins(Mat("steel", "#4a3a28", .5), .01, .035, .004, .0018)
    elif st == 7:  # sawn from a board, painted oxblood that the sun has faded
        figure(k, c, "AlfaSlabOne", .09, .010, Mat("wood_paint", "#7d2f25", .6, wear=.06, dirt=.5, var=.07, dust=.7, fade=.22), -.0025, .0016, 0, dz, tilt, grimy("#7d2f25", .09, .72))
        pins(Mat("steel", "#3a3530", .5), .009, .022, .0025, .0016)
    elif st == 8:  # enamel on steel, screwed on: chipped round the screws, rust run down from the upper one
        with k.at(0, 0, dz, ry=tilt):
            with k.at(rx=90):
                k.prism(rrect(.0695, .10, .007, 3), 0, .0035, Mat("ceramic", "#1d3f7a", .1, wear=0, dirt=.3, var=.06, dust=.5), .0012, steps=2)
                k.prism(rrect(.0615, .092, .005, 3), .0035, .0039, Mat("ceramic", "#e9e5d8", .14, wear=0, dirt=.2), 0, holes=[rrect(.058, .0885, .0035, 3)])
            raised(k, c, "Poppins-SemiBold", .058, .0006, Mat("ceramic", "#ece8dc", .15, wear=0, dirt=.2), 0, 0, -.0036)
            for zz in (-.0435, .0435):
                screw(k, (0, -.0036, zz), (0, -1, 0), .0028, Mat("rust", "#5e4636", .8, .4))
                k.decal("splat_4", (0, -.0036, zz), (0, -1, 0), w=.012, rot=k.u(0, 360), tint="#2a1f18", rough=.6, wear=0, dirt=.2, detail=True)      # the enamel chipped round the screw
            if k.chance(.6):
                k.decal("splat_1", (k.u(-.001, .001), -.0036, .0435 - .013), (0, -1, 0), w=.009, h=.022, tint="#7a4826", rough=.7, wear=0, dirt=.2, nu=2, detail=True)
    elif st == 9:  # Art Deco brass, gone dark brown
        figure(k, c, "Limelight", .115, .007, Mat("steel", "#866a3e", .42, wear=.06, dirt=.6, var=.1, dust=.6, scale=3), -.002, .0006, 0, dz, tilt, grimy("#866a3e", .115, .6))
    elif st == 10:  # large and plain on long pins: black aluminium, the shadow does the rest
        m = Mat("paint", "#1c1d1f", .5, wear=.03, dirt=.3, var=.04, dust=.5, fade=.12)
        figure(k, c, "Poppins-SemiBold", .15, .0045, m, -.019, .0007, 0, dz, tilt), pins(m, .018, .04, .019, .003)
    elif st == 11:  # white vinyl on glass or a door, a little yellowed
        raised(k, c, "BarlowCondensed-Bold", .085, .0008, Mat("plastic", "#e6e3d8", .4, wear=0, dirt=.35, fade=.2, var=.05), 0, dz, -.0006, tilt)
    elif st == 12:  # cast and painted green
        figure(k, c, "Righteous", .11, .007, Mat("paint", "#2f5a4f", .5, wear=.06, dirt=.45, var=.08, dust=.6, fade=.15), -.0025, .001, 0, dz, tilt, grimy("#2f5a4f", .11, .74))
    else:  # grey cast aluminium in typewriter letters
        figure(k, c, "CourierPrime-Bold", .115, .0055, Mat("steel", "#8e9192", .45, wear=.04, dirt=.45, var=.06, dust=.6, scale=2), -.0022, .0007, 0, dz, tilt, grimy("#8e9192", .115, .72))
