"""Drafting curves and outlines of each body. Y = distance behind the front bumper, Z = height, X = to the car's left (half widths); metres."""
import numpy as np
from outline import rnd, curve, join

HATCH = dict(  # small wedge-shaped hybrid hatchback
    l=4.50, w=.878, h=1.49, axle_f=.93, axle_r=3.63, wheel_r=.317, wheel_w=.200, rim_r=.212, arch_r=.352, arch_dr=0.0, flare=.010,
    plan=[(-.1, .80), (.35, .835), (.95, .866), (1.7, .872), (2.6, .872), (3.4, .872), (3.9, .862), (4.3, .835), (4.6, .80)],
    section=[(.10, -.16), (.17, -.085), (.24, -.036), (.36, -.026), (.50, -.008), (.64, .004), (.76, .003), (.88, -.010), (.98, -.030), (1.08, -.06), (1.3, -.2)],
    bottom=[(-.2, .22), (.3, .19), (.9, .19), (2.3, .175), (3.6, .20), (4.3, .26), (4.7, .32)],
    hood=[(-.1, .60), (.06, .72), (.20, .80), (.50, .905), (.85, .985), (1.12, 1.030), (1.5, 1.02), (2.5, .995), (3.4, 1.045), (3.9, 1.09), (4.7, 1.11)],
    hood_crown=.10, hood_edge=.12, shoulder_r=[(0, .17), (.9, .16), (1.3, .12), (1.8, .075), (3.2, .075), (3.9, .10), (4.6, .12)],
    front=[(.16, .10), (.13, .18), (.045, .25), (.012, .36), (.0, .47), (.004, .58), (.03, .67), (.09, .75), (.20, .84), (.4, .95)],
    front_plan=(.50, 3.3), corner_f=.16,
    rear=[(4.30, .15), (4.40, .24), (4.475, .36), (4.49, .50), (4.47, .62), (4.44, .74), (4.41, .86), (4.37, .98), (4.31, 1.08), (4.22, 1.2), (4.0, 1.4)],
    rear_plan=(.36, 3.0), corner_r=.14,
    belt=[(.9, .93), (1.4, .945), (2.2, .965), (3.0, .995), (3.7, 1.04), (4.4, 1.08)],
    roof=[(.70, .85), (1.02, 1.00), (1.42, 1.195), (1.86, 1.41), (2.06, 1.475), (2.45, 1.505), (2.95, 1.485), (3.35, 1.425), (3.75, 1.325), (4.12, 1.205), (4.42, 1.10), (4.6, 1.03)],
    header=1.95, glass_plan=(.30, .16), roof_crown=.10, cant_r=.11, lean=.36, lean2=.24,
    cabin_plan=[(.9, .765), (1.3, .805), (1.8, .826), (2.5, .828), (3.1, .815), (3.7, .775), (4.2, .72), (4.6, .67)],
    lines=[dict(path=[(.7, .70), (1.5, .755), (2.6, .815), (3.6, .885), (4.4, .945)], amp=[(.7, 0), (1.3, .003), (2.2, .008), (3.4, .010), (4.1, .008), (4.5, .004)], up=.05, down=.12),
           dict(path=[(1.1, .33), (2.0, .335), (3.4, .36)], amp=[(1.0, 0), (1.5, .008), (2.6, .009), (3.2, .008), (3.5, .002)], up=.10, down=.03)],
    join=.03,
)


def box(u0, v0, u1, v1, r=.02):
    return rnd([(u0, v0, r), (u1, v0, r), (u1, v1, r), (u0, v1, r)])


def arch(c, z, r):
    a = np.radians(np.linspace(-8, 188, 60))
    return join(np.stack([c + r * np.cos(a), z + r * np.sin(a)], 1), [(c - r * .99, -.2), (c + r * .99, -.2)])


HATCH["emboss"] = [
    dict(view="front", y=(3.5, 9), poly=box(-.29, .70, .29, .885, .03), amp=-.020, soft=.022),  # rear plate recess
    dict(view="side", poly=box(2.24, .835, 2.44, .925, .04), amp=-.016, soft=.035),  # handle cups
    dict(view="side", poly=box(3.20, .880, 3.40, .970, .04), amp=-.016, soft=.035),
    dict(view="front", y=(3.85, 9), fade=(3.9, 4.25), poly=box(-1.2, -.2, 1.2, .640, .01), amp=.022, soft=.03),  # rear bumper stands proud
    dict(view="front", y=(-1, .7), poly=box(-1.2, -.2, 1.2, .275, .01), amp=.012, soft=.03),  # chin
    dict(view=38, y=(-1, .8), poly=rnd([(.585, .285, .03), (.875, .285, .03), (.845, .49, .05), (.715, .515, .05)]), amp=-.022, soft=.034),  # lamp niche low in the corner
]
HATCH["lamps"] = dict(front_dir=(-.30, .95, 0), front_depth=.075, rear_dir=(-.35, -.93, 0), reverse_z=.80, tail_ring=.032,
                      bowls=[(.655, .697, .045, .06, .031), (.825, .765, .042, .055, None), (.985, .835, .027, .035, "amber")],
                      drl=[(.46, .667), (.70, .6165), (.99, .738), (1.14, .846)])
HATCH["grilles"] = {
    "grille": dict(depth=.05, back="mesh", size=.13, slats=[(.614, .0045)], slat="gloss"),
    "intake": dict(depth=.07, back="fins", size=.2, slats=[(.275, .007), (.32, .007), (.365, .007)]),
    "fog": dict(depth=.05, back="mesh", size=.13, dir=(-.3, .95, 0), lamp=(.755, .39, .036)),
}
HATCH["cabin"] = dict(front=(.36, 2.22, .33), rows=[(3.08, .33, .60, .50, (-.38, 0, .38))], dash=(.70, 1.72, .95), wheel=(.36, 1.93, .92), shelf=(3.36, 4.12, .99, .60, .56), mirror=(0, 1.80, 1.29))
HATCH["handles"] = [(2.235, 2.425, .878, .884), (3.20, 3.385, .925, .934)]
HATCH["mirror"] = dict(at=(.955, 1.60, 1.045), size=(.105, .062, .070), foot=(.80, 1.575, .985))
HATCH["wipers"] = [(.56, 1.10, .53, -.13, .055, .030), (-.05, 1.055, -.12, -.62, .035, .055)]
HATCH["aerial"] = (3.28, .055)
HATCH["plates"] = [(-.022, .50, 0, -1), (4.416, .795, 13, 1)]
HATCH["pipe"] = (-.46, 4.27, .272, .023)


def hatch():
    A = {}
    s = HATCH
    belt = curve([(1.33, .975), (1.9, .980), (2.6, .998), (3.2, 1.033), (3.62, 1.072), (3.93, 1.112)])
    roof = curve([(3.98, 1.130), (3.75, 1.215), (3.3, 1.325), (2.75, 1.392), (2.25, 1.385), (2.02, 1.335), (1.75, 1.205), (1.33, .985)])
    dlo = join(belt, roof)
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    D = Polygon(dlo)
    frame = D.buffer(.044).intersection(Polygon([(1.2, .96), (3.615, .96), (3.615, 1.6), (1.2, 1.6)]))
    bl = [(2.50, .30), (2.53, 1.0), (2.565, 1.7)]  # line between the doors
    front, back = Polygon([(0, .2), *bl, (0, 1.7)]), Polygon([(5, .2), *bl, (5, 1.7)])
    low_f = Polygon(join([(1.50, .36)], curve([(1.50, .42), (1.475, .66), (1.45, .84), (1.36, .945), (1.285, .985)]), [(1.40, 1.02), (2.8, 1.02), (2.8, .36)]))
    low_r = Polygon(join([(2.2, .36), (3.135, .36)], curve([(3.145, .37), (3.17, .52), (3.27, .68), (3.42, .79), (3.56, .88), (3.61, .99), (3.615, 1.10)]), [(2.2, 1.10)]))

    def tidy(p, r=.022):
        p = p.buffer(-r).buffer(2 * r).buffer(-r)
        return np.array(p.exterior.simplify(.0002).coords)[:-1]
    door_f = tidy(unary_union([frame, low_f]).intersection(front))
    door_r = tidy(unary_union([frame, low_r]).intersection(back))
    A["arch_f"] = dict(view="side", hole=1, gap=0, poly=arch(s["axle_f"], s["wheel_r"], s["arch_r"]))
    A["arch_r"] = dict(view="side", hole=1, gap=0, poly=arch(s["axle_r"], s["wheel_r"], s["arch_r"]))
    A["grille"] = dict(view="front", hole=1, gap=0, y=(-1, 1), poly=rnd([(-.4, .585, 0), (.36, .590, .012), (.41, .640, .012), (.30, .648, .1), (-.4, .640, 0)]))
    A["intake"] = dict(view="front", hole=1, gap=0, y=(-1, 1), poly=rnd([(-.5, .235, 0), (.44, .235, .03), (.52, .30, .03), (.45, .405, .03), (-.5, .405, 0)]))
    A["fog"] = dict(view=38, hole=1, gap=0, y=(-1, 1), poly=rnd([(.625, .318, .025), (.835, .318, .025), (.815, .455, .035), (.735, .475, .03)]))
    A["lamp_f"] = dict(view=35, y=(-1, 1.6), gap=.003, panel=1, fin="cover", solid=1, poly=rnd([(.40, .665, .02), (.70, .60, .06), (1.00, .725, .10), (1.23, .925, .015), (.98, .885, .15), (.62, .765, .15)]))
    A["lamp_r"] = dict(view=145, y=(3, 9), gap=.003, panel=1, fin="cover_red", solid=1, poly=rnd([(1.60, 1.045, .02), (1.70, .82, .06), (1.80, .665, .02), (2.02, .665, .03), (2.03, .90, .1), (2.06, 1.045, .02), (1.85, 1.075, .1)]))
    A["hood"] = dict(view="top", y=(-1, 1.3), z=(.6, 1.2), poly=rnd([(-.8, .10, 0), (.30, .13, .1), (.55, .22, .1), (.66, .45, .1), (.735, .80, .3), (.765, 1.17, .02), (.60, 1.10, .1), (0, 1.03, 0), (-.8, 1.03, 0)]))
    A["windscreen"] = dict(view="top", panel=1, fin="frit", solid=1, gap=.005, z=(.9, 2), poly=rnd([(-.8, 1.085, 0), (0, 1.085, 0), (.45, 1.135, .2), (.715, 1.25, .03), (.62, 1.68, .3), (.555, 1.965, .05), (0, 1.925, .3), (-.8, 1.925, 0)]))
    A["cowl"] = dict(view="top", panel=1, fin="trim", z=(.8, 1.2), poly=rnd([(-.8, .98, 0), (.745, .98, 0), (.775, 1.17, .02), (.755, 1.27, .02), (.70, 1.30, .01), (-.8, 1.30, 0)]))
    A["tailgate"] = dict(view="top", y=(3.2, 9), z=(1.12, 2), poly=rnd([(-.8, 3.42, 0), (0, 3.42, 0), (.535, 3.45, .05), (.575, 3.9, .3), (.598, 4.2, .2), (.605, 4.8, 0), (-.8, 4.8, 0)]),
                         also=[dict(view="front", y=(3.8, 9), z=(.5, 1.14), poly=rnd([(-.8, .655, 0), (.555, .655, .03), (.585, .82, .1), (.600, 1.10, .2), (.600, 1.3, 0), (-.8, 1.3, 0)]))])
    A["door_f"] = dict(view="side", poly=door_f)
    A["door_r"] = dict(view="side", poly=door_r)
    A["bumper_f"] = dict(view="side", poly=rnd([(-.4, -.2, 0), (.62, -.2, 0), (.62, .575, .01), (.45, .66, .05), (.2, .80, 0), (-.4, .95, 0)]))
    A["bumper_r"] = dict(view="side", poly=rnd([(3.94, -.2, 0), (4.9, -.2, 0), (4.9, .652, 0), (4.35, .652, .1), (3.945, .60, .01)]))
    A["fender"] = dict(view="side", y=(0, 1.8), poly=rnd([(.3, -.2, 0), (1.505, -.2, 0), (1.505, .5, 0), (1.48, .92, 0), (1.27, .995, 0), (1.10, 1.02, 0), (.3, 1.02, 0)]))
    A["sill"] = dict(view="side", poly=rnd([(1.2, -.2, 0), (3.32, -.2, 0), (3.32, .352, .01), (1.2, .352, 0)]))
    A["flap"] = dict(view="side", side="L", gap=.003, poly=box(3.80, .86, 3.97, 1.01, .035))
    # finishes
    F, R = Polygon(door_f), Polygon(door_r)

    def ring(p):
        p = max(p.geoms, key=lambda g: g.area) if hasattr(p, "geoms") else p
        return np.array(p.buffer(-.012).buffer(.012).exterior.coords)[:-1]
    A["dlo"] = dict(view="side", fin="gloss", only=("door_f", "door_r", "shell"), poly=dlo)
    A["glass_f"] = dict(view="side", fin="glass", only=("door_f",), poly=ring(D.buffer(-.017).intersection(F.buffer(-.028)).difference(Polygon([(1.2, .9), (1.63, .9), (1.63, 1.4), (1.2, 1.4)]))))
    A["glass_v"] = dict(view="side", fin="glass", only=("door_f",), poly=ring(D.buffer(-.017).intersection(F.buffer(-.028)).intersection(Polygon([(1.45, .9), (1.605, .9), (1.605, 1.4), (1.45, 1.4)]))))
    A["glass_r"] = dict(view="side", fin="glass", only=("door_r",), poly=ring(D.buffer(-.017).intersection(R.buffer(-.032))))
    A["glass_q"] = dict(view="side", fin="glass", only=("shell",), poly=ring(D.buffer(-.017).difference(R.buffer(.022)).intersection(Polygon([(3.5, .9), (4.2, .9), (4.2, 1.5), (3.5, 1.5)]))))
    A["ws_glass"] = dict(view="top", fin="glass", only=("windscreen",), poly=ring(Polygon(A["windscreen"]["poly"]).buffer(-.045)))
    A["backlight_f"] = dict(view="top", y=(3.2, 9), fin="gloss", only=("tailgate",), poly=rnd([(-.8, 3.50, 0), (.505, 3.52, .04), (.565, 4.10, .05), (-.8, 4.14, 0)]))
    A["backlight"] = dict(view="top", y=(3.2, 9), fin="glass", only=("tailgate",), poly=rnd([(-.8, 3.54, 0), (.465, 3.56, .05), (.515, 4.06, .06), (-.8, 4.10, 0)]))
    A["black_r"] = dict(view="front", y=(3.8, 9), fin="trim", only=("bumper_r",), poly=rnd([(-.9, -.2, 0), (.70, -.2, 0), (.66, .40, .05), (.56, .455, .05), (-.9, .455, 0)]))
    A["lip"] = dict(view="side", fin="trim", only=("sill", "fender", "shell", "bumper_f", "bumper_r"), poly=rnd([(-1, -.2, 0), (6, -.2, 0), (6, .245, 0), (-1, .215, 0)]))
    return A


BODIES = {"hatch": HATCH}
REGIONS = {"hatch": hatch}


def regions(name):
    return REGIONS[name]()
