"""Drafting curves and outlines of each body. Y = distance behind the front bumper, Z = height, X = to the car's left (half widths); metres."""
import numpy as np
from outline import rnd, curve, join

HATCH = dict(  # small wedge-shaped hybrid hatchback
    l=4.50, w=.878, h=1.49, axle_f=.93, axle_r=3.63, wheel_r=.317, wheel_w=.200, rim_r=.212, arch_r=.352, arch_dr=0.0, flare=.010,
    plan=[(-.1, .80), (.35, .835), (.95, .866), (1.7, .872), (2.6, .872), (3.4, .872), (3.9, .862), (4.3, .835), (4.6, .80)],
    section=[(.10, -.16), (.17, -.085), (.24, -.036), (.36, -.026), (.50, -.008), (.64, .004), (.76, .003), (.88, -.010), (.98, -.030), (1.08, -.06), (1.3, -.2)],
    bottom=[(-.2, .22), (.3, .19), (.9, .19), (2.3, .175), (3.6, .20), (4.3, .26), (4.7, .32)],
    hood=[(-.1, .60), (.06, .72), (.20, .80), (.50, .905), (.85, .985), (1.12, 1.030), (1.5, 1.02), (2.5, .995), (3.4, 1.045), (3.9, 1.09), (4.7, 1.11)],
    hood_crown=.075, hood_edge=.065, shoulder_r=[(0, .17), (.9, .16), (1.3, .12), (1.8, .075), (3.2, .075), (3.9, .10), (4.6, .12)],
    front=[(.16, .10), (.13, .18), (.045, .25), (.012, .36), (.0, .47), (.004, .58), (.03, .67), (.09, .75), (.20, .84), (.4, .95)],
    front_plan=(.50, 3.3), corner_f=.14,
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
HATCH["lamps"] = dict(front_dir=(-.30, .95, 0), front_depth=.075, rear_dir=(-.35, -.93, 0), reverse_z=.855, tail_ring=.022,
                      bowls=[(.655, .700, .038, .06, .027), (.810, .748, .036, .055, None), (.965, .812, .024, .035, "amber")],
                      drl=[(.475, .686), (.70, .651), (.965, .748), (1.115, .858)])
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


HATCH["lay"] = dict(
    belt=[(1.33, .975), (1.9, .980), (2.6, .998), (3.2, 1.033), (3.62, 1.072), (3.93, 1.112)],
    roof=[(3.98, 1.130), (3.75, 1.215), (3.3, 1.325), (2.75, 1.392), (2.25, 1.385), (2.02, 1.335), (1.75, 1.205), (1.33, .985)],
    frame=.044, sill=.36, split=[(2.50, .30), (2.53, 1.0), (2.565, 1.7)], frame_end=3.615, quarter=(3.5, 4.2), vent=1.605,
    front_edge=[(1.50, .42), (1.475, .66), (1.45, .84), (1.36, .945), (1.285, .985)],
    rear_edge=[(3.145, .37), (3.17, .52), (3.27, .68), (3.42, .79), (3.56, .88), (3.61, .99), (3.615, 1.10)],
    holes={"grille": ("front", [(-.4, .585, 0), (.36, .590, .012), (.41, .640, .012), (.30, .648, .1), (-.4, .640, 0)]),
           "intake": ("front", [(-.5, .235, 0), (.44, .235, .03), (.52, .30, .03), (.45, .405, .03), (-.5, .405, 0)]),
           "fog": (38, [(.625, .318, .025), (.835, .318, .025), (.815, .455, .035), (.735, .475, .03)])},
    lamp_f=(35, [(.44, .672, .02), (.70, .632, .06), (.98, .735, .10), (1.19, .895, .015), (.98, .862, .15), (.66, .760, .15)]),
    lamp_r=(145, [(1.62, 1.040, .02), (1.71, .895, .08), (1.84, .805, .03), (2.03, .800, .03), (2.035, .93, .1), (2.05, 1.035, .02), (1.85, 1.065, .1)]),
    hood=[(-.8, .10, 0), (.30, .13, .1), (.55, .22, .1), (.66, .45, .1), (.735, .80, .3), (.765, 1.17, .02), (.60, 1.10, .1), (0, 1.03, 0), (-.8, 1.03, 0)],
    windscreen=[(-.8, 1.085, 0), (0, 1.085, 0), (.45, 1.135, .2), (.715, 1.25, .03), (.62, 1.68, .3), (.555, 1.965, .05), (0, 1.925, .3), (-.8, 1.925, 0)],
    cowl=[(-.8, .98, 0), (.745, .98, 0), (.775, 1.17, .02), (.755, 1.27, .02), (.70, 1.30, .01), (-.8, 1.30, 0)],
    lid_top=[(-.8, 3.42, 0), (0, 3.42, 0), (.535, 3.45, .05), (.575, 3.9, .3), (.598, 4.2, .2), (.605, 4.8, 0), (-.8, 4.8, 0)], lid_z=(1.12, 2),
    lid_back=[(-.8, .655, 0), (.555, .655, .03), (.585, .82, .1), (.600, 1.10, .2), (.600, 1.3, 0), (-.8, 1.3, 0)],
    back_glass=("top", [(-.8, 3.50, 0), (.505, 3.52, .04), (.565, 4.10, .05), (-.8, 4.14, 0)], [(-.8, 3.54, 0), (.465, 3.56, .05), (.515, 4.06, .06), (-.8, 4.10, 0)], True),
    bumper_f=[(-.4, -.2, 0), (.62, -.2, 0), (.62, .575, .01), (.45, .66, .05), (.2, .80, 0), (-.4, .95, 0)],
    bumper_r=[(3.94, -.2, 0), (4.9, -.2, 0), (4.9, .652, 0), (4.35, .652, .1), (3.945, .60, .01)],
    fender=[(.3, -.2, 0), (1.505, -.2, 0), (1.505, .5, 0), (1.48, .92, 0), (1.27, .995, 0), (1.10, 1.02, 0), (.3, 1.02, 0)],
    flap=(3.80, .86, 3.97, 1.01), valance=[(-.9, -.2, 0), (.70, -.2, 0), (.66, .40, .05), (.56, .455, .05), (-.9, .455, 0)], lip=(.215, .245),
)


def layout(s):
    """outlines of all panels, trims and panes of an ordinary car from the numbers in s["lay"]"""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    A, y = {}, dict(s["lay"])
    g = y.get
    dlo = join(curve(y["belt"]), curve(y["roof"]))
    D = Polygon(dlo).buffer(0)
    z0, zs, ye = min(p[1] for p in y["belt"]) - .015, y["sill"], y["frame_end"]
    frame = D.buffer(y["frame"]).intersection(Polygon([(.5, z0), (ye, z0), (ye, 2.6), (.5, 2.6)]))
    bl = y["split"]
    front, back = Polygon([(0, .1), *bl, (0, bl[-1][1])]), Polygon([(7, .1), *bl, (7, bl[-1][1])])
    fe, re = y["front_edge"], y["rear_edge"]
    zt = fe[-1][1] + .035
    low_f = Polygon(join([(fe[0][0], zs)], curve(fe), [(fe[-1][0] + .115, zt), (bl[1][0] + .3, zt), (bl[1][0] + .3, zs)]))
    low_r = Polygon(join([(bl[0][0] - .3, zs), (re[0][0] - .01, zs)], curve(re), [(bl[0][0] - .3, re[-1][1])]))

    def big(p):
        return max(p.geoms, key=lambda q: q.area) if hasattr(p, "geoms") else p

    def tidy(p, r=.022):
        return np.array(big(p.buffer(-r).buffer(2 * r).buffer(-r)).exterior.simplify(.0002).coords)[:-1]

    def ring(p, r=.012):
        return np.array(big(big(p).buffer(-r).buffer(r)).exterior.coords)[:-1]
    door_f, door_r = tidy(unary_union([frame, low_f]).intersection(front)), tidy(unary_union([frame, low_r]).intersection(back))
    A["arch_f"] = dict(view="side", hole=1, gap=0, poly=arch(s["axle_f"], s["wheel_r"], s["arch_r"]))
    A["arch_r"] = dict(view="side", hole=1, gap=0, poly=arch(s["axle_r"], s["wheel_r"], s["arch_r"]))
    for k, (view, p) in y["holes"].items():
        A[k] = dict(view=view, hole=1, gap=0, y=(-1, 1), poly=rnd(p))
    A["lamp_f"] = dict(view=y["lamp_f"][0], y=(-1, 1.6), gap=.003, panel=1, fin="cover", solid=1, poly=rnd(y["lamp_f"][1]))
    A["lamp_r"] = dict(view=y["lamp_r"][0], y=(3, 9), gap=.003, panel=1, fin="cover_red", solid=1, poly=rnd(y["lamp_r"][1]))
    A["hood"] = dict(view="top", y=(-1, 1.5), z=(.5, g("hood_z", 1.35)), poly=rnd(y["hood"]))
    A["windscreen"] = dict(view="top", panel=1, fin="frit", gap=.006, edge=.006, y=(.5, 2.8), z=(.85, 3), poly=rnd(y["windscreen"]))
    A["cowl"] = dict(view="top", panel=1, fin="trim", y=(.5, 1.8), z=(.75, g("cowl_z", 1.4)), poly=rnd(y["cowl"]))
    view, out, inn, inside = y["back_glass"] or (None, None, None, None)
    if view and not inside:  # the back window is a panel of its own and the lid lies behind it
        A["backwin"] = dict(view=view, panel=1, fin="frit", gap=.006, edge=.006, y=(2.8, 9), z=(.9, 3), poly=rnd(out))
        A["bw_glass"] = dict(view=view, y=(2.8, 9), fin="glass", only=("backwin",), poly=rnd(inn))
    if "lid_top" in y:
        A["tailgate"] = dict(view="top", y=(3.0, 9), z=y["lid_z"], poly=rnd(y["lid_top"]), also=[dict(view="front", y=(3.6, 9), z=(.4, y["lid_z"][0] + .02), poly=rnd(y["lid_back"]))])
    elif "lid_back" in y:  # an upright tail is one door
        A["tailgate"] = dict(view="front", y=(g("lid_y", 3.6), 9), z=(.4, 4), poly=rnd(y["lid_back"]))
    A["door_f"] = dict(view="side", poly=door_f)
    A["door_r"] = dict(view="side", poly=door_r)
    if g("doors") == 2:  # the pane behind the door is fixed
        del A["door_r"]
        door_r = np.zeros((0, 2))
    if "door_r" in y:  # sliding door of a van, at the kerb only
        door_r = rnd(y["door_r"])
        A["door_r"] = dict(view="side", side=g("door_r_side", "L"), poly=door_r)
    lo = min(p[0] for p in y["fender"])
    y["fender"] = [(-.1 if p[0] == lo else p[0], *p[1:]) for p in y["fender"]]  # what hood and bumper leave free round the lamp is fender
    for k in ("bumper_f", "bumper_r", "fender"):
        A[k] = dict(view="side", poly=rnd(y[k]), **({"y": (0, 2)} if k == "fender" else {"fin": y["bumper_fin"], "panel": 1} if "bumper_fin" in y else {}))
    a, b = s["axle_f"] + s["arch_r"] - .08, s["axle_r"] - s["arch_r"] + .04
    A["sill"] = dict(view="side", poly=rnd([(a, -.2, 0), (b, -.2, 0), (b, zs - .008, .01), (a, zs - .008, 0)]))
    if "flap" in y:
        A["flap"] = dict(view="side", side=g("flap_side", "L"), gap=.003, poly=box(*y["flap"], .035))
    # finishes
    F, R = Polygon(door_f).buffer(0), Polygon(door_r).buffer(0)
    A["dlo"] = dict(view="side", fin="gloss", only=("door_f", "door_r", "shell"), poly=dlo)
    inn_ = D.buffer(-.017)
    f = inn_.intersection(F.buffer(-.028))
    if g("vent"):
        v = y["vent"]
        A["glass_v"] = dict(view="side", fin="glass", only=("door_f",), poly=ring(f.intersection(Polygon([(0, .5), (v, .5), (v, 3), (0, 3)]))))
        f = f.intersection(Polygon([(v + .025, .5), (9, .5), (9, 3), (v + .025, 3)]))
    A["glass_f"] = dict(view="side", fin="glass", only=("door_f",), poly=ring(f))
    r = inn_.intersection(R.buffer(-.032))
    if g("rear_vent"):  # small fixed pane behind the sliding one
        v = y["rear_vent"]
        A["glass_w"] = dict(view="side", fin="glass", only=("door_r",), poly=ring(r.intersection(Polygon([(v, .5), (9, .5), (9, 3), (v, 3)]))))
        r = r.intersection(Polygon([(0, .5), (v - .025, .5), (v - .025, 3), (0, 3)]))
    if r.area > .02:
        A["glass_r"] = dict(view="side", fin="glass", only=("door_r",), poly=ring(r))
    if g("quarter"):
        q0, q1 = y["quarter"]
        A["glass_q"] = dict(view="side", fin="glass", only=("shell",), poly=ring(inn_.difference((F if R.is_empty else R).buffer(.022)).intersection(Polygon([(q0, .5), (q1, .5), (q1, 3), (q0, 3)]))))
    A["ws_glass"] = dict(view="top", fin="glass", only=("windscreen",), poly=ring(Polygon(A["windscreen"]["poly"]).buffer(-.045)))
    if inside:
        A["backlight_f"] = dict(view=view, y=(3.0, 9), fin="gloss", only=("tailgate",), poly=rnd(out))
        A["backlight"] = dict(view=view, y=(3.0, 9), fin="glass", only=("tailgate",), poly=rnd(inn))
    if "valance" in y:
        A["black_r"] = dict(view="front", y=(3.6, 9), fin="trim", only=("bumper_r",), poly=rnd(y["valance"]))
    z0, z1 = y["lip"]
    A["lip"] = dict(view="side", fin="trim", only=("sill", "fender", "shell", "bumper_f", "bumper_r"), poly=rnd([(-1, -.2, 0), (7, -.2, 0), (7, z1, 0), (-1, z0, 0)]))
    if "clad" in y:  # unpainted plastic round the wheel openings
        for k, ax in (("clad_f", s["axle_f"]), ("clad_r", s["axle_r"])):
            A[k] = dict(view="side", fin="trim", only=("sill", "fender", "shell", "bumper_f", "bumper_r", "door_r", "door_f"), poly=arch(ax, s["wheel_r"], s["arch_r"] + y["clad"]))
    for k, v in y.get("extra", {}).items():
        A[k] = v
    return A


SEDAN = dict(  # mid-size family sedan
    l=4.85, w=.915, h=1.46, axle_f=.97, axle_r=3.75, wheel_r=.332, wheel_w=.215, rim_r=.222, arch_r=.366, flare=.012,
    plan=[(-.1, .82), (.35, .865), (.95, .902), (1.7, .909), (2.6, .909), (3.5, .909), (4.0, .900), (4.5, .872), (4.95, .83)],
    section=[(.10, -.17), (.17, -.09), (.24, -.040), (.36, -.028), (.50, -.008), (.64, .004), (.76, .003), (.88, -.012), (.98, -.034), (1.08, -.065), (1.3, -.2)],
    bottom=[(-.2, .22), (.3, .185), (.9, .18), (2.4, .165), (3.8, .19), (4.5, .26), (5.0, .33)],
    hood=[(-.1, .62), (.05, .715), (.18, .775), (.50, .855), (.90, .925), (1.22, .975), (1.6, .975), (2.6, .965), (3.6, 1.015), (4.05, 1.065), (4.5, 1.092), (4.75, 1.092), (5.1, 1.06)],
    hood_crown=.07, hood_edge=.075, hood_fold=dict(x0=.40, x1=.60, y0=.30, y1=1.25, amp=.005, soft=.10),
    shoulder_r=[(0, .15), (.9, .13), (1.3, .10), (1.9, .07), (3.4, .07), (4.0, .09), (4.9, .10)],
    front=[(.16, .11), (.13, .18), (.045, .25), (.012, .36), (.0, .47), (.002, .56), (.022, .64), (.07, .71), (.17, .78), (.36, .87)],
    front_plan=(.47, 3.4), corner_f=.14,
    rear=[(4.64, .15), (4.75, .24), (4.825, .36), (4.845, .50), (4.83, .64), (4.81, .80), (4.795, .92), (4.785, 1.02), (4.74, 1.10), (4.60, 1.18), (4.3, 1.3)],
    rear_plan=(.36, 3.2), corner_r=.12,
    belt=[(.9, .885), (1.5, .915), (2.4, .945), (3.2, .975), (3.8, 1.005), (4.5, 1.04)],
    roof=[(.80, .78), (1.14, .945), (1.55, 1.155), (1.95, 1.355), (2.17, 1.432), (2.58, 1.468), (3.0, 1.458), (3.36, 1.405), (3.72, 1.285), (4.08, 1.130), (4.35, 1.02), (4.7, .87)],
    header=2.0, glass_plan=(.26, .22), roof_crown=.09, cant_r=.11, lean=.35, lean2=.24,
    cabin_plan=[(.9, .80), (1.3, .84), (1.8, .862), (2.6, .864), (3.2, .850), (3.7, .812), (4.1, .755), (4.6, .68)],
    lines=[dict(path=[(.6, .70), (1.4, .765), (2.6, .815), (3.8, .865), (4.8, .905)], amp=[(.5, 0), (1.2, .005), (2.2, .010), (3.6, .012), (4.4, .010), (4.8, .004)], up=.045, down=.13),
           dict(path=[(1.1, .335), (2.0, .325), (3.6, .345)], amp=[(1.0, 0), (1.5, .007), (2.6, .009), (3.2, .008), (3.6, .002)], up=.12, down=.03)],
    join=.03,
)
SEDAN["emboss"] = [
    dict(view="front", y=(3.9, 9), poly=box(-.27, .665, .27, .845, .03), amp=-.018, soft=.022),
    dict(view="side", poly=box(2.36, .835, 2.56, .920, .04), amp=-.016, soft=.035),
    dict(view="side", poly=box(3.36, .868, 3.56, .953, .04), amp=-.016, soft=.035),
    dict(view="front", y=(4.0, 9), fade=(4.12, 4.55), poly=box(-1.2, -.2, 1.2, .600, .01), amp=.024, soft=.03),
    dict(view="front", y=(-1, .7), poly=box(-1.2, -.2, 1.2, .262, .01), amp=.012, soft=.03),
    dict(view="front", y=(-1, .7), poly=rnd([(-.8, .57, 0), (.35, .57, .04), (.43, .70, .04), (-.8, .70, 0)]), amp=.012, soft=.03),  # grille frame
]
SEDAN["lamps"] = dict(front_dir=(-.30, .95, 0), front_depth=.075, rear_dir=(-.35, -.93, 0), reverse_z=.835, tail_ring=.020,
                      bowls=[(.64, .660, .047, .06, .032), (.79, .688, .040, .055, None), (.925, .728, .026, .035, "amber")], drl=[(.50, .609), (.70, .600), (.90, .648), (1.02, .708)])
SEDAN["grilles"] = {
    "grille": dict(depth=.05, back="mesh", size=.13, slats=[(.598, .004), (.628, .004), (.658, .004)], slat="chrome", slat_in=.010),
    "intake": dict(depth=.07, back="fins", size=.2, slats=[(.285, .007), (.33, .007)]),
    "fog": dict(depth=.045, back="mesh", size=.13, dir=(-.3, .95, 0), lamp=(.785, .345, .034)),
}
SEDAN["cabin"] = dict(front=(.37, 2.33, .31), rows=[(3.22, .32, .64, .54, (-.40, 0, .40))], dash=(.73, 1.80, .93), wheel=(.37, 2.03, .90), shelf=(3.56, 4.02, .97, .66, .60), mirror=(0, 1.90, 1.26))
SEDAN["handles"] = [(2.36, 2.555, .873, .878), (3.36, 3.555, .906, .912)]
SEDAN["mirror"] = dict(at=(.985, 1.68, 1.015), size=(.108, .064, .072), foot=(.835, 1.655, .955))
SEDAN["wipers"] = [(.58, 1.16, .55, -.13, .055, .030), (-.05, 1.115, -.12, -.64, .035, .055)]
SEDAN["aerial"] = (3.30, .055)
SEDAN["plates"] = [(-.022, .455, 0, -1), (4.812, .755, 3, 1)]
SEDAN["pipe"] = (-.50, 4.62, .262, .026)
SEDAN["lay"] = dict(
    belt=[(1.36, .940), (1.9, .952), (2.7, .972), (3.3, .998), (3.72, 1.022), (3.90, 1.040)],
    roof=[(3.93, 1.055), (3.80, 1.115), (3.55, 1.225), (3.25, 1.312), (2.80, 1.368), (2.36, 1.362), (2.10, 1.312), (1.80, 1.180), (1.36, .952)],
    frame=.044, sill=.345, split=[(2.63, .28), (2.655, 1.0), (2.69, 1.7)], frame_end=3.93, quarter=None, vent=1.66, rear_vent=3.52,
    front_edge=[(1.555, .42), (1.53, .66), (1.50, .82), (1.42, .910), (1.32, .950)],
    rear_edge=[(3.255, .37), (3.28, .52), (3.38, .69), (3.54, .81), (3.72, .90), (3.86, .985), (3.90, 1.06)],
    holes={"grille": ("front", [(-.4, .578, 0), (.33, .578, .02), (.40, .682, .03), (-.4, .690, 0)]),
           "intake": ("front", [(-.5, .232, 0), (.50, .232, .03), (.55, .30, .03), (.44, .375, .04), (-.5, .375, 0)]),
           "fog": (38, [(.675, .292, .02), (.875, .292, .02), (.855, .400, .035), (.735, .405, .03)])},
    lamp_f=(35, [(.455, .600, .02), (.70, .586, .06), (.92, .632, .10), (1.13, .765, .02), (1.02, .785, .06), (.76, .745, .12), (.485, .712, .03)]),
    lamp_r=(145, [(1.60, .992, .02), (1.72, .872, .12), (1.92, .805, .10), (2.215, .792, .02), (2.215, .900, .03), (2.03, .962, .15), (1.80, 1.004, .12)]),
    hood=[(-.8, .10, 0), (.32, .12, .1), (.60, .24, .1), (.72, .50, .1), (.775, .85, .3), (.80, 1.24, .02), (.62, 1.165, .1), (0, 1.095, 0), (-.8, 1.095, 0)],
    windscreen=[(-.8, 1.155, 0), (0, 1.155, 0), (.48, 1.205, .2), (.755, 1.32, .03), (.655, 1.75, .3), (.585, 2.055, .05), (0, 2.015, .3), (-.8, 2.015, 0)],
    cowl=[(-.8, 1.04, 0), (.78, 1.04, 0), (.81, 1.24, .02), (.79, 1.34, .02), (.74, 1.37, .01), (-.8, 1.37, 0)],
    back_glass=("top", [(-.8, 3.345, 0), (0, 3.345, .3), (.565, 3.385, .05), (.640, 4.02, .05), (0, 4.09, .3), (-.8, 4.09, 0)], [(-.8, 3.395, 0), (0, 3.395, .3), (.515, 3.430, .05), (.585, 3.965, .05), (0, 4.030, .3), (-.8, 4.030, 0)], False),
    lid_top=[(-.8, 4.105, 0), (0, 4.105, .3), (.655, 4.04, .02), (.700, 4.35, .3), (.695, 5.2, 0), (-.8, 5.2, 0)], lid_z=(1.02, 1.5),
    lid_back=[(-.8, .625, 0), (.50, .625, .03), (.535, .80, .1), (.60, .92, .1), (.690, .99, .05), (.695, 1.3, 0), (-.8, 1.3, 0)],
    bumper_f=[(-.4, -.2, 0), (.64, -.2, 0), (.64, .570, .01), (.47, .64, .05), (.2, .78, 0), (-.4, .95, 0)],
    bumper_r=[(4.075, -.2, 0), (5.4, -.2, 0), (5.4, .612, 0), (4.6, .612, .1), (4.08, .57, .01)],
    fender=[(.3, -.2, 0), (1.56, -.2, 0), (1.56, .5, 0), (1.53, .90, 0), (1.32, .960, 0), (1.17, .985, 0), (.3, .985, 0)],
    flap=(3.90, .83, 4.07, .98), flap_side="R", valance=[(-.9, -.2, 0), (.70, -.2, 0), (.64, .335, .05), (-.9, .335, 0)], lip=(.205, .235),
)


BODIES = {"hatch": HATCH, "sedan": SEDAN}


def outlines(s):
    if "regions" in s:  # drawn by hand
        return s["regions"]()
    A = layout(s)
    return {**{k: A[k] for k in s["lay"].get("first", ())}, **A}  # what is cut first wins


def regions(name):
    return outlines(BODIES[name])


import fleet  # noqa: E402  the other bodies, drawn from these
BODIES.update(fleet.make(HATCH, SEDAN))
import bus_body  # noqa: E402
BODIES["bus"] = bus_body.BUS
import step_body  # noqa: E402
BODIES["step"] = step_body.STEP
import sport_body  # noqa: E402
BODIES["sport"] = sport_body.SPORT
