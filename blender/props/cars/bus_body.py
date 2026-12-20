"""Outlines and curves of the 12 m bus (see bodies.py for the keys): one box with round edges, doors at the kerb."""
import numpy as np
from outline import rnd

L, W, FLOOR = 12.2, 1.285, .37
box = lambda u0, v0, u1, v1, r=.02: rnd([(u0, v0, r), (u1, v0, r), (u1, v1, r), (u0, v1, r)])
Z0, Z1 = 1.30, 2.42  # side windows
LEFT = [(.80, 1.72)] + [(1.95 + i * 1.3575, 1.95 + i * 1.3575 + 1.318) for i in range(7)]
RIGHT = [(1.83, 3.03), (3.07, 4.28), (4.32, 5.48), (7.02, 8.47), (8.51, 9.96), (10.0, 11.45)]
DOORS = [(.60, 1.70), (5.56, 6.94)]


def regions():
    from bodies import arch
    A = {}
    for k, y in (("arch_f", 2.30), ("arch_r", 9.30)):
        A[k] = dict(view="side", hole=1, gap=0, poly=arch(y, .484, .565))
    back = dict(view="front", y=(11, 13))
    nose = dict(view="front", y=(-1, 1.6))
    A["louvre"] = dict(back, hole=1, gap=0, poly=box(-1.5, .80, .76, 1.62, .03))
    A["lamp_f"] = dict(nose, gap=.003, panel=1, fin="cover", solid=1, poly=box(.68, .70, 1.13, .925, .05))
    A["lamp_r"] = dict(back, gap=.003, panel=1, fin="cover_red", solid=1, poly=box(1.03, .84, 1.17, 1.64, .03))
    A["windscreen"] = dict(nose, panel=1, fin="frit", gap=.006, poly=rnd([(-1.5, 1.06, 0), (1.135, 1.06, .09), (1.155, 2.47, .09), (-1.5, 2.47, 0)]))
    A["destsign"] = dict(nose, panel=1, fin="gloss", gap=.005, poly=box(-1.5, 2.535, .98, 2.86, .04))
    A["destrear"] = dict(back, panel=1, fin="gloss", gap=.005, poly=box(-1.5, 2.42, .34, 2.70, .03))
    A["bumper_f"] = dict(view="side", panel=1, fin="trim", poly=rnd([(-1, -.2, 0), (.50, -.2, 0), (.50, .58, .03), (-1, .58, 0)]))
    A["bumper_r"] = dict(view="side", panel=1, fin="trim", poly=rnd([(11.70, -.2, 0), (13, -.2, 0), (13, .58, 0), (11.70, .58, .03)]))
    A["engine"] = dict(back, poly=box(-1.5, .655, .96, 1.86, .03))
    for i, (a, b) in enumerate(DOORS):
        A[f"door_{i}"] = dict(view="side", side="R", panel=1, fin="gloss", gap=.010, poly=box(a, .355, b, 2.50, .03))
    # panels under the windows and along the skirt
    for i, (a, b) in enumerate(((.52, 1.72), (2.88, 4.35), (4.37, 5.85), (5.87, 7.35), (7.37, 8.72), (9.88, 11.68))):
        A[f"skirt_{i}"] = dict(view="side", side="L", poly=box(a, .20, b, .60, .01))
    for i, (a, b) in enumerate(((2.88, 4.20), (4.22, 5.53), (6.97, 8.72), (9.88, 11.68))):
        A[f"flank_{i}"] = dict(view="side", side="R", poly=box(a, .20, b, .60, .01))
    A["seam_l"] = dict(view="side", side="L", fin="trim", only=("shell",), poly=box(.52, 1.176, 11.9, 1.186, .001))
    A["seam_r"] = dict(view="side", side="R", fin="trim", only=("shell",), poly=box(1.72, 1.176, 11.9, 1.186, .001))
    A["dlo_l"] = dict(view="side", side="L", fin="gloss", only=("shell",), poly=box(.42, Z0 - .05, 11.56, Z1 + .05, .10))
    A["dlo_r"] = dict(view="side", side="R", fin="gloss", only=("shell",), poly=box(.42, Z0 - .05, 11.56, Z1 + .05, .10))
    A["ws_glass"] = dict(nose, fin="glass", only=("windscreen",), poly=rnd([(-1.5, 1.115, 0), (1.085, 1.115, .06), (1.10, 2.42, .06), (-1.5, 2.42, 0)]))
    for sd, P in (("L", LEFT), ("R", RIGHT)):
        for i, (a, b) in enumerate(P):
            A[f"win_{sd}{i}"] = dict(view="side", side=sd, fin="glass", only=("shell",), poly=box(a, Z0, b, Z1 if (sd, i) != ("R", 0) else 2.17, .04))
    for i, (a, b) in enumerate(DOORS):
        m = (a + b) / 2
        for j, (c, d) in enumerate(((a + .055, m - .035), (m + .035, b - .055))):
            A[f"doorwin_{i}{j}"] = dict(view="side", side="R", fin="glass", only=(f"door_{i}",), poly=box(c, .50, d, 2.43, .04))
    return A


BUS = dict(
    l=L, w=W, h=3.05, axle_f=2.30, axle_r=9.30, wheel_r=.484, wheel_w=.270, rim_r=.288, arch_r=.565, flare=0,
    plan=[(-.1, 1.265), (.4, 1.283), (2, W), (10, W), (11.8, 1.283), (12.4, 1.275)],
    section=[(.15, -.03), (.30, -.010), (.60, 0), (1.2, 0), (2.4, -.018), (3.1, -.055)],
    bottom=[(-.2, .30), (.3, .275), (4, .27), (9.5, .27), (11.2, .33), (12.4, .37)],
    hood=[(-.3, 3.03), (4, 3.05), (9, 3.05), (12.5, 3.03)], hood_crown=.030, hood_edge=.0, shoulder_r=[(-1, .17), (13, .17)],
    front=[(.14, .22), (.05, .32), (.01, .45), (.0, .62), (.0, .95), (.02, 1.25), (.075, 1.85), (.145, 2.47), (.19, 2.86), (.24, 3.2)], front_plan=(.34, 2.7), corner_f=.13,
    rear=[(12.09, .28), (12.17, .42), (12.2, .62), (12.2, 1.2), (12.18, 2.2), (12.13, 3.2)], rear_plan=(.10, 4), corner_r=.10,
    belt=[(0, .44), (L, .44)], roof=[(.45, .3), (.7, 1.6), (1.4, 1.9), (L, 1.9)], header=2., glass_plan=(0, 0), roof_crown=.02, cant_r=.1, lean=0., lean2=0., cabin_plan=[(0, .9), (L, .9)],
    lines=[dict(path=[(0, 1.02), (L, 1.02)], amp=[(0, .003), (L, .003)], up=.05, down=.05)], join=.004, emboss=[], floor=FLOOR, tub=(.42, 11.6), caps=dict(shell=5000),
    lamps=dict(front_dir=(0, 1, 0), front_depth=.075, rear_dir=(0, -1, 0), reverse_z=.99, tail_ring=.012, bezel2="bucket", bowls=[(.775, .795, .056, .06, None), (.925, .795, .056, .06, None), (1.055, .795, .034, .035, "amber")], drl=[(.715, .882), (1.09, .882)]),
    grilles={"louvre": dict(depth=.06, back="mesh", size=.15, dir=(0, -1, 0), slats=[(z, .013) for z in np.arange(.85, 1.60, .062)], slat="black", slat_in=.012)},
    cabin=dict(front=(.72, 1.42, .66), wheel=(.72, .99, 1.13), tilt=58), handles=[], plates=[(None, .44, None, -1), (None, .715, None, 1)], pipe=None, aerial=None, wipers=[],
    lay=dict(belt=[(0, 1.2), (L, 1.2)], roof=[(L, 2.4), (0, 2.4)], front_edge=[(0, 0)]), regions=regions,
)
