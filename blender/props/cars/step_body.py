"""Outlines and curves of the walk-in delivery van (see bodies.py for the keys): a riveted aluminium box behind a stub nose, sliding cab doors on both sides, a roll-up door at the back."""
import numpy as np
from outline import rnd
from bus_body import box

L, W, FLOOR = 6.95, 1.13, .74
AXLES, WHEEL, ARCH = (.98, 4.95), .385, .455
DOOR, SILL, HEAD = (1.52, 2.32), .43, 2.40   # the sliding door of the cab
BOX = 2.42                                    # the box begins here
ROLL = (.79, .80, 2.52)                       # roll-up door: half width, foot, head
SEAMS = [3.30, 4.20, 5.10, 6.00]              # where the sheets of the box meet


def regions():
    from bodies import arch
    A = {}
    for k, y in zip(("arch_f", "arch_r"), AXLES):
        A[k] = dict(view="side", hole=1, gap=0, poly=arch(y, WHEEL, ARCH))
    back, nose = dict(view="front", y=(5.8, 9)), dict(view="front", y=(-1, 1.5))
    A["grille"] = dict(nose, hole=1, gap=0, poly=box(-1.5, .645, .47, .965, .03))
    A["lamp_f"] = dict(nose, gap=.004, panel=1, fin="cover", solid=1, poly=box(.545, .655, 1.0, .955, .04))
    A["lamp_r"] = dict(back, gap=.004, panel=1, fin="cover_red", solid=1, poly=box(.895, .70, 1.035, 1.13, .05))
    A["windscreen"] = dict(nose, panel=1, fin="frit", gap=.006, poly=rnd([(-1.5, 1.45, 0), (1.03, 1.45, .06), (1.005, 2.42, .07), (-1.5, 2.42, 0)]))
    A["ws_glass"] = dict(nose, fin="glass", only=("windscreen",), poly=rnd([(.026, 1.50, .03), (.985, 1.50, .05), (.962, 2.375, .06), (.026, 2.375, .03)]))
    A["hood"] = dict(nose, gap=.006, poly=rnd([(-1.5, 1.02, 0), (.93, 1.02, .05), (.88, 1.385, .06), (-1.5, 1.385, 0)]))
    A["bumper_f"] = dict(view="front", y=(-1, .52), panel=1, fin="trim", gap=.008, poly=box(-1.5, .30, 1.3, .600, .002))
    for sd in "LR":
        A[f"door_{sd}"] = dict(view="side", side=sd, gap=.012, poly=box(DOOR[0], SILL, DOOR[1], HEAD, .04))
        A[f"doorfrit_{sd}"] = dict(view="side", side=sd, fin="gloss", only=(f"door_{sd}",), poly=box(DOOR[0] + .075, 1.33, DOOR[1] - .075, 2.29, .07))
        A[f"doorwin_{sd}"] = dict(view="side", side=sd, fin="glass", only=(f"door_{sd}",), poly=box(DOOR[0] + .10, 1.355, DOOR[1] - .10, 2.265, .055))
        A[f"quarterfrit_{sd}"] = dict(view="side", side=sd, fin="gloss", only=("shell",), poly=rnd([(.93, 1.47, .05), (1.44, 1.47, .05), (1.44, 2.29, .05), (1.085, 2.29, .05)]))
        A[f"quarter_{sd}"] = dict(view="side", side=sd, fin="glass", only=("shell",), poly=rnd([(.965, 1.495, .035), (1.415, 1.495, .035), (1.415, 2.265, .035), (1.105, 2.265, .035)]))
        for i, (a, b) in enumerate(zip([BOX] + SEAMS, SEAMS + [L - .05])):  # sheets of the box, above the belt rail
            A[f"sheet_{sd}{i}"] = dict(view="side", side=sd, x=(.9, 9), gap=.0025, poly=box(a, .965, b, 2.665, .003))
    A["flap"] = dict(view="side", side="L", gap=.005, poly=box(2.62, .62, 2.80, .80, .02))
    w, z0, z1 = ROLL
    for i, z in enumerate(np.arange(z0, z1 - .01, (z1 - z0) / 9)):  # the slats of the roll-up door
        A[f"slat_{i}"] = dict(back, gap=.007, poly=box(-1.5, z, w, z + (z1 - z0) / 9, .004))
    return A


STEP = dict(
    l=L, w=W, h=2.98, axle_f=AXLES[0], axle_r=AXLES[1], wheel_r=WHEEL, wheel_w=.235, rim_r=.222, arch_r=ARCH, flare=0, wheel_in=.02,
    plan=[(-.1, 1.095), (.4, 1.105), (1.3, 1.112), (2.2, 1.118), (2.5, W), (4, W), (6.5, W), (7.2, W)],
    section=[(.15, -.02), (.40, -.004), (.60, 0), (1.2, 0), (2.4, 0), (3.1, -.012)],
    bottom=[(-.2, .33), (.3, .31), (2, .37), (4, .40), (6, .42), (7.2, .44)],
    hood=[(-.3, 2.90), (1.6, 2.91), (2.3, 2.955), (2.8, 2.975), (6.0, 2.975), (7.5, 2.965)], hood_crown=.028, hood_edge=.0, shoulder_r=[(-1, .16), (1.6, .14), (2.6, .075), (8, .075)],
    front=[(.12, .20), (.03, .34), (.0, .46), (.0, .62), (.0, .80), (.0, .95), (.035, 1.06), (.17, 1.17), (.36, 1.27), (.52, 1.36), (.60, 1.46), (.635, 1.60), (.70, 1.95), (.78, 2.35), (.85, 2.62), (.95, 2.80), (1.12, 2.93), (1.4, 3.1)],
    front_plan=(.17, 3.4), corner_f=.12,
    rear=[(L - .03, .28), (L, .45), (L, .7), (L, 1.2), (L, 2.2), (L - .01, 3.2)], rear_plan=(.012, 4), corner_r=.05,
    belt=[(0, .50), (L, .50)], roof=[(.45, .3), (.9, 1.2), (1.6, 1.4), (L, 1.4)], header=1.4, glass_plan=(0, 0), roof_crown=.02, cant_r=.1, lean=0., lean2=0., cabin_plan=[(0, .75), (L, .75)], cab_rear=[(5.5, 0), (5.5, 4)],
    lines=[], join=.004, back_in=.10, floor=FLOOR, tub=(1.0, 2.36), caps=dict(shell=5200),
    emboss=[dict(view="front", y=(6, 9), poly=box(-ROLL[0] - .012, ROLL[1] - .02, ROLL[0] + .012, ROLL[2] + .012, .02), amp=-.050, soft=.012),
            dict(view="front", y=(-1, .5), poly=box(-1.4, -.2, 1.4, .585, .01), amp=.055, soft=.02)],
    lamps=dict(front_dir=(0, 1, 0), front_depth=.075, rear_dir=(0, -1, 0), reverse_z=.83, tail_ring=.026, bezel2="bucket", bowls=[(.715, .805, .100, .075, None), (.905, .805, .052, .045, "amber")], drl=[]),
    grilles={"grille": dict(depth=.07, back="mesh", size=.15, slats=[(z, .011) for z in np.arange(.675, .96, .045)], slat="silverpaint", slat_in=.004)},
    cabin=dict(front=(.52, 1.90, 1.10), wheel=(.52, 1.46, 1.53), tilt=50), handles=[(DOOR[1] - .09, DOOR[1] - .05, 1.02, 1.25)], plates=[(None, .44, None, -1), (None, .690, None, 1)], pipe=None, aerial=None, wipers=[],
    keep={1: dict(rail=.004, marker=0, rack=.005, roofvent=.01), 2: dict(marker=0, mirror=.03, rack=.03)},
    lay=dict(belt=[(0, 1.2), (L, 1.2)], roof=[(L, 2.4), (0, 2.4)], front_edge=[(0, 0)]), regions=regions,
)
