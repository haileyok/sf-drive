"""Blender, CPU: Saints Peter and Paul Church for the engine: the script's own church (blender/landmarks/ss_peter_paul.py) and the floodlights
that light its front and towers white at night: uplights at the foot of the front, two narrow ones from across Filbert Street for the spires."""
import math

import landmarks_engine as LE
import ss_peter_paul as SP

NIGHT = (17.5, 7.0)


def aim(p, q):
    d = [q[i] - p[i] for i in range(3)]
    n = math.sqrt(sum(v * v for v in d))
    return [round(v / n, 4) for v in d]


def build(B):
    LE.engine_mode(windows=False)
    SP.build(B)
    for s in (-1, 1):
        x = s * 10.25
        for p, q, lm, ang in (((x, -1.3, .4), (x, 1.0, 26), 14000, [12, 22]),            # up the tower's front
                              ((s * 3.4, -1.6, .4), (0, 0, 22), 12000, [15, 30]),           # the middle of the front
                              ((x * 1.1, -24, 1.0), (x, 4.5, 48), 20000, [3, 7])):          # the spire, from across the street
            LE.light("spot", p, lm, NIGHT, "floodlight on the church", kelvin=3200, dir=aim(p, q), angle=ang)
