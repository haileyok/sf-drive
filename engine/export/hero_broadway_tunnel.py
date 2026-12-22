"""Blender, CPU: the Broadway tunnel for the engine (blender/landmarks/broadway_tunnel.py): its lamp strips as lit glass that burns always, and a
rect light under each 24 m of strip in both bores (inside)."""
import landmarks_engine as LE
import broadway_tunnel as BT

RUN = 24.0


def build(B):
    LE.engine_mode(windows=False)
    BT.LAMP = lambda: LE.lamp_mat("lme_tunnel_lamp", 3000, (1, .97, .9))
    B.word = LE.word((0, 24))
    BT.build(B)
    B.word = 0
    n = int((BT.XE - BT.XW) / RUN)
    for yc, _ in BT.BORES:
        for i in range(n):
            x = BT.XE - (i + .5) * (BT.XE - BT.XW) / n
            LE.light("rect", (x, yc, BT.zr(x) + BT.JAMB + BT.HW - .08), 14000, (0, 24), "lamp strip of the Broadway tunnel", kelvin=4000, inside=True,
                     dir=[0, 0, -1], size=[round((BT.XE - BT.XW) / n, 2), .3], right=[1, 0, 0])
