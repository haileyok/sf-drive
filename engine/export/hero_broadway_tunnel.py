"""Blender, CPU: the Broadway tunnel for the engine (blender/landmarks/broadway_tunnel.py): its lamp strips as lit glass that burns always, a
rect light under each 24 m of strip in both bores (inside), and the walls' tiles with their joints (lm_tiles.py)."""
from pathlib import Path

import landmarks_engine as LE
import broadway_tunnel as BT

RUN = 24.0
TEX = Path.home() / "scratch-ref/sf-drive/work/landmarks/eng/tex"        # lm_tiles.py's sheets


def tiles():
    f = {k: str(TEX / f"tunnel_tiles_{c}.webp") for k, c in (("color", "c"), ("normal", "n"), ("orm", "m"))}
    return LE.emat("lme_tunnel_tiles", "#ffffff", .2, 0, files=f)


def build(B):
    LE.engine_mode(windows=False)
    BT.LAMP = lambda: LE.lamp_mat("lme_tunnel_lamp", 3000, (1, .97, .9))
    BT.TILE = tiles
    B.word = LE.word((0, 24))
    BT.build(B)
    B.word = 0
    n = int((BT.XE - BT.XW) / RUN)
    for yc, _ in BT.BORES:
        for i in range(n):
            x = BT.XE - (i + .5) * (BT.XE - BT.XW) / n
            LE.light("rect", (x, yc, BT.zr(x) + BT.JAMB + BT.HW - .08), 14000, (0, 24), "lamp strip of the Broadway tunnel", kelvin=4000, inside=True,
                     dir=[0, 0, -1], size=[round((BT.XE - BT.XW) / n, 2), .3], right=[1, 0, 0])
