"""Pictures of the poles in Cycles. blender -b -P props/poles/pole_blend.py -- <out folder> <look:view,view;look:view>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bpy
import kit

W = kit.WORK / "poles"
# az, el, distance, field of view, target
VIEWS = {"whole": (28, 1, 17, 42, (0, 0, 6)), "top": (35, -10, 4.4, 40, (0, 0, 10.7)), "under": (150, -48, 5.5, 40, (0, 0, 9.6)), "mid": (110, -8, 3.4, 40, (0, 0, 6.9)), "eye": (20, 3, 2.0, 46, (0, 0, 1.4)), "near": (-8, 2, .9, 40, (0, 0, 1.5)), "foot": (30, 24, 1.3, 40, (0, 0, .15)), "walk": (12, -14, 7, 55, (0, 0, 4.2))}

if __name__ == "__main__":
    a = kit.args()
    kit.reset()
    t = W / "tex"
    M = {n: kit.slot(n, image=t / f"{n}_c.png", orm=t / f"{n}_orm.png", normal=t / f"{n}_n.png") for n in ("pole_wood", "pole_bits")}
    for m in M.values():
        kit.vcol(m)
    out = Path(a[0])
    out.mkdir(parents=True, exist_ok=True)
    kit.ground_plane(60, "#8f8c86", .92)
    kit.world(kit.polyhaven_hdri("urban_street_03"), 1.6, rotation=60)
    for x in a[1].split(";"):
        n, _, v = x.partition(":")
        ob = kit.from_npz("pole", W / "npz" / f"{n}.npz", M)
        for k in v.split(","):
            az, el, dist, fov, at = VIEWS[k]
            kit.shoot(out / f"{n}_{k}.png", at, az, el, dist, fov, (700, 1050) if k in ("whole", "walk", "eye") else (1000, 1000), 64)
        bpy.data.objects.remove(ob)
