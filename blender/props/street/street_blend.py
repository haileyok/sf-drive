"""Blender half of the street hardware. blender -b -P props/street/street_blend.py -- pics <out folder> <views> | glb"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bpy
from kit import *
import kit

W = kit.WORK / "street"
KINDS = {"sign.v0": "stop", "sign.v1": "allway", "sign_post.v0": "post_v0", "sign_post.v1": "post_v1", "sign_post.v2": "post_v2"}


def material():
    t = W / "tex"
    m = kit.slot("street", image=t / "street_c.png", orm=t / "street_orm.png", normal=t / "street_n.png")
    kit.vcol(m)
    return {"street": m}


VIEWS = {"driver": (12, -6, 5.2, 40, (0, 0, 2.05)), "face": (-14, -9, 1.7, 36, (0, 0, 2.42)), "back": (158, -8, 1.9, 36, (0, 0, 2.45)), "foot": (30, 24, 1.1, 36, (0, 0, .16)), "side": (80, -4, 1.3, 36, (0, 0, 2.5)), "middle": (20, 2, 1.6, 36, (0, 0, 1.45))}

if __name__ == "__main__":
    a = kit.args()
    kit.reset()
    M = material()
    if a[0] == "glb":
        obs, ents = [], {}
        for k, stem in KINDS.items():
            l = [kit.from_npz(f"{k}.l{i}", W / f"{stem}.l{i}.npz", M) for i in (0, 1, 2)]
            obs += l
            ents[k] = kit.entry("street.glb", l)
        kit.export(obs, kit.OUT_PROPS / "street.glb", vcol=True, quality=90)
        kit.manifest(kit.OUT_PROPS, "street", ents)
    else:
        out = Path(a[1])
        out.mkdir(parents=True, exist_ok=True)
        kit.from_npz("post", W / "post_v1.l0.npz", M)
        s = kit.from_npz("stop", W / "stop.l0.npz", M); s.location = (0, -.045, 2.55)
        s = kit.from_npz("aw", W / "allway.l0.npz", M); s.location = (0, -.045, 2.07)
        g = kit.ground_plane(60, "#8f8c86", .92)
        kit.world(kit.polyhaven_hdri("urban_street_03"), 1.6, rotation=float(a[3]) if len(a) > 3 else 60)
        for n in a[2].split(","):
            az, el, dist, fov, at = VIEWS[n]
            kit.shoot(out / f"{n}.png", at, az, el, dist, fov, (1000, 1000), 96)
