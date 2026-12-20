"""Blender half of the cars: npz -> materials, GLB, Cycles pictures.
blender -b -P props/cars/car_blend.py -- pics <out folder> <a.npz[=#colour],...> [views] | glb <out.glb> <node name>=<npz> ..."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from kit import *
import kit

TEX = kit.WORK / "cars" / "tex"
RAW = Path.home() / "scratch-ref/sf-drive/raw"
SLOTSET = ["paint", "parts", "car_glass", "car_glass_dark", "lamp_clear", "lamp_red", "head_light", "tail_light"]


def materials(color="#c9ccd0"):
    t = lambda n: str(TEX / n)
    p = kit.slot("paint", color=color, orm=t("car_paint_orm.png"), coat=1.0)
    nt, b = p.node_tree, kit.bsdf(p)
    i = nt.nodes.new("ShaderNodeTexImage")
    i.image = bpy.data.images.load(t("car_paint_coat.png"), check_existing=True)
    i.image.colorspace_settings.name = "Non-Color"
    s = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(i.outputs["Color"], s.inputs["Color"])
    nt.links.new(s.outputs["Red"], b.inputs["Coat Weight"])
    nt.links.new(s.outputs["Green"], b.inputs["Coat Roughness"])
    kit.vcol(p)
    kit.vcol(kit.slot("car_parts", image=t("car_parts_c.png"), orm=t("car_parts_orm.png"), normal=t("car_parts_n.png")))
    for n, c, a in (("car_glass", "#0c1010", .42), ("car_glass_dark", "#060707", .86), ("lamp_clear", "#0a0c0d", .05), ("lamp_red", "#3a0204", .50)):
        kit.slot(n, color=c, rough=.03, alpha=a, blend=True)
    kit.vcol(kit.slot("head_light", image=t("car_parts_c.png"), emit="#fff2dc", strength=0.02, rough=.15))
    kit.vcol(kit.slot("tail_light", image=t("car_parts_c.png"), normal=t("car_parts_n.png"), emit="#ff1a10", strength=0.02, rough=.15))


def preview_glass():
    """Cycles only: the surface keeps its full reflection, as it does in the game; the exported file has plain alpha"""
    for n, tint in (("car_glass", (.42, .50, .47)), ("car_glass_dark", (.10, .12, .12)), ("lamp_clear", (.93, .95, .95)), ("lamp_red", (.75, .02, .02))):
        m = bpy.data.materials[n]
        nt = m.node_tree
        out = next(x for x in nt.nodes if x.type == "OUTPUT_MATERIAL")
        tr, gl, mx, fr = (nt.nodes.new(k) for k in ("ShaderNodeBsdfTransparent", "ShaderNodeBsdfGlossy", "ShaderNodeMixShader", "ShaderNodeFresnel"))
        tr.inputs[0].default_value = (*tint, 1)
        gl.inputs["Roughness"].default_value = .01
        fr.inputs["IOR"].default_value = 1.5
        nt.links.new(fr.outputs[0], mx.inputs[0]); nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(gl.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs[0])


def car(name, path, shift=(0, 0, 0)):
    return kit.from_npz(name, path, {m: bpy.data.materials["car_parts" if m == "parts" else m] for m in SLOTSET}, shift)


def street():
    """asphalt with a kerb, so reflections and light from below are as on a street"""
    g = kit.ground_plane(60, "#4a4a4a", .9)
    f = RAW / "ph/worn_asphalt"
    im = sorted(p for p in f.rglob("*") if "diff" in p.name.lower() or "col" in p.name.lower())
    if im:
        nt, b = g.data.materials[0].node_tree, kit.bsdf(g.data.materials[0])
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(str(im[0]))
        c, m = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeMapping")
        m.inputs["Scale"].default_value = (.4, .4, .4)
        nt.links.new(c.outputs["Object"], m.inputs[0]); nt.links.new(m.outputs[0], t.inputs[0]); nt.links.new(t.outputs[0], b.inputs["Base Color"])
    return g


VIEWS = {"front34": (32, 7, 7.2, 34, (0, 0, .62)), "side": (90, 3, 9.5, 28, (0, 0, .68)), "rear34": (148, 9, 7.2, 34, (0, 0, .66)), "front": (0, 4, 8.0, 17, (0, 0, .70)), "rear": (180, 5, 8, 17, (0, 0, .72)),
         "lamp": (36, 9, 2.0, 32, (.62, -1.95, .66)), "tail": (150, 8, 2.1, 32, (.62, 2.0, .85)), "wheel": (68, 4, 1.9, 34, (.85, -1.32, .36)), "window": (72, 14, 3.0, 34, (.4, -.1, .98)), "street": (118, 9, 6.5, 40, (0, 0, .6))}

if __name__ == "__main__":
    a = kit.args()
    kit.reset()
    materials()
    if a[0] == "glb":
        # glb <out.glb> <kind.vN>=<npz stem> ... : all levels of each look
        ents, obs = {}, []
        for x in a[2:]:
            n, stem = x.split("=")
            half = json.loads(Path(stem + ".json").read_text())["length"] / 2  # the origin goes under the middle
            l = [car(f"{n}.l{k}", stem + (f".l{k}" if k else "") + ".npz", (0, -half, 0)) for k in (0, 1, 2)]
            obs += l
            ents[n] = kit.entry(Path(a[1]).name, l)
        for i in ("car_parts_c.png", "car_parts_orm.png", "car_parts_n.png"):
            bpy.data.images[i].scale(2048, 2048)
        kit.export(obs, a[1], vcol=True, quality=90)
        kit.manifest(Path(a[1]).parent, "cars", ents)
    else:
        # pics <out folder> <a.npz[=#colour],b.npz,...> [views]: several cars in one job, since every job waits for the GPU
        out = Path(a[1])
        out.mkdir(parents=True, exist_ok=True)
        preview_glass()
        street()
        kit.world(kit.polyhaven_hdri("urban_street_03"), 1.0, rotation=200)
        for x in a[2].split(","):
            npz, _, col = x.partition("=")
            next(n for n in bpy.data.materials["paint"].node_tree.nodes if n.type == "MIX").inputs[6].default_value = kit.srgb(col or "#8f9ba3")
            ob = car("car", npz)
            ob.location.y = -ob.dimensions.y / 2
            for n in (a[3].split(",") if len(a) > 3 and a[3] else ["front34", "side", "rear34", "front"]):
                az, el, dist, fov, at = VIEWS[n]
                k = max(1, ob.dimensions.y / 4.85) if n in ("front34", "rear34", "side") else 1
                if n in ("lamp", "tail"):
                    at = (.62, (-1 if n == "lamp" else 1) * (ob.dimensions.y / 2 - .42), at[2])
                kit.shoot(out / f"{Path(npz).stem}_{n}.png", at, az, el, dist * k, fov, (1400, 800), 64)
            bpy.data.objects.remove(ob)
