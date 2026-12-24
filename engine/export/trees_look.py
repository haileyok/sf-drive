"""Pictures of trees of part `trees` on the CPU in Blender, shaded about as the engine does (two-sided leaves with their underside, light through
them, the bark sets), next to the trees part props draws now. No graphics card.

  CUDA_VISIBLE_DEVICES= blender -b --factory-startup -P engine/export/trees_look.py -- out.png look.npz [look.npz ...] [--old tree_ficus.v0.glb ...]
        [--size 960x720] [--spp 48] [--views close,far]

Each tree gets a column: close (3 m from the crown, eye 1.7 m) and far (40 m); also foot (1.6 m from the trunk, eye 1.5 m), walk (3.5 m),
leaf, crown and up. A look.npz holds the pieces of trees_grow (material names as keys
'<material>/<array>') and 'meta' (species, height).
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np

ARG = sys.argv[sys.argv.index("--") + 1:]
OUT = Path(ARG[0])
LOOKS, OLD, OPT = [], [], {}
i = 1
while i < len(ARG):
    a = ARG[i]
    if a == "--old":
        i += 1
        while i < len(ARG) and not ARG[i].startswith("--"):
            OLD.append(ARG[i])
            i += 1
        continue
    if a.startswith("--"):
        OPT[a[2:]] = ARG[i + 1]
        i += 2
        continue
    LOOKS.append(a)
    i += 1
W, H = map(int, OPT.get("size", "960x720").split("x"))
SPP = int(OPT.get("spp", 48))
VIEWS = OPT.get("views", "close,far").split(",")
HERE = Path(__file__).resolve().parent
SF = Path.home() / "scratch-ref/sf-drive"
TEX = Path(OPT.get("tex", SF / "work/items/trees/tex"))
RAW = SF / "raw/props/tex"
sys.path.insert(0, str(HERE))
from trees_grow import SPECIES, leaf_top, lin  # noqa: E402


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = SPP
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.view_settings.view_transform = "AgX"
    sc.cycles.max_bounces = 8
    sc.cycles.transparent_max_bounces = 24
    w = bpy.data.worlds.new("sky")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(SF / "raw/props/hdri/kloofendal_48d_partly_cloudy_puresky_2k.hdr"))
    mp = nt.nodes.new("ShaderNodeMapping")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp.inputs["Rotation"].default_value[2] = math.radians(float(OPT.get("sunaz", 120)))
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    bg = nt.nodes["Background"]
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    return sc


def img(path, colour=True):
    im = bpy.data.images.load(str(path), check_existing=True)
    if not colour:
        im.colorspace_settings.name = "Non-Color"
    return im


def mat_leaves(name, sp):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    for n in list(N):
        N.remove(n)
    out = N.new("ShaderNodeOutputMaterial")
    tex = N.new("ShaderNodeTexImage")
    tex.image = img(TEX / f"leaf_{sp.name}_c.png")
    tex.interpolation = "Cubic"
    det = N.new("ShaderNodeTexImage")
    det.image = img(TEX / f"leaf_{sp.name}_d.png", False)
    vc = N.new("ShaderNodeVertexColor")
    vc.layer_name = "col"
    geo = N.new("ShaderNodeNewGeometry")
    top, under = leaf_top(sp), lin(sp.leaf_under)
    # underside (as the engine's surface program): the species' own underside colour, as light or dark as this leaf's tint, mixed in by
    # under_mix where the ray sees the back, and only for green tints (red, yellow and grey ones keep their colour behind)
    def math(op, a, b, clamp=False):
        m = N.new("ShaderNodeMath")
        m.operation = op
        m.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if isinstance(x, (int, float)):
                m.inputs[i].default_value = x
            else:
                nt.links.new(x, m.inputs[i])
        return m.outputs[0]
    bw = N.new("ShaderNodeRGBToBW")
    nt.links.new(vc.outputs["Color"], bw.inputs["Color"])
    k = math("MINIMUM", math("MAXIMUM", math("DIVIDE", bw.outputs[0], float(top @ np.array([.2126, .7152, .0722]))), .4), 2.0)
    uc = N.new("ShaderNodeVectorMath")
    uc.operation = "SCALE"
    uc.inputs[0].default_value = tuple(under)
    nt.links.new(k, uc.inputs["Scale"])
    sep = N.new("ShaderNodeSeparateColor")
    nt.links.new(vc.outputs["Color"], sep.inputs["Color"])
    green = math("MULTIPLY", math("SUBTRACT", 1.0, math("DIVIDE", sep.outputs[0], math("MAXIMUM", sep.outputs[1], 1e-4))), 4.0, clamp=True)
    fac = math("MULTIPLY", math("MULTIPLY", geo.outputs["Backfacing"], sp.under_mix), green)
    mixu = N.new("ShaderNodeMix")
    mixu.data_type = "RGBA"
    nt.links.new(fac, mixu.inputs["Factor"])
    nt.links.new(vc.outputs["Color"], mixu.inputs[6])
    nt.links.new(uc.outputs[0], mixu.inputs[7])
    mul = N.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1
    nt.links.new(tex.outputs["Color"], mul.inputs[6])
    nt.links.new(mixu.outputs[2], mul.inputs[7])
    two = N.new("ShaderNodeMath")
    two.operation = "MULTIPLY"
    base = N.new("ShaderNodeVectorMath")
    base.operation = "SCALE"
    base.inputs["Scale"].default_value = 2.0
    nt.links.new(mul.outputs[2], base.inputs[0])
    bsdf = N.new("ShaderNodeBsdfPrincipled")
    nt.links.new(base.outputs[0], bsdf.inputs["Base Color"])
    rough = N.new("ShaderNodeMix")
    rough.data_type = "FLOAT"
    rough.inputs[2].default_value = sp.gloss
    rough.inputs[3].default_value = min(1, sp.gloss + .3)
    nt.links.new(geo.outputs["Backfacing"], rough.inputs[0])
    nt.links.new(rough.outputs[0], bsdf.inputs["Roughness"])
    coat = N.new("ShaderNodeMath")
    coat.operation = "SUBTRACT"
    coat.inputs[0].default_value = 1
    nt.links.new(geo.outputs["Backfacing"], coat.inputs[1])
    cw = N.new("ShaderNodeMath")
    cw.operation = "MULTIPLY"
    cw.inputs[1].default_value = sp.coat
    nt.links.new(coat.outputs[0], cw.inputs[0])
    nt.links.new(cw.outputs[0], bsdf.inputs["Coat Weight"])
    bsdf.inputs["Coat Roughness"].default_value = .15
    nm = N.new("ShaderNodeNormalMap")
    nt.links.new(det.outputs["Color"], nm.inputs["Color"])
    nm.inputs["Strength"].default_value = .6
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    trans = N.new("ShaderNodeBsdfTranslucent")
    tcol = N.new("ShaderNodeVectorMath")
    tcol.operation = "MULTIPLY"
    tcol.inputs[1].default_value = (1.1, 1.2, .55)
    nt.links.new(base.outputs[0], tcol.inputs[0])
    nt.links.new(tcol.outputs[0], trans.inputs["Color"])
    mixs = N.new("ShaderNodeMixShader")
    mixs.inputs["Fac"].default_value = sp.through
    nt.links.new(bsdf.outputs[0], mixs.inputs[1])
    nt.links.new(trans.outputs[0], mixs.inputs[2])
    cut = N.new("ShaderNodeMixShader")
    tr = N.new("ShaderNodeBsdfTransparent")
    nt.links.new(tex.outputs["Alpha"], cut.inputs["Fac"])
    nt.links.new(tr.outputs[0], cut.inputs[1])
    nt.links.new(mixs.outputs[0], cut.inputs[2])
    nt.links.new(cut.outputs[0], out.inputs["Surface"])
    return m


def mat_bark(name, sp, stake=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    bsdf = N["Principled BSDF"]
    b = "moss_wood" if stake else sp.bark
    d = N.new("ShaderNodeTexImage")
    if stake:                                   # the weathered stakes: trees_tex.stake_pictures
        d.image = img(Path(OPT.get("stake", TEX / "stake_c.png")))   # made by trees_tex.stake_pictures (outside Blender: PIL)
    else:
        d.image = img(RAW / b / f"{b}_diff_2k.jpg")
    n = N.new("ShaderNodeTexImage")
    n.image = img(RAW / b / f"{b}_nor_gl_2k.jpg", False)
    r = N.new("ShaderNodeTexImage")
    r.image = img(RAW / b / f"{b}_rough_2k.jpg", False)
    vc = N.new("ShaderNodeVertexColor")
    vc.layer_name = "col"
    mul = N.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1
    nt.links.new(d.outputs["Color"], mul.inputs[6])
    nt.links.new(vc.outputs["Color"], mul.inputs[7])
    import json
    gain = [1.0, 1.0, 1.0] if stake else json.loads((TEX / "bark.json").read_text())[f"base {sp.name}"]
    g = N.new("ShaderNodeVectorMath")
    g.operation = "MULTIPLY"
    g.inputs[1].default_value = gain
    nt.links.new(mul.outputs[2], g.inputs[0])
    nt.links.new(g.outputs[0], bsdf.inputs["Base Color"])
    nt.links.new(r.outputs["Color"], bsdf.inputs["Roughness"])
    nm = N.new("ShaderNodeNormalMap")
    nt.links.new(n.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def mat_plain(name, rough=.7):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "col"
    nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    return m


def mesh_from(name, d, mat):
    pos = d["pos"].astype(float)
    P = np.column_stack([pos[:, 0], pos[:, 2], pos[:, 1]])           # engine (x, y up, z north) -> Blender (x, y north, z up)
    Nn = d["nrm"].astype(float)
    Nn = np.column_stack([Nn[:, 0], Nn[:, 2], Nn[:, 1]])
    T = d["idx"].astype(int).reshape(-1, 3)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    flip = np.sum(fn * Nn[T].sum(1), 1) < 0
    T[flip] = T[flip][:, ::-1]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", P.ravel())
    me.loops.add(T.size)
    me.loops.foreach_set("vertex_index", T.ravel())
    me.polygons.add(len(T))
    me.polygons.foreach_set("loop_start", np.arange(len(T)) * 3)
    me.polygons.foreach_set("loop_total", np.full(len(T), 3))
    me.update()
    me.normals_split_custom_set_from_vertices([tuple(v) for v in Nn])
    uv = me.uv_layers.new(name="uv")
    UV = d["uv"].astype(float)
    uv.data.foreach_set("uv", np.column_stack([UV[T.ravel(), 0], 1 - UV[T.ravel(), 1]]).ravel())
    col = me.color_attributes.new("col", "BYTE_COLOR", "POINT")
    C = d["col"].astype(float) / 255
    if C.shape[1] == 3:
        C = np.column_stack([C, np.ones(len(C))])
    col.data.foreach_set("color_srgb", C.ravel())
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def load_look(path, at):
    z = np.load(path, allow_pickle=True)
    if "meta" in z.files:
        meta = z["meta"].item()
    else:                   # a look of the cache (trees.py grown, trees_city.py): species from its materials' names, height from its points
        sp_ = next(k.split("/")[0].rsplit(" ", 1)[0] for k in z.files if "/" in k)
        meta = dict(species=sp_, height=float(max(z[k][:, 1].max() for k in z.files if k.endswith("/pos") and len(z[k]))))
    sp = SPECIES[meta["species"]]
    pieces = {}
    for k in z.files:
        if "/" in k:
            m, a = k.split("/")
            pieces.setdefault(m, {})[a] = z[k]
    obs = []
    for mname, d in pieces.items():
        if mname.endswith("leaves"):
            mat = mat_leaves(mname, sp)
        elif mname.endswith("bark"):
            mat = mat_bark(mname, sp)
        elif mname == "stake w":
            mat = mat_bark(mname, sp, stake=True)
        else:
            mat = mat_plain(mname, .85 if "cut" in mname else .6)
        ob = mesh_from(mname, d, mat)
        ob.location = at
        obs.append(ob)
    return meta, obs


def ground(at):
    """paving round a tree bed"""
    bpy.ops.mesh.primitive_plane_add(size=60, location=at)
    p = bpy.context.object
    m = bpy.data.materials.new("paving")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (.32, .31, .29, 1)
    b.inputs["Roughness"].default_value = .85
    p.data.materials.append(m)
    bpy.ops.mesh.primitive_plane_add(size=1.2, location=(at[0], at[1], at[2] + .003))
    s = bpy.context.object
    ms = bpy.data.materials.new("soil")
    ms.use_nodes = True
    ms.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.05, .035, .025, 1)
    s.data.materials.append(ms)
    # a house front behind the tree (side -x) as the street has it
    bpy.ops.mesh.primitive_cube_add(size=1, location=(at[0] - 3.4, at[1], at[2] + 6))
    h = bpy.context.object
    h.scale = (.4, 30, 12)
    mh = bpy.data.materials.new("house")
    mh.use_nodes = True
    mh.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.55, .5, .44, 1)
    h.data.materials.append(mh)


def shoot(cam_at, look_at, out, lens=35):
    sc = bpy.context.scene
    cd = bpy.data.cameras.new("cam")
    cd.lens = lens
    c = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(c)
    c.location = cam_at
    d = np.array(look_at) - np.array(cam_at)
    from mathutils import Vector
    c.rotation_euler = Vector(d).to_track_quat("-Z", "Y").to_euler()
    sc.camera = c
    sc.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(c)


def main():
    frames = []
    items = [("new", p) for p in LOOKS] + [("old", p) for p in OLD]
    for kind, path in items:
        clear()
        at = (0, 0, 0)
        ground(at)
        if kind == "new":
            meta, obs = load_look(path, at)
            h, label = meta["height"], f"{meta['species']} {meta['height']:.1f} m (new)"
        else:
            bpy.ops.import_scene.gltf(filepath=path)
            obs = [o for o in bpy.context.selected_objects]
            zs = [(o.matrix_world @ v.co).z for o in obs if o.type == "MESH" for v in o.data.vertices]
            h, label = max(zs), f"{Path(path).name} (now)"
        for v in VIEWS:
            f = OUT.parent / f"{OUT.stem}_{len(frames)}.png"
            if v == "close":      # from the walk, 3 m from the crown's edge, looking up into it
                shoot((5.0, -4.2, 1.7), (0, 0, min(h * .45, 4.5)), f, 24)
            elif v == "leaf":     # 2.5 m from the lowest leaves on the side of the far view: the leaves themselves
                u = np.array([.77, -.64])
                V = np.vstack([np.array([o.matrix_world @ q.co for q in o.data.vertices]) for o in obs if o.name.endswith("leaves")])
                lo = np.quantile(V[:, 2], .03)
                band = V[(V[:, 2] > max(lo, 1.0)) & (V[:, 2] < max(lo, 1.0) + 1.5)]
                p = band[np.argmax(band[:, :2] @ u)] if len(band) else np.array([0, 0, h * .5])
                p = p - np.r_[u, 0] * .5
                cam = np.r_[p[:2] + u * 2.5, max(1.7, p[2] - 1.0)]
                shoot(tuple(cam), tuple(p), f, 35)
            elif v == "foot":     # as one walks past it: 1.6 m from the trunk, eye 1.5 m, the trunk and the crown's underside over the walk
                shoot((1.6 * .77, -1.6 * .64, 1.5), (0, 0, 2.3), f, 28)
            elif v == "walk":     # 3.5 m off along the walk, eye 1.5 m: trunk, bark and the lowest leaves
                shoot((3.5 * .77, -3.5 * .64, 1.5), (0, 0, 2.0), f, 35)
            elif v == "crown":    # 9 m from the trunk, a little under the crown's top: the crown itself (a palm's, a tall tree's)
                shoot((9 * .77, -9 * .64, max(1.7, h - 3.0)), (0, 0, max(1.0, h - 1.8)), f, 35)
            elif v == "up":       # 18 m off on the walk, a long lens on the crown: as one sees it down a street
                shoot((18 * .77, -18 * .64, 1.7), (0, 0, max(1.0, h - 2.0)), f, 85)
            else:
                shoot((40 * .77, -40 * .64, 1.7), (0, 0, h * .5), f, 50)
            frames.append((f, label, v))
    print("FRAMES", "|".join(f"{f[0]};{f[1]};{f[2]}" for f in frames))


main()
