# rig_heat.py -- <in.npz> <out.npy>: weights by Blender's heat method
import bpy, sys
import numpy as np
a, b = sys.argv[sys.argv.index("--") + 1:]; D = np.load(a, allow_pickle=False); names = [str(k) for k in D["names"]]
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; S = 10.0
me = bpy.data.meshes.new("b"); me.from_pydata((D["v"] * S).tolist(), [], D["f"].tolist()); o = bpy.data.objects.new("b", me); sc.collection.objects.link(o)
ar = bpy.data.armatures.new("a"); r = bpy.data.objects.new("a", ar); sc.collection.objects.link(r); bpy.context.view_layer.objects.active = r; bpy.ops.object.mode_set(mode="EDIT")
for i, k in enumerate(names):
    e = ar.edit_bones.new(k); e.head = D["joint"][i] * S; e.tail = D["end"][i] * S
    if D["parent"][i] >= 0: e.parent = ar.edit_bones[names[D["parent"][i]]]
bpy.ops.object.mode_set(mode="OBJECT"); o.select_set(True); r.select_set(True); bpy.context.view_layer.objects.active = r; bpy.ops.object.parent_set(type="ARMATURE_AUTO")
W = np.zeros((len(me.vertices), len(names)), np.float32); g = [names.index(q.name) for q in o.vertex_groups]
for v in me.vertices:
    for k in v.groups: W[v.index, g[k.group]] = k.weight
np.save(b, W)
