# run inside look.py: the hair cards with a plain two-lobe hair material, to judge shapes
H = np.load(W + name + "_hair.npz"); from person import PEOPLE
hc = PEOPLE[name]["hair"]["color"]


def cards(n, pre, col, alpha=.45):
    v, f, uv = H[pre + "v"], H[pre + "f"], H[pre + "uv"]; me = bpy.data.meshes.new(n); me.from_pydata(v.tolist(), [], f.tolist()); l = me.uv_layers.new(name="u"); l.data.foreach_set("uv", uv[f].astype("f").ravel()); me.polygons.foreach_set("use_smooth", np.full(len(f), True))
    a = me.color_attributes.new("k", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", np.stack([H[pre + "occ"], H[pre + "fade"], H[pre + "tint"] * .5 + .5, np.ones(len(v))], 1).astype("f").ravel())
    me.normals_split_custom_set_from_vertices(H[pre + "n"].tolist())
    m, t, p = nodes(n); L = t.links; im = img(t, W + "hair_atlas.png", True); at = t.nodes.new("ShaderNodeVertexColor"); at.layer_name = "k"; s = t.nodes.new("ShaderNodeSeparateColor"); L.new(im.outputs[0], s.inputs[0]); q = t.nodes.new("ShaderNodeSeparateColor"); L.new(at.outputs[0], q.inputs[0])
    M = lambda op, a, b: (lambda n: (setattr(n, "operation", op), [L.new(x, n.inputs[i]) if not isinstance(x, (int, float)) else setattr(n.inputs[i], "default_value", x) for i, x in enumerate((a, b))], n.outputs[0])[2])(t.nodes.new("ShaderNodeMath"))
    k = M("MULTIPLY", M("ADD", .45, M("MULTIPLY", s.outputs[0], 1.1)), M("ADD", .75, M("MULTIPLY", q.outputs[2], .5))); k = M("MULTIPLY", k, M("ADD", .45, M("MULTIPLY", s.outputs[1], .55))); g = t.nodes.new("ShaderNodeCombineColor"); [L.new(M("MULTIPLY", k, c), g.inputs[i]) for i, c in enumerate(col)]
    L.new(g.outputs[0], p.inputs["Base Color"]); L.new(M("MULTIPLY", M("GREATER_THAN", im.outputs[1], alpha), M("GREATER_THAN", s.outputs[1], M("SUBTRACT", 1.0, q.outputs[1]))), p.inputs["Alpha"]); p.inputs["Roughness"].default_value = .42; p.inputs["Anisotropic"].default_value = .85; p.inputs["Specular IOR Level"].default_value = .45; p.inputs["Transmission Weight"].default_value = 0
    tg = t.nodes.new("ShaderNodeTangent"); tg.direction_type = "UV_MAP"; tg.uv_map = "u"; L.new(tg.outputs[0], p.inputs["Tangent"]); p.inputs["Anisotropic Rotation"].default_value = 0.; me.materials.append(m); o = bpy.data.objects.new(n, me); sc.collection.objects.link(o); return o


cards("hair", "h_", hc); cards("brows", "b_", [c * .55 for c in hc])
