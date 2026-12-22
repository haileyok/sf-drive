"""far_land.sfm unfolded into plain meshes (it is packed by sfm_small), for ground.mjs:  python ground_land.py <pipeline dir> <in.sfm> <out.sfm>"""
import sys

sys.path.insert(0, sys.argv[1])
import sfm  # noqa: E402

meshes = sfm.read(sys.argv[2])
sfm.write(sys.argv[3], [{k: v for k, v in m.items() if k in ("name", "material", "position", "normal", "index")} | {"normal": m["normal"][:, :3] / 127.0 if m["normal"].dtype.kind == "i" else m["normal"]} for m in meshes])
print(len(meshes), "meshes")
