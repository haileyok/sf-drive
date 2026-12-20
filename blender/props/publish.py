"""Staging folder -> the game: python publish.py <staging folder> <kind prefix> ... [--drop prefix,prefix]
Copies the GLBs and textures of the kinds first, then merges their entries, looks and materials into the shared manifest."""
import json, os, shutil, sys
from pathlib import Path
import glb

LIVE = Path(os.environ.get("PROPS_LIVE") or Path(__file__).resolve().parents[2] / "public/assets/props")          # PROPS_LIVE: a copy, to look at the result first


def put(a, b):
    if b.exists() and a.samefile(b):
        return 0
    if b.exists() and b.stat().st_size == a.stat().st_size and b.read_bytes() == a.read_bytes():
        return 0
    b.parent.mkdir(parents=True, exist_ok=True)
    t = b.with_name(f".{b.name}.{os.getpid()}.tmp")
    shutil.copyfile(a, t)
    os.replace(t, b)
    return 1


if __name__ == "__main__":
    args = sys.argv[1:]
    drop = ()
    if "--drop" in args:
        i = args.index("--drop")
        drop = tuple(args[i + 1].split(","))
        del args[i:i + 2]
    src, want = Path(args[0]), tuple(args[1:])
    d = json.loads((src / "manifest.json").read_text())
    kinds = {k: v for k, v in d["kinds"].items() if k.startswith(want)}
    slots = {s for v in kinds.values() for l in v["lods"] for s in l["slots"]}
    mats = {k: v for k, v in d["materials"].items() if k in slots}
    files = {f for v in kinds.values() for f in (v["glb"], v.get("near")) if f} | {t for m in mats.values() for t in m.values() if isinstance(t, str) and t.startswith("tex/")}
    missing = [f for f in files if not (src / f).exists()]
    if missing:
        sys.exit(f"not published, missing: {missing}")
    n = sum(put(src / f, LIVE / f) for f in sorted(files))
    for fam in sorted({v["family"] for v in kinds.values()}):
        k = {a: b for a, b in kinds.items() if b["family"] == fam}
        glb.publish(LIVE, fam, k, {a: b for a, b in d["looks"].items() if any(x.startswith(a + ".") for x in k)}, mats, drop=drop or want)
        print(fam, len(k), "kinds,", sum(l["tris"] for v in k.values() for l in v["lods"][:1]), "triangles in all close-up models")
    print(n, "files copied,", round(sum((LIVE / f).stat().st_size for f in files) / 1e6, 1), "MB in all")
