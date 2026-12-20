"""Reads ICT-FaceKit (MIT; 100 shapes of heads and 53 of expressions, from scans) into one npz: ict.py <folder FaceXModel> <out.npz>. Run with python -I."""
import sys, os, glob, json
import numpy as np


def obj(path, whole=False):
    v, vt, f, ft, groups = [], [], [], [], []
    for l in open(path):
        if l.startswith("v "): v.append(l.split()[1:4])
        elif whole and l.startswith("vt "): vt.append(l.split()[1:3])
        elif whole and l.startswith("f "):
            c = [t.split("/") for t in l.split()[1:]]
            a = [int(t[0]) - 1 for t in c]; b = [int(t[1]) - 1 for t in c]
            if len(a) == 3: a.append(-1); b.append(-1)
            if len(a) != 4: raise SystemExit(f"face with {len(a)} corners")
            f.append(a); ft.append(b)
        elif whole and l[0] in "gou": groups.append((l.strip(), len(f)))
    v = np.array(v, np.float32)
    return (v, np.array(vt, np.float32), np.array(f, np.int32), np.array(ft, np.int32), groups) if whole else v


if __name__ == "__main__":
    d, out = sys.argv[1:3]
    v, vt, f, ft, g = obj(os.path.join(d, "generic_neutral_mesh.obj"), True)
    ids = sorted(glob.glob(os.path.join(d, "identity*.obj")))
    ex = sorted(set(glob.glob(os.path.join(d, "*.obj"))) - set(ids) - {os.path.join(d, "generic_neutral_mesh.obj")})
    I = np.stack([obj(p) - v for p in ids]); E = np.stack([obj(p) - v for p in ex])
    names = [os.path.basename(p)[:-4] for p in ex]
    print(v.shape, vt.shape, f.shape, I.shape, E.shape, names, v.min(0), v.max(0), np.linalg.norm(I, axis=2).max(1).round(2)[:20])
    print(g[:60])
    np.savez(out, v=v, vt=vt, f=f, ft=ft, identity=I, expression=E, names=np.array(names))
