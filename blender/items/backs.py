"""How much of what one sees of an item is the back of a face, which the game does not draw: there one looks through the thing.

  venv/bin/python blender/items/backs.py [--limit .04] <built>/*.npz      prints kind, look, form, share, azimuth, height, pixels of the worst of 16 views; needs gcc

Of a pixel that shows a back first, only what lies more than 1 to 4 cm deeper without it counts: two sides of a thin plate don't.
"""
import ctypes
import json
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

C = r"""
#include <math.h>
#include <stdlib.h>
#include <string.h>
// orthographic depth buffer: per pixel the nearest face and whether one looks at its back. id: triangle nearest
void view(const float*P,const int*I,int nt,const unsigned char*cut,const float*R,const float*c,float ext,int S,int cull,float*Z,int*id,signed char*bk){
  for(int i=0;i<S*S;i++){Z[i]=1e9;id[i]=-1;bk[i]=0;}
  for(int t=0;t<nt;t++){ float q[3][3];
    for(int k=0;k<3;k++){const float*p=P+3*I[3*t+k];for(int r=0;r<3;r++)q[k][r]=R[3*r]*(p[0]-c[0])+R[3*r+1]*(p[1]-c[1])+R[3*r+2]*(p[2]-c[2]);
      q[k][0]=(q[k][0]/ext+1)*.5f*S; q[k][1]=(q[k][1]/ext+1)*.5f*S;}
    float A=(q[1][0]-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(q[1][1]-q[0][1]); if(fabsf(A)<1e-9f)continue;
    int back=A<0&&!cut[t]; if(back&&cull)continue;
    int x0=floorf(fminf(q[0][0],fminf(q[1][0],q[2][0]))),x1=ceilf(fmaxf(q[0][0],fmaxf(q[1][0],q[2][0])));
    int y0=floorf(fminf(q[0][1],fminf(q[1][1],q[2][1]))),y1=ceilf(fmaxf(q[0][1],fmaxf(q[1][1],q[2][1])));
    if(x0<0)x0=0;if(y0<0)y0=0;if(x1>S)x1=S;if(y1>S)y1=S;
    for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){float X=x+.5f,Y=y+.5f;
      float a=((q[1][0]-X)*(q[2][1]-Y)-(q[2][0]-X)*(q[1][1]-Y))/A,b=((q[2][0]-X)*(q[0][1]-Y)-(q[0][0]-X)*(q[2][1]-Y))/A,g=1-a-b;
      if(a<0||b<0||g<0)continue; float z=a*q[0][2]+b*q[1][2]+g*q[2][2]; int o=y*S+x;
      if(z<Z[o]-(back?0.0f:-0.0015f)){ if(back&&id[o]>=0&&!bk[o]&&z>Z[o]-.0015f)continue; if(z<Z[o])Z[o]=z; id[o]=t;bk[o]=back;}}
  }}
"""
S, f = 200, np.float32
LIB = None


def vp(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def load(so):
    global LIB
    LIB = ctypes.CDLL(so)


def look(F, n, l, mount):
    Ps, Is, Cs, o = [], [], [], 0
    for m in ("item", "item_cut", "glow"):
        k = f"{n}.{l}.{m}."
        if k + "position" in F.files:
            P, I = F[k + "position"].astype(f), F[k + "index"].reshape(-1, 3).astype(np.int32)
            Ps.append(P), Is.append(I + o), Cs.append(np.full(len(I), m == "item_cut", np.uint8))
            o += len(P)
    if not Ps:
        return 0, 0, 0, 0
    P, I, C = np.ascontiguousarray(np.concatenate(Ps)), np.ascontiguousarray(np.concatenate(Is)), np.concatenate(Cs)
    lo, hi = P.min(0), P.max(0)
    c, ext, worst = ((lo + hi) / 2).astype(f), float(np.linalg.norm(hi - lo) / 2 * 1.02), (0, 0, 0, 0)
    A, B = [(np.empty(S * S, f), np.empty(S * S, np.int32), np.empty(S * S, np.int8)) for _ in range(2)]
    for az in range(0, 360, 45) if not mount else (130, 180, 230):
        for el in (12, 50):
            a, e = np.radians(az), np.radians(el)
            d = np.array([np.sin(a) * np.cos(e), -np.sin(e), np.cos(a) * np.cos(e)])
            r = np.cross([0, 1, 0], d)
            r /= np.linalg.norm(r)
            R = np.array([r, np.cross(d, r), d], f)
            for cull, (z, i, b) in enumerate((A, B)):
                LIB.view(vp(P), vp(I), len(I), vp(C), vp(R), vp(c), ctypes.c_float(ext), S, cull, vp(z), vp(i), vp(b))
            bad = int(((A[2] > 0) & (B[0] - A[0] > (.012, .02, .04)[l])).sum())
            share = bad / max(int((A[1] >= 0).sum()), 1)
            worst = max(worst, (share, az, el, bad))
    return worst


def run(p):
    F = np.load(p, allow_pickle=True)
    return [(Path(p).stem, n, l, *look(F, n, l, json.loads(str(F["meta"])).get("mount"))) for n in sorted({int(k.split(".")[0]) for k in F.files if k[0].isdigit()}) for l in (0, 1, 2)]


if __name__ == "__main__":
    a = sys.argv[1:]
    lim = float(a.pop(a.index("--limit") + 1)) if "--limit" in a else .04
    with tempfile.TemporaryDirectory() as t:
        so = f"{t}/view.so"
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-x", "c", "-", "-o", so, "-lm"], input=C, text=True, check=True)
        with Pool(12, load, (so,)) as pool:
            n = 0
            for q in (q for r in pool.imap(run, [x for x in a if x.endswith(".npz")], 4) for q in r):
                if q[3] > lim:
                    n += 1
                    print(*q[:2], f"l{q[2]} {q[3]:.3f}", *q[4:], flush=True)
    print(n, "forms above", lim)
