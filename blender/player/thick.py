"""Per corner of the skin of the head: ambient occlusion (cosine-weighted, 128 rays, reach 25 cm) and thickness (mm). In Blender: thick.py -- <person>, after head.py"""
import bpy,sys,numpy as np
from mathutils.bvhtree import BVHTree
from mathutils import Vector
import os; W=os.path.expanduser('~/scratch-ref/sf-drive/work/player/'); N=sys.argv[sys.argv.index('--')+1]
D=np.load(W+N+'_head.npz'); v=D['v']; f=D['f'][:14034]
polys=[tuple(int(i) for i in q if i>=0) for q in f]+[tuple(int(i) for i in q if i>=0) for q in D['f'][21496:22296]]+[tuple(int(i) for i in q if i>=0) for q in D['f'][23094:23894]]
V=[Vector(x) for x in v]; T=BVHTree.FromPolygons(V,polys)
me=bpy.data.meshes.new('m'); me.from_pydata(v.tolist(),[],polys[:len(f)]); n=np.array([x.normal[:] for x in me.vertices])
r=np.random.default_rng(1); K=128
# one Hammersley set turned per corner
i=np.arange(K); u1=(i+.5)/K; u2=np.array([int(bin(x)[2:].zfill(7)[::-1],2)/128 for x in i]); m=14062
ao=np.zeros(m); th=np.zeros(m)
for k in range(m):
    a=n[k]; h=np.array([1,0,0]) if abs(a[0])<.8 else np.array([0,1,0]); t=np.cross(a,h); t/=np.linalg.norm(t)+1e-12; b=np.cross(a,t); ph=2*np.pi*(u2+r.random()); s=np.sqrt(u1); d=np.outer(np.cos(ph)*s,t)+np.outer(np.sin(ph)*s,b)+np.outer(np.sqrt(1-u1),a)
    o=Vector(v[k]+a*2e-4); q=0
    for w in d:
        h=T.ray_cast(o,Vector(w),.25); q+=1 if h[0] is None else min(1,h[3]/.25)**.5*.0
    ao[k]=q/K
    o=Vector(v[k]-a*3e-4); l=[]
    for w in d[:48:4]:
        h=T.ray_cast(o,Vector(-w),.06); l.append(.06 if h[0] is None else h[3])
    th[k]=np.median(l)*1e3
np.savez(W+N+'_thick.npz',ao=ao,thick=th); print('ao',ao.mean(),'thick',np.percentile(th,[1,5,20,50]))
