"""bare.py: trees on hard ground with neither such a bed nor one of the game (Props.foot in src/world/props.ts) -> bare.json"""
import os, sys, json, numpy as np
from collections import Counter
from scipy.spatial import cKDTree
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import OUT, TILE, CORE, REPO
B=np.load('beds.npy'); T=cKDTree(B)
M=json.load(open(OUT.parent/'assets/props/manifest.json' if (OUT.parent/'assets/props/manifest.json').exists() else REPO/'public/assets/props/manifest.json')); K=M['kinds']
im=np.asarray(Image.open(OUT/'surface.png')); print(im.shape, Counter(im[::7,::7].ravel().tolist()))
def surf(x,z): return im[np.clip((CORE[3]-z).astype(int),0,im.shape[0]-1),np.clip((x-CORE[0]).astype(int),0,im.shape[1]-1)]
src=sys.argv[1] if len(sys.argv)>1 else str(OUT/'props')
from pathlib import Path
R=[]
for f in Path(src).glob('*.json'):
    i,j=map(int,f.stem.split('_'))
    for k,rows in json.loads(f.read_text()).items():
        if k.startswith(('tree_','palm_')): R+=[(k,q[0]+i*TILE,q[2]+j*TILE,q[4],q[8] if len(q)>8 else 9,q[6:8]) for q in rows]
P=np.array([r[1:3] for r in R]); c=surf(P[:,0],P[:,1]); d,_=T.query(P); has=d<.8
print('trees',len(R),'by surface',Counter(c.tolist()))
foot={}
for k in {r[0] for r in R}:
    v=[q for q in K if q==k or q.startswith(k+'.v')]; foot[k]=np.mean([K[q].get('foot',min(1,.15+K[q].get('height',8)*.05)) for q in v]) if v else .5
print({k:round(v,2) for k,v in foot.items()})
root=np.array([foot[r[0]]*r[3] for r in R]); free=np.array([r[4] for r in R])
hard=np.isin(c,[0,1,2,7,8]); 
paved=np.where(c==2,1,np.where(np.isin(c,[1,7,8]),2,0))
near=np.zeros(len(P),bool)
for a in np.arange(0,6.2,np.pi/4): near|=surf(P[:,0]+np.sin(a)*2.6,P[:,1]+np.cos(a)*2.6)==2
paved=np.where((c==0)&near,2,paved)
bare=~has&(((paved==1)&((root<.42)|(free<.5)))|((paved==2)&(free<.5)))
print('on hard ground',(paved>0).sum(),'with a bed in the ground',(has&(paved>0)).sum(),'bed of the game',(~has&(paved>0)&~bare).sum(),'bare',bare.sum())
print('bare: thin',((root<.42)&bare).sum(),'free<.5',((free<.5)&bare).sum(), Counter(R[k][0] for k in np.flatnonzero(bare)).most_common(12), Counter(c[bare].tolist()))
json.dump([(R[k][0],*P[k].round(2).tolist(),float(free[k]),int(c[k]),round(float(root[k]),2)) for k in np.flatnonzero(bare)],open('bare.json','w'))
