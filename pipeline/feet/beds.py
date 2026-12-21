"""beds.py: where the beds and grates lie that roadwear.beds() would lay for the trees of SF_OUT/props -> beds.npy (six minutes)"""
import os, sys, json, numpy as np, shapely, pickle
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import OUT, TILE, CORE
import roadwear
o=roadwear.beds(); K=len(roadwear.RING)**2; C=[]
for (i,j),l in o.items():
    for m in l: C.append(np.asarray(m['position']).reshape(-1,K,3)[:,K//2][:,[0,2]]+np.array([i*TILE,j*TILE]))
C=np.concatenate(C); np.save('beds.npy',C); print('beds',len(C))
