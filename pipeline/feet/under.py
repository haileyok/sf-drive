"""under.py <list.json>: what the ground is under each of them, as it is drawn -> <list>_c.json"""
import os, sys, json, numpy as np, shapely, pickle
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import items_ground
from common import WORK
B=json.load(open(sys.argv[1])); P=np.array([(b[1],b[2]) for b in B])
c=items_ground.code(P); N=items_ground.NAMES; print(Counter(N[k] for k in c))
F=pickle.loads((WORK/'surfaces.pkl').read_bytes())['faces']; T=shapely.STRtree([f[2] for f in F]); a,b=T.query(shapely.points(P),predicate='intersects'); print(Counter(F[k][3] for k in b), 'in no face', len(P)-len(set(a)))
Y=pickle.load(open(WORK/'ground_yards_plan.pkl','rb'))["faces"]; TY=shapely.STRtree([y['poly'] for y in Y]); a2,b2=TY.query(shapely.points(P),predicate='intersects'); print('in yard faces',len(set(a2)),Counter(Y[k]['name'] for k in b2)); print({k:str(v)[:80] for k,v in Y[0].items()})
bk=[q[0] for q in pickle.load(open(WORK/'ground_lot_banks.pkl','rb'))]; print('in banks',len(set(shapely.STRtree(bk).query(shapely.points(P),predicate='intersects')[0])))
json.dump([(*b[:3],N[k],b[4],b[5],b[3]) for b,k in zip(B,c)],open(sys.argv[1].replace('.json','_c.json'),'w'))
