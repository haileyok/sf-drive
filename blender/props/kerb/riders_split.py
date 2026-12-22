"""split.py <people folder> <out folder>: riders.json with the coarse form, the fine form and the clips of each look in files of their own, so that a visit fetches only what it sees"""
import json,sys,hashlib,os,shutil,numpy as np
src,out=sys.argv[1:3]; os.makedirs(out+'/ride',exist_ok=True); d=json.load(open(src+'/riders.json')); used=set()
def put(name,b):
    f=f"ride/{name}.{hashlib.sha256(b).hexdigest()[:10]}.bin"; open(f"{out}/{f}",'wb').write(b); return f
rows=np.fromfile(f"{src}/{d['moves']}",np.uint16).reshape(d['rows'],72*4)
for l in d['looks']:
    for k,(f,n) in enumerate(zip(l['forms'],('near','far'))):
        b=open(f"{src}/{f['file']}",'rb').read(); many=int(np.frombuffer(b,np.uint32,1)[0])
        c=b[8+f['corner']*16:8+(f['corner']+f['corners'])*16]; t=b[8+many*16+f['tri']*6:8+many*16+(f['tri']+f['tris'])*6]
        l['forms'][k]=dict(corner=0,corners=f['corners'],tri=0,tris=f['tris'],file=put(f"{l['name']}_{n}",np.array([f['corners'],f['tris']],np.uint32).tobytes()+c+t))
    own=[d['clips'][n] for n in l['clips'].values()]; a=min(c['first'] for c in own); b=max(c['first']+c['moments'] for c in own)
    l['moves']=dict(file=put(f"{l['name']}_moves",rows[a:b].tobytes()),first=a,rows=b-a)
for l in d['looks']:
    for s in ('pictures','far'): used.update(l[s].values())
for c in d.get('cloth',{}).values(): used.update(c.values())
for f in used: shutil.copy2(f"{src}/{f}",f"{out}/{f}")
json.dump(d,open(out+'/riders.json','w'))
print(len(os.listdir(out+'/ride')),'files',sum(os.path.getsize(f"{out}/ride/{f}") for f in os.listdir(out+'/ride'))/1e6,'MB')
