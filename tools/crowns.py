"""crowns.py <folder> <time> <form> <form>... [-k]: the crowns of tools/crowns.mjs, each form against the first: brightness, saturation, contrast (large and fine), linear colour, percentiles; by how the sun stands, -k per kind"""
import sys,json,os,math; import numpy as np; from PIL import Image; from scipy.ndimage import gaussian_filter as G; from collections import defaultdict
D,t,*F=sys.argv[1:]; KIND="-k" in F; F=[f for f in F if f!="-k"]; Y=np.array([.2126,.7152,.0722]); yaws=[int(y) for y in os.environ.get("YAWS","0,90,180,270").split(",")]
SUN={"low":math.radians(238),"noon":math.radians(185)}.get(t,0)   # where the sun stands (azimuth as seen from the middle), about
L=lambda p: np.asarray(Image.open(p).convert("RGB")).astype(float)/255
lin=lambda x: np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4); R=defaultdict(list)
def one(a,m):
    y=a@Y; hi=a.max(-1); lo=a.min(-1); fine=y-G(y,2.5); l=lin(a)[m]; c=l.mean(0)
    return np.array([y[m].mean()*255, ((hi-lo)/np.maximum(hi,1e-3))[m].mean(), y[m].std()/y[m].mean(), fine[m].std()/y[m].mean(), *(c*100), *np.percentile(y[m]*255,[20,50,80,95])])
for yaw in yaws:
    try: N=L(f"{D}/{t}{yaw}_none.png"); I={f:L(f"{D}/{t}{yaw}_{f}.png") for f in F}
    except FileNotFoundError as e: print("missing",e.filename); continue
    M={f:np.abs(I[f]-N).max(-1)>.06 for f in F}
    for key,d,x,top,b,r,az in json.load(open(f"{D}/{t}{yaw}.json")):
        if d>400 or x-r<0 or x+r>N.shape[1]: continue
        s=np.s_[max(0,top):b, max(0,x-r):x+r]; m=np.ones(N[s].shape[:2],bool)
        for f in F: m&=M[f][s]
        if m.sum()<200: continue
        q=[one(I[f][s],m) for f in F]+[[M[f][s].mean() for f in F]]; w=m.sum(); a=abs((az-SUN+math.pi)%(2*math.pi)-math.pi)
        R["all"].append((w,q)); R["1 back lit" if a<.9 else "3 front lit" if a>2.24 else "2 side lit"].append((w,q))
        if KIND: R[key.split(".")[0]].append((w,q))
print(f"{'':20s} n   "+"  | ".join(f"{f:62s}" for f in F))
for k in sorted(R):
    w=np.array([a for a,_ in R[k]],float); w=np.ones_like(w); o=[]
    base=None
    for i,f in enumerate(F):
        q=(np.array([z[i] for _,z in R[k]])*w[:,None]).sum(0)/w.sum(); base=q if i==0 else base; c=(np.array([z[-1][i] for _,z in R[k]])*w).sum()/w.sum()
        o.append("y%3.0f s%.2f c%.2f f%.2f rgb %.1f %.1f %.1f p %3.0f %3.0f %3.0f %3.0f cov %.2f"%(*q,c) if i==0 else "y%+3.0f s%+3.0f c%+3.0f f%+3.0f rgb %+3.0f %+3.0f %+3.0f p %+3.0f %+3.0f %+3.0f %+3.0f%% cov %.2f"%(*((q/base-1)*100),c))
    print(f"{k:20s}{len(w):3d}  "+" | ".join(o))
