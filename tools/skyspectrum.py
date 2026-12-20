"""
The colours of the sky model (src/core/atmosphere.ts), fitted to the spectrum.

The model works with three colours. Here the same model runs with 48 wavelengths, is turned into linear sRGB with the eye's curves (sun above the air = white),
and for each of the three colours the Rayleigh, ozone and haze numbers are looked for that come closest: light on the ground, zenith, towards and away from the sun,
the horizon below the sun, and the sun itself, from 5 degrees below the horizon to 60 above. Prints the numbers and how far they are off, in stops.
The haze is six times that of the cleanest air and thins out with the wavelength to the power of 1.2.
Run it: python skyspectrum.py (a minute). After a change: node tools/atmosphere.mjs.

Ozone cross sections and sunlight above the air: the tables in Eric Bruneton's precomputed atmospheric scattering (BSD); eye curves: Wyman, Sloan, Shirley 2013.
"""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
RB,RT,HR,HM=6360.,6460.,8.,1.2; H=np.sqrt(RT**2-RB**2); MS,ME,G=3.996e-3,4.44e-3,0.78
lam=np.arange(360,840,10)
OZ=np.array([1.18e-27,2.182e-28,2.818e-28,6.636e-28,1.527e-27,2.763e-27,5.52e-27,8.451e-27,1.582e-26,2.316e-26,3.669e-26,4.924e-26,7.752e-26,9.016e-26,1.48e-25,1.602e-25,2.139e-25,2.755e-25,3.091e-25,3.5e-25,4.266e-25,4.672e-25,4.398e-25,4.701e-25,5.019e-25,4.305e-25,3.74e-25,3.215e-25,2.662e-25,2.238e-25,1.852e-25,1.473e-25,1.209e-25,9.423e-26,7.455e-26,6.566e-26,5.105e-26,4.15e-26,4.228e-26,3.237e-26,2.451e-26,2.801e-26,2.534e-26,1.624e-26,1.465e-26,2.078e-26,1.383e-26,7.105e-27])*5.374e18*1e3
SUN=np.array([1.11776,1.14259,1.01249,1.14716,1.72765,1.73054,1.6887,1.61253,1.91198,2.03474,2.02042,2.02212,1.93377,1.95809,1.91686,1.8298,1.8685,1.8931,1.85149,1.8504,1.8341,1.8345,1.8147,1.78158,1.7533,1.6965,1.68194,1.64654,1.6048,1.52143,1.55622,1.5113,1.474,1.4482,1.41018,1.36775,1.34188,1.31429,1.28303,1.26758,1.2367,1.2082,1.18737,1.14683,1.12362,1.1058,1.07124,1.04992])
RAY=1.24062e-3*(lam/1000.)**-4
def g(l,m,a,b): return np.exp(-0.5*((l-m)/np.where(l<m,a,b))**2)
X=1.056*g(lam,599.8,37.9,31.)+.362*g(lam,442.,16.,26.7)-.065*g(lam,501.1,20.4,26.2)
Y=.821*g(lam,568.8,46.9,40.5)+.286*g(lam,530.9,16.3,31.1)
Z=1.217*g(lam,437.,11.8,36.)+.681*g(lam,459.,26.,13.8)
M=np.array([[3.2406,-1.5372,-.4986],[-.9689,1.8758,.0415],[.0557,-.2040,1.0570]])
W=(M@np.stack([X,Y,Z]))*SUN; W/=W.sum(1,keepdims=True)      # weights: spectral factor -> linear sRGB with the sun above the air = white
class Air:
    def __init__(s,ray,ozo,mie=1.):
        s.ray,s.ozo,s.mie,s.n=np.asarray(ray,float),np.asarray(ozo,float),mie,len(ray); s.trans(); s.multi()
    def med(s,h):
        h=np.asarray(h)[...,None]; r=np.exp(-h/HR); m=np.exp(-h/HM)*s.mie; o=np.maximum(0,1-np.abs(h-25)/15)
        return s.ray*r, MS*m, s.ray*r+ME*m+s.ozo*o
    def trans(s):
        TW,TH=256,64; rho=H*np.arange(TH)/(TH-1); r=np.sqrt(rho**2+RB**2)[:,None]; rho=rho[:,None]
        d=(RT-r)+(rho+H-(RT-r))*np.arange(TW)[None]/(TW-1); mu=np.where(d==0,1,np.clip((H*H-rho**2-d*d)/(2*r*np.where(d==0,1,d)),-1,1))
        od=0
        for i in range(40):
            t=d*(i+.5)/40; od=od+s.med(np.sqrt(r*r+t*t+2*r*mu*t)-RB)[2]*(d/40)[...,None]
        s.T=np.exp(-od)
    def bil(s,t,u,v):
        h,w=t.shape[:2]; x=np.minimum(w-2,np.floor(u)).astype(int); y=np.minimum(h-2,np.floor(v)).astype(int); a=(u-x)[...,None]; b=(v-y)[...,None]
        return (t[y,x]*(1-a)+t[y,x+1]*a)*(1-b)+(t[y+1,x]*(1-a)+t[y+1,x+1]*a)*b
    def sun(s,r,mu):
        hz=-np.sqrt(np.maximum(0,1-(RB/r)**2)); vis=np.clip((mu-hz+.0047)/.0094,0,1); rho=np.sqrt(np.maximum(0,r*r-RB*RB))
        d=np.maximum(0,-r*mu+np.sqrt(np.maximum(0,r*r*(mu*mu-1)+RT*RT)))
        return s.bil(s.T,np.clip((d-(RT-r))/(rho+H-(RT-r)),0,1)*255,np.clip(rho/H,0,1)*63)*vis[...,None]
    def multi(s):
        MWH=32; muS=(np.arange(32)/31*2-1)[None,:,None,None]; r=(RB+.001+(RT-RB-.002)*np.arange(32)/31)[:,None,None,None]; sS=np.sqrt(np.maximum(0,1-muS**2))
        th=np.arccos(1-2*(np.arange(8)+.5)/8)[None,None,:,None]; ph=(2*np.pi*(np.arange(8)+.5)/8)[None,None,None,:]
        dy=np.cos(th)*np.ones_like(ph); dx=np.sin(th)*np.cos(ph); dz=np.sin(th)*np.sin(ph)
        q=r*r*(dy*dy-1)+RB*RB; hit=np.where((q<0)|(dy>=0),-1,-r*dy-np.sqrt(np.maximum(q,0))); top=-r*dy+np.sqrt(np.maximum(0,r*r*(dy*dy-1)+RT*RT))
        tm=np.where(hit>0,hit,top); shp=np.broadcast(tm,muS).shape; tm=np.broadcast_to(tm,shp)
        L=np.zeros(shp+(s.n,)); F=np.zeros_like(L); T=np.ones_like(L); dt=(tm/20)[...,None]
        for k in range(20):
            t=tm/20*(k+.5); px,py,pz=dx*t,r+dy*t,dz*t; rr=np.sqrt(px**2+py**2+pz**2); mu=(px*sS+py*muS)/rr
            ry,m,e=s.med(rr-RB); ts=s.sun(rr,mu); sc=ry+m; st=np.exp(-e*dt); ie=(1-st)/e; L+=T*sc*ts*ie/(4*np.pi); F+=T*sc*ie; T=T*st
        px,py=dx*tm,r+dy*tm; mu=(px*sS+py*muS)/RB; g_=T*s.sun(np.full(shp,RB),mu)*np.maximum(0,mu)[...,None]*.25/np.pi; L+=np.where((hit>0)[...,None]*np.ones(shp+(1,),bool),g_,0)
        s.M=L.mean((2,3))/(1-F.mean((2,3)))
    def rad(s,d,sn,steps=32):
        d=np.asarray(d,float); r=RB+.12; mu=np.maximum(d[:,1],.002); tm=-r*mu+np.sqrt(np.maximum(0,r*r*(mu*mu-1)+RT*RT)); c=d@sn
        pr=3/(16*np.pi)*(1+c*c); pm=3/(8*np.pi)*((1-G*G)*(1+c*c))/((2+G*G)*(1+G*G-2*G*c)**1.5)
        T=np.ones((len(d),s.n)); L=np.zeros_like(T); prev=np.zeros(len(d))
        for i in range(steps):
            t1=tm*((i+1)/steps)**2; dt=(t1-prev)[:,None]; t=(t1+prev)/2; prev=t1; p=np.stack([d[:,0]*t,r+mu*t,d[:,2]*t],1); rr=np.linalg.norm(p,axis=1); ms=(p@sn)/rr
            ry,m,e=s.med(rr-RB); S=s.sun(rr,ms)*(ry*pr[:,None]+m*pm[:,None])+s.bil(s.M,np.clip(ms*.5+.5,0,1)*31,np.clip((rr-RB)/(RT-RB),0,1)*31)*(ry+m)
            st=np.exp(-e*dt); L+=T*S*(1-st)/e; T=T*st
        return L
N=96; y=1-(np.arange(N)+.5)/N; rr=np.sqrt(1-y*y); a=np.arange(N)*2.399963; DOME=np.stack([rr*np.cos(a),y,rr*np.sin(a)],1)
def show(air,to,el):
    sn=np.array([np.cos(el),np.sin(el),0]); P=np.array([[0,1,0],[.94,.34,0],[-.94,.34,0],[-.995,.1,0],[.995,.1,0]]); P/=np.linalg.norm(P,axis=1,keepdims=True)
    f=(lambda v:v@to.T) if to is not None else (lambda v:v)
    sky=f(air.rad(P,sn)); amb=(f(air.rad(DOME,sn))*y[:,None]*2).mean(0); s=f(air.sun(np.array([RB+.12]),np.array([np.sin(el)])))[0]
    return sky,amb,s
def make(k,al):
    f=(lam/550.)**-al
    class A(Air):
        def med(s,h):
            h=np.asarray(h)[...,None]; r=np.exp(-h/HR); m=np.exp(-h/HM)*k; o=np.maximum(0,1-np.abs(h-25)/15)
            return s.ray*r, MS*m*f, s.ray*r+ME*m*f+s.ozo*o
        def rad(s,d,sn,steps=32):
            d=np.asarray(d,float); r=RB+.12; mu=np.maximum(d[:,1],.002); tm=-r*mu+np.sqrt(np.maximum(0,r*r*(mu*mu-1)+RT*RT)); c=d@sn
            pr=3/(16*np.pi)*(1+c*c); pm=3/(8*np.pi)*((1-G*G)*(1+c*c))/((2+G*G)*(1+G*G-2*G*c)**1.5)
            T=np.ones((len(d),s.n)); L=np.zeros_like(T); prev=np.zeros(len(d))
            for i in range(steps):
                t1=tm*((i+1)/steps)**2; dt=(t1-prev)[:,None]; t=(t1+prev)/2; prev=t1; p=np.stack([d[:,0]*t,r+mu*t,d[:,2]*t],1); rr=np.linalg.norm(p,axis=1); ms=(p@sn)/rr
                ry,m,e=s.med(rr-RB); S=s.sun(rr,ms)*(ry*pr[:,None]+m*pm[:,None])+s.bil(s.M,np.clip(ms*.5+.5,0,1)*31,np.clip((rr-RB)/(RT-RB),0,1)*31)*(ry+m)
                st=np.exp(-e*dt); L+=T*S*(1-st)/e; T=T*st
            return L
    return A(RAY,OZ)
EL=[-5,-4,-3,-2,-1,0,1,2,4,7,12,20,35,60]; wt=np.array([2.,1.,1.,1.,1.,1.5])
class C(Air):
    def __init__(s,ray,ozo,k): s.k=k; super().__init__([ray],[ozo])
    def med(s,h):
        h=np.asarray(h)[...,None]; r=np.exp(-h/HR); m=np.exp(-h/HM)*s.k; o=np.maximum(0,1-np.abs(h-25)/15); return s.ray*r, MS*m, s.ray*r+ME*m+s.ozo*o
    rad=lambda s,d,sn,steps=32: type(TPL).rad(s,d,sn,steps)
TPL=make(6,1.2)
def goal():
    w=[]
    for e in EL: sky,amb,s=show(TPL,W,np.radians(e)); w.append(np.vstack([amb,sky[0],sky[1],sky[2],sky[4],s]))
    return np.array(w)
def one(c,p,want):
    a=C(*p); err=0; out=[]
    for i,e in enumerate(EL):
        sky,amb,s=show(a,None,np.radians(e)); v=np.concatenate([amb,sky[0],sky[1],sky[2],sky[4],s]); w=want[i,:,c]
        for k in range(6):
            if k==5 and (e<1 or w[k]<.02): out.append(np.nan); continue
            d=np.log2(max(v[k],1e-9)/max(w[k],1e-9)); out.append(d); err+=wt[k]*d*d
    return err,out
def job(a):
    c,want=a; p=np.log([(7.1e-3,2.5e-3,5.5),(14.26e-3,1.75e-3,6.),(32.35e-3,2e-5,7.)][c]); S=[p,p+[.1,0,0],p+[0,.2,0],p+[0,0,.2]]; f=[one(c,np.exp(x),want)[0] for x in S]
    for _ in range(70):
        o=np.argsort(f); S=[S[i] for i in o]; f=[f[i] for i in o]; m=sum(S[:3])/3; r=2*m-S[3]; fr=one(c,np.exp(r),want)[0]
        if fr<f[0]:
            x=3*m-2*S[3]; fx=one(c,np.exp(x),want)[0]; S[3],f[3]=(x,fx) if fx<fr else (r,fr)
        elif fr<f[2]: S[3],f[3]=r,fr
        else:
            x=.5*(m+S[3]); fx=one(c,np.exp(x),want)[0]
            if fx<f[3]: S[3],f[3]=x,fx
            else: S=[S[0]]+[S[0]+.5*(q-S[0]) for q in S[1:]]; f=[f[0]]+[one(c,np.exp(q),want)[0] for q in S[1:]]
    i=int(np.argmin(f)); return c,np.exp(S[i]),f[i],one(c,np.exp(S[i]),want)[1]
if __name__=="__main__":
    want=goal()
    with ProcessPoolExecutor(3) as ex: R=list(ex.map(job,[(c,want) for c in range(3)]))
    for c,p,f,out in R: print("RGB"[c],"ray %.4e ozone %.4e haze %.3f"%tuple(p),"error %.3f"%f)
    for i,e in enumerate(EL): print(e," | ".join(" ".join(f"{R[c][3][i*6+k]:+.2f}" for c in range(3)) for k in range(6)))
