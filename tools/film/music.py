# music.py <out.wav>: 90 s at 96 beats a minute, made from nothing but sines and noise. A bar is 2.5 s.
import sys, numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
from scipy.io import wavfile
SR=48000; BAR=2.5; B=BAR/4; N=int(92*SR); rng=np.random.default_rng(7); mix={k:np.zeros((N,2)) for k in("pad","arp","bass","drum","lead","fx")}
f=lambda m:440*2**((m-69)/12)
def put(bus,t,x,pan=0,g=1.0):
    i=int(t*SR); x=x if x.ndim==2 else np.stack([x*np.cos((pan+1)*np.pi/4),x*np.sin((pan+1)*np.pi/4)],1); n=min(len(x),N-i)
    if n>0: mix[bus][i:i+n]+=x[:n]*g
def filt(x,fc,kind): return sosfilt(butter(2,fc,kind,fs=SR,output="sos"),x,axis=0)
def pluck(m,d=1.2,bright=1.0,g=1.0):
    t=np.arange(int(d*SR))/SR; x=np.zeros_like(t)
    for k in range(1,14): x+=np.sin(2*np.pi*f(m)*k*t*(1+0.0004*k*k)+k)*np.exp(-t*(2.3+k*1.15/bright))/k**.92
    x+=.35*np.sin(2*np.pi*f(m)*3.997*t+1.7*np.exp(-t*30)*np.sin(2*np.pi*f(m)*7*t))*np.exp(-t*9); return x*np.minimum(1,t/0.0015)*np.minimum(1,(d-t)/0.05)*g
def pad(notes,d,bright,att=0.7):
    t=np.arange(int((d+1.2)*SR))/SR; e=np.minimum(1,t/att)*np.minimum(1,np.maximum(0,d+1.2-t)/1.2); out=np.zeros((len(t),2))
    for m in notes:
        for det,p in((-0.07,-.8),(0.0,0),(0.06,.8),(0.11,.4)):
            x=np.zeros_like(t); ph=rng.uniform(0,6.28)
            for k in range(1,17): x+=np.sin(2*np.pi*f(m+det)*k*t+ph*k)*(1/k**.8)*np.exp(-k/(bright*1.9))*(1+0.25*np.sin(2*np.pi*0.13*t+k+p))
            out+=np.stack([x*np.cos((p+1)*np.pi/4),x*np.sin((p+1)*np.pi/4)],1)
    return out*e[:,None]*0.03
def lead(m,d,g=1):
    t=np.arange(int((d+.35)*SR))/SR; v=1+0.004*np.sin(2*np.pi*5.2*t)*np.minimum(1,t/.5); ph=2*np.pi*np.cumsum(f(m)*v)/SR
    x=sum(np.sin(ph*k)/k**1.15 for k in range(1,12)); return x*np.minimum(1,t/.05)*np.minimum(1,(d+.35-t)/.35)*g
def noise(d): return rng.standard_normal(int(d*SR))
kick=(lambda t:np.sin(2*np.pi*(46*t+(130/28)*(1-np.exp(-28*t))))*np.exp(-t*7.5)+0.25*np.exp(-t*220)*rng.standard_normal(len(t)))(np.arange(int(.5*SR))/SR)
clap=filt(noise(.35),(900,6500),"band")*(lambda t:np.exp(-t*17)+0.7*np.exp(-np.maximum(0,t-.012)*60)*(t>.012))(np.arange(int(.35*SR))/SR)
hat=filt(noise(.09),7500,"high")*np.exp(-np.arange(int(.09*SR))/SR*60); ohat=filt(noise(.3),6800,"high")*np.exp(-np.arange(int(.3*SR))/SR*13)
# G  A  Bm F#m | G  A  D  D : a warm one that keeps looking up
CH=[(43,[59,62,66,69]),(45,[61,64,69,71]),(47,[59,62,66,73]),(42,[57,61,64,69]),(43,[59,62,66,69]),(45,[61,64,66,71]),(38,[57,62,66,69]),(38,[57,61,66,69])]
for b in range(36):
    root,ch=CH[b%8]; t0=b*BAR; full=16<=b<24; mid=24<=b<31; end=b>=31
    put("pad",t0,pad(ch+([root+12] if not end else [root+12,root]),BAR,1.3+min(b,14)*0.13+(1.6 if full else .8 if mid else 0),0.9 if b<4 else .25),g=1.0 if b<16 else .9)
    if b>=2 and not (b>=34):                      # broken chords, sixteenths once it has started
        step=.5 if b<4 or end else .25; seq=[ch[0],ch[2],ch[1],ch[3],ch[2]+12,ch[1],ch[3],ch[0]+12]
        for i in range(int(4/step)):
            if b==15 and i*step>=3: break
            if b<4 and i%2: continue
            m=seq[(i*3+b)%8]+(12 if b>=8 and i%4==3 else 0); put("arp",t0+i*step*B,pluck(m,1.1,.8+min(b,16)*.05+(.5 if full else 0)),pan=.65*np.sin(i*1.9+b),g=(.075 if b<4 else .105)*(1 if i%4==0 else .72)*(.7 if end else 1))
    if b>=6 and not end:
        hits=[0,1.5,2.5,3] if not (full or mid) else [0,.75,1.5,2,2.75,3.5]
        for h in hits:
            if b==15 and h>=3: continue
            d=.42 if (full or mid) else .55; t=np.arange(int(d*SR))/SR; m=root-(12 if root>42 else 0)+(12 if h in(1.5,2.75) and full else 0); w=2*np.pi*f(m)*t
            put("bass",t0+h*B,np.tanh(1.6*(np.sin(w)+.35*np.sin(2*w)*np.exp(-t*5)+.18*np.sin(3*w)*np.exp(-t*9)))*np.minimum(1,t/.004)*np.minimum(1,(d-t)/.06),g=.19 if full else .14)
    for q in range(4):
        if 8<=b<15 and q in(0,2): put("drum",t0+q*B,kick,g=.34)
        if (full or mid): put("drum",t0+q*B,kick,g=.62 if full else .45)
        if (full or mid or 12<=b<15) and q in(1,3): put("drum",t0+q*B,clap,g=.3 if full else .17)
    if (full or mid or 12<=b<15):
        for i in range(16):
            if i%4==2: put("drum",t0+i*B/4,ohat,pan=.2,g=.11 if full else .07)
            elif rng.random()<(.9 if full else .55): put("drum",t0+i*B/4+(.012 if i%2 else 0),hat,pan=-.25+.5*(i%3)/2,g=rng.uniform(.06,.115)*(1 if full else .7))
    if b in(14,): put("drum",t0+3.5*B,clap,g=.1)
MEL={16:[(0,78,1.5),(1.5,76,.5),(2,74,2)],17:[(0,73,1.5),(1.5,74,.5),(2,76,2)],18:[(0,78,1),(1,81,1),(2,78,1),(3,76,1)],19:[(0,73,3)],20:[(0,78,1.5),(1.5,76,.5),(2,74,1),(3,78,1)],21:[(0,76,1.5),(1.5,78,.5),(2,81,2)],22:[(0,83,1.5),(1.5,81,.5),(2,78,2)],23:[(0,76,1),(1,74,3)],
 26:[(0,78,3)],27:[(0,76,2),(2,73,2)],28:[(0,74,3)],29:[(0,76,2),(2,78,2)],30:[(0,81,4)],32:[(0,78,3)],33:[(0,76,2),(2,74,2)],34:[(0,74,6)]}
for b,ns in MEL.items():
    for s,m,d in ns: put("lead",b*BAR+s*B,lead(m,d*B),pan=.1,g=.05 if b<24 else .035); put("lead",b*BAR+s*B,lead(m-12,d*B),pan=-.2,g=.025)
# fog horn, riser, the hit, a last swell
def horn(t0,m,d,g):
    t=np.arange(int(d*SR))/SR; x=sum(np.sin(2*np.pi*f(m)*k*t+.3*np.sin(2*np.pi*4*t))/k**1.5 for k in range(1,9)); put("fx",t0,filt(x,520,"low")*np.minimum(1,t/.35)*np.minimum(1,(d-t)/.7),pan=-.45,g=g)
horn(1.4,38,2.3,.09); horn(6.4,38,1.0,.06); horn(7.6,33,1.9,.07); horn(80.5,38,2.4,.05)
n=noise(5); t=np.arange(len(n))/SR; r=np.zeros(len(n)); 
for i in range(20): a=int(i*.25*SR); w=n[a:a+int(.25*SR)]; r[a:a+len(w)]=filt(w,(300+i*330,1200+i*620),"band")
put("fx",35,r*(t/5)**2.4*(t<4.62),g=.22); s=np.arange(int(4.6*SR))/SR; put("fx",35,np.sin(2*np.pi*np.cumsum(220*2**(s/4.6*2))/SR)*(s/4.6)**3,g=.03)
t=np.arange(int(3.5*SR))/SR; put("fx",40,np.sin(2*np.pi*(38*t+(60/9)*(1-np.exp(-9*t))))*np.exp(-t*1.7),g=.5); put("fx",40,filt(noise(3.5),2500,"high")*np.exp(-t*2.6),g=.07)
put("fx",60,filt(noise(3),3000,"high")*np.exp(-np.arange(3*SR)/SR*2.8),g=.045); put("fx",77.5,filt(noise(3),3000,"high")*np.exp(-np.arange(3*SR)/SR*2),g=.035)
for i in range(3): put("fx",32.5+i*2.5,filt(noise(1.2),4000,"high")*np.exp(-np.arange(int(1.2*SR))/SR*6),pan=[-.7,0,.7][i],g=.05)
# room, echoes, and the pads give way to the kick
def ir(d,k,hp): x=rng.standard_normal((int(d*SR),2))*np.exp(-np.arange(int(d*SR))/SR*k)[:,None]; x=filt(filt(x,hp,"high"),7000,"low"); return x/np.sqrt((x**2).sum(0))
HALL,ROOM=ir(4.2,1.5,220),ir(1.1,5,300); wet=lambda x,h:np.stack([fftconvolve(x[:,c],h[:,c])[:N] for c in(0,1)],1)
d=int(.75*B*SR); e=np.zeros_like(mix["arp"]); 
for i in range(1,6): e[d*i:]+=(mix["arp"][:-d*i][:, ::-1] if i%2 else mix["arp"][:-d*i])*.5**i
arp=mix["arp"]+e*.75; duck=np.ones(N); t=np.arange(N)/SR
for b in range(8,31):
    if b==15: continue
    for q in range(4):
        if b<16 and q%2: continue
        a=int((b*BAR+q*B)*SR); m=int(.42*SR); u=np.arange(m)/m; duck[a:a+m]=np.minimum(duck[a:a+m],1-(.62 if 16<=b<24 else .35)*(1-u)**1.6)
D=duck[:,None]; out=mix["pad"]*D*1.15+wet(mix["pad"],HALL)*D*.5+arp*(.35+.65*D)+wet(arp,HALL)*.42+mix["bass"]*(.3+.7*D)+mix["drum"]+wet(mix["drum"],ROOM)*.1+mix["lead"]*(.5+.5*D)+wet(mix["lead"],HALL)*.6+mix["fx"]+wet(mix["fx"],HALL)*.4
out=filt(out,30,"high"); air=filt(out,2600,"high"); mids=filt(out,(700,2600),"band"); out=out+air*1.5+mids*.7-filt(out,95,"low")*.28; g=np.ones(N); g*=np.minimum(1,t/1.2); g*=np.clip((90-t)/5.5,0,1)**1.3; out*=g[:,None]; out/=np.percentile(np.abs(out),99.9); out=np.tanh(out*1.05)*.89
wavfile.write(sys.argv[1],SR,(out[:90*SR]*32767).astype(np.int16)); 
for b in range(0,36,4): x=out[int(b*BAR*SR):int((b+4)*BAR*SR)]; print("bars",b,"rms %.1f dB"%(20*np.log10(np.sqrt((x**2).mean())+1e-9)))
