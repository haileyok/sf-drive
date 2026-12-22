# comp.py <clips> <out.mp4> <music.wav> [--draft]: cuts the film. Everything lies on the bars of the music (2.5 s); 36 pieces are made side by side and put together.
import sys, subprocess, os, numpy as np
from functools import lru_cache
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont, ImageFilter
C,OUT,MUS=sys.argv[1:4]; W,H,FPS=1920,1080,60; F=os.environ.get("SF_FONTS","raw/fonts")+"/"; ORANGE=(255,122,60)
font=lru_cache(None)(lambda n,s:ImageFont.truetype(F+{"u2":"unbounded/files/unbounded-latin-200-normal.woff","u3":"unbounded/files/unbounded-latin-300-normal.woff","u7":"unbounded/files/unbounded-latin-700-normal.woff","serif":"instrument-serif/files/instrument-serif-latin-400-normal.woff","mono":"ibm-plex-mono/files/ibm-plex-mono-latin-400-normal.woff","mono3":"ibm-plex-mono/files/ibm-plex-mono-latin-300-normal.woff"}[n],s))
def ease(u): u=min(1,max(0,u)); return u*u*u*(u*(u*6-15)+10)
def out3(u): u=min(1,max(0,u)); return 1-(1-u)**3
# clip, from, to (seconds of the film), where in the clip it begins, seconds it fades in over the one before
CUTS=[("sutro",0,10,0,0),("twinfog",10,17.5,.0,.7),("alamo",17.5,25,.2,.5),("daynight",25,32.5,.2,0),("TRI",32.5,40,0,0),("chase",40,45,.2,0),("flank",45,47.5,.2,0),("castro",47.5,52.5,.2,0),("passby",52.5,55,.25,0),("hill",55,60,.2,0),("orbit",60,67.5,.1,0),("bridge",67.5,72.5,.1,.5),("barber",72.5,77.5,.1,0),("finale",77.5,90,.2,.6)]
geo=lambda x,z:f"{37.77833+z/111000:.4f}° N   {122.41612-x/87990:.4f}° W"
LABEL=[(11,16.9,"Twin Peaks",geo(-2700,-2600),"5:36 PM"),(18.3,24.5,"Alamo Square",geo(-1564,-252),"5:18 PM"),(40.6,44.7,"Columbus Avenue",geo(797,2193),"6:42 PM"),(47.8,52.2,"Castro Street",geo(-1655,-1760),"7:00 PM"),(52.65,54.8,"Steiner Street",geo(-1490,-230),"5:06 PM"),(55.3,59.6,"California Street",geo(600,1526),"5:45 PM"),(61,66.9,"Financial District",geo(1330,1500),"6:24 PM"),(68.2,72.2,"Bay Bridge",geo(2110,1772),"6:24 PM"),(73,77.2,"Pine & Fillmore",geo(-1541,1058),"8:30 PM")]
class Clip:
    def __init__(s,name,at,w=W,h=H): s.w,s.h=w,h; s.last=None; s.name,s.at=name,at; s.p=subprocess.Popen(["ffmpeg","-loglevel","error","-ss",f"{at:.5f}","-i",f"{C}/{name}.mp4","-f","rawvideo","-pix_fmt","rgb24","-"],stdout=subprocess.PIPE,bufsize=w*h*3)
    def next(s):
        b=s.p.stdout.read(s.w*s.h*3)
        if len(b)==s.w*s.h*3: s.last=np.frombuffer(b,np.uint8).reshape(s.h,s.w,3)
        elif s.last is None:                                  # asked for beyond its end: its last picture stands
            q=subprocess.run(["ffmpeg","-loglevel","error","-sseof","-0.4","-i",f"{C}/{s.name}.mp4","-f","rawvideo","-pix_fmt","rgb24","-"],stdout=subprocess.PIPE).stdout; n=s.w*s.h*3; s.last=np.frombuffer(q[(len(q)//n-1)*n:][:n],np.uint8).reshape(s.h,s.w,3)
        return s.last
    def close(s): s.p.kill(); s.p.stdout.close(); s.p.wait()
def text(d,xy,t,f,fill,track=0,anchor="ls"):
    if anchor[0]!="l": w=sum(f.getlength(c)+track for c in t)-track; xy=(xy[0]-(w/2 if anchor[0]=="m" else w),xy[1])
    x=xy[0]
    for c in t: d.text((x,xy[1]),c,font=f,fill=fill,anchor="ls"); x+=f.getlength(c)+track
    return x
def over(img,layer,a=1.0,shadow=True):
    box=layer.getbbox()
    if not box: return img
    box=(max(0,box[0]-24),max(0,box[1]-24),min(W,box[2]+24),min(H,box[3]+24)); l=layer.crop(box); x0,y0,x1,y1=box; part=img[y0:y1,x0:x1].astype(np.float32)
    if shadow: s=np.asarray(l.split()[3].filter(ImageFilter.GaussianBlur(9)),np.float32)[...,None]/255*a*.55; part*=1-s
    r=np.asarray(l,np.float32); k=r[...,3:]/255*a; img[y0:y1,x0:x1]=(part*(1-k)+r[...,:3]*k).clip(0,255).astype(np.uint8); return img
def label(img,T,t0,t1,name,where,when,bar):
    if not t0<=T<=t1: return img
    a=min(1,(t1-T)/.45); u=out3((T-t0)/.7); v=out3((T-t0-.18)/.7); l=Image.new("RGBA",(W,H)); d=ImageDraw.Draw(l); x,y=96,H-int(bar)-62
    d.rectangle((x,y-92*u,x+3,y),fill=ORANGE+(255,)); q=Image.new("RGBA",(W,H)); e=ImageDraw.Draw(q)
    e.text((x+24,y-36+44*(1-u)),name,font=font("serif",66),fill=(255,255,255,255),anchor="ls"); q.paste((0,0,0,0),(0,y-24,W,H)); l.alpha_composite(q)
    text(d,(x+26,y-2),where+"   "+when,font("mono",23),(255,255,255,int(235*v)),1.0); return over(img,l,a)
def title(img,a,track,y=H//2,small=None,sub=0.,glow=0):
    l=Image.new("RGBA",(W,H)); d=ImageDraw.Draw(l); f=font("u3",118); text(d,(W/2,y+42),"SF DRIVE",f,(255,255,255,255),track,"ms")
    img=over(img,l,a)
    if small: l=Image.new("RGBA",(W,H)); d=ImageDraw.Draw(l); text(d,(W/2,y+118),small,font("serif",46),(255,255,255,255),.4,"ms"); img=over(img,l,sub)
    return img
VIG=(1-.16*np.clip(np.hypot((np.arange(W)-W/2)/(W/2),((np.arange(H)-H/2)/(H/2))[:,None])-.55,0,1)**1.5)[...,None].astype(np.float32)
def bars(T):                                                # height of the black above and below
    wide=138
    if T<3.4: return H/2-3-(H/2-3-wide)*ease((T-.25)/3.1)
    if T<40: return wide
    if T<40.5: return wide*(1-out3((T-40)/.5))
    if T<59.2: return 0
    if T<60.4: return wide*ease((T-59.2)/1.2)
    if T<86.6: return wide
    return wide+(H/2-wide)*ease((T-86.6)/3)
def piece(k):
    try: return piece_(k)
    except Exception as x: import traceback; print('PIECE',k,'FAILED',traceback.format_exc()[-600:],flush=True); return None
def piece_(k):
    a,b=k*2.5,(k+1)*2.5; o=f"{OUT}.{k:02d}.mp4"; e=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-","-c:v","libx264","-preset","fast","-crf","8","-pix_fmt","yuv420p","-vf","scale=out_color_matrix=bt709:out_range=tv","-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709",o],stdin=subprocess.PIPE)
    clips={}
    def shot(n,at,w=W,h=H):
        if n not in clips: clips[n]=Clip(n,max(0,at),w,h)
        return clips[n].next()
    for i in range(int(round(a*FPS)),int(round(b*FPS))):
        T=i/FPS; c=next(c for c in CUTS if c[1]<=T<c[2]); n,t0,t1,s0,fade=c; t=T-t0; B=bars(T)
        if n=="TRI":
            bg=clips.get("_bg")
            if bg is None:
                q=Clip("daynight",7.65); f=q.next().copy(); q.close(); bg=clips["_bg"]=np.asarray(Image.fromarray(f).filter(ImageFilter.GaussianBlur(14)),np.float32)*.34
            img=(np.asarray(clips["_raw"]) if 0 else bg).copy(); w=560; gap=36; x0=(W-3*w-2*gap)//2; top,bot=170,H-170; l=Image.new("RGBA",(W,H)); d=ImageDraw.Draw(l)
            for j,(m,cap) in enumerate((("tri_castro","Castro"),("tri_dolores","Mission Dolores"),("tri_pagoda","Japantown"))):
                tj=t-j*2.5
                if tj<0: continue
                f=shot(m,tj+.2,640,1080); u=out3(tj/.75); hh=bot-top; y0=top+int((1-u)*(H-top)) if j%2==0 else top-int((1-u)*(bot)); src=f[(1080-hh)//2:(1080-hh)//2+hh,(640-w)//2:(640-w)//2+w]; X=x0+j*(w+gap)
                ya,yb=max(0,y0),min(H,y0+hh)
                if yb>ya: img[ya:yb,X:X+w]=src[ya-y0:yb-y0]
                v=out3((tj-.5)/.6); d.rectangle((X+26,y0+hh-34,X+26+int(44*v),y0+hh-32),fill=ORANGE+(255,)); d.text((X+26,y0+hh-50),cap,font=font("serif",50),fill=(255,255,255,int(255*v)),anchor="ls")
            img=img.clip(0,255).astype(np.uint8); img=over(img,l)
            g=1-ease((T-39.35)/.35); img=(img*g).astype(np.uint8) if g<1 else img
        else:
            img=shot(n,t+s0).astype(np.float32)
            if fade and t<fade:
                p=CUTS[CUTS.index(c)-1]; old=shot(p[0],T-p[1]+p[3]); u=ease(t/fade); img=old*(1-u)+img*u
            img=img*VIG
            if n=="daynight": u=(t+s0)/8; k=1-.25*np.exp(-((u-.62)/.2)**2); img=255*(img/255)**(1+.35*(1-k))*k**.55
            if n=="hill": img=255*(img/255)**.76
            if n in("bridge","castro"): img=255*(img/255)**.88
            if n=="finale": k=ease((t-3)/6); img=255*(1-(1-np.clip(img/255,0,1))**(1+.55*k))
            if n=="barber": img*=min(1,.0+t/.25)
            img=img.clip(0,255).astype(np.uint8)
            if n=="sutro" and T>=2.6: img=title(img,min(1,(T-2.6)/1.6)*min(1,max(0,(9.0-T)/.9)),46-20*out3((T-2.6)/5.5),H//2+150 if 0 else H//2+190)
            if n=="daynight":
                u=max(0,t+s0)/8; h=16.6+u*3 if u<.25 else 17.35+(u-.25)*2.9 if u<.75 else 18.8+(u-.75)*4.4; m=int(h*60); l=Image.new("RGBA",(W,H)); d=ImageDraw.Draw(l); y=H-138-58; v=out3((t-.1)/.6); d.rectangle((96,y-92*v,99,y),fill=ORANGE+(255,)); q=min(1,t/.4)
                x=text(d,(120,y-28),f"{(m//60-1)%12+1}:{m%60:02d}",font("u2",70),(255,255,255,int(255*q)),2); text(d,(x+14,y-28),"PM",font("mono",26),(255,255,255,int(230*q)),1); text(d,(122,y-1),"Steiner Street   three hours in seven seconds",font("mono",23),(255,255,255,int(225*q)),1.1); img=over(img,l,min(1,max(0,(32.4-T)/.3)))
            for q in LABEL: img=label(img,T,*q,B)
            if n=="finale" and T>82.6: img=title(img,min(1,(T-82.6)/1.5),26+22*(1-out3((T-82.6)/4)),H//2-248,"San Francisco, in your browser",min(1,max(0,(T-83.8)/1.2)))
        if T>87: img=(img*(1-ease((T-87)/2.3))).astype(np.uint8)
        if B>0:
            q=int(B); img=img if img.flags.writeable else img.copy(); img[:q]=0; img[H-q:]=0; r=B-q; img[q]=(img[q]*(1-r)).astype(np.uint8); img[H-q-1]=(img[H-q-1]*(1-r)).astype(np.uint8)
        if 83.5<T: l=Image.new("RGBA",(W,H)); text(ImageDraw.Draw(l),(W/2,H-60),"Map data © OpenStreetMap contributors · City and County of San Francisco · USGS · USDA",font("mono",17),(255,255,255,190),.6,"ms"); img=over(img,l,min(1,(T-83.5)/1)*min(1,max(0,(89.6-T)/.6)),False)
        e.stdin.write(img.tobytes())
    e.stdin.close(); e.wait(); [c.close() for c in clips.values() if isinstance(c,Clip)]; return o
if __name__=="__main__":
    a=sys.argv[4] if len(sys.argv)>4 else "all"; ks=[] if a=="join" else list(range(36)) if a=="all" else [int(x) for x in a.split(",")]
    if ks:
        with Pool(14) as p: fs=p.map(piece,ks,chunksize=1)
        print("made",len([f for f in fs if f]),"of",len(ks))
        if a!="all": sys.exit()
    fs=[f"{OUT}.{k:02d}.mp4" for k in range(36)]; assert all(os.path.exists(f) for f in fs)
    open(OUT+".txt","w").write("".join(f"file '{os.path.abspath(f)}'\n" for f in fs))
    subprocess.run(["ffmpeg","-y","-loglevel","error","-f","concat","-safe","0","-i",OUT+".txt","-i",MUS,"-map","0:v","-map","1:a","-c:v","libx264","-preset","medium","-crf","18","-maxrate","26M","-bufsize","52M","-pix_fmt","yuv420p","-color_primaries","bt709","-color_trc","bt709","-colorspace","bt709","-af","loudnorm=I=-14:TP=-1.2:LRA=11","-ar","48000","-c:a","aac","-b:a","256k","-movflags","+faststart","-t","90",OUT],check=True)
    print(OUT,os.path.getsize(OUT)//1000000,"MB")
