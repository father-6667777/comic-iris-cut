"""CS2 · Ink and iris. From the project folder run python -B v4/film.py."""
from pathlib import Path
import argparse
import json
import math
import sys
import subprocess
import tempfile
import cv2
import numpy as np
import imageio_ffmpeg

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from render import over, labels, export, reveal, rush
from globe import globe_frame, paper_frame
from soundtrack import render_audio
from motion import camera, ease, CUTS
from eyes import Eye

FACES=(
 ('ZywOo',393.48,570.27,689.46,566.31,31.87,32.62),
 ('donk',379.86,579.28,702.93,577.68,31.91,31.91),
 ('m0NESY',351.45,673.80,691.37,665.37,33.59,34.09),
 ('KSCERATO',316.38,631.32,706.09,597.84,38.24,42.21),
 ('molodoy',368.07,723.64,728.06,723.07,36.32,36.57),
)
RIMS={0:((861.,524.), (715.,494.)),3:((896.,494.),(710.,458.)),
      4:((929.,715.), (806.,658.))}

def read(path):
    img=cv2.imdecode(np.fromfile(path,np.uint8),1)
    if img is None:
        raise ValueError(str(path))
    return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

class Head:
    def __init__(self,i,lids):
        who,lx,ly,rx,ry,lr,rr=FACES[i]
        self.i=i
        self.albedo=read(ROOT/'comic-review'/f'{i+1:02d}-{who}.png')
        assert self.albedo.shape[:2]==(1448,1086)
        self.eyes=[Eye(i,lids[who][0],(lx,ly),lr,False),Eye(i,lids[who][1],(rx,ry),rr,True)]
        self.left,self.right=[eye.pos for eye in self.eyes]
        self.mid=(self.left+self.right)*.5
        self.span=math.hypot(rx-lx,ry-ly)
        self.ca,self.sa=(self.right-self.left)/self.span
        # Model the bridge, cheeks, temples, eye sockets and lenses in units
        # of interpupillary distance. Raster artwork supplies the surface colour.
        y,x=np.mgrid[:1448:2,:1086:2].astype(np.float32)
        x,y=(x-self.mid[0])/self.span,(y-self.mid[1])/self.span
        u,v=self.ca*x+self.sa*y,self.ca*y-self.sa*x
        def bell(a,b): return np.exp(-a*a-b*b)
        z=.75*np.sqrt(np.clip(1.-(u/1.48)**2-((v-.17)/2.15)**2,0.,1.))
        z+=.34*bell(u/.225,(v-.50)/.37)+.095*bell(u/.15,(v-.13)/.52)
        z+=.145*bell(u/.59,(v-1.03)/.42)+.075*bell(u/.48,(v-1.52)/.33)
        z+=.105*bell((np.abs(u)-.66)/.39,(v-.38)/.31)
        z+=.09*bell((np.abs(u)-.47)/.45,(v+.26)/.165)
        z-=.113*bell((np.abs(u)-.5)/.34,v/.214)
        z+=.076*bell(u/.84,(v+1.13)/.49)
        if i in (0,3,4):
            # Frames sit in front of the eyes, with the rims on a common plane.
            frame=np.exp(-((np.abs(u)-.53)/.55)**8-((v-.034)/.415)**8)
            rim=np.clip(frame*1.27,0,1)*np.clip((((np.abs(u)-.50)/.31)**2+(v/.178)**2-.76)*1.4,0,1)
            z=z+(.85-.057*u*u-z)*rim
        self.depth=cv2.GaussianBlur(z,(11,11),2.).astype(np.float32)

    def project(self,film,m):
        # Inverse camera projection. Locate the depth intersection twice, then
        # trace both eyes in the same coordinate system as the surrounding face.
        w,h=film.w,film.h
        roll=math.atan2(self.sa,self.ca)-m.roll
        co,si=math.cos(roll),math.sin(roll)
        shift=self.eyes[1].r*np.float32(m.gaze)
        pivot=self.right+shift
        scale=m.span*w/self.span
        dx,dy=(film.gx-m.ax*w)/scale,(film.gy-m.ay*h)/scale
        px=co*dx-si*dy
        py=si*dx+co*dy
        sx,sy=pivot[0]+px,pivot[1]+py
        tx,ty=math.tan(m.yaw)*self.span,math.tan(m.pitch)*self.span
        h0=cv2.getRectSubPix(self.depth,(1,1),(float(pivot[0]/2),float(pivot[1]/2)))[0,0]
        if abs(tx)+abs(ty)>.02:
            for j in range(2):
                z=cv2.remap(self.depth,sx*.5,sy*.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)-h0
                sx=pivot[0]+px*(1.-z*.063)-tx*z
                sy=pivot[1]+py*(1.-z*.063)-ty*z
        uv=cv2.resize(cv2.merge([sx,sy]),(w,h),interpolation=cv2.INTER_LINEAR)
        img=cv2.remap(self.albedo,uv,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=(8,8,9))
        eye=(w*m.ax,h*m.ay)
        far=(eye[0]-math.cos(m.roll)*m.span*w,eye[1]-math.sin(m.roll)*m.span*w)
        for j,loc in enumerate([far,eye]):
            self.eyes[j].composite(img,uv,loc,scale,m.gaze,m.blink,m.pressure,m.hit,m.n,m.roll)
        if self.i in RIMS and 61<=m.n<295:
            # Reflections on solid glass follow the frame, independent of gaze.
            for j,(a,b) in enumerate(RIMS[self.i]):
                delta=m.t-(4.35 if j else 1.42)
                power=math.exp(-.5*(delta/(1.18 if j else 1.48))**2)
                if power<.035: continue
                rx,ry=a-pivot[0],b-pivot[1]
                x=eye[0]+scale*(co*rx+si*ry)
                y=eye[1]+scale*(co*ry-si*rx)
                for _ in range(2):
                    xx,yy=int(round(x)),int(round(y))
                    if not (0<=xx<w and 0<=yy<h): break
                    rx,ry=a-uv[yy,xx,0],b-uv[yy,xx,1]
                    x=xx+scale*(co*rx+si*ry)
                    y=yy+scale*(co*ry-si*rx)
                spark(img,(x,y),w*(.085 if j else .131),-.45+.085*delta+.19*j,
                      power*(.81 if j else 1.04),power*.21)
        return img,eye,far,scale

def spark(im,xy,r,theta,amplitude,glow=0.,rgb=(1.,1.,1.)):
    if amplitude<.003 and glow<.003:
        return
    x0,y0=xy
    h,w=im.shape[:2]
    xa=max(0,int(x0-r));xb=min(w,int(x0+r+1))
    ya=max(0,int(y0-r));yb=min(h,int(y0+r+1))
    if xb<=xa or yb<=ya: return
    y,x=np.mgrid[ya:yb,xa:xb].astype(np.float32)
    x,y=(x-x0)/r,(y-y0)/r
    c,s=math.cos(theta),math.sin(theta)
    a=x*c+y*s; b=y*c-x*s
    d=a*a+b*b
    line=np.exp(-1540.*a*a-6.8*b*b)+np.exp(-1770.*b*b-5.85*a*a)
    light=glow*(.7*np.exp(-5.7*d)+.95*np.exp(-55.*d))
    light+=amplitude*(line+.27*np.exp(-60*d)+.66*np.exp(-608*d))
    area=im[ya:yb,xa:xb]
    area[:]=np.clip(area+(255.-area)*light[...,None]*np.float32(rgb),0,255).astype(np.uint8)

class Film:
    def __init__(self,width):
        self.w,self.h=w,h=width,width*4//3
        self.paper=paper_frame(w,h)
        lids=json.loads((HERE/'eyelids.json').read_text(encoding='utf-8-sig'))
        self.faces=[Head(i,lids) for i in range(5)]
        self.whole=read(HERE/'ZywOo-full-ink.png')
        self.labels=[labels(w,face[0],f'{i+1:02d}') for i,face in enumerate(FACES)]
        gy,gx=np.mgrid[:h:4,:w:4].astype(np.float32)
        self.gx,self.gy=gx+1.5,gy+1.5
        self.u,self.v=self.gx/w,self.gy/h
        y,x=np.mgrid[:h,:w].astype(np.float32)
        cycle=math.pi*2/max(4.,w*.00495)
        stipple=np.maximum(0.,np.cos((x*.89+y*.45)*cycle)*np.sin((y*.89-x*.45)*cycle)-.3)
        self.dots=cv2.cvtColor(np.uint8(stipple*10),cv2.COLOR_GRAY2RGB)
        fog=np.clip(2.85*((x/w-.51)**2+.35*(y/h-.344)**2-.027),0,.84)
        self.fog=cv2.cvtColor(np.uint8(255.*fog),cv2.COLOR_GRAY2RGB)
        self.focus=255-self.fog

    def atmosphere(self,img,m):
        # A soft grazing light follows the face. Keep the focal eye sharp.
        x,y=self.u-m.ax,self.v-m.ay
        shade=1.024-.53*x*x-.43*y*y-.23*np.clip((-x-.17)*3.5,0,1)
        age=(m.n-m.t)/30.
        signed=1 if m.k%2==0 else -1
        band=x-.31*y-(.30*math.cos(age*2.1)+.04*signed*max(m.t,0))
        shade+=.079*np.exp(-band*band/.032)
        shade-=.03*np.sin(y*4+age)
        exposure=cv2.cvtColor(cv2.resize(np.uint8(np.clip(shade*218,0,255)),(self.w,self.h)),cv2.COLOR_GRAY2RGB)
        img=cv2.multiply(img,exposure,scale=1/218.)
        cv2.subtract(img,self.dots,dst=img)
        low=cv2.resize(img,(self.w//3,self.h//3),interpolation=cv2.INTER_AREA)
        soft=cv2.resize(cv2.GaussianBlur(low,(5,5),.68+.86*m.sweep),(self.w,self.h),interpolation=cv2.INTER_CUBIC)
        return cv2.add(cv2.multiply(img,self.focus,scale=1/255.),cv2.multiply(soft,self.fog,scale=1/255.))

    def dolly(self,m,close):
        h,w=self.h,self.w
        anchor=(m.ax*w,m.ay*h)
        # The body drawing and the portrait share a moving interpupillary span.
        fit=max(w/self.whole.shape[1],h/self.whole.shape[0])
        scale=max(fit,m.span*w/60.35)
        sx,sy=anchor[0]-569.4*scale,anchor[1]-153.7*scale
        sx=min(0.,max(w-scale*self.whole.shape[1],sx))
        sy=min(0.,max(h-scale*self.whole.shape[0],sy))
        mat=np.float32([[scale,0,sx],[0,scale,sy]])
        img=cv2.warpAffine(self.whole,mat,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        mix=ease(295,298,m.n)
        if close is not None:
            img=cv2.addWeighted(close,1-mix,img,mix,0.)
        # Integrate over a short shutter interval as the lens accelerates.
        fast=math.exp(-((m.n-297)/3.8)**2)
        if fast>.023:
            acc=img.astype(np.float32)
            for j in [*range(-8,0),*range(1,9)]:
                mat=cv2.getRotationMatrix2D(anchor,0.,1+.076*(j/8.)*fast)
                acc+=cv2.warpAffine(img,mat,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            img=np.uint8(acc/17.)
        if m.n>=298:
            for x in [509.,569.4]:
                spark(img,(x*scale+sx,153.65*scale+sy),max(9,scale*19),.34,.08,.35,(1.,.69,.075))
        return img

    def frame(self,n):
        w,h=self.w,self.h
        if n<=30:
            return globe_frame(n,w,h)
        m=camera(n)
        i=m.player
        img=None
        if n<298:
            face=self.faces[i]
            img,eye,far,scale=face.project(self,m)
            r=face.eyes[1].r*scale
            if n>=49:
                color=self.atmosphere(img,m)
                img=cv2.addWeighted(img,1-ease(49,54,n),color,ease(49,54,n),0.) if n<54 else color
            if n<58:
                img=reveal(self.paper,img,n,eye)
            if n<=65:
                # A pencil registration circle and ruled axes follow the shrinking planet.
                marks=ease(30,35,n)*(1.-ease(37,46,n))
                if marks>0:
                    g=img.copy()
                    x,y=map(round,eye)
                    sz=round(w*.2)
                    for a,b in [((x-sz,y),(x+sz,y)),((x,y-sz),(x,y+sz))]:
                        cv2.line(g,a,b,(79,81,81),max(1,w//890),cv2.LINE_AA)
                    cv2.circle(g,(x,y),round(r*1.19),(76,76,76),max(1,w//850),cv2.LINE_AA)
                    img=cv2.addWeighted(img,1-marks*.43,g,marks*.43,0.)
                flare=ease(48,56,n)*(1-ease(57,61,n))
                spark(img,eye,r*3.7,-.64+.063*(n-56),.91*flare,1.35*flare,(1.,.92,.69))
                spark(img,far,r*2.8,-.4,.22*flare,.49*flare,(1.,.93,.65))
                flash=.22*math.exp(-((n-58.)/1.45)**2)
                if flash>.002:
                    img=cv2.addWeighted(img,1-flash,img,0,255*flash)
            if 61<=n<296:
                # Catchlight briefly flares with the gaze, never through a closed lid.
                lock=(1.-ease(.03,.42,m.blink))*(1.-ease(292,296,n))
                wave=math.exp(-((m.t-2.4)/1.31)**2)
                if m.k%3!=2:
                    gx,gy=m.gaze
                    pos=(eye[0]+r*(-.23-.27*gx+.052*math.sin(.35*n)),eye[1]+r*(-.19-.24*gy))
                    spark(img,pos,r*1.17,-.53+.065*m.t,.74*wave*lock,.20*wave*lock)
                if m.sweep>.02:
                    img=rush(img,n,m.sweep*.76)
        if n>=295:
            img=self.dolly(m,img)
        if 61<=n<301:
            label=self.labels[i]
            over(img,label,round(.045*w),round(.931*h)-label[0].shape[0])
        return img

def silent_copy(movie,output):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-i',str(movie),
                    '-map','0:v:0','-c:v','copy','-an','-movflags','+faststart',str(output)],check=True)

def mix_score(movie,output):
    """Mux directly from the generated PCM master with headroom for AAC true peaks."""
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        score=Path(tmp)/'original.wav'
        render_audio(score)
        mix=Path(tmp)/'master.mp4'
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-i',str(movie),
                        '-i',str(score),'-map','0:v:0','-map','1:a:0','-c:v','copy',
                        '-c:a','aac','-b:a','224k','-ar','48000','-af','volume=-3.5dB',
                        '-movflags','+faststart',str(mix)],check=True)
        mix.replace(output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width',type=int,default=1080,choices=(360,540,720,1080))
    p.add_argument('--output',type=Path,default=ROOT/'CS2-TOP5-v4.mp4')
    p.add_argument('--audio',type=Path,help='Optional user-provided track')
    p.add_argument('--silent-copy',action='store_true')
    args=p.parse_args()
    cv2.setNumThreads(6)
    if args.audio:
        export(Film(args.width),args.output,args.audio)
    else:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            original=Path(tmp)/'cut.mp4'
            export(Film(args.width),original)
            mix_score(original,args.output)
        print(args.output)
    if args.silent_copy:
        silent_copy(args.output,args.output.with_name(args.output.stem+'-silent.mp4'))
