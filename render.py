"""Compositing and encoding helpers for the comic cut."""
from pathlib import Path
import math
import os
import subprocess
import tempfile
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from soundtrack import FRAMES, render_audio

FPS = 30

def font(face,size):
    ext='.ttc' if face=='msyhbd' else '.ttf'
    path=os.environ.get("IRIS_FONT_"+face.upper(),str(Path('C:/Windows/Fonts')/(face+ext)))
    return ImageFont.truetype(path,size)

def clipped(x):
    return np.clip(x,0,255).astype(np.uint8)


def smooth(lo, hi, x):
    u = min(1.,max(0.,(x-lo)/(hi-lo)))
    return u*u*(3-2*u)


def layer(im):
    a = np.asarray(im)
    alpha = a[:,:,3:4].astype('float32')/255
    return a[:,:,:3]*alpha, 1-alpha


def over(dst, elem, x, y):
    ink, remainder = elem
    h, w = ink.shape[:2]
    left, top = max(0,-x), max(0,-y)
    right, bottom = min(w,dst.shape[1]-x),min(h,dst.shape[0]-y)
    if left>=right or top>=bottom:
        return
    sl = np.s_[top:bottom,left:right]
    sub = dst[y+top:y+bottom,x+left:x+right]
    sub[:] = ink[sl]+remainder[sl]*sub


def labels(w,name,rank):
    s = 2*w/1080
    px = lambda n: max(1,round(n*s))
    white, dark = (255,253,246), (5,5,6)
    f = font('ariblk',px(52))
    tw = max(px(240),round(f.getlength(name))+px(120))
    im = Image.new('RGBA',(tw,px(121)))
    d = ImageDraw.Draw(im)
    d.rectangle((0,0,tw,px(83)),fill=dark)
    d.rectangle((0,px(82),px(237),px(121)),fill=dark)
    d.text((px(16),px(42)),rank,font=font('consolab',px(39)),anchor='lm',fill=white)
    d.text((px(88),px(40)),name,font=f,anchor='lm',fill=white)
    d.text((px(14),px(100)),'CS2  2026  /  预测',font=font('msyhbd',px(22)),anchor='lm',fill=(198,199,202))
    im = im.rotate(7,expand=True,resample=Image.Resampling.BICUBIC)
    im = im.resize(tuple(round(v/2) for v in im.size),Image.Resampling.LANCZOS)
    return layer(im)


def rush(img,n,power):
    """Streak only the sides of the image across the cut, leaving the focal eye untouched."""
    if power<.025:
        return img
    h,w=img.shape[:2]
    rng=np.random.default_rng(n*301)
    # Mix the exposure with long, horizontal streaks and subtle RGB separation.
    smear=cv2.blur(img,(max(3,round(w*.165)),1))
    gap=round(w*.009)
    smear[:,:,0]=np.roll(smear[:,:,0],gap,axis=1)
    smear[:,:,2]=np.roll(smear[:,:,2],-gap,axis=1)
    for flip in (False,True):
        end=round(w*.45)
        weight=np.linspace(1,0,end,dtype=np.float32)
        side=slice(0,end) if not flip else slice(w-end,w)
        if flip:
            weight=weight[::-1]
        lines=np.zeros(h,np.float32)
        for _ in range(52):
            y=int(rng.uniform(0,h))
            thickness=round(rng.uniform(.001,.049)*h)
            lines[y:y+thickness]+=rng.uniform(.045,.25)
        t=(np.minimum(.88,lines[:,None]+.09)*power)*weight[None,:]**1.35
        alpha=cv2.cvtColor(np.uint8(t*255),cv2.COLOR_GRAY2RGB)
        live=img[:,side]
        tint=smear[:,side]
        add=cv2.addWeighted(tint,1.03,tint,0,12)
        img[:,side]=cv2.add(cv2.multiply(live,255-alpha,scale=1/255),
                            cv2.multiply(add,alpha,scale=1/255))
    return img


def reveal(paper, color, n, pivot):
    """Grow ink from the planet's pupil, sweep graphite over the lines, then expose color."""
    h,w = color.shape[:2]
    x,y = pivot
    yy,xx = np.ogrid[:h,:w]
    dist = np.hypot((xx-x).astype(np.float32),(yy-y).astype(np.float32))/w
    gray = cv2.cvtColor(color,cv2.COLOR_RGB2GRAY)
    # Mostly negative pencil strokes. Keep the eyes and hair darker than skin texture.
    sm = cv2.GaussianBlur(gray,(0,0),w*.0021)
    contrast = cv2.GaussianBlur(sm,(0,0),w*.010).astype(np.float32)
    value = sm.astype(np.float32)
    outline = cv2.dilate(cv2.Canny(sm,52,109), np.ones((max(1,w//515),)*2,np.uint8))
    lines = cv2.GaussianBlur(outline,(3,3),0).astype(np.float32)
    ink = (lines*.48 + np.clip((contrast-value-5)*4.35,0,200))*np.clip(1.6-value/149,.29,1.)
    shade = (73+46*smooth(42,50,n))*(1-value/255)**1.55
    wipe = np.clip((n-31)*.48-6.45*dist+.18*np.sin(xx*.021+yy*.017),0,1)
    form = np.clip((n-37)*.22-dist*1.36,0,1)
    marks = ink*wipe + shade*form
    graphite = clipped(paper.astype(np.int16)-marks[:,:,None])
    if n<36:
        u = smooth(30,36,n)
        loc = (round(w*.5*(1-u)+x*u),round(h*.44*(1-u)+y*u))
        cv2.circle(graphite,loc,round(w*.087*(1-u*.88)),(8,9,8),-1,cv2.LINE_AA)
    mix = smooth(47,57,n)
    img = cv2.addWeighted(graphite,1-mix,color,mix,0)
    glow = math.exp(-((n-54)/3.1)**2)*.92
    if glow>.01:
        c = (255,237,149)
        gl = np.exp(-(dist/.073)**2)*glow
        img = clipped(img+gl[:,:,None]*np.array(c,np.float32))
    return img


def export(film, dest, track=None):
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    dest = dest.resolve()
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        wave = Path(work)/'cue.wav'
        if track:
            wave = track.resolve(strict=True)
        else:
            render_audio(wave)
        out = Path(work)/'movie.mp4'
        cmd=[exe,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{film.w}x{film.h}',
             '-framerate',str(FPS),'-i','-','-i',str(wave),'-map','0:v:0','-map','1:a:0',
             '-c:v','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p',
             '-vf','scale=out_color_matrix=bt709','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
             '-c:a','aac','-b:a','224k','-ar','48000','-af','apad,atrim=end_sample=505600',
             '-movflags','+faststart',str(out)]
        proc = subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            for n in range(FRAMES):
                pic=film.frame(n)
                if n%60==0:
                    print('frame',n,flush=True)
                assert pic.dtype==np.uint8 and pic.shape==(film.h,film.w,3)
                proc.stdin.write(pic.tobytes())
        finally:
            proc.stdin.close()
            rc = proc.wait()
        if rc:
            raise RuntimeError('Encoding failed')
        out.replace(dest)
    print(dest)
