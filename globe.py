"""3:4 opening shot. All time values are frame numbers at 30 fps."""
from functools import lru_cache
from math import cos, radians, sin, sqrt
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent / "assets"


def _ease(a, b, t):
    x = min(1., max(0., (t-a)/(b-a)))
    return x*x*(3-2*x)


def _vec(*values):
    return np.asarray(values, np.float32)


@lru_cache(maxsize=2)
def _paper(w, h):
    rng = np.random.default_rng(927)
    x = (np.arange(w, dtype=np.float32)+.5)/w - .5
    y = (np.arange(h, dtype=np.float32)[:, None]+.5)/h - .44
    d2 = x*x + (y*h/w)**2
    noise = rng.standard_normal((h, w), dtype=np.float32)
    noise = 3.*noise + 3.*cv2.GaussianBlur(noise, (5, 5), 1.0)
    shade = noise - 81*d2 - 12*d2*d2
    return np.clip(_vec(230,231,226) + shade[...,None],0,255).astype(np.uint8)


def paper_frame(width: int, height: int) -> np.ndarray:
    """Return the same paper as frame 30 with the black disc removed."""
    return _paper(width, height).copy()


@lru_cache(maxsize=1)
def _maps():
    # Mip levels reduce shimmer as a continent shrinks to a few pixels.
    day = np.asarray(Image.open(ROOT/'earth_day.jpg').convert('RGB'))
    clouds_path = ROOT/'earth_clouds.png'
    if clouds_path.exists():
        alpha = np.asarray(Image.open(clouds_path).convert('RGBA'))[:,:,3]
    else:
        alpha = np.zeros((64,128), np.uint8)
    levels = [(day, alpha)]
    for i in range(3):
        day, alpha = cv2.pyrDown(day), cv2.pyrDown(alpha)
        levels.append((day, alpha))
    return levels


def _texture(tex, u, v):
    h, w = tex.shape[:2]
    return cv2.remap(tex, u*w-.5, v*h-.5, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP).astype(np.float32)


def _orbit(t, w, h):
    frames = (0,4,6,8,10,12,14,16,18,21,24,28,29,30)
    # Roll back from a near-tangent view to a centred, long-lens view.
    radius = np.interp(t,frames,(.95,.85,.70,.48,.32,.205,.143,.124,
                                    .115,.105,.102,.102,.097,.087))
    top = np.interp(t,frames,(.456,.445,.41,.38,.367,.36,.36,.36,
                               .36,.36,.364,.364,.367,.37475))
    return float(radius*w), float((top + .75*radius)*h)


def _surface(t, dx, dy, rr, radius):
    """Intersect pinhole camera rays with a unit sphere in camera space."""
    f = radius*(.76 + 4.1*_ease(4,17,t))
    dist = sqrt(1 + (f/radius)**2)
    mu = np.sqrt(np.maximum(0., 1. - rr))
    ray_t = (dist - mu)/(1. + (radius/f)**2*rr)
    x, y, z = dx*(ray_t/f), -dy*(ray_t/f), dist-ray_t

    tilt = _ease(2,17,t)
    lat = radians(12 + 39*tilt)
    lon = radians(142 - 54*tilt - .24*t)
    roll = radians(-6. + 36.*_ease(7,16,t) - 8.*_ease(16,23,t))
    east, up = x*cos(roll) - y*sin(roll), x*sin(roll) + y*cos(roll)
    flat = z*cos(lat) - up*sin(lat)
    u = (.5 + (lon + np.arctan2(east, flat))/(2*np.pi)).astype(np.float32)
    v = (.5 - np.arcsin(np.clip(z*sin(lat) + up*cos(lat),-1,1))/np.pi).astype(np.float32)

    level = min(3, max(0, int(np.log2(940/max(1,radius)))))
    earth, clouds = _maps()[level]
    day = _texture(earth, u, v)
    vapor = _texture(clouds, u+.00012*t, v)/255.
    water = np.clip((30.-day[:,:,1])/24., 0., 1.)
    day *= _vec(1.09,1.14,1.24)
    day += water[...,None]*_vec(0,42,79)
    day += (_vec(255,255,248) - day)*(.68*vapor[...,None])

    # Warm sunlight, dark ocean and a thin cyan atmospheric rim.
    sun = np.clip(-.29*x + .83*y + .49*z, 0., 1.)
    day *= (.22 + .99*sun**.72)[...,None]
    day += (sun**3)[...,None]*_vec(30,19,5)
    day += (np.maximum(0,-.18*x+.57*y+.80*z)**62*water)[...,None]*_vec(180,164,119)
    day += ((1.-mu)**3*(.24+.92*sun))[...,None]*_vec(112,189,255)
    return day


def _starfield(w,h,t):
    # Camera retreats so each star travels towards the vanishing point.
    rng = np.random.default_rng(90210)
    stars = np.zeros((h,w,3),np.uint8)
    count = 2900
    pos = rng.uniform(-1.,1.,(count,2))
    depth = rng.uniform(-.72,1.5,count)
    travel = .07 + .67*_ease(4.,19.,t) + .006*t
    speed = .0015 + .037*np.sin(np.pi*_ease(5.,22.,t))
    z = depth + travel
    valid = (z>.06) & (np.linalg.norm(pos,axis=1)<z)
    z = z[valid,None]
    center = _vec(.5*w,.44*h)
    start = pos[valid]*w/z + center
    stop = pos[valid]*w/(z+speed) + center
    intensity = rng.uniform(0,1,count)[valid]**3
    colors = (intensity[:,None]*_vec(121,155,197) + _vec(23,27,33)).astype(int)
    for p, q, color in zip(np.rint(start).astype(int), np.rint(stop).astype(int), colors):
        cv2.line(stars,tuple(p),tuple(q),color.tolist(),max(1,w//860),cv2.LINE_AA)
    return stars.astype(np.float32)


def _trails(w,h,t,origin_y):
    # Separate low-resolution, high-dynamic-range light pass for bloom.
    ww, hh = max(16,w//3), max(16,h//3)
    x = (np.arange(ww,dtype=np.float32)+.5)/ww - .5
    y = ((np.arange(hh,dtype=np.float32)[:,None]+.5)/hh - origin_y/h)*h/w
    buf = np.zeros((hh,ww,3),np.float32)
    burst = _ease(7,14,t)
    fade = 1.-_ease(11,16,t)
    for j, (ang, tint) in enumerate((
        (-143, (255,179,46)), (-30, (255,190,52)),
        (-122, (42,163,255)), (-16,(41,115,255))
    )):
        a = radians(ang - 49*burst + 3*sin(t*.39+j))
        u = x*cos(a)+y*sin(a)
        v = y*cos(a)-x*sin(a)
        falloff = .012+.022*np.maximum(u,0)
        shaft = np.exp(-(v/falloff)**2)*np.clip(8*u,0,1)
        shaft += .32*np.exp(-(v/(4*falloff))**2)*np.clip(5*u,0,1)
        color = _vec(*tint)
        buf += shaft[...,None]*color*(.33 if j<2 else .18)
        for k in range(4):
            track = (.064*t+.126*j+.217*k) % .86
            chord = (.017+.024*track)
            side = .011*sin(3.3*k+j)
            d2 = ((u-track)/chord)**2 + ((v-side)/(.44*chord))**2
            light = 1.55*np.exp(-1.4*d2)+.55*np.exp(-.13*d2)+.12*np.exp(-.024*d2)
            buf += (light[...,None]*color + np.exp(-2.7*d2)[...,None]*_vec(254,251,230))*(
                (1.1 if k%2 else .46)*_ease(.01,.12,track))
    # Central flash recedes as the globe clears the brightly lit debris.
    spot = np.exp(-(x*x+y*y)/.0039)
    buf += spot[...,None]*_vec(255,197,81)*(.44+1.68*_ease(2,7,t))
    return cv2.resize(buf*fade,(w,h),interpolation=cv2.INTER_LINEAR)


def globe_frame(frame: int, width: int, height: int) -> np.ndarray:
    """RGB uint8 frame, 0..30 inclusive, at the requested output size."""
    t, w, h = int(frame), int(width), int(height)
    if t == 0:
        return np.zeros((h,w,3),np.uint8)
    radius, cy = _orbit(t,w,h)
    cx = .5*w
    paper = _ease(23,28,t)
    if t >= 28:
        image = paper_frame(w,h).astype(np.float32)
    else:
        image = _starfield(w,h,t)*(.13+.59*_ease(6,14,t))
        image += _vec(2,4,8)
        if paper:
            image *= 1.-paper
            image += _paper(w,h)*np.float32(paper)
    margin = int(radius*1.5)+3
    x0, x1 = max(0,int(cx)-margin), min(w,int(cx)+margin)
    y0, y1 = max(0,int(cy)-margin), min(h,int(cy)+margin)
    dx = np.arange(x0,x1,dtype=np.float32) + .5-cx
    dy = np.arange(y0,y1,dtype=np.float32)[:,None] + .5-cy
    rr = (dx*dx + dy*dy)/(radius*radius)
    distance = (np.sqrt(rr)-1.)*radius
    mask = np.clip(.5-distance,0,1)[...,None]
    region = image[y0:y1,x0:x1]
    ink = _ease(22,28,t)
    if ink < 1.:
        limb = np.maximum(0,distance/radius)
        air = np.exp(-limb*67) + .14*np.exp(-limb*10)
        air *= np.clip(.6-.54*dy/radius,0,1)
        region += air[...,None]*_vec(54,133,244)*(1.-ink)
        planet = _surface(t,dx,dy,rr,radius)
        k = _ease(16,22,t)
        if k:
            grey = planet @ _vec(.2126,.7152,.0722)
            planet += (grey[...,None]-planet)*k
        planet = planet*(1.-ink)+_vec(8,11,10)*ink
    else:
        planet = _vec(8,11,10)
    region *= 1.-mask
    region += planet*mask

    if t < 16:
        image += _trails(w,h,t,cy-radius*(1.-.7*_ease(7,15,t)))
    if t < 28:
        x = (np.arange(w,dtype=np.float32)+.5)/w - .5
        y = (np.arange(h,dtype=np.float32)[:,None]+.5)/h - .44
        image *= (1.-.64*(x*x+y*y)*(1.-paper))[...,None]
        image *= _ease(0,2,t)
    return np.clip(image,0,255).astype(np.uint8)
