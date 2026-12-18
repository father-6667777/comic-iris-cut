"""Shot timing and lens motion in units of 30 fps and interpupillary distance."""
import bisect
import math
import numpy as np
from dataclasses import dataclass

def ease(a,b,v):
    u=min(1.,max(0.,(v-a)/(b-a)))
    return u*u*(3.-2.*u)

def lin(t,x,y):
    return float(np.interp(t,x,y))

# Frame, portrait, projected pupil separation at settle, head roll (degrees),
# gaze start + finish (iris radii), vertical shift, repose yaw. Every cut lands on a hit.
CUTS=(
 (61, 0,.505, -1.3, -.30, .035, .08,  1.8),
 (76, 1,.515,  1.4,  .34,-.036, .04, -2.1),
 (91, 2,.504, -1.8,  .33,-.065, .10, -2.7),
 (106,3,.547, -5.5, -.28, .048,-.04,  2.4),
 (121,4,.531,  1.8, -.37, .049, .08,  2.1),
 (136,0,.607,  2.8,  .32,-.055, .10, -3.2),
 (151,1,.735, -4.6, -.34, .08,  .05,  2.9),
 (166,2,.829, -2.2,  .42,-.060,-.05, -2.5),
 (181,3,.881, -6.2, -.36, .048, .04,  3.6),
 (189,4,.843,  2.6,  .36,-.065, .09, -2.4),
 (197,0,.934, -3.4, -.41, .03, -.04,  3.3),
 (205,1,.948, -5.7,  .33,-.08,  .07, -2.8),
 (212,2,.899, -3.9, -.31, .09,  .07,  3.7),
 (220,3,.815, -7.6,  .33,-.09, -.04, -3.2),
 (228,4,.937, -1.7, -.30, .05,  .12,  1.7),
 (236,0,.861,  2.1,  .35,-.055, .07, -3.3),
 (244,1,.975, -6.6, -.31, .072,-.03,  2.7),
 (250,2,1.02, -5.5,  .30,-.055, .11, -2.8),
 (256,3,.914, -7.5, -.27, .058, .07,  3.4),
 (263,4,.929, -2.6,  .32,-.06, -.02, -2.1),
 (271,0,1.00, -5.7, -.32, .06,  .07,  2.8),
 (278,1,.985, -3.2,  .25,-.08,  .09, -2.8),
 (284,2,1.04, -4.4, -.26, .05,  .06,  1.9),
 (291,0,.958, -1.6,  .29,  0.,  .06,  0.),
)
START=[s[0] for s in CUTS]

@dataclass
class Shot:
    n:int
    k:int
    player:int
    t:float
    ax:float
    ay:float
    span:float
    roll:float
    yaw:float
    pitch:float
    gaze:tuple
    blink:float
    pressure:float
    hit:float
    sweep:float

def camera(n):
    k=max(0,bisect.bisect_right(START,n)-1)
    start,i,size,tilt,g0,g1,gy,yaw=CUTS[k]
    end=START[k+1] if k<len(CUTS)-1 else 316
    t=n-start
    u=max(0.,t/(end-start-1))
    # The screen anchor moves continuously through the cut. The socket and
    # glasses can move as much as half an iris diameter relative to the pupil.
    ax=.515-.015*ease(130,178,n)
    ay=.344-.0315*ease(56,112,n)+.0655*ease(121,169,n)-.018*ease(222,286,n)
    length=end-start
    first=2 if k==6 else -.55
    speed=5.35 if length>10 else 3.62
    dart=ease(first,first+speed,t)
    drift=ease(.43,1.05,u)
    settle=math.exp(-max(0,t)*.37)
    direction=1 if g0>0 else -1
    gx=g0+(g1-g0)*dart+direction*(.062*drift-.024*math.sin(math.pi*dart))
    gy=gy*(1.-dart)-.032*dart+.043*drift
    pitch=(-.5+1.8*math.sin(1.94*k))*dart+1.6*direction*(.5-u)
    pan=yaw*(1.-1.5*settle)+.95*direction*drift
    roll=tilt+direction*(1.65*settle-1.05*drift)
    span=size*(1.+(.022 if k%3 else -.016)*settle+.014*drift)
    blink=lin(n,[147,148,149,150,151,152,153,154,156],[0,.08,.48,.92,1.,.66,.24,.07,0])
    pressure=.022+.102*settle+.032*(.5+.5*math.sin(1.27*k+u*3.7))
    if i==3: pressure*=.64
    # Maintain pupil registration from the first pencil marks through ink.
    if n<61:
        z=ease(44,61,n)
        span=.315+.021*ease(32,49,n)+(.505*1.022-.336)*z
        ax=.50+(ax-.50)*z
        ay=.44+(ay-.44)*z
        roll=.4*z
        gx=-.30*ease(52,61,n)
        gy=.08*z
        pitch,pan=.8*z,-.9*z
        pressure=.01+.118*z
    if n>=291:
        # A continuous, logarithmic pullback. Last 7 frames settle on the silhouette.
        marks=(291,292,293,294,295,296,297,298,299,300,301,302,304,306,309,312,315)
        span=lin(n,marks,(.96,.934,.84,.712,.55,.418,.308,.227,.168,.131,.106,.090,.073,.064,.058,.0562,.05555))
        ax=.5+.105*ease(292,298,n)-.081*ease(298,313,n)
        ay=lin(n,marks,(.36,.36,.36,.362,.366,.371,.366,.336,.304,.264,.224,.199,.162,.139,.118,.109,.106))
        roll=(-1.7+1.5*settle)*(1.-ease(291,296,n))
        gx*=1.-ease(291,296,n)
        gy*=1.-ease(291,296,n)
        pitch,pan,pressure=0,0,.06*(1.-ease(292,297,n))
    hit=math.exp(-max(0,t)*.67) if n>=61 else 0.
    sweep=max(hit,math.exp(-.9*(end-n))) if 61<=n<=294 else 0.
    return Shot(n,k,i,t,ax,ay,span,math.radians(roll),math.radians(pan),math.radians(pitch),
                (gx,gy),blink,pressure,hit,sweep)
