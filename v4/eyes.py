"""Analytic eyeballs in local head space, with separate iris, cornea and lid motion."""
import math
import cv2
import numpy as np

# All colours use RGB. Each pair gives the outer stroma and lower illuminated crescent.
PALETTES = (
    ((226,153,4), (255,236,52)),
    ((0,158,167), (59,255,244)),
    ((104,18,200), (217,105,255)),
    ((0,98,213), (85,225,255)),
    ((200,13,4), (255,87,10))
)

def sat(x):
    return np.clip(x,0.,1.)

def lerp(a,b,f):
    return a+(b-a)*f[...,None]

def soften(a,b,t):
    f=sat((t-a)/(b-a))
    return f*f*(3.-2.*f)

def lookup(values, u):
    k=np.clip(u,0,len(values)-1.001)
    j=k.astype(np.int32)
    return values[j]+(k-j.astype(np.float32))*(values[j+1]-values[j])

class Eye:
    """Eye coordinates measured on the approved master, in source pixels."""
    def __init__(self,player,points,center,radius,hero):
        self.i,self.hero=player,hero
        self.pos=np.float32(center)
        self.r=radius
        fx,top,base=np.float32(points).T
        self.minx,self.maxx=float(fx[0]),float(fx[-1])
        self.mid=(self.minx+self.maxx)*.5
        self.half=(self.maxx-self.minx)*.5
        # Smooth the knot samples at subpixel resolution and preserve the canthi.
        def curve(y):
            v=np.interp(np.arange(fx[0],fx[-1]+.5,.5),fx,y).astype(np.float32)
            sm=cv2.GaussianBlur(v[:,None],(1,27),3.75).ravel()
            w=np.minimum(np.arange(len(v)),np.arange(len(v))[::-1])
            return np.float32(v+np.minimum(1,w/7)*(sm-v))
        self.up,self.lo=curve(top),curve(base)
        self.a,self.b=np.float32(PALETTES[player])
        self.skin=(93,94,88,84,84)[player]
        self.box=(fx[0]-8,min(top)-14,fx[-1]+8,max(base)+12)
        # Repeatable fine radial fibres painted onto the sphere, not the screen.
        angles=np.linspace(0,2*math.pi,2049)
        rand=np.random.default_rng(1053+player)
        self.fibres=np.float32(sum(rand.uniform(.4,1.)*np.cos(angles*j+rand.uniform(0,6.28))
                                for j in (17,27,35,51,60,73,94,118,142,153))*.031)

    def composite(self,canvas,uv,anchor,scale,gaze,closure,pressure,pulse,frame,roll):
        cx,cy=anchor
        # Render only the bounds of the eye, including foreshortening and head roll.
        w,h=canvas.shape[1],canvas.shape[0]
        a,b,c,d=self.box
        xpad=scale*(max(self.pos[0]-a,c-self.pos[0])+self.r*.65)+3
        ypad=scale*(max(self.pos[1]-b,d-self.pos[1])+self.r*1.1)+3
        xi,yi=max(0,int(cx-xpad)),max(0,int(cy-ypad))
        xe,ye=min(w,int(cx+xpad+1)),min(h,int(cy+ypad+1))
        if xe<=xi or ye<=yi:
            return
        grid=uv[yi:ye,xi:xe]
        xx,yy=grid[...,0],grid[...,1]
        valid=(xx>a)&(xx<c)&(yy>b)&(yy<d)
        row,col=np.nonzero(valid)
        if not len(row):
            return
        x,y=xx[row,col],yy[row,col]
        pix=canvas[yi:ye,xi:xe]
        original=pix[row,col].astype(np.float32)
        u=(x-self.minx)*2.
        t0=lookup(self.up,u)
        b0=lookup(self.lo,u)
        side=np.minimum(x-self.minx,self.maxx-x)
        r=self.r
        aa=max(.55,1.15/scale)
        edge=soften(-.7,1.4,side)
        across=(x-self.mid)/self.half
        taper=sat(1-across*across)
        opening=np.maximum(0.,b0-t0)
        # The upper lip of the tarsus sweeps down much farther than the lower lid rises.
        closed=b0-(.18+.08*across*across)*opening
        top=t0+(closed-t0)*closure+pressure*r*taper*(1.-closure)
        low=b0-(b0-closed)*closure-.23*pressure*r*taper*(1.-closure)
        ap=np.minimum(y-top,low-y)
        window=np.minimum(y-t0,b0-y)
        mask=edge*soften(-1.5-aa,-.58,window)
        inside=soften(-.45*aa,.5*aa,ap)*edge
        # The cornea is projected onto a sphere. Rotate its optical axis about
        # the eyeball centre to move the iris relative to both corners.
        sx,sy=(x-self.pos[0])/r,(y-self.pos[1])/r
        radius=2.64
        z=np.sqrt(np.maximum(.001,radius**2-sx*sx-sy*sy))
        gx,gy=gaze
        nx,ny=gx/radius,gy/radius
        nz=math.sqrt(1.-nx*nx-ny*ny)
        length=math.sqrt(1.-ny*ny)
        ex,ez=nz/length,-nx/length
        tx=ex*sx+ez*z
        ty=ny*ez*sx+length*sy-ny*ex*z
        rr=np.sqrt(tx*tx+ty*ty)
        # Subtle upper-lid occlusion and a touch of grey at the eye corners.
        whites=251.-22*across**4-37*np.exp(-np.maximum(0.,y-top)/(.15*r))
        whites-=10*np.maximum(0.,1.-z/radius)
        surface=whites[:,None]+np.float32([1.,1.,2.])
        # A very slight contraction as the gaze comes to rest.
        pr=.337+.035*pulse+.014*math.sin(.47*frame+.6*self.i)
        iris=rr<1.065
        v=ty[iris]; q=tx[iris]; rad=rr[iris]
        fibre=lookup(self.fibres,(np.arctan2(v,q)+np.pi)*(1024./np.pi))
        pattern=fibre*np.sin(np.pi*sat((rad-pr)/(1.-pr)))
        light=sat(.38+.62*v+.105*np.cos(3.*q)+pattern)
        paint=lerp(self.a,self.b,light)
        # Contact shadow from the overhanging upper lid, strongest at the rim.
        overhang=np.exp(-np.maximum(0,y[iris]-top[iris])/(.24*r))
        factor=(.985-.29*soften(.15,.96,-v)+pattern-.20*soften(.78,.98,rad)-.34*overhang)
        paint*=factor[:,None]
        paint+=np.exp(-((rad-pr-.08)/.115)**2)[:,None]*np.float32([21,12,7])
        dark=np.float32([7.,6.,12.])
        limbal=soften(.895,.978,rad)
        paint=lerp(paint,dark,limbal)
        paint=lerp(dark,paint,soften(pr-.024,pr+.024,rad))
        # A moving softbox reflection on the cornea. The glint lags the iris.
        hx=-.23-gx*.27+.052*math.sin(frame*.35)+.23*roll
        hy=-.19-gy*.24+.037*math.cos(frame*.29)-.24*roll
        gd=(q-hx)**2+(v-hy)**2
        highlight=1.-soften(.083,.135,np.sqrt(gd))
        highlight+=.24*np.exp(-gd/.064)
        highlight+=.8*(1.-soften(.027,.064,np.hypot(q-.24+.14*gx,v-.19+.13*gy)))
        paint=lerp(paint,np.float32([255.,255.,253.]),sat(highlight))
        surface[iris]=lerp(surface[iris],paint,1.-soften(.984,1.022,rad))
        if not self.hero:
            surface*=.88
        # Eyelid skin stretches over the orb, with a crease and a tapered lash.
        lift=sat((y-t0)/np.maximum(1.,top-t0))
        eyelid=self.skin-19+18*lift-21*across**2+6*np.cos(6.*across-.3)
        eyelid-=23*np.exp(-((y-t0)/(.095*r))**2)
        eyelid-=8*np.maximum(0,np.cos(x*1.47+y*1.19))**6
        eyelid=np.where(y>low,self.skin-20-8*across**2,eyelid)
        skin=eyelid[:,None]+np.float32([2.,1.,2.])
        combined=lerp(skin,surface,inside)
        ink=np.float32([6.,5.,9.])
        thick=r*(.047+.057*np.sqrt(taper))*(1.+.14*closure)
        line=1.-soften(thick-aa*.45,thick+aa*.45,np.abs(y-top+thick*.72))
        line2=1.-soften(.027*r-aa*.3,.035*r+aa*.6,np.abs(y-low-.024*r))
        lash=np.maximum(line,line2)*edge
        result=lerp(original,combined,mask)
        result=lerp(result,ink,lash)
        pix[row,col]=np.clip(result,0.,255.).astype(np.uint8)
