"""The duvet: a cloth of its own (XPBD on a grid of 61 x 51 points, thick by their size), led by where the hand goes. MuJoCo's world does not feel it, and neither does the arm.

begin() is how it lay when the home was scanned (home/duvet.npz); think() guesses what comes of a pull, pulled() and Cloth.follow() what does.
"""
from pathlib import Path

import mujoco, numba as nb, numpy as np

W,H=1.50,1.24; NX,NY=61,51; DX,DY=W/(NX-1),H/(NY-1); R=.021      # half as thick as it lies
def springs():
    E,L,C=[],[],[]; I=lambda i,j:i*NY+j
    for di,dj,c in ((1,0,0.),(0,1,0.),(1,1,2e-6),(1,-1,2e-6),(3,0,4e-5),(0,3,4e-5)):
        for i in range(NX):
            for j in range(NY):
                a,b=i+di,j+dj
                if 0<=a<NX and 0<=b<NY: E.append((I(i,j),I(a,b))); L.append(np.hypot(di*DX,dj*DY)); C.append(c)
    return np.array(E),np.array(L),np.array(C)
@nb.njit(cache=True,fastmath=True)
def advance(x,v,E,L,C,w,hold,at,boxes,dt,sub,mu,drag,stay,x0):
    n=len(x); h=dt/sub; cell=2*R; first=np.empty(1<<15,np.int64); nxt=np.empty(n,np.int64)
    for s in range(sub):
        p=x.copy(); v[:,2]-=9.8*h*.6; v*=max(0.,1-drag*h); x+=v*h
        for k in range(len(hold)): x[hold[k]]=p[hold[k]]+(at[k]-p[hold[k]])/(sub-s)
        for it in range(2):
            for e in range(len(E)):
                a,b=E[e]; d0,d1,d2=x[a,0]-x[b,0],x[a,1]-x[b,1],x[a,2]-x[b,2]; l=np.sqrt(d0*d0+d1*d1+d2*d2)+1e-9; W_=w[a]+w[b]
                if W_==0: continue
                c=l-L[e]
                if c<0 and C[e]>0: c*=.5
                g=c/(W_+C[e]/(h*h)*1e-0)/l; x[a,0]-=w[a]*g*d0; x[a,1]-=w[a]*g*d1; x[a,2]-=w[a]*g*d2; x[b,0]+=w[b]*g*d0; x[b,1]+=w[b]*g*d1; x[b,2]+=w[b]*g*d2
        for i in range(n):
            if stay[i]>0 and w[i]>0:
                for k in range(3): x[i,k]+=stay[i]*(x0[i,k]-x[i,k])
        # itself
        first[:]=-1; g0=np.floor(x/cell).astype(np.int64); key=lambda a,b,c:((a*73856093)^(b*19349663)^(c*83492791))&32767
        for i in range(n): k=key(g0[i,0],g0[i,1],g0[i,2]); nxt[i]=first[k]; first[k]=i
        for i in range(n):
            for a in range(-1,2):
                for b in range(-1,2):
                    for c in range(-1,2):
                        j=first[key(g0[i,0]+a,g0[i,1]+b,g0[i,2]+c)]
                        while j>=0:
                            if j<i and (abs(i//NY-j//NY)>2 or abs(i%NY-j%NY)>2) and w[i]+w[j]>0:
                                d0,d1,d2=x[i,0]-x[j,0],x[i,1]-x[j,1],x[i,2]-x[j,2]; l=d0*d0+d1*d1+d2*d2
                                if 1e-12<l<cell*cell: l=np.sqrt(l); q=.4*(cell-l)/l/(w[i]+w[j]); x[i,0]+=w[i]*q*d0; x[i,1]+=w[i]*q*d1; x[i,2]+=w[i]*q*d2; x[j,0]-=w[j]*q*d0; x[j,1]-=w[j]*q*d1; x[j,2]-=w[j]*q*d2
                            j=nxt[j]
        # what stands still
        for i in range(n):
            if w[i]==0: continue
            for b in range(len(boxes)):
                q=np.empty(3); ins=True; best=1e9; ax=0; sg=1.
                for k in range(3):
                    lo=x[i,k]-(boxes[b,k]-R); hi=(boxes[b,k+3]+R)-x[i,k]
                    if lo<=0 or hi<=0: ins=False; break
                    if lo<best: best=lo; ax=k; sg=-1.
                    if hi<best: best=hi; ax=k; sg=1.
                if ins:
                    x[i,ax]+=sg*best; f=min(1.,mu*(best+2e-5)/ (np.sqrt(sum([(x[i,k]-p[i,k])**2 for k in range(3) if k!=ax]))+1e-9))
                    for k in range(3):
                        if k!=ax: x[i,k]-=f*(x[i,k]-p[i,k])
        v[:]=(x-p)/h
        for i in range(n):
            l=np.sqrt(v[i,0]**2+v[i,1]**2+v[i,2]**2)
            if l>2.: v[i]*=2./l

BED=.372
def begin(face=Path(__file__).parent / "home/duvet.npz"):
    """The cloth as the scan has it: over the heap from the wall to its front, what is left folded under it."""
    f=np.load(face); xs,ys,F=f["xs"],f["ys"],f["F"]; X=np.zeros((NX,NY,3)); a=np.linspace(0,1,NX)
    for i in range(NX):
        x=xs[0]+.01+(xs[-1]-xs[0]-.02)*a[i]; k=(x-xs[0])/(xs[1]-xs[0]); k0=min(int(k),len(xs)-2); z=F[k0]*(1-k+k0)+F[k0+1]*(k-k0); hi=np.flatnonzero(z>BED+.03); lo,up=(hi[0],hi[-1]) if len(hi) else (30,60); y=ys[lo:up+1][::-1]; z=np.maximum(z[lo:up+1][::-1],BED+R)
        P=np.c_[np.r_[y[0]+.0,y,y[-1]-.01],np.r_[BED+R,z,BED+R]]; s=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))]; rest=max(H-s[-1],0); back=min(rest/2,.5)
        P=np.r_[P,[[P[-1,0]+back,BED+R+.01],[P[-1,0],BED+R]]] if rest>.03 else P; s=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))]; v=np.linspace(0,s[-1],NY); X[i,:,0]=x; X[i,:,1]=np.interp(v,s,P[:,0]); X[i,:,2]=np.interp(v,s,P[:,1])
    X[...,1]=np.minimum(X[...,1],1.235); return X.reshape(-1,3)
def world(extra=()): return np.array([[-.47,.29,0,1.6,1.4,BED-.0],[-.48,.262,0,1.65,1.4,.21],[-3,1.255,-1,3,2,3],[-3,-3,-1,3,3,0.],*extra],float)
E_,L_,C_=springs(); I=lambda i,j:i*NY+j; U=np.arange(NX).repeat(NY)*DX; V_=np.tile(np.arange(NY),NX)*DY; MU=1.2; NONE=np.zeros(0,np.int64)
goal=np.c_[-.48+U,np.where(V_<.965,1.232-V_,.25),np.where(V_<.965,BED+R,BED+R-(V_-.965))]
def fresh(): x=begin(); return dict(x=x,v=0*x,x0=x.copy(),stay=np.full(len(x),.08))
def copy(S): return {k:v.copy() for k,v in S.items()}
def step(S,hold,at,boxes):
    w=np.ones(len(S["x"])); w[hold]=0; advance(S["x"],S["v"],E_,L_,C_,w,hold,at,boxes,1/50,10,MU,2.5,S["stay"],S["x0"]); S["stay"][np.linalg.norm(S["x"]-S["x0"],axis=1)>.05]=0
def off(S): x=S["x"]; return float((np.linalg.norm(x-goal,axis=1)+3*np.maximum(0,x[:,2]-BED-.06)).mean())
def visible(x):
    g=np.round(x[:,:2]/.03).astype(int); top={}
    for k,(a,b) in enumerate(map(tuple,g)): top[a,b]=max(top.get((a,b),-1),x[k,2])
    return np.array([x[k,2]>top[a,b]-.03 for k,(a,b) in enumerate(map(tuple,g))])
def bunch(k): i,j=divmod(int(k),NY); return np.array([I(a,b) for a in range(max(i-1,0),min(i+2,NX)) for b in range(max(j-1,0),min(j+2,NY))])
def pick(S,g,first,but=()):
    x=S["x"]; far=np.linalg.norm((x-goal)[:,:2],axis=1); see=visible(x)&(x[:,1]<.90)&(x[:,2]>BED-.02)&(x[:,0]>-.6)&(x[:,0]<1.12); s=far*see*np.where(V_>H-.07,1.,.45)*(1+.5*(np.minimum(U,W-U)<.08))*g.uniform(.6,1.4,NX).repeat(NY)
    for k in but: s[np.linalg.norm(x-x[k],axis=1)<.08]=0
    k=int(s.argmax())
    if s[k]<.06: return None
    to=goal[k].copy(); to[1]=max(to[1]-.12,.13) if V_[k]>.8 else to[1]-.05; to[2]=.45; to[0]+=.03*np.sign(to[0]-.27); to[0]=min(to[0],1.03); return k,x[bunch(k)].mean(0),to
def pulled(S,k,to,boxes):
    h=bunch(k); p=S["x"][h].mean(0); g=(S["x"][h]-p)*.5; d=np.linalg.norm(to[:2]-p[:2]); up=max(.62,p[2]+.16); via=np.array([p,[p[0],p[1],up],[to[0],to[1],up],to]); s=[0,.25,.8,1]; n=int(50*(3+3*d))
    for t in range(n): step(S,h,np.array([np.interp((t+1)/n,s,via[:,c]) for c in range(3)])+g,boxes)
    for t in range(60): step(S,NONE,np.zeros((0,3)),boxes)
def think(a):
    """One guess at what comes of it: some pulls one after the other; the first of them, and how flat it gets after which."""
    S,seed,boxes,but,depth,n=a; S=copy(S); g=np.random.default_rng(seed); first=None; F=[off(S)]
    for t in range(depth):
        if n+t>=2: S["stay"][:]=0
        o=pick(S,g,t==0,but if t==0 else ())
        if o is None: break
        if first is None: first=(o[0],o[1].tolist(),o[2].tolist())
        pulled(S,o[0],o[2],boxes); F.append(off(S))
    return first,F


def follow(S, T, boxes, fps=10):
    """What a pull did to it, by the way the hand went (T: where it was, fps times a second, from the grip on), its let-go at T["let"], and two seconds to come to rest. Returns the cloth at each of these times."""
    k, way, let = T["k"], np.asarray(T["way"]), T["let"]; h = bunch(k); p = S["x"][h].mean(0); g = (S["x"][h] - p) * .5; miss = p - way[0]; out = []; n = 50 // fps
    for f in range(len(way) + 2 * fps):
        for s in range(n):
            t = f + (s + 1) / n
            if t < let: i = min(int(t), len(way) - 1); j = min(i + 1, len(way) - 1); step(S, h, way[i] + (way[j] - way[i]) * (t - i) + miss * max(0, 1 - 2 * t / fps) + g, boxes)
            else: step(S, NONE, np.zeros((0, 3)), boxes)
        out.append(S["x"].astype(np.float32))
    return out
