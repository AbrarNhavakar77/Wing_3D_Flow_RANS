#!/usr/bin/env python3
# Cleans up the supplied Wing.stl before meshing (written while I was still on cfMesh,
# used unchanged for snappyHexMesh):
#  - slices the wing at NZ spanwise stations, fits a smooth spline to each
#    airfoil and resamples it (NS points per side), so the surface has clean,
#    evenly shaped triangles instead of the trailing-edge slivers
#  - opens the sharp trailing edge to a flat base of GAP x local chord,
#    blended in over x/c = 0.8..1 (chord and max thickness unchanged)
#  - re-caps the tip (z = 5) and re-cuts the root hole in the z = 0 face
# Domain-face STLs (Inlet/Outlet/...) are copied across if present (cfMesh route only).
#
#   python3 tools/repair_wing.py STL_original STL_repaired       (called by Allrun)
import sys, shutil
import numpy as np, triangle                    # pip install triangle scipy
from collections import defaultdict
from scipy.interpolate import PchipInterpolator

src, dst = sys.argv[1].rstrip("/\\"), sys.argv[2].rstrip("/\\")
v=np.array([[float(x) for x in l.split()[1:4]] for l in open(f"{src}/Wing.stl") if l.split()[:1]==["vertex"]]).reshape(-1,3,3)
ZT=5.0
cap=np.all(np.abs(v[:,:,2]-ZT)<1e-9,axis=1)
skin=v[~cap]
def key(p): return tuple(np.round(p,8))
def section(z0):
    segs=[]
    if z0 in (0.0,ZT):
        for t in skin:
            on=np.abs(t[:,2]-z0)<1e-9
            if on.sum()==2:
                i,j=np.where(on)[0]; segs.append((t[i],t[j]))
    else:
        zz=skin[:,:,2]
        while np.any(np.abs(zz-z0)<1e-8): z0+=3.7e-8
        m=(zz.min(1)<z0)&(zz.max(1)>z0)
        for t in skin[m]:
            pts=[]
            for a,b in ((0,1),(1,2),(2,0)):
                za,zb=t[a,2]-z0,t[b,2]-z0
                if za*zb<0:
                    ka,kb=sorted((key(t[a]),key(t[b])))
                    A,B=np.array(ka),np.array(kb)
                    s_=(A[2]-z0)/(A[2]-B[2]); pts.append((("e",ka,kb),A+s_*(B-A)))
            if len(pts)==2: segs.append(tuple(pts))
        adj=defaultdict(list); P={}
        for (ka,a),(kb,b) in segs:
            P[ka]=a;P[kb]=b; adj[ka].append(kb);adj[kb].append(ka)
        return chain(adj,P,z0)
    adj=defaultdict(list); P={}
    for a,b in segs:
        ka,kb=key(a),key(b); P[ka]=a;P[kb]=b
        if ka==kb: continue
        adj[ka].append(kb);adj[kb].append(ka)
    return chain(adj,P,z0)

def chain(adj,P,z0):
    bad=[k for k,n in adj.items() if len(n)!=2]
    assert not bad,(z0,len(bad))
    start=next(iter(adj)); loop=[start]; prev=None; cur=start
    while True:
        nxt=[n for n in adj[cur] if n!=prev][0]
        if nxt==start: break
        loop.append(nxt); prev,cur=cur,nxt
    assert len(loop)==len(adj)
    return np.array([P[k] for k in loop])[:,:2]
GAP=0.005        # TE base thickness / local chord
XB=0.80          # gap blended in over x/c = 0.8 .. 1
NS=161           # points per side (LE..TE)
NZ=201           # spanwise stations
NB=3             # points across TE base (incl. ends)

def resample(L):
    # start at TE, close loop, arc-length cubic spline
    te=L[:,0].argmax(); L=np.roll(L,-te,0); L=np.vstack([L,L[:1]])
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))]
    sp=PchipInterpolator(d,L)   # shape-preserving, no wiggles
    t=np.linspace(0,d[-1],40001); Q=sp(t)
    le=Q[:,0].argmin(); xle,xte=Q[le,0],max(Q[0,0],Q[-1,0]); c=xte-xle
    a,b=Q[:le+1][::-1],Q[le:]                # both from LE to TE
    up,lo=(a,b) if a[:,1].mean()>b[:,1].mean() else (b,a)
    u=np.linspace(0,1,NS); s=0.75*0.5*(1-np.cos(np.pi*u))+0.25*u
    xs=xle+c*s
    def f(side):
        side=side[np.r_[True,np.diff(side[:,0])>0]]
        return np.interp(xs,side[:,0],side[:,1])
    yu,yl=f(up),f(lo)
    yte=0.5*(yu[-1]+yl[-1]); yu[-1]=yl[-1]=yte  # close exactly before opening
    w=np.clip((s-XB)/(1-XB),0,1); w=w*w*(3-2*w)  # smoothstep
    yu=yu+0.5*GAP*c*w; yl=yl-0.5*GAP*c*w
    return xs,yu,yl,c

zs=np.linspace(0,ZT,NZ)
rings=[]
for z in zs:
    xs,yu,yl,c=resample(section(float(z)))
    base=np.linspace(yu[-1],yl[-1],NB)[1:-1]
    # loop: LE -> upper -> TE base -> lower -> (back to LE)
    ring=np.vstack([np.c_[xs,yu],np.c_[np.full(NB-2,xs[-1]),base],np.c_[xs[::-1],yl[::-1]][:-1]])
    rings.append(np.c_[ring,np.full(len(ring),z)])
R=np.array(rings)                          # (NZ, M, 3)
M=R.shape[1]
skin=[]
for k in range(NZ-1):
    for i in range(M):
        j=(i+1)%M
        a,b,c_,d=R[k,i],R[k,j],R[k+1,j],R[k+1,i]
        skin+= [[a,b,c_],[a,c_,d]]
skin=np.array(skin)

def cap_tris(loop2d, outer=None):
    n=len(loop2d); seg=[(i,(i+1)%n) for i in range(n)]; pts=list(loop2d); holes=[]
    if outer:
        x0,x1,y0,y1=outer; b=len(pts)
        pts+=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]; seg+=[(b,b+1),(b+1,b+2),(b+2,b+3),(b+3,b)]
        holes=[(0.5*(loop2d[:,0].min()+loop2d[:,0].max()), np.interp(0.5*(loop2d[:,0].min()+loop2d[:,0].max()),
               loop2d[:NS,0],0.5*(loop2d[:NS,1]+loop2d[::-1][:NS][::-1][:,1] if False else loop2d[:NS,1])))]
        # robust hole point: midpoint between upper and lower at mid-chord
        xm=holes[0][0]
        yu=np.interp(xm,loop2d[:NS,0],loop2d[:NS,1]); low=loop2d[NS+NB-2:][::-1]
        yl=np.interp(xm,low[:,0],low[:,1]); holes=[(xm,0.5*(yu+yl))]
    tri=dict(vertices=np.array(pts),segments=np.array(seg))
    if holes: tri["holes"]=np.array(holes)
    r=triangle.triangulate(tri,"pq28Y" if outer else "pq20Y")
    V=r["vertices"]; assert np.allclose(V[:n],loop2d)
    return V,r["triangles"]

# tip cap at z=ZT, root hole in symmetry plane z=0
V,T=cap_tris(R[-1,:,:2]); tip=np.array([[[*V[i],ZT] for i in t] for t in T])
V,T=cap_tris(R[0,:,:2],(-10,20,-10,10)); sym=np.array([[[*V[i],0.0] for i in t] for t in T])

def orient(tris, want):     # want: callable giving desired normal direction per tri
    n=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
    flip=np.einsum("ij,ij->i",n,want(tris))<0
    tris[flip]=tris[flip][:,::-1]; return tris
sym=orient(sym,lambda t:np.tile([0,0,-1.0],(len(t),1)))     # out of fluid (-z), as original
tip=orient(tip,lambda t:np.tile([0,0,-1.0],(len(t),1)))     # into the wing (out of fluid)
# skin: normals into the wing (out of fluid), consistent with original Wing.stl
n=np.cross(skin[:,1]-skin[:,0],skin[:,2]-skin[:,0])
cen=skin.mean(1); ring_c=np.array([R[min(int(round(z/ZT*(NZ-1))),NZ-1)][:,:2].mean(0) for z in cen[:,2]])
outward=np.c_[cen[:,:2]-ring_c,np.zeros(len(cen))]
if np.einsum("ij,ij->i",n,outward).mean()>0: skin=skin[:,::-1]
wing=np.concatenate([skin,tip])

def write(fn,name,tris):
    with open(fn,"w") as f:
        f.write(f"solid {name}\n")
        for t in tris:
            n=np.cross(t[1]-t[0],t[2]-t[0]); n/=np.linalg.norm(n)+1e-300
            f.write(f"facet normal {n[0]:.6g} {n[1]:.6g} {n[2]:.6g}\n outer loop\n")
            for p in t: f.write(f"  vertex {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
            f.write(" endloop\nendfacet\n")
        f.write(f"endsolid {name}\n")
import os; os.makedirs(dst,exist_ok=True)
write(f"{dst}/Wing.stl","Wing",wing)
write(f"{dst}/Symmetry_Wall.stl","Symmetry_Wall",sym)
for n in ["Inlet","Outlet","Top","Bottom","Side"]:          # domain faces, only if present (cfMesh route)
    try: shutil.copy(f"{src}/{n}.stl", f"{dst}/{n}.stl")
    except FileNotFoundError: pass
print("wing tris",len(wing),"symmetry tris",len(sym))
print("TE base root/tip (mm): %.2f %.2f"%(1e3*(R[0,NS-1,1]-R[0,NS+NB-2,1]),1e3*(R[-1,NS-1,1]-R[-1,NS+NB-2,1])))
print("wrote",dst)
