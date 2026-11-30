#!/usr/bin/env python3
#   python3 tools/extend_wing_root.py STL/Wing.stl constant/geometry/Wing.stl 0.02
# extend the open wing root 20 mm below z=0 so the wing cuts cleanly through
# the symmetry plane (snappyHexMesh dislikes a surface edge lying exactly on a boundary)
import sys, numpy as np
from collections import Counter
src, dst, ext = sys.argv[1], sys.argv[2], float(sys.argv[3])
v=np.array([[float(x) for x in l.split()[1:4]] for l in open(src) if l.split()[:1]==["vertex"]]).reshape(-1,3,3)
key=lambda p: tuple(np.round(p,9))
E=Counter(); D={}
for t in v:
    for a,b in ((0,1),(1,2),(2,0)):
        k=tuple(sorted((key(t[a]),key(t[b])))); E[k]+=1; D[k]=(t[a],t[b])
open_=[D[k] for k,c in E.items() if c==1]
assert all(abs(a[2])<1e-9 and abs(b[2])<1e-9 for a,b in open_), "open edges not all at the root"
new=[]
for a,b in open_:                                  # keep orientation of the owning triangle
    a2=a.copy(); a2[2]=-ext; b2=b.copy(); b2[2]=-ext
    new+=[[b,a,a2],[b,a2,b2]]
T=np.concatenate([v,np.array(new)])
# make the strip consistent with the wing orientation
E2=Counter()
for t in T:
    for a,b in ((0,1),(1,2),(2,0)): E2[(key(t[a]),key(t[b]))]+=1
if any(c>1 for c in E2.values()):
    T=np.concatenate([v,np.array(new)[:,::-1]])
with open(dst,"w") as f:
    f.write("solid Wing\n")
    for t in T:
        n=np.cross(t[1]-t[0],t[2]-t[0]); n/=np.linalg.norm(n)+1e-300
        f.write(f"facet normal {n[0]:.6g} {n[1]:.6g} {n[2]:.6g}\n outer loop\n")
        for p in t: f.write(f"  vertex {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
        f.write(" endloop\nendfacet\n")
    f.write("endsolid Wing\n")
print("root edges",len(open_),"triangles",len(T))
