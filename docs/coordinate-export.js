/* Export the solved, coordinate-dependent 3D velocity field, in SI units. */
(function(root){
"use strict";
function python(m,U){
 const intro=`"""AeroLab V4.3 — solved velocity field, V(x,y,z), in SI units.
Use exterior points only. Steady, incompressible, inviscid educational model.
The geometry and solved coefficients are frozen at export; re-export after changes.
No external packages are needed. Example: print(V(1.0, 2.0, 3.0)).
"""
import math
U = ${JSON.stringify(U)}
`;
 const vectors=`
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def add(a,b): return tuple(x+y for x,y in zip(a,b))
def mul(a,k): return tuple(x*k for x in a)
def norm(a): return math.hypot(*a)
def unit(a): return mul(a,1/max(norm(a),1e-12))
def cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
`;
 let body;
 if(m.kind==="sphere"){
 body=`
a = ${JSON.stringify(m.a)}
def V(x,y,z):
    r = max(math.hypot(x,y,z),a+0.000001)
    k = a**3/(2*r**3)
    return (U*(1+k*(1-3*x*x/r**2)), -3*U*k*x*y/r**2, -3*U*k*x*z/r**2)
`;
 }else{
 const panels=m.rows.map(r=>[r.slice(1,4),r.slice(4,7),r.slice(7,10),r[10]]);
 const segments=m.segments.map(r=>[r.slice(1,4),r.slice(4,7),r[7],r[8]]);
 body=vectors+`
# (vertex A, vertex B, vertex C, sigma/U) for every source triangle
PANELS = ${JSON.stringify(panels)}
# (endpoint A, endpoint B, Gamma/U, regularization core in m)
VORTICES = ${JSON.stringify(segments)}

def prepare(a,b,c,sigma):
    vertices=(a,b,c)
    d=cross(sub(b,a),sub(c,a))
    area=0.5*norm(d)
    n=unit(d)
    centroid=mul(add(add(a,b),c),1/3)
    edges=[sub(vertices[(k+1)%3],vertices[k]) for k in range(3)]
    lengths=[norm(e) for e in edges]
    outward=[cross(mul(e,1/max(l,1e-12)),n) for e,l in zip(edges,lengths)]
    return vertices,n,centroid,area,lengths,outward,36*max(lengths)**2,sigma

DATA=[prepare(*panel) for panel in PANELS]

def influence(x,y,z,t):
    vertices,n,centroid,area,lengths,outward,threshold,sigma=t
    p=(x,y,z)
    r=sub(p,centroid)
    r2=dot(r,r)
    if r2>threshold:
        return mul(r,area/(4*math.pi*max(r2**1.5,1e-12)))
    a,b,c=[sub(vertex,p) for vertex in vertices]
    A,B,C=norm(a),norm(b),norm(c)
    den=A*B*C+dot(a,b)*C+dot(b,c)*A+dot(c,a)*B
    d=-dot(a,n)
    omega=0 if abs(d)<1e-12*max(1,*lengths) else -2*math.atan2(dot(a,cross(b,c)),den)
    ds=(A+B,B+C,C+A)
    L=[math.log1p(2*l/max(d-l,1e-14*max(l,1e-5))) for d,l in zip(ds,lengths)]
    return tuple((sum(L[j]*outward[j][k] for j in range(3))+omega*n[k])/(4*math.pi) for k in range(3))

def vortex(x,y,z,a,b,gamma,core):
    p=(x,y,z)
    r1,r2,r0=sub(p,a),sub(p,b),sub(b,a)
    c=cross(r1,r2)
    denominator=dot(c,c)+core**2*dot(r0,r0)
    factor=(gamma/(4*math.pi))*dot(r0,sub(unit(r1),unit(r2)))/max(denominator,1e-12)
    return mul(c,factor)

def V(x,y,z):
    # V/U = freestream + vortex segments + all source triangle contributions.
    v=(1.0,0.0,0.0)
    for a,b,gamma,core in VORTICES:
        v=add(v,vortex(x,y,z,a,b,gamma,core))
    for t in DATA:
        v=add(v,mul(influence(x,y,z,t),t[-1]))
    return mul(v,U)
`;
 }
 return intro+body+`
def Vx(x,y,z): return V(x,y,z)[0]
def Vy(x,y,z): return V(x,y,z)[1]
def Vz(x,y,z): return V(x,y,z)[2]

if __name__ == "__main__":
    import sys
    if len(sys.argv)==4:
        print(V(*map(float,sys.argv[1:])))
    else:
        print("Usage: python AeroLab_velocity_field.py x y z")
`;
}
const api={python};if(typeof module!=="undefined")module.exports=api;else root.AeroCoordinateExport=api;
})(typeof self!=="undefined"?self:globalThis);
