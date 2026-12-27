#!/usr/bin/env python3
"""
AeroLab | Interactive aerodynamics laboratory for aerospace students
Run: python AeroLab.py
Install dependencies: python -m pip install numpy scipy matplotlib vtk Pillow
Windows: py -m pip install numpy scipy matplotlib vtk Pillow; py AeroLab.py
Headless verification: python AeroLab.py --self-test
Export example plots: python AeroLab.py --demo ./aerolab_demo

This is an instructional incompressible, inviscid solver and low-order
performance model, not a certified CFD/flight-design tool.
All calculations use SI units, unless marked nondimensional.
"""
from __future__ import annotations
import sys
import math
import csv
import argparse
import webbrowser
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve
from scipy.special import roots_legendre
from scipy.integrate import trapezoid
from matplotlib.path import Path as MplPath

NASA_GEOMETRY = "https://ntrs.nasa.gov/citations/19970008124"
NASA_POLARS = "https://ntrs.nasa.gov/search.jsp?R=19930090976"
NASA_DATA = {
    "0012": "https://ntrs.nasa.gov/api/citations/19930084501/downloads/19930084501.pdf?attachment=true#page=3",
    "2412": "https://ntrs.nasa.gov/archive/nasa/casi.ntrs.nasa.gov/19840020667.pdf",
    "4412": "https://ntrs.nasa.gov/citations/19790012839",
}
NASA_FLAPS = "https://www.nasa.gov/wp-content/uploads/2023/06/parts-of-an-airplane-9-12.pdf#page=14"
NASA_LD = "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/Lift-to-Drag-Ratio/"
NASA_FLAP_EXPERIMENT = "https://ntrs.nasa.gov/citations/19880035234"
AIRFOILS = list(NASA_DATA)
FLAPS = ["None", "Plain", "Split", "Slotted", "Fowler"]
SHAPES = ["Sphere", "Cube", "Cylinder", "Ellipsoid", "Airfoil wing", "Aircraft"]
EPS = 1e-12
BG = "#f5f8fa"
INK = "#152b3d"
MUTED = "#506778"
TEAL = "#007f83"
BLUE = "#2369a6"
ORANGE = "#c45b25"
PURPLE = "#6e4ca5"
GRID = "#dbe5ea"

def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), EPS)

def naca(code, n=65, closed=True):
    """Four-digit NACA geometry generated analytically (NASA TM-4741 family).
    Returns upper/lower points ordered LE->TE, with cosine spacing."""
    m, p, t = int(code[0])/100, int(code[1])/10, int(code[2:])/100
    x = (1-np.cos(np.linspace(0,np.pi,n)))/2
    yc=np.zeros_like(x); dy=np.zeros_like(x)
    if m and p:
        a=x<p
        yc[a]=m/p**2*(2*p*x[a]-x[a]**2)
        yc[~a]=m/(1-p)**2*((1-2*p)+2*p*x[~a]-x[~a]**2)
        dy[a]=2*m/p**2*(p-x[a]); dy[~a]=2*m/(1-p)**2*(p-x[~a])
    yt=5*t*(.2969*np.sqrt(x)-.126*x-.3516*x**2+.2843*x**3-(.1036 if closed else .1015)*x**4)
    th=np.arctan(dy)
    return np.c_[x-yt*np.sin(th),yc+yt*np.cos(th)],np.c_[x+yt*np.sin(th),yc-yt*np.cos(th)]

def camber(code, x):
    x=np.asarray(x); m=int(code[0])/100; p=int(code[1])/10
    if not m or not p: return np.zeros_like(x)
    return np.where(x<p,m/p**2*(2*p*x-x*x),m/(1-p)**2*((1-2*p)+2*p*x-x*x))

def flap_surrogate(code, flap, delta, hinge, n=55):
    """Single-element aerodynamic geometry, smoothed around the hinge.
    Multi-element flaps use this explicitly labelled surrogate in flow view."""
    upper, lower=naca(code,n)
    if flap!="None" and abs(delta)>0:
        pivot=np.array([hinge,float(camber(code,hinge))])
        for pts in (upper,lower):
            # Blend the rotation around the hinge to avoid mesh self-intersections.
            w=np.clip((pts[:,0]-hinge+.035)/.07,0,1)
            theta=-np.deg2rad(delta)*w
            x,y=(pts-pivot).T
            pts[:]=np.c_[x*np.cos(theta)-y*np.sin(theta),x*np.sin(theta)+y*np.cos(theta)]+pivot
    # Closed CCW contour, TE->upper->LE->lower->TE.
    return np.vstack([upper[::-1],lower[1:]])

class AirfoilPanel:
    """2D Hess-Smith constant-source / global vortex sheet; Kutta at TE.
    All geometry nondimensional; velocities normalized by U until evaluation."""
    def __init__(self, code="2412", flap="None", delta=0, hinge=.75, n=55):
        self.poly=flap_surrogate(code, flap, delta, hinge,n)
        self.poly[-1]=self.poly[0]
        self.a=self.poly[:-1]; self.b=self.poly[1:]
        d=self.b-self.a
        self.length=np.linalg.norm(d,axis=1)
        self.t=d/self.length[:,None]
        self.n=np.c_[self.t[:,1],-self.t[:,0]]
        self.c=(self.a+self.b)/2
        sv=self.source_influence(self.c, own=True)
        vv=np.stack([-sv[:,:,1],sv[:,:,0]],axis=-1)
        self.vortex_sum=vv.sum(axis=1)
        self.normal_matrix=np.einsum('ijk,ik->ij',sv,self.n)
        self.tangent_matrix=np.einsum('ijk,ik->ij',sv,self.t)
        N=len(self.a); A=np.empty((N+1,N+1))
        A[:-1,:-1]=self.normal_matrix
        A[:-1,-1]=np.sum(self.vortex_sum*self.n,axis=1)
        A[-1,:-1]=self.tangent_matrix[0]+self.tangent_matrix[-1]
        A[-1,-1]=np.dot(self.vortex_sum[0],self.t[0])+np.dot(self.vortex_sum[-1],self.t[-1])
        self.A=A

    def source_influence(self, pts, own=False):
        r=np.asarray(pts)[:,None,:]-self.a[None,:,:]
        x=np.sum(r*self.t,axis=2); y=np.sum(r*self.n,axis=2)
        xx=x-self.length
        u=.25/np.pi*np.log(np.maximum(x*x+y*y,EPS)/np.maximum(xx*xx+y*y,EPS))
        ang=np.arctan2(y,xx)-np.arctan2(y,x)
        v=((ang+np.pi)%(2*np.pi)-np.pi)/(2*np.pi)
        if own:
            np.fill_diagonal(u,0); np.fill_diagonal(v,.5)
        return u[:,:,None]*self.t+v[:,:,None]*self.n

    def set_angle(self, alpha):
        ar=np.deg2rad(alpha); self.wind=np.array([np.cos(ar),np.sin(ar)])
        rhs=np.r_[-self.n@self.wind,-(self.t[0]+self.t[-1])@self.wind]
        q=solve(self.A,rhs,check_finite=False)
        self.sigma=q[:-1]; self.gamma=q[-1]
        self.vt=self.t@self.wind+self.tangent_matrix@self.sigma+self.gamma*np.sum(self.vortex_sum*self.t,axis=1)
        self.cp=1-self.vt**2
        force=-(self.cp*self.length)@self.n
        self.cl=float(force@np.array([-self.wind[1],self.wind[0]]))
        self.cd_ideal=float(force@self.wind)
        self.bc=np.max(np.abs(self.n@self.wind+self.normal_matrix@self.sigma+self.gamma*np.sum(self.vortex_sum*self.n,axis=1)))
        return self

    def velocity(self,pts):
        pts=np.asarray(pts).reshape(-1,2)
        result=[]
        for k in range(0,len(pts),1000):
            sv=self.source_influence(pts[k:k+1000])
            v=np.einsum('ijk,j->ik',sv,self.sigma)
            v+=self.gamma*np.stack([-sv[:,:,1],sv[:,:,0]],axis=-1).sum(axis=1)
            result.append(v+self.wind)
        return np.concatenate(result) if result else np.empty((0,2))

    def inside(self, pts):
        return MplPath(self.poly).contains_points(pts,radius=.004)

@dataclass
class Elementary:
    kind: str="Uniform flow"
    U: float=10.
    angle: float=0.
    Q: float=12.
    gamma: float=12.
    kappa: float=10.
    x0: float=0.
    y0: float=0.

    def evaluate(self,x,y, protect=1e-12):
        """phi, psi, u, v. Counterclockwise positive circulation; u=psi_y."""
        x=np.asarray(x,dtype=float)-self.x0; y=np.asarray(y,dtype=float)-self.y0
        r2=np.maximum(x*x+y*y,protect); th=np.arctan2(y,x)
        a=np.deg2rad(self.angle); c=np.cos(a); s=np.sin(a)
        phi=np.zeros_like(x); psi=np.zeros_like(x); u=np.zeros_like(x); v=np.zeros_like(x)
        kind=self.kind
        if kind in ("Uniform flow","Superposition","Uniform + doublet (cylinder)"):
            phi+=self.U*(x*c+y*s); psi+=self.U*(y*c-x*s); u+=self.U*c; v+=self.U*s
        if kind in ("Point source","Point sink","Superposition"):
            q=(-abs(self.Q) if kind=="Point sink" else abs(self.Q) if kind=="Point source" else self.Q)/(2*np.pi)
            phi+=q*.5*np.log(r2/1.0); psi+=q*th; u+=q*x/r2; v+=q*y/r2
        if kind in ("Free vortex","Superposition"):
            g=self.gamma/(2*np.pi)
            phi+=g*th; psi-=g*.5*np.log(r2/1.0); u-=g*y/r2; v+=g*x/r2
        if kind in ("Doublet","Superposition","Uniform + doublet (cylinder)"):
            # kappa includes the 1/(2*pi) factor in its definition.
            k=self.kappa; dot=x*c+y*s; cross=y*c-x*s
            phi+=k*dot/r2; psi-=k*cross/r2
            u+=k*(c/r2-2*x*dot/r2**2); v+=k*(s/r2-2*y*dot/r2**2)
        return phi,psi,u,v

    def masked(self,x,y):
        r=np.hypot(np.asarray(x)-self.x0,np.asarray(y)-self.y0)
        if self.kind=="Uniform flow": return np.zeros_like(r,dtype=bool)
        rad=.09
        if self.kind=="Uniform + doublet (cylinder)" and self.kappa>0 and self.U>0:
            rad=max(rad,np.sqrt(self.kappa/self.U))
        return r<=rad

    def formula(self):
        return {
            "Uniform flow": "φ = U (X cosθ + Y sinθ)\nψ = U (Y cosθ − X sinθ)",
            "Point source": "φ = Q/(2π) ln(r/1 m)\nψ = Q θp/(2π), Q > 0",
            "Point sink": "φ = Q/(2π) ln(r/1 m)\nψ = Q θp/(2π), Q < 0",
            "Free vortex": "φ = Γ θp/(2π)\nψ = −Γ/(2π) ln(r/1 m)",
            "Doublet": "φ = κ (X cosθ + Y sinθ)/r²\nψ = −κ (Y cosθ − X sinθ)/r²",
            "Superposition": "φ = Σ φᵢ   |   ψ = Σ ψᵢ\nV = ∇φ, u = ∂ψ/∂y, v = −∂ψ/∂x",
            "Uniform + doublet (cylinder)": "φ = U X′ + κ X′/r²\nψ = U Y′ − κ Y′/r²\nCylinder radius a = √(κ/U) for κ > 0",
        }[self.kind]

def smooth_min(a,b,k):
    h=np.maximum(k-np.abs(a-b),0)/max(k,EPS)
    return np.minimum(a,b)-.25*k*h*h


class AircraftGeometry:
    """Continuous parametric union of fuselage, NACA wing and empennage.
    The contour is meshed with an isosurface algorithm, not a voxel skin.
    Coordinates: nose at negative x; y spanwise; z upwards."""
    def __init__(self,body):
        from scipy.interpolate import PchipInterpolator
        self.body=body; self.L=body.size; self.b=body.span; self.c=body.chord
        self.wing_only=body.shape=="Airfoil wing"
        self.taper=.60
        self.root=2*self.c/(1+self.taper); self.tip=self.taper*self.root
        self.sweep=.115; self.dihedral=.07
        self.xle=(-.12*self.L-.50*self.root) if not self.wing_only else -.53*self.root
        self.zwing=-.026*self.L if not self.wing_only else 0.
        self.fuse_y=.068*self.L; self.fuse_z=.079*self.L
        self.rad=PchipInterpolator([0,.018,.058,.12,.22,.43,.60,.76,.88,.97,1],
            [0,.32,.65,.87,.99,1,.95,.72,.40,.115,0])
        self.tailspan=.36*self.b
        self.tailroot=min(.44*self.c,.19*self.L)
        self.tailx=.295*self.L
        self.tailz=.035*self.L
        self.finheight=.195*self.L
        self.finroot=.235*self.L
        self.finx=.235*self.L
        self.finz=.015*self.L
        self.profiles={}
        for code in {body.code,"0012","0010"}:
            u,l=naca(code,220)
            # Fixed x interpolation of the actual surface ordinates.
            self.profiles[code]=(np.maximum.accumulate(u[:,0]),u[:,1],np.maximum.accumulate(l[:,0]),l[:,1])
        if self.wing_only:
            self.bounds=np.array([max(abs(self.xle),abs(self.xle+self.sweep*self.b/2+self.tip),abs(self.xle+self.root)),self.b/2,self.dihedral*self.b/2+.12*self.root])
        else:
            self.bounds=np.array([max(self.L/2,abs(self.xle),abs(self.xle+self.root),abs(self.xle+self.sweep*self.b/2+self.tip)),self.b/2,max(.24*self.L,self.dihedral*self.b/2+.12*self.root)])
        profile=flap_surrogate(body.code,body.flap,body.delta,body.hinge,220)
        upper,lower=profile[219::-1],profile[219:]
        self.wing_profile=(np.maximum.accumulate(upper[:,0]),upper[:,1],np.maximum.accumulate(lower[:,0]),lower[:,1])
        self.bounds[2]=max(self.bounds[2],self.root*np.max(abs(profile[:,1]))+self.dihedral*self.b/2)
        self.blend=.018*min(self.c,self.L)

    def foil_field(self,x,s,z,root,semi,taper,sweep,dihedral,xle,zbase,code):
        a=np.abs(s); eta=np.clip(a/semi,0,1)
        chord=root*(1-(1-taper)*eta)
        xc=(x-(xle+sweep*a))/chord
        zz=z-zbase-dihedral*a
        ux,uz,lx,lz=self.wing_profile if semi==self.b/2 else self.profiles[code]
        top=np.interp(xc,ux,uz)*chord; bottom=np.interp(xc,lx,lz)*chord
        return np.maximum.reduce(np.broadcast_arrays(-xc*chord,(xc-min(ux[-1],lx[-1]))*chord,a-semi,zz-top,bottom-zz))

    def field(self,x,y,z):
        x,y,z=np.broadcast_arrays(x,y,z)
        w=self.foil_field(x,y,z,self.root,self.b/2,self.taper,self.sweep,self.dihedral,self.xle,self.zwing,self.body.code)
        if self.wing_only:return w
        t=(x+self.L/2)/self.L; tc=np.clip(t,0,1); rr=self.rad(tc)
        zc=.026*self.L*np.clip((tc-.58)/.42,0,1)**1.7
        f=np.maximum.reduce([((y/self.fuse_y)**2+((z-zc)/self.fuse_z)**2)**.5*self.fuse_y-rr*self.fuse_y,-t*self.L,(t-1)*self.L])
        tail=self.foil_field(x,y,z,self.tailroot,self.tailspan/2,.58,.22,.045,self.tailx,self.tailz,"0012")
        zz=z-self.finz; eta=np.clip(zz/self.finheight,0,1)
        chord=self.finroot*(1-.58*eta); xc=(x-self.finx-.38*zz)/chord
        ux,uz,lx,lz=self.profiles["0010"]
        up=np.interp(xc,ux,uz)*chord;lo=np.interp(xc,lx,lz)*chord
        fin=np.maximum.reduce([-xc*chord,(xc-min(ux[-1],lx[-1]))*chord,-zz,zz-self.finheight,y-up,lo-y])
        return smooth_min(smooth_min(smooth_min(f,w,self.blend),tail,self.blend),fin,self.blend)

    def contains(self,p):
        p=np.asarray(p).reshape(-1,3)
        return self.field(*p.T)<=0

    def loft_render_mesh(self):
        """High-detail CAD-like lofts evaluated directly from the same
        component parameters used in the continuous solver contour.
        The source-panel union has small numerical junction fillets;
        the rendering lofts meet by overlap and retain clean analytic edges."""
        import vtk
        from vtkmodules.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
        append=vtk.vtkAppendPolyData()
        def ring_mesh(rings,ends=None):
            rings=np.asarray(rings);m,n,_=rings.shape
            v=rings.reshape(-1,3);ids=np.arange(m*n).reshape(m,n)
            nxt=np.roll(ids,-1,axis=1)
            a,b,c,d=ids[:-1].ravel(),ids[1:].ravel(),nxt[1:].ravel(),nxt[:-1].ravel()
            tri=np.vstack([np.c_[a,b,c],np.c_[a,c,d]])
            v=np.vstack([v, rings[0].mean(0) if ends is None else ends[0],rings[-1].mean(0) if ends is None else ends[1]])
            cap1=np.c_[np.full(n,m*n),nxt[0],ids[0]]
            cap2=np.c_[np.full(n,m*n+1),ids[-1],nxt[-1]]
            tri=np.vstack([tri,cap1,cap2])
            T=v[tri];signed=np.einsum("ij,ij->i",T[:,0],np.cross(T[:,1],T[:,2])).sum()
            if signed<0:tri=tri[:,[0,2,1]]
            pd=vtk.vtkPolyData();pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(v,deep=True));pd.SetPoints(pts)
            cell=vtk.vtkCellArray();offsets=np.arange(0,tri.size+1,3,dtype=np.int64)
            cell.SetData(numpy_to_vtkIdTypeArray(offsets,deep=True),numpy_to_vtkIdTypeArray(tri.astype(np.int64).ravel(),deep=True));pd.SetPolys(cell)
            append.AddInputData(pd)
        def section(code,n):
            u,l=naca(code,n)
            return np.vstack([u[::-1],l[1:-1]])
        def foil(root,semispan,taper,sweep,dihedral,le,base,code,stations,n,vertical=False):
            line=np.linspace(0,semispan,stations) if vertical else np.linspace(-semispan,semispan,stations)
            if vertical:pos=line
            else:pos=np.abs(line)
            c=root*(1-(1-taper)*pos/semispan)
            prof=flap_surrogate(code,self.body.flap,self.body.delta,self.body.hinge,n)[:-1] if stations==57 else section(code,n)
            x=le+sweep*pos[:,None]+c[:,None]*prof[None,:,0]
            q=base+dihedral*pos[:,None]+c[:,None]*prof[None,:,1]
            span=np.broadcast_to(line[:,None],x.shape)
            rings=np.stack([x,q,span+base],axis=-1) if vertical else np.stack([x,span,q],axis=-1)
            if vertical:
                # base is z coordinate; profile is along y with zero offset.
                rings[:,:,1]-=base
            ring_mesh(rings)
        if not self.wing_only:
            x=self.L*(np.linspace(.00045,.99955,81)-.5)
            f=(x+self.L/2)/self.L;r=self.rad(f);zc=.026*self.L*np.clip((f-.58)/.42,0,1)**1.7
            t=np.linspace(0,2*np.pi,60,endpoint=False)
            X=np.broadcast_to(x[:,None],(len(x),len(t)))
            Y=r[:,None]*self.fuse_y*np.cos(t);Z=zc[:,None]+r[:,None]*self.fuse_z*np.sin(t)
            ring_mesh(np.stack([X,Y,Z],axis=-1),ends=([-self.L/2,0,0],[self.L/2,0,.026*self.L]))
        foil(self.root,self.b/2,self.taper,self.sweep,self.dihedral,self.xle,self.zwing,self.body.code,57,43)
        if not self.wing_only:
            foil(self.tailroot,self.tailspan/2,.58,.22,.045,self.tailx,self.tailz,"0012",27,25)
            foil(self.finroot,self.finheight,.42,.38,0.,self.finx,self.finz,"0010",25,25,vertical=True)
        append.Update()
        norms=vtk.vtkPolyDataNormals();norms.SetInputConnection(append.GetOutputPort());norms.ConsistencyOn();norms.SplittingOff();norms.ComputePointNormalsOn();norms.ComputeCellNormalsOff();norms.Update()
        out=vtk.vtkPolyData();out.DeepCopy(norms.GetOutput());return out


    def build_mesh(self,resolution):
        import vtk
        from vtkmodules.util.numpy_support import numpy_to_vtk,vtk_to_numpy
        # The rendering surface is fine; a decimated closed mesh of the same
        # continuous contour provides the source panel boundary condition.
        b=self.bounds
        step=min(self.c*.025,self.L*.018, max(b)*.018)
        step=max(step,float(np.cbrt(np.prod(2*b+.01)/4_000_000)))
        step=max(step,1e-4)
        dims=np.ceil(2*b/step).astype(int)+7
        origin=-step*(dims-1)/2
        xx=origin[0]+np.arange(dims[0])*step; yy=origin[1]+np.arange(dims[1])*step; zz=origin[2]+np.arange(dims[2])*step
        field=np.empty((dims[2],dims[1],dims[0]),dtype=np.float32)
        for k in range(0,dims[2],8):
            field[k:k+8]=self.field(xx[None,None,:],yy[None,:,None],zz[k:k+8,None,None])
        image=vtk.vtkImageData(); image.SetOrigin(*origin); image.SetSpacing(step,step,step); image.SetDimensions(*map(int,dims))
        scalars=numpy_to_vtk(field.ravel(),deep=True);scalars.SetName("implicit aircraft surface");image.GetPointData().SetScalars(scalars)
        contour=vtk.vtkFlyingEdges3D(); contour.SetInputData(image);contour.SetValue(0,0.0);contour.ComputeNormalsOff();contour.Update()
        clean=vtk.vtkCleanPolyData();clean.SetInputConnection(contour.GetOutputPort());clean.Update()
        connectivity=vtk.vtkPolyDataConnectivityFilter();connectivity.SetInputConnection(clean.GetOutputPort())
        connectivity.SetExtractionModeToLargestRegion();connectivity.Update()
        # Small nonshrinking isotropic smoothing removes extraction-grid
        # artifacts near the thin trailing edges, without voxel/block faces.
        fair=vtk.vtkWindowedSincPolyDataFilter();fair.SetInputConnection(connectivity.GetOutputPort())
        fair.SetNumberOfIterations(23);fair.SetPassBand(.11);fair.NormalizeCoordinatesOn();fair.FeatureEdgeSmoothingOff();fair.BoundarySmoothingOff();fair.NonManifoldSmoothingOn();fair.Update()
        normal=vtk.vtkPolyDataNormals();normal.SetInputConnection(fair.GetOutputPort());normal.AutoOrientNormalsOn();normal.ConsistencyOn();normal.SplittingOff();normal.ComputePointNormalsOn();normal.Update()
        high=vtk.vtkPolyData();high.DeepCopy(normal.GetOutput())
        self.visual_mesh=self.loft_render_mesh()
        # The isolated wing loft already has closed caps, including deflected tips.
        if self.wing_only:high=self.visual_mesh
        # Conservative triangle count: exact integrals scale as N².
        target=760+int((max(9,min(17,resolution))-9)*90)
        dec=vtk.vtkQuadricDecimation();dec.SetInputData(high);dec.VolumePreservationOn()
        dec.SetTargetReduction(max(0.,1-target/max(high.GetNumberOfCells(),1)));dec.Update()
        normals=vtk.vtkPolyDataNormals();normals.SetInputConnection(dec.GetOutputPort());normals.AutoOrientNormalsOn();normals.ConsistencyOn();normals.SplittingOff()
        normals.ComputePointNormalsOff();normals.ComputeCellNormalsOn();normals.Update()
        mesh=normals.GetOutput()
        pts=vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
        cells=vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1,3)
        tri=pts[cells].copy()
        vol=np.einsum("ij,ij->i",tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()/6
        if vol<0:tri=tri[:,[0,2,1],:]
        cr=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=.5*np.linalg.norm(cr,axis=1)
        ok=area>1e-11*max(b)**2
        self.triangles=tri[ok]
        self.areas=area[ok];self.normals=cr[ok]/(2*self.areas[:,None]);self.centers=self.triangles.mean(axis=1)
        self.mesh_step=step; self.mesh_count=self.visual_mesh.GetNumberOfCells()
        # Connectivity diagnostic. A zero count means a closed manifold mesh.
        edges=vtk.vtkFeatureEdges();edges.SetInputData(mesh);edges.BoundaryEdgesOn();edges.NonManifoldEdgesOn();edges.FeatureEdgesOff();edges.ManifoldEdgesOff();edges.Update()
        self.open_edges=int(edges.GetOutput().GetNumberOfCells())
        return self


class TriangleInfluence:
    """Exact integral of a constant source over each planar triangle.
    Velocity = boundary edge-integrals (tangential) + signed solid angle
    (normal); potential follows from the planar divergence identity."""
    def __init__(self,triangles,normals):
        self.tri=triangles;self.normals=normals
        self.edges=np.roll(triangles,-1,axis=1)-triangles
        self.length=np.linalg.norm(self.edges,axis=2)
        self.m=np.cross(self.edges/np.maximum(self.length[:,:,None],EPS),normals[:,None,:])

    def __call__(self,points,potential=False):
        q=np.asarray(points,float).reshape(-1,3)
        r=self.tri[None,:,:,:]-q[:,None,None,:]
        R=np.linalg.norm(r,axis=3)
        # Signed solid angle for oriented triangle, using point->vertex vectors.
        a,b,c=r[:,:,0],r[:,:,1],r[:,:,2]
        det=np.einsum("ijk,ijk->ij",a,np.cross(b,c))
        den=R[:,:,0]*R[:,:,1]*R[:,:,2]+np.einsum("ijk,ijk->ij",a,b)*R[:,:,2]+np.einsum("ijk,ijk->ij",b,c)*R[:,:,0]+np.einsum("ijk,ijk->ij",c,a)*R[:,:,1]
        z=-np.einsum("ijk,jk->ij",a,self.normals)
        omega=-2*np.arctan2(det,den)
        # Coplanar influence is a principal value; the exterior jump is set
        # explicitly at the collocation diagonal by TunnelFlow.
        omega=np.where(np.abs(z)<1e-12*np.maximum(self.length.max(axis=1),1),0.,omega)
        rr=R+np.roll(R,-1,axis=2); e=self.length[None,:,:]
        log=np.log1p(2*e/np.maximum(rr-e,1e-14*np.maximum(e,1e-5)))
        vel=np.einsum("ijk,jkl->ijl",log,self.m)+omega[:,:,None]*self.normals
        if potential:
            dist=np.einsum("ijkl,jkl->ijk",r,self.m)
            inte=np.sum(dist*log,axis=2)-z*omega
            return vel/(4*np.pi),-inte/(4*np.pi)
        return vel/(4*np.pi),None


@dataclass
class Body:
    shape: str
    size: float=2.
    code: str="2412"
    span: float=4.
    chord: float=1.
    resolution: int=14
    flap: str="None"
    delta: float=0.
    hinge: float=.75
    vortex: bool=False

    def __post_init__(self):
        self.r=self.size/2
        # x downstream, y spanwise, z up. For airplane, x=0 at fuselage center.
        if self.shape=="Airfoil wing":
            self.bounds=np.array([self.chord/2,self.span/2,.15*self.chord])
        elif self.shape=="Aircraft":
            self.bounds=np.array([max(self.r,.10*self.size+self.chord/2),max(self.span/2,self.size*.1),self.size*.20])
        elif self.shape=="Cylinder":
            self.bounds=np.array([self.r,self.r,self.r])
        elif self.shape=="Ellipsoid":
            self.bounds=np.array([self.r,self.r*.70,self.r*.48])
        else: self.bounds=np.array([self.r,self.r,self.r])
        # At least 2 cells across nominal thin wing; keep panel counts practical.
        self.h=max(np.max(self.bounds)*2/(self.resolution if self.resolution%2 else self.resolution+1), self.chord*.045 if self.shape in ("Airfoil wing","Aircraft") else 0)
        self.smooth=self.shape in ("Airfoil wing","Aircraft")
        if self.smooth:
            self.geometry=AircraftGeometry(self)
            self.bounds=self.geometry.bounds.copy()
            self.h=min(self.chord*.10,max(self.bounds)*.045)

    def contains(self,pts):
        P=np.asarray(pts).reshape(-1,3); x,y,z=P.T; R=self.r
        if self.shape=="Sphere": return np.sum(P*P,axis=1)<=R*R
        if self.shape=="Cube": return np.max(abs(P),axis=1)<=R
        if self.shape=="Cylinder": return (x*x+z*z<=R*R)&(abs(y)<=R)
        if self.shape=="Ellipsoid": return np.sum((P/self.bounds)**2,axis=1)<=1
        return self.geometry.contains(P)

    def mesh(self):
        if not self.smooth:
            self.voxelize();self.areas=np.full(len(self.centers),self.h**2)
            return self
        geo=self.geometry.build_mesh(self.resolution)
        self.centers=geo.centers;self.normals=geo.normals;self.areas=geo.areas;self.verts=geo.triangles
        self.visual_mesh=geo.visual_mesh; self.mesh_count=geo.mesh_count;self.open_edges=geo.open_edges
        return self

    def voxelize(self):
        # Cell centers at integral multiples of h. Face centers at +/- h/2.
        axes=[np.arange(-int(np.ceil(b/self.h))-1,int(np.ceil(b/self.h))+2)*self.h for b in self.bounds]
        X,Y,Z=np.meshgrid(*axes,indexing="ij")
        centers=np.stack([X,Y,Z],axis=-1)
        occ=self.contains(centers.reshape(-1,3)).reshape(X.shape)
        C=[]; N=[]; verts=[]
        for ax in range(3):
            for s in (-1,1):
                exposed=occ & ~np.roll(occ,-s,axis=ax)
                n=np.zeros(3); n[ax]=s
                c=centers[exposed]+n*self.h/2
                if not len(c): continue
                C.append(c); N.append(np.tile(n,(len(c),1)))
                i,j=(ax+1)%3,(ax+2)%3
                d=np.zeros((4,3))
                d[:,i]=np.array([-1,1,1,-1])*self.h/2
                d[:,j]=np.array([-1,-1,1,1])*self.h/2
                verts.append(c[:,None,:]+d)
        self.centers=np.concatenate(C); self.normals=np.concatenate(N); self.verts=np.concatenate(verts)
        self.occ=occ; self.axes=axes
        return self

    def solid(self, pts):
        p=np.asarray(pts).reshape(-1,3)
        if self.shape=="Sphere" or self.smooth: return self.contains(p)
        if not hasattr(self,"occ"): return self.contains(p)
        ix=np.rint((p-np.array([a[0] for a in self.axes]))/self.h).astype(int)
        valid=np.all((ix>=0)&(ix<np.array(self.occ.shape)),axis=1)
        r=np.zeros(len(p),bool); q=ix[valid]; r[valid]=self.occ[q[:,0],q[:,1],q[:,2]]
        return r

def rectangular_influence(points,centers,normal_axis,h, potential=False):
    """Exact constant-source rectangular panel integral. Returns gradient of
    -integral(1/r)/(4π) and optional scalar potential. Each square is axis aligned.
    At coincident collocation points the exterior jump is imposed separately."""
    r=np.asarray(points)[:,None,:]-centers[None,:,:]
    n=len(centers); cols=np.arange(n); i=(normal_axis+1)%3; j=(normal_axis+2)%3
    x=r[:,cols,i]; y=r[:,cols,j]; z=r[:,cols,normal_axis]
    a=h/2; X=[x-a,x+a]; Y=[y-a,y+a]
    vx=np.zeros_like(x); vy=np.zeros_like(x); vz=np.zeros_like(x); integ=np.zeros_like(x)
    for k,xx in enumerate(X):
        for l,yy in enumerate(Y):
            s=(1 if k==l else -1)
            R=np.sqrt(xx*xx+yy*yy+z*z)
            A=np.arcsinh(yy/np.maximum(np.hypot(xx,z),1e-15))
            B=np.arcsinh(xx/np.maximum(np.hypot(yy,z),1e-15))
            ang=np.arctan2(xx*yy,z*R)
            # arctan with principal [-pi/2,pi/2] works on either side.
            ang=np.where(ang>np.pi/2,ang-np.pi,np.where(ang< -np.pi/2,ang+np.pi,ang))
            ang=np.where(abs(z)<1e-14,0,ang)
            vx-=s*A; vy-=s*B; vz+=s*ang
            if potential: integ+=s*(xx*A+yy*B-z*ang)
    vel=np.zeros_like(r)
    vel[:,cols,i]=vx/(4*np.pi); vel[:,cols,j]=vy/(4*np.pi); vel[:,cols,normal_axis]=vz/(4*np.pi)
    return vel, (-integ/(4*np.pi) if potential else None)

class TunnelFlow:
    def __init__(self, body: Body,U=25.,alpha=0.,rho=1.225):
        self.body=body; self.U=U; self.rho=rho
        a=np.deg2rad(alpha); self.wind=U*np.array([np.cos(a),0,np.sin(a)])
        self.alpha=alpha
        self.rotation=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
        self.gamma=0.
        self.stall=False
        if body.smooth:
            g=body.geometry
            self.cl,self.cd,_,_,self.stall=coefficients(alpha,body.code,body.flap,body.delta,body.hinge,rho*U*body.chord/1.81e-5,body.span/body.chord,with_stall=True)
            if body.vortex:
                self.gamma=.5*U*body.chord*float(self.cl)
                self.core=max(.035*body.chord,.008*body.span)
                def quarter(y,c):
                    return np.array([g.xle+g.sweep*abs(y)+.25*c,y,g.zwing+g.dihedral*abs(y)+float(camber(body.code,.25))*c])
                left,right=quarter(-g.b/2,g.tip),quarter(g.b/2,g.tip)
                downstream=unit(self.wind)*max(body.bounds)*5
                self.horse=[left+downstream,left,quarter(0,g.root),right,right+downstream]
        if body.shape=="Sphere":
            # Exact sphere solution, with a sampling mesh only for picking.
            ph=np.linspace(0,2*np.pi,36,endpoint=False); th=np.linspace(.07,np.pi-.07,20)
            T,P=np.meshgrid(th,ph)
            self.normals=np.c_[np.sin(T.ravel())*np.cos(P.ravel()),np.sin(T.ravel())*np.sin(P.ravel()),np.cos(T.ravel())]
            self.centers=body.r*self.normals; self.bc=0.; self.source_net=0.
            self.surface_v=self.evaluate(self.centers)[0]
        else:
            body.mesh();self.centers=body.centers;self.normals=body.normals;self.areas=body.areas
            self.smooth=body.smooth
            if self.smooth:self.influence=TriangleInfluence(body.verts,body.normals)
            else:
                self.normal_axis=np.argmax(abs(self.normals),axis=1)
                self.influence=lambda p,pot=False:rectangular_influence(p,self.centers,self.normal_axis,body.h,pot)
            N=len(self.centers); A=np.empty((N,N))
            chunk=65 if self.smooth else 100
            for k in range(0,N,chunk):
                vi,_=self.influence(self.centers[k:k+chunk])
                A[k:k+chunk]=np.einsum('ijk,ik->ij',vi,self.normals[k:k+chunk])
            np.fill_diagonal(A,.5)
            incident=self.wind+self.induced(self.centers)
            rhs=-np.sum(self.normals*incident,axis=1)
            sol=solve(A,np.c_[rhs,np.ones(N)],check_finite=False)
            self.sigma=sol[:,0]-sol[:,1]*((self.areas@sol[:,0])/(self.areas@sol[:,1]))
            self.bc=float(np.max(abs(A@self.sigma-rhs)))
            self.source_net=float(self.areas@self.sigma)
            self.surface_v=np.empty_like(self.centers)
            for k in range(0,N,chunk):
                vi,_=self.influence(self.centers[k:k+chunk])
                for idx in range(k,min(k+chunk,N)):vi[idx-k,idx]=.5*self.normals[idx]
                self.surface_v[k:k+chunk]=incident[k:k+chunk]+np.einsum('ijk,j->ik',vi,self.sigma)
        self.surface_cp=1-np.sum(self.surface_v**2,axis=1)/U**2

    def world(self,p):
        return np.asarray(p)@self.rotation.T

    def local(self,p):
        return np.asarray(p)@self.rotation

    def induced(self,p):
        v=np.zeros_like(p,dtype=float)
        if abs(self.gamma)<1e-12:return v
        for a,b in zip(self.horse,self.horse[1:]):
            u=p-a; w=p-b; d=b-a; cross=np.cross(u,w)
            direction=u/np.maximum(np.linalg.norm(u,axis=1)[:,None],EPS)-w/np.maximum(np.linalg.norm(w,axis=1)[:,None],EPS)
            v+=cross*((self.gamma/(4*np.pi))*(direction@d)/(np.sum(cross**2,axis=1)+self.core**2*(d@d)))[:,None]
        return v

    def wake(self):
        if abs(self.gamma)<1e-8:return []
        if hasattr(self,"wake_cache"):return self.wake_cache
        ang=np.arange(3)*2*np.pi/3
        offsets=self.local(np.c_[np.full(3,.8*self.body.chord),2.3*self.core*np.cos(ang),2.3*self.core*np.sin(ang)])
        p=np.vstack([tip+offsets for tip in self.horse[1::2]])
        steps=[p]; dt=max(self.body.bounds)*.018/self.U
        for _ in range(85):
            v=self.evaluate(p)[0]
            p=p+dt*self.evaluate(p+.5*dt*v)[0]
            steps.append(p)
        self.wake_cache=[(line,np.arange(len(line))*dt,np.full(len(line),self.U)) for line in np.stack(steps,axis=1)]
        return self.wake_cache

    def evaluate(self,points,phi=False):
        P=np.asarray(points,float).reshape(-1,3)
        if self.body.shape=="Sphere":
            r=np.maximum(np.linalg.norm(P,axis=1),1e-9); a=self.body.r
            dot=P@self.wind
            v=self.wind+(a**3/2)*(self.wind/r[:,None]**3-3*dot[:,None]*P/r[:,None]**5)
            pot=dot*(1+a**3/(2*r**3)) if phi else None
            return v,pot
        vs=[]; ps=[]
        for k in range(0,len(P),80 if self.body.smooth else 180):
            p=P[k:k+(80 if self.body.smooth else 180)]
            v,f=self.influence(p,phi)
            vs.append(self.wind+self.induced(p)+np.einsum('ijk,j->ik',v,self.sigma))
            if phi: ps.append(p@self.wind+f@self.sigma)
        return (np.concatenate(vs) if vs else np.empty((0,3))),((np.concatenate(ps) if ps else np.empty(0)) if phi else None)

    def pressure_force(self):
        if self.body.shape=="Sphere": return np.zeros(3)
        return -.5*self.rho*self.U**2*((self.areas*self.surface_cp)@self.normals)

    def probe(self,index):
        p=self.centers[index]; n=self.normals[index]; v=self.surface_v[index]; return p,n,v

    def exterior_control(self,index,half):
        p,n,_=self.probe(index)
        # Move control volume outward far enough to avoid intersecting body.
        shift=half*(np.sum(abs(n))+1.2)+.10*self.body.h
        for _ in range(35):
            q=p+n*shift
            # Check full cube plus quadrature vicinity, not just the center.
            a=np.linspace(-half,half,5)
            X,Y,Z=np.meshgrid(a,a,a,indexing="ij")
            if not np.any(self.body.solid(q+np.c_[X.ravel(),Y.ravel(),Z.ravel()])):
                return q,shift
            shift+=half*.6
        raise ValueError("Control volume intersects body; select another point or reduce half-width.")

    def local_derivatives(self, p,step):
        d=np.eye(3)*step
        v,_=self.evaluate(np.vstack([p+d,p-d]))
        J=((v[:3]-v[3:])/(2*step)).T
        curl=np.array([J[2,1]-J[1,2],J[0,2]-J[2,0],J[1,0]-J[0,1]])
        return np.trace(J),curl,J

    def theorems(self,index,half=.12,order=5):
        """Gauss, Green I, Stokes: independent numerical quadrature on an
        exterior cube; flow field is harmonic in the closed region."""
        p,n,vs=self.probe(index); q,shift=self.exterior_control(index,half)
        g,w=roots_legendre(order); g=g*half; w=w*half
        G,H=np.meshgrid(g,g,indexing="ij"); W=np.outer(w,w).ravel()
        faces=[]; normals=[]
        for axis in range(3):
            i,j=(axis+1)%3,(axis+2)%3
            for sign in (-1,1):
                a=np.zeros((order**2,3)); a[:,axis]=sign*half; a[:,i]=G.ravel(); a[:,j]=H.ravel()
                faces.append(a+q); normal=np.zeros(3); normal[axis]=sign; normals.append(np.tile(normal,(len(a),1)))
        F=np.concatenate(faces); N=np.concatenate(normals); weights=np.tile(W,6)
        vf,pf=self.evaluate(F,True); normalv=np.sum(vf*N,axis=1)
        flux=float(weights@normalv); green_boundary=float(weights@(pf*np.sum((vf-self.induced(F))*N,axis=1)))
        volume_axis=np.meshgrid(g,g,g,indexing="ij"); Vp=q+np.column_stack([a.ravel() for a in volume_axis])
        vw=(w[:,None,None]*w[None,:,None]*w[None,None,:]).ravel()
        vv,pv=self.evaluate(Vp,True)
        step=max(half*1e-3,1e-6)
        # Finite difference divergence and curl independent of surface integral.
        J=np.empty((len(Vp),3,3))
        for axis in range(3):
            d=np.eye(3)[axis]*step
            va,_=self.evaluate(Vp+d); vb,_=self.evaluate(Vp-d)
            J[:,:,axis]=(va-vb)/(2*step)
        div=np.trace(J,axis1=1,axis2=2)
        gauss_volume=float(vw@div)
        grad=vv-self.induced(Vp)
        lap=div.copy()
        if self.gamma:
            for axis in range(3):
                d=np.eye(3)[axis]*step
                lap-=(self.induced(Vp+d)[:,axis]-self.induced(Vp-d)[:,axis])/(2*step)
        green_volume=float(vw@(np.sum(grad*grad,axis=1)+pv*lap))
        # Stokes on the XY, YZ or ZX plane whose axis is nearest the normal.
        ax=int(np.argmax(abs(n))); i,j=(ax+1)%3,(ax+2)%3
        square=np.zeros((len(W),3)); square[:,i]=G.ravel(); square[:,j]=H.ravel(); square+=q
        di=np.eye(3)[i]*step; dj=np.eye(3)[j]*step
        avi,_=self.evaluate(square+di); bvi,_=self.evaluate(square-di)
        avj,_=self.evaluate(square+dj); bvj,_=self.evaluate(square-dj)
        curl_normal=(avi[:,j]-bvi[:,j]-(avj[:,i]-bvj[:,i]))/(2*step)
        stokes_area=float(W@curl_normal)
        path=np.zeros((5,3))
        path[:,i]=[-half,half,half,-half,-half]; path[:,j]=[-half,-half,half,half,-half]; path+=q
        circulation=0.
        for start,end in zip(path[:-1],path[1:]):
            tangent=unit(end-start); s=(g+half)/(2*half)
            vel,_=self.evaluate(start+s[:,None]*(end-start)); circulation+=float(w@(vel@tangent))
        vq,pq=self.evaluate([q],True); local_div,local_curl,_=self.local_derivatives(q,step)
        # Open square patch centered at q and normal to the panel's dominant axis.
        patchv,_=self.evaluate(square); patch_flux=float(W@patchv[:,ax])*np.sign(n[ax])
        return dict(point=p,normal=n,surface_v=vs,probe=q,offset=shift,half=half,
            velocity=vq[0],potential=pq[0],div=local_div,curl=local_curl,
            gauss_surface=flux,gauss_volume=gauss_volume,green_surface=green_boundary,green_volume=green_volume,
            stokes_line=circulation,stokes_surface=stokes_area,patch_flux=patch_flux,patch_axis=ax,
            mass_flux=self.rho*patch_flux,continuity=self.rho*local_div,path=path,
            surface_normal_flux=float(vs@n),cp=1-float(vs@vs)/self.U**2)

def alpha_zero(code):
    """Thin-airfoil α_L=0 from integration of the analytic mean camber line."""
    th=np.linspace(0,np.pi,4001); x=(1-np.cos(th))/2
    m=int(code[0])/100; p=int(code[1])/10
    if m==0 or p==0: return 0.
    dz=np.where(x<p,2*m/p**2*(p-x),2*m/(1-p)**2*(p-x))
    return float(trapezoid(dz*(1-np.cos(th)),th)/np.pi)

def coefficients(alpha,code,flap="None",deflection=0.,hinge=.75,reynolds=2e6,aspect=None,e=.82,with_stall=False):
    """Pedagogical engineering estimates, NOT digitized NASA curves.
    Thin-airfoil theory, finite-wing lifting-line slope, assumed profile polar,
    heuristic stall envelope + flap effects. Angles deg."""
    a=np.asarray(alpha,float); d=np.deg2rad(deflection if flap!="None" else 0)
    theta_h=np.arccos(np.clip(1-2*hinge,-1,1))
    eta=1-(theta_h-np.sin(theta_h))/np.pi
    factors={"None":0.,"Plain":1.,"Split":.80,"Slotted":1.12,"Fowler":1.27}
    eta*=.72*factors[flap]  # assumed real-flap effectiveness relative to ideal thin-airfoil flap
    a0=alpha_zero(code)-eta*d
    slope=2*np.pi if aspect is None else 2*np.pi/(1+2/(e*aspect))
    cl_linear=slope*(np.deg2rad(a)-a0)
    # Explicit model parameters; no claim of measured stall angle.
    camber_pct=int(code[0]); clmax=(1.30+.065*camber_pct)+1.5*factors[flap]*np.sin(abs(d))
    clmin=-(1.15+.025*camber_pct)
    if aspect is not None:
        factor=1-0.30/(max(aspect,1)+1); clmax*=factor; clmin*=factor
    pos=np.maximum(cl_linear-clmax,0); neg=np.maximum(clmin-cl_linear,0)
    cl=np.where(cl_linear>clmax,clmax*np.exp(-.35*pos**2),np.where(cl_linear<clmin,clmin*np.exp(-.35*neg**2),cl_linear))
    # Simple friction proxy (not calibrated). Clamp applicability outside normal Re.
    cd0=.0085+(.0025*(int(code[2:])/12-.8)**2)+.003*(2e6/max(reynolds,5e4))**.25
    if aspect is not None: cd0+=.014 # illustrative airframe parasitic drag
    flapdrag={"None":0.,"Plain":.065,"Split":.13,"Slotted":.052,"Fowler":.065}[flap]*np.sin(abs(d))**1.5
    cd=cd0+flapdrag+.018*cl**2+.38*(1-np.exp(-.7*(pos+neg)))
    if aspect is not None: cd=cd+cl**2/(np.pi*e*aspect)
    values=(cl,cd,cl/np.maximum(cd,EPS),cl_linear)
    return values+((cl_linear>=clmax)|(cl_linear<=clmin),) if with_stall else values

def aero_parameters(U,rho,chord,span,area,mass,payload,thrust,code,flap,delta,hinge,alpha,aircraft,e=.82):
    # S and span are authoritative; chord is mean geometric c=S/b in aircraft mode.
    c=area/span if aircraft else chord
    re=rho*U*c/1.81e-5; q=.5*rho*U**2; AR=span**2/area if aircraft else None
    cl,cd,ld,lin=[float(v) for v in coefficients(alpha,code,flap,delta,hinge,re,AR,e)]
    L=q*area*cl; D=q*area*cd
    return dict(chord=c,re=re,q=q,ar=AR,cl=cl,cd=cd,ld=ld,linear=lin,lift=L,drag=D,weight=(mass+payload)*9.80665,
                thrust=thrust,netx=D-thrust,netz=L-(mass+payload)*9.80665,
                mach=U/343.,wingload=(mass+payload)*9.80665/area)

def style_axis(ax,title=None):
    ax.set_facecolor("white")
    ax.tick_params(colors=MUTED,labelsize=8)
    for sp in ax.spines.values(): sp.set_color(GRID)
    ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
    if title: ax.set_title(title,loc="left",color=INK,fontsize=11,fontweight="bold",pad=9)

def make_figure(figsize=(10,7)):
    from matplotlib.figure import Figure
    fig=Figure(figsize=figsize,facecolor=BG,layout="constrained")
    return fig

def plot_elementary(fig,model,point,view="Both",width=4):
    fig.clear(); axs=fig.subplots(1,2) if view=="Both" else [fig.add_subplot()]
    x=np.linspace(-width,width,151); y=np.linspace(-width,width,151); X,Y=np.meshgrid(x,y)
    phi,psi,u,v=model.evaluate(X,Y); mask=model.masked(X,Y)
    speed=np.hypot(u,v); valid=~mask
    if not np.any(valid): raise ValueError("The entire view lies inside the cylinder or singularity mask. Increase view width.")
    vmax=max(np.percentile(speed[valid],94),.1)
    u=np.ma.masked_where(mask,u); v=np.ma.masked_where(mask,v)
    axes=list(np.atleast_1d(axs))
    for idx,ax in enumerate(axes):
        mode=("Streamlines" if idx==0 else "Potential") if view=="Both" else view
        if mode=="Streamlines":
            im=ax.pcolormesh(X,Y,np.ma.masked_where(mask,speed),cmap="viridis",vmin=0,vmax=vmax,shading="auto")
            ax.contour(X,Y,np.ma.masked_where(mask,psi),levels=22,colors="#87ddff",linestyles="dotted",linewidths=1.5)
            fig.colorbar(im,ax=ax,shrink=.73,label="Speed |V| (m/s)")
            style_axis(ax,"Streamlines / velocity")
        else:
            p=np.ma.masked_where(mask,phi)
            mx=np.percentile(abs(p.compressed()),95) if p.count() else 1
            mx=max(mx,.01)
            ax.contour(X,Y,p,levels=22,colors="#d56114",linewidths=1.2,linestyles="solid")
            ps=np.ma.masked_where(mask,psi)
            if np.ptp(ps.compressed())>EPS: ax.contour(X,Y,ps,levels=22,colors="#007bbd",linewidths=1.4,linestyles="dotted")
            style_axis(ax,"Orange solid φ  ·  Blue dotted ψ")
        if model.kind!="Uniform flow":
            rad=.09
            if model.kind=="Uniform + doublet (cylinder)" and model.U>0 and model.kappa>0: rad=max(rad,np.sqrt(model.kappa/model.U))
            from matplotlib.patches import Circle
            ax.add_patch(Circle((model.x0,model.y0),rad,fc=INK,ec="white",lw=1.1,zorder=5))
        ax.scatter(*point,s=78,marker="+",color=ORANGE,lw=2.6,zorder=6)
        if not model.masked(*point):
            _,_,pu,pv=model.evaluate(*point); length=max(np.hypot(pu,pv),.01)
            ax.arrow(*point,pu/length*width*.23,pv/length*width*.23,width=width*.012,color=ORANGE,length_includes_head=True,zorder=7)
        ax.set(xlim=(-width,width),ylim=(-width,width),xlabel="x (m)",ylabel="y (m)",aspect="equal")
    return axes


def trace_flow(flow,density=1):
    """Integrate steady 3D streamlines with a distance-adaptive midpoint
    step; retain physical travel time for advection of moving tracers."""
    b=flow.body; scale=max(b.bounds); smooth=b.smooth
    x0=-max(b.bounds[0]*1.65,scale*1.12); xmax=-x0

    if smooth:
        geo=b.geometry
        ybase=np.linspace(-.94*b.span/2,.94*b.span/2,9 if density==1 else 13)
        zfrac=np.array([-.72,-.27,.19,.49,.85]) if density==1 else np.array([-.86,-.48,-.23,.12,.32,.58,.92])
        yy,zz=np.meshgrid(ybase,zfrac)
        zz=zz*b.chord+geo.zwing+geo.dihedral*abs(yy)
        yz=np.c_[yy.ravel(),zz.ravel()]
        if b.shape=="Aircraft":
            # Supplemental seeds grazing the nose, cabin and tail.
            theta=np.linspace(0,2*np.pi,13 if density==1 else 19,endpoint=False)
            fus=np.c_[1.22*geo.fuse_y*np.cos(theta),1.22*geo.fuse_z*np.sin(theta)]
            yz=np.vstack([yz,fus])
    else:
        yy,zz=np.meshgrid(np.linspace(-.88*b.bounds[1],.88*b.bounds[1],7 if density==1 else 9),np.linspace(-.85*b.bounds[2],.85*b.bounds[2],5 if density==1 else 7))
        yz=np.c_[yy.ravel(),zz.ravel()]
    seeds=flow.local(np.c_[np.full(len(yz),x0),yz[:,0],yz[:,1]])
    pos=seeds.copy();active=np.ones(len(pos),bool)
    dt=np.zeros(len(pos)); maxsteps=310
    paths=np.full((maxsteps,len(pos),3),np.nan); times=np.full((maxsteps,len(pos)),np.nan); speeds=np.full((maxsteps,len(pos)),np.nan)
    paths[0]=pos;times[0]=0;speeds[0]=flow.U
    base=scale*.075
    for k in range(1,maxsteps):
        idx=np.flatnonzero(active)
        if not len(idx):break
        p=pos[idx];v,_=flow.evaluate(p);mag=np.linalg.norm(v,axis=1)
        # Use a conservative step near thin aerodynamic surfaces.
        if smooth:
            clearance=np.maximum(b.geometry.field(*p.T),scale*.002)
            step=np.clip(clearance*.65,scale*.006,base)
        elif b.shape=="Sphere":
            step=np.clip((np.linalg.norm(p,axis=1)-b.r)*.6,scale*.006,base)
        else:
            step=np.full(len(p),scale*.045)
        direction=v/np.maximum(mag[:,None],EPS)
        mid=p+.5*step[:,None]*direction
        mv,_=flow.evaluate(mid);mags=np.linalg.norm(mv,axis=1)
        new=p+step[:,None]*mv/np.maximum(mags[:,None],EPS)
        # Halve a step that would enter the continuous body; don't show traces
        # through solid material. Re-evaluate midpoint to maintain direction.
        bad=b.solid(new)|b.solid(mid)
        for _ in range(5):
            if not np.any(bad):break
            step[bad]*=.5
            mid[bad]=p[bad]+.5*step[bad,None]*direction[bad]
            vv,_=flow.evaluate(mid[bad]);mv[bad]=vv;mags[bad]=np.linalg.norm(vv,axis=1)
            new[bad]=p[bad]+step[bad,None]*vv/np.maximum(mags[bad,None],EPS)
            bad=b.solid(new)|b.solid(mid)
        world=flow.world(new)
        ok=(~bad)&(mag>.006*flow.U)&(world[:,0]<xmax)&(world[:,0]>x0-scale*.3)&(abs(world[:,1])<b.bounds[1]+scale*.6)&(abs(world[:,2])<b.bounds[2]+scale*1.2)
        active[idx[~ok]]=False;good=idx[ok]
        pos[good]=new[ok];dt[good]+=step[ok]/np.maximum(mags[ok],.005*flow.U)
        paths[k,good]=pos[good];times[k,good]=dt[good];speeds[k,good]=mags[ok]
    traces=[]
    for j in range(len(seeds)):
        mask=np.isfinite(times[:,j])
        if np.sum(mask)>2:
            traces.append((paths[mask,j].copy(),times[mask,j].copy(),speeds[mask,j].copy()))
    return traces


def get_traces(flow,density=1):
    if not hasattr(flow,"trace_cache"):flow.trace_cache={}
    if density not in flow.trace_cache:flow.trace_cache[density]=trace_flow(flow,density)
    return flow.trace_cache[density]


def tracer_positions(traces,t,particles=3):
    """Positions advance by actual integrated travel time, looping upstream."""
    xyz=[];tail=[];speed=[]
    for j,(path,clock,vel) in enumerate(traces):
        T=clock[-1]
        if T<=0:continue
        offsets=(np.arange(particles)/particles+(j*.61803398875)%1)*T
        at=np.mod(t+offsets,T)
        start=np.maximum(at-min(.013,T*.075),0.)
        xyz.append(np.column_stack([np.interp(at,clock,path[:,k]) for k in range(3)]))
        tail.append(np.column_stack([np.interp(start,clock,path[:,k]) for k in range(3)]))
        speed.append(np.interp(at,clock,vel))
    if not xyz:return np.empty((0,3)),np.empty((0,3)),np.empty(0)
    return np.vstack(xyz),np.vstack(tail),np.concatenate(speed)


def slice_plot(fig,flow,y0,report=None):
    """A section through the same 3D solution; not a 2D independent solver."""
    fig.clear();ax=fig.add_subplot();b=flow.body;scale=max(b.bounds)
    xl=b.bounds[0]*1.24+scale*.12; xmin,xmax=-xl,xl
    zl=max((b.chord if b.smooth else b.bounds[2])*.8,b.bounds[2]*.61)
    zc=0.
    if b.smooth and (b.shape=="Airfoil wing" or abs(y0)>b.geometry.fuse_y*1.12):
        g=b.geometry;eta=np.clip(abs(y0)/(g.b/2),0,1)
        chord=g.root*(1-(1-g.taper)*eta);le=g.xle+g.sweep*abs(y0)
        zc=g.zwing+g.dihedral*abs(y0);zl=max(.76*chord,.03*scale)
        xmin,xmax=le-.55*chord,le+1.70*chord
    center=flow.world([(xmin+xmax)/2,y0,zc])
    dx=(xmax-xmin)/2
    xmin,xmax=center[0]-dx,center[0]+dx
    zc=center[2];zl=max(zl,abs(np.sin(np.deg2rad(flow.alpha)))*dx+.2*zl)
    if not hasattr(flow,"slice_cache"):flow.slice_cache={}
    key=round(float(y0),4)
    if key not in flow.slice_cache:
        x=np.linspace(xmin,xmax,100);z=np.linspace(zc-zl,zc+zl,66);X,Z=np.meshgrid(x,z)
        pts=flow.local(np.c_[X.ravel(),np.full(X.size,y0),Z.ravel()])
        mask=b.solid(pts);v=np.zeros_like(pts);v[~mask],_=flow.evaluate(pts[~mask])
        v=flow.world(v)
        if len(flow.slice_cache)>16:flow.slice_cache.clear()
        flow.slice_cache[key]=(x,z,X,Z,mask.reshape(X.shape),v)
    x,z,X,Z,mask,v=flow.slice_cache[key]
    U=v[:,0].reshape(X.shape);W=v[:,2].reshape(X.shape);sp=np.linalg.norm(v,axis=1).reshape(X.shape)
    im=ax.pcolormesh(X,Z,np.ma.masked_where(mask,sp/flow.U),cmap="viridis",vmin=.25,vmax=1.75,shading="auto")
    ax.streamplot(x,z,np.ma.masked_where(mask,U),np.ma.masked_where(mask,W),color="white",linewidth=.53,density=.92,arrowsize=.75)
    if mask.any():ax.contourf(X,Z,mask.astype(float),levels=[.5,1.5],colors=[INK])
    if report is not None and abs(y0-report["point"][1])<scale*.015:
        ax.scatter(*flow.world(report["point"])[[0,2]],c=ORANGE,s=45,marker="+",lw=1.6,zorder=8)
    ax.set(xlim=(x[0],x[-1]),ylim=(z[0],z[-1]),xlabel="x (m)",ylabel="z (m)",aspect="equal")
    style_axis(ax,f"y = {y0:.2f} m · velocity section")
    fig.colorbar(im,ax=ax,orientation="horizontal",shrink=.82,pad=.09,aspect=24,label="|V| / U∞")
    return ax


class LiveWindTunnel:
    """VTK hardware-rendered scene with direct Tk viewport, depth-correct
    streamlines and animated advection. Only the solved field is precomputed;
    advancing particles does not pretend to recompute an unsteady flow."""
    def __init__(self,widget,on_pick):
        import tkinter as tk
        import vtk
        from PIL import ImageTk
        self.tk=tk;self.vtk=vtk;self.ImageTk=ImageTk
        self.widget=widget;self.on_pick=on_pick
        self.renderer=vtk.vtkRenderer();self.renderer.GradientBackgroundOn()
        self.renderer.SetBackground(.045,.085,.13);self.renderer.SetBackground2(.12,.22,.29)
        self.renderer.SetUseFXAA(True)
        self.window=vtk.vtkRenderWindow();self.window.SetOffScreenRendering(1)
        self.window.SetMultiSamples(0);self.window.SetSize(920,580);self.window.AddRenderer(self.renderer)
        self.capture=vtk.vtkWindowToImageFilter();self.capture.SetInput(self.window);self.capture.ReadFrontBufferOff();self.capture.ShouldRerenderOff()
        self.capture.SetInputBufferTypeToRGB()
        self.image_id=widget.create_image(0,0,anchor="nw")
        self.flow=None;self.traces=[];self.running=False;self.visible=True;self.closed=False;self.photo=None
        self.time=0.;self.speed=.22;self.last=0.;self.frame_count=0;self.drag=None;self.geometry_actor=None;self.ticks=0
        widget.bind("<ButtonPress-1>",self.press);widget.bind("<B1-Motion>",self.motion);widget.bind("<ButtonRelease-1>",self.release)
        widget.bind("<ButtonPress-3>",self.pan_press);widget.bind("<B3-Motion>",self.pan_motion)
        widget.bind("<MouseWheel>",lambda e:self.zoom(1.13**(e.delta/120)))
        widget.bind("<Button-4>",lambda e:self.zoom(1.13));widget.bind("<Button-5>",lambda e:self.zoom(1/1.13))
        widget.bind("<Configure>",self.resize)
        self.resize_job=None;self.timer=widget.after(45,self.tick)

    def resize(self,e=None):
        if self.closed:return
        if self.resize_job:self.widget.after_cancel(self.resize_job)
        self.resize_job=self.widget.after(110,self.apply_resize)
    def apply_resize(self):
        self.resize_job=None
        if self.closed:return
        w,h=max(80,self.widget.winfo_width()),max(80,self.widget.winfo_height())
        factor=min(1.,1100/w,720/h)
        self.window.SetSize(max(80,int(w*factor)),max(80,int(h*factor)))
        if self.flow:self.render()

    def press(self,e):
        self.drag=(e.x,e.y,e.x,e.y);self.drag_mode="orbit"
    def motion(self,e):
        if not self.flow or self.drag is None:return
        ox,oy,x,y=self.drag; dx=e.x-x;dy=e.y-y
        if abs(dx)+abs(dy)<1:return
        cam=self.renderer.GetActiveCamera();cam.Azimuth(-.40*dx);cam.Elevation(.36*dy);cam.OrthogonalizeViewUp()
        self.renderer.ResetCameraClippingRange();self.drag=(ox,oy,e.x,e.y);self.render()
    def release(self,e):
        if not self.flow or self.drag is None:self.drag=None;return
        ox,oy,*_=self.drag;self.drag=None
        if np.hypot(e.x-ox,e.y-oy)>5:return
        p=self.vtk.vtkCellPicker();p.SetTolerance(.004);p.PickFromListOn();p.AddPickList(self.geometry_actor)
        w,h=self.window.GetSize(); px=e.x*w/max(self.widget.winfo_width(),1);py=(self.widget.winfo_height()-e.y-1)*h/max(self.widget.winfo_height(),1)
        if p.Pick(px,py,0,self.renderer):
            hit=np.array(p.GetPickPosition());self.on_pick(hit,np.array(p.GetPickNormal()))
    def pan_press(self,e):
        self.drag=(e.x,e.y,e.x,e.y);self.drag_mode="pan"
    def pan_motion(self,e):
        if not self.flow or self.drag is None:return
        ox,oy,x,y=self.drag;dx=e.x-x;dy=e.y-y
        cam=self.renderer.GetActiveCamera();forward=unit(np.array(cam.GetFocalPoint())-np.array(cam.GetPosition()))
        up=unit(cam.GetViewUp());right=unit(np.cross(forward,up));amount=cam.GetDistance()*.7/max(self.widget.winfo_height(),1)
        d=(-dx*right+dy*up)*amount
        cam.SetPosition(*(np.array(cam.GetPosition())+d));cam.SetFocalPoint(*(np.array(cam.GetFocalPoint())+d));self.drag=(ox,oy,e.x,e.y);self.render()
    def zoom(self,factor):
        if self.flow and not self.closed:
            self.renderer.GetActiveCamera().Dolly(factor);self.renderer.ResetCameraClippingRange();self.render()
    def view(self,mode="Perspective"):
        if not self.flow:return
        b=self.flow.body;s=max(b.bounds);cam=self.renderer.GetActiveCamera()
        focal=np.array([0.,0.,.03*s]);positions={"Perspective":(-1.42,-1.48,1.04),"Top":(-.001,0,2.40),"Side":(0,-2.7,.01),"Front":(-2.8,-.001,.015),"Rear":(2.8,.001,.02)}
        pos=np.array(positions.get(mode,positions["Perspective"]))*s*(.99 if mode=="Perspective" else 1.15)
        cam.SetPosition(*(focal+pos));cam.SetFocalPoint(*focal)
        cam.SetViewUp(0,1,0) if mode=="Top" else cam.SetViewUp(0,0,1)
        cam.ParallelProjectionOff();cam.SetViewAngle(36 if mode=="Perspective" else 40)
        self.renderer.ResetCameraClippingRange();self.render()

    def poly_actor(self,poly,color=None,scalar=None,opacity=1.,width=1.5):
        vtk=self.vtk;mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(poly)
        if scalar is not None:
            mapper.SetScalarModeToUsePointData();mapper.ScalarVisibilityOn();mapper.SetLookupTable(scalar);mapper.SetScalarRange(scalar.GetRange())
        else:mapper.ScalarVisibilityOff()
        actor=vtk.vtkActor();actor.SetMapper(mapper);prop=actor.GetProperty()
        if color:prop.SetColor(*color)
        prop.SetOpacity(opacity);prop.SetLineWidth(width);self.renderer.AddActor(actor)
        return actor

    def make_lut(self,mode):
        import matplotlib
        vtk=self.vtk;lut=vtk.vtkLookupTable();lut.SetNumberOfTableValues(256)
        if mode=="pressure":
            lut.SetTableRange(-2.,1.);cmap=matplotlib.colormaps["coolwarm"]
            for i in range(256):lut.SetTableValue(i,*cmap(i/255))
        else:
            lut.SetTableRange(.30,1.85);cmap=matplotlib.colors.LinearSegmentedColormap.from_list("flow_speed",["#354d93","#26778b","#52a4ae","#9cd8cf","#e2a75f"])
            for i in range(256):lut.SetTableValue(i,*cmap(i/255))
        lut.Build();return lut

    def poly_lines(self,points=None,lines=None,values=None):
        from vtkmodules.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
        vtk=self.vtk;poly=vtk.vtkPolyData()
        if points is None:points=np.empty((0,3))
        pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(np.asarray(points,dtype=np.float32),deep=True));poly.SetPoints(pts)
        if lines:
            offsets=np.r_[0,np.cumsum([len(x) for x in lines])].astype(np.int64)
            conn=np.concatenate(lines).astype(np.int64)
            cells=vtk.vtkCellArray();cells.SetData(numpy_to_vtkIdTypeArray(offsets,deep=True),numpy_to_vtkIdTypeArray(conn,deep=True));poly.SetLines(cells)
        if values is not None:
            a=numpy_to_vtk(np.array(values,dtype=float),deep=True);a.SetName("speed / U");poly.GetPointData().SetScalars(a)
        return poly

    def add_glazing(self,g):
        """Thin visual trim projected onto the same parameterized fuselage.
        These are cosmetic (no new aerodynamic bodies or panels)."""
        from vtkmodules.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
        vtk=self.vtk
        def patch(xcenter,xhalf,theta,thalf,col,gloss,roundness=8,offset=.004):
            u=np.linspace(-.999,.999,31);w=np.linspace(-1,1,15)
            X=xcenter+xhalf*u[:,None]+np.zeros((len(u),len(w)))
            T=theta+thalf*(1-np.abs(u[:,None])**roundness)**.5*w[None,:]
            f=np.clip((X+g.L/2)/g.L,0,1);r=g.rad(f);zc=.026*g.L*np.clip((f-.58)/.42,0,1)**1.7
            Y=(r*g.fuse_y+offset*g.L)*np.cos(T);Z=zc+(r*g.fuse_z+offset*g.L)*np.sin(T)
            pos=np.c_[X.ravel(),Y.ravel(),Z.ravel()]
            a=np.arange(len(pos)).reshape(len(u),len(w));q=np.stack([a[:-1,:-1],a[1:,:-1],a[1:,1:],a[:-1,1:]],axis=-1).reshape(-1,4)
            pd=vtk.vtkPolyData();pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(pos,deep=True));pd.SetPoints(pts)
            cells=vtk.vtkCellArray();cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0,q.size+1,4,dtype=np.int64),deep=True),numpy_to_vtkIdTypeArray(q.ravel().astype(np.int64),deep=True));pd.SetPolys(cells)
            nn=vtk.vtkPolyDataNormals();nn.SetInputData(pd);nn.ConsistencyOn();nn.SplittingOff();nn.ComputePointNormalsOn();nn.Update()
            actor=self.poly_actor(nn.GetOutput(),color=col);pr=actor.GetProperty();pr.SetInterpolationToPhong();pr.SetSpecular(gloss);pr.SetSpecularPower(35);pr.SetAmbient(.43);pr.SetDiffuse(.60)
        # Panoramic cockpit, each side's row of distinct curved cabin windows.
        patch(-.253*g.L,.068*g.L,np.pi/2,1.17,(.035,.12,.20),.48,4,.0046)
        for theta in (.59,np.pi-.59):
            for x in (-.121,-.053,.015,.083,.151):
                patch(x*g.L,.019*g.L,theta,.17,(.035,.12,.20),.42,4,.004)
        for theta in (.13,np.pi-.13):
            patch(-.04*g.L,.344*g.L,theta,.053,(.10,.33,.49),.22,14,.0032)

    def set_scene(self,flow,traces,report,mode="Aircraft finish",show_arrows=False,show_streamlines=True,show_forces=False,force_values=None,reset=True):
        from vtkmodules.util.numpy_support import vtk_to_numpy,numpy_to_vtk,numpy_to_vtkIdTypeArray
        from scipy.spatial import cKDTree
        vtk=self.vtk;old=self.flow
        self.flow=flow;self.traces=traces if show_streamlines else [];self.renderer.RemoveAllViewProps();b=flow.body;s=max(b.bounds)
        if b.smooth:
            poly=vtk.vtkPolyData();poly.DeepCopy(b.visual_mesh)
        elif b.shape=="Sphere":
            sphere=vtk.vtkSphereSource();sphere.SetRadius(b.r);sphere.SetThetaResolution(80);sphere.SetPhiResolution(44);sphere.Update();poly=vtk.vtkPolyData();poly.DeepCopy(sphere.GetOutput())
        else:
            poly=vtk.vtkPolyData();verts=b.verts.reshape(-1,3)
            pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(verts,deep=True));poly.SetPoints(pts)
            n=b.verts.shape[1];cells=vtk.vtkCellArray();off=np.arange(0,len(verts)+1,n,dtype=np.int64);ids=np.arange(len(verts),dtype=np.int64)
            cells.SetData(numpy_to_vtkIdTypeArray(off,deep=True),numpy_to_vtkIdTypeArray(ids,deep=True));poly.SetPolys(cells)
        xyz=vtk_to_numpy(poly.GetPoints().GetData())
        lut=self.make_lut("pressure")
        if mode=="Pressure coefficient":
            if b.shape=="Sphere":v,_=flow.evaluate(xyz);cp=1-np.sum(v*v,axis=1)/flow.U**2
            else:
                if not hasattr(flow,"visual_cp") or len(flow.visual_cp)!=len(xyz):
                    dd,ii=cKDTree(flow.centers).query(xyz,k=min(4,len(flow.centers)))
                    ww=1/np.maximum(dd,.002*s)**2;flow.visual_cp=np.sum(ww*flow.surface_cp[ii],axis=1)/np.sum(ww,axis=1)
                cp=flow.visual_cp
            arr=numpy_to_vtk(cp,deep=True);arr.SetName("Cp");poly.GetPointData().SetScalars(arr)
            self.geometry_actor=self.poly_actor(poly,scalar=lut)
        else:
            rgb=np.tile(np.array([211,225,234],dtype=np.uint8),(len(xyz),1))
            if b.smooth:
                g=b.geometry;x,y,z=xyz.T
                # Smooth gradients at painted tips preserve crisp lighting;
                # cabin glazing is separate, thin parametric render-only trim.
                frac=np.clip((abs(y)/(.5*b.span)-.90)/.07,0,1)
                if b.shape=="Aircraft":
                    frac=np.maximum(frac,np.clip((z-(g.finz+.82*g.finheight))/(.12*g.finheight),0,1)*(x>.22*g.L))
                rgb=np.round((1-frac[:,None])*rgb+frac[:,None]*np.array([38,104,143])).astype(np.uint8)
            ar=numpy_to_vtk(rgb,deep=True,array_type=vtk.VTK_UNSIGNED_CHAR);ar.SetName("finish");poly.GetPointData().SetScalars(ar)
            self.geometry_actor=self.poly_actor(poly)
            mapper=self.geometry_actor.GetMapper();mapper.ScalarVisibilityOn();mapper.SetColorModeToDirectScalars();mapper.SetScalarModeToUsePointData()
        pr=self.geometry_actor.GetProperty();pr.SetInterpolationToPhong();pr.SetSpecular(.24);pr.SetSpecularPower(30);pr.SetAmbient(.31);pr.SetDiffuse(.72)
        if mode=="Aircraft finish" and b.shape=="Aircraft":self.add_glazing(b.geometry)
        if reset or old is None:self.renderer.GetActiveCamera().SetViewUp(0,0,1)
        # Render trajectories as depth-tested streamlines, not flat overlays.
        offsets=[];vertices=[];vels=[];k=0
        for path,clock,vel in self.traces:
            vertices.append(path);vels.append(vel/flow.U);offsets.append(np.arange(k,k+len(path)));k+=len(path)
        speed_lut=self.make_lut("speed")
        if vertices:
            poly=self.poly_lines(np.vstack(vertices),offsets,np.concatenate(vels))
            self.line_actor=self.poly_actor(poly,scalar=speed_lut,opacity=1.,width=1.05)
            self.line_actor.GetProperty().LightingOff()
        self.particle_poly=self.poly_lines()
        self.particle_actor=self.poly_actor(self.particle_poly,color=(.73,.99,1.),opacity=1.,width=2.4)
        self.particle_actor.GetProperty().LightingOff()
        self.particle_actor.GetProperty().SetRenderLinesAsTubes(False)
        if getattr(self,"show_wake",True):
            for line,clock,speed in flow.wake():
                actor=self.poly_actor(self.poly_lines(line,[np.arange(len(line))]),color=(.83,.46,1.),width=2.)
                actor.GetProperty().LightingOff()
                self.traces=self.traces+[(line,clock,speed)]
        if show_arrows:
            # Sparse true local direction arrows; glyphs are depth tested.
            X,Y,Z=np.meshgrid(np.linspace(-1.2*b.bounds[0],1.2*b.bounds[0],7),np.linspace(-b.bounds[1],b.bounds[1],6),np.linspace(-max(b.bounds[2],.16*s),max(b.bounds[2],.16*s),3))
            P=np.c_[X.ravel(),Y.ravel(),Z.ravel()];P=P[~b.solid(P)];V,_=flow.evaluate(P)
            if len(P):
                ad=self.poly_lines(P)
                directions=numpy_to_vtk(V/np.maximum(np.linalg.norm(V,axis=1)[:,None],EPS),deep=True)
                directions.SetName("direction");ad.GetPointData().SetVectors(directions)
                arrow=vtk.vtkArrowSource();arrow.SetTipResolution(10);arrow.SetShaftResolution(8);arrow.SetTipRadius(.075);arrow.SetShaftRadius(.02);arrow.Update()
                gm=vtk.vtkGlyph3DMapper();gm.SetInputData(ad);gm.SetSourceConnection(arrow.GetOutputPort());gm.SetOrientationArray("direction");gm.SetOrientationModeToDirection();gm.OrientOn();gm.SetScaleFactor(s*.085);gm.SetScaleModeToNoDataScaling();gm.ScalarVisibilityOff()
                actor=vtk.vtkActor();actor.SetMapper(gm);actor.GetProperty().SetColor(.25,.73,.79);actor.GetProperty().SetOpacity(.72);self.renderer.AddActor(actor)
        # Probe and exterior control-volume remain real 3D objects.
        def ball(p,r,color):
            source=vtk.vtkSphereSource();source.SetCenter(*p);source.SetRadius(r);source.SetThetaResolution(18);source.SetPhiResolution(12);source.Update()
            x=self.poly_actor(source.GetOutput(),color=color);x.GetProperty().SetAmbient(.8)
        p=report["point"];q=report["probe"];h=report["half"]
        ball(p,.025*s,(1,.58,.22));ball(q,.018*s,(.74,.53,1.))
        cube=vtk.vtkCubeSource();cube.SetCenter(*q);cube.SetXLength(2*h);cube.SetYLength(2*h);cube.SetZLength(2*h);cube.Update()
        box=self.poly_actor(cube.GetOutput(),color=(.75,.54,1.),opacity=.95,width=1.5);box.GetProperty().SetRepresentationToWireframe();box.GetProperty().LightingOff()
        path=report["path"];pa=self.poly_actor(self.poly_lines(path,[np.arange(len(path))]),color=(.85,.66,1.),width=2.)
        pa.GetProperty().LightingOff()
        probe_line=self.poly_actor(self.poly_lines(np.vstack([p,p+unit(report["surface_v"])*s*.24]),[np.arange(2)]),color=(1,.62,.25),width=3.)
        probe_line.GetProperty().LightingOff()
        if getattr(self,"hit",(None,))[0] is flow:
            _,hit,vel=self.hit
            ball(hit,.014*s,(1.,.82,.25))
            for i,col in enumerate(((1.,.35,.35),(.35,1.,.45),(.36,.62,1.))):
                end=hit+np.eye(3)[i]*unit(vel)[i]*.18*s
                self.poly_actor(self.poly_lines(np.vstack([hit,end]),[np.arange(2)]),color=col,width=3.).GetProperty().LightingOff()
        if show_forces and force_values:
            mass,thrust,cl,cd,area=force_values;wind=unit(flow.wind);lift_dir=np.array([-wind[2],0,wind[0]])
            dynamic=.5*flow.rho*flow.U**2*area
            forces=[(dynamic*cl,lift_dir,(.25,.63,1.),"L"),(dynamic*cd,wind,(1.,.53,.2),"D"),(mass*9.80665,-lift_dir,(.92,.90,.78),"W"),(thrust,-wind,(.24,.87,.65),"T")]
            maximum=max(max(abs(f[0]) for f in forces),1)
            for value,d,col,label in forces:
                if abs(value)<1e-8:continue
                d=unit(d*np.sign(value));end=d*s*(.32+.48*abs(value)/maximum)
                src=vtk.vtkArrowSource();src.SetTipResolution(20);src.SetShaftResolution(12);src.SetTipRadius(.038);src.SetShaftRadius(.012);src.Update()
                y=unit(np.cross(d,[0,0,1] if abs(d[2])<.9 else [0,1,0]));z=np.cross(d,y);rot=np.column_stack([d,y,z]);matrix=vtk.vtkMatrix4x4()
                for ii in range(3):
                    for jj in range(3):matrix.SetElement(ii,jj,float(rot[ii,jj]*np.linalg.norm(end)))
                tr=vtk.vtkTransform();tr.SetMatrix(matrix);f=vtk.vtkTransformPolyDataFilter();f.SetTransform(tr);f.SetInputConnection(src.GetOutputPort());f.Update()
                self.poly_actor(f.GetOutput(),color=col)
                text=vtk.vtkBillboardTextActor3D();text.SetInput(f"{label} {abs(value):.0f} N");text.SetPosition(*(end*1.12));text.GetTextProperty().SetColor(*col);text.GetTextProperty().SetFontSize(15);text.GetTextProperty().SetBold(True);self.renderer.AddActor(text)
        # The solver works in body coordinates. Rotate the whole scene into the fixed wind tunnel.
        transform=vtk.vtkTransform();transform.RotateY(flow.alpha)
        props=self.renderer.GetViewProps();props.InitTraversal()
        for _ in range(props.GetNumberOfItems()):
            actor=props.GetNextProp()
            if actor.IsA("vtkProp3D"):actor.SetUserTransform(transform)
        # Compact viewport legend / state text.
        text=vtk.vtkTextActor();text.SetInput("STEADY POTENTIAL FLOW   •   "+("TRIANGULAR PANELS" if b.smooth else "ANALYTICAL / SQUARE PANELS"))
        text.SetPosition(14,15);text.GetTextProperty().SetFontSize(13);text.GetTextProperty().SetColor(.7,.84,.88);self.renderer.AddActor2D(text)
        scalar=vtk.vtkScalarBarActor();scalar.SetLookupTable(lut if mode=="Pressure coefficient" else speed_lut);scalar.SetTitle("Cp" if mode=="Pressure coefficient" else "Speed / U")
        scalar.SetNumberOfLabels(4);scalar.SetOrientationToVertical();scalar.SetPosition(.91,.18);scalar.SetWidth(.075);scalar.SetHeight(.55)
        for prop in [scalar.GetTitleTextProperty(),scalar.GetLabelTextProperty()]:
            prop.SetColor(.87,.94,.95);prop.SetFontSize(12);prop.ShadowOff()
        self.renderer.AddActor2D(scalar)
        self.time=0.;self.update_particles()
        if reset or old is None:self.view("Perspective")
        else:self.renderer.ResetCameraClippingRange();self.render()

    def update_particles(self):
        from vtkmodules.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
        if not self.traces:return
        head,tail,speed=tracer_positions(self.traces,self.time,particles=3)
        if not len(head):return
        # Short bright path segments move through depth-correct 3D space.
        points=np.stack([tail,head],axis=1).reshape(-1,3).astype(np.float32)
        pt=self.particle_poly.GetPoints();pt.SetData(numpy_to_vtk(points,deep=True));pt.Modified()
        lines=self.vtk.vtkCellArray();lines.SetData(numpy_to_vtkIdTypeArray(np.arange(0,len(points)+1,2,dtype=np.int64),deep=True),
            numpy_to_vtkIdTypeArray(np.arange(len(points),dtype=np.int64),deep=True))
        self.particle_poly.SetLines(lines);self.particle_poly.Modified()

    def render(self):
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from PIL import Image
        if self.closed or not self.visible or not self.flow:return
        self.window.Render();self.capture.Modified();self.capture.Update()
        out=self.capture.GetOutput();w,h,_=out.GetDimensions()
        if w==0 or h==0:return
        arr=vtk_to_numpy(out.GetPointData().GetScalars()).reshape(h,w,3)[::-1].copy()
        self.last_image=Image.fromarray(arr)
        if getattr(self,"axes",True):
            from PIL import ImageDraw
            draw=ImageDraw.Draw(self.last_image)
            matrix=self.renderer.GetActiveCamera().GetViewTransformMatrix()
            for i,(label,color) in enumerate(zip("XYZ",("#ff7777","#75f498","#78bfff"))):
                x=54+33*matrix.GetElement(0,i);y=h-76-33*matrix.GetElement(1,i)
                draw.line((54,h-76,x,y),fill=color,width=3)
                draw.text((x+2,y-9),label,fill=color)
        tw,th=self.widget.winfo_width(),self.widget.winfo_height()
        shown=self.last_image if (tw,th)==(w,h) else self.last_image.resize((tw,th),Image.Resampling.BILINEAR)
        self.photo=self.ImageTk.PhotoImage(shown,master=self.widget)
        self.widget.itemconfigure(self.image_id,image=self.photo);self.frame_count+=1

    def tick(self):
        import time
        if self.closed:return
        now=time.perf_counter();delta=min(max(now-self.last,0),.18) if self.last else 0;self.last=now
        if self.visible and self.running and self.flow and self.traces:
            self.time+=delta*self.speed;self.update_particles();self.render()
        self.timer=self.widget.after(40,self.tick)

    def close(self):
        self.closed=True
        if self.timer:self.widget.after_cancel(self.timer)
        if self.resize_job:self.widget.after_cancel(self.resize_job)
        self.window.Finalize()


def plot_tunnel(fig,flow,index,report,show_forces=False,show_vectors=True,mass=1,thrust=0,angles=(25,-65),force_cl=0.,force_cd=0.,force_area=1.,show_streamlines=False):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib import cm,colors,colormaps
    fig.clear(); gs=fig.add_gridspec(1,2,width_ratios=[1.05,1])
    ax=fig.add_subplot(gs[0,0],projection="3d",computed_zorder=False); sl=fig.add_subplot(gs[0,1])
    b=flow.body; c=flow.centers; scale=max(b.bounds)
    L=np.maximum(b.bounds,scale*.45)+scale*.72
    lim=np.maximum(L,abs(report["probe"])+report["half"]*1.2)
    norm=colors.Normalize(-2.,1.); cmap=colormaps["coolwarm"]
    if b.shape=="Sphere":
        theta=np.linspace(0,np.pi,38); ph=np.linspace(0,2*np.pi,60); T,P=np.meshgrid(theta,ph)
        pos=b.r*np.stack([np.sin(T)*np.cos(P),np.sin(T)*np.sin(P),np.cos(T)],axis=-1)
        sv,_=flow.evaluate(pos.reshape(-1,3)); cp=1-np.sum(sv**2,axis=1)/flow.U**2
        ax.plot_surface(pos[:,:,0],pos[:,:,1],pos[:,:,2],facecolors=cmap(norm(cp.reshape(T.shape))),rstride=1,cstride=1,shade=False,linewidth=0,zorder=2)
    elif b.smooth:
        from scipy.spatial import cKDTree
        from vtkmodules.util.numpy_support import vtk_to_numpy
        mesh=b.visual_mesh
        points=vtk_to_numpy(mesh.GetPoints().GetData());tri=vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1,3)
        # Lower density for matplotlib export only; use full mesh in live VTK viewport.
        if len(tri)>12000:
            import vtk
            dec=vtk.vtkQuadricDecimation();dec.SetInputData(mesh);dec.SetTargetReduction(1-12000/len(tri));dec.Update()
            m=dec.GetOutput();points=vtk_to_numpy(m.GetPoints().GetData());tri=vtk_to_numpy(m.GetPolys().GetConnectivityArray()).reshape(-1,3)
        verts=points[tri];idx=cKDTree(flow.centers).query(verts.mean(axis=1))[1]
        pc=Poly3DCollection(verts,facecolors=cmap(norm(flow.surface_cp[idx])),edgecolor="none",linewidth=0,zorder=2)
        ax.add_collection3d(pc)
    else:
        pc=Poly3DCollection(b.verts,facecolors=cmap(norm(flow.surface_cp)),edgecolor=(.22,.29,.34,.22),linewidth=.26,alpha=.98,zorder=2)
        ax.add_collection3d(pc)
    # Arrows in 3D, separate from the detailed central slice.
    if show_vectors:
        X,Y,Z=np.meshgrid(np.linspace(-L[0],L[0],9),np.linspace(-L[1],L[1],7),np.linspace(-L[2],L[2],5))
        pts=np.c_[X.ravel(),Y.ravel(),Z.ravel()]; pts=pts[~b.solid(pts)]
        # Avoid sharp boundary/edge singularities in visualization samples.
        dv,_=flow.evaluate(pts); speed=np.linalg.norm(dv,axis=1)
        dv=dv/np.maximum(speed[:,None],EPS)
        ax.quiver(*pts.T,*dv.T,length=.18*scale,normalize=False,color=TEAL,alpha=.40,linewidth=.55,arrow_length_ratio=.25,zorder=1)
    if show_streamlines:
        for trace,clock,speed in get_traces(flow):
            ax.plot(*trace.T,color=TEAL,alpha=.58,lw=.7,zorder=3)
    p=report["point"]; q=report["probe"]; half=report["half"]
    ax.scatter(*p,c=ORANGE,s=66,marker="o",edgecolors="white",depthshade=False,zorder=20)
    ax.scatter(*q,c=PURPLE,s=32,marker="D",depthshade=False,zorder=21)
    ax.plot(*np.array([p,q]).T,color=ORANGE,lw=1.5,ls="--",zorder=19)
    v=unit(report["surface_v"]); ax.quiver(*p,*v,length=.45*scale,color=ORANGE,linewidth=2.4,zorder=22)
    # Cube edges and Stokes circulation loop.
    for d in range(3):
        other=[j for j in range(3) if j!=d]
        for a in (-1,1):
            for s in (-1,1):
                p0=q.copy(); p1=q.copy()
                p0[d]-=half; p1[d]+=half
                p0[other]+=half*np.array([a,s]); p1[other]+=half*np.array([a,s])
                ax.plot(*np.array([p0,p1]).T,color=PURPLE,alpha=.76,lw=.9,zorder=19)
    ax.plot(*report["path"].T,color=PURPLE,lw=2.2,zorder=19)
    if show_forces:
        drag_dir=unit(flow.wind); lift_dir=np.array([-drag_dir[2],0,drag_dir[0]])
        dynamic=.5*flow.rho*flow.U**2*force_area
        forces=[(dynamic*force_cd,drag_dir,"Drag",ORANGE),(dynamic*force_cl,lift_dir,"Lift",BLUE),
                (mass*9.80665,np.array([0.,0.,-1.]),"Weight",INK),
                (thrust,-drag_dir,"Thrust",TEAL)]
        maximum=max(max(abs(f[0]) for f in forces),1.)
        for value,d,label,color in forces:
            if abs(value)<1e-7: continue
            end=d*np.sign(value)*scale*(.45+.65*abs(value)/maximum)
            ax.quiver(0,0,0,*end,color=color,linewidth=2.4,arrow_length_ratio=.2,zorder=25)
            ax.text(*(end*1.08),f"{label}\n{value:.1f} N",color=color,fontsize=7,ha="center",zorder=26)
    ax.set(xlim=(-lim[0],lim[0]),ylim=(-lim[1],lim[1]),zlim=(-lim[2],lim[2]),xlabel="x (m)",ylabel="y (m)",zlabel="z (m)")
    ax.set_box_aspect(lim.copy()); ax.view_init(*angles); ax.tick_params(labelsize=7,pad=0)
    ax.set_title("3D pressure coefficient  Cₚ",loc="left",fontsize=11,color=INK,fontweight="bold")
    m=cm.ScalarMappable(norm=norm,cmap=cmap); fig.colorbar(m,ax=ax,shrink=.48,pad=.08,label="Cₚ")
    # Probe-centered XZ plane. Mask the actual solid; streamline projection only.
    x=np.linspace(-lim[0],lim[0],62); z=np.linspace(-lim[2],lim[2],62); X,Z=np.meshgrid(x,z)
    y0=p[1]; pts=np.c_[X.ravel(),np.full(X.size,y0),Z.ravel()]
    inside=b.solid(pts); vel=np.zeros_like(pts); outside=~inside
    vel[outside],_=flow.evaluate(pts[outside])
    U=vel[:,0].reshape(X.shape); W=vel[:,2].reshape(X.shape)
    sp=np.linalg.norm(vel,axis=1).reshape(X.shape); mask=inside.reshape(X.shape)
    vmax=max(flow.U*1.65,np.percentile(sp[~mask],90) if np.any(~mask) else flow.U)
    im=sl.pcolormesh(X,Z,np.ma.masked_where(mask,sp),cmap="viridis",vmin=0,vmax=vmax,shading="auto")
    sl.streamplot(x,z,np.ma.masked_where(mask,U),np.ma.masked_where(mask,W),color="white",linewidth=.68,density=1.2,arrowsize=.8)
    if mask.any():
        sl.contourf(X,Z,mask.astype(float),levels=[.5,1.5],colors=[INK])
    sl.scatter(p[0],p[2],c=ORANGE,s=85,marker="+",lw=2.3,zorder=8)
    sl.scatter(q[0],q[2],c=PURPLE,s=34,marker="D",edgecolors="white",zorder=8)
    sl.set(xlabel="x (m)",ylabel="z (m)",aspect="equal",xlim=(x[0],x[-1]),ylim=(z[0],z[-1]))
    style_axis(sl,f"XZ slice · y = {y0:.2f} m")
    fig.colorbar(im,ax=sl,shrink=.62,label="Speed (m/s)")
    return ax,sl

def rotate2(points,angle):
    a=np.deg2rad(angle); return np.asarray(points)@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])

def draw_flap_schematic(ax,code,flap,delta,hinge):
    upper,lower=naca(code,100)
    ax.fill(*np.vstack([upper,lower[::-1]]).T,color="#c7dbe3",edgecolor=BLUE,lw=1)
    pivot=np.array([hinge,float(camber(code,hinge))])
    if flap!="None":
        d=-abs(delta); c=1-hinge
        if flap=="Plain":
            ax.clear(); poly=flap_surrogate(code,flap,delta,hinge)
            ax.fill(*poly.T,color="#c7dbe3",edgecolor=BLUE,lw=1)
        elif flap=="Split":
            pts=np.array([pivot+np.array([0.,-.025]),pivot+rotate2([[c,0]],d)[0]+np.array([0.,-.025])])
            ax.plot(*pts.T,color=ORANGE,lw=5,solid_capstyle="round")
        else:
            shift=.032 if flap=="Slotted" else .12
            start=pivot+np.array([shift,-.055])
            u,l=naca("0012",35)
            poly=np.vstack([u,l[::-1]])*c
            ax.fill(*(rotate2(poly,d)+start).T,color="#e5ad91",edgecolor=ORANGE,lw=1)
        ax.scatter(*pivot,s=20,c=ORANGE,zorder=6)
    ax.axhline(0,color=MUTED,lw=.6,ls="--")
    ax.set(xlim=(-.04,1.18),ylim=(-.35,.20),aspect="equal",xlabel="x/c")
    style_axis(ax,flap+" flap · schematic" if flap!="None" else "Clean airfoil · section")

def draw_aircraft(ax,span,area,length,params,show_forces=False):
    # Planform, dimensional, x downstream; span y.
    from matplotlib.patches import Ellipse, Polygon
    chord=area/span
    ax.add_patch(Ellipse((0,0),length,.13*length,color="#becfd6",ec=INK,lw=1))
    root=2*chord/1.60;tip=.60*root;x0=-.12*length-root/2;xt=x0+.115*span/2
    ax.add_patch(Polygon([[x0,0],[xt,-span/2],[xt+tip,-span/2],[x0+root,0],[xt+tip,span/2],[xt,span/2]],closed=True,fc="#a7cbd0",ec=TEAL,lw=1.2))
    tw=.36*span;tx=.295*length;tr=min(.44*chord,.19*length);ttx=tx+.22*tw/2
    ax.add_patch(Polygon([[tx,0],[ttx,-tw/2],[ttx+.58*tr,-tw/2],[tx+tr,0],[ttx+.58*tr,tw/2],[ttx,tw/2]],fc="#c7dbe3",ec=INK,lw=.8))
    ax.annotate("",xy=(x0-chord*.12,span/2),xytext=(x0-chord*.12,-span/2),arrowprops={"arrowstyle":"<->","color":MUTED,"lw":1})
    ax.text(x0-chord*.21,0,f"b = {span:g} m",rotation=90,ha="right",va="center",fontsize=8,color=MUTED)
    ax.annotate("",xy=(x0+chord,-span/2-.07*span),xytext=(x0,-span/2-.07*span),arrowprops={"arrowstyle":"<->","color":MUTED,"lw":1})
    ax.text(x0+chord/2,-span/2-.11*span,f"mean c = {chord:.2f} m",ha="center",va="top",fontsize=8,color=MUTED)
    ax.set(xlim=(-max(length*.64,abs(x0)+chord*.4),max(length*.64,abs(x0+chord)+chord*.2)),ylim=(-.68*span,.65*span),aspect="equal",xlabel="x (m)",ylabel="y (m)")
    style_axis(ax,f"Aircraft planform · S = {area:g} m²")

def plot_aero(fig,panel,params,U,alpha,code,flap,delta,hinge,aircraft,span,area,length,e,show_forces,reference=None):
    fig.clear(); gs=fig.add_gridspec(2,3,height_ratios=[1.22,1])
    ax=fig.add_subplot(gs[0,:2]); side=fig.add_subplot(gs[0,2])
    x=np.linspace(-.55,1.6,126); y=np.linspace(-.64,.64,90); X,Y=np.meshgrid(x,y)
    pts=rotate2(np.c_[X.ravel(),Y.ravel()] - [.25,0],alpha)+[.25,0]; inside=panel.inside(pts); v=rotate2(panel.velocity(pts),-alpha)
    sp=np.linalg.norm(v,axis=1).reshape(X.shape)
    mask=inside.reshape(X.shape)
    im=ax.pcolormesh(X,Y,np.ma.masked_where(mask,sp),shading="auto",vmin=.0,vmax=1.9,cmap="viridis")
    ax.streamplot(x,y,np.ma.masked_where(mask,v[:,0].reshape(X.shape)),np.ma.masked_where(mask,v[:,1].reshape(X.shape)),color="white",linewidth=.65,density=1.2,arrowsize=.78)
    ax.fill(*(rotate2(panel.poly-[.25,0],-alpha)+[.25,0]).T,fc=INK,ec="white",lw=.8,zorder=6)
    ax.axhline(0,xmin=.26,xmax=.72,color="#b9d2da",ls="--",lw=.6,zorder=7)
    # Forces in body coordinates; arrows scale independently from physical units for legibility.
    if show_forces:
        wind=np.array([1.,0.]); lift=np.array([-wind[1],wind[0]])
        terms=[(params["lift"],lift,BLUE,"L"),(params["drag"],wind,ORANGE,"D")]
        if aircraft: terms += [(params["weight"],-lift,INK,"W"),(params["thrust"],-wind,TEAL,"T")]
        maxf=max(max(abs(t[0]) for t in terms),1.)
        for val,d,color,label in terms:
            if abs(val)<1e-8: continue
            origin=np.array([.40,0]); tip=origin+np.sign(val)*d*(.14+.35*abs(val)/maxf)
            ax.annotate("",xy=tip,xytext=origin,arrowprops={"arrowstyle":"-|>","color":color,"lw":2.5},zorder=10)
            ax.text(*(tip+.035*unit(tip-origin)),f"{label} {val:.0f} N"+("" if aircraft else "/m"),fontsize=8,color="white",
                ha="center",va="center",bbox={"fc":color,"ec":"none","pad":2,"alpha":.95},zorder=11)
    ax.set(xlim=(-.55,1.6),ylim=(-.64,.64),aspect="equal",xlabel="x/c",ylabel="z/c")
    label="2D panel flow · clean" if flap=="None" else "2D panel flow · deflected single-element" + (" surrogate" if flap!="Plain" else "")
    style_axis(ax,label)
    fig.colorbar(im,ax=ax,shrink=.7,label="|V| / U∞")
    if aircraft: draw_aircraft(side,span,area,length,params)
    else: draw_flap_schematic(side,code,flap,delta,hinge)
    ang=np.linspace(min(-20,alpha),max(30,alpha),301)
    cl,cd,ld,lin=coefficients(ang,code,flap,delta,hinge,params["re"],params["ar"],e)
    for ax1,yval,current,ttl,ylabel,color in zip([fig.add_subplot(gs[1,k]) for k in range(3)],[cl,cd,ld],
             [params["cl"],params["cd"],params["ld"]],
             ["Lift coefficient","Drag coefficient","Lift-to-drag ratio"],["CL","CD","L/D"],[BLUE,ORANGE,TEAL]):
        style_axis(ax1,ttl)
        ax1.plot(ang,yval,color=color,lw=2.2,label="Teaching model")
        if reference is not None:
            ar,cr,dr=reference.T
            vals=cr if ylabel=="CL" else dr if ylabel=="CD" else cr/dr
            ax1.scatter(ar,vals,s=14,facecolors="none",edgecolors=INK,label="Imported data",zorder=4)
            ax1.legend(loc="lower right",fontsize=7,framealpha=.8)
        ax1.axvline(alpha,color=MUTED,ls="--",lw=.9); ax1.scatter(alpha,current,c=color,edgecolors="white",s=58,zorder=5)
        ax1.axhline(0,color=GRID,lw=.8); ax1.grid(alpha=.45,color=GRID)
        ax1.set(xlabel="Angle of attack α (°)",ylabel=ylabel,xlim=(ang[0],ang[-1]))
        ax1.text(.04,.94,f"{current:.3f}",transform=ax1.transAxes,color=color,fontweight="bold",va="top",fontsize=10)
    return ax

def vector_text(v):
    return "(" + ", ".join(f"{x:+.5g}" for x in v) + ")"

def theorem_text(f,r):
    def fmt(a,b): return f"{a:+.6e}     {b:+.6e}     |Δ|={abs(a-b):.2e}"
    r={k:f.world(v) if k in ("point","normal","surface_v","velocity","probe","curl") else v for k,v in r.items()}
    p,n=r["point"],r["normal"]
    text=f"""SURFACE PROBE · nearest panel, world XYZ (exterior limit)
Green I and φ use the potential component only. Gauss and Stokes include the vortex.
p = {vector_text(p)} m      n = {vector_text(n)}
V = {vector_text(r["surface_v"])} m/s      |V| = {np.linalg.norm(r["surface_v"]):.5g} m/s
V·n = {r["surface_normal_flux"]:+.5e} m/s   (local volume flux per unit surface area)
Cₚ = {r["cp"]:+.4f}        ρ V·n = {f.rho*r["surface_normal_flux"]:+.5e} kg/(m² s)
EXTERIOR CONTROL VOLUME   center = {vector_text(r["probe"])} m, side = {2*r["half"]:.3g} m
V(q) = {vector_text(r["velocity"])} m/s   φ(q) = {r["potential"]:+.5g} m²/s
Mass flux vector ρV(q) = {vector_text(f.rho*r["velocity"])} kg/(m² s)
Open patch flux ∫ V·n dA = {r["patch_flux"]:+.6e} m³/s     mass flux = {r["mass_flux"]:+.6e} kg/s

INTEGRAL THEOREMS                                  boundary / volume or surface / mismatch
Gauss:   ∮ V·n dA = ∭ ∇·V dV                      {fmt(r["gauss_surface"],r["gauss_volume"])}  m³/s
Green I: ∮ φ ∂φ/∂n dA = ∭ (|∇φ|² + φ∇²φ) dV       {fmt(r["green_surface"],r["green_volume"])}  m⁵/s²
Stokes:  ∮ V·dl = ∬ (∇×V)·n dA                    {fmt(r["stokes_line"],r["stokes_surface"])}  m²/s
Continuity (steady, constant ρ): ∇·V = {r["div"]:+.4e} 1/s;   ∇·(ρV) = {r["continuity"]:+.4e} kg/(m³ s)
Curl at q = {vector_text(r["curl"])} 1/s
"""
    descr="Exact analytical sphere potential flow." if f.body.shape=="Sphere" else f"{len(f.centers)} {'triangular source panels on smooth aircraft geometry' if f.body.smooth else 'square source panels on a voxelized surface'}. Max normal boundary residual: {f.bc:.2e} m/s; net source: {f.source_net:.2e} m³/s."
    if f.body.smooth:descr+=f" Rendering mesh: {f.body.mesh_count:,} loft triangles; solver open/nonmanifold edges: {f.body.open_edges}."
    F=f.world(f.pressure_force())
    return text+f"MODEL: {descr}\nIdeal net pressure force: {vector_text(F)} N (no viscous drag; nonzero discrete residual is not validated aerodynamic lift or drag).\nThe cube is outside the solid; Stokes uses its central coordinate plane. Results converge with quadrature. The theorems verify a specified velocity field; they do not by themselves solve it."

def elementary_text(model,point,rho):
    if model.masked(*point):
        return model.formula()+"\n\nProbe is in the singularity/solid region; choose a fluid point outside the dark disk."
    ph,ps,u,v=[float(a) for a in model.evaluate(*point)]
    h=1e-4; x,y=point
    vx1=model.evaluate(x+h,y); vx2=model.evaluate(x-h,y); vy1=model.evaluate(x,y+h); vy2=model.evaluate(x,y-h)
    dudx=(vx1[2]-vx2[2])/(2*h); dvdy=(vy1[3]-vy2[3])/(2*h)
    curl=(vx1[3]-vx2[3]-(vy1[2]-vy2[2]))/(2*h)
    return (f"{model.formula()}\n\nAt (x,y) = ({x:.3f}, {y:.3f}) m   |   φ = {ph:+.6g} m²/s   |   ψ = {ps:+.6g} m²/s\n"
      f"V = ({u:+.6g}, {v:+.6g}) m/s      |V| = {np.hypot(u,v):.6g} m/s     mass flux vector ρV = ({rho*u:+.5g}, {rho*v:+.5g}) kg/(m² s)\n"
      f"∇·V = {dudx+dvdy:+.4e} 1/s      ωz = ∂v/∂x − ∂u/∂y = {curl:+.4e} 1/s\n"
      "X=x−x₀, Y=y−y₀, r²=X²+Y²; θp=atan2(Y,X), θ=flow/doublet orientation. Q and Γ in m²/s; κ in m³/s. "
      "Potential and stream function may be multivalued across a branch cut. Derivatives shown away from singularities. White streamlines / dark dashed ψ contours, solid φ contours.")

def aero_text(panel,p,a,code,flap,delta,aircraft):
    warning=[]
    if p["mach"]>.3: warning.append("M > 0.3: incompressible formulation unreliable.")
    if p["re"]<1e5: warning.append("Low-Re separation/transition not represented.")
    if abs(p["cl"]-p["linear"])>.01: warning.append("Beyond assumed stall envelope: displayed curves are heuristic, not CFD.")
    if abs(delta)>20 and flap!="None": warning.append("Large flap deflection: separated-flow effects not resolved.")
    if flap in ("Split","Slotted","Fowler"): warning.append("Flow mesh uses a single-element deflection surrogate; actual flap gap/extension not solved.")
    if not warning: warning.append("Attached-flow learning model; compare to measured data before design.")
    units="N" if aircraft else "N/m span"
    return (f"NACA {code}     α = {a:.2f}°     {flap} flap     δ = {delta if flap!='None' else 0:.1f}°\n"
        f"CL = {p['cl']:+.4f}     CD = {p['cd']:.4f}     L/D = {p['ld']:+.3f}     q = {p['q']:.2f} Pa\n"
        f"Lift = {p['lift']:+.3f} {units}     Drag = {p['drag']:.3f} {units}     Re = {p['re']:.3e}     Mach ≈ {p['mach']:.3f}\n"
        +(f"AR = {p['ar']:.3f}     Mean chord = {p['chord']:.3f} m     W/S = {p['wingload']:.3f} N/m²\nWeight = {p['weight']:.3f} N     Thrust = {p['thrust']:.3f} N     L−W = {p['netz']:+.3f} N     T−D = {-p['netx']:+.3f} N (steady level reference)\n" if aircraft else "")
        +f"Potential panel pressure integration: sectional Cl = {panel.cl:+.4f}, ideal Cd ≈ {panel.cd_ideal:+.4f}, no-penetration residual = {panel.bc:.2e} U∞.\n"
        "Performance graphs: thin-airfoil slope + camber + flap effectiveness, finite-wing correction where applicable, assumed drag polar and smooth stall envelope; coefficients are computed estimates, NOT NASA experimental values.\n"+"  •  ".join(warning))


def run_gui():
    import tkinter as tk
    from tkinter import ttk,messagebox,filedialog
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg,NavigationToolbar2Tk
    from mpl_toolkits.mplot3d import proj3d

    class Lab:
        def __init__(self):
            from concurrent.futures import ThreadPoolExecutor
            self.t_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="AeroLab solver")
            self.t_busy=False;self.t_future=None
            self.root=tk.Tk(); self.root.title("AeroLab 3 — Live aerodynamics laboratory")
            self.root.geometry("1580x970"); self.root.minsize(1260,760)
            self.root.configure(bg=BG)
            style=ttk.Style(self.root)
            try: style.theme_use("clam")
            except tk.TclError: pass
            style.configure(".",font=("Segoe UI",10),background=BG,foreground=INK)
            style.configure("TFrame",background=BG)
            style.configure("TLabel",background=BG,foreground=INK)
            style.configure("TNotebook",background=BG,borderwidth=0)
            style.configure("TNotebook.Tab",padding=(18,10),font=("Segoe UI",10,"bold"))
            style.map("TNotebook.Tab",background=[("selected","white")],foreground=[("selected",TEAL)])
            style.configure("Accent.TButton",background=TEAL,foreground="white",padding=9,font=("Segoe UI",10,"bold"))
            style.map("Accent.TButton",background=[("active","#006a6e")],foreground=[("active","white")])
            style.configure("TButton",padding=6)
            style.configure("Section.TLabel",font=("Segoe UI",10,"bold"),foreground=TEAL)
            style.configure("TCheckbutton",background=BG)
            header=tk.Frame(self.root,bg=INK,height=66)
            header.pack(fill="x"); header.pack_propagate(False)
            tk.Label(header,text="AeroLab 3",font=("Segoe UI",23,"bold"),bg=INK,fg="white").pack(side="left",padx=(24,19))
            tk.Label(header,text="LIVE AERODYNAMICS LAB",font=("Segoe UI",10,"bold"),bg=INK,fg="#a9ccd3").pack(side="left")
            tk.Label(header,text="SI units   •   potential flow + estimated polars",font=("Segoe UI",10),bg=INK,fg="#c1d4df").pack(side="right",padx=22)
            self.status=tk.StringVar(value="Ready")
            ttk.Label(self.root,textvariable=self.status,padding=(14,6),foreground=MUTED).pack(side="bottom",fill="x")
            self.nb=ttk.Notebook(self.root); self.nb.pack(fill="both",expand=True,padx=10,pady=8)
            self.reference=None; self.reference_key=None; self.reference_name=None
            self.flow=None; self.panel=None; self.element=None; self.tunnel_r=None; self.aero_state=None
            self.tunnel_index=0; self.point2=(1.3,1.1); self.t_display=(25,-65)
            self.build_tunnel(); self.build_elementary(); self.build_aero(); self.build_section(); self.build_guide()
            self.nb.bind("<<NotebookTabChanged>>",self.tab_changed)
            self.root.protocol("WM_DELETE_WINDOW",self.close)
            self.root.after(120,self.update_tunnel)

        def tab_changed(self,event=None):
            idx=self.nb.index(self.nb.select())
            self.live.visible=idx==0
            if idx==0 and self.live.flow:self.live.render()
            if idx==3 and self.section_state is None:self.root.after(70,self.solve_section)
            if idx==1 and self.element is None: self.root.after(70,self.update_elementary)
            if idx==2 and self.panel is None: self.root.after(70,self.update_aero)

        def new_tab(self,title,tunnel=False):
            parent=ttk.Frame(self.nb); self.nb.add(parent,text=title)
            # Scrollable sidebar; fixed width so visual area remains stable.
            wrap=ttk.Frame(parent,width=302); wrap.pack(side="left",fill="y",padx=(8,7),pady=8); wrap.pack_propagate(False)
            canvas=tk.Canvas(wrap,bg=BG,highlightthickness=0,width=278)
            scroll=ttk.Scrollbar(wrap,orient="vertical",command=canvas.yview)
            scroll.pack(side="right",fill="y"); canvas.pack(side="left",fill="both",expand=True)
            canvas.configure(yscrollcommand=scroll.set)
            side=ttk.Frame(canvas,padding=(7,6,8,12)); item=canvas.create_window((0,0),window=side,anchor="nw")
            side.bind("<Configure>",lambda e:canvas.configure(scrollregion=canvas.bbox("all")))
            canvas.bind("<Configure>",lambda e:canvas.itemconfigure(item,width=e.width))
            def wheel(e):
                canvas.yview_scroll(int(-e.delta/120) if e.delta else (1 if getattr(e,"num",0)==5 else -1),"units")
            side.bind("<Enter>",lambda e: (canvas.bind_all("<MouseWheel>",wheel),canvas.bind_all("<Button-4>",wheel),canvas.bind_all("<Button-5>",wheel)))
            side.bind("<Leave>",lambda e: (canvas.unbind_all("<MouseWheel>"),canvas.unbind_all("<Button-4>"),canvas.unbind_all("<Button-5>")))
            main=ttk.Frame(parent); main.pack(side="left",fill="both",expand=True,padx=(0,8),pady=8)
            if tunnel:return self.new_tunnel_main(parent,side,main)
            pane=ttk.Panedwindow(main,orient="vertical"); pane.pack(fill="both",expand=True)
            plot_frame=ttk.Frame(pane); report_frame=ttk.Frame(pane); pane.add(plot_frame,weight=3); pane.add(report_frame,weight=2)
            fig=make_figure((10,5.8))
            canvas_plot=FigureCanvasTkAgg(fig,master=plot_frame); canvas_plot.get_tk_widget().pack(fill="both",expand=True)
            tool=NavigationToolbar2Tk(canvas_plot,plot_frame,pack_toolbar=False); tool.update(); tool.pack(fill="x")
            titlebar=ttk.Frame(report_frame); titlebar.pack(fill="x")
            ttk.Label(titlebar,text="CALCULATIONS & MODEL NOTES",style="Section.TLabel",padding=(4,4)).pack(side="left")
            report=tk.Text(report_frame,bg="white",fg=INK,font=("Consolas",10),relief="flat",padx=12,pady=10,wrap="word",height=9)
            rs=ttk.Scrollbar(report_frame,command=report.yview); rs.pack(side="right",fill="y")
            report.configure(yscrollcommand=rs.set); report.pack(fill="both",expand=True); report.configure(state="disabled")
            ttk.Button(titlebar,text="Copy results",command=lambda:self.copy_report(report)).pack(side="right")
            return parent,side,fig,canvas_plot,report,tool

        def new_tunnel_main(self,parent,side,main):
            """Dedicated interactive 3D viewport, separate from the graph canvas."""
            bar=tk.Frame(main,bg="white",highlightbackground=GRID,highlightthickness=1)
            bar.pack(fill="x",pady=(0,6))
            self.play_label=tk.StringVar(value="Pause flow")
            self.play_button=ttk.Button(bar,textvariable=self.play_label,command=self.toggle_play,style="Accent.TButton")
            self.play_button.pack(side="left",padx=7,pady=6)
            self.tviewvar=tk.StringVar(value="Perspective")
            ttk.Label(bar,text="Camera",background="white").pack(side="left",padx=(9,4))
            v=ttk.Combobox(bar,values=["Perspective","Top","Side","Front","Rear"],textvariable=self.tviewvar,width=12,state="readonly")
            v.pack(side="left",padx=3);v.bind("<<ComboboxSelected>>",lambda e:self.live.view(self.tviewvar.get()))
            ttk.Label(bar,text="Surface",background="white").pack(side="left",padx=(12,4))
            self.tmode=tk.StringVar(value="Aircraft finish")
            v=ttk.Combobox(bar,values=["Aircraft finish","Pressure coefficient"],textvariable=self.tmode,width=19,state="readonly")
            v.pack(side="left",padx=3);v.bind("<<ComboboxSelected>>",lambda e:self.redraw_tunnel())
            ttk.Label(bar,text="Animation",background="white").pack(side="left",padx=(12,4))
            self.anim_speed=tk.DoubleVar(value=.22)
            self.anim_readout=tk.StringVar(value="0.22×")
            rate=ttk.Entry(bar,textvariable=self.anim_speed,width=6)
            rate.pack(side="left",padx=4)
            def set_rate(event):
                try:
                    value=self.anim_speed.get()
                    if not .001<=value<=10:raise ValueError
                    self.change_anim_speed(value)
                except (ValueError,tk.TclError):
                    self.anim_speed.set(self.live.speed)
            rate.bind("<Return>",set_rate);rate.bind("<FocusOut>",set_rate)
            ttk.Label(bar,textvariable=self.anim_readout,background="white",width=5).pack(side="left")
            self.flow_status=tk.StringVar(value="Waiting for solver")
            ttk.Label(bar,textvariable=self.flow_status,background="white",foreground=TEAL,font=("Segoe UI",9,"bold")).pack(side="right",padx=8)
            pane=ttk.Panedwindow(main,orient="vertical");pane.pack(fill="both",expand=True)
            self.t_pane=pane
            plot_frame=ttk.Frame(pane);report_frame=ttk.Frame(pane);pane.add(plot_frame,weight=8);pane.add(report_frame,weight=2)
            right=ttk.Frame(plot_frame,width=320);right.pack(side="right",fill="y",padx=(8,0));right.pack_propagate(False)
            vp=tk.Frame(plot_frame,bg="#0e1b28",highlightbackground="#243e4b",highlightthickness=1)
            vp.pack(side="left",fill="both",expand=True)
            self.live_canvas=tk.Canvas(vp,bg="#0e1b28",highlightthickness=0);self.live_canvas.pack(fill="both",expand=True)
            self.live=LiveWindTunnel(self.live_canvas,self.pick_surface)
            self.room_text=tk.StringVar(value="Drag to orbit  ·  Right drag to pan  ·  Scroll to zoom  ·  Click surface to probe")
            tk.Label(vp,bg="#142b39",fg="#c1d7df",textvariable=self.room_text,font=("Segoe UI",10),anchor="w",padx=12,pady=7).pack(fill="x",side="bottom")
            # A compact right-hand inspection rail, always independent of the 3D animation.
            section=tk.Frame(right,bg="white",highlightbackground=GRID,highlightthickness=1)
            section.pack(fill="x",pady=(0,6))
            tk.Label(section,text="Flow conditions",font=("Segoe UI",11,"bold"),bg="white",fg=INK).pack(anchor="w",padx=12,pady=(10,4))
            self.stall_label=tk.Label(section,bg="white",fg=TEAL,font=("Segoe UI",11,"bold"));self.stall_label.pack(anchor="w",padx=12)
            self.tstats=tk.StringVar(value="U∞    — m/s\nMach    —\nPanels    —\nStreamlines    —")
            tk.Label(section,textvariable=self.tstats,bg="white",fg=MUTED,font=("Segoe UI",10),justify="left",anchor="w",padx=12,pady=8).pack(fill="x")
            row=ttk.Frame(right);row.pack(fill="x",pady=(3,4))
            ttk.Label(row,text="Inspect cross-section",style="Section.TLabel").pack(anchor="w")
            self.tsection=tk.StringVar(value="Wing")
            options=ttk.Combobox(row,textvariable=self.tsection,values=["Fuselage / center","Wing","Wing tip","Selected probe"],width=21,state="readonly")
            options.pack(fill="x",pady=(4,0));options.bind("<<ComboboxSelected>>",lambda e:self.redraw_slice())
            fig=make_figure((3.2,3.5));canvas_plot=FigureCanvasTkAgg(fig,master=right);canvas_plot.get_tk_widget().pack(fill="both",expand=True)
            msg=ttk.Label(right,text="Same 3D field, sliced at the selected spanwise station.",wraplength=286,foreground=MUTED,justify="left")
            msg.pack(anchor="w",pady=6)
            titlebar=ttk.Frame(report_frame);titlebar.pack(fill="x")
            ttk.Label(titlebar,text="SURFACE PROBE & VECTOR CALCULUS",style="Section.TLabel",padding=(4,4)).pack(side="left")
            report=tk.Text(report_frame,bg="white",fg=INK,font=("Consolas",10),relief="flat",padx=12,pady=8,wrap="word",height=8)
            rs=ttk.Scrollbar(report_frame,command=report.yview);rs.pack(side="right",fill="y")
            report.configure(yscrollcommand=rs.set);report.pack(fill="both",expand=True);report.configure(state="disabled")
            ttk.Button(titlebar,text="Copy results",command=lambda:self.copy_report(report)).pack(side="right",padx=(7,1))
            self.report_shown=True
            self.report_button=ttk.Button(titlebar,text="Collapse",command=lambda:self.toggle_report(pane,report_frame))
            self.report_button.pack(side="right")
            return parent,side,fig,canvas_plot,report,None

        def toggle_report(self,pane,frame):
            if self.report_shown:
                self.saved_sash=pane.sashpos(0)
                pane.sashpos(0,max(100,pane.winfo_height()-43));self.report_button.configure(text="Expand")
            else:
                pane.sashpos(0,getattr(self,"saved_sash",int(pane.winfo_height()*.72)));self.report_button.configure(text="Collapse")
            self.report_shown=not self.report_shown

        def toggle_play(self):
            self.live.running=not self.live.running
            self.play_label.set("Pause flow" if self.live.running else "Play flow")
            self.flow_status.set("● LIVE · steady field" if self.live.running and self.live.traces else "Ⅱ PAUSED" if not self.live.running else "Streamlines hidden")

        def change_anim_speed(self,value):
            if hasattr(self,"live"):self.live.speed=float(value)
            self.anim_readout.set(f"{float(value):.2f}×")

        def pick_surface(self,point,normal=None):
            if self.flow is None or self.t_busy:return
            try:
                self.tunnel_index=int(np.argmin(np.linalg.norm(self.flow.centers-self.flow.local(point),axis=1)))
                normal=unit(normal) if normal is not None else self.flow.world(self.flow.normals[self.tunnel_index])
                offset=max(.004*max(self.flow.body.bounds),.012*self.flow.body.chord if self.flow.body.smooth else 0)
                sample=self.flow.local(point+offset*normal)
                velocity=self.flow.world(self.flow.evaluate([sample])[0][0])
                self.live.hit=(self.flow,self.flow.local(point),self.flow.local(velocity))
                self.show_vector(point,velocity,f"Sample {offset:.4g} m outward · panel report below")
                self.solve_probe()
            except Exception as exc:self.error(exc)

        def show_vector(self,p,v,note):
            if hasattr(self,"popup") and self.popup.winfo_exists():self.popup.destroy()
            win=self.popup=tk.Toplevel(self.root);win.title("Point vector field");win.transient(self.root)
            win.geometry(f"+{self.root.winfo_rootx()+300}+{self.root.winfo_rooty()+160}")
            lines=["Global    Position m     Velocity m/s"]+[f"{k}       {x:10.4f}    {u:+11.4f}" for k,x,u in zip("XYZ",p,v)]
            lines+=[f"Speed {np.linalg.norm(v):.4f} m/s",f"Direction {vector_text(unit(v))}" if np.linalg.norm(v)>EPS else "Direction undefined at stagnation",f"Azimuth {np.degrees(np.arctan2(v[1],v[0])):.1f}°   Elevation {np.degrees(np.arctan2(v[2],np.hypot(*v[:2]))):.1f}°",note]
            tk.Label(win,text="\n".join(lines),bg=INK,fg="white",font=("Courier",10),justify="left",padx=14,pady=12).pack()
            ttk.Button(win,text="Close",command=win.destroy).pack()

        def redraw_slice(self):
            if self.flow is None or self.tunnel_r is None:return
            try:
                body=self.flow.body;kind=self.tsection.get()
                y0=0.0 if kind=="Fuselage / center" else body.bounds[1]*(.53 if kind=="Wing" else .89) if kind!="Selected probe" else self.tunnel_r["point"][1]
                self.tsax=slice_plot(self.tf,self.flow,y0,self.tunnel_r)
                self.tc.draw_idle()
            except Exception as e:self.error(e)

        def close(self):
            if getattr(self,"t_executor",None):self.t_executor.shutdown(wait=False,cancel_futures=True)
            self.live.close();self.root.destroy()


        def copy_report(self,report):
            self.root.clipboard_clear(); self.root.clipboard_append(report.get("1.0","end-1c")); self.status.set("Results copied to clipboard.")

        def section(self,parent,text):
            ttk.Label(parent,text=text,style="Section.TLabel",padding=(0,12,0,5)).pack(anchor="w")
            ttk.Separator(parent).pack(fill="x",pady=(0,4))

        def hint(self,parent,text):
            ttk.Label(parent,text=text,wraplength=250,justify="left",foreground=MUTED,padding=(0,4,0,4)).pack(anchor="w",fill="x")

        def field(self,parent,label,value,options=None):
            line=ttk.Frame(parent); line.pack(fill="x",pady=3)
            ttk.Label(line,text=label).pack(side="left")
            var=tk.StringVar(value=str(value))
            widget=(ttk.Combobox(line,textvariable=var,values=options,state="readonly",width=14) if options else ttk.Entry(line,textvariable=var,width=14))
            widget.pack(side="right")
            return var,widget

        def num(self,params,key,minval=-np.inf,maxval=np.inf):
            try: v=float(params[key].get())
            except ValueError: raise ValueError(f"{key}: enter a number.")
            if not np.isfinite(v) or not minval<=v<=maxval:
                raise ValueError(f"{key}: allowed range {minval:g} to {maxval:g}.")
            return v

        def add_fields(self,parent,definitions):
            result={}; widgets={}
            for key,label,value,opts in definitions:
                result[key],widgets[key]=self.field(parent,label,value,opts)
            return result,widgets

        def btn(self,side,label,callback,accent=False):
            button=ttk.Button(side,text=label,command=callback,style="Accent.TButton" if accent else "TButton")
            button.pack(fill="x",pady=4); return button

        def report(self,widget,text):
            widget.configure(state="normal"); widget.delete("1.0","end"); widget.insert("1.0",text); widget.configure(state="disabled")

        def busy(self,label):
            self.status.set(label); self.root.configure(cursor="watch"); self.root.update_idletasks()
        def ready(self,label): self.status.set(label); self.root.configure(cursor="")
        def error(self,exc):
            self.ready("Input or calculation error."); messagebox.showerror("AeroLab",str(exc),parent=self.root)

        def build_tunnel(self):
            tab,side,self.tf,self.tc,self.tr,self.tt=self.new_tab("  Live Wind Tunnel  ",tunnel=True)
            self.section(side,"BODY & FLOW")
            self.tv,self.tw=self.add_fields(side,[
                ("Shape","Shape","Aircraft",SHAPES),("Airfoil","Wing airfoil","2412",AIRFOILS),
                ("Flap","Flap type","None",FLAPS),("Deflection","Flap angle (°)",15,None),("Hinge","Hinge x/c",.75,None),
                ("Size","Length / size (m)",8,None),("Span","Wing span (m)",10,None),("Chord","Mean chord (m)",1.6,None),
                ("Speed","Freestream (m/s)",40,None),("Density","Density (kg/m³)",1.225,None),("AoA","Angle of attack (°)",5,None),
                ("Resolution","Solver resolution",11,None)])
            self.hint(side,"Size = diameter for sphere/cylinder, edge for cube, major length for ellipsoid. Wing dimensions apply to wing / aircraft only.")
            for entry in self.tw.values():
                entry.bind("<Return>",lambda e:self.update_tunnel())
            self.btn(side,"Test this profile in 2D",self.transfer_section)
            self.btn(side,"NASA airfoil report",lambda:webbrowser.open(NASA_DATA[self.tv["Airfoil"].get()]))
            self.axes=tk.BooleanVar(value=True);self.vortices=tk.BooleanVar(value=True)
            ttk.Checkbutton(side,text="World XYZ axes",variable=self.axes,command=self.redraw_tunnel).pack(anchor="w")
            ttk.Checkbutton(side,text="Wingtip vortices",variable=self.vortices,command=self.update_tunnel).pack(anchor="w")
            self.solve_button=self.btn(side,"Solve / update aircraft",self.update_tunnel,True)
            self.section(side,"SURFACE PROBE")
            vals,widgets=self.add_fields(side,[("X","Target x (m)",0,None),("Y","Target y (m)",0,None),("Z","Target z (m)",1,None),
                ("Half","Cube half-width (m)",.12,None),("Quadrature","Quadrature order",5,None)])
            self.tv.update(vals)
            self.btn(side,"Snap to closest surface point",self.snap_probe)
            self.hint(side,"Click for the local world vector. Integral reports use the nearest panel. Orange = surface; purple = exterior control cube.")
            self.section(side,"DISPLAY & FORCES")
            self.tvec=tk.BooleanVar(value=False); self.tforce=tk.BooleanVar(value=False); self.tstream=tk.BooleanVar(value=True)
            ttk.Checkbutton(side,text="Show 3D velocity arrows",variable=self.tvec,command=self.redraw_tunnel).pack(anchor="w",pady=4)
            ttk.Checkbutton(side,text="Animated 3D streamlines",variable=self.tstream,command=self.redraw_tunnel).pack(anchor="w",pady=4)
            ttk.Checkbutton(side,text="Show force arrows",variable=self.tforce,command=self.redraw_tunnel).pack(anchor="w",pady=4)
            self.trace_density,wd=self.field(side,"Streamline density","Standard",["Standard","Dense"])
            wd.bind("<<ComboboxSelected>>",lambda e:self.redraw_tunnel())
            vals,force_widgets=self.add_fields(side,[("Mass","Payload (kg)",150,None),("Thrust","Thrust (N)",1300,None),("ForceCL","Force CL",.63,None),("ForceCD","Force CD",.063,None),("ForceArea","Reference area (m²)",16,None)])
            self.tv.update(vals)
            def area_edit(event):
                try:self.tv["Chord"].set(str(float(self.tv["ForceArea"].get())/float(self.tv["Span"].get())))
                except (ValueError,ZeroDivisionError):pass
            force_widgets["ForceArea"].bind("<KeyRelease>",area_edit)
            self.hint(side,"Wing solves set CL/CD from the estimated polar and area from span × chord. Weight is payload only. Flaps use a deflected single-element surrogate.")
            self.btn(side,"Apply display / force inputs",self.redraw_tunnel)
            self.btn(side,"Export probe data (CSV)",self.export_probe)
            self.btn(side,"NASA geometry reference",lambda:webbrowser.open(NASA_GEOMETRY))
            self.live.running=True

        def tunnel_config(self):
            v=self.tv; shape=v["Shape"].get(); size=self.num(v,"Size",.1,1000); span=self.num(v,"Span",.1,1000); chord=self.num(v,"Chord",.05,500)
            if shape in ("Aircraft","Airfoil wing") and span/chord>30: raise ValueError("Teaching wing geometry supports span/chord ≤ 30.")
            if shape=="Aircraft" and (size/chord>25 or span/size>10 or chord/size>1.0): raise ValueError("Aircraft geometry aspect is outside the supported teaching mesh.")
            resolution=int(v["Resolution"].get())
            if not 9<=resolution<=17:raise ValueError("Enter a mesh resolution from 9 to 17.")
            return Body(shape,size,v["Airfoil"].get(),span,chord,resolution,v["Flap"].get(),self.num(v,"Deflection",-45,60),self.num(v,"Hinge",.55,.9),self.vortices.get()),self.num(v,"Speed",.1,340),self.num(v,"AoA",-89,89),self.num(v,"Density",.01,5)

        def update_tunnel(self):
            if self.t_busy:return
            try:
                body,U,a,rho=self.tunnel_config()
                density=1 if self.trace_density.get()=="Standard" else 2
                traces_on=self.tstream.get()
                self.t_busy=True;self.solve_button.configure(state="disabled")
                self.status.set("Solving steady 3D flow in the background…")
                self.flow_status.set("◌ SOLVING")
                self.was_running=self.live.running;self.live.running=False
                def work():
                    flow=TunnelFlow(body,U,a,rho)
                    if flow.gamma:flow.wake()
                    if traces_on:get_traces(flow,density)
                    return flow
                self.t_future=self.t_executor.submit(work)
                self.root.after(80,self.poll_tunnel)
            except Exception as exc:
                self.t_busy=False;self.solve_button.configure(state="normal");self.error(exc)

        def poll_tunnel(self):
            if not self.t_future.done():self.root.after(80,self.poll_tunnel);return
            try:
                self.flow=self.t_future.result()
                body=self.flow.body
                if hasattr(self,"popup") and self.popup.winfo_exists():self.popup.destroy()
                if body.smooth:
                    for key,value in zip(("ForceCL","ForceCD","ForceArea"),(self.flow.cl,self.flow.cd,body.span*body.chord)):
                        self.tv[key].set(f"{value:.7g}")
                target=np.array([-.08*body.size,0.,.075*body.size]) if body.shape=="Aircraft" else np.array([0.,0.,max(body.bounds[2],.1)])
                self.tunnel_index=int(np.argmin(np.linalg.norm(self.flow.centers-target,axis=1)))
                self.live.running=self.was_running
                self.t_busy=False;self.solve_button.configure(state="normal")
                self.solve_probe()
            except Exception as exc:
                self.t_busy=False;self.solve_button.configure(state="normal");self.live.running=self.was_running
                self.error(exc)

        def solve_probe(self):
            v=self.tv; half=self.num(v,"Half",.0001,100); order=int(v["Quadrature"].get())
            if not 2<=order<=9:raise ValueError("Enter a quadrature order from 2 to 9.")
            if half>4*max(self.flow.body.bounds): raise ValueError("Control cube is too large relative to the body.")
            self.busy("Integrating Gauss, Green I, Stokes and continuity…")
            self.tunnel_r=self.flow.theorems(self.tunnel_index,half,order)
            for key,value in zip(("X","Y","Z"),self.flow.world(self.tunnel_r["point"])): v[key].set(f"{value:.6g}")
            self.redraw_tunnel()

        def snap_probe(self):
            if self.t_busy:return
            if self.flow is None: self.update_tunnel(); return
            try:
                self.live.hit=(None,)
                target=self.flow.local([self.num(self.tv,k) for k in ("X","Y","Z")])
                self.tunnel_index=int(np.argmin(np.linalg.norm(self.flow.centers-target,axis=1))); self.solve_probe()
            except Exception as exc: self.error(exc)

        def redraw_tunnel(self):
            if self.flow is None or self.tunnel_r is None or self.t_busy: return
            try:
                self.busy("Preparing 3D surface, solved streamlines and section…")
                mass=self.num(self.tv,"Mass",0,1e9); thrust=self.num(self.tv,"Thrust",0,1e9)
                cl=self.num(self.tv,"ForceCL",-10,10); cd=self.num(self.tv,"ForceCD",0,10); area=self.num(self.tv,"ForceArea",.0001,1e9)
                density=1 if self.trace_density.get()=="Standard" else 2
                traces=get_traces(self.flow,density) if self.tstream.get() else []
                first=self.live.flow is not self.flow
                self.live.axes=self.axes.get()
                self.live.show_wake=self.vortices.get()
                self.stall_label.configure(text="STALL · estimated limit reached" if self.flow.stall else "Fixed wind +X   |   Γ = %.3g m²/s"%self.flow.gamma,fg="#bf3915" if self.flow.stall else TEAL)
                self.live.set_scene(self.flow,traces,self.tunnel_r,self.tmode.get(),self.tvec.get(),self.tstream.get(),self.tforce.get(),(mass,thrust,cl,cd,area),reset=first)
                self.redraw_slice()
                b=self.flow.body;panels=len(self.flow.centers)
                count=f"{b.mesh_count:,} surface triangles" if b.smooth else f"{panels:,} surface samples"
                self.tstats.set(f"U∞   {self.flow.U:.1f} m/s    •    α   {self.flow.alpha:.1f}°\nMach   {self.flow.U/343:.3f}    •    ρ   {self.flow.rho:g}\n{count}\n{panels:,} solver panels    •    {len(traces)} traces\nNormal residual   {self.flow.bc:.3g} m/s")
                self.flow_status.set("● LIVE · steady field" if self.live.running and traces else "Ⅱ PAUSED")
                self.play_label.set("Pause flow" if self.live.running else "Play flow")
                t=theorem_text(self.flow,self.tunnel_r)
                if self.tforce.get():
                    dynamic=.5*self.flow.rho*self.flow.U**2*area; drag=dynamic*cd; lift=dynamic*cl
                    wind=unit(self.flow.wind); ldir=np.array([-wind[2],0,wind[0]])
                    net=self.flow.world((drag-thrust)*wind+lift*ldir)+np.array([0,0,-mass*9.80665])
                    t+=f"\nFORCES · supplied coefficients: Lift = {lift:.3f} N; Drag = {drag:.3f} N; W = {mass*9.80665:.3f} N; T = {thrust:.3f} N; resultant = {vector_text(net)} N.\nThese coefficients are user inputs or transferred performance estimates; they are not the ideal pressure integral.\n"
                if self.flow.U/343>.3: t+="\nCAUTION: Mach > 0.3; incompressible model is not appropriate."
                self.report(self.tr,t); self.ready("Wind tunnel ready · animated advection in a solved steady field.")
            except Exception as exc: self.error(exc)

        def export_probe(self):
            if self.tunnel_r is None: return
            fn=filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV file","*.csv")],initialfile="theorem_probe.csv")
            if not fn: return
            with open(fn,"w",newline="",encoding="utf-8") as f:
                wr=csv.writer(f); wr.writerow(["quantity","value"])
                wr.writerow(["shape",self.flow.body.shape]); wr.writerow(["speed_m_s",self.flow.U])
                for key,value in self.tunnel_r.items():
                    if key in ("point","normal","surface_v","velocity","probe","curl"):value=self.flow.world(value)
                    if key=="path": continue
                    if np.ndim(value): value=" ".join(f"{i:.12g}" for i in np.asarray(value).ravel())
                    wr.writerow([key,value])
            self.ready("Probe calculations exported.")

        def build_elementary(self):
            tab,side,self.ef,self.ec,self.er,self.et=self.new_tab("  2D Potential Flows  ")
            self.section(side,"ELEMENTARY FLOW")
            self.ev,self.ew=self.add_fields(side,[
                ("Kind","Flow type","Uniform flow",["Uniform flow","Point source","Point sink","Free vortex","Doublet","Uniform + doublet (cylinder)","Superposition"]),
                ("U","U (m/s)",10,None),("Angle","Orientation (°)",0,None),("Q","Q (m²/s)",12,None),("Gamma","Γ (m²/s)",12,None),("Kappa","κ (m³/s)",10,None),
                ("X0","Origin x₀ (m)",0,None),("Y0","Origin y₀ (m)",0,None),("Density","Density (kg/m³)",1.225,None),
                ("Width","View half-width (m)",4,None),("View","View","Both",["Both","Streamlines","Potential"])])
            self.hint(side,"Superposition sums uniform, signed source/sink, vortex and doublet at the specified origin. Unused strengths are ignored.")
            self.btn(side,"Evaluate / draw flow",self.update_elementary,True)
            self.section(side,"POINT EVALUATION")
            vals,_=self.add_fields(side,[("PX","Probe x (m)",self.point2[0],None),("PY","Probe y (m)",self.point2[1],None)])
            self.ev.update(vals)
            self.btn(side,"Evaluate point",self.update_elementary)
            self.hint(side,"Click anywhere in the fluid to inspect φ, ψ, the local velocity and continuity residual. Masked region excludes singularities.")
            self.section(side,"QUICK EXPERIMENTS")
            self.btn(side,"Cylinder: U + doublet",lambda:self.set_element("Uniform + doublet (cylinder)",10,0,0,10))
            self.btn(side,"Circulating flow",lambda:self.set_element("Superposition",6,0,15,0))
            self.btn(side,"Sink",lambda:self.set_element("Point sink",0,-14,0,0))
            self.ec.mpl_connect("button_press_event",self.e_click)

        def set_element(self,kind,U,Q,G,K):
            for k,v in [("Kind",kind),("U",U),("Q",Q),("Gamma",G),("Kappa",K)]: self.ev[k].set(str(v))
            self.update_elementary()

        def update_elementary(self):
            try:
                self.busy("Evaluating analytical velocity potential and stream function…")
                v=self.ev
                self.element=Elementary(v["Kind"].get(),self.num(v,"U",0,1000),self.num(v,"Angle",-360,360),
                    self.num(v,"Q",-1e6,1e6),self.num(v,"Gamma",-1e6,1e6),self.num(v,"Kappa",-1e6,1e6),self.num(v,"X0"),self.num(v,"Y0"))
                self.ep_rho=self.num(v,"Density",.01,5); self.ep_width=self.num(v,"Width",.2,1000)
                self.point2=(self.num(v,"PX"),self.num(v,"PY"))
                if self.element.kind=="Uniform + doublet (cylinder)" and (self.element.U<=0 or self.element.kappa<=0):
                    raise ValueError("Cylinder flow requires positive U and κ.")
                self.e_axes=plot_elementary(self.ef,self.element,self.point2,v["View"].get(),self.ep_width)
                self.report(self.er,elementary_text(self.element,self.point2,self.ep_rho)); self.ec.draw_idle(); self.ready("2D potential flow ready · click a point.")
            except Exception as exc: self.error(exc)

        def e_click(self,event):
            if self.element is None or not hasattr(self,"e_axes") or event.inaxes not in self.e_axes or event.button!=1 or self.et.mode: return
            if event.xdata is None or event.ydata is None: return
            self.ev["PX"].set(f"{event.xdata:.6g}"); self.ev["PY"].set(f"{event.ydata:.6g}")
            self.update_elementary()

        def build_aero(self):
            tab,side,self.af,self.ac,self.ar,self.at=self.new_tab("  Airfoil & Aircraft  ")
            self.section(side,"AIRFOIL & FLAPS")
            self.av,self.aw=self.add_fields(side,[("Mode","Object","Airfoil section",["Airfoil section","Aircraft"]),
                ("Code","NACA profile","2412",AIRFOILS),("Alpha","Angle of attack (°)",5,None),("Flap","Flap type","None",FLAPS),
                ("Deflection","Flap deflection (°)",15,None),("Hinge","Hinge x/c",.75,None)])
            self.aw["Mode"].bind("<<ComboboxSelected>>",lambda e:self.mode_change())
            self.aw["Code"].bind("<<ComboboxSelected>>",lambda e:self.update_aero())
            self.aw["Flap"].bind("<<ComboboxSelected>>",lambda e:self.update_aero())
            self.btn(side,"Open NACA data / NASA report",lambda:webbrowser.open(NASA_DATA[self.av["Code"].get()]))
            self.btn(side,"NASA airfoil geometry",lambda:webbrowser.open(NASA_GEOMETRY))
            self.btn(side,"NASA flap types",lambda:webbrowser.open(NASA_FLAPS))
            self.btn(side,"NASA multi-element flap study",lambda:webbrowser.open(NASA_FLAP_EXPERIMENT))
            self.section(side,"FLIGHT CONDITIONS")
            vals,w=self.add_fields(side,[("Speed","Airspeed (m/s)",40,None),("Density","Density (kg/m³)",1.225,None),
                ("Chord","Section chord (m)",1,None)])
            self.av.update(vals); self.aw.update(w)
            self.section(side,"AIRCRAFT PARAMETERS")
            vals,w=self.add_fields(side,[("Span","Wingspan b (m)",10,None),("Area","Wing area S (m²)",16,None),("Length","Fuselage length (m)",8,None),
                ("Payload","Payload mass (kg)",150,None),("Thrust","Thrust (N)",1300,None),
                ])
            self.av.update(vals); self.aw.update(w)
            self.hint(side,"Aircraft: S and b are inputs, mean chord c = S/b, aspect ratio AR = b²/S. Weight uses payload only. Section forces are per meter of span.")
            self.aw["Chord"].bind("<KeyRelease>",self.chord_edit)
            self.aforce=tk.BooleanVar(value=False)
            ttk.Checkbutton(side,text="Show lift / drag / weight / thrust",variable=self.aforce,command=self.update_aero).pack(anchor="w",pady=7)
            self.btn(side,"Run angle-of-attack sweep",self.update_aero,True)
            self.btn(side,"Export sweep + current Cp (CSV)",self.export_aero)
            self.btn(side,"Import reference polar CSV",self.import_reference)
            self.btn(side,"Clear reference data",self.clear_reference)
            self.btn(side,"Send selected aircraft / wing to 3D",self.aero_to_tunnel)
            self.btn(side,"NASA lift / drag equations",lambda:webbrowser.open(NASA_LD))
            self.hint(side,"Click the flow visualization to inspect the nearest airfoil panel. Orange and blue arrows are estimated forces, not the inviscid pressure residual.")
            self.ac.mpl_connect("button_press_event",self.a_click)
            self.mode_change(False)

        def chord_edit(self,event):
            if self.av["Mode"].get()=="Aircraft":
                try:self.av["Area"].set(str(float(self.av["Chord"].get())*float(self.av["Span"].get())))
                except ValueError:pass

        def mode_change(self,event=True):
            craft=self.av["Mode"].get()=="Aircraft"
            for key in ("Span","Area","Length","Payload","Thrust"):
                self.aw[key].configure(state="normal" if craft else "disabled")
            self.aw["Chord"].configure(state="normal")
            if event: self.update_aero()

        def update_aero(self):
            try:
                self.busy("Solving section flow and computing aerodynamic polars…")
                v=self.av; aircraft=v["Mode"].get()=="Aircraft"; code=v["Code"].get(); flap=v["Flap"].get()
                a=self.num(v,"Alpha",-89,89); d=self.num(v,"Deflection",-45,60) if flap!="None" else 0.
                h=self.num(v,"Hinge",.55,.90); U=self.num(v,"Speed",.1,340); rho=self.num(v,"Density",.01,5)
                span=self.num(v,"Span",.1,1000) if aircraft else 1.
                area=self.num(v,"Area",.01,1e6) if aircraft else self.num(v,"Chord",.02,100)
                chord=area/span if aircraft else area; length=self.num(v,"Length",.1,1000) if aircraft else 1.
                mass=0; payload=self.num(v,"Payload",0,1e7) if aircraft else 0
                thrust=self.num(v,"Thrust",0,1e8) if aircraft else 0
                e=.82
                if aircraft:
                    v["Chord"].set(f"{chord:.6g}")
                    if not .5<=span**2/area<=50: raise ValueError("Aspect ratio outside educational model range 0.5–50.")
                # Avoid recomputing geometry if only AoA or speed changes.
                sig=(code,flap,d,h)
                if self.panel is None or getattr(self,"panel_sig",None)!=sig:
                    self.panel=AirfoilPanel(code,flap,d,h); self.panel_sig=sig
                self.panel.set_angle(a)
                p=aero_parameters(U,rho,chord,span,area,mass,payload,thrust,code,flap,d,h,a,aircraft,e)
                self.aero_state=(p,U,a,code,flap,d,h,aircraft,span,area,length,e)
                ref=self.reference if self.reference_key==(code,flap,d,h,aircraft) else None
                self.aax=plot_aero(self.af,self.panel,*self.aero_state,self.aforce.get(),reference=ref)
                if coefficients(a,code,flap,d,h,p["re"],p["ar"],with_stall=True)[-1]:
                    self.aax.text(.02,.94,"STALL · estimated",transform=self.aax.transAxes,va="top",color="white",bbox=dict(fc="#ae371a"),zorder=15)
                txt=aero_text(self.panel,p,a,code,flap,d,aircraft)
                if ref is not None: txt+=f"\nReference overlay: {self.reference_name} (user-imported; check matching Re, Mach and flap settings). Normalized headers alpha_deg, cl, cd."
                self.report(self.ar,txt)
                self.ac.draw_idle(); self.ready("Airfoil and aircraft lab ready · model estimates vs NASA references.")
            except Exception as exc: self.error(exc)

        def a_click(self,event):
            if self.panel is None or self.aero_state is None or event.inaxes!=getattr(self,"aax",None) or event.button!=1 or self.at.mode: return
            pt=rotate2(np.array([event.xdata,event.ydata])-[.25,0],self.aero_state[2])+[.25,0]
            i=np.argmin(np.linalg.norm(self.panel.c-pt,axis=1))
            self.aax.scatter(*(rotate2(self.panel.c[i]-[.25,0],-self.aero_state[2])+[.25,0]),marker="+",s=90,lw=2.5,c=ORANGE,zorder=12)
            p,U,a,code,flap,d,h,aircraft,*_=self.aero_state
            text=aero_text(self.panel,p,a,code,flap,d,aircraft)
            vel=self.panel.t[i]*self.panel.vt[i]*U
            text+=f"\n\nSELECTED SECTION PANEL\nx/c,z/c = {vector_text(rotate2(self.panel.c[i]-[.25,0],-a)+[.25,0])};  V = {vector_text(rotate2(vel,-a))} m/s;  Cp = {self.panel.cp[i]:+.4f};  V·n ≈ {vel@self.panel.n[i]:.3e} m/s."
            self.report(self.ar,text); self.ac.draw_idle()

        def import_reference(self):
            if self.aero_state is None: self.update_aero()
            if self.aero_state is None: return
            path=filedialog.askopenfilename(filetypes=[("CSV file","*.csv")])
            if not path: return
            try:
                with open(path,encoding="utf-8-sig",newline="") as f:
                    reader=csv.DictReader(f)
                    headers={h.strip().lower():h for h in (reader.fieldnames or [])}
                    keys=[headers[k] for k in ("alpha_deg","cl","cd")]
                    arr=np.array([[float(row[k]) for k in keys] for row in reader])
                if arr.ndim!=2 or arr.shape[1]!=3 or len(arr)<2 or not np.isfinite(arr).all() or np.any(arr[:,2]<=0):
                    raise ValueError("CSV requires at least two finite rows and positive Cd.")
                p,U,a,code,flap,d,h,aircraft,*_=self.aero_state
                self.reference=arr[np.argsort(arr[:,0])]; self.reference_key=(code,flap,d,h,aircraft)
                self.reference_name=Path(path).name
                self.update_aero()
            except (ValueError,KeyError,OSError) as e: self.error(ValueError("Reference CSV must use alpha_deg,cl,cd headers. "+str(e)))

        def clear_reference(self):
            self.reference=None; self.reference_key=None; self.reference_name=None; self.update_aero()

        def export_aero(self):
            if self.aero_state is None:return
            path=filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV file","*.csv")],initialfile="airfoil_polar.csv")
            if not path:return
            p,U,a,code,flap,d,h,aircraft,span,area,length,e=self.aero_state
            ang=np.arange(-20,30.01,.25); cl,cd,ld,lin=coefficients(ang,code,flap,d,h,p["re"],p["ar"],e)
            with open(path,"w",encoding="utf-8",newline="") as f:
                w=csv.writer(f); w.writerow(["alpha_deg","CL_model","CD_model","L_over_D","Lift_N" if aircraft else "Lift_N_per_m","Drag_N" if aircraft else "Drag_N_per_m"])
                w.writerows(zip(ang,cl,cd,ld,p["q"]*area*cl,p["q"]*area*cd))
            cp_path=Path(path).with_name(Path(path).stem+"_cp.csv")
            with open(cp_path,"w",encoding="utf-8",newline="") as f:
                w=csv.writer(f); w.writerow(["x_over_c","z_over_c","Cp_potential","V_tangent_m_s"])
                w.writerows(zip(*self.panel.c.T,self.panel.cp,self.panel.vt*U))
            self.ready(f"Exported polar and {cp_path.name}.")

        def aero_to_tunnel(self):
            if self.aero_state is None:self.update_aero()
            if self.aero_state is None:return
            p,U,a,code,flap,d,h,aircraft,span,area,length,e=self.aero_state
            vals={"Flap":flap,"Deflection":d,"Hinge":h,"Shape":"Aircraft" if aircraft else "Airfoil wing","Airfoil":code,"Size":length if aircraft else p["chord"],
                  "Chord":p["chord"],"Span":span if aircraft else p["chord"]*3,"Speed":U,"Density":self.av["Density"].get(),"AoA":a,
                  "Mass":p["weight"]/9.80665,"Thrust":p["thrust"],"ForceCL":p["cl"],"ForceCD":p["cd"],"ForceArea":area if aircraft else p["chord"]**2*3,"Half":min(p["chord"]*.15,.35)}
            for key,value in vals.items(): self.tv[key].set(str(value))
            self.nb.select(0); self.update_tunnel()

        def build_section(self):
            tab,side,self.sf,self.sc,self.sr,self.st=self.new_tab("  2D Airfoil  ")
            self.section_state=None
            self.section_play=tk.BooleanVar(value=True)
            self.root.after(90,self.section_tick)
            self.section(side,"SECTION WIND TUNNEL")
            self.sv,self.sw=self.add_fields(side,[("Airfoil","NACA","2412",AIRFOILS),("Flap","Flap","None",FLAPS),("Deflection","Flap angle (°)",15,None),("Hinge","Hinge x/c",.75,None),("AoA","Body pitch (°)",5,None),("Chord","Chord (m)",1.6,None),("Speed","Speed (m/s)",40,None),("Density","Density (kg/m³)",1.225,None)])
            self.sopts={}
            for label in ("Streamlines","Bound circulation","Pressure coloring"):
                var=self.sopts[label]=tk.BooleanVar(value=True)
                ttk.Checkbutton(side,text=label,variable=var,command=self.solve_section).pack(anchor="w")
            ttk.Checkbutton(side,text="Animate particles",variable=self.section_play).pack(anchor="w")
            self.btn(side,"Solve section",self.solve_section,True)
            self.btn(side,"NASA profile report",lambda:webbrowser.open(NASA_DATA[self.sv["Airfoil"].get()]))
            self.hint(side,"Wind stays along +X. Click the surface or fluid to inspect velocity. Flaps use a single deflected section. The inviscid flow remains attached beyond estimated stall.")
            self.sc.mpl_connect("button_press_event",self.section_click)
            self.sc.mpl_connect("draw_event",self.save_section_background)

        def save_section_background(self,event):
            if self.section_state:
                self.section_bg=self.sc.copy_from_bbox(self.section_state[0].bbox)

            for key,w in self.sw.items():
                w.bind("<<ComboboxSelected>>" if key in ("Airfoil","Flap") else "<Return>",lambda e:self.solve_section())

        def section_tick(self):
            if self.section_state and self.nb.index(self.nb.select())==3 and self.section_play.get() and self.sopts["Streamlines"].get():
                ax,panel,c,U,a=self.section_state
                q=self.particles
                dt=min(.045,.075*.18*U/c)
                def velocity(points):
                    return rotate2(panel.velocity(rotate2(points,a)+[.25,0]),-a)
                mid=q+.5*dt*velocity(q)
                q+=dt*velocity(mid)
                reset=(q[:,0]>1.55)|(q[:,0]<-1.1)|(abs(q[:,1])>.9)|panel.inside(rotate2(q,a)+[.25,0])|panel.inside(rotate2(mid,a)+[.25,0])
                q[reset,0]=-1.09;q[reset,1]=self.seed_z[reset]
                self.dots.set_offsets(q)
                if self.section_bg is not None:
                    self.sc.restore_region(self.section_bg)
                    ax.draw_artist(self.dots)
                    self.sc.blit(ax.bbox)
            self.root.after(75,self.section_tick)

        def transfer_section(self):
            for key,var in self.sv.items():var.set(self.tv[key].get())
            self.nb.select(3);self.solve_section()

        def solve_section(self):
            try:
                v=self.sv;code=v["Airfoil"].get(); flap=v["Flap"].get()
                d=self.num(v,"Deflection",-45,60);h=self.num(v,"Hinge",.55,.9)
                a=self.num(v,"AoA",-89,89);c=self.num(v,"Chord",.05,500)
                U=self.num(v,"Speed",.1,340);rho=self.num(v,"Density",.01,5)
                panel=AirfoilPanel(code,flap,d,h).set_angle(a)
                Re=rho*U*c/1.81e-5
                cl,cd,ld,_,stall=coefficients(a,code,flap,d,h,Re,with_stall=True)
                self.sf.clear();ax,cp=self.sf.subplots(2,1,gridspec_kw={"height_ratios":[2.2,1]})
                poly=rotate2(panel.poly-[.25,0],-a)
                x=np.linspace(-1.1,1.55,116);z=np.linspace(-.9,.9,82)
                X,Z=np.meshgrid(x,z);pts=rotate2(np.c_[X.ravel(),Z.ravel()],a)+[.25,0]
                inside=panel.inside(pts);vel=rotate2(panel.velocity(pts),-a);vel[inside]=np.nan
                vx,vz=vel.T.reshape(2,*X.shape)
                ax.set_facecolor(INK)
                if self.sopts["Streamlines"].get():
                    ax.streamplot(x,z,vx,vz,density=1.25,color="#48bfc6",linewidth=.9,arrowsize=.85)
                ax.fill(*poly.T,color="#d7e8ee",zorder=4)
                if self.sopts["Pressure coloring"].get():
                    from matplotlib.collections import LineCollection
                    lines=LineCollection(np.stack([poly[:-1],poly[1:]],axis=1),array=panel.cp,cmap="coolwarm",linewidths=3,zorder=5)
                    lines.set_clim(-2,1);ax.add_collection(lines);self.sf.colorbar(lines,ax=ax,label="Cp",shrink=.7)
                gamma=panel.gamma*panel.length.sum()*c*U
                if self.sopts["Bound circulation"].get() and abs(gamma)>1e-8:
                    t=np.linspace(.5,5.75,90)*np.sign(gamma)
                    loop=np.c_[.22+.59*np.cos(t),.59*np.sin(t)]
                    ax.plot(*loop.T,color="#ce8cff",ls="--")
                    ax.annotate("",xy=loop[-1],xytext=loop[-4],arrowprops=dict(arrowstyle="-|>",color="#ce8cff"))
                ax.set(aspect="equal",xlabel="X/c",ylabel="Z/c",xlim=(-1.1,1.55),ylim=(-.9,.9))
                style_axis(ax,f"NACA {code}   •   α {a:g}°   •   U∞ → +X")
                if stall:ax.text(.02,.88,"STALL · estimated",transform=ax.transAxes,color="white",bbox=dict(fc="#b53415"),zorder=8)
                k=len(panel.c)//2
                for sl,col,name in [(slice(None,k),BLUE,"Upper"),(slice(k,None),ORANGE,"Lower")]:
                    cp.plot(panel.c[sl,0],panel.cp[sl],color=col,label=name)
                cp.invert_yaxis();cp.legend();cp.set(xlabel="Body x/c",ylabel="Cp");style_axis(cp,"Surface pressure")
                ax.set_facecolor(INK)
                self.seed_z=np.tile(np.linspace(-.76,.76,21),3)
                self.particles=np.c_[-1.08+np.arange(len(self.seed_z))*.61803399%1.,self.seed_z]
                self.section_bg=None
                self.dots=ax.scatter([],[],s=6,color="#eeffff",zorder=3,animated=True)
                self.section_state=(ax,panel,c,U,a)
                self.section_info=("STALL · estimated limit reached\\n" if stall else "")+f"Inviscid Cl {panel.cl:.4f}   Γ {gamma:.4f} m²/s   Re {Re:.3g}   Normal residual {panel.bc*U:.2e} m/s\\nEstimated CL {cl:.4f}   CD {cd:.4f}   L/D {ld:.3f}"
                self.report(self.sr,self.section_info);self.sc.draw_idle()
            except Exception as exc:self.error(exc)

        def section_click(self,event):
            if not self.section_state or self.st.mode or event.button!=1:return
            ax,panel,c,U,a=self.section_state
            if event.inaxes!=ax:return
            q=rotate2([event.xdata,event.ydata],a)+[.25,0]
            nearest=panel.a+np.clip(np.sum((q-panel.a)*panel.t,axis=1),0,panel.length)[:,None]*panel.t
            dist=np.linalg.norm(nearest-q,axis=1);i=dist.argmin()
            if panel.inside(q[None])[0] or dist[i]<.015:
                q=nearest[i];vel=panel.t[i]*panel.vt[i]
            else:vel=panel.velocity(q[None])[0]
            x,z=rotate2(q-[.25,0],-a);vx,vz=rotate2(vel,-a)*U
            if getattr(self,"section_marker",None) is not None and self.section_marker.axes is ax:self.section_marker.remove()
            self.section_marker=ax.quiver(x,z,vx,vz,color="#ffab32",scale=U*6,zorder=9)
            self.sc.draw_idle();self.show_vector(np.array([x*c,0,z*c]),np.array([vx,0,vz]),f"Section Cp {1-vel@vel:.4f}")
            self.report(self.sr,self.section_info+f"\\nX {x*c:.4g} m   Z {z*c:.4g} m   Vx {vx:.4g} m/s   Vz {vz:.4g} m/s   Cp {1-vel@vel:.4f}")

        def build_guide(self):
            tab=ttk.Frame(self.nb); self.nb.add(tab,text="  Theory & NASA Sources  ")
            wrap=ttk.Frame(tab,padding=18); wrap.pack(fill="both",expand=True)
            ttk.Label(wrap,text="The mathematics behind AeroLab",font=("Segoe UI",19,"bold")).pack(anchor="w",pady=(0,10))
            body=tk.Text(wrap,wrap="word",bg="white",fg=INK,font=("Segoe UI",11),relief="flat",padx=20,pady=18)
            scroll=ttk.Scrollbar(wrap,command=body.yview); scroll.pack(side="right",fill="y"); body.configure(yscrollcommand=scroll.set); body.pack(fill="both",expand=True)
            guide="""1  |  3D WIND TUNNEL
Choose a body and press Solve / update aircraft. Drag to orbit, right drag to pan, scroll to zoom, select Pressure coefficient for Cp, or select Aircraft finish for the smooth shaded model. Click a surface or enter XYZ and snap to the nearest panel. Velocity is the exterior surface limit. To demonstrate the integral theorems without crossing the impermeable solid, AeroLab constructs a small exterior cube adjacent to the chosen point. The central square is the Stokes surface and open-flux patch.

Gauss / divergence theorem: ∮∂Ω V·n dA = ∭Ω ∇·V dV
Green's first identity, using u=v=φ: ∮∂Ω φ∂φ/∂n dA = ∭Ω (|∇φ|² + φ∇²φ) dV
Stokes: ∮∂S V·dl = ∬S (∇×V)·n dA
Steady 3D continuity: ∂(ρu)/∂x + ∂(ρv)/∂y + ∂(ρw)/∂z = 0; for constant ρ, ∇·V = 0.
Local volume flux density: V·n, integrated volume flux: ∫ V·n dA. Mass flux is ρ times the volume flux for constant density.
Potential flow: V = ∇φ and ∇²φ=0 outside singularities/solid. Cₚ = 1−(|V|/U∞)² from incompressible Bernoulli.

The sphere has the analytical solution φ = (U∞·r)(1+a³/(2r³)).
Aircraft and airfoil wings use a continuous parametric aircraft contour (rounded fuselage, tapered NACA wings, dihedral, tailplane and vertical fin), analytic component lofts for clean rendering, and a coarser closed triangular source-panel mesh of the continuous union. Cube, cylinder and ellipsoid retain square panels. The analytic panel influence and zero net source are used, and the boundary residual is displayed. Mesh refinement does not add viscous physics. The 3D streamlines are integrated from the solved steady velocity field; moving tracers follow the physical travel time scaled by the animation control. The XZ cross-section visualizes the selected slice of the same field.

2  |  2D POTENTIAL FLOWS
u=∂φ/∂x=∂ψ/∂y; v=∂φ/∂y=−∂ψ/∂x. A streamline has ψ=constant. Equipotential and stream-function contours are locally orthogonal away from singular points.
Uniform: φ=U(x cosθ+y sinθ), ψ=U(y cosθ−x sinθ).
Source / sink: φ=Q ln(r/1 m)/(2π), ψ=Q atan2(y,x)/(2π).
Free vortex: φ=Γ atan2(y,x)/(2π), ψ=−Γ ln(r/1 m)/(2π), Γ>0 counterclockwise.
Doublet: φ=κx′/r², ψ=−κy′/r² (orientation θ determines x′ and y′). Here κ includes the 1/(2π) convention.
Uniform + aligned doublet: a=√(κ/U); the circle r=a is a streamline and forms the ideal cylinder.
Strengths in Superposition can be zero or signed. Sources, sinks and vortices have singularities; the mask avoids evaluating them as regular fluid. Angular potentials may have a branch cut.

3  |  AIRFOIL & AIRCRAFT
NACA 4-digit geometry: first digit is maximum camber in percent chord; second is camber location in tenths of chord; final two are maximum thickness in percent chord. The solver uses a closed trailing-edge polynomial variant. The section flow is Hess–Smith source/vortex panel flow with the Kutta condition. Plain deflection is represented by a smooth hinge; split, slotted and Fowler flap flow uses an explicitly labelled single-element surrogate, with separate schematic for flap shape in section mode.
Performance charts are calculated teaching estimates: thin-airfoil slope 2π per radian; aircraft finite-wing slope a₀/(1+a₀/(π e AR)); AR=b²/S and c=S/b. Cd includes an assumed profile drag term and aircraft induced drag CL²/(π e AR), plus estimated flap and stall penalties. The assumed stall envelope is illustrative, not a measured polar. Payload changes W and wing loading rather than Cl at a fixed angle/speed.
Lift L=q S CL; drag D=q S CD; q=½ρU². For section mode S=c×1 m, the result is N per meter of span. Steady flight requires L=W and T=D for the displayed level-flight reference. T and W do not apply to a freestanding airfoil section.
Re=ρUc/μ, with μ=1.81×10⁻⁵ Pa·s; Mach≈U/343. The lab assumes steady, incompressible flow, so M>0.3 is warned. Neither inviscid solution models turbulent wake, viscosity, real separation, stall or compressible shocks. An aircraft's 3D mode has no lifting-line circulation wake, so its pressure residual is NOT a reliable estimate of actual lift or drag.

EXPERIMENTS
• Sphere at zero angle: click the upstream stagnation point and compare Cₚ near +1 with side Cₚ≈−1.25.
• Gauss/Green/Stokes: change quadrature order from 3 to 9 and compare the independent integrals; Green I is generally nonzero even if divergence and curl vanish.
• Superpose uniform and doublet; change κ and compare cylinder radius.
• Compare NACA 0012 and 2412 at 0° to see camber's effect; turn on a plain flap and compare polar curves as deflection increases.
• Aircraft: increase payload without changing AoA; W rises while CL does not. Change span at fixed area to observe induced drag and aspect ratio.
• Export plots with the Matplotlib toolbar and numerical results using the CSV buttons. Import a reference polar CSV with headers alpha_deg,cl,cd to overlay measured data on the three graphs. Reference files are supplied by the student; compare under matching test conditions.

NASA REFERENCES
The built-in links open the original official NASA/NACA publications. Geometry is generated from analytic four-digit equations; no experimental polar was digitized. The links are a way to compare the computed estimates with published data under matching Reynolds/Mach number, roughness and configuration.
"""
            body.insert("1.0",guide)
            refs=[("NASA TM-4741 — ordinates for NACA airfoils",NASA_GEOMETRY),("NACA Report 824 — summary of airfoil data",NASA_POLARS),
                  *[(f"NACA {k} — NASA-specific reference",v) for k,v in NASA_DATA.items()],
                  ("NASA flap types (plain, split, slotted, Fowler)",NASA_FLAPS),("NASA NACA 4412 single-slotted flap experiment",NASA_FLAP_EXPERIMENT),("NASA Glenn — lift to drag ratio",NASA_LD)]
            for i,(label,url) in enumerate(refs):
                tag=f"source{i}"; body.insert("end",label+"\n",tag); body.tag_configure(tag,foreground=BLUE,underline=True)
                body.tag_bind(tag,"<Button-1>",lambda e,u=url:webbrowser.open(u))
                body.tag_bind(tag,"<Enter>",lambda e:body.configure(cursor="hand2"))
                body.tag_bind(tag,"<Leave>",lambda e:body.configure(cursor=""))
            body.configure(state="disabled")

    Lab().root.mainloop()

def self_test():
    """Numerical regression tests; no display needed."""
    import time
    start=__import__("time").perf_counter()
    for angle in (-25.,0.,24.5):
        assert bool(coefficients(angle,"2412",with_stall=True)[-1])==(angle!=0)
    test=TunnelFlow(Body("Airfoil wing",2,"4412",10,1.6,9,"Plain",15,.75,True),40,8.5)
    assert np.allclose(test.world(test.wind),[40,0,0])
    assert np.allclose(test.local(test.world(test.centers)),test.centers)
    assert abs(test.gamma)>0 and len(test.wake())==6 and test.body.open_edges==0
    assert all(np.isfinite(line).all() for line,_,_ in test.wake())
    report=test.theorems(0,.05,3)
    assert np.isfinite(report["green_volume"]) and np.isfinite(report["stokes_line"])
    print("PASS: fixed wind, XYZ transforms, flapped closed wing, six vortex paths and positive/negative stall.")
    # Analytical 2D checks: gradient of potential + rotated gradient of stream function.
    for kind in ["Uniform flow","Point source","Point sink","Free vortex","Doublet","Superposition","Uniform + doublet (cylinder)"]:
        m=Elementary(kind,8,21,11,13,9)
        x,y=2.0,1.7; h=1e-5; f=m.evaluate(x,y)
        fxp=m.evaluate(x+h,y); fxm=m.evaluate(x-h,y); fyp=m.evaluate(x,y+h); fym=m.evaluate(x,y-h)
        assert np.allclose([(fxp[0]-fxm[0])/(2*h),(fyp[0]-fym[0])/(2*h)],[f[2],f[3]],rtol=1e-6,atol=1e-7),kind
        assert np.allclose([(fyp[1]-fym[1])/(2*h),-(fxp[1]-fxm[1])/(2*h)],[f[2],f[3]],rtol=1e-6,atol=1e-7),kind
    # Source and vortex integral on a circle.
    th=np.linspace(0,2*np.pi,1001)
    for kind in ["Point source","Point sink","Free vortex"]:
        m=Elementary(kind,Q=12,gamma=9); _,_,u,v=m.evaluate(2*np.cos(th),2*np.sin(th))
        flux=trapezoid(2*(u*np.cos(th)+v*np.sin(th)),th); circ=trapezoid(2*(-u*np.sin(th)+v*np.cos(th)),th)
        expected=12 if kind=="Point source" else -12 if kind=="Point sink" else 0
        assert abs(flux-expected)<1e-8 and abs(circ-(9 if kind=="Free vortex" else 0))<1e-8
    # 2D panel no penetration, Kutta closure and sensible lift behavior.
    p=AirfoilPanel("0012",n=45)
    assert abs(p.set_angle(0).cl)<1e-7
    assert .45<p.set_angle(5).cl<.75 and p.bc<1e-9 and abs(p.vt[0]+p.vt[-1])<1e-8
    p=AirfoilPanel("2412",n=45).set_angle(0); assert p.cl>.1
    f=AirfoilPanel("2412","Plain",15,.75,n=45).set_angle(0); assert f.cl>p.cl
    # Panel potential derivative (off-surface).
    q=np.array([[.9,.4,1.1]]); c=np.array([[0.,0.,0.]])
    v,phi=rectangular_influence(q,c,np.array([2]),.7,True)
    d=np.eye(3)*1e-5; _,fp=rectangular_influence(q+d,c,np.array([2]),.7,True); _,fm=rectangular_influence(q-d,c,np.array([2]),.7,True)
    assert np.allclose(v.ravel(),((fp-fm)/(2e-5)).ravel(),atol=1e-8)
    # Analytic triangular panel integration must equal two halves of the
    # exact rectangular source panel, on either side of the surface.
    tri=np.array([[[-.5,-.5,0],[.5,-.5,0],[.5,.5,0]],[[-.5,-.5,0],[.5,.5,0],[-.5,.5,0]]])
    ti=TriangleInfluence(tri,np.tile([0.,0.,1.],(2,1)))
    pts=np.array([[.2,.3,.8],[-2.,1.,-1.4],[.1,.2,-.01]])
    tv,tp=ti(pts,True);rv,rp=rectangular_influence(pts,np.zeros((1,3)),np.array([2]),1.,True)
    assert np.allclose(tv.sum(1),rv[:,0],atol=1e-10) and np.allclose(tp.sum(1),rp[:,0],atol=1e-10)
    # Sphere stagnation and side velocity.
    sphere=TunnelFlow(Body("Sphere"),10)
    vel,_=sphere.evaluate([[1,0,0],[0,1,0]])
    assert np.allclose(vel,[[0,0,0],[15,0,0]])
    results=[]
    for shape in SHAPES:
        b=Body(shape,resolution=9)
        f=TunnelFlow(b,U=15,alpha=4)
        idx=int(np.argmin(np.linalg.norm(f.centers-np.array([0,0,b.bounds[2]]),axis=1)))
        r=f.theorems(idx,.12,5)
        assert np.isfinite(r["velocity"]).all()
        assert abs(f.source_net)<1e-8
        if b.smooth:
            assert b.open_edges==0 and len(b.centers)>500 and b.mesh_count>5000
            assert f.bc/f.U<.03
        assert abs(r["gauss_surface"]-r["gauss_volume"])<.02
        assert abs(r["green_surface"]-r["green_volume"])/max(1,abs(r["green_volume"]))<.01
        assert abs(r["stokes_line"]-r["stokes_surface"])<.01
        results.append((shape,len(f.centers),f.bc,abs(r["gauss_surface"]-r["gauss_volume"]),
                        abs(r["green_surface"]-r["green_volume"]),abs(r["stokes_line"]-r["stokes_surface"])))
    # Live aircraft trace geometry, duration and moving particles.
    f=TunnelFlow(Body("Aircraft",8,"2412",10,1.6,11),40,5)
    traces=get_traces(f)
    assert len(traces)>=45
    assert not np.any(f.body.solid(np.vstack([p for p,t,v in traces])))
    assert all(np.all(np.diff(t)>0) for p,t,v in traces)
    assert sum(p[-1,0]>f.body.bounds[0] for p,t,v in traces)>.85*len(traces)
    h1,_,_=tracer_positions(traces,.05);h2,_,_=tracer_positions(traces,.08)
    assert np.linalg.norm(h2-h1)>1
    print(f"PASS: smooth aircraft mesh {f.body.mesh_count:,} visual triangles, {len(f.centers)} solver panels, {f.body.open_edges} open/nonmanifold edges; {len(traces)} exterior advected traces.")
    # Aircraft dimensions and mass consistency.
    p=aero_parameters(40,1.225,1,10,16,650,150,1300,"2412","None",0,.75,5,True)
    assert abs(p["chord"]-1.6)<1e-9 and abs(p["ar"]-6.25)<1e-9 and abs(p["weight"]-800*9.80665)<1e-6
    assert p["cl"]>0 and p["cd"]>0 and np.isclose(p["ld"],p["cl"]/p["cd"])
    for code in AIRFOILS:
        for flap in FLAPS:
            pp=AirfoilPanel(code,flap,25,.75,n=35).set_angle(8)
            assert np.isfinite(pp.cp).all() and pp.bc<1e-8 and np.isfinite(pp.cl)
            a=np.arange(-20,31); cl,cd,ld,lin=coefficients(a,code,flap,25,.75,1e6,6.5)
            assert np.all(np.isfinite(ld)) and np.all(cd>0)
    print("PASS: analytical 2D gradients, source/vortex integrals, panel Kutta, sphere, all 6 3D bodies, all 15 airfoil/flap cases, aircraft parameters.")
    print("Shape         Samples    max BC       Gauss error   Green-I error  Stokes error")
    for s,N,bc,g,h,st in results: print(f"{s:<13} {N:7d}  {bc:11.3e}  {g:11.3e}  {h:11.3e}  {st:11.3e}")
    print(f"Elapsed: {__import__('time').perf_counter()-start:.2f} s")

def demo(path):
    import matplotlib
    matplotlib.use("Agg")
    out=Path(path); out.mkdir(parents=True,exist_ok=True)
    f=make_figure((13,6)); flow=TunnelFlow(Body("Aircraft",8,"2412",10,1.6,13),40,5)
    idx=int(np.argmin(np.linalg.norm(flow.centers-[0,0,1.0],axis=1)))
    r=flow.theorems(idx,.2,5); plot_tunnel(f,flow,idx,r,False,True,show_streamlines=True)
    f.savefig(out/"wind_tunnel.png",dpi=145)
    (out/"theorem_results.txt").write_text(theorem_text(flow,r),encoding="utf-8")
    f=make_figure((12,6)); m=Elementary("Uniform + doublet (cylinder)",10,0,0,0,10)
    plot_elementary(f,m,(1.3,1.1),"Both",3.5); f.savefig(out/"potential_flow.png",dpi=145)
    f=make_figure((13,8)); panel=AirfoilPanel("2412","Plain",15,.75).set_angle(5)
    p=aero_parameters(40,1.225,1,10,16,650,150,1300,"2412","Plain",15,.75,5,True)
    plot_aero(f,panel,p,40,5,"2412","Plain",15,.75,True,10,16,8,.82,True)
    f.savefig(out/"aircraft_polars.png",dpi=145)
    f=make_figure((13,8)); panel=AirfoilPanel("4412","Fowler",18,.75).set_angle(6)
    p=aero_parameters(30,1.225,1,1,1,0,0,0,"4412","Fowler",18,.75,6,False)
    plot_aero(f,panel,p,30,6,"4412","Fowler",18,.75,False,1,1,1,.82,False)
    f.savefig(out/"airfoil_flaps.png",dpi=145)
    print(f"Example figures saved in {out.resolve()}")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description="AeroLab: aerodynamics educational simulator")
    parser.add_argument("--self-test",action="store_true",help="run numerical regression tests without opening the GUI")
    parser.add_argument("--demo",metavar="DIR",help="export example figures without opening the GUI")
    args=parser.parse_args()
    if args.self_test: self_test()
    elif args.demo: demo(args.demo)
    else:
        try: run_gui()
        except Exception as e:
            print("Could not launch AeroLab. Ensure Tk is installed and a graphical desktop is available.",file=sys.stderr)
            raise
