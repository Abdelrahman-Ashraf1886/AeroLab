"""Generate compact, solver-derived browser presets with AeroLab's Python solver."""
import sys, json, gzip, pathlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import solve
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from AeroLab import Body,TunnelFlow,trace_flow
from vtkmodules.util.numpy_support import vtk_to_numpy
import vtk

ROOT=pathlib.Path(__file__).resolve().parents[1]/'docs'/'data'
ROOT.mkdir(parents=True,exist_ok=True)
ANGLES=[-10,-5,0,5,10,15]
SPECS=[('aircraft','Aircraft',8,10,1.6),('wing','Airfoil wing',8,10,1.6),('sphere','Sphere',2,2,1),('cube','Cube',2,2,1),('cylinder','Cylinder',2,2,1),('ellipsoid','Ellipsoid',2,2,1)]
def write(path,obj):
    with gzip.open(ROOT/path,'wt',encoding='utf-8',compresslevel=8) as f:json.dump(obj,f,separators=(',',':'),allow_nan=False)
def mesh_for(b,f):
    if b.smooth:
        mesh=b.visual_mesh
    else:
        if b.shape=='Cube':
            src=vtk.vtkCubeSource();src.SetXLength(b.size);src.SetYLength(b.size);src.SetZLength(b.size)
        elif b.shape=='Cylinder':
            src=vtk.vtkCylinderSource();src.SetRadius(b.r);src.SetHeight(b.size);src.SetResolution(64)
        else:
            src=vtk.vtkSphereSource();src.SetRadius(1);src.SetThetaResolution(64);src.SetPhiResolution(48)
        src.Update()
        filter=vtk.vtkTriangleFilter();filter.SetInputConnection(src.GetOutputPort());filter.Update();mesh=filter.GetOutput()
        if b.shape in ('Sphere','Ellipsoid'):
            tr=vtk.vtkTransform();tr.Scale(*b.bounds);tf=vtk.vtkTransformPolyDataFilter();tf.SetTransform(tr);tf.SetInputData(mesh);tf.Update();mesh=tf.GetOutput()
        no=vtk.vtkPolyDataNormals();no.SetInputData(mesh);no.SplittingOff();no.ComputePointNormalsOn();no.Update();m=vtk.vtkPolyData();m.DeepCopy(no.GetOutput());mesh=m
    pts=vtk_to_numpy(mesh.GetPoints().GetData());ns=vtk_to_numpy(mesh.GetPointData().GetNormals())
    tris=vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1,3)
    return pts,ns,tris

def work(spec):
    key,shape,size,span,chord=spec;b=Body(shape,size,'2412',span,chord,11)
    f=TunnelFlow(b,1,0,1.225)
    pts,ns,tris=mesh_for(b,f)
    nearest=cKDTree(f.centers).query(pts)[1]
    write(key+'-mesh.json.gz',dict(points=np.round(pts,4).ravel().tolist(),normals=np.round(ns,3).ravel().tolist(),tri=tris.ravel().tolist(),nearest=nearest.tolist(),centers=np.round(f.centers,4).ravel().tolist(),panelNormals=np.round(f.normals,4).ravel().tolist(),bounds=b.bounds.tolist(),size=size,span=span,chord=chord,panels=len(f.centers),triangles=len(tris),shape=shape))
    # Independent angle solutions with reused geometry and unit wind x/z basis.
    fx=f
    if shape!='Sphere':
        N=len(f.centers);A=np.empty((N,N));chunk=65 if b.smooth else 100
        for k in range(0,N,chunk):
            vi,_=f.influence(f.centers[k:k+chunk]);A[k:k+chunk]=np.einsum('ijk,ik->ij',vi,f.normals[k:k+chunk])
        np.fill_diagonal(A,.5)
        sol=solve(A,np.c_[-f.normals[:,0],-f.normals[:,2],np.ones(N)],check_finite=False)
        sig=sol[:,:2]-sol[:,2,None]*(f.areas@sol[:,:2])/(f.areas@sol[:,2])
        basis=np.empty((N,3,2))
        for k in range(0,N,chunk):
            vi,_=f.influence(f.centers[k:k+chunk])
            for i in range(k,min(k+chunk,N)):vi[i-k,i]=.5*f.normals[i]
            basis[k:k+chunk]=np.einsum('ijk,jl->ikl',vi,sig)+np.array([[1,0],[0,0],[0,1]])
    for angle in ANGLES:
        a=np.deg2rad(angle);w=np.array([np.cos(a),np.sin(a)]);f.wind=np.array([w[0],0,w[1]]);f.alpha=angle
        if shape!='Sphere':
            f.sigma=sig@w; f.bc=float(np.max(abs(A@f.sigma+f.normals@f.wind)));f.surface_v=basis@w; f.source_net=float(f.areas@f.sigma)
        else:f.surface_v=f.evaluate(f.centers)[0]
        f.surface_cp=1-np.sum(f.surface_v**2,axis=1)
        traces=trace_flow(f)
        # Resample to retain shape and physical travel time, bounded bytes.
        paths=[]
        for p,t,s in traces:
            uu=np.linspace(0,t[-1],min(90,len(t)))
            pp=np.column_stack([np.interp(uu,t,p[:,i]) for i in range(3)])
            vel=np.interp(uu,t,s)
            # Preserve all accepted points for close body checks if resampling enters the shape.
            if b.solid(pp).any():pp=p;uu=t;vel=s
            paths.append(dict(p=np.round(pp,4).ravel().tolist(),t=np.round(uu,4).tolist(),s=np.round(vel,3).tolist()))
        write(key+'-'+str(angle)+'.json.gz',dict(alpha=angle,paths=paths,vel=np.round(f.surface_v,4).ravel().tolist(),cp=np.round(f.surface_cp,4).tolist(),bc=round(f.bc,7),sourceNet=round(f.source_net,7)))
        print(key,angle,len(traces),flush=True)
    return key
if __name__=='__main__':
    import os
    with ProcessPoolExecutor(max_workers=min(6,os.cpu_count() or 1)) as p:
        print(list(p.map(work,SPECS)))
