"""Export the closed, low-resolution Python source-panel surfaces used by V3."""
import sys, pathlib, gzip,json
import numpy as np
from scipy.spatial import cKDTree
from vtkmodules.util.numpy_support import vtk_to_numpy
import vtk
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from AeroLab import Body
from export_web_data import mesh_for
root=pathlib.Path(__file__).resolve().parents[1]/'docs/data'
for key,shape,size,span,chord in [('aircraft','Aircraft',8,10,1.6),('wing','Airfoil wing',8,10,1.6),('sphere','Sphere',2,2,1),('cube','Cube',2,2,1),('cylinder','Cylinder',2,2,1),('ellipsoid','Ellipsoid',2,2,1)]:
 b=Body(shape,size,'2412',span,chord,9)
 if b.smooth:
  b.mesh()
  # original closed triangular union, recombine duplicate vertices using vtk clean.
  pts=b.verts.reshape(-1,3)
  from vtkmodules.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
  p=vtk.vtkPoints();p.SetData(numpy_to_vtk(pts,deep=True));ids=np.arange(len(pts),dtype=np.int64)
  ca=vtk.vtkCellArray();ca.SetData(numpy_to_vtkIdTypeArray(np.arange(0,len(pts)+1,3,dtype=np.int64),deep=True),numpy_to_vtkIdTypeArray(ids,deep=True))
  mesh=vtk.vtkPolyData();mesh.SetPoints(p);mesh.SetPolys(ca)
  clean=vtk.vtkCleanPolyData();clean.SetInputData(mesh);clean.Update();mesh=clean.GetOutput()
 else:
  if key=='cube':
   src=vtk.vtkCubeSource();src.SetXLength(size);src.SetYLength(size);src.SetZLength(size)
  elif key=='cylinder':
   src=vtk.vtkCylinderSource();src.SetRadius(size/2);src.SetHeight(size);src.SetResolution(28)
  else:
   src=vtk.vtkSphereSource();src.SetRadius(1);src.SetThetaResolution(20);src.SetPhiResolution(14)
  src.Update()
  tr=vtk.vtkTriangleFilter();tr.SetInputConnection(src.GetOutputPort());tr.Update()
  clean=vtk.vtkCleanPolyData();clean.SetInputConnection(tr.GetOutputPort());clean.Update();mesh=clean.GetOutput()
  if key in ('sphere','ellipsoid'):
   tf=vtk.vtkTransform();tf.Scale(*b.bounds);flt=vtk.vtkTransformPolyDataFilter();flt.SetTransform(tf);flt.SetInputData(mesh);flt.Update();mesh=flt.GetOutput()
  elif key=='cube':
   sub=vtk.vtkLinearSubdivisionFilter();sub.SetInputData(mesh);sub.SetNumberOfSubdivisions(2);sub.Update();mesh=sub.GetOutput()
  elif key=='cylinder':
   sub=vtk.vtkLinearSubdivisionFilter();sub.SetInputData(mesh);sub.SetNumberOfSubdivisions(1);sub.Update();mesh=sub.GetOutput()
 # Decimate to ~430, keeping closed topology. For wings retain 600 for thin edges.
 target=600 if b.smooth else 430
 if mesh.GetNumberOfCells()>target:
  dec=vtk.vtkQuadricDecimation();dec.SetInputData(mesh);dec.VolumePreservationOn();dec.SetTargetReduction(1-target/mesh.GetNumberOfCells());dec.Update();mesh=dec.GetOutput()
 no=vtk.vtkPolyDataNormals();no.SetInputData(mesh);no.AutoOrientNormalsOn();no.ConsistencyOn();no.SplittingOff();no.ComputePointNormalsOff();no.Update();mesh=no.GetOutput()
 ps=vtk_to_numpy(mesh.GetPoints().GetData()).astype(float);tri=vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1,3)
 # Verify closed surface.
 ed=vtk.vtkFeatureEdges();ed.SetInputData(mesh);ed.BoundaryEdgesOn();ed.NonManifoldEdgesOn();ed.FeatureEdgesOff();ed.ManifoldEdgesOff();ed.Update()
 assert ed.GetOutput().GetNumberOfCells()==0,(key,ed.GetOutput().GetNumberOfCells())
 if key=='aircraft':
  visual=vtk_to_numpy(b.visual_mesh.GetPoints().GetData())
  assert len(visual)==12152,len(visual)
  groups=np.split(visual,[4862,9652,10950])
  dist=np.column_stack([cKDTree(g).query(ps)[0] for g in groups])
  # A continuous blend in the junction between components.
  w=np.exp(-(dist**2-np.min(dist**2,axis=1,keepdims=True))/.045**2);w/=w.sum(1,keepdims=True)
 else: w=np.empty((len(ps),0))
 obj={'points':np.round(ps,6).ravel().tolist(),'tri':tri.ravel().tolist(),'weights':np.round(w,5).ravel().tolist()}
 with gzip.open(root/(key+'-solver-v3.json.gz'),'wt',compresslevel=8) as f:json.dump(obj,f,separators=(',',':'))
 print(key,len(tri),len(ps),'closed')
