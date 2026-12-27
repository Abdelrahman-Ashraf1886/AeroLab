const fs=require('node:fs'),z=require('node:zlib'),cp=require('node:child_process'),assert=require('node:assert/strict'),os=require('node:os'),path=require('node:path');
const P=require('../docs/physics-v3.js'),X=require('../docs/coordinate-export.js');
const read=n=>JSON.parse(z.gunzipSync(fs.readFileSync(path.join(__dirname,'../docs/data',n+'.json.gz'))));
const dir=fs.mkdtempSync(path.join(os.tmpdir(),'aerolab-coordinate-'));
try {
 for(const shape of ['sphere','aircraft','cube','cylinder','wing','ellipsoid']){
  const cfg={shape,size:shape==='aircraft'?8:2,span:10,chord:1.6,alpha:5,code:'2412',rho:1.225,U:40,vortex:true};
  const mesh=P.geometry(read(shape+'-mesh'),read(shape+'-solver-v3'),cfg),sol=P.solve3D(mesh,cfg),q=sol.probe(mesh.centers.slice(0,3),mesh.panelNormals.slice(0,3)),file=path.join(dir,'field.py');
  fs.writeFileSync(file,X.python(q.math,cfg.U));
  for(const p of [q.sample,[-5,0,1],[6,2,3]]) {
   const expected=P.mul(sol.field(p),cfg.U),result=JSON.parse(cp.execFileSync('python3',[file,...p.map(String)],{encoding:'utf8'}).trim().replace('(','[').replace(')',']'));
   assert(P.norm(P.sub(expected,result))<1e-8,shape+' mismatch '+expected+' '+result);
  }
  console.log(shape,'PASS: standalone coordinate function matches solver at three points');
 }
} finally {fs.rmSync(dir,{recursive:true,force:true})}
