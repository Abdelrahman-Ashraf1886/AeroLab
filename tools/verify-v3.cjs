const P=require('../docs/physics-v3.js'),fs=require('fs'),z=require('zlib'),assert=require('node:assert/strict');
const read=n=>JSON.parse(z.gunzipSync(fs.readFileSync(__dirname+'/../docs/data/'+n+'.json.gz')));
const cfg={shape:'aircraft',size:8,span:10,chord:1.6,alpha:5,code:'2412',rho:1.225,U:40,vortex:true};
for(const shape of ['aircraft','wing','sphere','cube','cylinder','ellipsoid']){
 const c={...cfg,shape,size:shape==='aircraft'?8:2},base=read(shape+'-mesh'),solver=read(shape+'-solver-v3'),m=P.geometry(base,solver,c),s=P.solve3D(m,c);
 assert(s.flow.vel.every(Number.isFinite));assert(s.flow.paths.length>10);assert(Math.abs(s.flow.sourceNet)<1e-6);assert(s.flow.bc<.03);
 let p=m.centers.slice(0,3),n=m.panelNormals.slice(0,3),q=s.probe(p,n);assert(q.velocity.every(Number.isFinite)&&q.curl.every(Number.isFinite)&&Number.isFinite(q.div)); 
 assert(q.math&&q.J.length===3&&q.h>0);
 if(shape==='sphere'){const a=c.size/2,point=[0,2*a,0],d=s.describe(point);assert.equal(d.kind,'sphere');assert(Math.abs(s.field(point)[0]-(1+d.factor))<1e-12);assert(Math.abs(d.factor-1/16)<1e-12)}else{
  const d=s.describe(q.sample),sum=P.add(P.add([1,0,0],d.sources),d.wake);assert(P.norm(P.sub(sum,q.velocity))<1e-9);assert(d.rows.length===m.panels);assert(d.rows.every(row=>row.length===19));assert(d.segments.every(row=>row.length===12));
 }
 assert.deepEqual(m.points.slice(0,3),P.pitch(m.bodyPoints.slice(0,3),cfg.alpha));
 console.log(shape,'panels',m.panels,'paths',s.flow.paths.length,'wake paths',s.flow.wake.length,'boundary residual / U',s.flow.bc.toPrecision(3));
}
const base=read('wing-mesh'),solver=read('wing-solver-v3'),g=P.geometry(base,solver,{...cfg,shape:'wing'}),f=P.geometry(base,solver,{...cfg,shape:'wing',code:'4412',alpha:12});
assert.notDeepEqual(g.bodyPoints,f.bodyPoints);assert(P.coefficients(30,'2412',2e6,6).stall);assert(!P.coefficients(5,'2412',2e6,6).stall);assert(P.coefficients(-40,'0012',2e6,null).stall);
let s0=P.solve2D({...cfg,code:'0012',alpha:0}),s5=P.solve2D({...cfg,code:'0012',alpha:5}),sF=P.solve2D({...cfg,code:'4412',alpha:7.5});
assert(Math.abs(s0.cl)<1e-8);assert(s5.cl>.5&&s5.cl<.8);assert(sF.cl>s5.cl);assert(sF.bc<1e-8);assert(sF.cp.every(Number.isFinite));assert(sF.paths.length>20);
console.log('2D CL:',s0.cl,s5.cl,sF.cl,'PASS: body pitch, all shapes, vector probes, 2D circulation and stall envelope');
