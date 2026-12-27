const assert=require('node:assert/strict'),P=require('../docs/potential-v45.js'),A=require('../docs/analytic-v44.js'),F=require('../docs/field-v4.js');
const close=(x,y,t=1e-6)=>assert(Math.abs(x-y)<t,`${x} != ${y}`),base={U:10,Q:20*Math.PI,G:5,K:4,phi:'',psi:'',h:1e-4};
const custom=P.model({...base,kind:'custom',phi:'3*x^2-3*y^2-12*x+6*y',psi:'6*x*y-12*y-6*x'});
let p=custom.inspect(3,2);close(p.u,6);close(p.v,-6);close(p.div,0,1e-5);close(p.curl,0,1e-5);close(p.mismatch,0);assert(custom.roots(5).some(p=>Math.hypot(p[0]-2,p[1]-1)<1e-6));
const psi=P.model({...base,kind:'custom',psi:'2*x*y'});p=psi.inspect(3,2);close(p.u,6);close(p.v,-4);assert.equal(p.phi,null);
const rank=P.model({...base,kind:'rankine'});close(rank.roots(5)[0][0],-1);close(rank.inspect(-1,0).speed,0);assert.throws(()=>rank.inspect(0,0));for(const line of rank.dividing(20))for(let [x,y] of line.slice(1)){close(Math.abs(rank.sample(x,y).psi),10*Math.PI,1e-8)}
for(let kind of ['uniform','source','sink','vortex','doublet','cylinder','rankine','sum']){let m=P.model({...base,kind}),x=2,y=1,h=1e-5,q=m.sample(x,y),l=m.sample(x-h,y),r=m.sample(x+h,y),d=m.sample(x,y-h),u=m.sample(x,y+h);close((r.phi-l.phi)/(2*h),q.u);close((u.phi-d.phi)/(2*h),q.v);close((u.psi-d.psi)/(2*h),q.u);close(-(r.psi-l.psi)/(2*h),q.v)}
for(let kind of ['sphere','cylinder']){let m=A.model(kind,1,40);for(let i=0;i<=180;i++){let t=i*Math.PI/180;close(m.inspect([Math.cos(t),0,Math.sin(t)]).cp,1-(kind==='sphere'?2.25:4)*Math.sin(t)**2)}}
let field=F.field(['4*x+2*y','3*x-4*y','z*cos(x^2+y^2)']),region=F.region({shape:'box',center:[0,0,1.5],half:[1.5,1,1.5],angles:[0,0,0]});let q=F.integrate(field,region,24,1e-4);close(q.vol,6.8624636629,1e-6);close(q.surface,q.vol,1e-6);
console.log('V4.5 PASS: custom φ/ψ gradient, stagnation, Rankine separatrix, eight elementary models, both Cp curves, nonlinear Gauss benchmark');
