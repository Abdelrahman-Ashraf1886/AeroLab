const P=require('../docs/field-v4.js'),A=require('node:assert/strict');
let near=(a,b,t=1e-6)=>A.ok(Math.abs(a-b)<t,`${a} != ${b} (tol ${t})`),h=1e-4;
const region=(shape,center=[0,0,0],half=[1,1,1],angles=[0,0,0])=>P.region({shape,center,half,angles});
const f=P.field(['4*x+2*y','3*x-4*y','z*cos(x^2+y^2)']),r=region('box',[0,0,1.5],[1.5,1,1.5]);
let q=P.local(f,[1,.5,2],h);q.v.forEach((x,i)=>near(x,[5,1,.6306447247905373][i]));near(q.div,Math.cos(1.25));near(P.local(f,[Math.sqrt(Math.PI/2),0,1.5],h).div,0);
let i=P.integrate(f,r,16,h);near(i.surface,6.862463662923699);near(i.vol,6.862463662923699);near(i.stLine,6);near(i.stArea,6);for(let [k,v] of Object.entries({'X-':36,'X+':36,'Y-':-36,'Y+':-36,'Z-':0,'Z+':6.862463662923699}))near(i.faces[k],v);
console.log('Nonlinear field: PASS',JSON.stringify(i));
for(let shape of ['box','cylinder','sphere'])for(let angles of [[0,0,0],[17,-30,51]]){
 let r=region(shape,[.5,-.4,.3],[1.1,.8,1.3],angles),f=P.field(['2*x','2*y','2*z']),p=P.compile('x^2+y^2+z^2'),i=P.integrate(f,r,20,h,p);near(i.surface,6*r.volume,1e-7);near(i.vol,6*r.volume,1e-7);near(i.stLine,0);near(i.stArea,0);near(i.gb,i.gv,2e-5);near(i.gradErr,0);
 let u=P.integrate(P.field(['10','0','0']),r,20,h,P.compile('10*x'));near(u.surface,0);near(u.vol,0);near(u.gb,100*r.volume,1e-7);near(u.gv,100*r.volume,2e-5);
 console.log(shape,angles,'PASS: expansion and uniform flow, Green I',i.gaussError,i.greenError);
}
let rot=P.field(['-y','x','0']);for(let shape of ['box','cylinder','sphere']){let r=region(shape),q=P.integrate(rot,r,16,h);near(q.stLine,shape==='box'?8:2*Math.PI);near(q.stArea,q.stLine);near(q.surface,0)}
let pot=P.field(['2*x','-2*y','0']),p=P.compile('x^2-y^2'),i2=P.integrate(pot,region('box'),12,h,p);near(i2.surface,0);near(i2.gb,64/3);near(i2.gv,64/3,1e-6);
near(P.compile('-2^2')([0,0,0]),-4);near(P.compile('2^3^2')([0,0,0]),512);A.throws(()=>P.compile('window.alert(1)'));A.throws(()=>P.compile('constructor(1)'));A.throws(()=>P.compile('1/0')([0,0,0]));A.throws(()=>P.compile('2x'));
console.log('PASS: rotated volumes, Stokes circle and rectangle, harmonic Green identity, safe expression parser.');

let variable=P.field(['2+x^2','y','-z']),vp=P.local(variable,[.5,.5,.5],h),vi=P.integrate(variable,region('box'),12,h);near(vp.div,1);near(vp.v[0],2.25);near(P.local(variable,[0,.5,.5],h).div,0);near(vi.surface,0);near(vi.vol,0);console.log('V4.1 variable-divergence preset: PASS');
