const A=require('../docs/analytic-v44.js'),assert=require('node:assert/strict'),near=(a,b,t=1e-7)=>assert(Math.abs(a-b)<t,a+' != '+b),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
for(const kind of ['sphere','cylinder']){
 const m=A.model(kind,1,40),a=m.inspect([0,0,2]);near(a.v[0],kind==='sphere'?42.5:50);near(a.v[1],0);near(a.v[2],0);
 near(m.inspect([1,0,0]).speed,0);near(m.inspect([0,0,1]).speed,kind==='sphere'?60:80);near(m.inspect([0,0,1]).flux,0);
 assert.throws(()=>m.velocity([0,0,0]));const h=1e-5;
 for(const p of [[2,.4,1],[0,0,2],[-1.2,.6,-.8],[4,3,5]]){
  const J=[],v=m.velocity(p);
  for(let k=0;k<3;k++){const u=p.slice(),l=p.slice();u[k]+=h;l[k]-=h;near((m.potential(u)-m.potential(l))/(2*h),v[k],1e-6);J.push(m.velocity(u).map((x,i)=>(x-m.velocity(l)[i])/(2*h)))}
  near(J[0][0]+J[1][1]+J[2][2],0,1e-6);for(const [i,j] of [[0,1],[0,2],[1,2]])near(J[i][j]-J[j][i],0,1e-6);
 }
 for(let i=0;i<16;i++){let t=i*Math.PI/8,p=kind==='sphere'?[Math.cos(t)*.8,.6,Math.sin(t)*.8]:[Math.cos(t),.6,Math.sin(t)];near(m.inspect(p).flux,0,1e-7)}
 const path=m.trace([-4,.4,.7],4);assert(path.length>30);assert(path.every(p=>A.radius(kind,p)>=1));assert(path.at(-1)[0]>3);
 if(kind==='cylinder')assert.deepEqual(m.velocity([2,0,1]),m.velocity([2,7,1]));
 console.log(kind,'PASS: analytical values, potential gradient, divergence, curl, surface impermeability and exterior streamlines');
}
