/* AeroLab V4.5 — exact elementary flows and numerical custom scalar gradients. */
(function(root){
'use strict';
const F=typeof module!=='undefined'?require('./field-v4.js'):root.FieldLab,T=2*Math.PI;
function model(c){
 const {kind}=c,U=['uniform','rankine','cylinder','sum'].includes(kind)?c.U:0,Q=kind==='sink'?-Math.abs(c.Q):['source','rankine','sum'].includes(kind)?c.Q:0,G=['vortex','sum'].includes(kind)?c.G:0,K=['doublet','cylinder','sum'].includes(kind)?c.K:0,b=Q/T,g=G/T,k=K/T;
 if(![U,Q,G,K].every(Number.isFinite))throw Error('Enter finite strengths.');
 if(kind==='rankine'&&!(U>0&&Q>0))throw Error('Rankine half-body requires positive U and source strength.');
 if(kind==='cylinder'&&!(U>0&&K>0))throw Error('Cylinder requires positive U and doublet strength.');
 const a=kind==='cylinder'?Math.sqrt(k/U):0,custom=kind==='custom',compile=s=>{if(/\bz\b/.test(s))throw Error('Use x and y only in 2D.');return F.compile(s)},phi=custom&&c.phi.trim()?compile(c.phi):null,psi=custom&&c.psi.trim()?compile(c.psi):null,h=c.h||1e-4;
 if(custom&&!phi&&!psi)throw Error('Enter φ, ψ or both.');
 const grad=(f,x,y)=>[(f([x+h,y,0])-f([x-h,y,0]))/(2*h),(f([x,y+h,0])-f([x,y-h,0]))/(2*h)];
 function sample(x,y){
  if(!Number.isFinite(x+y))throw Error('Invalid coordinate.');
  if(custom){const p=[x,y,0],pv=phi?grad(phi,x,y):null,sv=psi?grad(psi,x,y):null,v=pv||[sv[1],-sv[0]];return {phi:phi?phi(p):null,psi:psi?psi(p):null,u:v[0],v:v[1],mismatch:pv&&sv?Math.hypot(pv[0]-sv[1],pv[1]+sv[0]):null}}
  const r=x*x+y*y;if((b||g||k)&&r<1e-20)throw Error('Singular origin.');if(a&&r<a*a*(1-1e-10))throw Error('Inside solid cylinder.');
  const t=Math.atan2(y,x),l=r?Math.log(r)/2:0,d=r||1;
  return {phi:U*x+b*l+g*t+k*x/d,psi:U*y+b*t-g*l-k*y/d,u:U+b*x/d-g*y/d+k*(y*y-x*x)/(d*d),v:b*y/d+g*x/d-2*k*x*y/(d*d),mismatch:null}
 }
 function inspect(x,y){let s=sample(x,y),speed=Math.hypot(s.u,s.v),D=custom?(()=>{let l=sample(x-h,y),r=sample(x+h,y),d=sample(x,y-h),u=sample(x,y+h);return [(r.u-l.u+u.v-d.v)/(2*h),(r.v-l.v-u.u+d.u)/(2*h)]})():[0,0];return {...s,speed,div:D[0],curl:D[1]}}
 function roots(L){
  if(kind==='rankine')return Math.abs(b/U)<=L?[[-b/U,0]]:[];
  if(kind==='cylinder')return a<=L?[[-a,0],[a,0]]:[];
  if(!custom&&kind!=='sum')return [];
  let out=[],tol=1e-7,step=L*1e-4;
  for(let i=0;i<=12;i++)for(let j=0;j<=12;j++){let x=L*(i/6-1),y=L*(j/6-1);try{for(let n=0;n<30;n++){let s=sample(x,y),l=sample(x-step,y),r=sample(x+step,y),d=sample(x,y-step),u=sample(x,y+step),A=(r.u-l.u)/(2*step),B=(u.u-d.u)/(2*step),C=(r.v-l.v)/(2*step),D=(u.v-d.v)/(2*step),det=A*D-B*C;if(Math.abs(det)<1e-10)break;let dx=(D*s.u-B*s.v)/det,dy=(-C*s.u+A*s.v)/det;if(Math.hypot(s.u,s.v)<tol&&Math.hypot(dx,dy)<L*1e-5){if(Math.abs(x)<=L&&Math.abs(y)<=L&&!out.some(p=>Math.hypot(p[0]-x,p[1]-y)<L*1e-4))out.push([x,y]);break}x-=dx;y-=dy;if(Math.max(Math.abs(x),Math.abs(y))>L*2)break}}catch{}}
  return out
 }
 function dividing(L){if(kind!=='rankine')return [];let lines=[];for(let sign of [-1,1]){let p=[[-b/U,0]];for(let i=1;i<500;i++){let t=Math.PI*i/500,y=b*t/U,x=-y/Math.tan(t);p.push([x,sign*y]);if(x>L*1.2||y>L*1.2)break}lines.push(p)}return lines}
 return {sample,inspect,roots,dividing,a,b,g,k,U,custom,kind,phiBranch:g!==0,psiBranch:b!==0};
}
const api={model};if(typeof module!=='undefined')module.exports=api;else root.PotentialLab=api;
})(typeof self!=='undefined'?self:globalThis);
