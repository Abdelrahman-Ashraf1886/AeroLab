/* Exact exterior, steady incompressible potential-flow solutions in SI units. */
(function(root){
"use strict";
const norm=v=>Math.hypot(...v),add=(a,b)=>a.map((v,i)=>v+b[i]),mul=(v,s)=>v.map(x=>x*s);
function radius(kind,p){return kind==="sphere"?norm(p):Math.hypot(p[0],p[2])}
function model(kind,a,U){
 if(!["sphere","cylinder"].includes(kind)||!(a>0)||!(U>0)||!Number.isFinite(a+U))throw Error("Use a positive radius and freestream speed.");
 function velocity(p){
  if(p.length!==3||!p.every(Number.isFinite))throw Error("Enter finite XYZ coordinates.");
  const [x,y,z]=p,r=radius(kind,p);
  if(r<a*(1-1e-10))throw Error("Point lies inside the solid.");
  if(kind==="sphere"){const c=U*a**3/2,r5=r**5;return [U+c*(y*y+z*z-2*x*x)/r5,-3*c*x*y/r5,-3*c*x*z/r5]}
  const c=U*a*a,r4=r**4;return [U+c*(z*z-x*x)/r4,0,-2*c*x*z/r4]
 }
 function potential(p){const r=radius(kind,p);if(r<a*(1-1e-10))throw Error("Point lies inside the solid.");return U*p[0]*(1+(kind==="sphere"?a**3/(2*r**3):a*a/r**2))}
 function inspect(p,rho=1.225){const v=velocity(p),speed=norm(v),r=radius(kind,p),n=kind==="sphere"?mul(p,1/r):[p[0]/r,0,p[2]/r],surface=Math.abs(r-a)<=1e-8*a;return {p,v,speed,direction:speed>1e-10*U?mul(v,1/speed):null,cp:1-(speed/U)**2,phi:potential(p),div:0,curl:[0,0,0],mass:mul(v,rho),surface,normal:surface?n:null,flux:surface?v.reduce((s,x,i)=>s+x*n[i],0):null}}
 function trace(seed,length=5*a){
  if(radius(kind,seed)<a)return [];
  let p=seed.slice(),path=[p],h=.045*a;
  const unit=v=>mul(v,1/Math.max(norm(v),1e-14));
  for(let i=0;i<400;i++){if(p[0]>length||Math.abs(p[2])>length||Math.abs(p[1])>length)break;let next=null;
   try{let v=velocity(p);if(norm(v)<1e-8*U)break;for(let j=0;j<7;j++){let step=h/2**j,mid=add(p,mul(unit(v),step/2));if(radius(kind,mid)<a)continue;let q=add(p,mul(unit(velocity(mid)),step));if(radius(kind,q)>=a){next=q;break}}}catch{break}
   if(!next)break;p=next;path.push(p)
  }return path
 }
 return {kind,a,U,velocity,potential,inspect,trace}
}
const api={model,radius};if(typeof module!=="undefined")module.exports=api;else root.AnalyticFlow=api;
})(typeof self!=="undefined"?self:globalThis);
