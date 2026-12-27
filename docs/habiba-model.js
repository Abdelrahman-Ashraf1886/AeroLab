/* Browser translation of habiba.py's analytical and illustrative wake model. */
(function(root,factory){if(typeof module==='object')module.exports=factory();else root.HabibaFlow=factory()})(globalThis,()=>{
const PI=Math.PI, C=.25, MU=[-.02,.022], R=Math.hypot(C-MU[0],MU[1]), B=Math.asin(MU[1]/R), P=-.125*C, RC=.30;
const add=(a,b)=>[a[0]+b[0],a[1]+b[1]], sub=(a,b)=>[a[0]-b[0],a[1]-b[1]], mul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]], scale=(a,k)=>[a[0]*k,a[1]*k], abs=a=>Math.hypot(...a), arg=a=>Math.atan2(a[1],a[0]), exp=a=>[Math.cos(a),Math.sin(a)], div=(a,b)=>{const d=b[0]**2+b[1]**2;return [(a[0]*b[0]+a[1]*b[1])/d,(a[1]*b[0]-a[0]*b[1])/d]}, sqrt=a=>scale(exp(arg(a)/2),Math.sqrt(abs(a))), clip=(x,l,h)=>Math.min(h,Math.max(l,x)), J=z=>add(z,div([C*C,0],z));
const body=Array.from({length:320},(_,i)=>sub(J(add(MU,scale(exp(2*PI*i/319),R))),[P,0]));
const chord=Math.max(...body.map(z=>z[0]))-Math.min(...body.map(z=>z[0]));
function atmosphere(h){h=clip(h,0,12000);const T=288.15-.0065*Math.min(h,11000), p=101325*(T/288.15)**(9.80665/(287.05*.0065))*Math.exp(-9.80665*Math.max(0,h-11000)/(287.05*T)),rho=p/(287.05*T),mu=1.716e-5*(T/273.15)**1.5*(273.15+110.4)/(T+110.4);return {T,p,rho,mu,nu:mu/rho}}
function context(shape,aoa,U,t,h=0){
const air=shape==='Airfoil',a=aoa*PI/180, rt=exp(a),rw=exp(-a), blend=1/(1+Math.exp(-.75*(Math.abs(aoa)-13.5))),G=air?4*PI*U*R*Math.sin(a+B)*(1-.65*blend):0,strength=clip((Math.abs(aoa)-9.5)/10,0,1),sgn=Math.sign(aoa),le=scale(rw,-2*C-P),te=scale(rw,2*C-P),vort=[];
if(!air||Math.abs(aoa)>=9.5)for(let k=0;k<3;k++)for(let l=0;l<2;l++){const p=((t*(air?.66:.65)+(k+l*.5)*.8)%2.4)/2.4,w=.03*Math.sin(1.9*t+k*2.1),s=Math.sin(PI*p);
if(air)vort.push(l?{x:te[0]+.06+p*1.65,y:te[1]-sgn*(.04+.08*s-w),r:.07+.20*p,g:sgn*strength*1.05*U*s**.65}:{x:le[0]+.14+p*2.15,y:le[1]+sgn*(.10+.16*s+w),r:.075+.24*p,g:sgn*strength*(-1.60*U)*s**.65});
else vort.push({x:.85*RC+p*2.15,y:(l?-1:1)*(.72*RC+.06*Math.sin(2*PI*p)),r:.08+.22*p,g:(l?1:-1)*1.45*U*s**.6})}
const atm=atmosphere(h),q=.5*atm.rho*U*U;
return {air,shape,aoa,U,t,h,a,rt,rw,G,strength,sgn,le,te,vort,atm,q,chord:air?chord:2*RC,Re:U*(air?chord:2*RC)/atm.nu,CL:air?atm.rho*U*G/(q*chord):null,lift:air?atm.rho*U*G:null,state:air?(Math.abs(aoa)>=13.5?'STALL':Math.abs(aoa)>=9.5?'Separating':'Attached flow'):'Vortex shedding',outline:air?body.map(z=>mul(z,rw)):Array.from({length:160},(_,i)=>scale(exp(i*2*PI/159),RC)),stag:air?mul(sub(J(add(MU,scale(exp(PI+a+Math.asin(clip(Math.sin(a+B)*(1-.65*blend),-1,1))),R))),[P,0]),rw):[-RC,0]}}
function sample(x,y,m,scalars=true){
const {U,air,rt,rw,G,le,sgn,strength,vort}=m;
let u,v,phi=NaN,psi=NaN,omega=0,inside,wall,wake=0,branch=false;
if(air){const z=add(mul([x,y],rt),[P,0]),d=sqrt(sub(mul(z,z),[4*C*C,0])),z1=scale(add(z,d),.5),z2=scale(sub(z,d),.5);let zz=abs(sub(z1,MU))>=abs(sub(z2,MU))?z1:z2;const fp=sub([1,0],div([C*C,0],mul(zz,zz)));zz=sub(zz,div(sub(J(zz),z),abs(fp)<1e-4?[1e-4,0]:fp));
let dz=sub(zz,MU),r=abs(dz);inside=r<R*1.005;if(inside)dz=scale(exp(arg(dz)),R);zz=add(MU,dz);
const Wp=add(scale(sub(rw,div(scale(rt,R*R),mul(dz,dz))),U),div([0,G/(2*PI)],dz));let Jp=sub([1,0],div([C*C,0],mul(zz,zz)));if(abs(Jp)<.05)Jp=scale(exp(arg(Jp)),.05);const vv=div(Wp,Jp);[u,v]=mul([vv[0],-vv[1]],rw);
wall=Math.tanh(Math.max(0,(r-R)/(.16*R))**1.5);
if(scalars){const W=add(scale(add(mul(dz,rw),div(scale(rt,R*R),dz)),U),mul([0,G/(2*PI)],[Math.log(abs(dz)/R),arg(dz)]));[phi,psi]=W;branch=Math.abs(arg(dz))>PI-.14&&Math.abs(G)>1e-3}
if(Math.abs(m.aoa)>=9.5){const dx=x-le[0]-.08,dxp=Math.max(0,dx);wake=clip(dx/.25,0,1)*Math.exp(-Math.max(0,dx-1.2)/1.4-((y-le[1]-sgn*(.12+.08*dxp))/(.14+.16*dxp))**2);u*=1-.58*strength*wake*wall;v*=1-.45*strength*wake*wall}
}else{const r=Math.hypot(x,y),th=Math.atan2(y,x),ct=Math.cos(th),st=Math.sin(th);inside=r<RC*1.005;const rs=inside?RC:r,rr=RC*RC/(rs*rs),vr=U*(1-rr)*ct,vt=-U*(1+rr)*st;u=vr*ct-vt*st;v=vr*st+vt*ct;wall=Math.tanh(Math.max(0,(rs-RC)/(.18*RC))**1.5);phi=U*(rs+RC*RC/rs)*ct;psi=U*(rs-RC*RC/rs)*st;const dx=x-.1*RC;wake=clip(dx/(.5*RC),0,1)*Math.exp(-Math.max(0,dx-1.2)/1.8-(y/(RC*(1+.35*Math.max(0,dx))))**2);u*=1-.55*wake*wall;v*=1-.35*wake*wall}
for(const o of vort){const dx=x-o.x,dy=y-o.y,r2=dx*dx+dy*dy,e=Math.exp(-r2/(o.r*o.r)),f=o.g/(2*PI*Math.max(r2,1e-5))*(1-e);u-=wall*f*dy;v+=wall*f*dx;omega+=wall*o.g/(PI*o.r*o.r)*e}
return {u:inside?0:clip(u,-2.5*U,2.5*U),v:inside?0:clip(v,-2.5*U,2.5*U),inside,phi:inside||branch?NaN:phi,psi:inside?NaN:psi,omega:inside?NaN:omega,rotMask:Math.abs(omega)>.35*U||wake>.25}
}
return {context,sample,atmosphere,chord};
});
