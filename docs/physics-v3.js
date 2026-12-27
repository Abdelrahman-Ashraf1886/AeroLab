/* AeroLab V3 — educational potential-flow and lifting-line kernels, SI. */
(function(root){
"use strict";
const PI=Math.PI, D=PI/180, EPS=1e-12;
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x)), dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),
 add=(a,b)=>a.map((x,i)=>x+b[i]),sub=(a,b)=>a.map((x,i)=>x-b[i]),mul=(a,k)=>a.map(x=>x*k),norm=a=>Math.hypot(...a),unit=a=>mul(a,1/Math.max(norm(a),EPS)),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function pitch(p,a){const c=Math.cos(a*D),s=Math.sin(a*D);return [c*p[0]+s*p[2],p[1],-s*p[0]+c*p[2]]}
function camber(code,x){const m=+code[0]/100,p=+code[1]/10;x=clamp(x,0,1);return !m||!p?0:x<p?m/p**2*(2*p*x-x*x):m/(1-p)**2*((1-2*p)+2*p*x-x*x)}
function flapPoint(x,z,code,flap,delta,hinge=.75){
 if(flap==="None"||!delta)return [x,z];const w=clamp((x-hinge+.035)/.07,0,1),a=-delta*D*w,dx=x-hinge,y=z-camber(code,hinge);return [hinge+dx*Math.cos(a)-y*Math.sin(a),camber(code,hinge)+dx*Math.sin(a)+y*Math.cos(a)]
}
function foil(code,flap,delta,hinge=.75,n=55){
 const m=+code[0]/100,p=+code[1]/10,t=+code.slice(2)/100,up=[],lo=[];
 for(let i=0;i<n;i++){let x=(1-Math.cos(PI*i/(n-1)))/2,y=camber(code,x),dy=!m||!p?0:x<p?2*m/p**2*(p-x):2*m/(1-p)**2*(p-x),th=Math.atan(dy);
 const h=5*t*(.2969*Math.sqrt(x)-.126*x-.3516*x*x+.2843*x**3-.1036*x**4);
 up.push(flapPoint(x-h*Math.sin(th),y+h*Math.cos(th),code,flap,delta,hinge));lo.push(flapPoint(x+h*Math.sin(th),y-h*Math.cos(th),code,flap,delta,hinge))}
 const poly=[...up.slice().reverse(),...lo.slice(1)];poly[poly.length-1]=poly[0].slice();return {up,lo,poly}
}
const zeroCache={};
function alphaZero(code){if(code in zeroCache)return zeroCache[code];let m=+code[0]/100,p=+code[1]/10;if(!m||!p)return zeroCache[code]=0;let s=0;for(let i=0;i<=1000;i++){let th=i*PI/1000,x=(1-Math.cos(th))/2,d=x<p?2*m/p**2*(p-x):2*m/(1-p)**2*(p-x);s+=d*(1-Math.cos(th))*(i===0||i===1000?.5:1)}return zeroCache[code]=s/1000}
function coefficients(alpha,code,flap,delta,Re,ar=null,hinge=.75){
 const e=.82,d=(flap==="None"?0:delta)*D,h=Math.acos(clamp(1-2*hinge,-1,1)),f=({None:0,Plain:1,Split:.8,Slotted:1.12,Fowler:1.27}[flap]??0),eta=(1-(h-Math.sin(h))/PI)*.72*f,a0=alphaZero(code)-eta*d,slope=ar?2*PI/(1+2/(e*ar)):2*PI;
 const linear=slope*(alpha*D-a0);let cmax=1.30+.065*+code[0]+1.5*f*Math.sin(Math.abs(d)),cmin=-(1.15+.025*+code[0]);
 if(ar){const z=1-.30/(Math.max(ar,1)+1);cmax*=z;cmin*=z}
 const p=Math.max(linear-cmax,0),n=Math.max(cmin-linear,0),cl=linear>cmax?cmax*Math.exp(-.35*p*p):linear<cmin?cmin*Math.exp(-.35*n*n):linear;
 const cd=.0085+.0025*(+code.slice(2)/12-.8)**2+.003*(2e6/Math.max(Re,5e4))**.25+(ar?.014:0)+({None:0,Plain:.065,Split:.13,Slotted:.052,Fowler:.065}[flap]??0)*Math.sin(Math.abs(d))**1.5+.018*cl*cl+.38*(1-Math.exp(-.7*(p+n)))+(ar?cl*cl/(PI*e*ar):0);
 return {cl,cd,ld:cl/cd,linear,stall:linear>=cmax||linear<=cmin,stallHigh:(a0+cmax/slope)/D,stallLow:(a0+cmin/slope)/D}
}
// Pivoted Gaussian elimination of a dense collocation matrix.
function solve(A,b,n){
 const a=new Float64Array(A),r=new Float64Array(b);
 for(let k=0;k<n;k++){let ix=k,mag=Math.abs(a[k*n+k]);for(let i=k+1;i<n;i++){let q=Math.abs(a[i*n+k]);if(q>mag){mag=q;ix=i}}if(mag<1e-11)throw Error("Singular panel matrix; change geometry or flap deflection.");
 if(ix!==k){for(let j=k;j<n;j++){let t=a[k*n+j];a[k*n+j]=a[ix*n+j];a[ix*n+j]=t}let t=r[k];r[k]=r[ix];r[ix]=t}
 for(let i=k+1;i<n;i++){let f=a[i*n+k]/a[k*n+k];if(Math.abs(f)<1e-16)continue;for(let j=k+1;j<n;j++)a[i*n+j]-=f*a[k*n+j];r[i]-=f*r[k]}
 }
 const x=new Float64Array(n);for(let i=n-1;i>=0;i--){let q=r[i];for(let j=i+1;j<n;j++)q-=a[i*n+j]*x[j];x[i]=q/a[i*n+i]}return x
}
// Deform the base Python CAD loft and its closed union mesh consistently.
function wingPoint(p,cfg,wingOnly){
 const [x,y,z]=p,eta=clamp(Math.abs(y)/5,0,1),c0=2*(1-.4*eta),x0=wingOnly?-1.06:-1.96,z0=wingOnly?0:-.208;
 const xn=(x-x0-.115*Math.abs(y))/c0,zn=(z-z0-.07*Math.abs(y))/c0,yn=y*cfg.span/10,c=1.25*cfg.chord*(1-.4*eta),
 le=wingOnly?-.53*1.25*cfg.chord:-.12*cfg.size-.625*cfg.chord,base=wingOnly?0:-.026*cfg.size;
 const [u,w]=flapPoint(xn,zn+camber(cfg.code,xn)-camber("2412",xn),cfg.code,cfg.flap,cfg.delta,cfg.hinge);
 return [le+.115*Math.abs(yn)+c*u,yn,base+.07*Math.abs(yn)+c*w]
}
function components(p,cfg){
 const [x,y,z]=p,L=cfg.size/8,B=cfg.span/10,C=cfg.chord/1.6;
 const fus=[x*L,y*L,z*L],wing=wingPoint(p,cfg,false);
 const yt=y*B,tailChord=Math.min(.44*cfg.chord,.19*cfg.size)/.704,
 tail=[.295*cfg.size+.22*Math.abs(yt)+(x-2.36-.22*Math.abs(y))*tailChord,yt,.035*cfg.size+.045*Math.abs(yt)+(z-.28-.045*Math.abs(y))*tailChord];
 const zz=z*L,fin=[.235*cfg.size+(x-1.88)*L,y*L,zz];
 return [fus,wing,tail,fin]
}
function deform(p,cfg,w,component){
 let q;if(cfg.shape==="aircraft"){const g=components(p,cfg);if(component!==undefined)q=g[component];else q=[0,1,2].map(k=>g.reduce((s,a,i)=>s+w[i]*a[k],0))}
 else if(cfg.shape==="wing")q=wingPoint(p,cfg,true);else q=mul(p,cfg.size/2);
 return q
}
function geometry(base,solver,cfg){
 const P=[],body=[],n=base.points.length/3,tri=base.tri;
 for(let i=0;i<n;i++){let p=base.points.slice(i*3,i*3+3),component=cfg.shape==="aircraft"?(i<4862?0:i<9652?1:i<10950?2:3):undefined;
 let q=deform(p,cfg,null,component);body.push(...q);P.push(...pitch(q,cfg.alpha))}
 let solverP=[];for(let i=0;i<solver.points.length/3;i++){let p=solver.points.slice(i*3,i*3+3),w=cfg.shape==="aircraft"?solver.weights.slice(i*4,i*4+4):null;
 if(w){let sum=w.reduce((a,b)=>a+b,0);w=w.map(x=>x/sum)}solverP.push(...pitch(deform(p,cfg,w),cfg.alpha))}
 const normals=new Float64Array(P.length);for(let i=0;i<tri.length;i+=3){const ix=tri.slice(i,i+3),a=ix.map(k=>P.slice(k*3,k*3+3)),nn=cross(sub(a[1],a[0]),sub(a[2],a[0]));for(let k of ix)for(let j=0;j<3;j++)normals[k*3+j]+=nn[j]}
 for(let i=0;i<n;i++){let nn=unit(Array.from(normals.slice(i*3,i*3+3)));normals.set(nn,i*3)}
 const bounds=[0,0,0];for(let i=0;i<P.length;i++)bounds[i%3]=Math.max(bounds[i%3],Math.abs(P[i]));
 return {points:P,bodyPoints:body,normals:Array.from(normals),tri,solverP,solverTri:solver.tri,bounds,size:cfg.size,span:cfg.span,chord:cfg.chord,triangles:tri.length/3,shape:cfg.shape}
}
function makePanel(a,b,c){
 const pts=[a,b,c],det=cross(sub(b,a),sub(c,a)),area=.5*norm(det),n=unit(det),cen=mul(add(add(a,b),c),1/3),len=[],edge=[];
 for(let k=0;k<3;k++){let e=sub(pts[(k+1)%3],pts[k]),l=norm(e);len.push(l);edge.push(cross(mul(e,1/Math.max(l,EPS)),n))}
 return {a,b,c,n,cen,area,len,edge,r2:36*Math.max(...len)**2,
 min:[0,1,2].map(j=>Math.min(a[j],b[j],c[j])),max:[0,1,2].map(j=>Math.max(a[j],b[j],c[j]))}
}
// Exact constant-source triangular influence, far-field monopole acceleration.
function influence(p,t,o,forceExact=false){
 const x=p[0]-t.cen[0],y=p[1]-t.cen[1],z=p[2]-t.cen[2],r2=x*x+y*y+z*z;
 if(!forceExact&&r2>t.r2){let q=t.area/(4*PI*Math.max(r2**1.5,EPS));o[0]=q*x;o[1]=q*y;o[2]=q*z;return}
 const ax=t.a[0]-p[0],ay=t.a[1]-p[1],az=t.a[2]-p[2],
 bx=t.b[0]-p[0],by=t.b[1]-p[1],bz=t.b[2]-p[2],cx=t.c[0]-p[0],cy=t.c[1]-p[1],cz=t.c[2]-p[2],
 A=Math.sqrt(ax*ax+ay*ay+az*az),B=Math.sqrt(bx*bx+by*by+bz*bz),C=Math.sqrt(cx*cx+cy*cy+cz*cz);
 const det=ax*(by*cz-bz*cy)+ay*(bz*cx-bx*cz)+az*(bx*cy-by*cx);
 const den=A*B*C+(ax*bx+ay*by+az*bz)*C+(bx*cx+by*cy+bz*cz)*A+(cx*ax+cy*ay+cz*az)*B;
 const d=-ax*t.n[0]-ay*t.n[1]-az*t.n[2],om=Math.abs(d)<1e-12*Math.max(1,...t.len)?0:-2*Math.atan2(det,den);
 const L0=Math.log1p(2*t.len[0]/Math.max(A+B-t.len[0],1e-14*Math.max(t.len[0],1e-5))),L1=Math.log1p(2*t.len[1]/Math.max(B+C-t.len[1],1e-14*Math.max(t.len[1],1e-5))),L2=Math.log1p(2*t.len[2]/Math.max(C+A-t.len[2],1e-14*Math.max(t.len[2],1e-5)));
 for(let k=0;k<3;k++)o[k]=(L0*t.edge[0][k]+L1*t.edge[1][k]+L2*t.edge[2][k]+om*t.n[k])/(4*PI)
}
function vortexSegment(p,a,b,gamma,core){
 let r1=sub(p,a),r2=sub(p,b),r0=sub(b,a),c=cross(r1,r2),l2=dot(r0,r0),den=dot(c,c)+core*core*l2;
 const fac=gamma/(4*PI)*dot(r0,sub(unit(r1),unit(r2)))/Math.max(den,EPS);
 return mul(c,fac)
}
function vortexModel(cfg,co,extent){
 if(!["aircraft","wing"].includes(cfg.shape)||!cfg.vortex)return {segments:[],tips:[],core:0,gamma:0};
 const semi=cfg.span/2,root=1.25*cfg.chord,tip=.6*root,le=cfg.shape==="wing"?-.53*root:-.12*cfg.size-.5*root,zbase=cfg.shape==="wing"?0:-.026*cfg.size;
 const pt=(y,c)=>pitch([le+.115*Math.abs(y)+.25*c,y,zbase+.07*Math.abs(y)+camber(cfg.code,.25)*c],cfg.alpha);
 const A=pt(-semi,tip),B=pt(0,root),C=pt(semi,tip),end=a=>add(a,[extent*5,0,0]),g=.5*cfg.chord*co.cl,core=Math.max(.035*cfg.chord,.008*cfg.span);
 return {segments:[[end(A),A],[A,B],[B,C],[C,end(C)]],tips:[A,C],gamma:g,core}
}
function segmentHits(p,q,panels){
 const d=sub(q,p);
 for(const t of panels){if(t.min.some((v,j)=>Math.max(p[j],q[j])<v||Math.min(p[j],q[j])>t.max[j]))continue;
 let e1=sub(t.b,t.a),e2=sub(t.c,t.a),h=cross(d,e2),a=dot(e1,h);if(Math.abs(a)<1e-12)continue;let f=1/a,s=sub(p,t.a),u=f*dot(s,h);if(u<0||u>1)continue;let k=cross(s,e1),v=f*dot(d,k);if(v<0||u+v>1)continue;let w=f*dot(e2,k);if(w>1e-6&&w<=1)return true}
 return false
}
function solve3D(mesh,cfg,progress=()=>{}){
 let P=mesh.solverP,T=mesh.solverTri,panels=[];for(let i=0;i<T.length;i+=3){let a=T.slice(i,i+3).map(k=>P.slice(k*3,k*3+3));let p=makePanel(...a);if(p.area>1e-11)panels.push(p)}
 const N=panels.length,E=Math.max(...mesh.bounds),ar=cfg.span/cfg.chord,co=coefficients(cfg.alpha,cfg.code,cfg.flap,cfg.delta,cfg.rho*cfg.U*cfg.chord/1.81e-5,ar,cfg.hinge),vortex=vortexModel(cfg,co,E),gamma=vortex.gamma;
 const wind=p=>{let v=[1,0,0];for(const [a,b] of vortex.segments)v=add(v,vortexSegment(p,a,b,gamma,vortex.core));return v};
 const analytic=cfg.shape==="sphere";
 let sigma,bc=0,sourceNet=0;const tmp=[0,0,0];
 if(!analytic){const n=N+1,A=new Float64Array(n*n),rhs=new Float64Array(n);
 progress("Solving source panels…");
 for(let i=0;i<N;i++){let p=panels[i];rhs[i]=-dot(wind(p.cen),p.n);for(let j=0;j<N;j++){if(i===j)A[i*n+j]=.5;else{influence(p.cen,panels[j],tmp);A[i*n+j]=dot(tmp,p.n)}}A[i*n+N]=1;A[N*n+i]=panels[i].area}
 sigma=solve(A,rhs,n);for(let i=0;i<N;i++){let res=-rhs[i];for(let j=0;j<N;j++)res+=A[i*n+j]*sigma[j];bc=Math.max(bc,Math.abs(res));sourceNet+=panels[i].area*sigma[i]}}
 function field(p,own=-1){if(analytic){let r=Math.max(norm(p),cfg.size/2+.000001),a=cfg.size/2,q=a**3/(2*r**3);return [1+q*(1-3*p[0]*p[0]/r**2),-q*3*p[0]*p[1]/r**2,-q*3*p[0]*p[2]/r**2]}
 let v=wind(p);for(let j=0;j<N;j++){if(j===own){for(let k=0;k<3;k++)v[k]+=.5*sigma[j]*panels[j].n[k]}else{influence(p,panels[j],tmp);for(let k=0;k<3;k++)v[k]+=sigma[j]*tmp[k]}}return v}
 const centers=[],panelNormals=[],vel=[],cp=[];
 for(let i=0;i<N;i++){
 let p=panels[i].cen,n=panels[i].n;if(analytic){n=unit(p);p=mul(n,cfg.size/2)}let v=field(p,i);centers.push(...p);panelNormals.push(...n);vel.push(...v);cp.push(1-dot(v,v));}
 const nearest=[];for(let i=0;i<mesh.points.length;i+=3){let p=mesh.points.slice(i,i+3),d=Infinity,ix=0;for(let j=0;j<N;j++){let x=p[0]-centers[j*3],y=p[1]-centers[j*3+1],z=p[2]-centers[j*3+2],dd=x*x+y*y+z*z;if(dd<d){d=dd;ix=j}}nearest.push(ix)}
 Object.assign(mesh,{centers,panelNormals,nearest,panels:N});delete mesh.solverP;delete mesh.solverTri;
 const xmin=-Math.max(mesh.bounds[0]*1.75,E*1.3),xmax=-xmin;
 const intersects=(p,q)=>analytic?norm(q)<cfg.size/2:segmentHits(p,q,panels);
 function trace(seed,wake=false){
 let p=seed.slice(),path={p:p.slice(),t:[0],s:[norm(field(p))],wake},time=0;
 for(let k=0;k<(wake?220:185);k++){let v=field(p),mag=norm(v);if(!Number.isFinite(mag)||mag<.007||mag>150)break;
 let closest=Infinity;for(const t of panels){let dx=p[0]-t.cen[0],dy=p[1]-t.cen[1],dz=p[2]-t.cen[2],r=dx*dx+dy*dy+dz*dz;closest=Math.min(closest,r)}
 let step=clamp(Math.sqrt(closest)*.40,E*.008,E*.065);if(wake)step=Math.min(step,E*.035);
 let n,mv,ok=false;for(let j=0;j<6;j++){let mid=add(p,mul(v,.5*step/mag));mv=field(mid);n=add(p,mul(unit(mv),step));if(!intersects(p,mid)&&!intersects(p,n)){ok=true;break}step*=.5}
 if(!ok||n[0]>xmax*1.22||n[0]<xmin*1.3||Math.abs(n[1])>mesh.bounds[1]+E*.8||Math.abs(n[2])>mesh.bounds[2]+E*1.0)break;
 p=n;time+=step/Math.max(norm(mv),.005);path.p.push(...p);path.t.push(time);path.s.push(norm(mv))}
 return path.t.length>3?path:null
 }
 progress("Tracing airflow and wake…");
 let seeds=[],wing=["aircraft","wing"].includes(cfg.shape);
 if(wing){for(let i=0;i<9;i++){let y=(-.94+1.88*i/8)*cfg.span/2;for(const z of [-.65,-.23,.18,.46,.84]){let q=pitch([-.12*cfg.size,y,(cfg.shape==="aircraft"?-.026*cfg.size:0)+.07*Math.abs(y)+z*cfg.chord],cfg.alpha);seeds.push([xmin,y,q[2]])}}
 if(cfg.shape==="aircraft")for(let i=0;i<13;i++){const a=2*PI*i/13;seeds.push([xmin,.085*cfg.size*Math.cos(a),.096*cfg.size*Math.sin(a)])}}
 else for(let i=0;i<7;i++)for(let j=0;j<5;j++)seeds.push([xmin,(-.88+1.76*i/6)*mesh.bounds[1],(-.86+1.72*j/4)*mesh.bounds[2]]);
 const paths=seeds.map(p=>trace(p)).filter(Boolean),wake=[];
 if(vortex.tips.length&&Math.abs(gamma)>.005)for(let q of vortex.tips)for(let i=0;i<3;i++){
 let a=i*2*PI/3,rad=Math.max(vortex.core*2.3,.065*cfg.chord),seed=add(q,[.75*cfg.chord,rad*Math.cos(a),rad*Math.sin(a)]);let t=trace(seed,true);if(t)wake.push(t)}
 function probe(p,n){const offset=Math.max(.004*E,.012*cfg.chord),q=add(p,mul(n,offset)),v=field(q),h=Math.max(E*.0005,.0001),J=[];
 for(let k=0;k<3;k++){let d=[0,0,0];d[k]=h;let aa=field(add(q,d)),bb=field(sub(q,d));J.push(mul(sub(aa,bb),.5/h))}
 return {position:p,sample:q,normal:n,velocity:v,div:J[0][0]+J[1][1]+J[2][2],curl:[J[1][2]-J[2][1],J[2][0]-J[0][2],J[0][1]-J[1][0]],offset}}
 return {mesh,flow:{alpha:cfg.alpha,paths,wake,vel,cp,bc,sourceNet,gamma,stall:co.stall,co},probe,field,panels}
}
// Hess–Smith 2D panel solver, constant sources and global vortex sheet.
function solve2D(cfg){
 const f=foil(cfg.code,cfg.flap,cfg.delta,cfg.hinge,50),poly=f.poly.map(([x,z])=>{const p=pitch([(x-.25)*cfg.chord,0,z*cfg.chord],cfg.alpha);return [p[0],p[2]]}),N=poly.length-1,
 panels=poly.slice(0,-1).map((a,i)=>{const b=poly[i+1],d=sub(b,a),len=norm(d),t=unit(d),n=[t[1],-t[0]];return {a,b,len,t,n,c:mul(add(a,b),.5)}}),
 src=(p,k,own=false)=>{const t=panels[k],r=sub(p,t.a),x=dot(r,t.t),y=dot(r,t.n),xx=x-t.len,u=own?0:.25/PI*Math.log(Math.max(x*x+y*y,EPS)/Math.max(xx*xx+y*y,EPS));let ang=Math.atan2(y,xx)-Math.atan2(y,x);ang=((ang+3*PI)%(2*PI))-PI;const v=own?.5:ang/(2*PI);return add(mul(t.t,u),mul(t.n,v))},
 n=N+1,A=new Float64Array(n*n),rhs=new Float64Array(n),T=[];
 for(let i=0;i<N;i++){let p=panels[i],vortex=[0,0],tt=[];for(let j=0;j<N;j++){let s=src(p.c,j,i===j);vortex=add(vortex,[-s[1],s[0]]);A[i*n+j]=dot(s,p.n);tt.push(dot(s,p.t))}A[i*n+N]=dot(vortex,p.n);rhs[i]=-p.n[0];T.push([...tt,dot(vortex,p.t)])}
 for(let j=0;j<n;j++)A[N*n+j]=T[0][j]+T[N-1][j];rhs[N]=-panels[0].t[0]-panels[N-1].t[0];
 const q=solve(A,rhs,n),vt=T.map((a,i)=>dot(a,q)+panels[i].t[0]),cp=vt.map(x=>1-x*x),bc=Math.max(...panels.map((p,i)=>Math.abs(dot(Array.from(A.slice(i*n,(i+1)*n)),q)-rhs[i])));
 function field(p){let v=[1,0];for(let i=0;i<N;i++){let s=src(p,i);v[0]+=q[i]*s[0]-q[N]*s[1];v[1]+=q[i]*s[1]+q[N]*s[0]}return v}
 function inside(p){let yes=false;for(let i=0,j=poly.length-2;i<poly.length-1;j=i++){let a=poly[i],b=poly[j];if((a[1]>p[1])!==(b[1]>p[1])&&p[0]<(b[0]-a[0])*(p[1]-a[1])/(b[1]-a[1])+a[0])yes=!yes}return yes}
 const cl=-panels.reduce((s,p,i)=>s+cp[i]*p.len*p.n[1],0)/cfg.chord;
 let paths=[],c=cfg.chord;for(let j=0;j<29;j++){let p=[-1.45*c,(-1.12+2.24*j/28)*c],path={p:p.slice(),t:[0],s:[norm(field(p))]};let time=0;for(let k=0;k<400;k++){let v=field(p),mag=norm(v);if(!Number.isFinite(mag)||mag<.01||mag>100)break;let d=Math.min(...panels.map(t=>norm(sub(t.c,p)))),step=clamp(.40*d,.004*c,.035*c),mid=add(p,mul(v,.5*step/mag)),vv=field(mid),next=add(p,mul(unit(vv),step));if(inside(mid)||inside(next))break;if(next[0]>1.9*c||next[0]<-1.7*c||Math.abs(next[1])>1.5*c)break;time+=step/Math.max(norm(vv),.01);p=next;path.p.push(...p);path.t.push(time);path.s.push(norm(vv))}if(path.t.length>3)paths.push(path)}
 return {poly,panels,vt,cp,cl,bc,gamma:q[N]*panels.reduce((s,p)=>s+p.len,0),paths,field,inside}
}
const api={clamp,dot,add,sub,mul,norm,unit,cross,pitch,camber,foil,coefficients,solve,geometry,solve3D,solve2D,makePanel,influence,vortexSegment};
if(typeof module!=="undefined")module.exports=api;else root.AeroPhysics=api
})(typeof self!=="undefined"?self:globalThis);
