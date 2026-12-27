/* AeroLab V4: independent numerical field verification; no symbolic answers. */
(function(root){
'use strict';
const pi=Math.PI,add=(a,b)=>a.map((v,i)=>v+b[i]),sub=(a,b)=>a.map((v,i)=>v-b[i]),mul=(a,k)=>a.map(v=>v*k),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),norm=a=>Math.hypot(...a),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],unit=a=>mul(a,1/Math.max(norm(a),1e-30));
const funcs={sin:Math.sin,cos:Math.cos,tan:Math.tan,asin:Math.asin,acos:Math.acos,atan:Math.atan,sqrt:Math.sqrt,exp:Math.exp,log:Math.log,ln:Math.log,abs:Math.abs,sinh:Math.sinh,cosh:Math.cosh};
function compile(s){
 if(typeof s!=='string'||s.length>300)throw Error('Use a mathematical expression of at most 300 characters.');
 s=s.replace(/\*\*/g,'^').replace(/π/g,'pi').replace(/−/g,'-').replace(/\s/g,'');let t=s.match(/(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[a-zA-Z]+|[()+\-*/^]/g)||[];if(t.join('')!==s||!t.length||t.length>200)throw Error('Unsupported expression. Use explicit multiplication, e.g. 4*x.');
 let i=0;const peek=()=>t[i],take=()=>t[i++];function primary(){let a=take();if(a==='('){let p=sum();if(take()!==')')throw Error('Missing closing parenthesis');return p}
 if(Object.hasOwn(funcs,a)){if(take()!=='(')throw Error('Function requires parentheses');let p=sum();if(take()!==')')throw Error('Missing closing parenthesis');return x=>funcs[a](p(x))}
 if(['x','y','z'].includes(a))return p=>p['xyz'.indexOf(a)];if(a==='pi')return ()=>pi;if(a==='e')return ()=>Math.E;
 if(a!==undefined&&Number.isFinite(Number(a)))return ()=>Number(a);throw Error('Invalid token: '+(a||'end of expression'))}
 function power(){let a=primary();if(peek()==='^'){take();let b=unary();return p=>a(p)**b(p)}return a}
 function unary(){if(peek()==='+'){take();return unary()}if(peek()==='-'){take();let a=unary();return p=>-a(p)}return power()}
 function product(){let a=unary();while(peek()==='*'||peek()==='/'){let op=take(),b=unary(),c=a;a=op==='*'?p=>c(p)*b(p):p=>c(p)/b(p)}return a}
 function sum(){let a=product();while(peek()==='+'||peek()==='-'){let op=take(),b=product(),c=a;a=op==='+'?p=>c(p)+b(p):p=>c(p)-b(p)}return a}
 let f=sum();if(i!==t.length)throw Error('Unexpected token: '+peek());return p=>{let v=f(p);if(!Number.isFinite(v))throw Error('Field is undefined at ('+p.map(x=>x.toPrecision(4)).join(', ')+')');return v}
}
function field(expr){const f=expr.map(compile);return p=>f.map(g=>g(p))}
function derivative(f,p,h){const j=[];for(let k=0;k<3;k++){let d=[0,0,0];d[k]=h;let a=f(add(p,d)),b=f(sub(p,d));j.push(mul(sub(a,b),.5/h))}return j}
function local(f,p,h){const v=f(p),j=derivative(f,p,h);return {v,speed:norm(v),direction:unit(v),div:j[0][0]+j[1][1]+j[2][2],curl:[j[1][2]-j[2][1],j[2][0]-j[0][2],j[0][1]-j[1][0]]}}
const gcache={};
function gauss(n){if(gcache[n])return gcache[n];const q=[];for(let i=0;i<n;i++){let x=Math.cos(pi*(i+.75)/(n+.5)),p=0,dp=0;for(let k=0;k<30;k++){let p0=1,p1=x;for(let j=2;j<=n;j++){let p2=((2*j-1)*x*p1-(j-1)*p0)/j;p0=p1;p1=p2}p=p1;dp=n*(x*p1-p0)/(x*x-1);let dx=p/dp;x-=dx;if(Math.abs(dx)<1e-15)break}q.push([x,2/((1-x*x)*dp*dp)])}return gcache[n]=q}
function rotation(angles){const [a,b,c]=angles.map(x=>x*pi/180),ca=Math.cos(a),sa=Math.sin(a),cb=Math.cos(b),sb=Math.sin(b),cc=Math.cos(c),sc=Math.sin(c);return p=>{let x=p[0],y=ca*p[1]-sa*p[2],z=sa*p[1]+ca*p[2];let X=cb*x+sb*z,Z=-sb*x+cb*z;return [cc*X-sc*y,sc*X+cc*y,Z]}}
function region(cfg){
 const {shape,center,half,angles}=cfg;if(!['box','cylinder','sphere'].includes(shape)||[...center,...half,...angles].some(x=>!Number.isFinite(x))||half.some(x=>x<=0))throw Error('Positive dimensions and finite coordinates required.');
 const R=rotation(angles),axes=[[1,0,0],[0,1,0],[0,0,1]].map(R),world=p=>add(center,R(p)),toLocal=p=>axes.map(a=>dot(sub(p,center),a)),[a,b,c]=half;
 const extent=shape==='box'?half:shape==='cylinder'?[a,a,c]:[a,a,a];
 const inside=p=>{let [x,y,z]=toLocal(p);return shape==='box'?Math.abs(x)<=a+1e-9&&Math.abs(y)<=b+1e-9&&Math.abs(z)<=c+1e-9:shape==='cylinder'?x*x+y*y<=a*a+1e-9&&Math.abs(z)<=c+1e-9:x*x+y*y+z*z<=a*a+1e-9};
 const volume=shape==='box'?8*a*b*c:shape==='cylinder'?2*pi*a*a*c:4*pi*a**3/3;
 function volumeSamples(n,fn){const g=gauss(n);for(let [u,wu] of g)for(let [v,wv] of g)for(let [w,ww] of g){let p,j;if(shape==='box'){p=[a*u,b*v,c*w];j=a*b*c}else if(shape==='cylinder'){let r=a*(u+1)/2,t=pi*(v+1);p=[r*Math.cos(t),r*Math.sin(t),c*w];j=a/2*pi*c*r}else{let r=a*(u+1)/2,t=pi*(v+1),s=Math.sqrt(1-w*w);p=[r*s*Math.cos(t),r*s*Math.sin(t),r*w];j=a/2*pi*r*r}fn(world(p),wu*wv*ww*j)}}
 function surfaceSamples(n,fn){let g=gauss(n);if(shape==='box'){for(let k=0;k<3;k++)for(let sign of [-1,1])for(let [u,wu] of g)for(let [v,wv] of g){let j=(k+1)%3,l=(k+2)%3,p=[0,0,0];p[k]=sign*half[k];p[j]=u*half[j];p[l]=v*half[l];fn(world(p),mul(axes[k],sign),wu*wv*half[j]*half[l],('XYZ'[k])+(sign>0?'+':'-'))}}
 else if(shape==='cylinder'){for(let [u,wu] of g)for(let [v,wv] of g){let t=pi*(u+1),dx=Math.cos(t),dy=Math.sin(t);fn(world([a*dx,a*dy,c*v]),R([dx,dy,0]),wu*wv*pi*a*c,'Curved wall');for(let s of [-1,1]){let r=a*(v+1)/2;fn(world([r*dx,r*dy,s*c]),mul(axes[2],s),wu*wv*pi*a/2*r,s>0?'Top':'Bottom')}}}
 else for(let [u,wu] of g)for(let [v,wv] of g){let t=pi*(u+1),s=Math.sqrt(1-v*v),nn=[s*Math.cos(t),s*Math.sin(t),v];fn(world(mul(nn,a)),R(nn),wu*wv*pi*a*a,'Sphere surface')}}
 // Central cross-section perpendicular to local Z; outward orientation +local Z.
 function patchSamples(n,fn){let g=gauss(n);for(let [u,wu] of g)for(let [v,wv] of g){if(shape==='box')fn(world([a*u,b*v,0]),axes[2],wu*wv*a*b);else{let r=a*(u+1)/2,t=pi*(v+1);fn(world([r*Math.cos(t),r*Math.sin(t),0]),axes[2],wu*wv*a/2*pi*r)}}}
 function loopSamples(n,fn){let g=gauss(n);if(shape==='box'){let pp=[[-a,-b,0],[a,-b,0],[a,b,0],[-a,b,0],[-a,-b,0]];for(let i=0;i<4;i++){let d=mul(sub(pp[i+1],pp[i]),.5),mid=mul(add(pp[i+1],pp[i]),.5);for(let [u,w] of g)fn(world(add(mid,mul(d,u))),mul(R(d),w))}}else for(let [u,w] of g){let t=pi*(u+1);fn(world([a*Math.cos(t),a*Math.sin(t),0]),mul(R([-a*Math.sin(t),a*Math.cos(t),0]),w*pi))}}
 return {...cfg,world,toLocal,axes,extent,inside,volume,volumeSamples,surfaceSamples,patchSamples,loopSamples}
}
function integrate(f,r,n,h,phi=null){let faces={},vol=0,patch=0,stArea=0,stLine=0,gb=0,gv=0,gradErr=0;let grad=p=>derivative(q=>[phi(q)],p,h).map(a=>a[0]);
 r.surfaceSamples(n,(p,normal,w,key)=>{faces[key]=(faces[key]||0)+dot(f(p),normal)*w;if(phi)gb+=phi(p)*dot(grad(p),normal)*w});
 r.volumeSamples(n,(p,w)=>{vol+=local(f,p,h).div*w;if(phi){let g=grad(p),lap=0,f0=phi(p);for(let k=0;k<3;k++){let d=[0,0,0];d[k]=h;lap+=(phi(add(p,d))-2*f0+phi(sub(p,d)))/(h*h)}gv+=(dot(g,g)+phi(p)*lap)*w;gradErr=Math.max(gradErr,norm(sub(g,f(p))))}});
 r.patchSamples(n,(p,normal,w)=>{let q=local(f,p,h);patch+=dot(q.v,normal)*w;stArea+=dot(q.curl,normal)*w});r.loopSamples(n,(p,dl)=>stLine+=dot(f(p),dl));
 let surface=Object.values(faces).reduce((a,b)=>a+b,0);return {faces,surface,vol,patch,stArea,stLine,gb:phi?gb:null,gv:phi?gv:null,gradErr:phi?gradErr:null,gaussError:Math.abs(surface-vol),stokesError:Math.abs(stLine-stArea),greenError:phi?Math.abs(gb-gv):null};
}
const api={compile,field,local,region,integrate,gauss,rotation,add,sub,mul,dot,norm,cross,unit};if(typeof module!=='undefined')module.exports=api;else root.FieldLab=api;
})(typeof self!=='undefined'?self:globalThis);
