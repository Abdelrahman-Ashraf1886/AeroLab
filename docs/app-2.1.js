"use strict";
const $=id=>document.getElementById(id), num=(id,f=0)=>{const x=Number($(id).value);return Number.isFinite(x)?x:f}, pos=(id,f=.1)=>Math.max(.001,num(id,f)), fmt=(x,d=3)=>Number.isFinite(x)?x.toFixed(d):"—", deg=Math.PI/180;
const data=(id,rows)=>$(id).innerHTML=rows.map(([a,b])=>'<div class="datum"><span>'+a+'</span><b>'+b+'</b></div>').join('');
const names={aircraft:"Aircraft",wing:"Airfoil wing",sphere:"Sphere",cube:"Cube",cylinder:"Cylinder",ellipsoid:"Ellipsoid"};
const nasa={"0012":"https://ntrs.nasa.gov/citations/19930084501","2412":"https://ntrs.nasa.gov/citations/19840020667","4412":"https://ntrs.nasa.gov/citations/19790012839"};
const vadd=(a,b)=>a.map((v,i)=>v+b[i]),vsub=(a,b)=>a.map((v,i)=>v-b[i]), vmul=(a,s)=>a.map(v=>v*s),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0), cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]], norm=a=>Math.hypot(...a),unit=a=>vmul(a,1/Math.max(norm(a),1e-9)),clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const mix=(a,b,t)=>a.map((x,i)=>x+(b[i]-x)*t);
function palette(v,points){for(let i=1;i<points.length;i++)if(v<=points[i][0])return mix(points[i-1][1],points[i][1],clamp((v-points[i-1][0])/(points[i][0]-points[i-1][0]),0,1));return points.at(-1)[1]}
const speedColors=[[.3,[.20,.35,.62]],[.85,[.17,.60,.69]],[1,[.37,.80,.80]],[1.35,[.75,.96,.90]],[1.65,[.95,.69,.38]]];
const cpColors=[[-2,[.15,.31,.76]],[-1,[.44,.65,.94]],[0,[.92,.90,.83]],[.55,[.95,.52,.42]],[1,[.7,.12,.19]]];
let mesh=null,flow=null,shape="aircraft",token=0,probe=-1,running=true,elapsed=0,yaw=-2.24,pitch=.55,zoom=1,scale=1,last=0,drag=null,webGLok=false;
const cache=new Map();
async function getFile(name){
 if(cache.has(name))return cache.get(name);
 const r=await fetch("data/"+name);
 if(!r.ok)throw Error("Flow data not available: "+name);
 let b=await r.arrayBuffer();
 if(new Uint8Array(b)[0]===31 && new Uint8Array(b)[1]===139)b=await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
 const d=JSON.parse(new TextDecoder().decode(b));cache.set(name,d);return d;
}
const canvas=$("scene"),gl=canvas.getContext("webgl2",{antialias:true,alpha:true,preserveDrawingBuffer:false});
const soft=gl?null:canvas.getContext("2d");
let softColors=null,softCache=null,softDirty=true;
let program,vao,bufP,bufN,bufC,bufI,lineVao,lineP,lineN,lineC,locM,locLit,locAlpha,locPoint;
function shader(type,s){const sh=gl.createShader(type);gl.shaderSource(sh,s);gl.compileShader(sh);if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));return sh}
function webGLInit(){
 if(!gl){if(!soft)throw Error("Canvas is unavailable in this browser.");webGLok=true;return;}
 program=gl.createProgram();
 gl.attachShader(program,shader(gl.VERTEX_SHADER,`#version 300 es
 layout(location=0) in vec3 p;layout(location=1) in vec3 n;layout(location=2) in vec3 c;
 uniform mat4 m;uniform int lit;uniform float pointSize;out vec3 col;void main(){gl_Position=m*vec4(p,1.);gl_PointSize=pointSize;vec3 normal=normalize(n+vec3(1e-15));vec3 l=normalize(vec3(-1.2,-.65,1.8));float d=max(dot(normal,l),0.);col=c*(lit==1?(.47+.53*d):1.);}`));
 gl.attachShader(program,shader(gl.FRAGMENT_SHADER,`#version 300 es
 precision highp float;in vec3 col;uniform float alpha;out vec4 outColor;void main(){outColor=vec4(col,alpha);}`));gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 gl.useProgram(program);locM=gl.getUniformLocation(program,"m");locLit=gl.getUniformLocation(program,"lit");locAlpha=gl.getUniformLocation(program,"alpha");locPoint=gl.getUniformLocation(program,"pointSize");
 function makeVAO(indexed){let va=gl.createVertexArray();gl.bindVertexArray(va);let ar=[];for(let i=0;i<3;i++){let b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,3,gl.FLOAT,false,0,0);ar.push(b)}if(indexed){let b=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,b);ar.push(b)}gl.bindVertexArray(null);return [va,...ar]}
 [vao,bufP,bufN,bufC,bufI]=makeVAO(true);[lineVao,lineP,lineN,lineC]=makeVAO(false);
 gl.enable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);webGLok=true;
}
function upload(buf,typed,target=gl.ARRAY_BUFFER,usage=gl.STATIC_DRAW){gl.bindBuffer(target,buf);gl.bufferData(target,typed,usage)}
function uploadMesh(){if(!webGLok || !mesh)return;if(!gl){colorMesh();return;}gl.bindVertexArray(vao);upload(bufP,new Float32Array(mesh.points));upload(bufN,new Float32Array(mesh.normals));upload(bufI,new Uint32Array(mesh.tri),gl.ELEMENT_ARRAY_BUFFER);gl.bindVertexArray(null);colorMesh()}
function colorMesh(){
 if(!mesh||!flow||!webGLok)return;
 const pc=$("surface").value==="cp",colors=new Float32Array(mesh.points.length);let B=mesh.bounds;
 for(let k=0;k<mesh.nearest.length;k++){
  const x=mesh.points[k*3],y=mesh.points[k*3+1],z=mesh.points[k*3+2];let c=[.70,.79,.83];
  if(pc)c=palette(flow.cp[mesh.nearest[k]],cpColors);
  else if(shape==="aircraft"){
   const yf=Math.abs(y),L=mesh.size,side=Math.abs(mesh.normals[k*3+1]);
   // Cosmetic cabin windows and blue trim on the analytic loft.
   if(yf<.071*L&&side>.25&&z>.04*L&&z<.07*L&&x>-.20*L&&x<.24*L){let offset=(x+.20*L)/(.070*L);if(offset%1<.58)c=[.05,.13,.20]}
   if(x<-.25*L&&x>-.42*L&&yf<.065*L&&z>.025*L&&mesh.normals[k*3+2]>.30)c=[.06,.14,.23];
   if(yf>B[1]*.95||z>B[2]*.78)c=[.11,.36,.55];
  }
  colors.set(c,k*3);
 }
 if(gl)upload(bufC,colors);else{softColors=colors;softDirty=true;}
 $("legendTitle").textContent=pc?"Pressure coefficient":"Speed / U∞";$("legendBar").style.background=pc?"linear-gradient(90deg,#254fc2,#a8c6ec,#f6dfcc,#b51f30)":"linear-gradient(90deg,#3559a1,#2ca9b7,#c0f4e9,#e9b66b)";
 $("legendTicks").innerHTML=pc?"<span>−2</span><span>0</span><span>1</span>":"<span>0.3</span><span>1.0</span><span>1.65</span>";
}
function camera(){
 const eye=[Math.cos(pitch)*Math.cos(yaw),Math.cos(pitch)*Math.sin(yaw),Math.sin(pitch)];
 const right=unit(cross([0,0,1],eye)),up=unit(cross(eye,right));let aspect=canvas.width/canvas.height;
 const s=scale*1.49/zoom,sy=s/Math.min(1,aspect);const sx=sy*aspect;
 return {eye,right,up,sx,sy,m:new Float32Array([right[0]/sx,up[0]/sy,-eye[0]/(scale*4),0,right[1]/sx,up[1]/sy,-eye[1]/(scale*4),0,right[2]/sx,up[2]/sy,-eye[2]/(scale*4),0,0,0,0,1])};
}
function project(p,c){return [(dot(p,c.right)/c.sx+1)*canvas.clientWidth/2,(1-dot(p,c.up)/c.sy)*canvas.clientHeight/2,dot(p,c.eye)]}
function resize(){let w=Math.max(2,Math.round(canvas.clientWidth*(gl?Math.min(devicePixelRatio,2):1))),h=Math.max(2,Math.round(canvas.clientHeight*(gl?Math.min(devicePixelRatio,2):1)));if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;softDirty=true}if(gl)gl.viewport(0,0,w,h)}
function drawLines(p,c,alpha=1,mode=gl.LINES,point=1){
 if(!p.length)return;gl.bindVertexArray(lineVao);upload(lineP,new Float32Array(p),gl.ARRAY_BUFFER,gl.DYNAMIC_DRAW);upload(lineN,new Float32Array(p.length),gl.ARRAY_BUFFER,gl.DYNAMIC_DRAW);upload(lineC,new Float32Array(c),gl.ARRAY_BUFFER,gl.DYNAMIC_DRAW);
 gl.uniform1i(locLit,0);gl.uniform1f(locAlpha,alpha);gl.uniform1f(locPoint,point);gl.drawArrays(mode,0,p.length/3);gl.bindVertexArray(null)
}
function segment(out,colors,a,b,c1,c2=c1){out.push(...a,...b);colors.push(...c1,...c2)}
function pathPosition(path,t){
 let l=0,h=path.t.length-1;while(h-l>1){let m=(l+h)>>1;if(path.t[m]<=t)l=m;else h=m}
 const f=clamp((t-path.t[l])/Math.max(1e-8,path.t[h]-path.t[l]),0,1);
 return mix(path.p.slice(l*3,l*3+3),path.p.slice(h*3,h*3+3),f)
}
let fixedP=[],fixedC=[];
function prepareLines(){fixedP=[];fixedC=[];if(!flow)return;for(const path of flow.paths){for(let j=1;j<path.t.length;j++)segment(fixedP,fixedC,path.p.slice((j-1)*3,j*3),path.p.slice(j*3,j*3+3),palette(path.s[j-1],speedColors),palette(path.s[j],speedColors))}}
function arrow(p,c,start,vec,color){const end=vadd(start,vec),u=unit(vec),side=unit(cross(u,[0,0,1]));if(norm(side)<.1){side[0]=1;side[1]=0;side[2]=0}let k=norm(vec)*.20;segment(p,c,start,end,color);segment(p,c,end,vadd(vsub(end,vmul(u,k)),vmul(side,.48*k)),color);segment(p,c,end,vsub(vsub(end,vmul(u,k)),vmul(side,.48*k)),color)}
// Canvas software fallback: the analytic mesh is shaded and depth-rasterized.
// Cache the static geometry and streamline paths; redraw only moving particles per frame.
function softRender(t,cam){
 const w=canvas.width,h=canvas.height,rat=w/canvas.clientWidth,skey=[yaw,pitch,zoom,w,h,$("flowToggle").checked,shape,flow.alpha].join("/");
 function projectPx(p){return [(dot(p,cam.right)/cam.sx+1)*w/2,(1-dot(p,cam.up)/cam.sy)*h/2,dot(p,cam.eye)]}
 function rgb(c,a=1){return "rgba("+c.map(x=>Math.round(clamp(x,0,1)*255)).join(",")+","+a+")"}
 function depthAt(z,x,y){let ia=Math.round(y)*w+Math.round(x);return x>=0&&x<w-1&&y>=0&&y<h-1?z[ia]:-Infinity}
 function visible(z,q){return q[2]>=depthAt(z,q[0],q[1])-scale*.004}
 function line(g,z,a,b,col,alpha,width=1){
   const aa=projectPx(a),bb=projectPx(b),len=Math.hypot(bb[0]-aa[0],bb[1]-aa[1]),n=Math.max(1,Math.min(32,Math.ceil(len/(3*rat))));
   g.strokeStyle=rgb(col,alpha);g.lineWidth=width*rat;g.beginPath();
   let draw=false;
   for(let i=0;i<=n;i++){let q=mix(aa,bb,i/n);if(visible(z,q)){if(draw)g.lineTo(q[0],q[1]);else g.moveTo(q[0],q[1]);draw=true}else draw=false}
   g.stroke()
 }
 if(softDirty||!softCache||softCache.key!==skey){
   const img=document.createElement("canvas");img.width=w;img.height=h;const g=img.getContext("2d"),z=new Float32Array(w*h);z.fill(-1e10);
   let pts=[],faces=[],light=unit([-1.2,-.65,1.8]);
   for(let i=0;i<mesh.points.length;i+=3)pts.push(projectPx(mesh.points.slice(i,i+3)));
   for(let i=0;i<mesh.tri.length;i+=3){let ids=mesh.tri.slice(i,i+3),a=pts[ids[0]],b=pts[ids[1]],c=pts[ids[2]];if(!a||!b||!c)continue;faces.push({ids,a,b,c,d:(a[2]+b[2]+c[2])/3})}
   faces.sort((a,b)=>a.d-b.d);
   // Rasterize depth in parallel with painter-style shaded triangle drawing.
   for(const f of faces){
     const {a,b,c,ids}=f, normal=unit([0,1,2].map(k=>ids.reduce((n,i)=>n+mesh.normals[3*i+k],0)));
     let shade=.47+.53*Math.max(0,dot(normal,light)),col=[0,1,2].map(k=>shade*ids.reduce((v,i)=>v+softColors[3*i+k],0)/3);
     g.fillStyle=rgb(col);g.strokeStyle=g.fillStyle;g.lineWidth=.65*rat;g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.lineTo(c[0],c[1]);g.closePath();g.fill();g.stroke();
     const det=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);if(Math.abs(det)<1e-7)continue;
     const x0=Math.max(0,Math.floor(Math.min(a[0],b[0],c[0]))),x1=Math.min(w-1,Math.ceil(Math.max(a[0],b[0],c[0]))),y0=Math.max(0,Math.floor(Math.min(a[1],b[1],c[1]))),y1=Math.min(h-1,Math.ceil(Math.max(a[1],b[1],c[1])));
     for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
       let u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/det,v=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/det,q=1-u-v;if(u<0||v<0||q<0)continue;
       let zz=u*a[2]+v*b[2]+q*c[2],i=y*w+x;if(zz>z[i])z[i]=zz
     }
   }
   // Draw paths behind the body where there is no projected obstruction, then
   // any visible in front; the depth buffer prevents showing paths through the skin.
   if($("flowToggle").checked)for(let i=0;i<fixedP.length;i+=6)line(g,z,fixedP.slice(i,i+3),fixedP.slice(i+3,i+6),fixedC.slice(i,i+3),.43,.75);
   softCache={img,z,key:skey};softDirty=false
 }
 const g=soft,z=softCache.z;g.clearRect(0,0,w,h);g.drawImage(softCache.img,0,0);
 if($("flowToggle").checked){for(let j=0;j<flow.paths.length;j++){const p=flow.paths[j],T=p.t.at(-1);for(let k=0;k<3;k++){
   let a=(elapsed+(k/3+(j*.61803398875)%1)*T)%T,b=Math.max(a-T*.035,0),q=pathPosition(p,a),p0=pathPosition(p,b);
   line(g,z,p0,q,[.74,1,1],.92,1.8);let xy=projectPx(q);if(visible(z,xy)){g.fillStyle="#e1ffff";g.beginPath();g.arc(xy[0],xy[1],1.15*rat,0,Math.PI*2);g.fill()}
 }}}
 function softArrow(st,v,c){let p=[],cols=[];arrow(p,cols,st,v,c);for(let i=0;i<p.length;i+=6)line(g,z,p.slice(i,i+3),p.slice(i+3,i+6),c,1,1.6)}
 if($("velToggle").checked)for(let j=0;j<mesh.panels;j+=Math.max(1,Math.floor(mesh.panels/75))){let i=j*3,n=mesh.panelNormals.slice(i,i+3),st=vadd(mesh.centers.slice(i,i+3),vmul(n,scale*.025));softArrow(st,vmul(flow.vel.slice(i,i+3),scale*.13),[.35,.90,.84])}
 if(probe>=0){let p=mesh.centers.slice(probe*3,probe*3+3),n=mesh.panelNormals.slice(probe*3,probe*3+3),v=flow.vel.slice(probe*3,probe*3+3),q=vadd(p,vmul(n,scale*.03)),xy=projectPx(q);softArrow(q,vmul(v,scale*.15),[1,.72,.20]);if(visible(z,xy)){g.fillStyle="#ffca60";g.beginPath();g.arc(xy[0],xy[1],4*rat,0,Math.PI*2);g.fill()}}
 if($("forceToggle").checked&&(shape==="aircraft"||shape==="wing")){let s=scale*.35,forces=[[[-s,0,0],[0,0,s],[.40,.95,.52],"Lift"],[[0,0,0],[s,0,0],[1,.54,.32],"Drag"],[[0,0,0],[0,0,-s],[1,.8,.36],"Weight"],[[0,0,-s*.2],[-s,0,0],[.38,.69,1],"Thrust"]],html="";
   for(const [st,v,col,label] of forces){softArrow(st,v,col);let pr=project(vadd(st,v),cam);html+='<span class="force-tag" style="left:'+pr[0]+'px;top:'+pr[1]+'px;color:'+rgb(col)+'">'+label+'</span>'}$("forceLabels").innerHTML=html
 }else if($("forceLabels").innerHTML)$("forceLabels").innerHTML="";
}
function render(t){
 requestAnimationFrame(render);if(!webGLok||!mesh||!flow||!$("tunnel").classList.contains("active")){last=t;return}
 const dt=Math.min(.10,Math.max(0,(t-last)/1000));last=t;if(running)elapsed+=dt*num("rate")*num("speed");
 resize();if(!gl){softRender(t,camera());return}gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);const cam=camera();gl.useProgram(program);gl.uniformMatrix4fv(locM,false,cam.m);gl.uniform1i(locLit,1);gl.uniform1f(locAlpha,1);gl.uniform1f(locPoint,1);
 gl.bindVertexArray(vao);gl.drawElements(gl.TRIANGLES,mesh.tri.length,gl.UNSIGNED_INT,0);gl.bindVertexArray(null);
 if($("flowToggle").checked){
  gl.depthMask(false);drawLines(fixedP,fixedC,.38);
  let p=[],c=[],pp=[],cc=[];
  for(let j=0;j<flow.paths.length;j++){let path=flow.paths[j],T=path.t.at(-1);for(let k=0;k<3;k++){let a=(elapsed+(k/3+(j*.61803398875)%1)*T)%T;let b=Math.max(a-T*.033,0);let point=pathPosition(path,a);segment(p,c,pathPosition(path,b),point,[.28,.70,.74],[.88,1,1]);pp.push(...point);cc.push(.86,1,1)}}
  drawLines(p,c,.91);drawLines(pp,cc,.95,gl.POINTS,2.1*Math.min(devicePixelRatio,2));gl.depthMask(true)
 }
 if($("velToggle").checked){let p=[],c=[];for(let j=0;j<mesh.panels;j+=Math.max(1,Math.floor(mesh.panels/75))){let i=j*3,st=mesh.centers.slice(i,i+3),normal=mesh.panelNormals.slice(i,i+3);st=vadd(st,vmul(normal,scale*.025));arrow(p,c,st,vmul(flow.vel.slice(i,i+3),scale*.13),[.35,.90,.84])}drawLines(p,c,.85)}
 if(probe>=0){let p=mesh.centers.slice(probe*3,probe*3+3),n=mesh.panelNormals.slice(probe*3,probe*3+3),v=flow.vel.slice(probe*3,probe*3+3);let q=vadd(p,vmul(n,scale*.03)),a=[],c=[];arrow(a,c,q,vmul(v,scale*.15),[1,.72,.20]);drawLines(a,c,1);drawLines(q,[1,.78,.28],1,gl.POINTS,7*Math.min(devicePixelRatio,2))}
 if($("forceToggle").checked&&(shape==="aircraft"||shape==="wing")){
  let p=[],c=[],s=scale*.35,forces=[[[-s,0,0],[0,0,s],[.40,.95,.52],"Lift"],[[0,0,0],[s,0,0],[1,.54,.32],"Drag"],[[0,0,0],[0,0,-s],[1,.8,.36],"Weight"],[[0,0,-s*.2],[-s,0,0],[.38,.69,1],"Thrust"]],html="";
  for(const [st,v,col,label] of forces){const z=vadd(st,v);arrow(p,c,st,v,col);let pr=project(z,cam);html+='<span class="force-tag" style="left:'+pr[0]+'px;top:'+pr[1]+'px;color:rgb('+col.map(v=>Math.round(v*255)).join(",")+')">'+label+'</span>'}drawLines(p,c,1);$("forceLabels").innerHTML=html
 }else if($("forceLabels").innerHTML)$("forceLabels").innerHTML="";
}
function setCamera(name){yaw=-2.24;pitch=.55;if(name==="Top"){yaw=-Math.PI/2;pitch=1.565}if(name==="Side"){yaw=-Math.PI/2;pitch=.02}if(name==="Front"){yaw=Math.PI;pitch=.02}if(name==="Rear"){yaw=0;pitch=.02}zoom=1}
canvas.addEventListener("pointerdown",e=>{drag={x:e.clientX,y:e.clientY,ox:yaw,op:pitch,moved:false};canvas.setPointerCapture(e.pointerId)});
canvas.addEventListener("pointermove",e=>{if(!drag)return;if(Math.hypot(e.clientX-drag.x,e.clientY-drag.y)>4){drag.moved=true;yaw=drag.ox-(e.clientX-drag.x)*.009;pitch=clamp(drag.op+(e.clientY-drag.y)*.009,-1.56,1.56)}});
canvas.addEventListener("pointerup",e=>{if(drag&&!drag.moved&&mesh){let r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,cam=camera(),best=Infinity,idx=-1;for(let k=0;k<mesh.panels;k++){let q=mesh.centers.slice(k*3,k*3+3),n=mesh.panelNormals.slice(k*3,k*3+3);if(dot(n,cam.eye)<-.1)continue;let p=project(q,cam);const ds=(x-p[0])**2+(y-p[1])**2;if(ds<best){best=ds;idx=k}}if(best<1300&&idx>=0){probe=idx;refreshReadouts()}}drag=null});
canvas.addEventListener("pointercancel",()=>{drag=null});canvas.addEventListener("wheel",e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.5,3)},{passive:false});
async function load(){
 const my=++token,what=$("shape").value,a=num("angle");$("loader").classList.remove("hidden");$("loader").textContent="Loading Python solver data…";$("liveText").textContent="Loading";
 try{const [m,f]=await Promise.all([getFile(what+"-mesh.json.gz"),getFile(what+"-"+a+".json.gz")]);if(my!==token)return;if(shape!==what||!mesh){shape=what;mesh=m;probe=-1;scale=Math.max(...m.bounds);setCamera($("camera").value)}else mesh=m;flow=f;elapsed=0;if(probe<0){let i=0,max=-Infinity;for(let j=0;j<m.panels;j++){let score=m.centers[j*3+2]-.2*Math.abs(m.centers[j*3+1])-.05*Math.abs(m.centers[j*3]);if(score>max){max=score;i=j}}probe=i}
 prepareLines();uploadMesh();refreshReadouts();$("loader").classList.add("hidden");$("sceneTitle").textContent=names[shape];$("liveText").textContent=running?"LIVE · steady field":"PAUSED";
 }catch(e){if(my!==token)return;$("loader").textContent=e.message;$("liveText").textContent="Unavailable";console.error(e)}
}
function alphaZero(code){let m=Number(code[0])/100,p=Number(code[1])/10;if(!m||!p)return 0;let s=0;for(let i=0;i<=1000;i++){let th=i*Math.PI/1000,x=(1-Math.cos(th))/2,d= x<p?2*m/p**2*(p-x):2*m/(1-p)**2*(p-x);s+=d*(1-Math.cos(th))*(i===0||i===1000?.5:1)}return s/1000}
function coeff(a,code,flap,delta,Re,ar,e=.82){
 let d=(flap==="None"?0:delta)*deg,h=Math.acos(1-2*.75),factor={None:0,Plain:1,Split:.8,Slotted:1.12,Fowler:1.27}[flap],eta=(1-(h-Math.sin(h))/Math.PI)*.72*factor,a0=alphaZero(code)-eta*d,slope=ar?2*Math.PI/(1+2/(e*ar)):2*Math.PI;
 let linear=slope*(a*deg-a0),cmax=1.30+.065*Number(code[0])+1.5*factor*Math.sin(Math.abs(d)),cmin=-(1.15+.025*Number(code[0]));
 if(ar){let f=1-.30/(Math.max(ar,1)+1);cmax*=f;cmin*=f}let p=Math.max(linear-cmax,0),n=Math.max(cmin-linear,0),cl=linear>cmax?cmax*Math.exp(-.35*p*p):linear<cmin?cmin*Math.exp(-.35*n*n):linear;
 let cd=.0085+.0025*(Number(code.slice(2))/12-.8)**2+.003*(2e6/Math.max(Re,5e4))**.25+(ar?.014:0)+({None:0,Plain:.065,Split:.13,Slotted:.052,Fowler:.065}[flap])*Math.sin(Math.abs(d))**1.5+.018*cl*cl+.38*(1-Math.exp(-.7*(p+n)))+(ar?cl*cl/(Math.PI*e*ar):0);
 return {cl,cd,ld:cl/cd}
}
function refreshReadouts(){
 const U=num("speed"),a=num("angle"),r=pos("rho");$("speedValue").textContent=U+" m/s";$("angleValue").textContent=a+"°";$("rateValue").textContent=fmt(num("rate"),2)+"×";$("metricU").innerHTML=fmt(U,1)+" <em>m/s</em>";$("metricMach").textContent=fmt(U/343);
 if(!mesh||!flow)return;
 $("metricPanels").textContent=mesh.panels.toLocaleString();$("metricTraces").textContent=flow.paths.length;
 data("geometry",[[shape==="aircraft"?"Fuselage length":"Body size",fmt(mesh.size,1)+" m"],...(shape==="aircraft"||shape==="wing"?[["NACA","2412"],["Wing span",fmt(mesh.span,1)+" m"],["Mean chord",fmt(mesh.chord,2)+" m"]]:[]),["Surface triangles",mesh.triangles.toLocaleString()]]);
 if(probe>=0){let p=mesh.centers.slice(probe*3,probe*3+3),n=mesh.panelNormals.slice(probe*3,probe*3+3),v=vmul(flow.vel.slice(probe*3,probe*3+3),U),flux=dot(v,n);data("probe",[["Panel",probe+1],["XYZ (m)",p.map(x=>fmt(x,2)).join(", ")],["Velocity vector",v.map(x=>fmt(x,2)).join(", ")+" m/s"],["Speed",fmt(norm(v),2)+" m/s"],["Normal flux V·n",fmt(flux,3)+" m/s"],["Mass flux ρV·n",fmt(r*flux,4)+" kg/m²/s"],["Pressure Cₚ",fmt(flow.cp[probe])]])}
 data("solver",[["Max normal residual",fmt(flow.bc*U,4)+" m/s"],["Net source",fmt(flow.sourceNet*U,5)+" m³/s"],["Mach regime",U/343>.3?"Above incompressible limit":"Incompressible"]]);
 if(shape==="aircraft"||shape==="wing"){const ar=mesh.span/mesh.chord,S=mesh.span*mesh.chord,q=.5*r*U*U,co=coeff(a,"2412","None",0,r*U*mesh.chord/1.81e-5,ar);data("forceReadings",[["Cₗ",fmt(co.cl)],["Cᴅ",fmt(co.cd)],["Lift",fmt(q*S*co.cl,0)+" N"],["Drag",fmt(q*S*co.cd,0)+" N"],["Weight (1,000 kg)",shape==="aircraft"?"9,807 N":"—"],["Thrust",shape==="aircraft"?"1,200 N":"—"]])}else data("forceReadings",[["Force estimate","Aircraft / wing only"]]);
}
$("shape").addEventListener("change",load);$("angle").addEventListener("input",()=>{refreshReadouts();load()});["speed","rho","rate"].forEach(id=>$(id).addEventListener("input",refreshReadouts));$("surface").addEventListener("change",colorMesh);
$("play").addEventListener("click",()=>{running=!running;$("play").textContent=running?"Ⅱ Pause flow":"▶ Play flow";$("play").setAttribute("aria-label",running?"Pause flow":"Play flow");$("liveText").textContent=running?"LIVE · steady field":"PAUSED"});
$("camera").addEventListener("change",()=>setCamera($("camera").value));$("reset").addEventListener("click",()=>{ $("camera").value="Perspective";setCamera("Perspective")});
function graphCanvas(id){const c=$(id),w=Math.max(200,c.clientWidth),h=Math.max(150,c.clientHeight),d=Math.min(devicePixelRatio,2);c.width=w*d;c.height=h*d;let g=c.getContext("2d");g.scale(d,d);return {g,w,h,c}}
function plot(id,arr,key,a0,color){
 const {g,w,h}=graphCanvas(id),m={l:47,r:20,t:17,b:40},x0=-20,x1=30,v=arr.map(d=>d[key]),lo=Math.min(0,...v),hi=Math.max(0,...v),pad=Math.max(.005,(hi-lo)*.12),y0=lo-pad,y1=hi+pad,X=x=>m.l+(x-x0)/(x1-x0)*(w-m.l-m.r),Y=y=>h-m.b-(y-y0)/(y1-y0)*(h-m.t-m.b);
 g.font="11px system-ui";g.fillStyle="#93aabe";g.strokeStyle="#263b50";g.lineWidth=1;g.textAlign="right";
 for(let i=0;i<=4;i++){let y=y0+(y1-y0)*i/4;g.beginPath();g.moveTo(m.l,Y(y));g.lineTo(w-m.r,Y(y));g.stroke();g.fillText(fmt(y,key==="cd"?2:1),m.l-7,Y(y)+4)}
 g.textAlign="center";for(let i=-20;i<=30;i+=10){g.beginPath();g.moveTo(X(i),m.t);g.lineTo(X(i),h-m.b);g.stroke();g.fillText(i+"°",X(i),h-m.b+16)}g.fillText("Angle of attack",w/2,h-6);
 g.strokeStyle=color;g.lineWidth=2.5;g.beginPath();arr.forEach((d,i)=>{if(i)g.lineTo(X(d.a),Y(d[key]));else g.moveTo(X(d.a),Y(d[key]))});g.stroke();
 let at=arr.find(d=>d.a===a0);if(at){g.strokeStyle="#edf6f6";g.setLineDash([4,4]);g.beginPath();g.moveTo(X(a0),m.t);g.lineTo(X(a0),h-m.b);g.stroke();g.setLineDash([]);g.fillStyle=color;g.beginPath();g.arc(X(a0),Y(at[key]),5,0,Math.PI*2);g.fill();g.fillStyle="#eef7fa";g.textAlign=X(a0)>w*.7?"right":"left";g.fillText(fmt(at[key],3),X(a0)+(X(a0)>w*.7?-8:8),Y(at[key])-8)}
}
function foilCoords(code,delta,flap){let m=Number(code[0])/100,p=Number(code[1])/10,t=Number(code.slice(2))/100,out=[[],[]];for(let i=0;i<=120;i++){let x=(1-Math.cos(i*Math.PI/120))/2,yt=5*t*(.2969*Math.sqrt(x)-.126*x-.3516*x*x+.2843*x**3-.1036*x**4),yc=0,dy=0;if(m&&p){yc=x<p?m/p**2*(2*p*x-x*x):m/(1-p)**2*((1-2*p)+2*p*x-x*x);dy=x<p?2*m/p**2*(p-x):2*m/(1-p)**2*(p-x)}let th=Math.atan(dy);for(let k=0;k<2;k++){let sg=k? -1:1,xx=x-sg*yt*Math.sin(th),z=yc+sg*yt*Math.cos(th);if(flap!=="None"&&xx>.75){let d=-delta*deg,dx=xx-.75;xx=.75+dx*Math.cos(d)-z*Math.sin(d);z=dx*Math.sin(d)+z*Math.cos(d)}out[k].push([xx,z])}}return out}
function drawFoil(code,d,f){const {g,w,h}=graphCanvas("foilChart"),s=Math.min(w*.75,h*1.3),X=x=>w*.125+x*s,Y=y=>h*.40-y*s;g.strokeStyle="#395368";g.setLineDash([5,5]);g.beginPath();g.moveTo(X(0),Y(0));g.lineTo(X(1.08),Y(0));g.stroke();g.setLineDash([]);let [up,lo]=foilCoords(code,d,f);g.fillStyle="#4be1d329";g.strokeStyle="#5de7dc";g.lineWidth=2;g.beginPath();[...up,...lo.reverse()].forEach(([x,z],i)=>i?g.lineTo(X(x),Y(z)):g.moveTo(X(x),Y(z)));g.closePath();g.fill();g.stroke();g.font="13px system-ui";g.fillStyle="#a9bed0";g.fillText("NACA "+code+" · normalized chord",X(0),h-17)}
let polar=[];
function performance(){
 if(!$("performance").classList.contains("active"))return;
 let U=pos("pu"),r=pos("prho"),span=pos("span"),S=pos("area"),e=clamp(pos("eff"),.1,1),a=num("pa"),d=num("delta"),code=$("foil").value,flap=$("flap").value,ar=$("pmode").value==="aircraft"?span*span/S:null,c=S/span,Re=r*U*c/1.81e-5,q=.5*r*U*U;
 $("deltaValue").textContent=d+"°";$("paValue").textContent=a+"°";$("nasalink").href=nasa[code];polar=[];for(let x=-20;x<=30;x++)polar.push({a:x,...coeff(x,code,flap,d,Re,ar,e)});
 let at=coeff(a,code,flap,d,Re,ar,e),weight=(Math.max(0,num("mass"))+Math.max(0,num("payload")))*9.80665;
 const metrics=[["Lift coefficient",fmt(at.cl)],["Drag coefficient",fmt(at.cd)],["Lift / drag",fmt(at.ld,1)],["Lift",fmt(q*S*at.cl/1000,2)+" kN"],["Drag",fmt(q*S*at.cd/1000,2)+" kN"],["Reynolds number",fmt(Re/1e6,2)+" M"],["Mean chord",fmt(c,2)+" m"],["Aspect ratio",ar?fmt(ar,2):"2D"],["Weight",fmt(weight/1000,2)+" kN"],["Thrust − drag",fmt((num("thrust")-q*S*at.cd)/1000,2)+" kN"]];
 $("pmetrics").innerHTML=metrics.map(([a,b])=>'<div class="metric"><small>'+a+'</small><strong>'+b+'</strong></div>').join("");
 plot("clChart",polar,"cl",a,"#4be1d3");plot("cdChart",polar,"cd",a,"#ffb675");plot("ldChart",polar,"ld",a,"#77baff");drawFoil(code,d,flap)
}
$("performance").querySelectorAll("input,select").forEach(x=>x.addEventListener("input",performance));
$("csv").addEventListener("click",()=>{let url=URL.createObjectURL(new Blob(["alpha_deg,cl,cd,ld\n"+polar.map(d=>[d.a,d.cl,d.cd,d.ld].join(",")).join("\n")],{type:"text/csv"}));let a=document.createElement("a");a.href=url;a.download="aerolab_polars.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)});
let ep=[1.4,.8];
function elementary(x,y){
 let model=$("flowModel").value,U=num("eu"),Q=num("eq"),G=num("eg"),K=num("ek"),r2=x*x+y*y,phi=0,psi=0,u=0,v=0,th=Math.atan2(y,x),k=1/(2*Math.PI),circle=model==="Uniform + doublet";
 if(r2<.014||(circle&&U*K>0&&r2<K*k/U))return null;
 if(model==="Uniform"||model==="Superposition"||circle){phi+=U*x;psi+=U*y;u+=U}
 if(model==="Point source"||model==="Point sink"||model==="Superposition"){let q=(model==="Point sink"?-Math.abs(Q):Q)*k;phi+=q*.5*Math.log(r2);psi+=q*th;u+=q*x/r2;v+=q*y/r2}
 if(model==="Free vortex"||model==="Superposition"){let g=G*k;phi+=g*th;psi-=g*.5*Math.log(r2);u-=g*y/r2;v+=g*x/r2}
 if(model==="Doublet"||model==="Superposition"||circle){let d=K*k;phi+=d*x/r2;psi-=d*y/r2;u+=d*(y*y-x*x)/(r2*r2);v-=2*d*x*y/(r2*r2)}
 return {phi,psi,u,v}
}
function drawElementary(){
 if(!$("elementary").classList.contains("active"))return;let {g,w,h,c}=graphCanvas("elementCanvas"),r=3.5,ratio=w/h,xr=r*Math.max(1,ratio),yr=r*Math.max(1,1/ratio),X=x=>(x+xr)/(2*xr)*w,Y=y=>(yr-y)/(2*yr)*h;
 const N=81,arr=[],fields=["psi","phi"].filter(k=>$("emode").value==="Both"||$("emode").value===(k==="psi"?"Stream function":"Velocity potential"));
 for(let j=0;j<N;j++){arr[j]=[];for(let i=0;i<N;i++)arr[j][i]=elementary(-xr+2*xr*i/(N-1),yr-2*yr*j/(N-1))}
 g.fillStyle="#0b1828";g.fillRect(0,0,w,h);g.strokeStyle="#2b4357";g.beginPath();g.moveTo(0,Y(0));g.lineTo(w,Y(0));g.moveTo(X(0),0);g.lineTo(X(0),h);g.stroke();
 for(const k of fields){let vals=arr.flat().filter(Boolean).map(q=>q[k]).sort((a,b)=>a-b),lo=vals[Math.floor(vals.length*.05)],hi=vals[Math.floor(vals.length*.95)];if(!Number.isFinite(lo+hi)||hi-lo<1e-8)continue;
  g.strokeStyle=k==="psi"?"#53c8e6":"#e8a36e";g.lineWidth=1.15;for(let l=0;l<22;l++){let level=lo+(hi-lo)*l/21;g.beginPath();for(let j=0;j<N-1;j++)for(let i=0;i<N-1;i++){let corners=[arr[j][i],arr[j][i+1],arr[j+1][i+1],arr[j+1][i]],xy=[[i,j],[i+1,j],[i+1,j+1],[i,j+1]];if(corners.some(q=>!q))continue;let pts=[];for(let a=0;a<4;a++){let b=(a+1)%4,v0=corners[a][k],v1=corners[b][k];if((v0<level)!==(v1<level)){let t=(level-v0)/(v1-v0),p=mix(xy[a],xy[b],t);pts.push([p[0]*w/(N-1),p[1]*h/(N-1)])}}for(let a=0;a+1<pts.length;a+=2){g.moveTo(...pts[a]);g.lineTo(...pts[a+1])}}g.stroke()}
 }
 if($("flowModel").value==="Uniform + doublet"&&num("eu")*num("ek")>0){g.fillStyle="#293e51";g.strokeStyle="#91a9bb";g.beginPath();g.arc(X(0),Y(0),Math.sqrt(num("ek")/(2*Math.PI*num("eu")))*w/(2*xr),0,Math.PI*2);g.fill();g.stroke()}
 g.fillStyle="#ffca7a";g.beginPath();g.arc(X(ep[0]),Y(ep[1]),5,0,2*Math.PI);g.fill();let q=elementary(...ep);
 data("eprobe",[["X / Y (m)",ep.map(x=>fmt(x,2)).join(", ")],...(q?[["Potential φ",fmt(q.phi)+" m²/s"],["Stream ψ",fmt(q.psi)+" m²/s"],["Vx",fmt(q.u)+" m/s"],["Vy",fmt(q.v)+" m/s"],["Speed",fmt(Math.hypot(q.u,q.v))+" m/s"],["Divergence / curl","0 outside singularities"]]:[["Point","Masked"]])]);
 c.onclick=e=>{let b=c.getBoundingClientRect();ep=[(e.clientX-b.left)/w*2*xr-xr,yr-(e.clientY-b.top)/h*2*yr];drawElementary()}
}
$("elementary").querySelectorAll("input,select").forEach(x=>x.addEventListener("input",drawElementary));
function tab(name){document.querySelectorAll(".page").forEach(x=>x.classList.toggle("active",x.id===name));document.querySelectorAll("[data-tab]").forEach(x=>x.classList.toggle("selected",x.dataset.tab===name));if(name==="performance")performance();if(name==="elementary")drawElementary()}
document.querySelectorAll("[data-tab]").forEach(x=>x.onclick=()=>tab(x.dataset.tab));document.querySelectorAll("[data-jump]").forEach(x=>x.onclick=()=>tab(x.dataset.jump));window.addEventListener("resize",()=>{performance();drawElementary()});
try{webGLInit();load();requestAnimationFrame(render)}catch(e){$("loader").textContent=e.message;console.error(e)}
