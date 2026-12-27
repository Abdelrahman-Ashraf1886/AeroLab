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
let mesh=null,flow=null,shape="aircraft",token=0,selectedPoint=null,pointResult=null,worker=null,activeCfg=null,requestId=0,solveTimer=null,running=true,elapsed=0,yaw=-2.24,pitch=.55,zoom=1,scale=1,last=0,drag=null,webGLok=false;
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
  const x=mesh.bodyPoints[k*3],y=mesh.bodyPoints[k*3+1],z=mesh.bodyPoints[k*3+2];let c=[.70,.79,.83];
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
let fixedP=[],fixedC=[],wakeP=[],wakeC=[];
function prepareLines(){fixedP=[];fixedC=[];wakeP=[];wakeC=[];if(!flow)return;for(const path of flow.paths)for(let j=1;j<path.t.length;j++)segment(fixedP,fixedC,path.p.slice((j-1)*3,j*3),path.p.slice(j*3,j*3+3),palette(path.s[j-1],speedColors),palette(path.s[j],speedColors));for(const path of flow.wake)for(let j=1;j<path.t.length;j++)segment(wakeP,wakeC,path.p.slice((j-1)*3,j*3),path.p.slice(j*3,j*3+3),[.83,.48,1]);softDirty=true}
function renderAxes(cam){const a=$("axisCanvas");a.hidden=!$("axesToggle").checked;if(a.hidden)return;if(a.width!==94||a.height!==94){a.width=94;a.height=94}const g=a.getContext("2d");g.clearRect(0,0,94,94);g.fillStyle="#081523b5";g.beginPath();g.arc(47,47,45,0,Math.PI*2);g.fill();g.lineWidth=2;g.font="bold 11px system-ui";g.textAlign="center";for(const [v,label,col] of [[[1,0,0],"X","#ff7777"],[[0,1,0],"Y","#7de79d"],[[0,0,1],"Z","#82baff"]].sort((a,b)=>dot(a[0],cam.eye)-dot(b[0],cam.eye))){let x=47+30*dot(v,cam.right),y=47-30*dot(v,cam.up);g.strokeStyle=g.fillStyle=col;g.beginPath();g.moveTo(47,47);g.lineTo(x,y);g.stroke();g.beginPath();g.arc(x,y,2.4,0,2*Math.PI);g.fill();g.fillText(label,x+6*Math.sign(x-47),y+5*Math.sign(y-47)-3)}}
function selectedGlyphs(){if(!selectedPoint)return [];let q=vadd(selectedPoint.p,vmul(selectedPoint.n,scale*.014));if(!pointResult)return [[q,[0,0,0],[1,.74,.24]]];let v=pointResult.velocity,s=scale*.17/Math.max(1,norm(v));return [[q,vmul(v,s),[1,.77,.25]],...[0,1,2].map((i)=>[q,[0,1,2].map(j=>i===j?v[i]*s:0),[[1,.38,.38],[.35,1,.53],[.36,.65,1]][i]])]}
function forceGlyphs(){let s=scale*.35,co=currentCoefficients(),sign=co?.cl<0?-1:1;return [[[-s,0,0],[0,0,s*sign],[.40,.95,.52],"Lift"],[[0,0,0],[s,0,0],[1,.54,.32],"Drag"],[[0,0,0],[0,0,-s],[1,.8,.36],"Payload weight"],[[0,0,-s*.2],[-s,0,0],[.38,.69,1],"Thrust"]]}
function arrow(p,c,start,vec,color){const end=vadd(start,vec),u=unit(vec),side=unit(cross(u,[0,0,1]));if(norm(side)<.1){side[0]=1;side[1]=0;side[2]=0}let k=norm(vec)*.20;segment(p,c,start,end,color);segment(p,c,end,vadd(vsub(end,vmul(u,k)),vmul(side,.48*k)),color);segment(p,c,end,vsub(vsub(end,vmul(u,k)),vmul(side,.48*k)),color)}
// Canvas software fallback: the analytic mesh is shaded and depth-rasterized.
// Cache the static geometry and streamline paths; redraw only moving particles per frame.
function softRender(t,cam){
 const w=canvas.width,h=canvas.height,rat=w/canvas.clientWidth,skey=[yaw,pitch,zoom,w,h,$("flowToggle").checked,shape,flow.alpha,$("vortexToggle").checked].join("/");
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
   if($("vortexToggle").checked)for(let i=0;i<wakeP.length;i+=6)line(g,z,wakeP.slice(i,i+3),wakeP.slice(i+3,i+6),wakeC.slice(i,i+3),.92,1.55);softCache={img,z,key:skey};softDirty=false
 }
 const g=soft,z=softCache.z;g.clearRect(0,0,w,h);g.drawImage(softCache.img,0,0);
 if($("flowToggle").checked){for(let j=0;j<flow.paths.length;j++){const p=flow.paths[j],T=p.t.at(-1);for(let k=0;k<3;k++){
   let a=(elapsed+(k/3+(j*.61803398875)%1)*T)%T,b=Math.max(a-T*.035,0),q=pathPosition(p,a),p0=pathPosition(p,b);
   line(g,z,p0,q,[.74,1,1],.92,1.8);let xy=projectPx(q);if(visible(z,xy)){g.fillStyle="#e1ffff";g.beginPath();g.arc(xy[0],xy[1],1.15*rat,0,Math.PI*2);g.fill()}
 }}}
 function softArrow(st,v,c){let p=[],cols=[];arrow(p,cols,st,v,c);for(let i=0;i<p.length;i+=6)line(g,z,p.slice(i,i+3),p.slice(i+3,i+6),c,1,1.6)}
 if($("velToggle").checked)for(let j=0;j<mesh.panels;j+=Math.max(1,Math.floor(mesh.panels/75))){let i=j*3,n=mesh.panelNormals.slice(i,i+3),st=vadd(mesh.centers.slice(i,i+3),vmul(n,scale*.025));softArrow(st,vmul(flow.vel.slice(i,i+3),scale*.13),[.35,.90,.84])}
 if($("vortexToggle").checked)for(let j=0;j<flow.wake.length;j++){let path=flow.wake[j],T=path.t.at(-1),a=(elapsed+j*T/6)%T;line(g,z,pathPosition(path,Math.max(0,a-T*.05)),pathPosition(path,a),[.95,.72,1],1,2.2)}
 if(selectedPoint){let glyphs=selectedGlyphs();for(const [q,v,c] of glyphs)if(norm(v)>1e-9)softArrow(q,v,c);let xy=projectPx(glyphs[0][0]);g.fillStyle="#ffca60";g.beginPath();g.arc(xy[0],xy[1],4*rat,0,Math.PI*2);g.fill()}
 if($("forceToggle").checked&&(shape==="aircraft"||shape==="wing")){let forces=forceGlyphs(),html="";
   for(const [st,v,col,label] of forces){softArrow(st,v,col);let pr=project(vadd(st,v),cam);html+='<span class="force-tag" style="left:'+pr[0]+'px;top:'+pr[1]+'px;color:'+rgb(col)+'">'+label+'</span>'}$("forceLabels").innerHTML=html
 }else if($("forceLabels").innerHTML)$("forceLabels").innerHTML="";
}
function render(t){
 requestAnimationFrame(render);if(!webGLok||!mesh||!flow||!$("tunnel").classList.contains("active")){last=t;return}
 const dt=Math.min(.10,Math.max(0,(t-last)/1000));last=t;if(running)elapsed+=dt*num("rate")*num("speed");
 resize();renderAxes(camera());if(!gl){softRender(t,camera());return}gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);const cam=camera();gl.useProgram(program);gl.uniformMatrix4fv(locM,false,cam.m);gl.uniform1i(locLit,1);gl.uniform1f(locAlpha,1);gl.uniform1f(locPoint,1);
 gl.bindVertexArray(vao);gl.drawElements(gl.TRIANGLES,mesh.tri.length,gl.UNSIGNED_INT,0);gl.bindVertexArray(null);
 if($("flowToggle").checked){
  gl.depthMask(false);drawLines(fixedP,fixedC,.38);
  let p=[],c=[],pp=[],cc=[];
  for(let j=0;j<flow.paths.length;j++){let path=flow.paths[j],T=path.t.at(-1);for(let k=0;k<3;k++){let a=(elapsed+(k/3+(j*.61803398875)%1)*T)%T;let b=Math.max(a-T*.033,0);let point=pathPosition(path,a);segment(p,c,pathPosition(path,b),point,[.28,.70,.74],[.88,1,1]);pp.push(...point);cc.push(.86,1,1)}}
  drawLines(p,c,.91);drawLines(pp,cc,.95,gl.POINTS,2.1*Math.min(devicePixelRatio,2));gl.depthMask(true)
 }
 if($("velToggle").checked){let p=[],c=[];for(let j=0;j<mesh.panels;j+=Math.max(1,Math.floor(mesh.panels/75))){let i=j*3,st=mesh.centers.slice(i,i+3),normal=mesh.panelNormals.slice(i,i+3);st=vadd(st,vmul(normal,scale*.025));arrow(p,c,st,vmul(flow.vel.slice(i,i+3),scale*.13),[.35,.90,.84])}drawLines(p,c,.85)}
 if($("vortexToggle").checked){gl.depthMask(false);drawLines(wakeP,wakeC,.90);let p=[],c=[];for(let j=0;j<flow.wake.length;j++){let path=flow.wake[j],T=path.t.at(-1),a=(elapsed+j*T/6)%T;segment(p,c,pathPosition(path,Math.max(0,a-T*.05)),pathPosition(path,a),[.95,.72,1])}drawLines(p,c,1);gl.depthMask(true)}
 if(selectedPoint){let a=[],c=[],glyphs=selectedGlyphs();for(const [q,v,col] of glyphs)if(norm(v)>1e-9)arrow(a,c,q,v,col);drawLines(a,c,1);drawLines(glyphs[0][0],[1,.78,.28],1,gl.POINTS,7*Math.min(devicePixelRatio,2))}
 if($("forceToggle").checked&&(shape==="aircraft"||shape==="wing")){
  let p=[],c=[],forces=forceGlyphs(),html="";
  for(const [st,v,col,label] of forces){const z=vadd(st,v);arrow(p,c,st,v,col);let pr=project(z,cam);html+='<span class="force-tag" style="left:'+pr[0]+'px;top:'+pr[1]+'px;color:rgb('+col.map(v=>Math.round(v*255)).join(",")+')">'+label+'</span>'}drawLines(p,c,1);$("forceLabels").innerHTML=html
 }else if($("forceLabels").innerHTML)$("forceLabels").innerHTML="";
}
function setCamera(name){yaw=-2.24;pitch=.55;if(name==="Top"){yaw=-Math.PI/2;pitch=1.565}if(name==="Side"){yaw=-Math.PI/2;pitch=.02}if(name==="Front"){yaw=Math.PI;pitch=.02}if(name==="Rear"){yaw=0;pitch=.02}zoom=1}
canvas.addEventListener("pointerdown",e=>{drag={x:e.clientX,y:e.clientY,ox:yaw,op:pitch,moved:false};canvas.setPointerCapture(e.pointerId)});
canvas.addEventListener("pointermove",e=>{if(!drag)return;if(Math.hypot(e.clientX-drag.x,e.clientY-drag.y)>4){drag.moved=true;yaw=drag.ox-(e.clientX-drag.x)*.009;pitch=clamp(drag.op+(e.clientY-drag.y)*.009,-1.56,1.56)}});
function pickSurface(x,y){const cam=camera(),points=[],P=mesh.points,N=mesh.normals;for(let i=0;i<P.length;i+=3)points.push(project(P.slice(i,i+3),cam));let max=-Infinity,best=null;for(let i=0;i<mesh.tri.length;i+=3){let ids=mesh.tri.slice(i,i+3),[a,b,c]=ids.map(j=>points[j]),det=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);if(Math.abs(det)<1e-8)continue;let u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/det,v=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/det,w=1-u-v;if(Math.min(u,v,w)<-1e-6)continue;let d=u*a[2]+v*b[2]+w*c[2];if(d<=max)continue;max=d;let interp=arr=>[0,1,2].map(k=>u*arr[ids[0]*3+k]+v*arr[ids[1]*3+k]+w*arr[ids[2]*3+k]);best={p:interp(P),n:unit(interp(N))}}return best}
canvas.addEventListener("pointerup",e=>{if(drag&&!drag.moved&&mesh&&worker){let r=canvas.getBoundingClientRect(),point=pickSurface(e.clientX-r.left,e.clientY-r.top);if(point){selectedPoint=point;pointResult=null;clearWindMath();$("pointTap").hidden=false;$("pointContent").textContent="Calculating vector field…";worker.postMessage({type:"probe",token,request:++requestId,p:point.p,n:point.n})}}drag=null});
canvas.addEventListener("pointercancel",()=>{drag=null});canvas.addEventListener("wheel",e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.5,3)},{passive:false});
const isWing=s=>s==="aircraft"||s==="wing", safe=(id,a,b)=>clamp(num(id,a),a,b);
const numberValid=ids=>ids.every(id=>$(id).value!==""&&Number.isFinite(Number($(id).value))&&!$(id).validity.rangeUnderflow&&!$(id).validity.rangeOverflow);
const coeff=AeroPhysics.coefficients;
function syncArea(changed,span,chord,area){if(changed===area)$(chord).value=+(pos(area)/pos(span)).toFixed(5);else $(area).value=+(pos(span)*pos(chord)).toFixed(5)}
function readConfig(){return {shape:$("shape").value,size:safe("bodySize",.1,200),span:safe("tSpan",.2,100),chord:safe("tChord",.05,30),alpha:safe("angle",-89,89),code:$("tFoil").value,rho:safe("rho",.1,3),U:safe("speed",.1,300),vortex:$("vortexToggle").checked}}
function stallAlert(id,co,a){const x=$(id);x.hidden=!co?.stall;if(!x.hidden)x.textContent="⚠ STALL — "+fmt(a,1)+"° exceeds the estimated "+fmt(a>=co.stallHigh?co.stallHigh:co.stallLow,1)+"° limit. Inviscid flow is still displayed."}
function currentCoefficients(){if(!activeCfg||!isWing(shape))return null;const c=activeCfg;return coeff(c.alpha,c.code,pos("rho")*pos("speed")*c.chord/1.81e-5,c.span/c.chord)}
function metrics(id,rows){$(id).innerHTML=rows.map(([a,b])=>'<div class="metric"><small>'+a+'</small><strong>'+b+'</strong></div>').join("")}
function clearPoint(){selectedPoint=null;pointResult=null;clearWindMath();$("pointTap").hidden=true;$("reopenPoint").hidden=true;$("probe").textContent="Click any visible surface point."}
function showProbe(){if(!pointResult)return;const q=pointResult,U=activeCfg.U,v=vmul(q.velocity,U),sp=norm(v),dir=unit(v),flux=q.exact?null:dot(v,q.normal),az=Math.atan2(v[1],v[0])/deg,el=Math.atan2(v[2],Math.hypot(v[0],v[1]))/deg;
 renderWindMath(q,U);if(q.exact){const rows=[["Exact XYZ (m)",q.position.map(x=>fmt(x,6)).join(", ")],["Velocity XYZ (m/s)",v.map(x=>fmt(x,6)).join(", ")],["Speed",fmt(sp,6)+" m/s"],["Unit direction",sp>1e-10?dir.map(x=>fmt(x,6)).join(", "):"Undefined"],["∇ · V",fmt(q.div*U,6)+" s⁻¹"],["∇ × V",vmul(q.curl,U).map(x=>fmt(x,6)).join(", ")],["Cp",fmt(1-dot(q.velocity,q.velocity),6)]];data("probe",rows);data("pointContent",rows);appendPointMath();return}
 const rows=[["Surface XYZ (m)",q.position.map(x=>fmt(x,3)).join(", ")],["Velocity (m/s)",v.map(x=>fmt(x,3)).join(", ")],["Speed",fmt(sp,3)+" m/s"],["Unit direction",dir.map(x=>fmt(x,3)).join(", ")],["Azimuth / elevation",fmt(az,1)+"° / "+fmt(el,1)+"°"],["V · n",fmt(flux,4)+" m/s"],["ρV · n",fmt(activeCfg.rho*flux,4)+" kg/m²/s"],["∇ · V",fmt(q.div*U,4)+" s⁻¹"],["∇ × V (s⁻¹)",vmul(q.curl,U).map(x=>fmt(x,3)).join(", ")],["Cp",fmt(1-dot(q.velocity,q.velocity))]];
 data("probe",rows);$("pointContent").innerHTML='<p>Surface coordinate (m)</p><div class="point-field">'+q.position.map((x,i)=>'<div><small>'+"XYZ"[i]+'</small><strong>'+fmt(x,3)+'</strong></div>').join("")+'</div><p>Velocity components (m/s)</p><div class="point-field">'+v.map((x,i)=>'<div><small>V'+"xyz"[i]+'</small><strong>'+fmt(x,3)+'</strong></div>').join("")+'</div><div class="data-list">'+rows.slice(2,5).map(([a,b])=>'<div class="datum"><span>'+a+'</span><b>'+b+'</b></div>').join("")+'</div><p>Sampled '+fmt(q.offset,3)+' m outward from surface.</p>'; appendPointMath();$("reopenPoint").hidden=!$("pointTap").hidden
}
$("closePoint").onclick=()=>{$("pointTap").hidden=true;$("reopenPoint").hidden=false};$("reopenPoint").onclick=()=>{$("pointTap").hidden=false;$("reopenPoint").hidden=true};
async function load(){
 clearTimeout(solveTimer);if(!numberValid(["speed","angle","rho","bodySize","tSpan","tChord"]))return;
 const cfg=readConfig(),my=++token; if(worker)worker.terminate();worker=null;clearPoint();$("loader").classList.remove("hidden");$("loader").textContent="Preparing geometry…";$("liveText").textContent="Solving";$("sceneTitle").textContent=names[cfg.shape];$("tnasa").href=nasa[cfg.code];$("stallTunnel").hidden=true;
 try{const [base,solver]=await Promise.all([getFile(cfg.shape+"-mesh.json.gz"),getFile(cfg.shape+"-solver-v3.json.gz")]);if(my!==token)return;worker=new Worker("worker-v4.js?v=4.3");
 worker.onmessage=e=>{let m=e.data;if(m.token!==token)return;if(m.type==="progress")$("loader").textContent=m.message;else if(m.type==="error"){$("loader").textContent=m.message;$("liveText").textContent="Unable to solve"}else if(m.type==="result"){let change=!mesh||shape!==cfg.shape;mesh=m.mesh;flow=m.flow;shape=cfg.shape;activeCfg=cfg;scale=Math.max(...mesh.bounds);if(change)setCamera($("camera").value);elapsed=0;prepareLines();uploadMesh();refreshReadouts();$("loader").classList.add("hidden");$("liveText").textContent=running?"LIVE · steady field":"PAUSED"}else if(m.type==="probe"&&m.request===requestId){pointResult=m.result;showProbe()}else if(m.type==="exact"&&m.request===requestId){if(m.error){clearPoint();$("probe").textContent=m.error}else{selectedPoint={p:m.result.position,n:[0,0,0]};pointResult=m.result;showProbe();$("pointTap").hidden=false}}};
 worker.onerror=e=>{$("loader").textContent=e.message||"Worker failed";$("liveText").textContent="Unable to solve"};worker.postMessage({type:"solve",token:my,base,solver,cfg});
 }catch(e){if(my!==token)return;$("loader").textContent=e.message;$("liveText").textContent="Unavailable";console.error(e)}
}
function refreshReadouts(){const U=safe("speed",.1,300),r=safe("rho",.1,2);$("metricU").innerHTML=fmt(U,1)+" <em>m/s</em>";$("metricMach").textContent=fmt(U/343);if(!mesh||!flow)return;
 $("metricPanels").textContent=mesh.panels.toLocaleString();$("metricTraces").textContent=flow.paths.length;$("vortexLegend").hidden=!isWing(shape)||!$("vortexToggle").checked||!flow.wake.length;
 data("geometry",[[shape==="aircraft"?"Fuselage length":"Body size",fmt(mesh.size,2)+" m"],...(isWing(shape)?[["NACA",activeCfg.code],["Wing span",fmt(mesh.span,2)+" m"],["Mean chord",fmt(mesh.chord,2)+" m"],["Wing area",fmt(mesh.span*mesh.chord,2)+" m²"]]:[]),["Rendered triangles",mesh.triangles.toLocaleString()]]);
 data("solver",[["Max normal residual",fmt(flow.bc*U,4)+" m/s"],["Net source",fmt(flow.sourceNet*U,5)+" m³/s"],["Vortex Γ",fmt(flow.gamma*U,3)+" m²/s"],["Mach regime",U/343>.3?"Above incompressible limit":"Incompressible"]]);
 showProbe();let co=currentCoefficients();stallAlert("stallTunnel",co,activeCfg.alpha);
 if(co){let S=mesh.span*mesh.chord,q=.5*r*U*U;data("forceReadings",[["Cₗ",fmt(co.cl)],["Cᴅ",fmt(co.cd)],["L/D",fmt(co.ld,1)],["Lift",fmt(q*S*co.cl,0)+" N"],["Drag",fmt(q*S*co.cd,0)+" N"],["Payload weight",fmt(Math.max(0,num("tPayload"))*9.80665,0)+" N"],["Thrust",fmt(Math.max(0,num("tThrust")),0)+" N"],["Estimated stall range",fmt(co.stallLow,1)+"° to "+fmt(co.stallHigh,1)+"°"]])}else data("forceReadings",[["Force estimate","Aircraft / wing only"]]);
}
function scheduleSolve(){clearTimeout(solveTimer);solveTimer=setTimeout(load,300)}
function angleControls(input,slider,callback){$(input).oninput=()=>{if($(input).value!=="")$(slider).value=$(input).value;callback()};$(slider).oninput=()=>{$(input).value=$(slider).value;callback()}}
angleControls("angle","angleSlider",scheduleSolve);
const sizes={aircraft:8,wing:2,sphere:2,cube:2,cylinder:2,ellipsoid:2};let lastShape="aircraft";
$("shape").onchange=()=>{sizes[lastShape]=pos("bodySize");lastShape=$("shape").value;$("bodySize").value=sizes[lastShape];$("sizeCaption").textContent=lastShape==="aircraft"?"Fuselage length (m)":"Body size (m)";$("sizeLabel").hidden=lastShape==="wing";$("wingControls").hidden=!isWing(lastShape);$("vortexToggle").disabled=!isWing(lastShape);load()};
["bodySize","tFoil","vortexToggle"].forEach(id=>$(id).addEventListener("input",scheduleSolve));
["tSpan","tChord","tArea"].forEach(id=>$(id).addEventListener("input",()=>{if($(id).value!==""){syncArea(id,"tSpan","tChord","tArea");scheduleSolve()}}));
["speed","rho"].forEach(id=>$(id).addEventListener("input",()=>{refreshReadouts();if(isWing($("shape").value))scheduleSolve();else if(activeCfg){activeCfg.U=safe("speed",.1,300);activeCfg.rho=safe("rho",.1,3);showProbe()}}));["tPayload","tThrust"].forEach(id=>$(id).addEventListener("input",refreshReadouts));
$("solveNow").onclick=load;$("surface").onchange=colorMesh;$("play").onclick=()=>{running=!running;$("play").textContent=running?"Ⅱ Pause flow":"▶ Play flow";$("liveText").textContent=running?"LIVE · steady field":"PAUSED"};$("camera").onchange=()=>setCamera($("camera").value);$("reset").onclick=()=>{$("camera").value="Perspective";setCamera("Perspective")};

function graphCanvas(id){const c=$(id),w=Math.max(200,c.clientWidth),h=Math.max(150,c.clientHeight),d=Math.min(devicePixelRatio,2);c.width=w*d;c.height=h*d;let g=c.getContext("2d");g.scale(d,d);return {g,w,h,c}}
let referencePolar=[];
function plot(id,arr,key,a0,color){
 const {g,w,h}=graphCanvas(id),m={l:47,r:20,t:17,b:40},x0=Math.min(-20,Math.floor(a0/10)*10),x1=Math.max(30,Math.ceil(a0/10)*10),v=arr.map(d=>d[key]).concat(referencePolar.filter(d=>d.a>=x0&&d.a<=x1).map(d=>d[key])),lo=Math.min(0,...v),hi=Math.max(0,...v),pad=Math.max(.005,(hi-lo)*.12),y0=lo-pad,y1=hi+pad,X=x=>m.l+(x-x0)/(x1-x0)*(w-m.l-m.r),Y=y=>h-m.b-(y-y0)/(y1-y0)*(h-m.t-m.b);
 g.font="11px system-ui";g.fillStyle="#93aabe";g.strokeStyle="#263b50";g.lineWidth=1;g.textAlign="right";
 for(let i=0;i<=4;i++){let y=y0+(y1-y0)*i/4;g.beginPath();g.moveTo(m.l,Y(y));g.lineTo(w-m.r,Y(y));g.stroke();g.fillText(fmt(y,key==="cd"?2:1),m.l-7,Y(y)+4)}
 g.textAlign="center";for(let i=x0;i<=x1;i+=10){g.beginPath();g.moveTo(X(i),m.t);g.lineTo(X(i),h-m.b);g.stroke();g.fillText(i+"°",X(i),h-m.b+16)}g.fillText("Angle of attack",w/2,h-6);
 g.strokeStyle=color;g.lineWidth=2.5;g.beginPath();arr.forEach((d,i)=>{if(i)g.lineTo(X(d.a),Y(d[key]));else g.moveTo(X(d.a),Y(d[key]))});g.stroke();
 if(referencePolar.length){g.fillStyle="#fff4a6";for(let d of referencePolar.filter(d=>d.a>=x0&&d.a<=x1)){g.beginPath();g.arc(X(d.a),Y(d[key]),3,0,2*Math.PI);g.fill()}g.font="10px system-ui";g.textAlign="right";g.fillText("● Imported reference",w-20,11)}
 let at=arr.find(d=>d.a===a0);if(at){g.strokeStyle="#edf6f6";g.setLineDash([4,4]);g.beginPath();g.moveTo(X(a0),m.t);g.lineTo(X(a0),h-m.b);g.stroke();g.setLineDash([]);g.fillStyle=color;g.beginPath();g.arc(X(a0),Y(at[key]),5,0,Math.PI*2);g.fill();g.fillStyle="#eef7fa";g.textAlign=X(a0)>w*.7?"right":"left";g.fillText(fmt(at[key],3),X(a0)+(X(a0)>w*.7?-8:8),Y(at[key])-8)}
}
function drawFoil(code,a){const {g,w,h}=graphCanvas("foilChart"),s=Math.min(w*.68,h*.95),X=x=>w*.31+x*s,Y=y=>h*.43-y*s;g.strokeStyle="#395368";g.setLineDash([5,5]);g.beginPath();g.moveTo(X(-.4),Y(0));g.lineTo(X(.95),Y(0));g.stroke();g.setLineDash([]);let poly=AeroPhysics.foil(code).poly.map(([x,z])=>AeroPhysics.pitch([x-.25,0,z],a));g.fillStyle="#4be1d329";g.strokeStyle="#5de7dc";g.lineWidth=2;g.beginPath();poly.forEach(([x,y,z],i)=>i?g.lineTo(X(x),Y(z)):g.moveTo(X(x),Y(z)));g.closePath();g.fill();g.stroke();g.font="12px system-ui";g.fillStyle="#a9bed0";g.fillText("NACA "+code+" · body "+fmt(a,1)+"°",w*.08,h-12)}
let polar=[];
function performance(){if(!$("performance").classList.contains("active")||!numberValid(["pu","prho","span","area","pChord","pa"]))return;
 let U=pos("pu"),r=pos("prho"),span=pos("span"),S=pos("area"),a=safe("pa",-89,89),code=$("foil").value,ar=$("pmode").value==="aircraft"?span*span/S:null,c=S/span,Re=r*U*c/1.81e-5,q=.5*r*U*U;
 $("nasalink").href=nasa[code];polar=[];for(let x=Math.min(-20,Math.floor(a/10)*10);x<=Math.max(30,Math.ceil(a/10)*10);x++)polar.push({a:x,...coeff(x,code,Re,ar)});
 let at=coeff(a,code,Re,ar);if(!Number.isInteger(a)){polar.push({a,...at});polar.sort((a,b)=>a.a-b.a)}stallAlert("stallPerf",at,a);
 metrics("pmetrics",[["Lift coefficient",fmt(at.cl)],["Drag coefficient",fmt(at.cd)],["Lift / drag",fmt(at.ld,1)],["Lift",fmt(q*S*at.cl/1000,2)+" kN"],["Drag",fmt(q*S*at.cd/1000,2)+" kN"],["Reynolds number",fmt(Re/1e6,2)+" M"],["Mean chord",fmt(c,2)+" m"],["Aspect ratio",ar?fmt(ar,2):"2D"],["Payload weight",fmt(Math.max(0,num("payload"))*9.80665/1000,2)+" kN"],["Thrust − drag",fmt((num("thrust")-q*S*at.cd)/1000,2)+" kN"]]);
 performanceMath(U,r,span,S,a,Re,ar,at);plot("clChart",polar,"cl",a,"#4be1d3");plot("cdChart",polar,"cd",a,"#ffb675");plot("ldChart",polar,"ld",a,"#77baff");drawFoil(code,a)}
$("performance").querySelectorAll("input,select").forEach(x=>x.addEventListener("input",()=>{if(["span","area","pChord"].includes(x.id)&&x.value!=="")syncArea(x.id,"span","pChord","area");performance()}));

$("csv").addEventListener("click",()=>{let url=URL.createObjectURL(new Blob(["alpha_deg,cl,cd,ld\n"+polar.map(d=>[d.a,d.cl,d.cd,d.ld].join(",")).join("\n")],{type:"text/csv"}));let a=document.createElement("a");a.href=url;a.download="aerolab_polars.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)});
function traceContour(g,segs){const k=p=>p.map(x=>Math.round(x*1000)).join(","),adj=new Map();for(let i=0;i<segs.length;i++)for(let j=0;j<2;j++){let key=k(segs[i][j]);if(!adj.has(key))adj.set(key,[]);adj.get(key).push([i,j])}const used=new Set();function walk(i,j){g.moveTo(...segs[i][j]);for(;;){used.add(i);let q=segs[i][1-j];g.lineTo(...q);let n=adj.get(k(q))?.find(([ix])=>!used.has(ix));if(!n)break;[i,j]=n}}for(const v of adj.values())if(v.length===1&&!used.has(v[0][0]))walk(...v[0]);for(let i=0;i<segs.length;i++)if(!used.has(i))walk(i,0)}
let ep=[1.4,.8];
function elementary(x,y){
 let model=$("flowModel").value,U=num("eu"),Q=num("eq"),G=num("eg"),K=num("ek"),r2=x*x+y*y,phi=0,psi=0,u=0,v=0,th=Math.atan2(y,x),k=1/(2*Math.PI),circle=model==="Uniform + doublet";
 if((model!=="Uniform"&&r2<.014)||(circle&&U*K>0&&r2<K*k/U))return null;
 if(model==="Uniform"||model==="Superposition"||circle){phi+=U*x;psi+=U*y;u+=U}
 if(model==="Point source"||model==="Point sink"||model==="Superposition"){let q=(model==="Point sink"?-Math.abs(Q):model==="Point source"?Math.abs(Q):Q)*k;phi+=q*.5*Math.log(r2);psi+=q*th;u+=q*x/r2;v+=q*y/r2}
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
  g.strokeStyle=k==="psi"?"#53c8e6":"#e8a36e";g.lineWidth=1.45;g.setLineDash(k==="psi"?[2,5]:[]);for(let l=0;l<22;l++){let level=lo+(hi-lo)*l/21;g.beginPath();let segs=[];for(let j=0;j<N-1;j++)for(let i=0;i<N-1;i++){let corners=[arr[j][i],arr[j][i+1],arr[j+1][i+1],arr[j+1][i]],xy=[[i,j],[i+1,j],[i+1,j+1],[i,j+1]];if(corners.some(q=>!q))continue;let pts=[];for(let a=0;a<4;a++){let b=(a+1)%4,v0=corners[a][k],v1=corners[b][k];if((v0<level)!==(v1<level)){let t=(level-v0)/(v1-v0),p=mix(xy[a],xy[b],t);pts.push([p[0]*w/(N-1),p[1]*h/(N-1)])}}for(let a=0;a+1<pts.length;a+=2){segs.push([pts[a],pts[a+1]])}}traceContour(g,segs);g.stroke()}
 }
 g.setLineDash([]);if($("flowModel").value==="Uniform + doublet"&&num("eu")*num("ek")>0){g.fillStyle="#293e51";g.strokeStyle="#91a9bb";g.beginPath();g.arc(X(0),Y(0),Math.sqrt(num("ek")/(2*Math.PI*num("eu")))*w/(2*xr),0,Math.PI*2);g.fill();g.stroke()}
 g.fillStyle="#ffca7a";g.beginPath();g.arc(X(ep[0]),Y(ep[1]),5,0,2*Math.PI);g.fill();let q=elementary(...ep);
 data("eprobe",[["X / Y (m)",ep.map(x=>fmt(x,2)).join(", ")],...(q?[["Potential φ",fmt(q.phi)+" m²/s"],["Stream ψ",fmt(q.psi)+" m²/s"],["Vx",fmt(q.u)+" m/s"],["Vy",fmt(q.v)+" m/s"],["Speed",fmt(Math.hypot(q.u,q.v))+" m/s"],["Divergence / curl","0 outside singularities"]]:[["Point","Masked"]])]);
 elementMath(q);c.onclick=e=>{let b=c.getBoundingClientRect();ep=[(e.clientX-b.left)/w*2*xr-xr,yr-(e.clientY-b.top)/h*2*yr];drawElementary()}
}
$("elementary").querySelectorAll("input,select").forEach(x=>x.addEventListener("input",drawElementary));
let sectionSol=null,sectionCfg=null,sectionDirty=true,sectionCache=null,sectionTimer=null,sectionTime=0,sectionLast=0,sectionRunning=true,sectionPoint=null;
function sectionConfig(){return {code:$("sFoil").value,alpha:safe("sAngle",-89,89),chord:safe("sChord",.05,30),U:safe("sSpeed",.1,300),rho:safe("sRho",.1,3)}}
function solveSection(){clearTimeout(sectionTimer);if(!$("section").classList.contains("active")||!numberValid(["sAngle","sChord","sSpeed","sRho"]))return;try{sectionCfg=sectionConfig();let c=sectionCfg;sectionSol=AeroPhysics.solve2D(c);sectionPoint=null;$("sectionMath").textContent="Select a point to display the equations.";sectionTime=0;sectionDirty=true;$("sectionProbe").textContent="Click a fluid point or airfoil surface.";$("snasa").href=nasa[c.code];const Re=c.rho*c.U*c.chord/1.81e-5,co=coeff(c.alpha,c.code,Re,null);stallAlert("stallSection",co,c.alpha);metrics("sectionMetrics",[["Inviscid panel Cₗ",fmt(sectionSol.cl)],["Estimated Cₗ",fmt(co.cl)],["Circulation Γ",fmt(sectionSol.gamma*c.U,3)+" m²/s"],["Normal residual",fmt(sectionSol.bc*c.U,7)+" m/s"]]);drawSectionCp()}catch(e){$("sectionProbe").textContent=e.message}}
function scheduleSection(){clearTimeout(sectionTimer);sectionTimer=setTimeout(solveSection,250)}
angleControls("sAngle","sAngleSlider",scheduleSection);["sFoil","sChord","sSpeed","sRho"].forEach(id=>$(id).oninput=scheduleSection);$("sSolve").onclick=solveSection;["sStream","sVortex","sPressure"].forEach(id=>$(id).onchange=()=>sectionDirty=true);$("sPlay").onclick=()=>{sectionRunning=!sectionRunning;$("sPlay").textContent=sectionRunning?"Ⅱ Pause flow":"▶ Play flow"};
$("openSection").onclick=()=>{for(let [a,b] of [["tFoil","sFoil"],["angle","sAngle"],["tChord","sChord"],["speed","sSpeed"],["rho","sRho"]])$(b).value=$(a).value;$("sAngleSlider").value=$("sAngle").value;tab("section")};
function sectionTransform(w,h){const c=sectionCfg.chord,s=Math.min(w/3.5,h/2.45)/c;return {X:x=>w*.45+x*s,Y:z=>h*.5-z*s,un:(x,y)=>[(x-w*.45)/s,(h*.5-y)/s],s}}
function rgb(c){return "rgb("+c.map(x=>Math.round(x*255)).join(",")+")"}
function drawSectionStatic(w,h){const c=document.createElement("canvas");c.width=w;c.height=h;const g=c.getContext("2d"),{X,Y,s}=sectionTransform(w,h),sol=sectionSol,cf=sectionCfg;g.fillStyle="#0b1828";g.fillRect(0,0,w,h);g.lineWidth=1;g.strokeStyle="#284154";g.setLineDash([3,6]);g.beginPath();g.moveTo(0,Y(0));g.lineTo(w,Y(0));g.moveTo(X(0),0);g.lineTo(X(0),h);g.stroke();g.setLineDash([]);g.font="12px system-ui";g.fillStyle="#9dc2cd";g.fillText("+X  U∞ →",14,20);g.fillText("+Z ↑",X(0)+7,18);
 if($("sStream").checked){for(const path of sol.paths){for(let j=1;j<path.t.length;j++){g.strokeStyle=rgb(palette(path.s[j],speedColors));g.globalAlpha=.65;g.beginPath();g.moveTo(X(path.p[2*j-2]),Y(path.p[2*j-1]));g.lineTo(X(path.p[2*j]),Y(path.p[2*j+1]));g.stroke()}}g.globalAlpha=1}
 if($("sVortex").checked&&Math.abs(sol.gamma)>1e-6){let rad=.61*cf.chord*s,cx=X(.21*cf.chord),cy=Y(0),dir=sol.gamma<0?1:-1;g.strokeStyle="#ca8bff";g.lineWidth=2;g.setLineDash([5,5]);g.beginPath();g.arc(cx,cy,rad,.4,.4+dir*5.3,dir<0);g.stroke();g.setLineDash([]);let a=.4+dir*5.3,x=cx+rad*Math.cos(a),y=cy+rad*Math.sin(a),vx=dir*-Math.sin(a),vy=dir*Math.cos(a);g.beginPath();g.moveTo(x-10*vx+5*vy,y-10*vy-5*vx);g.lineTo(x,y);g.lineTo(x-10*vx-5*vy,y-10*vy+5*vx);g.stroke();g.fillStyle="#e1b7ff";g.fillText("Bound circulation",14,h-15)}
 g.fillStyle="#b9d0dc";g.strokeStyle="#ecf7ff";g.lineWidth=1.7;g.beginPath();sol.poly.forEach(([x,z],i)=>i?g.lineTo(X(x),Y(z)):g.moveTo(X(x),Y(z)));g.closePath();g.fill();g.stroke();
 if($("sPressure").checked){g.lineWidth=3.2;for(let i=0;i<sol.panels.length;i++){const p=sol.panels[i];g.strokeStyle=rgb(palette(sol.cp[i],cpColors));g.beginPath();g.moveTo(X(p.a[0]),Y(p.a[1]));g.lineTo(X(p.b[0]),Y(p.b[1]));g.stroke()}}
 return c}
function path2(path,t){let l=0,h=path.t.length-1;while(h-l>1){let m=(l+h)>>1;if(path.t[m]<=t)l=m;else h=m}return mix(path.p.slice(2*l,2*l+2),path.p.slice(2*h,2*h+2),clamp((t-path.t[l])/Math.max(1e-8,path.t[h]-path.t[l]),0,1))}
function renderSection(t){requestAnimationFrame(renderSection);let dt=Math.min(.08,(t-sectionLast)/1000);sectionLast=t;if(!sectionSol||!$("section").classList.contains("active"))return;let c=$("sectionCanvas"),w=Math.max(2,c.clientWidth),h=Math.max(2,c.clientHeight);if(sectionRunning)sectionTime+=dt*sectionCfg.U*.18;if(c.width!==w||c.height!==h){c.width=w;c.height=h;sectionDirty=true}if(sectionDirty||!sectionCache){sectionCache=drawSectionStatic(w,h);sectionDirty=false}let g=c.getContext("2d"),{X,Y}=sectionTransform(w,h);g.drawImage(sectionCache,0,0);
 if($("sStream").checked){g.fillStyle="#e2ffff";for(let i=0;i<sectionSol.paths.length;i++){const p=sectionSol.paths[i],T=p.t.at(-1);for(let j=0;j<3;j++){let q=path2(p,(sectionTime+(i*.173+j/3)*T)%T);g.beginPath();g.arc(X(q[0]),Y(q[1]),1.5,0,Math.PI*2);g.fill()}}}
 if(sectionPoint){let {p,v}=sectionPoint,x=X(p[0]),y=Y(p[1]),u=unit(v),xx=x+u[0]*33,yy=y-u[1]*33;g.fillStyle=g.strokeStyle="#ffce69";g.lineWidth=2;g.beginPath();g.moveTo(x,y);g.lineTo(xx,yy);g.stroke();g.beginPath();g.arc(x,y,4,0,2*Math.PI);g.fill();g.beginPath();g.moveTo(xx,yy);g.lineTo(xx-u[0]*9+u[1]*4,yy+u[1]*9+u[0]*4);g.lineTo(xx-u[0]*9-u[1]*4,yy+u[1]*9-u[0]*4);g.closePath();g.fill()}}
$("sectionCanvas").onclick=e=>{if(!sectionSol)return;const c=$("sectionCanvas"),r=c.getBoundingClientRect(),tr=sectionTransform(c.width,c.height),sol=sectionSol,cf=sectionCfg;let p=tr.un(e.clientX-r.left,e.clientY-r.top),q=null,best=Infinity,idx=-1;sol.panels.forEach((s,i)=>{let v=vsub(p,s.a),f=clamp(dot(v,s.t)/s.len,0,1),n=vadd(s.a,vmul(s.t,f*s.len)),d=norm(vsub(p,n));if(d<best){best=d;q=n;idx=i}});let v,note="Fluid point";if(sol.inside(p)||best<8/tr.s){p=q;v=vmul(sol.panels[idx].t,sol.vt[idx]);note="Surface (panel tangential velocity)"}else v=sol.field(p);sectionPoint={p,v};let U=cf.U,V=vmul(v,U);data("sectionProbe",[["Location",note],["X (m)",fmt(p[0],3)],["Z (m)",fmt(p[1],3)],["Vx",fmt(V[0],3)+" m/s"],["Vy","0 m/s (2D)"],["Vz",fmt(V[1],3)+" m/s"],["Speed",fmt(norm(V),3)+" m/s"],["Direction",fmt(Math.atan2(V[1],V[0])/deg,1)+"° from +X"],["Pressure Cp",fmt(1-dot(v,v))]]);sectionMath(p,v,note, note.startsWith("Surface")?idx:null)};
function drawSectionCp(){if(!sectionSol||!$("section").classList.contains("active"))return;const {g,w,h}=graphCanvas("sectionCp"),sol=sectionSol,cf=sectionCfg,m={l:54,r:22,t:20,b:37},cp=sol.cp,lo=Math.min(-1,...cp),hi=Math.max(1,...cp),X=x=>m.l+clamp(x,0,1)*(w-m.l-m.r),Y=y=>m.t+(y-lo)/(hi-lo)*(h-m.t-m.b);g.font="11px system-ui";g.fillStyle="#a9bed0";g.strokeStyle="#2d4358";g.textAlign="right";for(let i=0;i<=4;i++){let a=lo+(hi-lo)*i/4;g.beginPath();g.moveTo(m.l,Y(a));g.lineTo(w-m.r,Y(a));g.stroke();g.fillText(fmt(a,1),m.l-7,Y(a)+4)}g.textAlign="center";for(let i=0;i<=4;i++)g.fillText(fmt(i/4,2),X(i/4),h-18);g.fillText("x/c",w/2,h-4);for(let j=0;j<2;j++){g.strokeStyle=j?"#ffb675":"#4be1d3";g.lineWidth=2;g.beginPath();let a=j?sol.panels.length/2:0,b=j?sol.panels.length:sol.panels.length/2;for(let i=a;i<b;i++){let p=sol.panels[i],q=AeroPhysics.pitch([p.c[0],0,p.c[1]],-cf.alpha),x=q[0]/cf.chord+.25;i===a?g.moveTo(X(x),Y(cp[i])):g.lineTo(X(x),Y(cp[i]))}g.stroke();g.fillStyle=g.strokeStyle;g.textAlign="left";g.fillText(j?"Lower":"Upper",w-140+j*62,14)}}

function tab(name){document.querySelectorAll(".page").forEach(x=>x.classList.toggle("active",x.id===name));document.querySelectorAll("[data-tab]").forEach(x=>x.classList.toggle("selected",x.dataset.tab===name));if(name==="performance")performance();if(name==="section")solveSection();if(name==="elementary")drawElementary()}
document.querySelectorAll("[data-tab]").forEach(x=>x.onclick=()=>tab(x.dataset.tab));document.querySelectorAll("[data-jump]").forEach(x=>x.onclick=()=>{if(x.dataset.jump==="performance"){for(let [a,b] of [["tFoil","foil"],["angle","pa"],["tSpan","span"],["tChord","pChord"],["tArea","area"],["speed","pu"],["rho","prho"],["tPayload","payload"],["tThrust","thrust"]])$(b).value=$(a).value;$("pmode").value="aircraft"}tab(x.dataset.jump)});window.addEventListener("resize",()=>{performance();drawElementary();if($("section").classList.contains("active")){sectionDirty=true;drawSectionCp()}});
try{webGLInit();load();requestAnimationFrame(render);requestAnimationFrame(renderSection)}catch(e){$("loader").textContent=e.message;console.error(e)}

// V4 exact world-coordinate fluid probes. Surface clicking remains a separate offset probe.

function exactNumbers(ids){const p=ids.map(id=>Number($(id).value));if(ids.some(id=>$(id).value.trim()==="")||!p.every(Number.isFinite))throw Error("Enter finite coordinates.");return p}
$("exact3").onclick=()=>{try{if(!worker||!activeCfg||!$("loader").classList.contains("hidden"))throw Error("Wait for a completed flow solve.");const p=exactNumbers(["ex","ey","ez"]);pointResult=null;clearWindMath();$("probe").textContent="Evaluating exact point…";worker.postMessage({type:"exact",token,request:++requestId,p})}catch(e){$("probe").textContent=e.message}};
$("exact2").onclick=()=>{try{if(!sectionSol)throw Error("Solve the section first.");const p=exactNumbers(["sx","sz"]);if(sectionSol.inside(p))throw Error("Point lies inside the solid; choose exterior fluid.");let near=Infinity;for(let t of sectionSol.panels){let q=vadd(t.a,vmul(t.t,clamp(dot(vsub(p,t.a),t.t),0,t.len)));near=Math.min(near,norm(vsub(p,q)))}if(near<1e-6*sectionCfg.chord)throw Error("Use surface clicking for points on the panel boundary.");let v=sectionSol.field(p),V=vmul(v,sectionCfg.U);if(!V.every(Number.isFinite))throw Error("Field undefined at this point.");sectionPoint={p,v};data("sectionProbe",[["Exact X / Z (m)",p.map(x=>fmt(x,6)).join(", ")],["Vx / Vz (m/s)",V.map(x=>fmt(x,6)).join(", ")],["Vy","0 (2D)"],["Speed",fmt(norm(V),6)+" m/s"],["Direction",fmt(Math.atan2(V[1],V[0])/deg,3)+"°"],["Cp",fmt(1-dot(v,v),6)]]);sectionMath(p,v,"Exact fluid point")}catch(e){$("sectionProbe").textContent=e.message;$("sectionMath").textContent="No valid point selected."}};

$("refCsv").onchange=async()=>{try{let file=$("refCsv").files[0];if(!file)return;if(file.size>1000000)throw Error("Reference CSV must be under 1 MB.");let lines=(await file.text()).trim().split(/\r?\n/),head=lines.shift().trim().toLowerCase().replace(/^\uFEFF/,"").split(",").map(x=>x.trim()),ix=["alpha_deg","cl","cd"].map(k=>head.indexOf(k));if(ix.some(x=>x<0))throw Error("Required headers: alpha_deg, cl, cd");let rows=lines.filter(l=>l.trim()).map(l=>{let v=l.split(","),a=ix.map(i=>v[i]?.trim());if(a.some(x=>!x))throw Error("Empty value");let [angle,cl,cd]=a.map(Number);if(![angle,cl,cd].every(Number.isFinite)||cd<=0)throw Error("Nonfinite value or CD ≤ 0");return {a:angle,cl,cd,ld:cl/cd}});if(!rows.length||rows.length>10000)throw Error("CSV needs 1–10,000 data rows.");referencePolar=rows;$("refStatus").textContent=rows.length+" user reference points loaded. Match geometry, Re and Mach before comparing.";performance()}catch(e){$("refStatus").textContent=e.message}};
$("clearRef").onclick=()=>{referencePolar=[];$("refCsv").value="";$("refStatus").textContent="No reference data loaded.";performance()};

// V4.2: transparent equations, numerical contributions, and measured coordinates.
function mathText(id,lines){const root=$(id);root.replaceChildren();for(const [label,value] of lines){const h=document.createElement("strong"),p=document.createElement("div");h.textContent=label;p.className="eq-line";p.textContent=value;root.append(h,p)}}
function mvec(v){return "("+v.map(x=>Number.isFinite(x)?Number(x.toPrecision(10)).toString():"—").join(", ")+")"}
function mn(x){return Number.isFinite(x)?Number(x.toPrecision(10)).toString():"—"}
function clearWindMath(){for(let id of ["windMath","mathDetail"]){$(id).textContent="Select a surface or exact exterior point in the wind tunnel."}$("panelExport").hidden=true;$("vortexExport").hidden=true;$("equationExport").hidden=true}
function renderWindMath(q,U){
 const p=q.sample||q.position,v=vmul(q.velocity,U),m=q.math,h=q.h,J=q.J||[],n=q.normal,sp=norm(v),cp=1-dot(q.velocity,q.velocity);
 if(!m)return;
 const lines=[["Evaluation coordinate P (m)",mvec(p)],["Freestream", "U∞ = "+mn(U)+" m/s along +X"]];
 if(!q.exact)lines.push(["Surface sampling", "P = P_surface + δ n;  P_surface = "+mvec(q.position)+"; δ = "+mn(q.offset)+" m; n = "+mvec(n)]);
 lines.push(...coordinateEquations(m,U));
 if(m.kind==="panels")lines.push(["Computed contributions (m/s)", "U∞eₓ = "+mvec([U,0,0])+"\nU∞ Σ σⱼ* Iⱼ = "+mvec(vmul(m.sources,U))+"\nU∞ Σ Wₖ = "+mvec(vmul(m.wake,U))]);
 lines.push(["Velocity (m/s)", "V(P) = "+mvec(v)],["Speed and direction","|V| = √(Vx² + Vy² + Vz²) = "+mn(sp)+" m/s\nV̂ = V/|V| "+(sp>1e-10?"= "+mvec(unit(v)):"(undefined at zero speed)")],["Pressure coefficient","Cp = 1 − (|V|/U∞)² = "+mn(cp)]);
 if(!q.exact)lines.push(["Normal flux","V·n = "+mn(dot(v,n))+" m/s;  ρV·n = "+mn(activeCfg.rho*dot(v,n))+" kg/(m²·s)"]);
 lines.push(["Continuity and vorticity","∇·V = ∂Vx/∂x + ∂Vy/∂y + ∂Vz/∂z = "+mn(q.div*U)+" s⁻¹; ∇×V = "+mvec(vmul(q.curl,U))+" s⁻¹"]); mathText("windMath",lines);
 let detail=[...lines];
 if(m.kind==="panels")detail.push(["Source panel boundary condition", "nᵢ·(eₓ + Σ σⱼ* Iⱼ + Σ Wₖ) = 0; Σ Aⱼ σⱼ* = 0. The collocation system solves "+m.N+" normalized source strengths σ* = σ/U∞ and a uniform residual multiplier."],
 ["Source influence Iⱼ", "Near triangle: Iⱼ = [Σ Lₑ mₑ + Ω nⱼ]/(4π), Lₑ = ln[(d₁+d₂+ℓₑ)/(d₁+d₂−ℓₑ)], mₑ = tₑ × nⱼ, Ω = −2 atan2(det(a−P,b−P,c−P), D), D = |A||B||C| + (A·B)|C| + (B·C)|A| + (C·A)|B|, with A=a−P, B=b−P, C=c−P. The code regularizes near-zero denominators and sets Ω=0 on the triangle plane. Far field: Iⱼ = Aⱼ(P−cⱼ)/(4π|P−cⱼ|³), when |P−cⱼ| > 6 max(edge length)."],
 ["Regularized vortex segment", "W = Γ* (r₁×r₂) [r₀·(r̂₁−r̂₂)] / {4π[|r₁×r₂|² + ε²|r₀|²]}, r₁=P−A, r₂=P−B, r₀=B−A; Γ* = "+mn(m.gamma)+" m, core ε = "+mn(m.core)+" m. Γ = U∞Γ*."],
 ["Panel data","Download actual world-space panel vertices, source strengths, influence vectors and contributions for this point. The vortex file contains segment endpoints and normalized contributions."]);
 detail.push(["Centered derivatives", "∂V/∂xᵢ ≈ [V(P+h eᵢ) − V(P−h eᵢ)]/(2h), h = "+mn(h)+" m"],["Velocity gradient columns (s⁻¹)",J.map((r,i)=>"∂V/∂"+"xyz"[i]+" = "+mvec(vmul(r,U))).join("\n")],["Divergence and curl","∇·V = ∂Vx/∂x + ∂Vy/∂y + ∂Vz/∂z = "+mn(q.div*U)+" s⁻¹\n∇×V = (∂Vz/∂y−∂Vy/∂z, ∂Vx/∂z−∂Vz/∂x, ∂Vy/∂x−∂Vx/∂y) = "+mvec(vmul(q.curl,U))+" s⁻¹"],["Model assumptions","Steady, incompressible, inviscid educational model. Surface probes sample slightly outside the body; near-boundary derivatives are approximate. Pressure and stall are not viscous CFD predictions."]);
 mathText("mathDetail",detail);$("equationExport").hidden=false;$("panelExport").hidden=m.kind!=="panels";$("vortexExport").hidden=m.kind!=="panels"||!m.segments.length;
}
function appendPointMath(){const p=document.createElement("p");p.className="point-equation";p.textContent=coordinateEquations(pointResult.math,activeCfg.U)[0][1];$("pointContent").append(p)}
function coordinateEquations(m,U){
 if(m.kind==="sphere"){
  const C=U*m.a**3/2,R="r(x,y,z)",c=mn(C),u=mn(U);
  return [["Velocity field V(x,y,z) (m/s)", "Vx(x,y,z) = "+u+" + "+c+"(r² − 3x²)/r⁵\nVy(x,y,z) = −"+mn(3*C)+"xy/r⁵\nVz(x,y,z) = −"+mn(3*C)+"xz/r⁵"],
   ["Coordinate definition",R+" = max(√(x²+y²+z²), "+mn(m.a+.000001)+"); sphere radius a = "+mn(m.a)+" m. The small lower bound is the solver’s surface regularization."],
   ["Exterior form (r = √(x²+y²+z²))","Vx = "+u+" + "+c+"(y²+z²−2x²)/(x²+y²+z²)^(5/2)\nVy = −"+mn(3*C)+"xy/(x²+y²+z²)^(5/2)\nVz = −"+mn(3*C)+"xz/(x²+y²+z²)^(5/2)"]];
 }
 const u=mn(U),N=m.N,M=m.segments.length;
 return [["Velocity field V(x,y,z) (m/s)", "Vx(x,y,z) = "+u+" + "+u+" Σ σⱼ* Iⱼx(x,y,z)"+(M?" + "+u+" Σ Wₖx(x,y,z)":"")+"\nVy(x,y,z) = "+u+" Σ σⱼ* Iⱼy(x,y,z)"+(M?" + "+u+" Σ Wₖy(x,y,z)":"")+"\nVz(x,y,z) = "+u+" Σ σⱼ* Iⱼz(x,y,z)"+(M?" + "+u+" Σ Wₖz(x,y,z)":"")],
 ["Coordinate functions · "+N+" panels"+(M?", "+M+" vortex segments":""),"For each panel j with centroid (aⱼ,bⱼ,cⱼ), Rⱼ²=(x−aⱼ)²+(y−bⱼ)²+(z−cⱼ)². Far-field Iⱼx=Aⱼ(x−aⱼ)/(4πRⱼ³), Iⱼy=Aⱼ(y−bⱼ)/(4πRⱼ³), Iⱼz=Aⱼ(z−cⱼ)/(4πRⱼ³). Near-field Iⱼ uses the triangular edge and solid-angle terms in Mathematical analysis. Vortex terms use the same coordinate P=(x,y,z)."],
 ["Meaning of the symbols","Σ means add all contributions. σⱼ* is the normalized source strength of panel j; Iⱼ is its coordinate-dependent influence; Wₖ is the induced velocity of vortex segment k divided by U∞. The source strengths and vertex coordinates are solved from the current geometry. For simple closed-form equations, choose Analytical mode."]];
}
function downloadMath(name,header,rows){const url=URL.createObjectURL(new Blob([header.join(",")+"\n"+rows.map(r=>r.join(",")).join("\n")],{type:"text/csv"})),a=document.createElement("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
$("panelExport").onclick=()=>{const m=pointResult?.math;if(m?.rows)downloadMath("AeroLab_point_panels.csv",["panel","ax","ay","az","bx","by","bz","cx","cy","cz","sigma_over_U","area","kernel","Ix","Iy","Iz","sigmaIx","sigmaIy","sigmaIz"],m.rows)};
$("vortexExport").onclick=()=>{const m=pointResult?.math;if(m?.segments)downloadMath("AeroLab_point_vortices.csv",["segment","ax","ay","az","bx","by","bz","Gamma_over_U","core_m","Wx","Wy","Wz"],m.segments)};
function sectionMath(p,v,note,idx=null){const c=sectionCfg,V=vmul(v,c.U),s=sectionSol;
 let lines=[["Point",note+"; (x,z) = "+mvec(p)+" m; U∞ = "+mn(c.U)+" m/s"],["Hess–Smith coordinate field","Vx(x,z) = U∞ [1 + Σ σⱼ* Iⱼx(x,z) − γ* Σ Iⱼz(x,z)]\nVy(x,y,z) = 0\nVz(x,z) = U∞ [Σ σⱼ* Iⱼz(x,z) + γ* Σ Iⱼx(x,z)]."],["Panel influence in local coordinates","Iⱼ = tⱼ ln[(ξ²+η²)/((ξ−ℓ)²+η²)]/(4π) + nⱼ Δθ/(2π); Δθ = wrapped [atan2(η,ξ−ℓ) − atan2(η,ξ)]."],["Boundary conditions","V·n = 0 at panel centers; trailing-edge tangential velocities have zero sum (Kutta condition)."]];
 if(idx!==null)lines.push(["Selected surface panel","Panel "+(idx+1)+" at center "+mvec(s.panels[idx].c)+" m: use collocation tangential velocity V = U∞ vₜ t; vₜ = "+mn(s.vt[idx])+", t = "+mvec(s.panels[idx].t)]);
 lines.push(["Circulation","Γ = U∞ γ* Σ ℓⱼ = "+mn(s.gamma*c.U)+" m²/s"],["Velocity and pressure","V = "+mvec(V)+" m/s; |V| = √(Vx²+Vz²) = "+mn(norm(V))+" m/s; Cp = 1−(|V|/U∞)² = "+mn(1-dot(v,v))]);
 mathText("sectionMath",lines)}
function elementMath(q){const model=$("flowModel").value,U=num("eu"),Q=num("eq"),G=num("eg"),K=num("ek"),[x,y]=ep;
 let lines=[["Coordinates","(x,y) = "+mvec(ep)+" m; r²=x²+y²; θ=atan2(y,x)"]];
 if(["Uniform","Uniform + doublet","Superposition"].includes(model))lines.push(["Uniform flow · U = "+mn(U),"φ = Ux; ψ = Uy; V = (U,0)"]);
 if(["Point source","Point sink","Superposition"].includes(model)){const s=(model==="Point sink"?-Math.abs(Q):model==="Point source"?Math.abs(Q):Q)/(2*Math.PI);lines.push(["Source / sink · q = Q/(2π) = "+mn(s),"φ = q ln(r); ψ = qθ; V = q(x,y)/r²"])}
 if(["Free vortex","Superposition"].includes(model))lines.push(["Free vortex · g = Γ/(2π) = "+mn(G/(2*Math.PI)),"φ = gθ; ψ = −g ln(r); V = g(−y,x)/r²"]);
 if(["Doublet","Superposition","Uniform + doublet"].includes(model))lines.push(["Doublet · d = K/(2π) = "+mn(K/(2*Math.PI)),"φ = dx/r²; ψ = −dy/r²; V = d(y²−x²,−2xy)/r⁴"]);
 lines.push(["Total field","Sum active contributions; Vx = ∂φ/∂x = ∂ψ/∂y, Vy = ∂φ/∂y = −∂ψ/∂x."],["Point values",q?"φ = "+mn(q.phi)+" m²/s; ψ = "+mn(q.psi)+" m²/s; V = "+mvec([q.u,q.v])+" m/s":"Masked point: no numerical evaluation."]);mathText("elementMath",lines)}
function performanceMath(U,r,b,S,a,Re,ar,co){mathText("perfMath",[["Dynamic pressure & Reynolds number","q = ½ρU∞² = "+mn(.5*r*U*U)+" Pa; Re = ρU∞c/μ = "+mn(Re)+"; μ = 1.81×10⁻⁵ Pa·s"],["Geometry","c = S/b = "+mn(S/b)+" m; "+(ar?"AR = b²/S = "+mn(ar):"2D section coefficients")],["Lift & drag","L = qSCₗ = "+mn(.5*r*U*U*S*co.cl)+" N; D = qSCᴅ = "+mn(.5*r*U*U*S*co.cd)+" N; L/D = Cₗ/Cᴅ = "+mn(co.ld)],["Model","Cₗ and Cᴅ are low-order empirical estimates at α = "+mn(a)+"°, not experimental measurements."]])}

$("equationExport").onclick=()=>{if(!pointResult?.math)return;const source=AeroCoordinateExport.python(pointResult.math,activeCfg.U);const url=URL.createObjectURL(new Blob([source],{type:"text/plain"})),a=document.createElement("a");a.href=url;a.download="AeroLab_velocity_field.py";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};

$("modelMode").onchange=()=>{if($("modelMode").value==="analytical")location.href="analytical.html?v=4.4"};
