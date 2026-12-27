'use strict';
const $=id=>document.getElementById(id),F=HabibaFlow,cv=$('flow'),g=cv.getContext('2d'),X0=-1.2,X1=2.2,Y0=-.95,Y1=.95;
let t=0,paused=false,last=0,m,selected=[-.8,.25],pts=[],contours=[],lastContour=-1,width=800,height=460,pad=36,s=1,ox=0,oy=0;
const num=(id,d)=>Number.isFinite(+$ (id).value)&&$(id).value!==''?+$(id).value:d,fmt=(v,n=3)=>Number.isFinite(v)?v.toFixed(n):'—',proj=(x,y)=>[ox+x*s,oy-y*s],clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
function resize(){const r=cv.getBoundingClientRect(),d=Math.min(devicePixelRatio||1,2);width=r.width;height=r.height;cv.width=Math.round(width*d);cv.height=Math.round(height*d);g.setTransform(d,0,0,d,0,0);s=Math.min((width-2*pad)/(X1-X0),(height-2*pad)/(Y1-Y0));ox=(width-s*(X0+X1))/2;oy=(height+s*(Y0+Y1))/2}
function model(){return F.context($('shape').value,num('a',6),num('u',25),t,num('h',0))}
function spawn(p,initial=false){p.x=initial?X0+Math.random()*(X1-X0):X0+Math.random()*.025;p.y=Y0+Math.random()*(Y1-Y0);p.tr=[];return p}
function reset(){t=0;m=model();pts=Array.from({length:360},()=>spawn({},true));lastContour=-1}
function line(x1,y1,x2,y2){const a=proj(x1,y1),b=proj(x2,y2);g.moveTo(...a);g.lineTo(...b)}
function refreshContours(){
contours=[];const fields=[$('psi').checked&&'psi',$('phi').checked&&'phi'].filter(Boolean);if(!fields.length)return;
const nx=75,ny=47,dx=(X1-X0)/nx,dy=(Y1-Y0)/ny,grid=Array.from({length:ny+1},(_,j)=>Array.from({length:nx+1},(_,i)=>F.sample(X0+i*dx,Y0+j*dy,m)));
for(const f of fields){const levels=[];const step=m.U*(f==='psi'?.1:.16);for(let l=-40;l<=40;l++)levels.push(l*step);let segs=[];
for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){const a=[grid[j][i],grid[j][i+1],grid[j+1][i+1],grid[j+1][i]],v=a.map(o=>o[f]);if(v.some(n=>!Number.isFinite(n))||(f==='phi'&&a.some(o=>o.rotMask)))continue;const q=[[X0+i*dx,Y0+j*dy],[X0+(i+1)*dx,Y0+j*dy],[X0+(i+1)*dx,Y0+(j+1)*dy],[X0+i*dx,Y0+(j+1)*dy]],lo=Math.min(...v),hi=Math.max(...v);for(const level of levels){if(level<=lo||level>=hi)continue;const hits=[];for(let k=0;k<4;k++){const l=(k+1)%4;if((v[k]<level)!==(v[l]<level)){const z=(level-v[k])/(v[l]-v[k]);hits.push([q[k][0]+z*(q[l][0]-q[k][0]),q[k][1]+z*(q[l][1]-q[k][1])])}}for(let k=0;k+1<hits.length;k+=2)segs.push([hits[k],hits[k+1]])}}
contours.push({f,segs})}}
function update(dt){for(const p of pts){const b=F.sample(p.x,p.y,m,false);if(b.inside){spawn(p);continue}const h=.032/m.U*dt*30,k=F.sample(p.x+b.u*h*.5,p.y+b.v*h*.5,m,false);p.tr.push([p.x,p.y]);if(p.tr.length>10)p.tr.shift();p.x+=k.u*h;p.y+=k.v*h;if(p.x<X0||p.x>X1||p.y<Y0||p.y>Y1||k.inside||F.sample(p.x,p.y,m,false).inside)spawn(p)}}
function draw(){
g.clearRect(0,0,width,height);g.strokeStyle='#203148';g.lineWidth=1;g.font='11px system-ui';g.fillStyle='#8ca3bd';
for(let x=-1;x<=2.001;x+=.5){g.beginPath();line(x,Y0,x,Y1);g.stroke();const p=proj(x,Y0);g.fillText(x.toFixed(1),p[0]-9,p[1]+16)}
for(let y=-.75;y<=.751;y+=.25){g.beginPath();line(X0,y,X1,y);g.stroke();const p=proj(X0,y);g.fillText(y.toFixed(2),p[0]-32,p[1]+4)}
g.fillText('x (m)',width-45,height-8);g.fillText('y (m)',5,17);
g.save();const a=proj(X0,Y1),b=proj(X1,Y0);g.beginPath();g.rect(a[0],a[1],b[0]-a[0],b[1]-a[1]);g.clip();
g.strokeStyle='#41556b';g.beginPath();line(X0,0,X1,0);line(0,Y0,0,Y1);g.stroke();
for(const c of contours){g.strokeStyle=c.f==='psi'?'#69e9a4aa':'#e2be70aa';g.setLineDash(c.f==='psi'?[4,4]:[]);g.beginPath();for(const [a,b] of c.segs)line(...a,...b);g.stroke()}g.setLineDash([]);
if($('particles').checked){g.lineWidth=1.2;g.strokeStyle='#5ce1e688';g.fillStyle='#8dfaff';g.beginPath();for(const p of pts){if(!p.tr.length)continue;g.moveTo(...proj(...p.tr[0]));for(const q of p.tr.slice(1))g.lineTo(...proj(...q));g.lineTo(...proj(p.x,p.y))}g.stroke();for(const p of pts){const a=proj(p.x,p.y);g.fillRect(a[0],a[1],1.6,1.6)}}
if($('vort').checked){for(const v of m.vort){if(Math.abs(v.g)<.01)continue;const p=proj(v.x,v.y);g.strokeStyle=v.g>0?'#74a9ff':'#f18a98';g.globalAlpha=.55;g.beginPath();g.arc(...p,v.r*s,0,Math.PI*2);g.stroke();g.globalAlpha=1;g.fillStyle=g.strokeStyle;g.fillText(v.g>0?'↺':'↻',p[0]-4,p[1]+4)}}
g.beginPath();m.outline.forEach((p,i)=>i?g.lineTo(...proj(...p)):g.moveTo(...proj(...p)));g.closePath();g.fillStyle='#b8cadc';g.fill();g.strokeStyle='#f2f5f9';g.lineWidth=1.5;g.stroke();
if($('stag').checked){let p=proj(...m.stag);g.fillStyle='#ff9b7b';g.beginPath();g.arc(...p,4.5,0,Math.PI*2);g.fill();g.fillText('S',p[0]-13,p[1]-8)}
if(selected){const p=proj(...selected),r=F.sample(...selected,m),mag=Math.hypot(r.u,r.v);g.strokeStyle='#fff';g.beginPath();g.arc(...p,5,0,Math.PI*2);g.stroke();if(!r.inside&&mag>1e-6){const z=proj(selected[0]+.17*r.u/m.U,selected[1]+.17*r.v/m.U),a=Math.atan2(z[1]-p[1],z[0]-p[0]);g.beginPath();g.moveTo(...p);g.lineTo(...z);g.lineTo(z[0]-7*Math.cos(a-.5),z[1]-7*Math.sin(a-.5));g.moveTo(...z);g.lineTo(z[0]-7*Math.cos(a+.5),z[1]-7*Math.sin(a+.5));g.stroke()}}
g.restore();
}
const rows=a=>a.map(([k,v])=>'<div class="metric"><span>'+k+'</span><b>'+v+'</b></div>').join('');
function metrics(){const a=m.atm,d=m.Re<3e5?1.2:.35;$('status').textContent=m.state;$('status').className='status '+(m.state==='STALL'?'stall':m.state==='Separating'?'sep':'');$('metrics').innerHTML=rows([['Temperature',fmt(a.T,1)+' K'],['Pressure',fmt(a.p,0)+' Pa'],['Density',fmt(a.rho,3)+' kg/m³'],['Dynamic pressure',fmt(m.q,1)+' Pa'],['Kinematic viscosity',a.nu.toExponential(3)+' m²/s'],['Reynolds number',m.Re.toExponential(3)],['Chord / diameter',fmt(m.chord)+' m'],...(m.air?[['Circulation Γ',fmt(m.G)+' m²/s'],['Lift coefficient',fmt(m.CL)],['Lift per span',fmt(m.lift,1)+' N/m']]:[['Estimated Cᴅ',fmt(d,2)],['Drag per span',fmt(m.q*m.chord*d,1)+' N/m']]),['Stagnation marker x',fmt(m.stag[0])+' m'],['Stagnation marker y',fmt(m.stag[1])+' m'],['Animation time',fmt(t,1)+' s']]);const r=F.sample(...selected,m);$('probeData').innerHTML=r.inside?'<p>Inside body / surface mask; fluid velocity unavailable.</p>':rows([['u',fmt(r.u)+' m/s'],['v',fmt(r.v)+' m/s'],['Speed',fmt(Math.hypot(r.u,r.v))+' m/s'],['Direction from +x',fmt(Math.atan2(r.v,r.u)*180/Math.PI,1)+'°'],['Base φ',r.rotMask?'Unavailable':fmt(r.phi)+' m²/s'],['Base ψ',fmt(r.psi)+' m²/s'],['Wake vorticity estimate',fmt(r.omega)+' s⁻¹']])}
for(const id of ['a','u','h']){const input=$(id),range=$(id+'r');range.addEventListener('input',()=>{input.value=range.value;changed()});input.addEventListener('change',()=>{input.value=clamp(num(id,+range.value),+input.min,+input.max);range.value=input.value;changed()})}
function changed(){m=model();lastContour=-1;$('a').disabled=$('ar').disabled=!m.air;metrics()}
for(const id of ['shape','psi','phi','stag','vort','particles'])$(id).addEventListener('change',changed);
$('pause').onclick=()=>{paused=!paused;$('pause').textContent=paused?'Resume':'Pause'};$('reset').onclick=()=>{reset();metrics()};
$('probe').onclick=()=>{selected=[num('px',0),num('py',0)];metrics()};cv.addEventListener('click',e=>{const r=cv.getBoundingClientRect();selected=[(e.clientX-r.left-ox)/s,(oy-e.clientY+r.top)/s];$('px').value=selected[0].toFixed(4);$('py').value=selected[1].toFixed(4);metrics()});
new ResizeObserver(resize).observe(cv);resize();reset();changed();let lastMetrics=0;
function frame(now){if(now-last<25){requestAnimationFrame(frame);return}const dt=last?Math.min(.05,(now-last)/1000):.03;last=now;if(!paused){t+=dt;m=model();update(dt)}if(lastContour<0||t-lastContour>.5){refreshContours();lastContour=t}draw();if(now-lastMetrics>160){metrics();lastMetrics=now}requestAnimationFrame(frame)}requestAnimationFrame(frame);
