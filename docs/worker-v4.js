importScripts("physics-v3.js?v=4.2");
let solution=null,latest=0,cfg=null;
const P=AeroPhysics;
// Ray parity against closed numerical mesh. Reject boundary rather than pretend the
// discontinuous source-panel surface velocity is unambiguous at an exact coordinate.
function fluid(p){if(cfg.shape==="sphere")return P.norm(p)>cfg.size/2+1e-6;let d=P.unit([1,.327,.218]),hits=[];for(let t of solution.panels){let e1=P.sub(t.b,t.a),e2=P.sub(t.c,t.a),h=P.cross(d,e2),a=P.dot(e1,h);if(Math.abs(a)<1e-12)continue;let f=1/a,s=P.sub(p,t.a),u=f*P.dot(s,h);if(u< -1e-9||u>1+1e-9)continue;let q=P.cross(s,e1),v=f*P.dot(d,q);if(v< -1e-9||u+v>1+1e-9)continue;let t0=f*P.dot(e2,q);if(Math.abs(t0)<1e-6)return false;if(t0>0)hits.push(t0)}hits.sort((a,b)=>a-b);return hits.filter((a,i)=>!i||a-hits[i-1]>1e-7).length%2===0}
function exact(p){if(!p.every(Number.isFinite)||!fluid(p))throw Error("Point is inside/on the numerical solid. Use surface clicking for boundary values.");let h=Math.max(...solution.mesh.bounds)*.0005;let v=solution.field(p),J=[];for(let k=0;k<3;k++){let d=[0,0,0];d[k]=h;let a=P.add(p,d),b=P.sub(p,d);if(!fluid(a)||!fluid(b))throw Error("Point too close to solid for centered derivative; choose exterior fluid or use surface picking.");J.push(P.mul(P.sub(solution.field(a),solution.field(b)),.5/h))}if(!v.every(Number.isFinite)||!J.flat().every(Number.isFinite))throw Error("Field undefined at point.");return {exact:true,position:p,normal:[0,0,0],velocity:v,div:J[0][0]+J[1][1]+J[2][2],curl:[J[1][2]-J[2][1],J[2][0]-J[0][2],J[0][1]-J[1][0]],offset:0,h,J,math:solution.describe(p)}}
self.onmessage=e=>{let m=e.data;try{
 if(m.type==="solve"){latest=m.token;cfg=m.cfg;const mesh=P.geometry(m.base,m.solver,cfg);solution=P.solve3D(mesh,cfg,message=>postMessage({type:"progress",token:m.token,message}));postMessage({type:"result",token:m.token,mesh:solution.mesh,flow:solution.flow})}
 else if(m.type==="probe"&&solution&&m.token===latest)postMessage({type:"probe",token:m.token,request:m.request,result:solution.probe(m.p,m.n)});
 else if(m.type==="exact"&&solution&&m.token===latest){try{postMessage({type:"exact",token:m.token,request:m.request,result:exact(m.p)})}catch(e){postMessage({type:"exact",token:m.token,request:m.request,error:e.message})}}
}catch(error){postMessage({type:"error",token:m.token,message:error.message})}};
