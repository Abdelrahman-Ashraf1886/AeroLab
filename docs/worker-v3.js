importScripts("physics-v3.js?v=3.1");
let solution=null,latest=0;
self.onmessage=e=>{const m=e.data;try{
 if(m.type==="solve"){latest=m.token;const mesh=AeroPhysics.geometry(m.base,m.solver,m.cfg);solution=AeroPhysics.solve3D(mesh,m.cfg,message=>postMessage({type:"progress",token:m.token,message}));postMessage({type:"result",token:m.token,mesh:solution.mesh,flow:solution.flow});}
 else if(m.type==="probe"&&solution&&m.token===latest)postMessage({type:"probe",token:m.token,request:m.request,result:solution.probe(m.p,m.n)});
}catch(error){postMessage({type:"error",token:m.token,message:error.message})}};
