"""Compare the JavaScript browser model with the uploaded Python implementation."""
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess
import numpy as np

base = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("habiba", base / "docs/habiba.py")
py = importlib.util.module_from_spec(spec)
spec.loader.exec_module(py)
c, mu, R, beta, pivot, _, chord = py.build_airfoil_and_map()
cases = []
for shape, aoa, U, t, h in itertools.product(
    ["Airfoil", "Cylinder"], [-15., 0., 6., 15., 25.], [5., 25., 80.], [0., 1.2, 4.5], [0., 12000.]
):
    pts = np.array([[-1., .2], [-.8, -.4], [0., 0.], [.2, .05], [.4, .4], [.8, -.15], [1.5, .2], [2., -.7]])
    result = py.eval_flow_fields(pts[:,0], pts[:,1], shape, aoa, U, t, c, mu, R, beta, pivot, return_potentials=True)
    expected = []
    for i in range(len(pts)):
        expected.append([float(v[i]) if np.isfinite(v[i]) else None for v in result[:7]])
    cases.append(dict(args=[shape,aoa,U,t,h], pts=pts.tolist(), expected=expected,
                      gamma=float(result[-1]), atm=list(py.isa_atmosphere(h)),
                      stag=list(py.compute_stagnation_point(shape,aoa,c,mu,R,beta,pivot))))
script = """const F=require('./docs/habiba-model.js');let raw='';process.stdin.on('data',d=>raw+=d);process.stdin.on('end',()=>{const cases=JSON.parse(raw);console.log(JSON.stringify(cases.map(c=>{const m=F.context(...c.args);return {samples:c.pts.map(([x,y])=>{const s=F.sample(x,y,m);return [s.u,s.v,Number(s.inside),s.phi,s.psi,s.omega,Number(s.rotMask)]}),gamma:m.G,atm:Object.values(m.atm),stag:m.stag}})))});"""
actual = json.loads(subprocess.check_output(["node","-e",script], input=json.dumps(cases).encode(), cwd=base))
maximum=0.
for case, out in zip(cases, actual):
    for e, a in zip(case["expected"], out["samples"]):
        # rotational mask for inside-body values does not affect visible output
        for i,(x,y) in enumerate(zip(e,a)):
            if i==6 and e[2]: continue
            if x is None:
                assert y is None, (case["args"], e,a)
            else:
                assert y is not None and np.isclose(x,y,rtol=1e-9,atol=1e-8), (case["args"], i,e,a)
                maximum=max(maximum,abs(x-y))
    for key in ["gamma","atm","stag"]:
        np.testing.assert_allclose(case[key],out[key],rtol=1e-9,atol=1e-8)
print(f"PASS: {len(cases)} settings, {sum(len(c['pts']) for c in cases)} sampled points, max absolute field difference {maximum:.3g}")
