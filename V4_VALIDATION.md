# AeroLab V4 numerical verification

The V4 browser edition is a visualization and inspection tool. There is no symbolic or step-by-step problem solver. Numerical verification is performed by developers and is separate from the educational interface. Existing V3.1 wind tunnels and desktop code are retained; V4 browser-only changes include exact fluid coordinates in 3D/2D, imported polar point overlays and a new prescribed-field lab.

## Nonlinear smooth field benchmark

V=(4x+2y, 3x−4y, z cos(x²+y²)); x in [−1.5,1.5], y in [−1,1], z in [0,3]. Analytical divergence = cos(x²+y²). The only zero-divergence cylinder in the domain is radius sqrt(pi/2). At (1,0.5,2): V=(5,1,0.6306447247905373) m/s. Divergence=cos(1.25)=0.3153223623952687 /s. Direct surface fluxes: X−=36, X+=36, Y−=−36, Y+=−36, Z−=0, Z+=6.862463662923699 m³/s. Analytical reference from separating cos(x²+y²) into products and using Fresnel-type integrals, cross-checked with SciPy independent quadrature. Central plane circulation=6 m²/s, because curl_z=1 and area=6 m².

Browser kernel order 16, h=1e−4 m: net surface 6.862463662923783; integrated divergence 6.862463662926511; mismatch 2.73e−12 m³/s. Both Stokes integrals equal 6 within 2e−12 m²/s.

## Automated checks
Run `node tools/verify-v4.cjs` and `node tools/verify-v3.cjs`.
- Nonlinear exact numerical probe, zero-divergence cylinder point, each of six individual faces and both Gauss integrals compared to analytic/independent references.
- Uniform flow and linear expansion on box, sphere and cylinder, with translation and rotation. Green I and Gauss checked against closed-form volume-dependent values.
- Rigid rotation on both rectangular and disk loops, with analytic circulation.
- Harmonic potential on a box: Green I = 64/3.
- Mathematical expression grammar rejected unsupported constructs and nonfinite evaluations; no eval or code execution.
- V3 existing 3D/2D regression suite retained.

Acceptance uses absolute tolerances (see test code); for zero expected values use absolute error. The tests verify numerical behavior for specified smooth fields, not physical CFD accuracy. Finite differences may cross singularities or poorly conditioned regions; failure or high mismatch requires changing resolution/domain. Zero-divergence visual lines are sampled sign-change contours, not exact symbolic surfaces. Green I requires a scalar potential; its integrals apply to that scalar, and consistency with the vector field is separately measured. CSV overlays require user-supplied comparable measurements, not automatic NASA validation. Actual aircraft post-stall separated flow is unresolved. The new V4 interface is implemented in the browser; Python desktop remains V3.1.
