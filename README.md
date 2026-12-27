# AeroLab — Live Aerodynamics Laboratory

## AeroLab V4.5 — Aerodynamic visualization upgrades

[2D potential-flow lab](https://abdelrahman-ashraf1886.github.io/AeroLab/potential-v45.html) · [Analytical wind tunnel](https://abdelrahman-ashraf1886.github.io/AeroLab/analytical.html?v=4.5) · [3D field lab](https://abdelrahman-ashraf1886.github.io/AeroLab/field-v4.html?v=4.5)

- Eight elementary/superposed flow modes plus arbitrary user-entered 2D potential and/or stream functions; numerical gradient evaluation, exact XY probes, colored solid/dashed contours, velocity arrows and isolated stagnation-point markers.
- Rankine half-body with exact stagnation position and dividing streamline; uniform + doublet cylinder with excluded solid interior.
- Ideal sphere/cylinder surface pressure coefficient versus angle; export CSV or overlay external matching reference data. Reference data is not supplied or independently validated.
- Optional quadrature convergence table for Gauss, Stokes and Green I; consistency is not a proof of physical fidelity.
- Regression: `node tools/verify-v45.cjs`. Web edition only; Python desktop remains V3.1.

## AeroLab V4.4 — Analytical and numerical wind tunnels

[Analytical wind tunnel](https://abdelrahman-ashraf1886.github.io/AeroLab/analytical.html) · [3D prescribed field lab](https://abdelrahman-ashraf1886.github.io/AeroLab/field-v4.html) · [Numerical wind tunnel](https://abdelrahman-ashraf1886.github.io/AeroLab/test-v4.html)

V4.4 adds exact ideal potential-flow solutions around a 3D sphere and infinite circular cylinder (axis Y), a selectable modelling mode, explicit Cartesian component equations with substituted numeric parameters, exact surface/exterior probes, streamlines, velocity arrows and a clickable cross-section. The analytical formulas apply only outside/on the ideal body, not to viscous aircraft physics. Run `node tools/verify-analytical.cjs` for independent checks.

Manually enter a velocity field and inspect exact world XYZ, divergence, curl, streamlines, optional zero-divergence contours, and rectangular/cylindrical/spherical control-volume flux measurements. Explore aerodynamic phenomena through adjustable educational flow presets and direct physical measurements. V4.3 explicitly displays Vx(x,y,z), Vy(x,y,z), Vz(x,y,z), with numeric coefficients for the sphere and full downloadable Python coordinate functions for panel/vortex models. V4.2 adds live point-specific governing equations, exact sampling coordinates, panel and vortex contribution exports, centered derivative formulas and collapsible equations in the 2D section, elementary flows, performance and prescribed-field views. Automated numerical verification is maintained separately from the student interface. Run `node tools/verify-v4.cjs` and `node tools/verify-coordinate-export.cjs` (requires Python 3); see [verification record](V4_VALIDATION.md). V4.4 additions are browser-only; desktop remains V3.1.


## AeroLab V3.1 for desktop and browser

[Launch V3 wind tunnel and airfoil tests](https://abdelrahman-ashraf1886.github.io/AeroLab/test-v3.html)

- Live 3D triangular source-panel solver in a browser worker, with a regularized horseshoe-vortex field for lifting surfaces. The body rotates with angle of attack; freestream remains along world +X.
- Editable numerical geometry, environment and load inputs; Clean NACA profile selectors in the wind tunnel. Wing area, span and mean chord are linked.
- Dedicated 2D Hess–Smith airfoil tunnel, surface Cp graphs, circulation and clickable point velocity.
- World XYZ axes, exact visible-triangle picking, local velocity components/direction, flux, divergence and curl sampled outside the mesh, and estimated stall alerts.
- Elementary flows: blue dotted stream function and orange solid velocity potential.
- Both editions use payload-only weight and fixed internal efficiency (0.82).

The browser solver is steady, incompressible and educational. Stall envelopes and aerodynamic polars are estimates, not measured NASA data or separated-flow CFD. NASA links are publication references. Numerical regression: `node tools/verify-v3.cjs`. Full integral-theorem quadrature is available in the Python desktop edition.

## Python desktop V3

Run the native Tk, VTK and Matplotlib application offline. The browser and desktop editions use independent implementations and mesh resolutions. Numerical results can differ.

1. In **Live Wind Tunnel**, select Aircraft or Airfoil wing. Choose the NACA profile. Type an incidence and press Enter or **Solve / update aircraft**. The solver uses body coordinates internally and transforms the scene, slice, targets, output vectors and exports to a fixed world frame.
2. Toggle **Wingtip vortices** to solve with or without a regularized horseshoe vortex. Purple wake trajectories follow the combined field. The XYZ indicator follows the camera.
3. Click the surface for a vector popup. It gives the clicked coordinates and velocity a small distance outward from the rendered skin. The integrated theorem report uses the closest solver panel. The meshes differ, so the two readings need not agree. Green’s identity and scalar potential use the uniform and source contributions. Gauss and Stokes include the vortex when enabled.
4. Select **Test this profile in 2D** to copy the settings into **2D Airfoil**. Explore moving particles, streamlines, bound circulation, surface pressure and the upper/lower Cp curves. Click the airfoil or fluid. The pressure plot uses body coordinates while the velocity popup uses world coordinates.
5. The tunnel, section and performance views show **STALL** at either estimated limit. The inviscid field continues past stall and cannot predict flow separation. Choose **2D Potential Flows** to compare blue dotted ψ and orange solid φ contours.

## Install and launch

Extract the ZIP. Open PowerShell in the extracted folder:

```powershell
py -m pip install -r requirements.txt
py AeroLab.py
```

The new version adds **VTK** and **Pillow**. A supported Python 3.10+ interpreter
and graphical desktop/OpenGL driver are required for the interactive viewport.
For macOS/Linux use `python3 -m pip install -r requirements.txt` and
`python3 AeroLab.py`. On Ubuntu/Debian you may need `python3-tk`.
The numerical tests were run on Python 3.12; the GUI was exercised using
Python 3.13, Tk 8.6, and VTK 9.3 on a virtual software-rendered display.

## 1. Live wind tunnel

The initial experiment is a conventional generic light-aircraft geometry
with a streamlined fuselage, tapered NACA wings, sweep and dihedral,
horizontal stabilizer and vertical fin. It is not a replica of a certified
aircraft. The rendering uses analytic lofts from the same geometry parameters
as the continuous numerical shape, with cosmetic cabin-window and paint trim.
The solver boundary is a separate closed triangulated approximation of the
component union (including approximate junction fillets), not block-shaped
voxels. The non-aircraft cube, cylinder, and ellipsoid retain the earlier
square-panel discretization; the sphere retains its analytical solution.

* Change shape, dimensions, NACA profile, freestream, density, angle of
  attack and mesh resolution; click **Solve / update aircraft**. The
  background solver computes the steady field and 3D streamlines.
* **Pause flow / Play flow** controls tracer advection. Adjust the animation
  multiplier from 0.001× to 10× of computed physical travel time.
* Drag left button to orbit; right drag to pan; scroll the wheel to zoom;
  select Perspective, Top, Side, Front or Rear from the camera list.
* Select Aircraft finish or Pressure coefficient; both use the same geometry.
  Pressure colors interpolate values at the numerical panel centers. The
  window and paint details are cosmetic.
* Toggle velocity arrows, animated streamlines and forces independently.
  Use Standard or Dense seeding for more/fewer integrated paths. The
  displayed tracer segments advance along actual numerically integrated
  steady-field paths, not procedural straight-line animation.
* Choose Fuselage / center, Wing, Wing tip or Selected probe to inspect the
  same 3D field in the cross-section plot.
* Click the aircraft to probe the closest numerical surface panel. Alternatively,
  enter XYZ and snap. The exterior cube and open patch permit numerical
  Gauss, Green I, Stokes and continuity comparisons without integrating
  through the solid. The report can be collapsed to enlarge the viewport.
* Force arrows use entered or transferred CL/CD, reference area, mass and
  thrust. They are separate from the source-panel pressure integral.

## 2. 2D potential flows

Uniform flow, point source/sink, free vortex, doublet, uniform+doublet
cylinder, and superposition. Choose a fluid point for velocity potential,
stream function, velocity, divergence and curl. The mask excludes singularity
or solid-cylinder regions.

## 3. Airfoil & aircraft

NACA 0012, 2412, and 4412, with NASA-specific source links. Clean airfoil configurations.
The 2D Hess–Smith panel solver enforces the Kutta condition and calculates
section pressure/velocity. Lift, drag and L/D graphs cover -20° to +30°.
Aircraft mode uses wingspan, area, length, payload and thrust. The mean chord is calculated consistently as S/b.
The 2D planform now reflects the tapered 3D wing dimensions.

The built-in NASA results are linked publications, not digitized polars.
Import your own comparison data CSV (header `alpha_deg,cl,cd`; positive CD)
to overlay reference measurements under matching conditions. Export AoA
sweep and numerical Cp CSVs. Send the aircraft to the 3D tunnel from the
performance tab; the 3D wing uses the same deflected section approximation.

## 4. Physics / verification

The numerical flow field is incompressible, inviscid and steady. For curved
aircraft/wing surfaces, exact constant-source triangular panel velocity and
potential integrals are solved with an area-weighted zero net source constraint.
The display uses a separate high-detail analytic component loft for clean
edges; the coarser closed union mesh supplies the aerodynamic field, so probe
location and surface shading are discretized approximations. Wingtip circulation depends on the estimated lift coefficient. The model omits time-dependent turbulence, viscous wakes, compressibility and multi-element gaps. Tracers follow a steady field. The low-order lift and drag curves are separate from pressure integration.

Reports show no-penetration residual and numerical quadrature differences.
For high angles or Reynolds/Mach regimes outside the model, use measured data
or a validated CFD solver. Mach above 0.3 triggers a caution.

```powershell
py AeroLab.py --self-test
py AeroLab.py --demo ./examples
```

The numerical self-test verifies the triangle-panel integral against an exact
rectangular panel, mesh closure and source conservation, theorems, 2D
potential gradients, Kutta condition, all airfoil options, aircraft
parameters, and exterior streamline trajectories and advection.

See the example screenshots and test logs. Real-world frame rates depend
on GPU, display resolution, number of streamlines, and driver. The app
does not require internet except to open the NASA source links.

## Official NASA references

- Geometry: https://ntrs.nasa.gov/citations/19970008124
- Airfoil data: https://ntrs.nasa.gov/search.jsp?R=19930090976
- NACA 0012: https://ntrs.nasa.gov/api/citations/19930084501/downloads/19930084501.pdf?attachment=true#page=3
- NACA 2412: https://ntrs.nasa.gov/archive/nasa/casi.ntrs.nasa.gov/19840020667.pdf
- NACA 4412: https://ntrs.nasa.gov/citations/19790012839
- NASA lift/drag theory: https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/Lift-to-Drag-Ratio/

## Browser preview (GitHub Pages)

Live test: **https://abdelrahman-ashraf1886.github.io/AeroLab/test.html**

The browser edition solves the current geometry in a worker using compressed meshes. To run locally, use `python -m http.server 8000 --directory docs` and open http://localhost:8000/. Run `node tools/verify-v3.cjs` for the separate browser regression suite.
