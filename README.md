# AeroLab — Live Aerodynamics Laboratory

## V3 browser release

[Launch V3 wind tunnel and airfoil tests](https://abdelrahman-ashraf1886.github.io/AeroLab/test-v3.html)

- Live 3D triangular source-panel solver in a browser worker, with a regularized horseshoe-vortex field for lifting surfaces. The body rotates with angle of attack; freestream remains along world +X.
- Editable numerical geometry, environment and load inputs; NACA and flap selectors in the wind tunnel. Wing area, span and mean chord are linked.
- Dedicated 2D Hess–Smith airfoil tunnel, surface Cp graphs, circulation and clickable point velocity.
- World XYZ axes, exact visible-triangle picking, local velocity components/direction, flux, divergence and curl sampled outside the mesh, and estimated stall alerts.
- Elementary flows: blue dotted stream function and orange solid velocity potential.
- Payload-only weight and internal fixed efficiency in the browser; the desktop Python V2 interface is retained below.

The browser solver is steady, incompressible and educational. Stall envelopes and aerodynamic polars are estimates, not measured NASA data or separated-flow CFD. Flap types use a single-element deflection surrogate; slot gaps are not represented. NASA links are publication references. Numerical regression: `node tools/verify-v3.cjs`. Full integral-theorem quadrature is available in the Python desktop edition.

## Python desktop V2

A Python desktop simulation for aerospace students. Version 2 replaces the
voxelized aircraft with smooth parameterized geometry, a triangular potential
flow solver, and a depth-correct live VTK wind-tunnel viewport. Existing vector
calculus, elementary flows, airfoil/flap analysis, performance graphs, NASA
references and CSV exports remain available.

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
  multiplier from 0.05× to 1× of computed physical travel time.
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

NACA 0012, 2412, and 4412, with NASA-specific source links. Plain, split,
slotted and Fowler flap configurations; hinge location and deflection.
The 2D Hess–Smith panel solver enforces the Kutta condition and calculates
section pressure/velocity. Lift, drag and L/D graphs cover -20° to +30°.
Aircraft mode uses wingspan, area, length, empty/fuel mass, payload, thrust
and Oswald efficiency. The mean chord is calculated consistently as S/b.
The 2D planform now reflects the tapered 3D wing dimensions.

The built-in NASA results are linked publications, not digitized polars.
Import your own comparison data CSV (header `alpha_deg,cl,cd`; positive CD)
to overlay reference measurements under matching conditions. Export AoA
sweep and numerical Cp CSVs. Send the aircraft to the 3D tunnel from the
performance tab; the 3D geometry is currently a clean wing.

## 4. Physics / verification

The numerical flow field is incompressible, inviscid and steady. For curved
aircraft/wing surfaces, exact constant-source triangular panel velocity and
potential integrals are solved with an area-weighted zero net source constraint.
The display uses a separate high-detail analytic component loft for clean
edges; the coarser closed union mesh supplies the aerodynamic field, so probe
location and surface shading are discretized approximations. The model does
not add time-dependent turbulence, viscous wakes, wingtip circulation,
stall, compressibility, or 3D flap flow. The moving streamlines are real-time
advection of the solved steady velocity field, not real-time unsteady CFD.
The 3D source-only pressure field cannot predict actual lift of a finite wing.
The 2D section and low-order performance curves have independent models.

Reports show no-penetration residual and numerical quadrature differences.
For high angles or Reynolds/Mach regimes outside the model, use measured data
or a validated CFD solver. Mach above 0.3 triggers a caution.

```powershell
py AeroLab.py --self-test
py AeroLab.py --demo ./examples
```

The numerical self-test verifies the triangle-panel integral against an exact
rectangular panel, mesh closure and source conservation, theorems, 2D
potential gradients, Kutta condition, all airfoil/flap options, aircraft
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
- Flap types: https://www.nasa.gov/wp-content/uploads/2023/06/parts-of-an-airplane-9-12.pdf#page=14
- Multi-element flap study: https://ntrs.nasa.gov/citations/19880035234
- NASA lift/drag theory: https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/Lift-to-Drag-Ratio/

## Browser preview (GitHub Pages)

Live test: **https://abdelrahman-ashraf1886.github.io/AeroLab/test.html**

The static browser edition features GPU-rendered mesh geometry, animated
solver-derived streamlines, interactive camera and surface probes, six AoA
presets for each of the six geometries, speed/density scaling, aerodynamic
polar estimates, flap diagrams, and interactive elementary flow contours.
It uses compact gzip data exported directly by the Python panel solver. It
does not require a server or send inputs over the network. It does not
re-solve arbitrary 3D geometry or perform arbitrary theorem quadrature;
those capabilities remain in the desktop edition.

To regenerate the browser datasets:

```sh
python tools/export_web_data.py
python -m http.server 8000 --directory docs
```

Open http://localhost:8000/. A modern browser with gzip DecompressionStream support is required.
WebGL2 provides GPU acceleration; a depth-aware Canvas software fallback is
used where WebGL is unavailable. The export uses the same fixed
NACA 2412 airframe as the default desktop experiment.
