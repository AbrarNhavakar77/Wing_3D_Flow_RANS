# 3D wing with a GAN-optimised airfoil: steady RANS in OpenFOAM

This is a steady incompressible RANS simulation of a tapered, high-aspect-ratio half wing at α = 3°.
Every section of the wing is the airfoil that came out of my
[airfoil optimisation project](../04_BezierGAN_Airfoil_Optimisation). The question is how much of
that 2D airfoil's performance survives in 3D.

| | |
|---|---|
| solver | OpenFOAM-12 (blueCFD-Core 2024), `foamRun -solver incompressibleFluid`, 4 cores |
| turbulence | k-ω SST, wall functions |
| mesh | blockMesh + snappyHexMesh, 2.77 M cells, 8 prism layers on the wing |
| result | C<sub>L</sub> = 1.157, C<sub>D</sub> = 0.0581, L/D = 19.9, C<sub>m</sub> = −0.419 (mean of the last 100 iterations) |

<img width="1690" height="1040" alt="convergence" src="https://github.com/user-attachments/assets/7faff468-c34d-420e-a06d-50ee10858708" />


## 1. Geometry and flow conditions

<img width="1400" height="1008" alt="geometry" src="https://github.com/user-attachments/assets/8e7d1087-4bc9-4de0-ab47-e1b03b5da495" />


| | |
|---|---|
| half span b/2 | 5.0 m (symmetry plane at z = 0) |
| root / tip chord | 0.997 m / 0.399 m, taper λ = 0.40 |
| leading-edge sweep | 6.8° (straight trailing edge) |
| aspect ratio | AR = b²/S = 14.3 |
| reference values | A<sub>ref</sub> = 3.49 m² (half wing), l<sub>ref</sub> = MAC = 0.741 m |
| free stream | V = 102.09 m/s (M 0.3 at 15 °C), α = 3°, no twist |
| Reynolds number | Re<sub>MAC</sub> = V·MAC/ν = 5.2 × 10⁶ |

At M = 0.3 the Prandtl–Glauert factor 1/√(1−M²) is 1.05. That is a 5 % effect on the pressure
coefficients, which I accepted to keep the case incompressible. It should be kept in mind when
comparing with a compressible result.

## 2. Theory I checked the result against

### Lifting line
A finite wing sheds a vortex sheet. The sheet induces a downwash w(y) along the span, which tilts the
local lift vector backwards. The component of that tilt along the free stream is the induced drag. In
Prandtl's model the bound circulation is expanded as a sine series,

$$\Gamma(\theta) = 2bV_\infty\sum_n A_n\sin n\theta,\qquad y = -\tfrac{b}{2}\cos\theta,$$

and requiring each section to produce the lift that its effective angle α − α<sub>i</sub> gives,

$$\sum_n A_n \sin n\theta\left(\frac{4b}{a_0 c(\theta)} + \frac{n}{\sin\theta}\right) = \alpha - \alpha_{L0},$$

gives a linear system for A<sub>n</sub>. From it:

$$C_L = \pi\,AR\,A_1,\qquad C_{D_i} = \frac{C_L^2}{\pi\,AR\,e},\qquad e = \Big(1+\sum_{n\ge2} n\,(A_n/A_1)^2\Big)^{-1}.$$

The section inputs (a<sub>0</sub>, α<sub>L0</sub>, c<sub>d</sub>) come from XFOIL on the same airfoil at Re = 5.2·10⁶:
a<sub>0</sub> = 5.83 /rad and α<sub>L0</sub> = −11.8°. The very negative zero-lift angle is the 12 % camber. Even
at α = 3° the section works at c<sub>l</sub> ≈ 1.5. `tools/lifting_line.py` solves the system with 60
collocation points.

### Wall-function mesh
I chose the first cell height for wall functions rather than resolving the viscous sublayer. A
y<sup>+</sup> = 1 mesh at Re 5·10⁶ would need first cells of about 5 µm and about 25 layers. With the
log law (u<sup>+</sup> = ln(Ey<sup>+</sup>)/κ) the first cell only has to sit somewhere in
30 < y<sup>+</sup> < 300, so I used a 0.5 mm first layer. A flat-plate estimate,
c<sub>f</sub> ≈ 0.026 Re<sub>x</sub><sup>−1/7</sup>, gives y<sup>+</sup> ≈ 90–100 there. The run came out at
y<sup>+</sup><sub>avg</sub> = 90.

The cost of that choice is that a wall function assumes an attached, equilibrium boundary layer.
On an aft-loaded, highly cambered section, the pressure recovery near the trailing edge is exactly
where that assumption is weakest.

## 3. Mesh

| | |
|---|---|
| background | 30 × 20 × 15 m box (60 × 40 × 30 cells, 0.5 m), the wing 10 c upstream, 20 c downstream |
| surface refinement | level 6–7 on the wing (3.9 mm at level 7), level 7 box on the trailing edge |
| region refinement | level 3 around the wing, level 2 wake box |
| layers | 8 requested, first 0.5 mm, ratio 1.2. 6.9 achieved on average, 94 % coverage, 7.8 mm total |
| quality | max non-orthogonality 65°, max skewness 3.3, checkMesh OK |

### Geometry clean-up (`tools/repair_wing.py`, `tools/extend_wing_root.py`)
The STL I got had a sharp trailing edge built from sliver triangles. Both cfMesh and snappy
struggled with it. I rebuilt the surface instead of fighting the mesher:

- Slice the wing at spanwise stations, fit a monotone spline to each section, and resample evenly.
- Open the trailing edge to a 0.5 % chord base (5 mm at the root, 2 mm at the tip), blended in
  over the last 20 % of chord so that thickness and camber elsewhere are unchanged.
- Extend the root 20 mm through the symmetry plane, so snappy cuts the surface cleanly instead
  of trying to snap a free edge that lies exactly on a boundary.

<img width="1540" height="770" alt="wing_repair_check" src="https://github.com/user-attachments/assets/5797e932-4a74-49ab-91a3-fde95ea1250b" />


## 4. Solution strategy

- Boundary conditions. Inlet: fixed velocity. Top, bottom and side: `freestreamVelocity` /
  `freestreamPressure`. Outlet: p = 0, `inletOutlet` for U. Symmetry plane at the root. Turbulence inflow:
  I = 0.1 %, ν<sub>t</sub>/ν = 5.
- Stage 1, 300 iterations, first-order upwind for U. It converges quickly to a smeared
  solution (C<sub>D</sub> = 0.087), mostly from numerical diffusion.
- Stage 2, `linearUpwindV` from iteration 300. C<sub>D</sub> drops to 0.058 and C<sub>L</sub> rises from
  1.134 to 1.157. The 33 % drag difference between the stages is the clearest demonstration in
  this project of why first-order results cannot be used for drag.
- I stopped at iteration 800, once C<sub>L</sub> had moved by only 3·10⁻³ and C<sub>D</sub> by 8·10⁻⁴ over the
  last 100 iterations. The residuals had flattened at about 10⁻⁴ (p) and about 10⁻⁵ (U).

## 5. Results and discussion

<img width="1690" height="585" alt="lifting_line" src="https://github.com/user-attachments/assets/20bce409-c91a-4ad9-af3f-d6afbf3c79c9" />


| | lifting line + XFOIL | RANS k-ω SST |
|---|---|---|
| C<sub>L</sub> | 1.323 | 1.157 |
| span efficiency e | 0.973 | – |
| induced drag C<sub>Di</sub> | 0.0400 | 0.0306 (using RANS C<sub>L</sub> and the lifting-line e) |
| profile drag | 0.0060 | 0.0276 (remainder) |
| C<sub>D</sub> | 0.046 | 0.0581 |
| L/D | 28.8 | 19.9 |

Lift. The RANS lift is 13 % below lifting line. Some of the gap is expected, because lifting
line has no viscous decambering. I expect most of it to come from the boundary layer on the upper
surface aft of about 60 % chord, which carries a steep adverse gradient on this section. A thicker
boundary layer there reduces the effective camber, and with α<sub>L0</sub> at −12° camber is where most of
the lift comes from.

Drag. Induced drag is about half the total, as you would expect for c<sub>l</sub> ≈ 1.2 on AR 14.
The rest is about four times the 2D XFOIL value. Part of that is real 3D physics, from the
root–symmetry-plane junction and the tip vortex. I attribute most of it, though, to three things:

- a turbulent boundary layer from the leading edge. XFOIL transitions freely at about 50 % chord
  on the upper surface; RANS has no transition model;
- wall functions on a section with strong pressure recovery;
- the 0.5 % blunt trailing edge I added, which carries base drag.

I would not quote 0.058 as the drag of this wing without a y<sup>+</sup> ≈ 1 mesh and a transition model,
for example k-ω SST with γ-Re<sub>θ</sub>. The lift and the trends are reliable; the absolute drag is
probably high.

Pitching moment. C<sub>m</sub> = −0.42 is large. The XFOIL section alone gives c<sub>m,c/4</sub> = −0.26,
and the moment reference here is about MAC/4, so the strong nose-down moment comes from the
airfoil itself. It is the price of 12 % aft camber. A tail would need a lot of download to trim
it, which costs much of the L/D gain the optimiser found. The optimiser never had a moment
constraint (see project 04).

## 6. Running it

```bash
./Allrun            # repair geometry → blockMesh → snappyHexMesh → 2-stage foamRun (4 cores)
./Allrun -remesh    # force a new mesh
python3 tools/plot_convergence.py      # results/convergence.png from postProcessing/
python3 tools/lifting_line.py          # results/lifting_line.png
```
Requires OpenFOAM-12 (or blueCFD-Core 2024), python3, numpy, scipy, matplotlib and `triangle`
(`pip install triangle`). The mesh and field results (several GB) are not in the repository.
`results/postProcessing/` holds the force, residual and y<sup>+</sup> histories of the run, and `logs/` the
solver and mesher output.

## References
- J. D. Anderson, *Fundamentals of Aerodynamics*, 6th ed., ch. 5 (lifting-line theory)
- F. R. Menter, "Two-equation eddy-viscosity turbulence models for engineering applications",
  *AIAA J.* 32 (1994) 1598–1605
- M. Drela, "XFOIL: an analysis and design system for low Reynolds number airfoils", 1989
