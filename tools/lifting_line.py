#!/usr/bin/env python3
"""
Prandtl lifting-line estimate for the wing, as a sanity check on the RANS result.

    python3 tools/lifting_line.py        ->  results/lifting_line.png

The section data (lift slope a0, zero-lift angle alpha_L0, profile drag) come from
XFOIL on the GAN airfoil at Re = 5.2e6 (table below; see the airfoil-optimisation
project for the XFOIL setup). The spanwise circulation is expanded in a Glauert
sine series and solved by collocation:

    Gamma(theta) = 2 b V sum A_n sin(n theta),       y = -(b/2) cos(theta)
    sum A_n sin(n th) [ 4b / (a0 c) + n / sin(th) ] = alpha - alpha_L0

    CL = pi AR A_1,    CDi = pi AR sum n A_n^2,    e = 1 / (1 + delta)
"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

# ---- wing (from the STL, see results/geometry.png) -------------------------------
B = 10.0                      # full span [m] (half model 5 m + mirror)
C_ROOT, C_TIP = 0.997, 0.399  # chords [m]
ALPHA = 3.0                   # geometric angle of attack [deg], no twist
S = 0.5 * (C_ROOT + C_TIP) * B
AR = B**2 / S

# ---- section: XFOIL, GAN airfoil (run 2), Re = 5.2e6, free transition Ncrit 9 -----
#        alpha    Cl      Cd
XF = np.array([[1.0, 1.3028, 0.00597], [1.5, 1.3549, 0.00602], [2.0, 1.4066, 0.00604],
               [2.5, 1.4575, 0.00612], [3.0, 1.5079, 0.00624], [3.5, 1.5584, 0.00635],
               [4.0, 1.6078, 0.00649], [5.0, 1.7037, 0.00685], [6.0, 1.7922, 0.00736]])
fit = np.polyfit(np.radians(XF[:7, 0]), XF[:7, 1], 1)       # linear part, 1..4 deg
A0, ALPHA_L0 = fit[0], -fit[1] / fit[0]                     # [1/rad], [rad]

# ---- RANS result (tools/plot_convergence.py) --------------------------------------
CFD = dict(CL=1.1565, CD=0.05813)

N = 60
th = np.linspace(0, np.pi, N + 2)[1:-1]
y = -0.5 * B * np.cos(th)
c = C_ROOT - (C_ROOT - C_TIP) * np.abs(y) / (0.5 * B)
n = np.arange(1, N + 1)
M = np.sin(np.outer(th, n)) * (4 * B / (A0 * c))[:, None] + np.sin(np.outer(th, n)) * n / np.sin(th)[:, None]
An = np.linalg.solve(M, np.full(N, np.radians(ALPHA) - ALPHA_L0))
CL = np.pi * AR * An[0]
delta = np.sum(n[1:] * (An[1:] / An[0]) ** 2)
e = 1 / (1 + delta)
CDi = CL**2 / (np.pi * AR * e)

# local section lift and induced angle -> profile drag from the XFOIL polar
cl_loc = (4 * B / c) * (np.sin(np.outer(th, n)) @ An)
ai = (np.sin(np.outer(th, n)) * n / np.sin(th)[:, None]) @ An
cd_loc = np.interp(cl_loc, XF[:, 1], XF[:, 2])
CDp = np.trapezoid(cd_loc * c, y) / S

print(f"wing: S = {S:.3f} m2, AR = {AR:.2f}, taper {C_TIP/C_ROOT:.2f}")
print(f"section (XFOIL, Re 5.2e6): a0 = {A0:.3f} /rad ({A0/(2*np.pi):.2f} x 2 pi), alpha_L0 = {np.degrees(ALPHA_L0):.2f} deg")
print(f"lifting line: CL = {CL:.3f}, e = {e:.4f}, CDi = {CDi:.4f}, CDp ~ {CDp:.4f}, CD ~ {CDi+CDp:.4f}, L/D ~ {CL/(CDi+CDp):.1f}")
print(f"RANS        : CL = {CFD['CL']:.3f}, CD = {CFD['CD']:.4f}, L/D = {CFD['CL']/CFD['CD']:.1f}")
cdi_cfd = CFD["CL"]**2 / (np.pi * AR * e)
print(f"if the RANS lift is taken as given: CDi = {cdi_cfd:.4f}, leaving {CFD['CD']-cdi_cfd:.4f} "
      f"for profile drag (XFOIL section: {CDp:.4f})")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
h = y >= 0
ax[0].plot(y[h], cl_loc[h], label="section $c_l$")
ax[0].plot(y[h], cl_loc[h] * c[h] / (S / B), label="$c_l\\,c/\\bar c$ (span loading)")
ell = CL * 4 / np.pi * np.sqrt(1 - (2 * y[h] / B) ** 2)
ax[0].plot(y[h], ell, "k--", lw=0.8, label="elliptic loading, same $C_L$")
ax[0].set(xlabel="spanwise position y [m] (root at 0)", ylabel="", title=f"lifting line: $C_L$ = {CL:.3f}, e = {e:.3f}")
ax[0].legend(); ax[0].grid(alpha=0.3)
labels = ["lifting line\n+ XFOIL $c_d$", "RANS\nk-ω SST"]
ax[1].bar(labels, [CDi, cdi_cfd], color="#1f4e9c", label="induced, $C_L^2/(\\pi\\,AR\\,e)$")
ax[1].bar(labels, [CDp, CFD["CD"] - cdi_cfd], bottom=[CDi, cdi_cfd], color="#f39c12", label="remainder (profile)")
for i, (cl, cd) in enumerate([(CL, CDi + CDp), (CFD["CL"], CFD["CD"])]):
    ax[1].text(i, cd + 0.001, f"$C_L$ = {cl:.3f}\n$C_D$ = {cd:.4f}\nL/D = {cl/cd:.1f}", ha="center", va="bottom")
ax[1].set(ylabel="$C_D$", ylim=(0, 0.075), title="drag build-up"); ax[1].legend(loc="upper left"); ax[1].grid(alpha=0.3, axis="y")
fig.tight_layout(); os.makedirs("results", exist_ok=True); fig.savefig("results/lifting_line.png", dpi=130)
