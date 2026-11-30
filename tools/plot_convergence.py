#!/usr/bin/env python3
"""
Convergence history of the wing run: residuals, force coefficients, y+.

    python3 tools/plot_convergence.py [postProcessing dir]   ->  results/convergence.png

Reads every time folder of forceCoeffs, residuals and yPlus and joins them, so
a run that was restarted (stage 1 -> stage 2) shows up as one history.
"""
import glob, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

PP = sys.argv[1] if len(sys.argv) > 1 else "postProcessing"


def load(pattern, usecols=None):
    parts = []
    for f in sorted(glob.glob(pattern), key=lambda f: float(f.split(os.sep)[-2])):
        hdr = [l for l in open(f) if l.startswith("#")][-1].lstrip("#").split()
        d = np.genfromtxt(f, comments="#", usecols=usecols)
        parts.append(np.atleast_2d(d))
    d = np.vstack(parts)
    _, keep = np.unique(d[:, 0][::-1], return_index=True)       # later file wins on overlap
    return hdr, d[::-1][keep]


fh, fc = load(f"{PP}/forceCoeffs/*/forceCoeffs.dat")
rh, rs = load(f"{PP}/residuals*/*/residuals.dat")
yp = np.vstack([np.genfromtxt(f, comments="#", usecols=(0, 2, 3, 4), ndmin=2)
                for f in glob.glob(f"{PP}/yPlus/*/yPlus.dat")])
yp = yp[np.argsort(yp[:, 0])]
c = {k: fc[:, i] for i, k in enumerate(fh)}
it = c["Time"]
last = it > it[-1] - 100
Cl, Cd, Cm = c["Cl"][last].mean(), c["Cd"][last].mean(), c["Cm"][last].mean()

fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for i, k in enumerate(rh[1:]):
    ax[0, 0].semilogy(rs[:, 0], rs[:, i + 1], lw=1, label=k)
ax[0, 0].axvline(300, c="k", ls=":", lw=0.8); ax[0, 0].text(305, ax[0, 0].get_ylim()[1] * 0.3, "upwind → linearUpwindV", fontsize=8)
ax[0, 0].set(title="initial residuals", xlabel="iteration"); ax[0, 0].legend(ncol=3, fontsize=8)
for k, a, lab in (("Cl", ax[0, 1], "$C_L$"), ("Cd", ax[1, 0], "$C_D$")):
    a.plot(it, c[k], c="#1f4e9c"); a.axvline(300, c="k", ls=":", lw=0.8)
    m = c[k][last].mean(); a.axhline(m, c="#c0392b", lw=0.8)
    a.set(xlabel="iteration", ylabel=lab, title=f"{lab}: last 100 iterations mean {m:.4f}, range {np.ptp(c[k][last]):.1e}")
    a.set_ylim(*(np.array([0.85, 1.12]) * m) if k == "Cl" else (0, 0.12))
ax[1, 1].plot(yp[:, 0], yp[:, 3], "o-", label="average")
ax[1, 1].plot(yp[:, 0], yp[:, 1], "s-", label="min")
ax[1, 1].set(yscale="log", xlabel="iteration", ylabel="$y^+$ on the wing", title="first-cell $y^+$ (max ≈ %.0f)" % yp[:, 2].max())
ax[1, 1].axhspan(30, 300, color="g", alpha=0.08); ax[1, 1].text(it[0] + 320, 150, "log-law range for wall functions", fontsize=8)
ax[1, 1].legend()
for a in ax.flat: a.grid(alpha=0.3, which="both")
fig.suptitle(f"Wing, α = 3°, Re_MAC = 5.2·10⁶:  C_L = {Cl:.3f},  C_D = {Cd:.4f},  L/D = {Cl/Cd:.1f},  C_m = {Cm:.3f}")
fig.tight_layout(); os.makedirs("results", exist_ok=True); fig.savefig("results/convergence.png", dpi=130)
print(f"CL {Cl:.4f}  CD {Cd:.5f}  L/D {Cl/Cd:.2f}  Cm {Cm:.4f}  (mean of the last 100 iterations)")
print(f"y+ on the wing at the last write: min {yp[-1,1]:.1f}  avg {yp[-1,3]:.1f}  max {yp[-1,2]:.0f}")
