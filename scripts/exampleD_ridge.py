import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
"""Example D (Deif 3x3): maximum of Im(lambda) over all 2^7 vertices versus inside the box (revision).
Also: 1D slices through the interior optimum, the set of maximisers found by multistart, and a figure.
Run:  python scripts/exampleD_ridge.py   (about 30 s). Output: fig_exampleD.png, exampleD.json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cem_core as cc

D = [[[0, 2], 0, [-3, -1]], [[-1, 3], [-2, 4], [-1, 1]], [[-2, 2], 1, [1, 3]]]
lo = np.array([[x[0] if isinstance(x, list) else x for x in r] for r in D], float)
hi = np.array([[x[1] if isinstance(x, list) else x for x in r] for r in D], float)
Ac, AD = (lo + hi) / 2, (hi - lo) / 2
free = np.flatnonzero(AD.ravel() > 0); th = np.pi / 2          # theta = pi/2: maximise Im(lambda)
imax = lambda T: np.max(np.linalg.eigvals(Ac + AD * T).imag)

best_v, Tv = -np.inf, None
for b in range(2 ** len(free)):
    T = np.zeros(9); T[free] = [1.0 if (b >> i) & 1 else -1.0 for i in range(len(free))]
    v = imax(T.reshape(3, 3))
    if v > best_v: best_v, Tv = v, T.reshape(3, 3)

rng = np.random.default_rng(0); best_c, Tc = -np.inf, None
for _ in range(300):
    T0 = np.zeros((3, 3)); T0.ravel()[free] = rng.uniform(-1, 1, len(free))
    f, l, T, _, _ = cc.lbfgs_refine(Ac, AD, T0, th, maxiter=200)
    if f > best_c: best_c, Tc = f, T

opt = []
for _ in range(200):
    T0 = np.zeros((3, 3)); T0.ravel()[free] = rng.uniform(-1, 1, len(free))
    f, l, T, _, _ = cc.lbfgs_refine(Ac, AD, T0, th, maxiter=200)
    if f > best_c - 1e-6: opt.append(T.ravel()[free])
opt = np.array(opt)

U = rng.uniform(-1, 1, (200000, 3, 3)); W = np.linalg.eigvals(Ac + AD * U).ravel()
print(f"max Im over vertices {best_v:.4f}; inside the box {best_c:.4f}; uniform MC 2e5 {W.imag.max():.4f}")
print("starts reaching the maximum:", len(opt), "/ 200")
print("range of each free parameter over the maximisers:")
print(np.round(opt.min(0), 2)); print(np.round(opt.max(0), 2))

ts = np.linspace(-1, 1, 401); sl = {}
for i in (0, 4, 8):
    vals = []
    for t in ts:
        T = Tc.copy().ravel(); T[i] = t; vals.append(imax(T.reshape(3, 3)))
    sl[i] = np.array(vals)
json.dump(dict(max_vertex=best_v, max_interior=best_c, max_uniform_mc=float(W.imag.max()),
               T_interior=Tc.tolist(), n_maximisers=len(opt),
               maximiser_min=opt.min(0).tolist(), maximiser_max=opt.max(0).tolist()),
          open("exampleD.json", "w"), indent=1)

lv = np.linalg.eigvals(Ac + AD * Tv); lc = np.linalg.eigvals(Ac + AD * Tc)
lv, lc = lv[np.argmax(lv.imag)], lc[np.argmax(lc.imag)]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.32))
a1.scatter(W.real, W.imag, s=0.3, c="#B8B8B8", alpha=0.4, lw=0, rasterized=True)
a1.axhline(W.imag.max(), color="#6B6B6B", lw=0.8, ls=":", label=f"uniform MC (2·10⁵): {W.imag.max():.4f}")
a1.plot(lv.real, lv.imag, "s", ms=6, mfc="white", mec="#1f4e9c", mew=1.4, label=f"best vertex: {best_v:.4f}")
a1.plot(lc.real, lc.imag, "o", ms=6, color="#c0392b", label=f"interior point: {best_c:.4f}")
a1.set_xlabel("Re λ"); a1.set_ylabel("Im λ"); a1.set_ylim(-3.5, 3.4); a1.set_xlim(-3.6, 5.9)
a1.set_title("Spectral set, Example D", loc="left")
a1.legend(loc="lower left", fontsize=7, title="max Im λ", title_fontsize=7)
sty = {0: ("#1f4e9c", "-", "$t_{11}$"), 4: ("#c0392b", "--", "$t_{22}$"), 8: ("#2d7d46", "-.", "$t_{33}$")}
for i, (c, ls, lab) in sty.items():
    a2.plot(ts, sl[i], color=c, ls=ls, lw=1.6, label=lab)
    k = np.argmax(sl[i]); a2.plot(ts[k], sl[i][k], "o", ms=4, color=c)
a2.axhline(best_v, color="#6B6B6B", lw=0.8, ls=":", label="vertex maximum")
a2.set_ylim(min(v.min() for v in sl.values()) - 0.03, 2.93)
a2.set_xlabel("parameter $t_{ii}$ (others at the optimum)"); a2.set_ylabel("max Im λ")
a2.set_title("Slices through the optimum", loc="left"); a2.legend(loc="lower left", fontsize=7)
for ax, L, dx in ((a1, "a", -0.18), (a2, "b", -0.18)):
    ax.text(dx, 1.04, L, transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.savefig("fig_exampleD.png", dpi=300, bbox_inches="tight")
