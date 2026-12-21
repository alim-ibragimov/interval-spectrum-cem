import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
"""
Benchmark examples from the literature: inner approximations (Monte Carlo, vertices, CEM)
versus outer bounds (Rohn 1998; Hladík + Hertz). Result: the gap that contains the true boundary.
"""
import json, itertools
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from outer_bounds import hladik_box
from interval_eig_mc import to_mid_rad
from interval_spectrum_mc import cem_boundary_polished as cem_boundary

EXAMPLES = {
    "Example A (4×4; Wang–Michel–Liu, 1994)":
        [[[-3, -2], [4, 5], [4, 6], [-1, 1.5]], [[-4, -3], [-4, -3], [-4, -3], [1, 2]],
         [[-5, -4], [2, 3], [-5, -4], [-1, 0]], [[-1, 0.1], [0, 1], [1, 2], [-4, 2.5]]],
    "Example B (3×3; Petkovski, 1991)":
        [[0, -1, -1], [2, [-1.399, -0.001], 0], [1, 0.5, -1]],
    "Example C (3×3; Xiao–Unbehauen, 2000)":
        [[-1, 0, [-1, 1]], [0, -1, [-1, 1]], [[-1, 1], [-1, 1], 0.1]],
}
GRAY, BLUE, ORANGE, YELLOW, AQUA, TEXT = "#8a8a8a", "#257de0", "#f47230", "#f2a600", "#00b894", "#333333"


def all_vertices(Ac, AD):
    free = np.flatnonzero(AD.ravel() > 0)
    n = Ac.shape[0]; out = []
    for s in itertools.product([-1.0, 1.0], repeat=len(free)):
        S = np.zeros(n * n); S[free] = s
        out.append(np.linalg.eigvals(Ac + AD * S.reshape(n, n)))
    return np.concatenate(out)


def main():
    rng = np.random.default_rng(0)
    rows = []
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.6), dpi=150)
    for ax, (name, M) in zip(axs, EXAMPLES.items()):
        Ac, AD = to_mid_rad(M)
        uni = np.linalg.eigvals(Ac + AD * rng.uniform(-1, 1, (200_000,) + Ac.shape)).ravel()
        ver = all_vertices(Ac, AD)
        cp, cc, budget = cem_boundary(Ac, AD, rng=rng)
        inner = np.concatenate([uni, ver, cp, cc])
        ib = (inner.real.min(), inner.real.max(), inner.imag.min(), inner.imag.max())
        rohn, hertz = hladik_box(Ac, AD, "rohn"), hladik_box(Ac, AD, "hertz")
        rows.append({"example": name, "vertices": int(len(ver) // Ac.shape[0]),
                     "inner [Re_min, Re_max, Im_max]": [round(ib[0], 4), round(ib[1], 4), round(ib[3], 4)],
                     "Rohn": [round(v, 4) for v in (rohn[0], rohn[1], rohn[3])],
                     "Hladik+Hertz": [round(v, 4) for v in (hertz[0], hertz[1], hertz[3])],
                     "gap Hertz−inner [Re_min, Re_max, Im_max]": [round(ib[0] - hertz[0], 4), round(hertz[1] - ib[1], 4),
                                                                 round(hertz[3] - ib[3], 4)]})
        ax.scatter(uni.real, uni.imag, s=1, c=GRAY, lw=0, alpha=.4, rasterized=True)
        ax.scatter(ver.real, ver.imag, s=10, c=BLUE, lw=0, zorder=4)
        ax.scatter(cp.real, cp.imag, s=12, c=ORANGE, ec="white", lw=.6, zorder=5)
        for b, c, ls in [(rohn, YELLOW, "--"), (hertz, AQUA, "-")]:
            ax.add_patch(Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], fill=False, ec=c, lw=1.8, ls=ls))
        ax.add_patch(Rectangle((ib[0], ib[2]), ib[1] - ib[0], ib[3] - ib[2], fill=False, ec=ORANGE, lw=1.2, ls=":"))
        ax.set_title(name, fontsize=10, color=TEXT)
        ax.set_aspect("equal"); ax.grid(color="#e6e6e6", lw=.6); ax.set_axisbelow(True)
        ax.axhline(0, color="#bbb", lw=.6); ax.axvline(0, color="#bbb", lw=.6)
        ax.set_xlabel("Re λ", color=TEXT)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axs[0].set_ylabel("Im λ", color=TEXT)
    h = [plt.Line2D([], [], marker="o", ls="", color=GRAY, label="Uniform Monte Carlo (200 000)"),
         plt.Line2D([], [], marker="o", ls="", color=BLUE, label="All vertices"),
         plt.Line2D([], [], marker="o", ls="", color=ORANGE, label="CEM boundary search"),
         plt.Line2D([], [], color=ORANGE, ls=":", lw=1.2, label="Inner rectangle"),
         plt.Line2D([], [], color=AQUA, lw=1.8, label="Outer: Hladík + Hertz"),
         plt.Line2D([], [], color=YELLOW, ls="--", lw=1.8, label="Outer: Rohn (1998)")]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig("fig4_benchmarks.png")
    json.dump(rows, open("benchmarks.json", "w"), ensure_ascii=False, indent=1)
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
