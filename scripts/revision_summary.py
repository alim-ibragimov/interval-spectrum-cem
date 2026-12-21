"""Tables and the ablation figure from the revision runs (revision_series_raw.json, revision_sens_raw.json).
Run from the folder that holds these files (e.g. results/):  python ../scripts/revision_summary.py
Output: revision_series_long.csv, revision_ablation_summary.csv, revision_sensitivity_summary.csv, fig_ablation.png.
Shortfall = 100 * mean over 72 directions of (h_ref - h)/width, h_ref = best over all methods and seeds
(and all vertices for n = 4), width(theta) = h_ref(theta) + h_ref(theta + pi)."""
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter


def shortfall_rows(res):
    rows = []
    for r in res:
        H = {k: np.array(v) for k, v in r["H"].items()}
        ref = np.max(np.stack(list(H.values())), axis=0); width = ref + np.roll(ref, -36)
        for k, h in H.items():
            if k == "allvert":
                continue
            method, seed = k.split("_s") if "_s" in k else (k, "0")
            rows.append(dict(n=r["n"], r=r["r"], mat=r["k"], method=method, seed=int(seed),
                             shortfall=100 * np.mean((ref - h) / width), maxre_gap=ref[0] - h[0], budget=r["B"][k]))
    return pd.DataFrame(rows)


d = shortfall_rows(json.load(open("revision_series_raw.json")))
d.to_csv("revision_series_long.csv", index=False)

rows = []
for (n, r), g in d[d.method.isin(list("ABCDEF"))].groupby(["n", "r"]):
    for m in "ABCDEF":
        gm = g[g.method == m]; per_mat = gm.groupby("mat").shortfall.mean()
        ci = stats.t.ppf(0.975, len(per_mat) - 1) * per_mat.std(ddof=1) / np.sqrt(len(per_mat))
        rows.append(dict(n=n, r=r, method=m, mean=gm.shortfall.mean(), median=gm.shortfall.median(),
                         p95=np.percentile(gm.shortfall, 95), max=gm.shortfall.max(), ci95=ci,
                         seed_sd=gm.groupby("mat").shortfall.std().mean(), budget=gm.budget.mean(),
                         maxre_gap_max=gm.maxre_gap.max()))
abl = pd.DataFrame(rows); abl.to_csv("revision_ablation_summary.csv", index=False)
print(abl.pivot_table(index=["n", "r"], columns="method", values="mean").round(3).to_string())

for n in (4, 6, 8, 10):
    e = d[(d.method == "E") & (d.seed == 0) & (d.n == n)].set_index(["r", "mat"]).shortfall
    v = d[(d.method == "vertex10") & (d.n == n)].set_index(["r", "mat"]).shortfall.loc[e.index]
    print(f"n={n}: full algorithm better than vertex x10 on {(e < v).sum()}/{len(e)}, Wilcoxon p={stats.wilcoxon(e, v).pvalue:.1e}")

S = json.load(open("revision_sens_raw.json")); rows = []
for k, res_k in enumerate(S):
    H = {key: np.array(v["h"]) for key, v in res_k.items()}
    ref = np.max(np.stack(list(H.values())), 0); wd = ref + np.roll(ref, -36)
    for key, v in res_k.items():
        name, sd = key.split("|")
        rows.append(dict(mat=k, config=name, seed=int(sd), shortfall=100 * np.mean((ref - H[key]) / wd),
                         budget=v["budget"], time=v["time"]))
sens = pd.DataFrame(rows).groupby("config").agg(mean=("shortfall", "mean"), median=("shortfall", "median"),
                                                max=("shortfall", "max"), budget=("budget", "mean"), time=("time", "mean"))
sens.to_csv("revision_sensitivity_summary.csv"); print(sens.round(4).to_string())

summ = d.groupby(["n", "r", "method"]).shortfall.mean().unstack("method")
show = [("uniform", "uniform MC", "#9a9a9a", "v"), ("vertex10", "vertices ×10", "#6b6b6b", "^"),
        ("D", "SIGN+L-BFGS from centre", "#2d7d46", "D"), ("A", "CEM only", "#7f8fb5", "s"),
        ("B", "CEM+SIGN", "#4a6fb0", "P"), ("E", "full algorithm", "#c0392b", "o")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, r in zip(axs, [0.05, 0.15]):
    for m, lab, c, mk in show:
        y = summ.xs(r, level="r")[m]
        ax.plot(y.index, y.values, marker=mk, color=c, lw=2.2 if m == "E" else 1.1, ms=5, label=lab)
    ax.set_yscale("log"); ax.set_xticks([4, 6, 8, 10]); ax.set_xlabel("matrix order n")
    ax.set_title(f"radius r = {int(r * 100)} %", loc="left"); ax.margins(x=0.05)
axs[0].yaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1, 10]))
axs[0].yaxis.set_major_formatter(FixedFormatter(["0.001", "0.01", "0.1", "1", "10"]))
axs[0].set_ylim(8e-4, 20); axs[0].set_ylabel("mean shortfall, %")
axs[0].text(0.02, 0.97, "↓ lower = better", transform=axs[0].transAxes, va="top", fontsize=7, color="#6B6B6B")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.02)); fig.subplots_adjust(bottom=0.30)
for ax, L, dx in ((axs[0], "a", -0.2), (axs[1], "b", -0.06)):
    ax.text(dx, 1.04, L, transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.savefig("fig_ablation.png", dpi=300, bbox_inches="tight")
