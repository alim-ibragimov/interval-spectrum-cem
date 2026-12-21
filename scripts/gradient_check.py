import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
"""Finite-difference check of the analytic eigenvalue gradient used by SIGN and L-BFGS-B (revision).
120 random interior points T in (-1,1)^{n x n}, n = 4, 6, 8 (40 each), random direction theta.
Central differences with step h = 1e-6 in every free entry; relative error ||g_fd - g|| / ||g||.
Points are grouped by the gap between the active branch and the next one.
Run:  python scripts/gradient_check.py   (a few seconds). Output: gradient_check.csv."""
import csv
import numpy as np
import cem_core as cc

H = 1e-6
rng = np.random.default_rng(2026)
rows = []
for n in (4, 6, 8):
    for k in range(40):
        Ac, AD = cc.make_matrix(n, 0.15, 500 + k)
        T = rng.uniform(-0.95, 0.95, (n, n)); th = rng.uniform(0, 2 * np.pi)
        f0, lam, G, gap = cc.grad_T(Ac, AD, T, th)
        if G is None:
            continue
        Gfd = np.zeros_like(T)
        for i in range(n):
            for j in range(n):
                E = np.zeros_like(T); E[i, j] = H
                fp = cc.grad_T(Ac, AD, T + E, th)[0]; fm = cc.grad_T(Ac, AD, T - E, th)[0]
                Gfd[i, j] = (fp - fm) / (2 * H)
        rel = np.linalg.norm(Gfd - G) / np.linalg.norm(G)
        rows.append(dict(n=n, point=k, gap=gap, rel_error=rel))

rel = np.array([r["rel_error"] for r in rows]); gap = np.array([r["gap"] for r in rows])
print(f"points: {len(rows)}")
print(f"relative error: median {np.median(rel):.2e}, 95th pct {np.percentile(rel, 95):.2e}, max {rel.max():.2e}")
for lo, hi in [(0, 1e-3), (1e-3, 1e-1), (1e-1, np.inf)]:
    m = (gap >= lo) & (gap < hi)
    if m.any():
        print(f"gap in [{lo:g}, {hi:g}): {m.sum()} points, max error {rel[m].max():.2e}")
with open("gradient_check.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
