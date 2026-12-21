import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
"""Expanded series (revision): 200 random matrices (n = 4, 6, 8, 10; r = 5 %, 15 %; 25 each),
5 seeds per matrix, ablation variants A-F of cem_core.run_all, and baselines at the budget of variant E.
Run from an empty folder:  python ../scripts/revision_series_job.py   (about 16 min on 2 cores)
Output: revision_series_raw.json (support functions in 72 directions)."""
import time, numpy as np
import cem_core as cc
SEEDS = range(5)

def all_vertices_support(Ac, AD):
    n = Ac.shape[0]; m = n*n; best = np.full(72, -np.inf)
    for s in range(0, 2**m, 20000):
        idx = np.arange(s, min(s+20000, 2**m))
        S = (((idx[:, None] >> np.arange(m)) & 1)*2.0 - 1).reshape(-1, n, n)
        best = np.maximum(best, cc.support(np.linalg.eigvals(Ac + AD*S).ravel()))
    return best

def job(args):
    n, r, k = args
    Ac, AD = cc.make_matrix(n, r, k)
    H, B, T = {}, {}, {}
    for sd in SEEDS:
        t = time.time(); out, bud, _ = cc.run_all(Ac, AD, seed=1000*k + sd); dt = time.time() - t
        for v, z in out.items():
            H[f'{v}_s{sd}'] = cc.support(z); B[f'{v}_s{sd}'] = bud[v]
        T[f's{sd}'] = dt
    budget = B['E_s0']
    rng = np.random.default_rng(7*k + n)
    for name, kind, N in [('uniform', 'uniform', budget), ('vertex', 'vertex', budget), ('vertex10', 'vertex', 10*budget)]:
        H[name] = cc.support(cc.sample(Ac, AD, N, rng, kind)); B[name] = N
    if n == 4:
        H['allvert'] = all_vertices_support(Ac, AD)
    return dict(n=n, r=r, k=k, H={a: b.tolist() for a, b in H.items()}, B=B, T=T)


if __name__ == "__main__":
    import json, itertools
    from multiprocessing import Pool
    grid = list(itertools.product([4, 6, 8, 10], [0.05, 0.15], range(25)))
    t0 = time.time()
    with Pool() as pool:
        res = pool.map(job, grid)
    json.dump(res, open("revision_series_raw.json", "w"))
    print("matrices:", len(res), "time", round(time.time() - t0), "s")
