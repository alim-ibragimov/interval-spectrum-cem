import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
"""One-at-a-time sensitivity of the CEM parameters K, M, I, rho, alpha (revision).
n = 8, r = 15 %, 12 matrices, 3 seeds, full algorithm (variant E).
Run from an empty folder:  python ../scripts/revision_sensitivity_job.py   (about 5 min on 2 cores)
Output: revision_sens_raw.json."""
import time, numpy as np
import cem_core as cc
BASE = dict(K=72, M=40, I=8, rho=0.15, alpha=0.7)
GRID = {'K': [36, 72, 144], 'M': [20, 40, 80], 'I': [4, 8, 12], 'rho': [0.10, 0.15, 0.20], 'alpha': [0.3, 0.5, 0.7]}
CONFIGS = [('base', BASE)] + [(f'{k}={v}', {**BASE, k: v}) for k, vs in GRID.items() for v in vs if v != BASE[k]]

def job(k):
    Ac, AD = cc.make_matrix(8, 0.15, 200 + k)
    res = {}
    for name, p in CONFIGS:
        for sd in range(3):
            t = time.time()
            out, bud, _ = cc.run_all(Ac, AD, seed=10*k + sd, variants=('E',), **p)
            res[f'{name}|{sd}'] = dict(h=cc.support(out['E']).tolist(), budget=bud['E'], time=time.time() - t)
    return res


if __name__ == "__main__":
    import json
    from multiprocessing import Pool
    t0 = time.time()
    with Pool() as pool:
        res = pool.map(job, range(12))
    json.dump(res, open("revision_sens_raw.json", "w"))
    print("done", round(time.time() - t0), "s")
