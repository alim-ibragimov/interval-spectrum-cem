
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
