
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
