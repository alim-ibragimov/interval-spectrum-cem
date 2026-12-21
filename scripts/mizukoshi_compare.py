import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
"""Comparison with Mizukoshi, Salles Neto, Lodwick (2026), Comput. Appl. Math. 45:127:
Example 6 (Deif 1991, 3×3) and Example 7 (5×5, Hladík et al.)."""
import time, json, itertools
import numpy as np
from interval_eig_mc import to_mid_rad
from interval_spectrum_mc import cem_boundary_polished as cem_boundary
from outer_bounds import hladik_box

EX = {
 "Ex6_Deif_3x3": [[[0,2],0,[-3,-1]],[[-1,3],[-2,4],[-1,1]],[[-2,2],1,[1,3]]],
 "Ex7_5x5": [[[-5,-4],[-9,-8],[14,15],[4.6,5],[-1.2,-1]],
             [[17,18],[17,18],[1,2],[4,5],[10,11]],
             [[17,17.2],[-3.5,-2.7],[1.9,2.1],[-13,-12],[6,6.4]],
             [[18,19],[2,3],[18,19],[5,6],[6,7]],
             [[13,14],[18,19],[9,10],[-18,-17],[10,11]]],
}

def ext(z):
    return dict(Re_min=round(float(z.real.min()),4), Re_max=round(float(z.real.max()),4),
                Im_max=round(float(z.imag.max()),4))

def all_vertices(Ac, AD, chunk=200_000):
    free = np.flatnonzero(AD.ravel() > 0); n = Ac.shape[0]; m = len(free)
    best = None
    lo_re, hi_re, hi_im = np.inf, -np.inf, -np.inf
    for s in range(0, 2**m, chunk):
        idx = np.arange(s, min(s+chunk, 2**m))
        bits = ((idx[:, None] >> np.arange(m)) & 1) * 2.0 - 1
        S = np.zeros((len(idx), n*n)); S[:, free] = bits
        w = np.linalg.eigvals(Ac + AD*S.reshape(-1, n, n))
        lo_re = min(lo_re, w.real.min()); hi_re = max(hi_re, w.real.max()); hi_im = max(hi_im, w.imag.max())
    return dict(Re_min=round(lo_re,4), Re_max=round(hi_re,4), Im_max=round(hi_im,4)), 2**m

def main():
  out = {}
  rng = np.random.default_rng(0)
  for name, M in EX.items():
      Ac, AD = to_mid_rad(M)
      t = time.time(); p, c, b = cem_boundary(Ac, AD, rng=rng); tc = time.time()-t
      uni = np.linalg.eigvals(Ac + AD*rng.uniform(-1,1,(b,)+Ac.shape)).ravel()
      t = time.time(); ex, nv = all_vertices(Ac, AD); tv = time.time()-t
      out[name] = {"CEM": ext(np.r_[p,c]), "CEM_time_s": round(tc,2), "CEM_evals": int(b),
                   "uniform_MC_same_budget": ext(uni),
                   "all_vertices": ex, "n_vertices": nv, "vertices_time_s": round(tv,1),
                   "Rohn": [round(v,4) for v in hladik_box(Ac,AD,"rohn")],
                   "Hladik_Hertz": [round(v,4) for v in hladik_box(Ac,AD,"hertz")]}
      print(name, json.dumps(out[name], ensure_ascii=False))
  json.dump(out, open("mizukoshi_compare.json","w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
  main()
