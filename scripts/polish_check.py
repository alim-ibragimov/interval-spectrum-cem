import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np
from interval_eig_mc import to_mid_rad
from interval_spectrum_mc import cem_boundary, cem_boundary_polished
from mizukoshi_compare import EX, ext
from benchmarks import EXAMPLES
allex = dict(EX); allex.update({k.split(" (")[0]: v for k, v in EXAMPLES.items()})
res = {}
for name, M in allex.items():
    Ac, AD = to_mid_rad(M)
    p, c, b = cem_boundary(Ac, AD, rng=np.random.default_rng(1))
    p2, c2, b2 = cem_boundary_polished(Ac, AD, rng=np.random.default_rng(1))
    res[name] = {"CEM_vertices": ext(np.r_[p, c]), "CEM+polish": ext(np.r_[p2, c2]), "evals": [b, b2]}
    print(name, res[name])
json.dump(res, open("polish_check.json", "w"), ensure_ascii=False, indent=1)
