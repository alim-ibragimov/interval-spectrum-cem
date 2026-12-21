import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
"""
Серия экспериментов: вещественные несимметричные интервальные матрицы n = 4, 6, 8, 10.
Ac ~ N(0,1), AD = r·|Ac| + 0.01, r ∈ {0.05, 0.15}, по 5 матриц на комбинацию.
Методы при равном бюджете (число вычислений собственных значений = бюджет CEM):
  uniform, vertex, cem;  дополнительно vertex×10 (бюджет в 10 раз больше).
Эталон: опорная функция h*(θ) = максимум по всем методам (для n=4 — полный перебор вершин).
Метрика недобора: mean_θ (h*(θ) − h(θ)) / ширина(θ),  ширина(θ) = h*(θ) + h*(θ+π).
"""
import json, time, itertools
import numpy as np
from multiprocessing import Pool
from interval_spectrum_mc import cem_boundary_polished as cem_boundary, sample_uniform, sample_vertex

THETAS = np.linspace(0, 2 * np.pi, 72, endpoint=False)
ROT = np.exp(-1j * THETAS)[:, None]


def support(z):
    return np.max(np.real(ROT * z[None, :]), axis=1)


def all_vertices(Ac, AD):
    n = Ac.shape[0]; m = n * n
    out = []
    for start in range(0, 2 ** m, 20000):
        idx = np.arange(start, min(start + 20000, 2 ** m))
        S = (((idx[:, None] >> np.arange(m)) & 1) * 2.0 - 1).reshape(-1, n, n)
        out.append(np.linalg.eigvals(Ac + AD * S).ravel())
    return np.concatenate(out)


def run(args):
    n, r, seed = args
    rng = np.random.default_rng(1000 * n + seed + int(r * 100))
    Ac = rng.normal(size=(n, n)); AD = r * np.abs(Ac) + 0.01
    t = time.time(); pts, cloud, budget = cem_boundary(Ac, AD, rng=rng); t_cem = time.time() - t
    res = {"cem": np.concatenate([pts, cloud])}
    t = time.time(); res["uniform"] = sample_uniform(Ac, AD, budget, rng); t_u = time.time() - t
    res["vertex"] = sample_vertex(Ac, AD, budget, rng)
    t = time.time(); res["vertex×10"] = sample_vertex(Ac, AD, 10 * budget, rng); t_v10 = time.time() - t
    H = {k: support(v) for k, v in res.items()}
    href = np.max(np.stack(list(H.values())), axis=0)
    if n == 4:
        href = np.maximum(href, support(all_vertices(Ac, AD)))
    width = href + np.roll(href, -36)
    out = {"n": n, "r": r, "seed": seed, "budget": int(budget),
           "time": {"cem": t_cem, "uniform": t_u, "vertex×10": t_v10}}
    for k, h in H.items():
        out[k] = {"shortfall_%": float(100 * np.mean((href - h) / width)),
                  "maxRe_gap": float(href[0] - h[0])}
    return out


if __name__ == "__main__":
    grid = list(itertools.product([4, 6, 8, 10], [0.05, 0.15], range(5)))
    t0 = time.time()
    results = []
    with Pool() as p:
        for i, r in enumerate(p.imap_unordered(run, grid), 1):
            results.append(r); print(i, len(grid), r["n"], r["r"], round(time.time()-t0), flush=True)
    json.dump(results, open("experiments_raw.json", "w"), indent=1)
    print("total", round(time.time() - t0, 1), "s")
