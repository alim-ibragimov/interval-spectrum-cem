"""
Спектральное множество интервального пучка  A x = λ B x  (при B = I — обычная задача).
Матрицы задаются как в исходном коде: элемент — [нижний, верхний] или число.

Методы (внутренние аппроксимации — все точки принадлежат спектральному множеству):
  uniform  — равномерный Монте-Карло (векторизованный);
  vertex   — Монте-Карло по вершинам интервальных элементов;
  cem      — обучаемый поиск границы КАЖДОЙ компоненты множества: для направлений θ
             метод кросс-энтропии подбирает знаки элементов, затем градиентное уточнение.
Компоненты (ветви) спектра находятся кластеризацией: связные компоненты на сетке занятости.
Внешняя оценка (если B точечная): прямоугольник Бендиксона–Рона для B^{-1}A.

Запуск:  python interval_eig_mc.py
"""
import time
import json
import numpy as np
import scipy.linalg as sla
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ------------------------------------------------------------------ данные пользователя
A = [
    [[-3, -2], [4, 5], [4, 6], [-1, 1.5]],
    [[-4, -3], [-4, -3], [-4, -3], [1, 2]],
    [[-5, -4], [2, 3], [-5, -4], [-1, 0]],
    [[-1, 0.1], [0, 1], [1, 2], [-4, 2.5]],
]
B = [
    [[1, 1], 0, 0, 0],
    [0, [1, 1], 0, 0],
    [0, 0, [1, 1], 0],
    [0, 0, 0, [1, 1]],
]

N_MC = 100_000          # как в исходном коде
N_DIRS = 24             # направлений на компоненту для CEM
POP, ITERS, ELITE = 40, 8, 0.15

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, GRID = "#333333", "#e6e6e6"


def to_mid_rad(M):
    lo = np.array([[x[0] if isinstance(x, list) else x for x in r] for r in M], float)
    hi = np.array([[x[1] if isinstance(x, list) else x for x in r] for r in M], float)
    if np.any(lo > hi):
        raise ValueError("нижняя граница больше верхней")
    return (lo + hi) / 2, (hi - lo) / 2


Ac, AD = to_mid_rad(A)
Bc, BD = to_mid_rad(B)
n = Ac.shape[0]
B_POINT = not BD.any()


# ------------------------------------------------------------------ собственные значения
def eig_batch(SA, SB):
    """SA, SB — (N,n,n) матрицы ±1/[-1,1]; возвращает (N,n) собственных значений."""
    Am = Ac + AD * SA
    Bm = Bc + BD * SB
    return np.linalg.eigvals(np.linalg.solve(Bm, Am))


def sample(N, rng, kind):
    shape = (N, n, n)
    if kind == "uniform":
        SA, SB = rng.uniform(-1, 1, shape), rng.uniform(-1, 1, shape)
    else:
        SA, SB = rng.choice([-1.0, 1.0], shape), rng.choice([-1.0, 1.0], shape)
    out = []
    for i in range(0, N, 20_000):     # пакетами, чтобы не расходовать память
        out.append(eig_batch(SA[i:i + 20_000], SB[i:i + 20_000]).ravel())
    return np.concatenate(out)


# ------------------------------------------------------------------ компоненты спектра
def find_components(z, res=400, dilate=3):
    """Связные компоненты на сетке занятости -> метка для каждой точки."""
    x0, x1, y0, y1 = z.real.min(), z.real.max(), z.imag.min(), z.imag.max()
    pad = 0.02 * max(x1 - x0, y1 - y0)
    x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
    ix = ((z.real - x0) / (x1 - x0) * (res - 1)).astype(int)
    iy = ((z.imag - y0) / (y1 - y0) * (res - 1)).astype(int)
    occ = np.zeros((res, res), bool)
    occ[iy, ix] = True
    grown = ndimage.binary_dilation(occ, iterations=dilate)
    lab, k = ndimage.label(grown)
    labels = lab[iy, ix] - 1
    # упорядочить компоненты по убыванию Im центра, затем по Re
    cent = [z[labels == j].mean() for j in range(k)]
    order = sorted(range(k), key=lambda j: (-round(cent[j].imag, 1), cent[j].real))
    remap = {old: new for new, old in enumerate(order)}
    return np.vectorize(remap.get)(labels), k


def occupied_area(z, extent, res=600):
    x0, x1, y0, y1 = extent
    ix = np.clip(((z.real - x0) / (x1 - x0) * res).astype(int), 0, res - 1)
    iy = np.clip(((z.imag - y0) / (y1 - y0) * res).astype(int), 0, res - 1)
    occ = np.zeros((res, res), bool)
    occ[iy, ix] = True
    return occ.sum() * (x1 - x0) * (y1 - y0) / res ** 2


# ------------------------------------------------------------------ CEM по компонентам
class Component:
    def __init__(self, pts):
        self.tree = cKDTree(np.column_stack([pts.real, pts.imag]))


def assign(W, trees):
    """Метка компоненты для каждого собственного значения (ближайшая выборочная точка)."""
    P = np.column_stack([W.real.ravel(), W.imag.ravel()])
    d = np.stack([t.tree.query(P)[0] for t in trees], axis=1)
    return d.argmin(axis=1).reshape(W.shape)


def objective(W, lab, k, th):
    s = np.real(np.exp(-1j * th) * W)
    s = np.where(lab == k, s, -np.inf)
    j = s.argmax(axis=-1)
    return s[np.arange(len(W)), j] if W.ndim == 2 else s[j], j


def grad_signs(SA, SB, k_idx, th):
    """Градиент Re(e^{-iθ}λ) для пучка: dλ = y^H(dA − λ dB)x / (y^H B x)."""
    Am, Bm = Ac + AD * SA, Bc + BD * SB
    w, vl, vr = sla.eig(Am, Bm, left=True, right=True)
    lam_target = k_idx
    j = np.argmin(abs(w - lam_target))
    x, y = vr[:, j], vl[:, j]
    den = np.vdot(y, Bm @ x)
    if abs(den) < 1e-13:
        return None
    G = np.outer(np.conj(y), x) / den * np.exp(-1j * th)
    return np.where(np.real(G) >= 0, 1.0, -1.0), np.where(np.real(-w[j] * G) >= 0, 1.0, -1.0)


def cem_component(k, trees, rng, n_dirs=N_DIRS):
    pts, allw, evals = [], [], 0
    P_prev = (np.full((n, n), .5), np.full((n, n), .5))
    for th in np.linspace(0, 2 * np.pi, n_dirs, endpoint=False):
        PA, PB = (.5 * P_prev[0] + .25, .5 * P_prev[1] + .25)
        best = (-np.inf, None, None, None)
        n_el = max(2, int(ELITE * POP))
        for _ in range(ITERS):
            SA = np.where(rng.random((POP, n, n)) < PA, 1., -1.)
            SB = np.where(rng.random((POP, n, n)) < PB, 1., -1.)
            W = eig_batch(SA, SB); evals += POP
            allw.append(W.ravel())
            lab = assign(W, trees)
            f, j = objective(W, lab, k, th)
            el = np.argsort(f)[-n_el:]
            el = el[np.isfinite(f[el])]
            if len(el) == 0:
                continue
            PA = np.clip(.3 * PA + .7 * (SA[el] > 0).mean(0), .02, .98)
            PB = np.clip(.3 * PB + .7 * (SB[el] > 0).mean(0), .02, .98)
            if f[el[-1]] > best[0]:
                b = el[-1]
                best = (f[b], W[b, j[b]], SA[b], SB[b])
        if best[1] is None:
            continue
        # градиентное уточнение: переход в вершину по знаку градиента
        fbest, lam, SA, SB = best
        for _ in range(15):
            g = grad_signs(SA, SB, lam, th); evals += 1
            if g is None:
                break
            SA2, SB2 = g[0], (g[1] if not B_POINT else SB)
            W = eig_batch(SA2[None], SB2[None]); evals += 1
            lab = assign(W, trees)
            f, j = objective(W, lab, k, th)
            if not np.isfinite(f[0]) or f[0] <= fbest + 1e-12:
                break
            fbest, lam, SA, SB = f[0], W[0, j[0]], SA2, SB2
        pts.append(lam)
        P_prev = (PA, PB)
    return np.array(pts), np.concatenate(allw), evals


# ------------------------------------------------------------------ внешняя оценка
def bendixson_rohn_box():
    """Для точечной B: M = Bc^{-1}A ⊆ [Mc ± |Bc^{-1}| AD], далее Бендиксон + Вейль."""
    Bi = np.linalg.inv(Bc)
    Mc, MD = Bi @ Ac, abs(Bi) @ AD
    Sc, SD = (Mc + Mc.T) / 2, (MD + MD.T) / 2
    Kc = (Mc - Mc.T) / 2
    ev = np.linalg.eigvalsh(Sc)
    r = max(abs(np.linalg.eigvalsh(SD)))
    im = np.linalg.norm(Kc, 2) + r
    return ev[0] - r, ev[-1] + r, -im, im


def bbox(z):
    return z.real.min(), z.real.max(), z.imag.min(), z.imag.max()


# ------------------------------------------------------------------ main
def main():
    rng = np.random.default_rng(1)
    t0 = time.time(); uni = sample(N_MC, rng, "uniform"); t_uni = time.time() - t0
    t0 = time.time(); ver = sample(N_MC, rng, "vertex"); t_ver = time.time() - t0

    base = np.concatenate([uni, ver])
    labels, K = find_components(base)
    # мелкие «островки» (<0.5% точек, редкие вершинные выборки) присоединяем к ближайшей крупной компоненте
    sizes = np.bincount(labels, minlength=K)
    big = [k for k in range(K) if sizes[k] >= 0.005 * len(base)]
    big_trees = [Component(base[labels == k]) for k in big]
    small = ~np.isin(labels, big)
    if small.any():
        labels[small] = np.array(big)[assign(base[small][None, :], big_trees)[0]]
    remap = {old: new for new, old in enumerate(big)}
    labels = np.vectorize(remap.get)(labels); K = len(big)
    lab_uni, lab_ver = labels[:len(uni)], labels[len(uni):]
    trees = [Component(base[labels == k]) for k in range(K)]

    t0 = time.time()
    cem_pts, cem_all, budget = [], [], 0
    for k in range(K):
        p, a, e = cem_component(k, trees, rng)
        cem_pts.append(p); cem_all.append(a); budget += e
    t_cem = time.time() - t0
    cem_cloud = np.concatenate(cem_all)
    lab_cem = assign(cem_cloud, trees)

    # ---------- полный перебор вершин (эталон для малых n)
    exact, lab_ex = None, None
    free = np.flatnonzero(np.r_[AD.ravel(), BD.ravel()] > 0)
    if len(free) <= 20:
        t0 = time.time()
        bits = ((np.arange(2 ** len(free))[:, None] >> np.arange(len(free))) & 1) * 2.0 - 1
        S = np.zeros((len(bits), 2 * n * n)); S[:, free] = bits
        SA, SB = S[:, :n * n].reshape(-1, n, n), S[:, n * n:].reshape(-1, n, n)
        exact = np.concatenate([eig_batch(SA[i:i + 20000], SB[i:i + 20000]).ravel()
                                for i in range(0, len(S), 20000)])
        lab_ex = assign(exact[None, :], trees)[0]
        t_exact = time.time() - t0
    # равные бюджеты: Монте-Карло с тем же числом вычислений, что у CEM
    uni_b, ver_b = sample(budget, rng, "uniform"), sample(budget, rng, "vertex")

    # ---------- таблица прямоугольников по компонентам
    rows = []
    for k in range(K):
        bu, bv = bbox(uni[lab_uni == k]), bbox(ver[lab_ver == k])
        bc = bbox(np.concatenate([cem_pts[k], cem_cloud[lab_cem == k]]))
        bx = bbox(exact[lab_ex == k]) if exact is not None else None
        area = lambda b: (b[1] - b[0]) * max(b[3] - b[2], 0)
        rows.append({"component": k + 1,
                     "uniform": [round(v, 3) for v in bu],
                     "vertex": [round(v, 3) for v in bv],
                     "cem": [round(v, 3) for v in bc],
                     "all_vertices": [round(v, 3) for v in bx] if bx else None,
                     "Re-width uniform/vertex/cem": [round(bu[1] - bu[0], 3), round(bv[1] - bv[0], 3), round(bc[1] - bc[0], 3)]})
    box = bendixson_rohn_box() if B_POINT else None

    allz = np.concatenate([uni, ver, cem_cloud])
    ext = (allz.real.min() - .5, allz.real.max() + .5, allz.imag.min() - .5, allz.imag.max() + .5)
    if box:
        ext = (min(ext[0], box[0] - .3), max(ext[1], box[1] + .3), min(ext[2], box[2] - .3), max(ext[3], box[3] + .3))
    cem_union = np.concatenate([cem_cloud, *cem_pts])
    report = {
        "components": K,
        "time_s": {"uniform": round(t_uni, 2), "vertex": round(t_ver, 2), "cem": round(t_cem, 2)},
        "eig_evaluations": {"uniform": N_MC, "vertex": N_MC, "cem": budget},
        "max Re λ (устойчивость)": {"uniform": round(uni.real.max(), 4), "vertex": round(ver.real.max(), 4),
                                    "cem": round(cem_union.real.max(), 4),
                                    "all_vertices": round(exact.real.max(), 4) if exact is not None else None},
        "max Re λ при равном бюджете CEM": {"uniform": round(uni_b.real.max(), 4), "vertex": round(ver_b.real.max(), 4)},
        "all_vertices": {"count": int(len(exact) // n), "time_s": round(t_exact, 2)} if exact is not None else None,
        "boxes_by_component [Re_min, Re_max, Im_min, Im_max]": rows,
        "outer_box_Bendixson_Rohn": [round(v, 3) for v in box] if box else None,
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))
    with open("report_4x4.json", "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    # ---------- рис. 1: компоненты (исправленная версия исходного рисунка)
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    for k in range(K):
        z = uni[lab_uni == k]
        ax.scatter(z.real, z.imag, s=1, c=SERIES[k], lw=0, rasterized=True)
        b = bbox(z)
        ax.add_patch(Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], fill=False, ec=SERIES[k], lw=1.2))
        ax.annotate(f"компонента {k + 1}", (b[1], b[3]), xytext=(4, 2), textcoords="offset points",
                    fontsize=8, color=TEXT)
    ax.set_title(f"Равномерный Монте-Карло (N={N_MC:,}) — компоненты найдены кластеризацией".replace(",", " "),
                 fontsize=10, color=TEXT)
    _style(ax, ext); fig.tight_layout(); fig.savefig("fig1_components.png"); plt.close(fig)

    # ---------- рис. 2: сравнение методов
    fig, ax = plt.subplots(figsize=(7.5, 7), dpi=150)
    ax.scatter(ver.real, ver.imag, s=1.2, c=SERIES[0], lw=0, alpha=.5, rasterized=True)
    ax.scatter(uni.real, uni.imag, s=1, c="#8a8a8a", lw=0, alpha=.5, rasterized=True)
    for k in range(K):
        p = np.concatenate([cem_pts[k], cem_cloud[lab_cem == k]])
        P = np.column_stack([p.real, p.imag])
        if len(P) >= 3 and np.ptp(P[:, 1]) > 1e-9:
            h = ConvexHull(P); v = np.r_[h.vertices, h.vertices[0]]
            ax.plot(P[v, 0], P[v, 1], color=SERIES[1], lw=1.8)
        else:
            ax.plot([P[:, 0].min(), P[:, 0].max()], [0, 0], color=SERIES[1], lw=1.8)
        ax.scatter(cem_pts[k].real, cem_pts[k].imag, s=14, c=SERIES[1], ec="white", lw=.7, zorder=5)
    if box:
        ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2],
                               fill=False, ec=SERIES[3], lw=2, ls="--"))
    h = [plt.Line2D([], [], marker="o", ls="", color="#8a8a8a", label=f"Равномерный Монте-Карло ({N_MC:,})".replace(",", " ")),
         plt.Line2D([], [], marker="o", ls="", color=SERIES[0], label=f"Вершинный Монте-Карло ({N_MC:,})".replace(",", " ")),
         plt.Line2D([], [], marker="o", color=SERIES[1], lw=1.8, label=f"CEM-поиск границы ({budget:,} выч.)".replace(",", " "))]
    if box:
        h.append(plt.Line2D([], [], color=SERIES[3], lw=2, ls="--", label="Внешняя оценка Бендиксона–Рона"))
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8, frameon=False)
    ax.set_title("Внутренние аппроксимации и внешняя оценка", fontsize=10, color=TEXT)
    _style(ax, ext); fig.tight_layout(); fig.savefig("fig2_methods.png"); plt.close(fig)


def _style(ax, ext):
    ax.axhline(0, color="#bbbbbb", lw=.6); ax.axvline(0, color="#bbbbbb", lw=.6)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
    ax.set_xlabel("Re λ", color=TEXT); ax.set_ylabel("Im λ", color=TEXT)
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


if __name__ == "__main__":
    main()
