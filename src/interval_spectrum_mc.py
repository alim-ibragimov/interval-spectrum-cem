"""
Визуализация спектрального множества вещественной несимметричной интервальной матрицы
    A = [Ac - AD, Ac + AD],   Λ(A) = {λ ∈ C : λ — собственное значение некоторой A ∈ A}.

Внутренние аппроксимации (точки, заведомо принадлежащие Λ(A)):
  1. uniform — равномерный Монте-Карло по элементам матрицы;
  2. vertex  — Монте-Карло по вершинам (элементы только на концах интервалов);
  3. cem     — обучаемый поиск границы: для каждого направления θ максимизируется
               Re(e^{-iθ} λ) методом кросс-энтропии (CEM) по знаковым матрицам
               + локальное уточнение по градиенту чувствительности собственного значения.

Внешние оболочки (содержат Λ(A), без учёта ошибок округления):
  - box       — прямоугольник Бендиксона–Рона (симметричная/кососимметричная части);
  - disk      — круг D(μ, ρ(mag(A − μI))), μ подбирается на вещественной оси;
  - hybrid    — box ∩ disk;
  - gershgorin — объединение интервальных кругов Гершгорина (по строкам).

Запуск:  python interval_spectrum_mc.py            (встроенный пример)
         python interval_spectrum_mc.py --n 6 --seed 3 --radius 0.2
"""
import argparse
import json

import numpy as np
import scipy.linalg as sla
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

# ---------------------------------------------------------------- цвета (фикс. порядок)
C_GRAY, C_BLUE, C_ORANGE, C_AQUA, C_YELLOW, C_MAGENTA = (
    "#b5b5b5", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
TEXT = "#333333"


# ================================================================ выборки
def sample_uniform(Ac, AD, N, rng):
    U = rng.uniform(-1.0, 1.0, size=(N,) + Ac.shape)
    return np.linalg.eigvals(Ac + AD * U).ravel()


def sample_vertex(Ac, AD, N, rng):
    S = rng.choice([-1.0, 1.0], size=(N,) + Ac.shape)
    return np.linalg.eigvals(Ac + AD * S).ravel()


def _score(A, theta):
    """max_k Re(e^{-iθ} λ_k(A)) и соответствующее λ."""
    w = np.linalg.eigvals(A)
    s = np.real(np.exp(-1j * theta) * w)
    k = np.argmax(s)
    return s[k], w[k]


def _grad(A, theta):
    """Градиент Re(e^{-iθ}λ) по элементам A (для простого λ): Re(e^{-iθ} ȳ_i x_j / (y^H x))."""
    w, vl, vr = sla.eig(A, left=True, right=True)
    k = np.argmax(np.real(np.exp(-1j * theta) * w))
    x, y = vr[:, k], vl[:, k]
    denom = np.vdot(y, x)
    if abs(denom) < 1e-14:  # почти кратное собственное значение
        return None
    return np.real(np.exp(-1j * theta) * np.outer(np.conj(y), x) / denom)


def local_refine(Ac, AD, A0, theta, max_iter=20):
    """Итерация A ← Ac + AD∘sign(∇): переход в «лучшую» вершину по линеаризации."""
    best_s, best_l = _score(A0, theta)
    A, evals = A0, 1
    for _ in range(max_iter):
        G = _grad(A, theta)
        evals += 1
        if G is None:
            break
        A_new = Ac + AD * np.where(G >= 0, 1.0, -1.0)
        s, l = _score(A_new, theta)
        evals += 1
        if s <= best_s + 1e-13:
            break
        A, best_s, best_l = A_new, s, l
    return best_s, best_l, A, evals


def cem_boundary(Ac, AD, n_dirs=72, pop=40, n_iter=8, elite_frac=0.15,
                 smooth=0.7, rng=None):
    """Для каждого направления θ: CEM по вероятностям знаков P_ij = P(s_ij = +1)."""
    rng = rng or np.random.default_rng(0)
    n = Ac.shape[0]
    n_elite = max(2, int(elite_frac * pop))
    thetas = np.linspace(0, 2 * np.pi, n_dirs, endpoint=False)
    P_prev = np.full((n, n), 0.5)
    pts, all_pts, evals = [], [], 0
    for th in thetas:
        P = 0.5 * P_prev + 0.25          # тёплый старт от соседнего направления
        best = (-np.inf, None, None)
        for _ in range(n_iter):
            S = np.where(rng.random((pop, n, n)) < P, 1.0, -1.0)
            W = np.linalg.eigvals(Ac + AD * S)          # (pop, n)
            evals += pop
            all_pts.append(W.ravel())
            sc = np.real(np.exp(-1j * th) * W)
            kmax = sc.argmax(axis=1)
            f = sc[np.arange(pop), kmax]
            idx = np.argsort(f)[-n_elite:]
            P = (1 - smooth) * P + smooth * (S[idx] > 0).mean(axis=0)
            P = np.clip(P, 0.02, 0.98)
            if f[idx[-1]] > best[0]:
                j = idx[-1]
                best = (f[j], W[j, kmax[j]], Ac + AD * S[j])
        s, lam, _, e = local_refine(Ac, AD, best[2], th)
        evals += e
        pts.append(lam)
        P_prev = P
    return np.array(pts), np.concatenate(all_pts), evals


# ================================================================ внешние оболочки
def bendixson_rohn_box(Ac, AD):
    """Re λ ∈ [λ_min(As_c) − ρ(As_Δ), λ_max(As_c) + ρ(As_Δ)],
       |Im λ| ≤ ||Ak_c||_2 + ρ(Ak_Δ);  As — симм., Ak — кососимм. часть."""
    As_c, As_d = (Ac + Ac.T) / 2, (AD + AD.T) / 2
    Ak_c = (Ac - Ac.T) / 2
    ev = np.linalg.eigvalsh(As_c)
    r = max(abs(np.linalg.eigvalsh(As_d)))
    im = np.linalg.norm(Ak_c, 2) + r      # ρ(Ak_Δ) = ρ(As_Δ), т.к. Ak_Δ = (AD+AD^T)/2
    return ev[0] - r, ev[-1] + r, -im, im


def best_disk(Ac, AD, n_grid=400):
    """|λ − μ| ≤ ρ(mag(A − μI)) для всех A ∈ A (Перрон–Фробениус)."""
    lo, hi = Ac - AD, Ac + AD
    d = np.diag(Ac)
    mus = np.linspace(d.min() - 1, d.max() + 1, n_grid)
    best = (np.inf, 0.0)
    for mu in mus:
        M = np.maximum(np.abs(lo - mu * np.eye(len(d))), np.abs(hi - mu * np.eye(len(d))))
        rho = max(abs(np.linalg.eigvals(M)))
        if rho < best[0]:
            best = (rho, mu)
    return best[1], best[0]


def gershgorin(Ac, AD):
    """Строковые круги: центр a_ii ∈ [lo_ii, hi_ii], радиус Σ_{j≠i} max|a_ij|."""
    lo, hi = Ac - AD, Ac + AD
    mag = np.maximum(abs(lo), abs(hi))
    R = mag.sum(axis=1) - np.diag(mag)
    return [(lo[i, i], hi[i, i], R[i]) for i in range(len(R))]


# ================================================================ площади (растр)
def region_masks(box, disk, gers, extent, res=900):
    x0, x1, y0, y1 = extent
    X, Y = np.meshgrid(np.linspace(x0, x1, res), np.linspace(y0, y1, res))
    cell = (x1 - x0) / (res - 1) * (y1 - y0) / (res - 1)
    m_box = (X >= box[0]) & (X <= box[1]) & (Y >= box[2]) & (Y <= box[3])
    m_disk = (X - disk[0]) ** 2 + Y ** 2 <= disk[1] ** 2
    m_g = np.zeros_like(X, bool)
    for a, b, r in gers:  # «стадион»: отрезок [a,b] на оси, раздутый на r
        xc = np.clip(X, a, b)
        m_g |= (X - xc) ** 2 + Y ** 2 <= r ** 2
    return {"box": m_box.sum() * cell, "disk": m_disk.sum() * cell,
            "hybrid": (m_box & m_disk).sum() * cell, "gershgorin": m_g.sum() * cell}


def hull_area(z):
    P = np.column_stack([z.real, z.imag])
    return ConvexHull(P).volume if len(P) >= 3 else 0.0


# ================================================================ main
def default_example(n=5, seed=7, radius=0.15):
    rng = np.random.default_rng(seed)
    Ac = rng.normal(size=(n, n))
    AD = radius * np.abs(Ac) + 0.05
    return Ac, AD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--radius", type=float, default=0.15)
    ap.add_argument("--dirs", type=int, default=72)
    ap.add_argument("--out", default="spectrum")
    a = ap.parse_args()

    Ac, AD = default_example(a.n, a.seed, a.radius)
    rng = np.random.default_rng(1)

    cem_pts, cem_all, budget = cem_boundary(Ac, AD, n_dirs=a.dirs, rng=rng)
    uni = sample_uniform(Ac, AD, budget, rng)
    ver = sample_vertex(Ac, AD, budget, rng)

    box = bendixson_rohn_box(Ac, AD)
    mu, rho = best_disk(Ac, AD)
    gers = gershgorin(Ac, AD)

    pad = 0.3
    ext = (min(box[0], mu - rho) - pad, max(box[1], mu + rho) + pad,
           min(box[2], -rho) - pad, max(box[3], rho) + pad)
    areas = region_masks(box, (mu, rho), gers, ext)
    inner = {"uniform": hull_area(uni), "vertex": hull_area(ver),
             "cem": hull_area(np.concatenate([cem_pts, cem_all]))}

    # ---------------- рис. 1: спектральное множество
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=150)
    for (lo_, hi_, r) in gers:
        xs = np.linspace(lo_ - r, hi_ + r, 400)
        yy = np.sqrt(np.clip(r ** 2 - (xs - np.clip(xs, lo_, hi_)) ** 2, 0, None))
        ax.plot(xs, yy, color=C_MAGENTA, lw=1); ax.plot(xs, -yy, color=C_MAGENTA, lw=1)
    ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2],
                           fill=False, ec=C_YELLOW, lw=2, ls="--"))
    ax.add_patch(Circle((mu, 0), rho, fill=False, ec=C_AQUA, lw=2, ls="--"))
    ax.scatter(ver.real, ver.imag, s=1.5, c=C_BLUE, lw=0, alpha=0.6, rasterized=True)
    ax.scatter(uni.real, uni.imag, s=1, c="#8a8a8a", lw=0, alpha=0.5, rasterized=True)
    order = np.argsort(np.angle(cem_pts - cem_pts.mean()))
    cp = cem_pts[order]
    ax.plot(np.r_[cp.real, cp.real[0]], np.r_[cp.imag, cp.imag[0]], color=C_ORANGE, lw=2)
    ax.scatter(cp.real, cp.imag, s=12, c=C_ORANGE, ec="white", lw=0.8, zorder=5)

    handles = [
        plt.Line2D([], [], marker="o", ls="", color="#8a8a8a", label=f"Монте-Карло, равномерно (N={budget})"),
        plt.Line2D([], [], marker="o", ls="", color=C_BLUE, label=f"Монте-Карло, вершины (N={budget})"),
        plt.Line2D([], [], marker="o", color=C_ORANGE, lw=2, label="CEM-поиск границы (выпуклая оболочка)"),
        plt.Line2D([], [], color=C_YELLOW, lw=2, ls="--", label="Прямоугольник Бендиксона–Рона"),
        plt.Line2D([], [], color=C_AQUA, lw=2, ls="--", label="Круг D(μ, ρ(mag(A−μI)))"),
        plt.Line2D([], [], color=C_MAGENTA, lw=1, label="Круги Гершгорина"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=False)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
    ax.set_xlabel("Re λ", color=TEXT); ax.set_ylabel("Im λ", color=TEXT)
    ax.set_title(f"Спектральное множество интервальной матрицы {a.n}×{a.n}", color=TEXT, fontsize=11)
    ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{a.out}_set.png"); plt.close(fig)

    # ---------------- рис. 2: площадь найденной части vs бюджет
    Ns = np.unique(np.logspace(2, np.log10(budget), 12).astype(int))
    rng2 = np.random.default_rng(2)
    au = [hull_area(sample_uniform(Ac, AD, N, rng2)) for N in Ns]
    av = [hull_area(sample_vertex(Ac, AD, N, rng2)) for N in Ns]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    ax.plot(Ns, au, color=C_GRAY, lw=2, marker="o", ms=5, label="Равномерный Монте-Карло")
    ax.plot(Ns, av, color=C_BLUE, lw=2, marker="o", ms=5, label="Вершинный Монте-Карло")
    cem_b, cem_a = [], []
    for pop, it in [(5, 4), (10, 4), (10, 8), (20, 8), (40, 8)]:
        p_, all_, b_ = cem_boundary(Ac, AD, n_dirs=a.dirs, pop=pop, n_iter=it,
                                    rng=np.random.default_rng(3))
        cem_b.append(b_); cem_a.append(hull_area(np.concatenate([p_, all_])))
    ax.plot(cem_b, cem_a, color=C_ORANGE, lw=2, marker="o", ms=5, label="CEM + уточнение (обучаемый поиск)")
    ax.axhline(areas["hybrid"], color=C_AQUA, lw=1.5, ls="--", label="Внешняя оценка: площадь box ∩ disk")
    ax.set_xscale("log"); ax.set_xlabel("Число вычислений собственных значений", color=TEXT)
    ax.set_ylabel("Площадь выпуклой оболочки", color=TEXT)
    ax.set_ylim(0, areas["hybrid"] * 1.1)
    ax.legend(fontsize=8, frameon=False, loc="center right")
    ax.grid(color="#e6e6e6", lw=0.6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{a.out}_budget.png"); plt.close(fig)

    report = {
        "n": a.n, "budget_eig_evaluations": int(budget),
        "inner_hull_area": {k: round(v, 4) for k, v in inner.items()},
        "outer_area": {k: round(v, 4) for k, v in areas.items()},
        "inner/hybrid ratio": {k: round(v / areas["hybrid"], 3) for k, v in inner.items()},
        "box": [round(float(v), 4) for v in box], "disk": [round(mu, 4), round(rho, 4)],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


# ================================================================ непрерывное уточнение
def continuous_polish(Ac, AD, T0, theta, maxiter=200):
    """Максимизация Re(e^{-iθ}λ) по T ∈ [-1,1]^{n×n} (A = Ac + AD∘T) методом L-BFGS-B
    с аналитическим градиентом. Нужна, т.к. экстремум может лежать внутри интервалов."""
    from scipy.optimize import minimize
    n = Ac.shape[0]
    free = np.flatnonzero(AD.ravel() > 0)

    def fg(t):
        T = np.zeros(n * n); T[free] = t
        A = Ac + AD * T.reshape(n, n)
        w, vl, vr = sla.eig(A, left=True, right=True)
        s = np.real(np.exp(-1j * theta) * w)
        k = np.argmax(s)
        den = np.vdot(vl[:, k], vr[:, k])
        if abs(den) < 1e-14:
            return -s[k], np.zeros(len(free))
        G = np.real(np.exp(-1j * theta) * np.outer(np.conj(vl[:, k]), vr[:, k]) / den) * AD
        return -s[k], -G.ravel()[free]

    t0 = T0.ravel()[free]
    r = minimize(fg, t0, jac=True, method="L-BFGS-B", bounds=[(-1, 1)] * len(free),
                 options={"maxiter": maxiter})
    T = np.zeros(n * n); T[free] = r.x
    A = Ac + AD * T.reshape(n, n)
    w = np.linalg.eigvals(A)
    k = np.argmax(np.real(np.exp(-1j * theta) * w))
    return w[k], r.nfev


def cem_boundary_polished(Ac, AD, n_dirs=72, rng=None, polish_iter=60, **kw):
    """CEM по вершинам + знаковое уточнение + непрерывное уточнение (L-BFGS-B) внутри интервалов.
    Уточнение стартует из вершины, найденной знаковым уточнением из центра, для каждого θ."""
    rng = rng or np.random.default_rng(0)
    pts, cloud, evals = cem_boundary(Ac, AD, n_dirs=n_dirs, rng=rng, **kw)
    out = []
    for th in np.linspace(0, 2 * np.pi, n_dirs, endpoint=False):
        _, _, Av, e = local_refine(Ac, AD, Ac, th); evals += e
        Tv = np.divide(Av - Ac, AD, out=np.zeros_like(Ac), where=AD > 0)
        lam, ne = continuous_polish(Ac, AD, Tv, th, maxiter=polish_iter); evals += ne
        out.append(lam)
    return np.r_[pts, np.array(out)], cloud, evals
