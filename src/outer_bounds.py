"""
Внешние оценки собственных значений вещественной интервальной матрицы A = [Ac − AD, Ac + AD]
по Хладику (сведение к симметричным интервальным матрицам):
   Re λ ∈ [λ_min(S^S), λ_max(S^S)],   S = [ (Ac+Acᵀ)/2 ± (AD+ADᵀ)/2 ]
   Im λ ∈ [λ_min(T^S), λ_max(T^S)],   T = [[0, K],[Kᵀ, 0]],  K = [ (Ac−Acᵀ)/2 ± (AD+ADᵀ)/2 ]
Экстремальные собственные значения симметричной интервальной матрицы M^S = [Mc ± MD]^S:
  'rohn'  — λ_max ≤ λ_max(Mc) + ρ(MD)      (дёшево; для T совпадает с прямоугольником Рона 1998);
  'hertz' — λ_max = max_z λ_max(Mc + MD∘zzᵀ), z ∈ {1}×{±1}^{m−1}  (точно, 2^{m−1} матриц).
"""
import itertools
import numpy as np


def sym_extremes(Mc, MD, method):
    m = Mc.shape[0]
    if method == "rohn":
        r = max(abs(np.linalg.eigvalsh(MD)))
        ev = np.linalg.eigvalsh(Mc)
        return ev[0] - r, ev[-1] + r
    lo, hi = np.inf, -np.inf
    for tail in itertools.product([1.0, -1.0], repeat=m - 1):
        z = np.r_[1.0, tail]
        Z = MD * np.outer(z, z)
        hi = max(hi, np.linalg.eigvalsh(Mc + Z)[-1])
        lo = min(lo, np.linalg.eigvalsh(Mc - Z)[0])
    return lo, hi


def hladik_box(Ac, AD, method="hertz"):
    n = Ac.shape[0]
    Sc, SD = (Ac + Ac.T) / 2, (AD + AD.T) / 2
    Kc, KD = (Ac - Ac.T) / 2, (AD + AD.T) / 2
    Z = np.zeros((n, n))
    Tc = np.block([[Z, Kc], [Kc.T, Z]])
    TD = np.block([[Z, KD], [KD.T, Z]])
    re = sym_extremes(Sc, SD, method)
    im = sym_extremes(Tc, TD, method)
    return re[0], re[1], im[0], im[1]
