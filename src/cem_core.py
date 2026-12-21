
"""Core of the revised experiments (major-revision round).
Interval matrix A = [Ac - AD, Ac + AD], A(T) = Ac + AD*T, T in [-1,1]^{n x n}.
Components (each can be switched on/off for the ablation):
  CEM   : cross-entropy search over sign matrices per direction theta
  SIGN  : sign refinement S <- sign(grad f_theta), zero gradient -> +1, accept only strict improvement
  LBFGS : continuous refinement in the box by L-BFGS-B with analytic gradient
f_theta(A) = max_j Re(e^{-i theta} lambda_j(A)); the active eigenvalue is the argmax.
Gradient: Re(e^{-i theta} conj(y_i) x_j / (y^H x)) * AD_ij  for a simple active eigenvalue;
if |y^H x| < TOL_DEN (near-defective) the gradient is declared unavailable.
"""
import numpy as np, scipy.linalg as sla
from scipy.optimize import minimize

TOL_DEN = 1e-12

def f_theta_batch(W, th):
    s = np.real(np.exp(-1j*th) * W)
    return s.max(axis=-1)

def eval_T(Ac, AD, T):
    return np.linalg.eigvals(Ac + AD*T)

def grad_T(Ac, AD, T, th):
    """value, active eigenvalue, gradient wrt T (None if unavailable), gap to 2nd branch"""
    A = Ac + AD*T
    w, vl, vr = sla.eig(A, left=True, right=True)
    s = np.real(np.exp(-1j*th)*w)
    order = np.argsort(s)[::-1]
    k = order[0]
    # complex-conjugate partner has the same score only for theta = 0 or pi; treat it as same branch
    gap = s[k] - s[order[1]] if len(s) > 1 else np.inf
    x, y = vr[:, k], vl[:, k]
    den = np.vdot(y, x)
    if abs(den) < TOL_DEN * np.linalg.norm(x) * np.linalg.norm(y):
        return s[k], w[k], None, gap
    G = np.real(np.exp(-1j*th) * np.outer(np.conj(y), x) / den) * AD
    return s[k], w[k], G, gap

def sign_refine(Ac, AD, T0, th, max_iter=50):
    """Returns best value, its eigenvalue, best T, evals, iterations, stop reason.
    Monotone: a step is accepted only if f strictly increases, so no vertex is revisited."""
    best_f, best_l, G, _ = grad_T(Ac, AD, T0, th)
    T, evals = T0, 1
    reason = 'max_iter'
    for it in range(max_iter):
        if G is None:
            reason = 'no_gradient'; break
        S = np.where(G >= 0, 1.0, -1.0)
        S = np.where(AD > 0, S, 0.0)
        if np.array_equal(S, T):
            reason = 'fixed_point'; break
        f, l, Gn, _ = grad_T(Ac, AD, S, th); evals += 1
        if f <= best_f + 1e-13:
            reason = 'no_improvement'; break
        best_f, best_l, T, G = f, l, S, Gn
    return best_f, best_l, T, evals, it, reason

def lbfgs_refine(Ac, AD, T0, th, maxiter=60):
    free = AD.ravel() > 0
    n = Ac.shape[0]
    nev = [0]
    def fg(t):
        T = np.zeros(n*n); T[free] = t
        f, l, G, _ = grad_T(Ac, AD, T.reshape(n, n), th); nev[0] += 1
        g = np.zeros(free.sum()) if G is None else -G.ravel()[free]
        return -f, g
    r = minimize(fg, T0.ravel()[free], jac=True, method='L-BFGS-B',
                 bounds=[(-1, 1)]*int(free.sum()),
                 options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 1e-9})
    T = np.zeros(n*n); T[free] = r.x; T = T.reshape(n, n)
    f, l, _, _ = grad_T(Ac, AD, T, th)
    return f, l, T, nev[0], r.message if isinstance(r.message, str) else r.message.decode()

def center_sign(Ac, AD, th):
    """vertex chosen by the sign of the gradient at the centre (start of local improvement)"""
    f, l, G, _ = grad_T(Ac, AD, np.zeros_like(Ac), th)
    S = np.ones_like(Ac) if G is None else np.where(G >= 0, 1.0, -1.0)
    return np.where(AD > 0, S, 0.0)

def run_all(Ac, AD, seed, K=72, M=40, I=8, rho=0.15, alpha=0.7,
            variants=('A','B','C','D','E','F'), keep_trace=False):
    """Variants (points kept per variant; support function computed from them):
       A CEM only               B CEM + SIGN
       C SIGN from centre (local improvement, no CEM)
       D SIGN from centre + LBFGS (no CEM)
       E full algorithm of the paper: B plus D's LBFGS point
       F CEM + SIGN + LBFGS started from the CEM/SIGN best vertex"""
    rng = np.random.default_rng(seed)
    n = Ac.shape[0]
    thetas = np.linspace(0, 2*np.pi, K, endpoint=False)
    n_el = max(2, int(np.ceil(rho*M)))
    P_prev = np.full((n, n), 0.5)
    pts = {v: [] for v in 'ABCDEF'}
    evals = {v: 0 for v in 'ABCDEF'}
    trace = []
    need_cem = any(v in variants for v in 'ABEF')
    for th in thetas:
        if need_cem:
            P = 0.5*P_prev + 0.25
            bestf, bestS, curve = -np.inf, None, []
            for _ in range(I):
                S = np.where(rng.random((M, n, n)) < P, 1.0, -1.0)
                S = np.where(AD > 0, S, 0.0)
                W = np.linalg.eigvals(Ac + AD*S)
                pts['A'].append(W.ravel())
                fv = f_theta_batch(W, th)
                el = np.argsort(fv)[-n_el:]
                P = np.clip((1-alpha)*P + alpha*(S[el] > 0).mean(0), 0.02, 0.98)
                if fv[el[-1]] > bestf:
                    bestf, bestS = fv[el[-1]], S[el[-1]]
                curve.append(bestf)
            P_prev = P
            evals['A'] += M*I
            fb, lb, Tb, e, _, _ = sign_refine(Ac, AD, bestS, th)
            pts['B'].append(np.array([lb])); evals['B'] += e
            if 'F' in variants:
                ff, lf, _, e2, _ = lbfgs_refine(Ac, AD, Tb, th)
                pts['F'].append(np.array([lf])); evals['F'] += e2
            if keep_trace:
                trace.append(dict(theta=th, curve=curve, cem_best=bestf, sign=fb, P=P.copy()))
        if any(v in variants for v in 'CDE'):
            S0 = center_sign(Ac, AD, th)
            fc, lc, Tc, e, _, _ = sign_refine(Ac, AD, S0, th)
            pts['C'].append(np.array([lc])); evals['C'] += e + 1
            fd, ld, _, e2, _ = lbfgs_refine(Ac, AD, Tc, th)
            pts['D'].append(np.array([ld])); evals['D'] += e2
    out = {}
    cat = lambda keys: np.concatenate([np.concatenate(pts[k]) for k in keys if pts[k]])
    budget = {}
    if 'A' in variants: out['A'] = cat('A'); budget['A'] = evals['A']
    if 'B' in variants: out['B'] = cat('AB'); budget['B'] = evals['A']+evals['B']
    if 'C' in variants: out['C'] = cat('C'); budget['C'] = evals['C']
    if 'D' in variants: out['D'] = cat('CD'); budget['D'] = evals['C']+evals['D']
    if 'E' in variants: out['E'] = cat('ABCD'); budget['E'] = evals['A']+evals['B']+evals['C']+evals['D']
    if 'F' in variants: out['F'] = cat('ABF'); budget['F'] = evals['A']+evals['B']+evals['F']
    return out, budget, trace

THETAS72 = np.linspace(0, 2*np.pi, 72, endpoint=False)
ROT = np.exp(-1j*THETAS72)[:, None]
def support(z):
    return np.real(ROT*z[None, :]).max(axis=1)

def sample(Ac, AD, N, rng, kind):
    out = []
    for s in range(0, N, 20000):
        m = min(20000, N-s)
        U = rng.uniform(-1, 1, (m,)+Ac.shape) if kind == 'uniform' else rng.choice([-1.0, 1.0], (m,)+Ac.shape)
        out.append(np.linalg.eigvals(Ac + AD*U).ravel())
    return np.concatenate(out)

def make_matrix(n, r, idx):
    rng = np.random.default_rng(100000*n + 1000*int(round(r*100)) + idx)
    Ac = rng.normal(size=(n, n)); AD = r*np.abs(Ac) + 0.01
    return Ac, AD
