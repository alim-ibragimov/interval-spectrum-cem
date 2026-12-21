import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
from interval_eig_mc import to_mid_rad
M=[[[0,2],0,[-3,-1]],[[-1,3],[-2,4],[-1,1]],[[-2,2],1,[1,3]]]
Ac,AD=to_mid_rad(M); free=np.flatnonzero(AD.ravel()>0); n=3
def mat(t):
    S=np.zeros(n*n); S[free]=t; return Ac+AD*S.reshape(n,n)
def f(t, k):  # k: 0 = -Im max, 1 = -Re max, 2 = Re min
    w=np.linalg.eigvals(mat(t))
    return [-w.imag.max(), -w.real.max(), w.real.min()][k]
rng=np.random.default_rng(0)
for k,name in enumerate(["Im max","Re max","Re min"]):
    best=(np.inf,None)
    for _ in range(400):
        r=minimize(f, rng.uniform(-1,1,len(free)), args=(k,), method="L-BFGS-B", bounds=[(-1,1)]*len(free))
        if r.fun<best[0]: best=(r.fun,r.x)
    val=-best[0] if k<2 else best[0]
    print(name, round(val,4), "argument:", np.round(best[1],3), "eig:", np.round(np.linalg.eigvals(mat(best[1])),4))
# dense grid check for Im max over random interior points
U=rng.uniform(-1,1,(400000,len(free))); S=np.zeros((len(U),9)); S[:,free]=U
w=np.linalg.eigvals(Ac+AD*S.reshape(-1,3,3)); print("MC 400k Im max", round(w.imag.max(),4))
