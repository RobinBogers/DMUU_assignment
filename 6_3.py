"""
DMUU assignment - Section 6.3: mean-variance ambiguity, scenario-wise Scarf approximation.
Group 3, selected instance l* = 3 (seed 3003). No spot market; 2^10 = 1024 supplier-yield scenarios.

Model (maximize conservative worst-case expected profit):
  Profit_u(Q;D) = s*min(D,X_u) + r*(X_u-D)^+ - k*(D-X_u)^+ - sum_i c_i R_iu Q_i
               = s*D + r*(X_u - D) - (s+k-r)*(D-X_u)^+ - sum_i c_i R_iu Q_i
  E_D[Profit_u] >= (s-r)*mu + r*X_u - cost_u - (s+k-r)*psi(X_u),   psi = Scarf bound
  Bound(Q) = (s-r)mu + sum_i (r-c_i) E[R_i] Q_i - (s+k-r) sum_u p_u psi(X_u)
SOCP epigraph: t_u >= psi(X_u)  <=>  ||(X_u-mu, sigma)||_2 <= 2 t_u + X_u - mu
Solved here with SciPy (no conic solver needed: the problem is smooth & convex);
a CVXPY version of the same SOCP is included at the bottom for cross-checking.
"""
import itertools, time
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

# ---------------- instance (identical to Random_instance_3.py) ----------------
p0=np.array([0.05,0.25,0.15,0.10,0.20,0.08,0.12,0.04,0.17,0.22])
y0=np.array([0.80,0.40,0.50,0.70,0.40,0.60,0.75,0.90,0.65,0.85])
c0=np.array([40,25,35,30,21,55,45,37,52,42],float)
k,s,r=15,45,10
np.random.seed(1000*3+3)
p=np.random.uniform(np.maximum(0.02,p0-0.05),np.minimum(0.35,p0+0.05))
y=np.random.uniform(np.maximum(0.30,y0-0.15),np.minimum(0.95,y0+0.15))
c=np.random.uniform(np.maximum(r+1,0.90*c0),np.minimum(s+k-1,1.10*c0))
mu=np.random.uniform(350,450); v=np.random.uniform(0.20,0.29); sigma=v*mu
n=10
ER=1-p*(1-y)

# ---------------- enumerate 1024 supplier-yield scenarios ----------------
B=np.array(list(itertools.product([0,1],repeat=n)))            # b_iu = 1 if disrupted
pu=np.prod(np.where(B==1,p,1-p),axis=1)                         # P_u
R=np.where(B==1,y,1.0)                                          # R_iu
assert abs(pu.sum()-1)<1e-12

# ---------------- objective ----------------
def psi(X): return 0.5*((mu-X)+np.sqrt((X-mu)**2+sigma**2))
def bound(Q):
    X=R@Q
    return (s-r)*mu+np.sum((r-c)*ER*Q)-(s+k-r)*np.sum(pu*psi(X))
def grad(Q):
    X=R@Q
    dpsi=0.5*(-1+(X-mu)/np.sqrt((X-mu)**2+sigma**2))
    return (r-c)*ER-(s+k-r)*(R.T@(pu*dpsi))

t0=time.perf_counter()
best=None
for x0 in [np.full(n,mu/n),np.r_[mu,np.zeros(n-1)],np.full(n,50.0),np.r_[300,200,np.zeros(8)]]:
    res=minimize(lambda Q:-bound(Q),x0,jac=lambda Q:-grad(Q),bounds=[(0,None)]*n,
                 method="L-BFGS-B",options=dict(ftol=1e-15,gtol=1e-10,maxiter=2000))
    if best is None or res.fun<best.fun: best=res
runtime=time.perf_counter()-t0
Q=np.where(best.x<1e-6,0,best.x)

# ---------------- reporting ----------------
print(f"mu={mu:.4f} sigma={sigma:.4f} v={v:.4f}")
print("Q* =",np.round(Q,3)," total =",round(Q.sum(),3))
print("active suppliers:",[i+1 for i in range(n) if Q[i]>1e-4])
print(f"conservative worst-case profit bound = {bound(Q):.4f}")
print(f"runtime (4 starts, L-BFGS-B) = {runtime:.3f}s")

# KKT check: gradient should be 0 on active, <=0 on inactive
g=grad(Q); print("gradient:",np.round(g,5))

# Sanity: true expected profit under the Normal demand (must be >= bound)
def exact_profit(Q):
    X=R@Q; z=(X-mu)/sigma
    Lshort=sigma*(norm.pdf(z)-z*(1-norm.cdf(z)))                 # E[(D-X)^+]
    return (s-r)*mu+np.sum((r-c)*ER*Q)-(s+k-r)*np.sum(pu*Lshort)
print(f"true E[profit] at Q* under N(mu,sigma^2) = {exact_profit(Q):.4f}")

# ---------------- CVXPY cross-check (run where cvxpy is installed) ----------------
# import cvxpy as cp
# Qv=cp.Variable(n,nonneg=True); t=cp.Variable(len(pu)); X=R@Qv
# cons=[cp.SOC(2*t[u]+X[u]-mu, cp.hstack([X[u]-mu,sigma])) for u in range(len(pu))]
# obj=(s-r)*mu+((r-c)*ER)@Qv-(s+k-r)*(pu@t)
# cp.Problem(cp.Maximize(obj),cons).solve()
