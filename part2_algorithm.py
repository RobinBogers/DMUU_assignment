"""
DMUU Assignment - Part 2: Preference-Order-Based Supplier Selection (risk-neutral)
Group 3, selected random instance l* = 3 (seed = 1000*3 + 3 = 3003)
"""
import itertools
import numpy as np
from scipy.stats import norm
from scipy.optimize import fsolve, minimize

np.set_printoptions(suppress=True, precision=4, linewidth=150)

# ------------------------------------------------------------------ data
k, s, r = 15, 45, 10
p0 = np.array([0.05,0.25,0.15,0.10,0.20,0.08,0.12,0.04,0.17,0.22])
y0 = np.array([0.80,0.40,0.50,0.70,0.40,0.60,0.75,0.90,0.65,0.85])
c0 = np.array([40,25,35,30,21,55,45,37,52,42], dtype=float)

def derived(p, y, c):
    ER = 1 - p*(1-y)
    return dict(p=p, y=y, c=c, ER=ER, VarR=p*(1-p)*(1-y)**2,
                ceff=c*ER, CR=(s+k-c)/(s+k-r))

def benchmark_instance():
    d = derived(p0, y0, c0)
    d.update(mu=400.0, sigma=110.0)
    return d

def random_instance(group=3, ell=3):
    # identical call order to Random_instance_3.py
    np.random.seed(1000*group + ell)
    p = np.random.uniform(np.maximum(0.02, p0-0.05), np.minimum(0.35, p0+0.05))
    y = np.random.uniform(np.maximum(0.30, y0-0.15), np.minimum(0.95, y0+0.15))
    c = np.random.uniform(np.maximum(r+1, 0.90*c0), np.minimum(s+k-1, 1.10*c0))
    mu = np.random.uniform(350, 450)
    v = np.random.uniform(0.20, 0.29)
    d = derived(p, y, c)
    d.update(mu=mu, sigma=v*mu, v=v)
    return d

# ------------------------------------------------- normal loss functions
def L1(z):   # E[(Z-z)^+]
    return norm.pdf(z) - z*(1-norm.cdf(z))

def loss_funcs(Q, mu, sigma):
    """Return l=E[(D-Q)+], n=E[(Q-D)+], l2=E[((D-Q)+)^2], n2=E[((Q-D)+)^2]."""
    z = (Q-mu)/sigma
    phi, Phi = norm.pdf(z), norm.cdf(z)
    l  = sigma*L1(z)
    n  = sigma*(z + L1(z))
    l2 = sigma**2*((1+z**2)*(1-Phi) - z*phi)
    n2 = sigma**2*((1+z**2)*Phi + z*phi)
    return l, n, l2, n2

# ------------------------------------------------ disruption scenarios
def scenarios(p_act):
    """All 2^m disruption states of the active suppliers, with probabilities."""
    m = len(p_act)
    B = np.array(list(itertools.product([0, 1], repeat=m)), dtype=float)
    P = np.prod(B*p_act + (1-B)*(1-p_act), axis=1)
    return B, P

# ------------------------------------------------ first-order conditions
def foc(Qa, inst, idx):
    """Residuals of (6) for active suppliers idx (CR_i E[R_i] - sum_u P_u R_iu F(Q_u))."""
    p, y, mu, sg = inst['p'][idx], inst['y'][idx], inst['mu'], inst['sigma']
    B, P = scenarios(p)
    R = 1 - (1-y)*B
    F = norm.cdf((R @ Qa - mu)/sg)
    return inst['CR'][idx]*inst['ER'][idx] - (P[:, None]*R*F[:, None]).sum(axis=0)

def solve_active(inst, idx, Q_start=None):
    """Solve the |A| first-order equations (fsolve, initial guess mu/|A|); fall back
    to a direct maximisation of the (concave) expected profit if fsolve fails."""
    idx = list(idx)
    x0 = np.full(len(idx), inst['mu']/len(idx)) if Q_start is None else Q_start
    sol, info, ier, _ = fsolve(foc, x0, args=(inst, idx), xtol=1e-10, full_output=True)
    if ier == 1 and np.all(sol >= 0) and np.max(np.abs(foc(sol, inst, idx))) < 1e-6:
        return sol
    Q = np.zeros(10); 
    def negE(q):
        Q[:] = 0; Q[idx] = q
        return -expected_profit(Q, inst)
    res = minimize(negE, x0, bounds=[(0, None)]*len(idx), method="L-BFGS-B")
    return res.x

# ------------------------------------------ Algorithm 1 (risk-neutral)
def preference_order_algorithm(inst, verbose=True):
    order = np.argsort(inst['c'], kind="stable")     # non-decreasing unit cost
    A, I, R = [], [], list(order)                    # active / inactive / remaining
    Q = np.zeros(10)
    # Step 1: cheapest supplier is always active
    j = R.pop(0); A.append(j)
    Q[A] = solve_active(inst, A)
    while R:
        j = R[0]                                     # next supplier in cost order
        # inactivity condition (7) with Q_j = 0:
        #   CR_j E[R_j] <= sum_u P_u (1-(1-y_j)b_ju) F(Q_u) = E[R_j] * SL_A
        B, P = scenarios(inst['p'][A])
        SL = np.sum(P*norm.cdf(((1-(1-inst['y'][A])*B) @ Q[A] - inst['mu'])/inst['sigma']))
        lhs = inst['CR'][j]*inst['ER'][j]
        rhs = inst['ER'][j]*SL
        if verbose:
            print(f"  test supplier {j+1:2d}: CR_j*E[R_j]={lhs:.4f}  RHS={rhs:.4f}  "
                  f"-> {'inactive' if lhs <= rhs else 'ACTIVATE'}")
        if lhs <= rhs:
            # cost-ordered dominance (Prop. 4.2): all remaining (costlier) suppliers inactive
            I += R; R = []
        else:
            R.pop(0); A.append(j)
            Q = np.zeros(10); Q[A] = solve_active(inst, A, Q_start=np.append(Q[A[:-1]], 1.0))
    return Q, sorted(A)

# ------------------------------------------------ performance measures
def profit_measures(Q, inst):
    """E[G(Q)], variance GV(Q) (law of total variance), weighted variance GWV(Q)."""
    act = np.where(Q > 1e-9)[0]
    p, y, c = inst['p'][act], inst['y'][act], inst['c'][act]
    mu, sg = inst['mu'], inst['sigma']
    B, P = scenarios(p)
    M = Q[act]*(1-(1-y)*B)                           # delivered quantities m_iu
    Qu = M.sum(axis=1)
    cost = M @ c
    l, n, l2, n2 = loss_funcs(Qu, mu, sg)
    # conditional (on u) mean and variance of profit
    GE_u = (s+k)*Qu - cost - k*mu - (s-r+k)*n
    GV_u = (s-r)**2*n2 + k**2*l2 - ((s-r)*n + k*l)**2
    GE  = np.sum(P*GE_u)
    GWV = np.sum(P*GV_u)
    GV  = GWV + (np.sum(P*GE_u**2) - GE**2)
    return GE, GV, GWV

def expected_profit(Q, inst):
    return profit_measures(Q, inst)[0]

# ------------------------------------------------------------- main
if __name__ == "__main__":
    results = {}
    for name, inst in [("Benchmark", benchmark_instance()),
                       ("Random instance 3", random_instance(3, 3))]:
        print("="*70); print(name)
        print(f"mu={inst['mu']:.2f}, sigma={inst['sigma']:.2f}")
        print("cost order:", (np.argsort(inst['c'], kind='stable')+1).tolist())
        Q, A = preference_order_algorithm(inst)
        GE, GV, GWV = profit_measures(Q, inst)
        print("Active suppliers:", [int(a)+1 for a in A])
        print("Q =", np.round(Q, 2), " total =", round(Q.sum(), 2))
        print("max |FOC| over active:", np.max(np.abs(foc(Q[A], inst, A))))
        print(f"E[G]={GE:.2f}  GV={GV:.2f} (sd={np.sqrt(GV):.2f})  GWV={GWV:.2f} (sd={np.sqrt(GWV):.2f})")
        results[name] = (inst, Q, A, GE, GV, GWV)
