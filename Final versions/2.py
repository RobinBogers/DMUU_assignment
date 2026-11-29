"""
DMUU Assignment - Part 2: Preference-Order-Based Supplier Selection (risk-neutral)
Group 3, selected random instance l* = 3 (seed = 1000*3 + 3 = 3003)
"""
import itertools
import numpy as np
from scipy.stats import norm
from scipy.optimize import fsolve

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
XTOL, RES_TOL = 1e-4, 0.01        # tolerances used in the paper (Section 6.1)

def optimality_conditions(Qa, inst, idx):
    """Condition (6): CR_i E[R_i] - sum_u P_u (1-(1-y_i) b_iu) F(Q_u), i in idx (active)."""
    p, y, mu, sg = inst['p'][idx], inst['y'][idx], inst['mu'], inst['sigma']
    B, P = scenarios(p)
    Rf = 1 - (1-y)*B                                  # yield factors per scenario
    F = norm.cdf((Rf @ Qa - mu)/sg)                   # F(Q_u)
    LHS = inst['CR'][idx]*inst['ER'][idx]
    RHS = (P[:, None]*Rf*F[:, None]).sum(axis=0)
    return LHS - RHS

def acceptor(Qa, inst, idx):
    res = optimality_conditions(Qa, inst, idx)
    accept_res = bool(np.all(np.abs(res) < RES_TOL))
    nonneg = Qa >= 0
    return accept_res, bool(np.all(nonneg)), nonneg

def solve_active(inst, idx, Q_prev=None):
    """Solve first-order conditions for the active set with fsolve.
    1st initial guess: mu/|A| for every active supplier.
    2nd initial guess (only if the 1st is rejected): previous Q, 1 for the new supplier."""
    guesses = [np.full(len(idx), inst['mu']/len(idx))]
    if Q_prev is not None:
        guesses.append(np.append(Q_prev, 1.0))
    for g in guesses:
        roots = fsolve(optimality_conditions, g, args=(inst, idx), xtol=XTOL)
        ok_res, ok_nonneg, _ = acceptor(roots, inst, idx)
        if ok_res and ok_nonneg:
            return roots
    raise RuntimeError("Could not find a sufficient solution of the first-order conditions")

def KKT_inactivity(inst, A, Qa, j):
    """Condition (7) for supplier j (Q_j = 0) given active set A with quantities Qa.
    Returns LHS - RHS; inactive if <= 0."""
    idx = list(A) + [j]
    p, y, mu, sg = inst['p'][idx], inst['y'][idx], inst['mu'], inst['sigma']
    B, P = scenarios(p)                               # scenarios incl. supplier j
    Rf = 1 - (1-y)*B
    Qfull = np.append(Qa, 0.0)                        # Q_j = 0
    F = norm.cdf((Rf @ Qfull - mu)/sg)                # F(Q_u), Q_u from active only
    LHS = inst['CR'][j]*inst['ER'][j]
    RHS = np.sum(P*Rf[:, -1]*F)
    return LHS - RHS

# ------------------------------------------ Algorithm 1 (risk-neutral)
def preference_order_algorithm(inst, verbose=True):
    # 1. Initialization
    R = list(np.argsort(inst['c'], kind="stable"))    # preference order = increasing c_i
    A, I = [], []
    Qa = np.array([])
    history = []
    # 2. Iterative supplier selection
    while R:
        j = R.pop(0)                                  # 2a. next preferred supplier -> A
        Q_prev = Qa.copy() if len(A) else None
        A.append(j)
        Qa = solve_active(inst, A, Q_prev)            # 2b. solve first-order conditions
        Qtmp = np.zeros(10); Qtmp[A] = Qa
        history.append((list(A), expected_profit(Qtmp, inst)))
        if verbose:
            print(f"  A={[int(a)+1 for a in A]}  Q={np.round(Qa,2)}  E[G]={history[-1][1]:.2f}")
        for jj in list(R):                            # 2c. inactivity check for all of R
            diff = KKT_inactivity(inst, A, Qa, jj)
            if verbose:
                print(f"     supplier {jj+1:2d}: LHS-RHS={diff:+.4f} -> "
                      f"{'inactive' if diff <= 0 else 'stays in R'}")
            if diff <= 0:
                R.remove(jj); I.append(jj)
    # 3. Final check of all inactive suppliers under the final Q
    final_ok = all(KKT_inactivity(inst, A, Qa, jj) <= 0 for jj in I)
    if verbose:
        print("  final inactivity check passed:", final_ok)
    # 4. Output
    Q = np.zeros(10); Q[A] = Qa
    return Q, sorted(A), sorted(I), final_ok

def foc(Qa, inst, idx):
    return optimality_conditions(Qa, inst, idx)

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
        Q, A, I, ok = preference_order_algorithm(inst)
        GE, GV, GWV = profit_measures(Q, inst)
        print("Active suppliers:", [int(a)+1 for a in A])
        print("Q =", np.round(Q, 2), " total =", round(Q.sum(), 2))
        print("Inactive suppliers:", [int(i)+1 for i in I], " final check:", ok)
        print("max |FOC| over active:", np.max(np.abs(foc(Q[A], inst, A))))
        print(f"E[G]={GE:.2f}  GV={GV:.2f} (sd={np.sqrt(GV):.2f})  GWV={GWV:.2f} (sd={np.sqrt(GWV):.2f})")
        results[name] = (inst, Q, A, GE, GV, GWV)
