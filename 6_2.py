"""
Section 6.2  Mean-MAD DRO-LP  -- MINIMIZATION form  (Group 3, instance l* = 3)

   min_{Q>=0}  sup_{P in P(mu,d,b)}  E[ -Pi_u(Q;D) ]       (worst-case expected COST = -profit)

The instance is generated exactly as in Random_instance_3.py.
"""
import itertools, time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix

np.set_printoptions(suppress=True, linewidth=150)

# ---------------- 1. Instance data (as in Random_instance_3.py) ----------------
p_i=np.array([0.05,0.25,0.15,0.10,0.20,0.08,0.12,0.04,0.17,0.22])
y_i=np.array([0.80,0.40,0.50,0.70,0.40,0.60,0.75,0.90,0.65,0.85])
c_i=np.array([40,25,35,30,21,55,45,37,52,42],dtype=float)
k, s, r = 15, 45, 10
group_number, Selected_instance = 3, 3
seed = 1000*group_number + Selected_instance

np.random.seed(seed)
p = np.random.uniform(np.maximum(0.02,p_i-0.05), np.minimum(0.35,p_i+0.05))
y = np.random.uniform(np.maximum(0.30,y_i-0.15), np.minimum(0.95,y_i+0.15))
c = np.random.uniform(np.maximum(r+1,0.90*c_i), np.minimum(s+k-1,1.10*c_i))
mu    = np.random.uniform(350,450)
v     = np.random.uniform(0.20,0.29)
sigma = v*mu
n = len(p)

# ---------------- 2. Supplier-yield scenarios (2^n) ----------------
B  = np.array(list(itertools.product([0,1],repeat=n)))   # b_iu = 1 -> supplier i disrupted
R  = 1-(1-y)*B                                            # R_iu
pu = np.prod(np.where(B==1,p,1-p),axis=1)                 # p_u
U  = len(pu)
ER = 1-p*(1-y)                                            # E[R_i]

# ---------------- 3. Worst-case demand law (mean-MAD, support {0, mu, b}) ----------------
a_, b_ = 0.0, 2*mu
d  = np.sqrt(2/np.pi)*sigma
pa = d/(2*(mu-a_)); pb = d/(2*(b_-mu)); pm = 1-pa-pb
assert pm >= 0, "ambiguity set is empty (d too large)"
supp = np.array([a_, mu, b_])            # D_m
prob = np.array([pa, pm, pb])            # pi_m
K = len(supp)

# ---------------- 4. DRO-LP (minimization) ----------------
# Variables: Q_1..Q_n | (S_um, I_um, L_um) for every pair (u,m)
#
#   min   sum_i c_i E[R_i] Q_i  -  sum_{u,m} p_u pi_m ( s S_um + r I_um - k L_um )
#   s.t.  S_um + L_um = D_m
#         S_um + I_um = sum_i R_iu Q_i
#         Q, S, I, L >= 0
#
# The objective is the negative of profit, so S_um (coefficient -s) is rewarded and the
# optimum has S = min{D,X}, I = (X-D)^+, L = (D-X)^+  because s + k - r > 0.
N  = U*K
nv = n + 3*N
cost = np.zeros(nv)
cost[:n] = c*ER                                           # procurement cost (linear in Q)
for u in range(U):
    for m in range(K):
        j = n + 3*(u*K+m); w = pu[u]*prob[m]
        cost[j]   = -s*w                                  # sales
        cost[j+1] = -r*w                                  # leftover (salvage)
        cost[j+2] =  k*w                                  # lost-sales penalty

A   = lil_matrix((2*N, nv)); rhs = np.zeros(2*N)
for u in range(U):
    for m in range(K):
        e = u*K+m; j = n+3*e
        A[2*e, j]   = 1; A[2*e, j+2] = 1; rhs[2*e] = supp[m]          # S + L = D_m
        A[2*e+1, j] = 1; A[2*e+1, j+1] = 1; A[2*e+1, :n] = -R[u]      # S + I = X_u(Q)

t0  = time.perf_counter()
res = linprog(cost, A_eq=csr_matrix(A), b_eq=rhs, bounds=(0,None), method="highs")   # MIN
runtime = time.perf_counter()-t0
assert res.status == 0, res.message

Q          = res.x[:n]
worst_cost = res.fun                    # worst-case expected cost
worst_prof = -worst_cost                # worst-case expected profit

# ---------------- 5. Independent check ----------------
X    = R@Q
proc = R@(c*Q)
def profit(D): return s*np.minimum(D,X)+r*np.maximum(X-D,0)-k*np.maximum(D-X,0)-proc
check_cost = -sum(prob[m]*(pu@profit(supp[m])) for m in range(K))

# ---------------- 6. Output ----------------
print(f"seed = {seed}")
print(f"mu = {mu:.2f}, sigma = {sigma:.2f}, MAD d = {d:.2f}, b = {b_:.2f}")
print("Worst-case demand distribution:")
for x,q in zip(supp,prob): print(f"   P(D = {x:8.2f}) = {q:.4f}")
print("\nOptimal order quantities:")
for i in range(n): print(f"   Q_{i+1:<2d} = {Q[i]:9.3f}")
print("Active suppliers:", [i+1 for i in range(n) if Q[i] > 1e-6])
print(f"\nWorst-case expected cost  (min problem, LP):  {worst_cost:.4f}")
print(f"Worst-case expected cost  (direct check):    {check_cost:.4f}")
print(f"Worst-case expected profit = -cost:          {worst_prof:.4f}")
print(f"LP size: {nv} variables, {2*N} equality constraints")
print(f"Solver runtime (HiGHS): {runtime:.3f} s")