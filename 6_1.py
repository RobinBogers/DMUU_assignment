import itertools
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import hstack, identity, csr_matrix

# ---------------------------------------------------------------
# 1. Instance 3 data (identical to Random_instance_3.py)
# ---------------------------------------------------------------
p0 = np.array([0.05, 0.25, 0.15, 0.10, 0.20, 0.08, 0.12, 0.04, 0.17, 0.22])
y0 = np.array([0.80, 0.40, 0.50, 0.70, 0.40, 0.60, 0.75, 0.90, 0.65, 0.85])
c0 = np.array([40, 25, 35, 30, 21, 55, 45, 37, 52, 42])

k, s, r = 15, 45, 10
group, inst = 3, 3
seed = 1000 * group + inst

np.random.seed(seed)
p = np.random.uniform(np.maximum(0.02, p0 - 0.05), np.minimum(0.35, p0 + 0.05))
y = np.random.uniform(np.maximum(0.30, y0 - 0.15), np.minimum(0.95, y0 + 0.15))
c = np.random.uniform(np.maximum(r + 1, 0.90 * c0), np.minimum(s + k - 1, 1.10 * c0))
mu = np.random.uniform(350, 450)
v = np.random.uniform(0.20, 0.29)
sigma = v * mu

n = len(p)
print(f"seed={seed}, mu={mu:.2f}, sigma={sigma:.2f}")

# ---------------------------------------------------------------
# 2. Enumerate the 2^10 supplier-yield scenarios
# ---------------------------------------------------------------
t_build_start = time.perf_counter()

B = np.array(list(itertools.product([0, 1], repeat=n)))   # (U, n): 1 = disrupted
U = B.shape[0]
R = np.where(B == 1, y, 1.0)                              # yield factors R_iu
prob = np.prod(np.where(B == 1, p, 1 - p), axis=1)        # scenario probabilities
assert abs(prob.sum() - 1) < 1e-12

# ---------------------------------------------------------------
# 3. Compact SLP:  variables z = [Q_1..Q_n, L_1..L_U]
#    min  sum_u p_u [ sum_i (c_i - r) R_iu Q_i + (s+k-r) L_u ] - (s-r) mu
#    s.t. L_u + sum_i R_iu Q_i >= mu,   Q, L >= 0
# ---------------------------------------------------------------
cost_Q = (prob @ R) * (c - r)
cost_L = (s + k - r) * prob
obj = np.concatenate([cost_Q, cost_L])
const = -(s - r) * mu

A_ub = hstack([csr_matrix(-R), -identity(U, format="csr")], format="csr")
b_ub = -mu * np.ones(U)

t_build = time.perf_counter() - t_build_start

# ---- solve and time ----
t0 = time.perf_counter()
res = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
t_solve = time.perf_counter() - t0
assert res.status == 0, res.message

Q = res.x[:n]
L = res.x[n:]
min_cost = res.fun + const
exp_profit = -min_cost

# ---------------------------------------------------------------
# 4. Verify with the original profit function
# ---------------------------------------------------------------
X = R @ Q
profit_u = (s * np.minimum(mu, X) + r * np.maximum(X - mu, 0)
            - k * np.maximum(mu - X, 0) - (R * c) @ Q)
exp_profit_check = prob @ profit_u

print("\nOrder quantities Q_i:")
for i in range(n):
    print(f"  Supplier {i+1:2d}: {Q[i]:9.3f}")
print(f"\nTotal order quantity : {Q.sum():.3f}")
print(f"Expected profit (LP) : {exp_profit:.3f}")
print(f"Expected profit check: {exp_profit_check:.3f}")
print(f"Optimal min cost     : {min_cost:.3f}")

print(f"\nModel build time     : {t_build:.4f} s")
print(f"Solver runtime       : {t_solve:.4f} s  (wall clock around linprog)")
if hasattr(res, "nit"):
    print(f"Simplex/IPM iterations: {res.nit}")