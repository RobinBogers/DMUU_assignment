"""
DMUU Assignment 2026-27 -- Part 3: Monte Carlo Simulation
Group 3, selected random instance l* = 3 (seed = 1000*3 + 3 = 3003)

The script is self-contained:
  0. regenerates instance 3 exactly as in Random_instance_3.py
  1. fixes Q_alg (Q5 = 434.40, all other Q_i = 0) and computes the analytical E[G(Q)]
     (needed as the "true mean" in Part 3). Algorithm 1 is kept in the file but not called.
  3.1 raw Monte Carlo, CI, histogram, CI coverage experiment (M = 100)
  3.2 control variate and antithetic variates
  3.3 stress test (correlated disruptions + spot market)
Figures and a results summary are written to ./part3_output/
"""
import itertools
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, minimize
from scipy.stats import norm

np.set_printoptions(suppress=True, linewidth=150)
OUT = "part3_output"
os.makedirs(OUT, exist_ok=True)

# ----------------------------------------------------------------------------
# 0. DATA (identical to Random_instance_3.py)
# ----------------------------------------------------------------------------
p_b = np.array([0.05, 0.25, 0.15, 0.10, 0.20, 0.08, 0.12, 0.04, 0.17, 0.22])
y_b = np.array([0.80, 0.40, 0.50, 0.70, 0.40, 0.60, 0.75, 0.90, 0.65, 0.85])
c_b = np.array([40, 25, 35, 30, 21, 55, 45, 37, 52, 42], dtype=float)
k, s, r = 15.0, 45.0, 10.0
GROUP, INSTANCE = 3, 3
SEED = 1000 * GROUP + INSTANCE
n = 10

np.random.seed(SEED)
p = np.random.uniform(np.maximum(0.02, p_b - 0.05), np.minimum(0.35, p_b + 0.05))
y = np.random.uniform(np.maximum(0.30, y_b - 0.15), np.minimum(0.95, y_b + 0.15))
c = np.random.uniform(np.maximum(r + 1, 0.90 * c_b), np.minimum(s + k - 1, 1.10 * c_b))
mu = np.random.uniform(350, 450)
v = np.random.uniform(0.20, 0.29)
sigma = v * mu

ER = 1 - p * (1 - y)                    # E[R_i]
CR = (s + k - c) / (s + k - r)          # critical ratios

print(f"seed = {SEED},  mu = {mu:.2f},  sigma = {sigma:.2f},  v = {v:.3f}")


# ----------------------------------------------------------------------------
# 1. ALGORITHM 1 (risk-neutral) + analytical expected profit
# ----------------------------------------------------------------------------
# enumerate the 2^n disruption scenarios u
B = np.array(list(itertools.product([0, 1], repeat=n)))             # b_iu
P_u = np.prod(np.where(B == 1, p, 1 - p), axis=1)                    # P_u
R_u = 1 - (1 - y) * B                                                # R_iu  (2^n x n)


def Lstd(z):
    """standard normal loss function L(z) = phi(z) - z (1 - Phi(z))"""
    return norm.pdf(z) - z * norm.sf(z)


def nbar(X):
    """E[(X - D)^+] for D ~ N(mu, sigma^2) (complementary loss function)"""
    z = (X - mu) / sigma
    return sigma * (z + Lstd(z))


def foc_residuals(Q, active):
    """First-order conditions (6) for the active suppliers"""
    Qfull = np.zeros(n)
    Qfull[active] = Q
    Xu = R_u @ Qfull
    Fu = norm.cdf((Xu - mu) / sigma)
    return np.array([CR[i] * ER[i] - np.sum(P_u * R_u[:, i] * Fu) for i in active])


def marginal_value(Qfull, i):
    """RHS - LHS of (6)/(7): sum_u P_u R_iu F(Q_u) - CR_i E[R_i]  (<=0 means ordering from i is profitable)"""
    Xu = R_u @ Qfull
    Fu = norm.cdf((Xu - mu) / sigma)
    return np.sum(P_u * R_u[:, i] * Fu) - CR[i] * ER[i]


def expected_profit(Q):
    """Analytical E[G(Q)], Eq. (5) of the article (Normal demand)"""
    Q = np.asarray(Q, dtype=float)
    Xu = R_u @ Q
    gu = (s + k) * Xu - (R_u * c) @ Q - k * mu - (s - r + k) * nbar(Xu)
    return float(np.sum(P_u * gu))


def algorithm1():
    order = np.argsort(c)                    # increasing procurement cost
    active = []
    Q = np.zeros(n)
    for idx in order:                        # R -> A one supplier at a time
        active.append(int(idx))
        x0 = np.full(len(active), mu / len(active))
        sol, info, ier, _ = fsolve(foc_residuals, x0, args=(active,), xtol=1e-10, full_output=True)
        if ier != 1 or np.any(sol < -1e-6) or np.max(np.abs(foc_residuals(sol, active))) > 1e-6:
            # fallback: maximise E[G] restricted to the active set
            res = minimize(lambda q: -expected_profit(np.bincount(active, weights=q, minlength=n)),
                           x0, bounds=[(0, None)] * len(active), method="L-BFGS-B")
            sol = res.x
        sol = np.maximum(sol, 0.0)
        Q = np.zeros(n)
        Q[active] = sol
        # inactivity condition (7) for the next supplier in cost order (Prop. 4.2 => then all later ones)
        pos = list(order).index(idx)
        if pos + 1 == n:
            break
        nxt = order[pos + 1]
        if marginal_value(Q, nxt) >= 0:      # CR_j E[R_j] <= sum_u P_u R_ju F(Q_u)  -> inactive
            break
    return Q, sorted(active)


def profit_variances(Q):
    """GV(Q) (total variance) and GWV(Q) (weighted variance) of the article, Eqs. (13)-(15)"""
    Xu = R_u @ Q
    z = (Xu - mu) / sigma
    n1 = sigma * (z + Lstd(z))                                  # E[(X-D)^+]
    l1 = sigma * Lstd(z)                                        # E[(D-X)^+]
    # second order: E[((X-D)^+)^2], E[((D-X)^+)^2]
    n2 = sigma ** 2 * ((1 + z ** 2) * norm.cdf(z) + z * norm.pdf(z))
    l2 = sigma ** 2 * ((1 + z ** 2) * norm.sf(z) - z * norm.pdf(z))
    GVu = (s - r) ** 2 * n2 + k ** 2 * l2 - ((s - r) * n1 + k * l1) ** 2
    GWV = np.sum(P_u * GVu)
    gu = (s + k) * Xu - (R_u * c) @ Q - k * mu - (s - r + k) * n1
    GV = GWV + np.sum(P_u * gu ** 2) - np.sum(P_u * gu) ** 2
    return GV, GWV


t0 = time.time()
# Q_alg is fixed to the Part 2 solution supplied by the group (no recalculation of Algorithm 1)
Q_alg = np.zeros(n)
Q_alg[4] = 434.40                      # supplier 5
active_set = [4]
# Part 2 outputs supplied by the group (fixed, not recomputed)
EG_analytic = 6535.45
GV = 9299671.33
GWV = 4520638.86
print("\n=== Part 2 result used in Part 3 ===")
print("active suppliers (1-based):", [i + 1 for i in active_set])
print("Q_alg =", np.round(Q_alg, 3))
print(f"E[G(Q)] = {EG_analytic:.2f},  GV = {GV:.2f} (sd {np.sqrt(GV):.2f}),  GWV = {GWV:.2f}   [{time.time()-t0:.1f}s]")


# ----------------------------------------------------------------------------
# SIMULATION HELPERS
# ----------------------------------------------------------------------------
cQ = c * Q_alg                              # cost vector times Q
# only suppliers with Q_i > 0 influence profit -> simulate yields for those only (saves memory/time for large N)
ACT = np.where(Q_alg > 0)[0]
Q_act, cQ_act, p_act, y_act = Q_alg[ACT], cQ[ACT], p[ACT], y[ACT]


def profit(D, X, RQ_cost):
    """Realised profit  s*min(D,X) + r*(X-D)^+ - k*(D-X)^+ - sum_i c_i R_i Q_i"""
    return s * np.minimum(D, X) + r * np.maximum(X - D, 0) - k * np.maximum(D - X, 0) - RQ_cost


def draw_yields(rng, size):
    """R_i = 1 w.p. 1-p_i, y_i w.p. p_i, for the active suppliers only. Returns (size x |ACT|) array"""
    Z = rng.random((size, len(ACT))) < p_act
    return np.where(Z, y_act, 1.0)


def simulate_basic(rng, N):
    """one run of N replications -> profit, D, X  (D truncated at 0)"""
    D = np.maximum(rng.normal(mu, sigma, N), 0.0)
    R = draw_yields(rng, N)
    X = R @ Q_act
    cost = R @ cQ_act
    return profit(D, X, cost), D, X


def ci95(x):
    m, sd = x.mean(), x.std(ddof=1)
    h = 1.96 * sd / np.sqrt(len(x))
    return m, sd, (m - h, m + h)


# ----------------------------------------------------------------------------
# 3.1 RAW SIMULATION
# ----------------------------------------------------------------------------
print("\n=== 3.1 Raw Monte Carlo ===")
BASE_SEED = 2026
N = 10_000_000                              # number of replications (chosen by the group)
# for reference: replications needed for a CI half-width of 0.5% of the mean, from a pilot run
pilot, _, _ = simulate_basic(np.random.default_rng(BASE_SEED - 1), 5000)
eps = 0.005 * abs(EG_analytic)
print(f"N = {N:,}  (pilot sd = {pilot.std(ddof=1):.1f}; N needed for half-width {eps:.1f} is only "
      f"{(1.96 * pilot.std(ddof=1) / eps) ** 2:,.0f})")

rng = np.random.default_rng(BASE_SEED)
Pi, D_s, X_s = simulate_basic(rng, N)
m_raw, sd_raw, ci_raw = ci95(Pi)
var_raw = Pi.var(ddof=1) / N
print(f"simulated mean profit = {m_raw:.2f},  sd = {sd_raw:.2f},  95% CI = [{ci_raw[0]:.2f}, {ci_raw[1]:.2f}]")
print(f"analytical E[G(Q)]    = {EG_analytic:.2f}  -> difference = {m_raw-EG_analytic:.2f}, "
      f"inside CI: {ci_raw[0] <= EG_analytic <= ci_raw[1]}")
print(f"Var(mean) = {var_raw:.3f}")

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.hist(Pi, bins=80, color="steelblue", edgecolor="white", density=True)
ax.axvline(m_raw, color="red", ls="--", label=f"mean = {m_raw:,.0f}")
ax.axvline(EG_analytic, color="black", ls=":", label=f"analytical = {EG_analytic:,.0f}")
ax.set_xlabel("Profit"); ax.set_ylabel("Density")
ax.set_title(f"Simulated profit of Q_alg (N = {N:,})")
ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/fig_hist_raw.png", dpi=200); plt.close(fig)
print("skewness:", float(((Pi - Pi.mean()) ** 3).mean() / Pi.std() ** 3).__round__(3),
      " 5%/50%/95% quantiles:", np.round(np.quantile(Pi, [0.05, 0.5, 0.95]), 1))

# --- CI coverage experiment -------------------------------------------------
M = 100
cover = 0
lo_hi = []
for m_ in range(M):
    x, _, _ = simulate_basic(np.random.default_rng(BASE_SEED + 1000 + m_), N)
    mm, _, (lo, hi) = ci95(x)
    lo_hi.append((mm, lo, hi))
    cover += (lo <= EG_analytic <= hi)
lo_hi = np.array(lo_hi)
print(f"CI coverage experiment: {cover}/{M} intervals contain the analytical mean -> coverage = {cover/M:.2f}")

fig, ax = plt.subplots(figsize=(7, 4.5))
for i_, (mm, lo, hi) in enumerate(lo_hi):
    ax.plot([lo, hi], [i_, i_], color="tab:green" if lo <= EG_analytic <= hi else "tab:red", lw=1)
ax.axvline(EG_analytic, color="black", ls="--", label="analytical E[G(Q)]")
ax.set_xlabel("Profit"); ax.set_ylabel("Run m")
ax.set_title(f"100 confidence intervals (coverage = {cover/M:.2f})")
ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/fig_ci_coverage.png", dpi=200); plt.close(fig)

# ----------------------------------------------------------------------------
# 3.2.1 CONTROL VARIATE   C = D - X(Q_alg)
# ----------------------------------------------------------------------------
print("\n=== 3.2.1 Control variate ===")
# same base seed => the very same replications as the raw run
Pi_cv_in, D_cv, X_cv = simulate_basic(np.random.default_rng(BASE_SEED), N)
assert np.allclose(Pi_cv_in, Pi)
C = D_cv - X_cv
# E[D] of the *truncated* demand used in the simulation: mu + sigma*L(mu/sigma)  (~ mu)
ED_trunc = mu + sigma * Lstd(mu / sigma)
EC = ED_trunc - np.sum(ER * Q_alg)
cov = np.cov(Pi, C, ddof=1)
beta = -cov[0, 1] / cov[1, 1]
Pi_cv = Pi + beta * (C - EC)
var_cv = Pi_cv.var(ddof=1) / N
VR_cv = 100 * (var_raw - var_cv) / var_raw
rho = np.corrcoef(Pi, C)[0, 1]
m_cv, _, ci_cv = ci95(Pi_cv)
print(f"E[C] = {EC:.3f},  beta_hat = {beta:.4f},  corr(Pi, C) = {rho:.4f}")
print(f"CV estimate = {m_cv:.2f},  95% CI = [{ci_cv[0]:.2f}, {ci_cv[1]:.2f}]")
print(f"Var(Pi_bar) = {var_raw:.4f},  Var(Pi_bar_cv) = {var_cv:.4f},  %VR_cv = {VR_cv:.2f}%  (theory 100*rho^2 = {100*rho**2:.2f}%)")

# ----------------------------------------------------------------------------
# 3.2.2 ANTITHETIC DEMAND  (N/2 pairs, yields independent per member of the pair)
# ----------------------------------------------------------------------------
print("\n=== 3.2.2 Antithetic demand ===")
rng = np.random.default_rng(BASE_SEED)
Np = N // 2
Zn = rng.standard_normal(Np)
Dp = np.maximum(0.0, mu + sigma * Zn)
Dm = np.maximum(0.0, mu - sigma * Zn)
Rp = draw_yields(rng, Np)
Rm = draw_yields(rng, Np)
Pi_p = profit(Dp, Rp @ Q_act, Rp @ cQ_act)
Pi_m = profit(Dm, Rm @ Q_act, Rm @ cQ_act)
Pi_pair = 0.5 * (Pi_p + Pi_m)
m_anti = Pi_pair.mean()
var_anti = Pi_pair.var(ddof=1) / Np
VR_anti = 100 * (var_raw - var_anti) / var_raw
h = 1.96 * np.sqrt(var_anti)
print(f"antithetic estimate = {m_anti:.2f},  95% CI = [{m_anti-h:.2f}, {m_anti+h:.2f}]")
print(f"Var(Pi_bar_anti) = {var_anti:.4f}  vs plain {var_raw:.4f}  -> %VR_anti = {VR_anti:.2f}%")
print(f"corr(Pi+, Pi-) = {np.corrcoef(Pi_p, Pi_m)[0,1]:.4f}")

# ----------------------------------------------------------------------------
# 3.3 STRESS TEST
# ----------------------------------------------------------------------------
print("\n=== 3.3 Stress test ===")
N_STRESS = 100_000
STRESS_SEED = 303
rng = np.random.default_rng(STRESS_SEED)
groups = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])           # G1={1,2,3}, G2={4,5,6}, G3={7..10}

E = (rng.random((N_STRESS, 3)) < 0.15).astype(int)          # group-level adverse events
H = E.sum(axis=1)
p_j = np.where(E[:, groups] == 1, np.minimum(0.90, p + 0.25), p)   # p_i^(j)
Zd = rng.random((N_STRESS, n)) < p_j
R_st = np.where(Zd, y, 1.0)
X_st = R_st @ Q_alg
proc_cost = R_st @ cQ

D0 = rng.normal(mu, sigma, N_STRESS)
D_st = np.maximum(0.0, (1 + 0.10 * H) * D0)
SP = rng.uniform(30 + 15 * H, 60 + 15 * H)

short = np.maximum(D_st - X_st, 0.0)
use_spot = SP < (s + k)
B_spot = short * use_spot
lost = short - B_spot
# profit: sales (incl. spot-covered units) at s, procurement + spot cost, salvage of leftovers, goodwill penalty on remaining lost sales
Pi_st = (s * (np.minimum(D_st, X_st) + B_spot) - proc_cost - SP * B_spot
         + r * np.maximum(X_st - D_st, 0.0) - k * lost)

m_st, sd_st, ci_st = ci95(Pi_st)
print(f"N_stress = {N_STRESS:,}, seed = {STRESS_SEED}")
print(f"mean profit = {m_st:.2f},  sd = {sd_st:.2f},  95% CI = [{ci_st[0]:.2f}, {ci_st[1]:.2f}]")
print(f"frequency of spot-market use (B>0)      = {np.mean(B_spot > 0):.4f}")
print(f"mean spot purchase (unconditional)      = {B_spot.mean():.2f} units "
      f"(given use: {B_spot[B_spot > 0].mean():.2f})")
print(f"mean spot market cost                   = {(SP * B_spot).mean():.2f}")
print(f"mean remaining lost sales               = {lost.mean():.2f} units")
print(f"P(H=0,1,2,3) = {[round(float(np.mean(H == h_)), 4) for h_ in range(4)]}")
print(f"mean profit by H: {[round(float(Pi_st[H == h_].mean()), 1) for h_ in range(4)]}")
print(f"5% quantile (VaR-like) = {np.quantile(Pi_st, 0.05):.1f},  "
      f"mean of worst 5% = {np.sort(Pi_st)[: int(0.05*N_STRESS)].mean():.1f}")
print(f"comparison: standard-environment mean {m_raw:.1f} (sd {sd_raw:.1f})  vs stress mean {m_st:.1f} (sd {sd_st:.1f})")

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.hist(Pi_st, bins=100, color="darkorange", edgecolor="white", density=True)
ax.axvline(m_st, color="red", ls="--", label=f"mean = {m_st:,.0f}")
ax.set_xlabel("Profit"); ax.set_ylabel("Density")
ax.set_title(f"Stress-test profit of Q_alg (N = {N_STRESS:,})")
ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/fig_hist_stress.png", dpi=200); plt.close(fig)

# save Q_alg and key numbers for later parts
np.save(f"{OUT}/Q_alg.npy", Q_alg)
print(f"\nFigures and Q_alg.npy saved in ./{OUT}/")
