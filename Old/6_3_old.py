"""
DMUU assignment - Section 6.3 (Group 3, instance l* = 3, seed 3003) with gurobipy.
Mean-variance ambiguity, scenario-wise Scarf approximation -> SOCP.

  max  (s-r)*mu + sum_i (r-c_i) E[R_i] Q_i - (s+k-r) * sum_u p_u t_u
  s.t. X_u = sum_i R_iu Q_i                          (u = 1..1024)
       a_u = X_u - mu
       w_u = 2 t_u + X_u - mu >= 0
       a_u^2 + sigma^2 <= w_u^2                      (second-order cone, <=> t_u >= psi(X_u))
       Q >= 0
"""
import itertools
import numpy as np
import gurobipy as gp
from gurobipy import GRB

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
n=10; ER=1-p*(1-y)

# ---------------- 2^10 supplier-yield scenarios ----------------
B=np.array(list(itertools.product([0,1],repeat=n)))
pu=np.prod(np.where(B==1,p,1-p),axis=1)
R=np.where(B==1,y,1.0)
U=len(pu)

# ---------------- Gurobi SOCP ----------------
m=gp.Model("scarf_socp")
Q=m.addVars(n,lb=0.0,name="Q")
t=m.addVars(U,lb=-GRB.INFINITY,name="t")          # epigraph of Scarf bound psi(X_u)
a=m.addVars(U,lb=-GRB.INFINITY,name="a")          # a_u = X_u - mu
w=m.addVars(U,lb=0.0,name="w")                    # w_u = 2 t_u + X_u - mu
sg=m.addVar(lb=sigma,ub=sigma,name="sigma")       # constant as variable (needed for cone form)

for u in range(U):
    X=gp.quicksum(R[u,i]*Q[i] for i in range(n))
    m.addConstr(a[u]==X-mu)
    m.addConstr(w[u]==2*t[u]+a[u])
    m.addQConstr(a[u]*a[u]+sg*sg<=w[u]*w[u])

m.setObjective((s-r)*mu+gp.quicksum((r-c[i])*ER[i]*Q[i] for i in range(n))
               -(s+k-r)*gp.quicksum(pu[u]*t[u] for u in range(U)),GRB.MAXIMIZE)
m.Params.OutputFlag=1
m.optimize()

Qs=np.array([Q[i].X for i in range(n)]); Qs[Qs<1e-6]=0
print("\nQ* =",np.round(Qs,3)," total =",round(Qs.sum(),3))
print("active suppliers:",[i+1 for i in range(n) if Qs[i]>1e-4])
print(f"conservative worst-case profit bound = {m.ObjVal:.4f}")
print(f"solver runtime = {m.Runtime:.3f}s")
