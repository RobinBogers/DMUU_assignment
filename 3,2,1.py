import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

profit = []
control = []
s = 45
k = 15
r = 10
c =20.14519834
N = 100000

np.random.seed(3003)
for i in range(N):
    demand = max(0,np.random.normal(353.1207454166006,76.0345963015797))
    if np.random.uniform() >= 0.20393933:
        R = 1
    else:
        R = 0.42633403
    realized_supply = R*443.4047367
    control.append(demand-realized_supply)
    profit.append(s*min(demand,realized_supply)-c*realized_supply + r*max(0,realized_supply-demand)-k*max(0,demand-realized_supply))

beta = - np.cov(control, profit)[0,1] / np.var(control)
control_mean = 353.1207454166006 - 0.88300694643999 * 443.4047367
profit_cv = np.zeros(N)
for i in range(N):
    profit_cv[i] = profit[i] + beta*(control[i]-control_mean)

print("var profit:",np.var(profit, ddof=1)/N)
print("var profit_cv:",np.var(profit_cv, ddof=1)/N)
print("Variance reduction:",100 * ((np.var(profit, ddof=1)/N) - (np.var(profit_cv, ddof=1)/N)) / ((np.var(profit, ddof=1)/N)))

