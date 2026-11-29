import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

profit_positive = []
profit_negative = []
profit_average = []
s = 45
k = 15
r = 10
c =20.14519834
N = 100000

np.random.seed(3003)
for i in range(int(N/2)):
    Z = np.random.normal()
    demand_positive = max(0,353.1207454166006 + Z* 76.0345963015797)
    demand_negative = max(0,353.1207454166006 - Z* 76.0345963015797)
    if np.random.uniform() >= 0.20393933:
        R = 1
    else:
        R = 0.42633403
    realized_supply_positive = R*443.4047367

    if np.random.uniform() >= 0.20393933:
        R = 1
    else:
        R = 0.42633403
    realized_supply_negative = R*443.4047367

    profit_positive.append(s*min(demand_positive,realized_supply_positive)-c*realized_supply_positive + r*max(0,realized_supply_positive-demand_positive)-k*max(0,demand_positive-realized_supply_positive))
    profit_negative.append(s*min(demand_negative,realized_supply_negative)-c*realized_supply_negative + r*max(0,realized_supply_negative-demand_negative)-k*max(0,demand_negative-realized_supply_negative))
    profit_average.append(0.5*(profit_positive[i] + profit_negative[i]))

print("profit mean:",np.mean(profit_average))
print("var antithetic:", np.var(profit_average)/(N/2))

print("Variance reduction:",100 * ((92.75609560163414 -  np.var(profit_average)/(N/2)) / 92.75609560163414))