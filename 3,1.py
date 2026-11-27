import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

profit = []
s = 45
k = 15
r = 10
c =20.14519834
N = 100000
seed = 3003
np.random.seed(seed)

for i in range(N):
    demand = max(0,np.random.normal(353.1207454166006,76.0345963015797))
    if np.random.uniform() >= 0.20393933:
        R = 1
    else:
        R = 0.42633403
    realized_supply = R*443.4047367
    profit.append(s*min(demand,realized_supply)-c*realized_supply + r*max(0,realized_supply-demand)-k*max(0,demand-realized_supply))


print("profit mean",np.mean(profit))
print("std profit:", np.std(profit))

ci = stats.t.interval(
    confidence=0.95,
    df=len(profit)-1,
    loc=np.mean(profit),
    scale=np.std(profit)/np.sqrt(N)
)
print("confidence interval:",ci)
plt.hist(profit, bins=50, edgecolor='black')


plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Histogram')
plt.show()

coverage = 0
for m in range(100):
    profit = []
    np.random.seed(m)
    for i in range(N):
        demand = max(0,np.random.normal(353.1207454166006,76.0345963015797))
        if np.random.uniform() >= 0.20393933:
            R = 1
        else:
            R = 0.42633403
        realized_supply = R*443.4047367
        profit.append(s*min(demand,realized_supply)-c*realized_supply + r*max(0,realized_supply-demand)-k*max(0,demand-realized_supply)) 
    mean_profit = np.mean(profit)
    std_profit = np.std(profit, ddof=1)
    lower = mean_profit - 1.96 * std_profit / np.sqrt(N)
    upper = mean_profit + 1.96 * std_profit / np.sqrt(N)    
    if lower <= 6535.45 <= upper:
        coverage += 1

coverage_rate = coverage / 100

print("Coverage rate:", coverage_rate)
print("Coverage percentage:", coverage_rate * 100, "%")