import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
np.random.seed(0)
profit = []
s = 45
k = 15
r = 10
c =20.14519834
N = 100000


for i in range(N):
    B = 0
    E_1 = stats.bernoulli.rvs(0.15)
    E_2 = stats.bernoulli.rvs(0.15)
    E_3 = stats.bernoulli.rvs(0.15)
    H = E_1 + E_2 + E_3
    demand = max(0,np.random.normal(353.1207454166006,76.0345963015797)*(1+0.1*H))
    SP = np.random.uniform(30 +15* H, 60 + 15*H)

    Z_5 = stats.bernoulli.rvs(min(0.20393933 + 0.25*E_2, 0.90))
    if Z_5 >=0.99:
        R = 0.42633403
    else:
        R = 1

    realized_supply = R*443.4047367
    S = max(0,demand-realized_supply)
    if SP < s + k:
        B = S

    L = S - B
    profit.append(s*(min(demand,realized_supply) + B)-c*realized_supply + r*max(0,realized_supply-demand)-k*L - SP * B)



print("profit mean",np.mean(profit))
print("std profit:", np.std(profit))

ci = stats.t.interval(
    confidence=0.95,
    df=len(profit)-1,
    loc=np.mean(profit),
    scale=np.std(profit)/N
)
print("confidence interval:",ci)
plt.hist(profit, bins=50, edgecolor='black')

plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Histogram')
plt.show()