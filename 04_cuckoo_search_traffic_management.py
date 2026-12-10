from math import gamma, pi, sin

import numpy as np
import matplotlib.pyplot as plt

roads = ("North", "South", "East", "West")
demand = np.array([40, 25, 60, 15])
cycle = 100.0
minimum, maximum = 10.0, 40.0
rng = np.random.default_rng(42)

def feasible(values):
    # Find the common shift whose clipped values sum to the cycle.
    low, high = values.min() - maximum, values.max() - minimum
    for _ in range(45):
        shift = (low + high) / 2
        times = np.clip(values - shift, minimum, maximum)
        if times.sum() > cycle:
            low = shift
        else:
            high = shift
    return np.clip(values - (low + high) / 2, minimum, maximum)

def fitness(times):
    # Penalize demand receiving a disproportionately short green.
    return np.sum(demand ** 2 / times)

def levy_step():
    beta = 1.5
    numerator = gamma(1 + beta) * sin(pi * beta / 2)
    denominator = gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma = (numerator / denominator) ** (1 / beta)
    u = rng.normal(0, sigma, len(roads))
    v = rng.normal(size=len(roads))
    return u / np.maximum(np.abs(v), 1e-12) ** (1 / beta)

nests = np.array([feasible(rng.uniform(10, 40, 4)) for _ in range(24)])
scores = np.array([fitness(nest) for nest in nests])
for _ in range(400):
    source, target = rng.integers(len(nests), size=2)
    candidate = feasible(nests[source] + 2 * levy_step())
    score = fitness(candidate)
    if score < scores[target]:
        nests[target], scores[target] = candidate, score

    for index in np.argsort(scores)[-6:]:
        nests[index] = feasible(rng.uniform(10, 40, 4))
        scores[index] = fitness(nests[index])

best_index = scores.argmin()
best = nests[best_index]
for road, vehicles, time in zip(roads, demand, best):
    print(f"{road:5} | Traffic: {vehicles:2} | Green: {time:5.2f} s")
print(f"Total green time: {best.sum():.2f} s")
print(f"Best fitness: {scores[best_index]:.2f}")

plt.bar(roads, best)
plt.ylabel("Green time (s)")
plt.title("Cuckoo Search traffic allocation")
plt.tight_layout()
plt.savefig("04_cuckoo.png", dpi=150)
