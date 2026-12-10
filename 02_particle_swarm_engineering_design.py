import numpy as np
import matplotlib.pyplot as plt

# Two normalized adjustments around a nominal engineering design.
# The quadratic benchmark measures the squared deviation from nominal.
def cost(positions):
    return np.sum(positions ** 2, axis=1)

rng = np.random.default_rng(42)
positions = rng.uniform(-5, 5, (25, 2))
velocities = rng.uniform(-1, 1, positions.shape)
personal_best = positions.copy()
personal_cost = cost(positions)
history = [personal_cost.min()]

for _ in range(100):
    global_best = personal_best[personal_cost.argmin()]
    r1 = rng.random(positions.shape)
    r2 = rng.random(positions.shape)
    velocities = (
        0.7 * velocities
        + 1.5 * r1 * (personal_best - positions)
        + 1.5 * r2 * (global_best - positions)
    )
    positions = np.clip(positions + velocities, -5, 5)
    scores = cost(positions)
    improved = scores < personal_cost
    personal_best[improved] = positions[improved]
    personal_cost[improved] = scores[improved]
    history.append(personal_cost.min())

best = personal_cost.argmin()
x, y = personal_best[best]
print(f"Optimal x: {x:.6g} | Optimal y: {y:.6g}")
print(f"Minimum cost: {personal_cost[best]:.6g}")

plt.plot(history)
plt.yscale("log")
plt.xlabel("Iteration")
plt.ylabel("Best design cost")
plt.title("PSO convergence")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("02_pso.png", dpi=150)
