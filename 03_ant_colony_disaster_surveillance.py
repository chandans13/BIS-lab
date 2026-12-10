import numpy as np

# Synthetic locations in kilometres. Site 0 is the drone base.
locations = np.array([[0, 0], [2, 3], [4, 1], [7, 4],
                      [8, 1], [3, 5], [6, 6]])
risk = np.array([0, 8, 5, 9, 4, 7, 10])
delta = locations[:, None, :] - locations[None, :, :]
distance = np.linalg.norm(delta, axis=2)
pheromone = np.ones(distance.shape)
rng = np.random.default_rng(42)

def build_route():
    route = [0]
    remaining = list(range(1, len(locations)))
    while remaining:
        current = route[-1]
        weights = (
            pheromone[current, remaining]
            * (1 + risk[remaining] / 10)
            / distance[current, remaining] ** 2
        )
        site = int(rng.choice(remaining, p=weights / weights.sum()))
        route.append(site)
        remaining.remove(site)
    return route + [0]

def evaluate(route):
    legs = distance[route[:-1], route[1:]]
    arrival = np.cumsum(legs)[:-1]
    weighted_arrival = arrival @ risk[route[1:-1]] / risk.sum()
    return legs.sum() + 0.35 * weighted_arrival, legs.sum()

best_score = float("inf")
for _ in range(60):
    routes = [build_route() for _ in range(24)]
    pheromone *= 0.8
    for route in routes:
        score, length = evaluate(route)
        if score < best_score:
            best_route, best_score, best_length = route, score, length
        for a, b in zip(route, route[1:]):
            pheromone[a, b] += 1 / score

print("Best route:", " -> ".join(map(str, best_route)))
print("Risk scores in survey order:", risk[best_route[1:-1]].tolist())
print(f"Round-trip distance: {best_length:.2f} km")
print(f"Risk-weighted route score: {best_score:.2f}")
