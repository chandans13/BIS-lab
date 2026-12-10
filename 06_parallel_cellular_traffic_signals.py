import numpy as np

# 164 seconds of usable green, excluding amber and all-red periods.
vehicles = np.array([40, 20, 60, 30])
cycle, minimum, maximum = 164, 12, 60
rng = np.random.default_rng(42)
cell_count = 36

def fitness(plans):
    return np.sum(vehicles ** 2 / plans, axis=-1)

# Each cell holds one feasible plan. Generate plans by transferring time.
cells = np.full((cell_count, len(vehicles)), cycle // len(vehicles))
indices = np.arange(cell_count)

def mutate(plans):
    changed = plans.copy()
    source = rng.integers(len(vehicles), size=cell_count)
    offset = rng.integers(1, len(vehicles), size=cell_count)
    target = (source + offset) % len(vehicles)
    take = changed[indices, source] - minimum
    give = maximum - changed[indices, target]
    transfer = np.minimum(rng.integers(1, 9, cell_count), np.minimum(take, give))
    changed[indices, source] -= transfer
    changed[indices, target] += transfer
    return changed

for _ in range(12):
    cells = mutate(cells)

for _ in range(150):
    # Read every neighbour from the same generation on a ring.
    neighborhood = np.stack((np.roll(cells, 1, axis=0), cells,
                             np.roll(cells, -1, axis=0)), axis=1)
    leaders = neighborhood[indices, fitness(neighborhood).argmin(axis=1)]
    trials = mutate(leaders)
    improved = fitness(trials) < fitness(leaders)
    cells = np.where(improved[:, None], trials, leaders)

best = cells[fitness(cells).argmin()]
priority = int(vehicles.argmax())
for road, (count, seconds) in enumerate(zip(vehicles, best)):
    signal = "GREEN" if road == priority else "RED"
    print(f"Road {road + 1} | Vehicles: {count} | {seconds} s | {signal}")
print(f"Priority road: {priority + 1} | Total green: {best.sum()} s")
