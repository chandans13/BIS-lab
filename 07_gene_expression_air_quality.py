import random
from functools import lru_cache

import numpy as np

# Synthetic readings scaled to 0-1 and simulated AQI labels.
data_rng = np.random.default_rng(42)
X = data_rng.random((180, 3))
pm25, pm10, humidity = X.T
y = 20 + 105 * pm25 + 45 * pm10 + 35 * pm25 * humidity
y += data_rng.normal(0, 3, len(y))
train, validation, test = np.split(data_rng.permutation(len(y)), [110, 150])

rng = random.Random(42)
functions = {"+": np.add, "-": np.subtract, "*": np.multiply}
terminals = {"P": pm25, "D": pm10, "H": humidity}
head = 4
gene_length = 2 * head + 1
gene_count = 3

def symbols(position):
    if position % gene_length < head:
        return "+-*PDH"
    return "PDH"

@lru_cache(maxsize=None)
def express(gene):
    # Decode the breadth-first chromosome and evaluate its tree.
    def evaluate(index):
        token = gene[index]
        if token in terminals:
            return terminals[token], token
        left, right = children[index]
        a, a_text = evaluate(left)
        b, b_text = evaluate(right)
        return functions[token](a, b), f"({a_text}{token}{b_text})"

    children = {}
    cursor, next_child = 0, 1
    while cursor < next_child:
        if gene[cursor] in functions:
            children[cursor] = (next_child, next_child + 1)
            next_child += 2
        cursor += 1
    return evaluate(0)

def design(chromosome):
    genes = [chromosome[i:i + gene_length]
             for i in range(0, len(chromosome), gene_length)]
    values, formulas = zip(*(express(gene) for gene in genes))
    return np.column_stack((np.ones(len(y)), *values)), formulas

@lru_cache(maxsize=None)
def fitness(chromosome):
    matrix, _ = design(chromosome)
    coefficients = np.linalg.lstsq(matrix[train], y[train], rcond=None)[0]
    errors = matrix[validation] @ coefficients - y[validation]
    return np.mean(errors ** 2)

size = gene_length * gene_count
population = [tuple(rng.choice(symbols(i)) for i in range(size))
              for _ in range(50)]
for _ in range(75):
    parents = sorted(population, key=fitness)[:12]
    population = parents[:3]
    while len(population) < 50:
        first, second = rng.sample(parents, 2)
        cut = rng.randrange(1, size)
        child = list(first[:cut] + second[cut:])
        for index in range(size):
            if rng.random() < 0.08:
                child[index] = rng.choice(symbols(index))
        population.append(tuple(child))

best = min(population, key=fitness)
matrix, formulas = design(best)
fit_rows = np.concatenate((train, validation))
weights = np.linalg.lstsq(matrix[fit_rows], y[fit_rows], rcond=None)[0]
predictions = matrix[test] @ weights
print("Inputs: P = PM2.5, D = PM10, H = humidity (scaled)")
formula = " ".join(f"{w:+.2f}*{f}" for w, f in zip(weights[1:], formulas))
print(f"Estimated AQI = {weights[0]:.2f} {formula}")
for actual, predicted in zip(y[test[:4]], predictions[:4]):
    print(f"Simulated AQI: {actual:6.2f} | Estimated: {predicted:6.2f}")
print(f"Held-out MAE: {np.mean(np.abs(y[test] - predictions)):.2f} AQI")
