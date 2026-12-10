import random
from functools import lru_cache

from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = random.Random(42)
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
folds = StratifiedKFold(3, shuffle=True, random_state=42)
widths = (4, 8, 12, 16, 20, 24)
rates = (0.005, 0.01, 0.02, 0.04)

def model(genes):
    width, rate = genes
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(width,), learning_rate_init=rate,
            max_iter=2000, early_stopping=True, random_state=42
        )
    )

@lru_cache(maxsize=None)
def fitness(genes):
    scores = cross_val_score(model(genes), X_train, y_train, cv=folds)
    return scores.mean()

population = [(rng.choice(widths), rng.choice(rates)) for _ in range(16)]
for _ in range(20):
    parents = sorted(population, key=fitness, reverse=True)[:6]
    next_population = parents[:2]
    while len(next_population) < 16:
        first, second = rng.sample(parents, 2)
        width, rate = first[0], second[1]
        if rng.random() < 0.2:
            width = rng.choice(widths)
        if rng.random() < 0.2:
            rate = rng.choice(rates)
        next_population.append((width, rate))
    population = next_population

best = max(population, key=fitness)
network = model(best).fit(X_train, y_train)
print(f"Hidden units: {best[0]} | Learning rate: {best[1]}")
print(f"Cross-validation accuracy: {fitness(best):.3f}")
print(f"Held-out accuracy: {network.score(X_test, y_test):.3f}")
