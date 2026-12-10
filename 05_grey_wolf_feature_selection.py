from functools import lru_cache

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25,
    stratify=data.target, random_state=42
)
folds = StratifiedKFold(3, shuffle=True, random_state=42)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
rng = np.random.default_rng(42)
features = X_train.shape[1]
wolves = rng.random((16, features))

@lru_cache(maxsize=None)
def fitness(mask):
    selected = np.array(mask)
    if not selected.any():
        return float("inf")
    accuracy = cross_val_score(
        model, X_train[:, selected], y_train, cv=folds
    ).mean()
    return 1 - accuracy + 0.08 * selected.mean()

for step in range(30):
    scores = [fitness(tuple(wolf >= 0.5)) for wolf in wolves]
    leaders = wolves[np.argsort(scores)[:3]].copy()
    a = 2 * (1 - step / 29)
    shape = (3, *wolves.shape)
    A = a * (2 * rng.random(shape) - 1)
    C = 2 * rng.random(shape)
    leaders_expanded = leaders[:, None, :]
    D = np.abs(C * leaders_expanded - wolves)
    proposals = (leaders_expanded - A * D).mean(axis=0)
    wolves = np.clip(proposals, 0, 1)
    wolves[:3] = leaders

best_mask = min((tuple(wolf >= 0.5) for wolf in wolves), key=fitness)
selected = np.array(best_mask)
model.fit(X_train[:, selected], y_train)
print(f"Selected {selected.sum()} of {features} features")
for name in data.feature_names[selected]:
    print(" ", name)
accuracy = model.score(X_test[:, selected], y_test)
print(f"Held-out accuracy: {accuracy:.2%}")
