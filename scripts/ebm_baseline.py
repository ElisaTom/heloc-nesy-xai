# Monotonic Explainable Boosting Machine (EBM) baseline
import json

import torch
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

import os
import matplotlib.pyplot as plt

X_train = torch.load("data/X_train.pt").numpy()
y_train = torch.load("data/y_train.pt").numpy()
X_val = torch.load("data/X_val.pt").numpy()
y_val = torch.load("data/y_val.pt").numpy()

with open("data/feature_monotonicity.json") as f:
    rules = json.load(f)

names = rules["feature_names"]
targets = rules["target_monotonic_features"]  # the 4 features with rules

# +1 = never decreasing, -1 = never increasing, 0 = free
constraints = [rules["directions"][n] if n in targets else 0 for n in names]

model = ExplainableBoostingClassifier(
    feature_names=names,
    monotone_constraints=constraints,
    interactions=0,  # one curve per feature, no pairs
    random_state=0,
)
model.fit(X_train, y_train)

predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)[:, 1]

print("Constrained features:", targets)
print("Validation accuracy:", round(accuracy_score(y_val, predictions), 4))
print("Validation ROC-AUC:", round(roc_auc_score(y_val, probabilities), 4))


explanation = model.explain_global()
fig, axes = plt.subplots(2, 2, figsize=(10, 7))

for ax, name in zip(axes.flat, targets):
    curve = explanation.data(names.index(name))
    ax.stairs(curve["scores"], curve["names"], baseline=None)
    ax.set_title(name)
    ax.set_xlabel("scaled value")
    ax.set_ylabel("contribution to 'good payer'")

plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/ebm_curves.png", dpi=150)
print("Saved figures/ebm_curves.png")