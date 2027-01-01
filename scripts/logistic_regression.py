# Logistic regression baseline
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

X_train = torch.load("data/X_train.pt").numpy()
y_train = torch.load("data/y_train.pt").numpy()
X_val = torch.load("data/X_val.pt").numpy()
y_val = torch.load("data/y_val.pt").numpy()

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)  # learn one weight per feature

predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)[:, 1]  # probability of "good payer"

print("Validation accuracy:", round(accuracy_score(y_val, predictions), 4))
print("Validation ROC-AUC:", round(roc_auc_score(y_val, probabilities), 4))


# Compare each learned weight with the expected direction
import json

with open("data/feature_monotonicity.json") as f:
    rules = json.load(f)

print()
for name, weight in zip(rules["feature_names"], model.coef_[0]):
    expected = rules["directions"][name]  # +1, -1 or 0 (no expectation)
    warning = "  <-- against common sense" if expected * weight < 0 else ""
    print(f"{name:35s} weight={weight:+.2f}  expected={expected:+d}{warning}")