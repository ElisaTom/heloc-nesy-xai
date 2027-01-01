# Quick look at the preprocessed training data
import torch

X_train = torch.load("data/X_train.pt")  # customer features, scaled to [0, 1]
y_train = torch.load("data/y_train.pt")  # labels: 1 = good payer, 0 = bad payer

print("Customers and features:", X_train.shape)
print("First customer:", X_train[0])
print("Label of the first customer:", y_train[0].item())
print("Share of good payers:", y_train.float().mean().item())