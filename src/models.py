import copy
from pathlib import Path
import random
from typing import Any

from interpret.glassbox import ExplainableBoostingClassifier
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

INPUT_DIM = 23
NUM_CLASSES = 2


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_mlp_shallow(
    input_dim: int = INPUT_DIM,
    num_classes: int = NUM_CLASSES,
) -> nn.Sequential:
    # 23 -> 64 -> 64 -> 2 ReLU MLP returning raw logits
    return nn.Sequential(
        nn.Linear(input_dim, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, num_classes),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class ProbGoodWrapper(nn.Module):
    # scalar P(Good | x) = softmax(logits)_1
    def __init__(self, logits_model: nn.Module, keepdim: bool = False) -> None:
        super().__init__()
        self.logits_model = logits_model
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(self.logits_model(x), dim=-1)[:, 1]
        if self.keepdim:
            return probs.unsqueeze(-1)
        return probs


class LogitMarginWrapper(nn.Module):
    # real logit margin m(x) = z_1(x) - z_0(x)
    def __init__(self, logits_model: nn.Module, keepdim: bool = False) -> None:
        super().__init__()
        self.logits_model = logits_model
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.logits_model(x)
        margin = logits[:, 1] - logits[:, 0]
        if self.keepdim:
            return margin.unsqueeze(-1)
        return margin


def predict_prob_good(
    model: Any,
    X: np.ndarray | torch.Tensor,
    batch_size: int = 2048,
) -> np.ndarray:
    if isinstance(model, nn.Module):
        model.eval()
        device = next(model.parameters()).device
        if isinstance(X, np.ndarray):
            X_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
        else:
            X_tensor = X.detach().to(dtype=torch.float32)

        preds = []
        with torch.no_grad():
            for start in range(0, X_tensor.shape[0], batch_size):
                batch = X_tensor[start : start + batch_size].to(device)
                out = model(batch)
                # handle raw 2-class logits as well as scalar probability wrappers
                if out.ndim == 2 and out.shape[1] == 2:
                    p = torch.softmax(out, dim=-1)[:, 1]
                elif out.ndim == 2 and out.shape[1] == 1:
                    p = out[:, 0]
                else:
                    p = out
                preds.append(p.cpu().numpy())
        return np.concatenate(preds, axis=0).astype(np.float64)

    X_np = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X, dtype=np.float64)
    return np.asarray(model.predict_proba(X_np)[:, 1], dtype=np.float64)


def train_mlp_shallow(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    seed: int = 0,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    batch_size: int = 128,
    max_epochs: int = 150,
    patience: int = 20,
    device: str = "cpu",
) -> tuple[nn.Sequential, dict[str, list[float]], int]:
    set_seed(seed)
    dev = torch.device(device)
    model = build_mlp_shallow(input_dim=X_train.shape[1]).to(dev)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    X_tr = X_train.to(dev)
    y_tr = y_train.to(dev)
    X_v = X_val.to(dev)
    y_v = y_val.to(dev)

    loader_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_gen,
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            tr_logits = model(X_tr)
            tr_loss = float(criterion(tr_logits, y_tr).item())
            tr_acc = float((tr_logits.argmax(dim=1) == y_tr).float().mean().item())

            val_logits = model(X_v)
            val_loss = float(criterion(val_logits, y_v).item())
            val_acc = float((val_logits.argmax(dim=1) == y_v).float().mean().item())

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        # early stopping on validation cross-entropy
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch


def save_torch_model(model: nn.Module, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    return out


def load_mlp_shallow(
    weights_path: str | Path,
    input_dim: int = INPUT_DIM,
    map_location: str = "cpu",
) -> nn.Sequential:
    model = build_mlp_shallow(input_dim=input_dim)
    state_dict = torch.load(weights_path, map_location=map_location, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def train_logistic_regression(
    X_train: np.ndarray | torch.Tensor,
    y_train: np.ndarray | torch.Tensor,
    C: float = 1.0,
    max_iter: int = 1000,
    random_state: int = 0,
) -> LogisticRegression:
    X_np = X_train.detach().cpu().numpy() if isinstance(X_train, torch.Tensor) else np.asarray(X_train)
    y_np = y_train.detach().cpu().numpy() if isinstance(y_train, torch.Tensor) else np.asarray(y_train)
    clf = LogisticRegression(C=C, max_iter=max_iter, random_state=random_state)
    clf.fit(X_np, y_np)
    return clf


def train_ebm(
    X_train: np.ndarray | torch.Tensor,
    y_train: np.ndarray | torch.Tensor,
    feature_names: list[str],
    monotone_constraints: list[int] | None = None,
    interactions: int | str = 0,
    random_state: int = 0,
    n_jobs: int = 1,
) -> ExplainableBoostingClassifier:
    X_np = X_train.detach().cpu().numpy() if isinstance(X_train, torch.Tensor) else np.asarray(X_train)
    y_np = y_train.detach().cpu().numpy() if isinstance(y_train, torch.Tensor) else np.asarray(y_train)
    ebm = ExplainableBoostingClassifier(
        feature_names=feature_names,
        interactions=interactions,
        monotone_constraints=monotone_constraints,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    ebm.fit(X_np, y_np)
    return ebm


def evaluate_predictions(
    y_true: np.ndarray | torch.Tensor,
    p_good: np.ndarray | torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_np = y_true.detach().cpu().numpy() if isinstance(y_true, torch.Tensor) else np.asarray(y_true, dtype=int)
    p_np = p_good.detach().cpu().numpy() if isinstance(p_good, torch.Tensor) else np.asarray(p_good, dtype=np.float64)
    # avoid log(0) in log_loss
    p_clipped = np.clip(p_np, 1e-7, 1.0 - 1e-7)
    y_pred = (p_np >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_np, y_pred, labels=[0, 1]).ravel()

    return {
        "accuracy": float(accuracy_score(y_np, y_pred)),
        "roc_auc": float(roc_auc_score(y_np, p_np)),
        "f1_good": float(f1_score(y_np, y_pred, pos_label=1, zero_division=0)),
        "precision_good": float(precision_score(y_np, y_pred, pos_label=1, zero_division=0)),
        "recall_good": float(recall_score(y_np, y_pred, pos_label=1, zero_division=0)),
        "brier_score": float(brier_score_loss(y_np, p_np)),
        "log_loss": float(log_loss(y_np, p_clipped)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def compute_rosenfeld_d(
    blackbox_metrics: dict[str, Any],
    transparent_metrics: dict[str, Any],
) -> dict[str, float]:
    # Rosenfeld gap D = P_blackbox - P_transparent
    return {
        "D_accuracy": float(blackbox_metrics["accuracy"] - transparent_metrics["accuracy"]),
        "D_roc_auc": float(blackbox_metrics["roc_auc"] - transparent_metrics["roc_auc"]),
        "D_f1_good": float(blackbox_metrics["f1_good"] - transparent_metrics["f1_good"]),
        "delta_brier": float(blackbox_metrics["brier_score"] - transparent_metrics["brier_score"]),
    }


def audit_logreg_coefficients(
    lr_model: LogisticRegression,
    feature_names: list[str],
    expected_directions: dict[str, int],
    X_train: np.ndarray | torch.Tensor,
) -> list[dict[str, Any]]:
    # flag coefficient signs inverted relative to expected domain monotonicity
    X_np = X_train.detach().cpu().numpy() if isinstance(X_train, torch.Tensor) else np.asarray(X_train, dtype=np.float64)
    corr = np.corrcoef(X_np, rowvar=False)
    coefs = lr_model.coef_.ravel()

    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(feature_names):
        exp_dir = int(expected_directions[name])
        coef = float(coefs[idx])
        sign = 1 if coef > 0 else (-1 if coef < 0 else 0)
        inverted = bool(exp_dir != 0 and sign != 0 and sign != exp_dir)

        row_corr = np.abs(corr[idx].copy())
        row_corr[idx] = -1.0
        max_partner_idx = int(np.argmax(row_corr))

        rows.append(
            {
                "feature": name,
                "index": idx,
                "coefficient": coef,
                "expected_direction": exp_dir,
                "sign_matches_domain": bool(exp_dir == 0 or sign == exp_dir),
                "sign_inverted": inverted,
                "max_abs_corr_partner": feature_names[max_partner_idx],
                "max_abs_corr": float(corr[idx, max_partner_idx]),
            }
        )
    return rows

