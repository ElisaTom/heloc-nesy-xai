import argparse
import json
import math
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data import (
    build_rejected_50,
    load_domain_meta,
    load_monotonicity_meta,
    load_scaler_params,
    load_splits,
)
from src.diagnostics import (
    compute_ale_1d,
    compute_dice_torch,
    compute_pdp_ice,
    extract_ebm_shape_1d,
    make_feature_grid,
    summarize_feature_monotonicity,
)
from src.models import (
    LogitMarginWrapper,
    ProbGoodWrapper,
    audit_logreg_coefficients,
    compute_rosenfeld_d,
    count_parameters,
    evaluate_predictions,
    load_mlp_shallow,
    predict_prob_good,
    save_torch_model,
    train_ebm,
    train_logistic_regression,
    train_mlp_shallow,
)


def _format_feature_unit_values(norm_vals: np.ndarray, feature_idx: int, scaler_params: dict) -> np.ndarray:
    scale = float(scaler_params["scale_"][feature_idx])
    min_bias = float(scaler_params["min_"][feature_idx])
    return (np.asarray(norm_vals, dtype=np.float64) - min_bias) / scale


_UNIT_LABELS = {
    "score_points": "score points",
    "months": "months",
    "count": "count",
    "percentage": "%",
    "ordinal_code": "ordinal code",
}


def _unit_label(domain_meta: dict, fname: str) -> str:
    raw_unit = domain_meta["features"][fname]["unit"]
    return _UNIT_LABELS.get(raw_unit, raw_unit.replace("_", " "))


def _sanitize_for_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    return obj


def plot_baseline_comparison(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Plot test Accuracy, ROC-AUC and Brier score across black-box and glass-box baselines."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    test_df = metrics_df[metrics_df["split"] == "test"].copy()

    order = [
        ("mlp_shallow_wd1e3", "MLP\n(wd=1e-3)", "#1f77b4"),
        ("mlp_shallow_wd0", "MLP\n(wd=0.0)", "#6baed6"),
        ("logreg", "Logistic\nReg.", "#ff7f0e"),
        ("ebm_monotone", "EBM-Mono\n(4 targets)", "#2ca02c"),
        ("ebm_monotone_all", "EBM-Mono\n(all 20)", "#1b7837"),
        ("ebm_free", "EBM-Free\n(interact.)", "#9467bd"),
    ]
    rows = []
    labels = []
    colors = []
    for key, label, col in order:
        sub = test_df[test_df["model"] == key]
        if len(sub) == 1:
            rows.append(sub.iloc[0])
            labels.append(label)
            colors.append(col)

    x = np.arange(len(rows))
    accs = [r["accuracy"] for r in rows]
    aucs = [r["roc_auc"] for r in rows]
    briers = [r["brier_score"] for r in rows]

    mlp_ref = test_df[test_df["model"] == "mlp_shallow_wd1e3"].iloc[0]
    ebm_ref = test_df[test_df["model"] == "ebm_monotone_all"].iloc[0]
    ref_vals = [float(mlp_ref["accuracy"]), float(mlp_ref["roc_auc"]), float(mlp_ref["brier_score"])]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), constrained_layout=True)

    for ax, vals, ref_v, title, ylabel, ylim, fmt in [
        (axes[0], accs, ref_vals[0], "Test accuracy (higher is better)", "Accuracy", (0.65, 0.77), "{:.3f}"),
        (axes[1], aucs, ref_vals[1], "Test ROC-AUC (higher is better)", "ROC-AUC", (0.74, 0.83), "{:.4f}"),
        (axes[2], briers, ref_vals[2], "Test Brier score (lower is better)", "Brier score", (0.15, 0.21), "{:.4f}"),
    ]:
        bars = ax.bar(x, vals, width=0.62, color=colors, edgecolor="#222222", linewidth=0.6, alpha=0.9)
        ax.axhline(ref_v, color="#1f77b4", linestyle=":", linewidth=1.1, alpha=0.75)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.3, rotation=20, ha="right")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + (ylim[1] - ylim[0]) * 0.018,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    d_acc = float(mlp_ref["accuracy"] - ebm_ref["accuracy"])
    d_auc = float(mlp_ref["roc_auc"] - ebm_ref["roc_auc"])
    d_brier = float(mlp_ref["brier_score"] - ebm_ref["brier_score"])
    fig.suptitle(
        f"Rosenfeld gap D = MLP (wd=1e-3) - EBM-Mono (all 20): "
        f"D_acc = {d_acc:+.4f}, D_AUC = {d_auc:+.4f}, delta_Brier = {d_brier:+.4f}",
        fontsize=10.5,
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_wd_gate_violations(diag_df: pd.DataFrame, target_features: list[str], out_path: Path) -> None:
    """Compare monotonicity violations across all 20 directional features for wd=1e-3 vs wd=0.0."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_1e3 = diag_df[diag_df["model"] == "mlp_shallow_wd1e3"].set_index("feature")
    sub_0 = diag_df[diag_df["model"] == "mlp_shallow_wd0"].set_index("feature")

    # sort features by wd=1e-3 global ICE profile violation rate, then wd=0.0
    sort_score = sub_1e3["global_ice_profile_violation_rate"] + 0.5 * sub_0["global_ice_profile_violation_rate"]
    features = sort_score.sort_values(ascending=True).index.tolist()
    target_set = set(target_features)

    y = np.arange(len(features))
    h = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 7.0), sharey=True, constrained_layout=True)

    panels = [
        ("global_ice_profile_violation_rate", "Global ICE profile violation rate"),
        ("local_ice_profile_violation_rate", "Local ICE (+/-15%) profile violation rate"),
        ("ale_sample_weighted_violation_rate", "ALE on-manifold violation rate (sample-weighted)"),
    ]

    for ax, (col, title) in zip(axes, panels):
        v1 = [sub_1e3.loc[f, col] for f in features]
        v0 = [sub_0.loc[f, col] for f in features]
        ax.barh(y + h / 2, v1, height=h, color="#1f77b4", label="MLP-Shallow (wd=1e-3)")
        ax.barh(y - h / 2, v0, height=h, color="#d62728", alpha=0.82, label="MLP-Shallow (wd=0.0)")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Violation fraction")
        ax.set_xlim(0.0, 1.05)
        ax.grid(axis="x", alpha=0.3)

    tick_labels = [f"{f} *" if f in target_set else f for f in features]
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(tick_labels, fontsize=8.5)
    for lbl, fname in zip(axes[0].get_yticklabels(), features):
        if fname in target_set:
            lbl.set_fontweight("bold")
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.supxlabel("* = selected 4 target monotonic features", fontsize=8.8)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_pdp_ale_ice_dice(
    mlp_model: torch.nn.Module,
    mlp_label: str,
    ebm_monotone,
    X_train: torch.Tensor,
    X_test: torch.Tensor,
    X_bench100: torch.Tensor,
    feature_names: list[str],
    directions: dict[str, int],
    target_features: list[str],
    scaler_params: dict,
    domain_meta: dict,
    out_path: Path,
) -> None:
    """Plot PDP vs ALE, c-ICE and d-ICE for the selected MLP alongside EBM-Monotone."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_feat = len(target_features)
    fig, axes = plt.subplots(n_feat, 3, figsize=(14.8, 3.6 * n_feat), constrained_layout=True)
    if n_feat == 1:
        axes = axes[None, :]

    X_train_np = X_train.cpu().numpy()
    X_test_np = X_test.cpu().numpy()
    X_b100_np = X_bench100.cpu().numpy()
    last_shown_dice_dir = None

    for row_idx, fname in enumerate(target_features):
        fidx = feature_names.index(fname)
        direction = int(directions[fname])
        dir_str = "increasing (+1)" if direction == 1 else "decreasing (-1)"
        unit_str = _unit_label(domain_meta, fname)

        grid, _ = make_feature_grid(X_train_np, fidx, n_grid=50)
        grid_raw = _format_feature_unit_values(grid, fidx, scaler_params)

        # restrict ALE samples to the same [q02, q98] domain used by PDP
        in_grid_mask = (X_test_np[:, fidx] >= grid[0]) & (X_test_np[:, fidx] <= grid[-1])
        X_test_in_grid = X_test_np[in_grid_mask]

        pdp_mlp = compute_pdp_ice(mlp_model, X_test_np, fidx, grid)
        ale_mlp = compute_ale_1d(mlp_model, X_test_in_grid, fidx, n_bins=20)
        ale_x_raw = _format_feature_unit_values(ale_mlp["edges"], fidx, scaler_params)

        pdp_ebm = compute_pdp_ice(ebm_monotone, X_test_np, fidx, grid)
        ale_ebm = compute_ale_1d(ebm_monotone, X_test_in_grid, fidx, n_bins=20)
        ale_ebm_x_raw = _format_feature_unit_values(ale_ebm["edges"], fidx, scaler_params)

        # centered PDP vs ALE (MLP and EBM-Monotone) on [q02, q98]
        ax0 = axes[row_idx, 0]
        ax0.plot(grid_raw, pdp_mlp["pdp_centered"], color="#1f77b4", linestyle="--", linewidth=1.8, label=f"{mlp_label} PDP (centered)")
        ax0.plot(ale_x_raw, ale_mlp["ale_edges"], color="#d62728", linewidth=2.2, label=f"{mlp_label} ALE (on-manifold)")
        ax0.plot(ale_ebm_x_raw, ale_ebm["ale_edges"], color="#2ca02c", linestyle="-.", linewidth=1.8, label="EBM-Monotone ALE")
        ax0.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
        ax0.set_xlim(grid_raw[0], grid_raw[-1])
        ax0.set_title(f"{fname} ({dir_str}): PDP vs ALE [q02, q98]", fontsize=9.5)
        ax0.set_ylabel("Centered effect on P(Good)")
        ax0.grid(True, alpha=0.25)
        if row_idx == 0:
            ax0.legend(fontsize=7.8, loc="best")

        ax1 = axes[row_idx, 1]
        ice_b100 = compute_pdp_ice(mlp_model, X_b100_np, fidx, grid)
        c_ice = ice_b100["c_ice"]
        for i in range(c_ice.shape[0]):
            ax1.plot(grid_raw, c_ice[i], color="#1f77b4", alpha=0.14, linewidth=0.8)
        ax1.plot(grid_raw, c_ice.mean(axis=0), color="#111111", linewidth=2.2, label="Mean c-ICE (100 profiles)")
        ebm_c_pdp = pdp_ebm["pdp"] - pdp_ebm["pdp"][0]
        ax1.plot(grid_raw, ebm_c_pdp, color="#2ca02c", linestyle="--", linewidth=1.8, label="EBM-Monotone c-PDP")
        ax1.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
        ax1.set_title(f"{fname}: c-ICE ({mlp_label})", fontsize=9.5)
        ax1.set_ylabel("Delta P(Good) from grid start")
        ax1.grid(True, alpha=0.25)
        if row_idx == 0:
            ax1.legend(fontsize=7.8, loc="best")

        # d-ICE partial derivatives with violation region shaded
        ax2 = axes[row_idx, 2]
        d_ice = compute_dice_torch(mlp_model, X_b100_np, fidx, grid)
        for i in range(d_ice.shape[0]):
            ax2.plot(grid_raw, d_ice[i], color="#ff7f0e", alpha=0.15, linewidth=0.8)
        ax2.plot(grid_raw, d_ice.mean(axis=0), color="#111111", linewidth=2.1, label="Mean d-ICE")
        ax2.axhline(0.0, color="#222222", linestyle="--", linewidth=1.1)
        ymin, ymax = ax2.get_ylim()
        if direction == 1:
            ax2.axhspan(min(ymin, -0.05), 0.0, color="#d62728", alpha=0.08, label="Violation region (dP/dx < 0)")
        else:
            ax2.axhspan(0.0, max(ymax, 0.05), color="#d62728", alpha=0.08, label="Violation region (dP/dx > 0)")
        ax2.set_title(f"{fname}: d-ICE partial derivative", fontsize=9.5)
        ax2.set_ylabel("dP(Good) / d(x_scaled)")
        ax2.grid(True, alpha=0.25)
        if row_idx == 0 or direction != last_shown_dice_dir:
            ax2.legend(fontsize=7.8, loc="best")
            last_shown_dice_dir = direction

        for ax in (ax0, ax1, ax2):
            ax.set_xlabel(f"Value ({unit_str})")

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_ebm_shapes(
    ebm_monotone,
    ebm_free,
    feature_names: list[str],
    directions: dict[str, int],
    target_features: list[str],
    scaler_params: dict,
    domain_meta: dict,
    out_path: Path,
) -> None:
    """Plot 1D log-odds shape functions comparing EBM-Monotone and EBM-Free on target features."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(target_features), figsize=(4.0 * len(target_features), 3.6), constrained_layout=True)
    if len(target_features) == 1:
        axes = [axes]

    for ax, fname in zip(axes, target_features):
        fidx = feature_names.index(fname)
        direction = int(directions[fname])
        unit_str = _unit_label(domain_meta, fname)
        s_mono = extract_ebm_shape_1d(ebm_monotone, fidx, direction=direction)
        s_free = extract_ebm_shape_1d(ebm_free, fidx, direction=direction)

        x_mono = _format_feature_unit_values(s_mono["midpoints"], fidx, scaler_params)
        x_free = _format_feature_unit_values(s_free["midpoints"], fidx, scaler_params)

        ax.step(x_mono, s_mono["scores"], where="mid", color="#2ca02c", linewidth=2.0, label="EBM-Monotone")
        ax.step(x_free, s_free["scores"], where="mid", color="#9467bd", linestyle="--", linewidth=1.6, alpha=0.85, label="EBM-Free")
        ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
        dir_lbl = "+1" if direction == 1 else "-1"
        ax.set_title(f"{fname} ({dir_lbl})", fontsize=9.8)
        ax.set_xlabel(f"Value ({unit_str})")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Log-odds shape score")
    axes[0].legend(fontsize=8.2, loc="best")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline models and run PDP/ALE/ICE monotonicity diagnostics.")
    parser.add_argument(
        "--selected-baseline",
        choices=["wd1e3", "wd0"],
        default="wd1e3",
        help="MLP baseline variant to save as models/mlp_baseline.pt and use for rejected_50.pt.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=2,
        help="CPU threads for PyTorch determinism across scripts.",
    )
    parser.add_argument(
        "--load-existing",
        action="store_true",
        help="Load existing checkpoints from models/ and rejected_50.pt without retraining.",
    )
    args = parser.parse_args()
    torch.set_num_threads(int(args.torch_threads))

    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "output" / "results"
    figures_dir = PROJECT_ROOT / "output" / "figures"
    for d in (models_dir, results_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    splits = load_splits(data_dir)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    X_test_raw = splits["X_test_raw"]

    domain_meta = load_domain_meta(data_dir)
    mono_meta = load_monotonicity_meta(data_dir)
    scaler_params = load_scaler_params(data_dir)
    bench_100 = torch.load(data_dir / "benchmark_100.pt", map_location="cpu", weights_only=True)

    feature_names: list[str] = mono_meta["feature_names"]
    directions: dict[str, int] = mono_meta["directions"]
    target_features: list[str] = mono_meta["target_monotonic_features"]

    if args.load_existing:
        print("Loading existing baseline checkpoints from models/...")
        mlp_wd1e3 = load_mlp_shallow(models_dir / "mlp_shallow_wd1e3.pt", input_dim=X_train.shape[1])
        mlp_wd0 = load_mlp_shallow(models_dir / "mlp_shallow_wd0.pt", input_dim=X_train.shape[1])
        lr_model = joblib.load(models_dir / "logreg_baseline.joblib")
        ebm_mono = joblib.load(models_dir / "ebm_monotone.joblib")
        ebm_mono_all = joblib.load(models_dir / "ebm_monotone_all.joblib")
        ebm_free = joblib.load(models_dir / "ebm_free.joblib")

        summary_path = results_dir / "baseline_summary.json"
        if summary_path.exists():
            with open(summary_path, "r", encoding="utf-8") as f:
                prev_summary = json.load(f)
            training_info = prev_summary.get("mlp_training_info", {})
        else:
            training_info = {
                "best_epoch_wd1e3": None,
                "total_epochs_wd1e3": None,
                "best_epoch_wd0": None,
                "total_epochs_wd0": None,
                "num_parameters": int(count_parameters(mlp_wd1e3)),
            }
    else:
        # train MLP-Shallow with and without L2 weight decay
        print("Training MLP-Shallow (weight_decay=1e-3, seed=0)...")
        mlp_wd1e3, hist_1e3, best_ep_1e3 = train_mlp_shallow(
            X_train, y_train, X_val, y_val, seed=args.seed, weight_decay=1e-3, device="cpu"
        )
        save_torch_model(mlp_wd1e3, models_dir / "mlp_shallow_wd1e3.pt")

        print("Training MLP-Shallow (weight_decay=0.0, seed=0)...")
        mlp_wd0, hist_0, best_ep_0 = train_mlp_shallow(
            X_train, y_train, X_val, y_val, seed=args.seed, weight_decay=0.0, device="cpu"
        )
        save_torch_model(mlp_wd0, models_dir / "mlp_shallow_wd0.pt")

        print("Training LogisticRegression baseline...")
        lr_model = train_logistic_regression(X_train, y_train, C=1.0, max_iter=1000, random_state=args.seed)
        joblib.dump(lr_model, models_dir / "logreg_baseline.joblib")

        target_constraints = [directions[n] if n in target_features else 0 for n in feature_names]
        all_constraints = [int(directions[n]) for n in feature_names]

        print("Training EBM-Monotone (4 target monotonic features, interactions=0)...")
        ebm_mono = train_ebm(
            X_train, y_train, feature_names=feature_names, monotone_constraints=target_constraints,
            interactions=0, random_state=args.seed, n_jobs=1
        )
        joblib.dump(ebm_mono, models_dir / "ebm_monotone.joblib")

        print("Training EBM-Monotone-All (all 20 directional features, interactions=0)...")
        ebm_mono_all = train_ebm(
            X_train, y_train, feature_names=feature_names, monotone_constraints=all_constraints,
            interactions=0, random_state=args.seed, n_jobs=1
        )
        joblib.dump(ebm_mono_all, models_dir / "ebm_monotone_all.joblib")

        print("Training EBM-Free (unconstrained, default interactions='3x')...")
        ebm_free = train_ebm(
            X_train, y_train, feature_names=feature_names, monotone_constraints=None,
            interactions="3x", random_state=args.seed, n_jobs=1
        )
        joblib.dump(ebm_free, models_dir / "ebm_free.joblib")

        training_info = {
            "best_epoch_wd1e3": int(best_ep_1e3),
            "total_epochs_wd1e3": int(len(hist_1e3["train_loss"])),
            "best_epoch_wd0": int(best_ep_0),
            "total_epochs_wd0": int(len(hist_0["train_loss"])),
            "num_parameters": int(count_parameters(mlp_wd1e3)),
            "torch_threads": int(args.torch_threads),
        }

    # quick numerical sanity check on probability and logit-margin wrappers
    prob_wrap = ProbGoodWrapper(mlp_wd1e3)
    margin_wrap = LogitMarginWrapper(mlp_wd1e3)
    with torch.no_grad():
        p_direct = torch.softmax(mlp_wd1e3(X_test[:16]), dim=-1)[:, 1]
        p_from_wrap = prob_wrap(X_test[:16])
        p_from_margin = torch.sigmoid(margin_wrap(X_test[:16]))
        assert torch.allclose(p_direct, p_from_wrap, atol=1e-6)
        assert torch.allclose(p_direct, p_from_margin, atol=1e-6)

    models_registry = {
        "mlp_shallow_wd1e3": mlp_wd1e3,
        "mlp_shallow_wd0": mlp_wd0,
        "logreg": lr_model,
        "ebm_monotone": ebm_mono,
        "ebm_monotone_all": ebm_mono_all,
        "ebm_free": ebm_free,
    }
    split_pairs = [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]

    metrics_rows = []
    metrics_nested: dict[str, dict] = {}
    for mname, model in models_registry.items():
        metrics_nested[mname] = {}
        for sname, Xs, ys in split_pairs:
            probs = predict_prob_good(model, Xs)
            res = evaluate_predictions(ys, probs)
            metrics_nested[mname][sname] = res
            metrics_rows.append(
                {
                    "model": mname,
                    "split": sname,
                    "accuracy": res["accuracy"],
                    "roc_auc": res["roc_auc"],
                    "f1_good": res["f1_good"],
                    "precision_good": res["precision_good"],
                    "recall_good": res["recall_good"],
                    "brier_score": res["brier_score"],
                    "log_loss": res["log_loss"],
                }
            )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(results_dir / "baseline_metrics.csv", index=False)

    # Rosenfeld gap D = P_b - P_t on test split
    rosenfeld = {}
    for bb_name in ["mlp_shallow_wd1e3", "mlp_shallow_wd0"]:
        rosenfeld[bb_name] = {}
        for tr_name in ["logreg", "ebm_monotone", "ebm_monotone_all", "ebm_free"]:
            rosenfeld[bb_name][f"vs_{tr_name}"] = compute_rosenfeld_d(
                metrics_nested[bb_name]["test"],
                metrics_nested[tr_name]["test"],
            )

    lr_audit = audit_logreg_coefficients(lr_model, feature_names, directions, X_train)
    pd.DataFrame(lr_audit).to_csv(results_dir / "logreg_coefficient_audit.csv", index=False)

    directional_features = [f for f in feature_names if directions[f] != 0]

    target_4_shape_audit = {}
    for fname in target_features:
        fidx = feature_names.index(fname)
        s_mono = extract_ebm_shape_1d(ebm_mono, fidx, direction=directions[fname])
        s_mono_all = extract_ebm_shape_1d(ebm_mono_all, fidx, direction=directions[fname])
        s_free = extract_ebm_shape_1d(ebm_free, fidx, direction=directions[fname])
        target_4_shape_audit[fname] = {
            "ebm_monotone_step_viol_rate": s_mono["shape_step_violation_rate"],
            "ebm_monotone_total_drop": s_mono["shape_total_drop"],
            "ebm_monotone_all_step_viol_rate": s_mono_all["shape_step_violation_rate"],
            "ebm_monotone_all_total_drop": s_mono_all["shape_total_drop"],
            "ebm_free_step_viol_rate": s_free["shape_step_violation_rate"],
            "ebm_free_total_drop": s_free["shape_total_drop"],
        }

    all_20_shape_summary = {}
    for ename, emodel in [
        ("ebm_monotone", ebm_mono),
        ("ebm_monotone_all", ebm_mono_all),
        ("ebm_free", ebm_free),
    ]:
        step_rates = []
        max_drop = 0.0
        violating = {}
        for fname in directional_features:
            fidx = feature_names.index(fname)
            sh = extract_ebm_shape_1d(emodel, fidx, direction=directions[fname])
            rate = float(sh["shape_step_violation_rate"])
            drop = float(sh["shape_total_drop"])
            step_rates.append(rate)
            if drop > max_drop:
                max_drop = drop
            if rate > 0.0:
                violating[fname] = {
                    "step_viol_rate": rate,
                    "total_drop": drop,
                }
        all_20_shape_summary[ename] = {
            "n_violating_features": int(len(violating)),
            "violating_features": list(violating.keys()),
            "mean_step_viol_rate": float(np.mean(step_rates)),
            "max_total_drop": float(max_drop),
            "violating_feature_details": violating,
        }

    ebm_shape_audit = {
        "target_4_features": target_4_shape_audit,
        "all_20_directional_summary": all_20_shape_summary,
    }

    print(f"Running PDP/ALE/ICE/d-ICE diagnostics across {len(directional_features)} directional features...")
    diag_rows = []
    for mname, model in models_registry.items():
        for fname in directional_features:
            fidx = feature_names.index(fname)
            summary_row, _ = summarize_feature_monotonicity(
                model,
                X_ref=X_train,
                X_eval=X_test,
                feature_idx=fidx,
                feature_name=fname,
                direction=int(directions[fname]),
                n_grid=50,
                n_ale_bins=20,
                local_radius=0.15,
                n_local=21,
                tol=1e-5,
            )
            summary_row["model"] = mname
            summary_row["is_default_target"] = bool(fname in target_features)
            diag_rows.append(summary_row)

    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(results_dir / "monotonicity_diagnostics_all_features.csv", index=False)

    # aggregate monotonicity violation rates comparing wd=1e-3 vs wd=0.0
    def _agg_gate(df_sub: pd.DataFrame) -> dict:
        return {
            "mean_pdp_step_viol_rate": float(df_sub["pdp_step_violation_rate"].mean()),
            "mean_ale_bin_viol_rate": float(df_sub["ale_bin_violation_rate"].mean()),
            "mean_ale_sample_viol_rate": float(df_sub["ale_sample_weighted_violation_rate"].mean()),
            "mean_ale_total_drop": float(df_sub["ale_total_drop"].mean()),
            "mean_global_ice_step_viol_rate": float(df_sub["global_ice_step_violation_rate"].mean()),
            "mean_global_ice_profile_viol_rate": float(df_sub["global_ice_profile_violation_rate"].mean()),
            "mean_global_dice_point_viol_rate": float(df_sub["global_dice_point_violation_rate"].mean()),
            "mean_local_ice_step_viol_rate": float(df_sub["local_ice_step_violation_rate"].mean()),
            "mean_local_ice_profile_viol_rate": float(df_sub["local_ice_profile_violation_rate"].mean()),
            "mean_local_dice_point_viol_rate": float(df_sub["local_dice_point_violation_rate"].mean()),
            "max_global_ice_total_drop": float(df_sub["global_ice_max_total_drop"].max()),
            "max_local_ice_total_drop": float(df_sub["local_ice_max_total_drop"].max()),
        }

    gate_report = {}
    for mname in ["mlp_shallow_wd1e3", "mlp_shallow_wd0", "logreg", "ebm_monotone", "ebm_monotone_all", "ebm_free"]:
        sub_all = diag_df[diag_df["model"] == mname]
        sub_tgt = sub_all[sub_all["is_default_target"]]
        gate_report[mname] = {
            "all_20_directional": _agg_gate(sub_all),
            "target_4_features": _agg_gate(sub_tgt),
            "per_target_feature": sub_tgt.set_index("feature")[
                [
                    "pdp_step_violation_rate",
                    "pdp_total_drop",
                    "ale_bin_violation_rate",
                    "ale_sample_weighted_violation_rate",
                    "ale_total_drop",
                    "global_ice_step_violation_rate",
                    "global_ice_profile_violation_rate",
                    "global_ice_max_total_drop",
                    "global_dice_point_violation_rate",
                    "local_ice_step_violation_rate",
                    "local_ice_profile_violation_rate",
                    "local_ice_max_total_drop",
                    "local_dice_point_violation_rate",
                ]
            ].to_dict(orient="index"),
        }

    with open(results_dir / "baseline_gate_report.json", "w", encoding="utf-8") as f:
        json.dump(_sanitize_for_json(gate_report), f, indent=2, allow_nan=False)

    selected_model = mlp_wd1e3 if args.selected_baseline == "wd1e3" else mlp_wd0
    selected_name = "mlp_shallow_wd1e3" if args.selected_baseline == "wd1e3" else "mlp_shallow_wd0"
    selected_label = "MLP-Shallow (wd=1e-3)" if args.selected_baseline == "wd1e3" else "MLP-Shallow (wd=0.0)"

    if args.load_existing:
        rejected_50 = torch.load(data_dir / "rejected_50.pt", map_location="cpu", weights_only=True)
    else:
        save_torch_model(selected_model, models_dir / "mlp_baseline.pt")
        p_good_test_selected = predict_prob_good(selected_model, X_test)
        rejected_50 = build_rejected_50(
            p_good_test=p_good_test_selected,
            X_test=X_test,
            X_test_raw=X_test_raw,
            y_test=y_test,
            feature_names=feature_names,
            output_path=data_dir / "rejected_50.pt",
            seed=args.seed,
        )

    baseline_summary = {
        "seed": args.seed,
        "torch_threads": int(args.torch_threads),
        "selected_baseline": selected_name,
        "target_monotonic_features": target_features,
        "mlp_training_info": training_info,
        "metrics": metrics_nested,
        "rosenfeld_D_test": rosenfeld,
        "ebm_shape_monotonicity_audit": ebm_shape_audit,
        "logreg_sign_inversions": [r for r in lr_audit if r["sign_inverted"]],
        "rejected_50_metadata": rejected_50["metadata"],
    }
    with open(results_dir / "baseline_summary.json", "w", encoding="utf-8") as f:
        json.dump(_sanitize_for_json(baseline_summary), f, indent=2, allow_nan=False)

    plot_baseline_comparison(metrics_df, figures_dir / "baseline_comparison_rosenfeld.png")
    plot_wd_gate_violations(diag_df, target_features, figures_dir / "baseline_wd_gate_violations.png")
    plot_pdp_ale_ice_dice(
        mlp_model=selected_model,
        mlp_label=selected_label,
        ebm_monotone=ebm_mono,
        X_train=X_train,
        X_test=X_test,
        X_bench100=bench_100["X"],
        feature_names=feature_names,
        directions=directions,
        target_features=target_features,
        scaler_params=scaler_params,
        domain_meta=domain_meta,
        out_path=figures_dir / "baseline_pdp_vs_ale_ice_dice.png",
    )
    plot_ebm_shapes(
        ebm_monotone=ebm_mono,
        ebm_free=ebm_free,
        feature_names=feature_names,
        directions=directions,
        target_features=target_features,
        scaler_params=scaler_params,
        domain_meta=domain_meta,
        out_path=figures_dir / "ebm_shape_functions.png",
    )

    print("\n=== Test Metrics Summary ===")
    print(
        metrics_df[metrics_df["split"] == "test"][
            ["model", "accuracy", "roc_auc", "f1_good", "brier_score", "log_loss"]
        ].to_string(index=False)
    )
    print("\n=== MLP Training Info ===")
    print(json.dumps(training_info, indent=2))
    print("\n=== Rosenfeld D (MLP wd=1e-3 vs Transparent Baselines) ===")
    print(json.dumps(rosenfeld["mlp_shallow_wd1e3"], indent=2))
    print("\n=== LogisticRegression Sign Inversions ===")
    for inv in baseline_summary["logreg_sign_inversions"]:
        print(
            f"  {inv['feature']}: coef={inv['coefficient']:.3f}, expected={inv['expected_direction']}, "
            f"max_corr={inv['max_abs_corr']:.3f} with {inv['max_abs_corr_partner']}"
        )
    print("\n=== Target 4 Features (wd=1e-3 vs wd=0.0) ===")
    for mname in ["mlp_shallow_wd1e3", "mlp_shallow_wd0"]:
        sub = diag_df[(diag_df["model"] == mname) & (diag_df["is_default_target"])][
            [
                "feature",
                "pdp_step_violation_rate",
                "ale_sample_weighted_violation_rate",
                "ale_total_drop",
                "global_ice_profile_violation_rate",
                "global_dice_point_violation_rate",
                "local_ice_profile_violation_rate",
                "local_dice_point_violation_rate",
            ]
        ]
        print(f"\n[{mname}]")
        print(sub.to_string(index=False))

    print("\n=== Top 8 Violating Features (ALE + Local ICE) on MLP wd=1e-3 ===")
    sub1 = diag_df[diag_df["model"] == "mlp_shallow_wd1e3"].copy()
    sub1["rank_score"] = sub1["ale_sample_weighted_violation_rate"] + sub1["local_ice_profile_violation_rate"]
    print(
        sub1.sort_values("rank_score", ascending=False)[
            [
                "feature",
                "direction",
                "pdp_step_violation_rate",
                "ale_sample_weighted_violation_rate",
                "ale_total_drop",
                "global_ice_profile_violation_rate",
                "local_ice_profile_violation_rate",
                "local_ice_max_total_drop",
            ]
        ]
        .head(8)
        .to_string(index=False)
    )
    print("\n=== Top 8 Violating Features (ALE + Local ICE) on MLP wd=0.0 ===")
    sub0 = diag_df[diag_df["model"] == "mlp_shallow_wd0"].copy()
    sub0["rank_score"] = sub0["ale_sample_weighted_violation_rate"] + sub0["local_ice_profile_violation_rate"]
    print(
        sub0.sort_values("rank_score", ascending=False)[
            [
                "feature",
                "direction",
                "pdp_step_violation_rate",
                "ale_sample_weighted_violation_rate",
                "ale_total_drop",
                "global_ice_profile_violation_rate",
                "local_ice_profile_violation_rate",
                "local_ice_max_total_drop",
            ]
        ]
        .head(8)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
