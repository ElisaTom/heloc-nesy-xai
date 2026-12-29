from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from src.models import predict_prob_good


def make_feature_grid(
    X_ref: np.ndarray | torch.Tensor,
    feature_idx: int,
    n_grid: int = 50,
    q_low: float = 0.02,
    q_high: float = 0.98,
) -> tuple[np.ndarray, bool]:
    """Build evenly spaced grid in [q_low, q_high] of X_ref[:, feature_idx]."""
    X_np = X_ref.detach().cpu().numpy() if isinstance(X_ref, torch.Tensor) else np.asarray(X_ref, dtype=np.float64)
    col = X_np[:, feature_idx]
    lo = float(np.quantile(col, q_low))
    hi = float(np.quantile(col, q_high))
    fallback = False
    # fall back to min/max when quantile range collapses on sparse discrete counts
    if hi - lo < 1e-8:
        lo = float(np.min(col))
        hi = float(np.max(col))
        fallback = True
    grid = np.linspace(lo, hi, n_grid, dtype=np.float64)
    return grid, fallback


def compute_pdp_ice(
    model_or_fn: Any,
    X_eval: np.ndarray | torch.Tensor,
    feature_idx: int,
    grid: np.ndarray,
    batch_size: int = 4096,
) -> dict[str, np.ndarray]:
    """Compute ICE, centered ICE (c-ICE) and PDP curves on a fixed grid."""
    X_np = X_eval.detach().cpu().numpy() if isinstance(X_eval, torch.Tensor) else np.asarray(X_eval, dtype=np.float64)
    n_samples = X_np.shape[0]
    n_grid = len(grid)

    pred_fn: Callable[[np.ndarray], np.ndarray]
    if callable(model_or_fn) and not isinstance(model_or_fn, nn.Module) and not hasattr(model_or_fn, "predict_proba"):
        pred_fn = model_or_fn
    else:
        pred_fn = lambda arr: predict_prob_good(model_or_fn, arr, batch_size=batch_size)

    # tile profiles across grid points
    X_rep = np.repeat(X_np, n_grid, axis=0)
    X_rep[:, feature_idx] = np.tile(grid, n_samples)

    probs = pred_fn(X_rep).reshape(n_samples, n_grid)
    c_ice = probs - probs[:, [0]]
    pdp = probs.mean(axis=0)
    pdp_centered = pdp - pdp.mean()

    return {
        "grid": grid.copy(),
        "ice": probs,
        "c_ice": c_ice,
        "pdp": pdp,
        "pdp_centered": pdp_centered,
    }


def compute_dice_torch(
    model: nn.Module,
    X_eval: np.ndarray | torch.Tensor,
    feature_idx: int,
    grid: np.ndarray,
    batch_size: int = 2048,
) -> np.ndarray:
    """Compute exact d-ICE partial derivative d P(Good) / d x_j via torch.autograd."""
    model.eval()
    device = next(model.parameters()).device
    X_np = X_eval.detach().cpu().numpy() if isinstance(X_eval, torch.Tensor) else np.asarray(X_eval, dtype=np.float32)
    n_samples = X_np.shape[0]
    n_grid = len(grid)

    X_rep = np.repeat(X_np.astype(np.float32), n_grid, axis=0)
    X_rep[:, feature_idx] = np.tile(grid.astype(np.float32), n_samples)

    grads = []
    for start in range(0, X_rep.shape[0], batch_size):
        xb = torch.from_numpy(X_rep[start : start + batch_size]).to(device)
        xb.requires_grad_(True)
        out = model(xb)
        p_good = torch.softmax(out, dim=-1)[:, 1] if out.ndim == 2 and out.shape[1] == 2 else out.reshape(-1)
        grad_x = torch.autograd.grad(p_good.sum(), xb, create_graph=False)[0]
        grads.append(grad_x[:, feature_idx].detach().cpu().numpy())

    return np.concatenate(grads, axis=0).reshape(n_samples, n_grid).astype(np.float64)


def compute_local_ice_and_dice(
    model_or_fn: Any,
    X_eval: np.ndarray | torch.Tensor,
    feature_idx: int,
    direction: int,
    radius: float = 0.15,
    n_local: int = 21,
    batch_size: int = 4096,
    tol: float = 1e-5,
) -> dict[str, float]:
    """Evaluate local ICE and d-ICE monotonicity within +/- radius around each profile's value."""
    X_np = X_eval.detach().cpu().numpy() if isinstance(X_eval, torch.Tensor) else np.asarray(X_eval, dtype=np.float64)
    n_samples = X_np.shape[0]
    x_orig = X_np[:, feature_idx]

    lo = np.clip(x_orig - radius, 0.0, 1.0)
    hi = np.clip(x_orig + radius, 0.0, 1.0)
    alpha = np.linspace(0.0, 1.0, n_local, dtype=np.float64)[None, :]
    local_grids = lo[:, None] + alpha * (hi - lo)[:, None]

    X_rep = np.repeat(X_np, n_local, axis=0)
    X_rep[:, feature_idx] = local_grids.reshape(-1)

    if callable(model_or_fn) and not isinstance(model_or_fn, nn.Module) and not hasattr(model_or_fn, "predict_proba"):
        probs = model_or_fn(X_rep).reshape(n_samples, n_local)
    else:
        probs = predict_prob_good(model_or_fn, X_rep, batch_size=batch_size).reshape(n_samples, n_local)

    diffs = np.diff(probs, axis=1)
    dir_diffs = direction * diffs
    viol_mask = dir_diffs < -tol
    drops = np.maximum(0.0, -dir_diffs)
    profile_total_drops = drops.sum(axis=1)

    res: dict[str, float] = {
        "local_ice_step_violation_rate": float(viol_mask.mean()),
        "local_ice_profile_violation_rate": float(viol_mask.any(axis=1).mean()),
        "local_ice_mean_total_drop": float(profile_total_drops.mean()),
        "local_ice_max_total_drop": float(profile_total_drops.max()),
        "local_ice_max_step_drop": float(drops.max()),
    }

    if isinstance(model_or_fn, nn.Module):
        model_or_fn.eval()
        device = next(model_or_fn.parameters()).device
        grads = []
        X_rep_f32 = X_rep.astype(np.float32)
        for start in range(0, X_rep_f32.shape[0], batch_size):
            xb = torch.from_numpy(X_rep_f32[start : start + batch_size]).to(device)
            xb.requires_grad_(True)
            out = model_or_fn(xb)
            p_good = torch.softmax(out, dim=-1)[:, 1] if out.ndim == 2 and out.shape[1] == 2 else out.reshape(-1)
            grad_x = torch.autograd.grad(p_good.sum(), xb, create_graph=False)[0]
            grads.append(grad_x[:, feature_idx].detach().cpu().numpy())
        d_local = np.concatenate(grads, axis=0).reshape(n_samples, n_local).astype(np.float64)
        dir_d = direction * d_local
        d_viol = dir_d < -tol
        neg_mag = np.maximum(0.0, -dir_d)
        res.update(
            {
                "local_dice_point_violation_rate": float(d_viol.mean()),
                "local_dice_profile_violation_rate": float(d_viol.any(axis=1).mean()),
                "local_dice_mean_neg_deriv": float(neg_mag.mean()),
                "local_dice_max_neg_deriv": float(neg_mag.max()),
            }
        )
    else:
        res.update(
            {
                "local_dice_point_violation_rate": float("nan"),
                "local_dice_profile_violation_rate": float("nan"),
                "local_dice_mean_neg_deriv": float("nan"),
                "local_dice_max_neg_deriv": float("nan"),
            }
        )

    return res


def compute_ale_1d(
    model_or_fn: Any,
    X_data: np.ndarray | torch.Tensor,
    feature_idx: int,
    n_bins: int = 20,
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Compute 1D Accumulated Local Effects (Apley & Zhu 2020) with deduplicated quantile bins."""
    X_np = X_data.detach().cpu().numpy() if isinstance(X_data, torch.Tensor) else np.asarray(X_data, dtype=np.float64)
    col = X_np[:, feature_idx]

    # deduplicate inverted-CDF quantile edges so borders are observed data values
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(col, quantiles, method="inverted_cdf"))
    if len(edges) < 2:
        return {
            "edges": edges,
            "midpoints": np.array([], dtype=np.float64),
            "counts": np.array([], dtype=int),
            "local_diffs": np.array([], dtype=np.float64),
            "ale_edges": np.zeros_like(edges, dtype=np.float64),
            "ale_midpoints": np.array([], dtype=np.float64),
            "n_effective_bins": 0,
        }

    pred_fn: Callable[[np.ndarray], np.ndarray]
    if callable(model_or_fn) and not isinstance(model_or_fn, nn.Module) and not hasattr(model_or_fn, "predict_proba"):
        pred_fn = model_or_fn
    else:
        pred_fn = lambda arr: predict_prob_good(model_or_fn, arr, batch_size=batch_size)

    # merge any empty intermediate intervals so bins stay contiguous and non-empty
    raw_n_intervals = len(edges) - 1
    raw_bin_ids = np.clip(np.searchsorted(edges[1:], col, side="left"), 0, raw_n_intervals - 1)
    merged_edges_list = [float(edges[0])]
    acc_count = 0
    for k in range(raw_n_intervals):
        acc_count += int((raw_bin_ids == k).sum())
        if acc_count > 0:
            merged_edges_list.append(float(edges[k + 1]))
            acc_count = 0
    if merged_edges_list[-1] < float(edges[-1]):
        merged_edges_list[-1] = float(edges[-1])
    merged_edges = np.asarray(merged_edges_list, dtype=np.float64)

    # bin 0 covers [merged_edges[0], merged_edges[1]], bin k >= 1 covers (merged_edges[k], merged_edges[k+1]]
    n_intervals = len(merged_edges) - 1
    bin_ids = np.clip(np.searchsorted(merged_edges[1:], col, side="left"), 0, n_intervals - 1)

    counts = []
    local_diffs = []
    for k in range(n_intervals):
        mask = bin_ids == k
        cnt = int(mask.sum())
        X_sub = X_np[mask]
        X_lo = X_sub.copy()
        X_hi = X_sub.copy()
        X_lo[:, feature_idx] = merged_edges[k]
        X_hi[:, feature_idx] = merged_edges[k + 1]

        diff_k = float(np.mean(pred_fn(X_hi) - pred_fn(X_lo)))
        counts.append(cnt)
        local_diffs.append(diff_k)

    active_left_arr = merged_edges[:-1]
    active_right_arr = merged_edges[1:]
    counts_arr = np.asarray(counts, dtype=np.int64)
    local_diffs_arr = np.asarray(local_diffs, dtype=np.float64)

    # center ALE by sample-weighted average of bin midpoints
    ale_uncentered = np.concatenate([[0.0], np.cumsum(local_diffs_arr)])
    bin_mid_ale = 0.5 * (ale_uncentered[:-1] + ale_uncentered[1:])
    center_offset = float(np.sum(counts_arr * bin_mid_ale) / np.sum(counts_arr))

    ale_edges = ale_uncentered - center_offset
    ale_midpoints = bin_mid_ale - center_offset
    midpoints = 0.5 * (active_left_arr + active_right_arr)
    active_edges = merged_edges

    return {
        "edges": active_edges,
        "left_edges": active_left_arr,
        "right_edges": active_right_arr,
        "midpoints": midpoints,
        "counts": counts_arr,
        "local_diffs": local_diffs_arr,
        "ale_edges": ale_edges,
        "ale_midpoints": ale_midpoints,
        "n_effective_bins": int(len(counts_arr)),
    }


def extract_ebm_shape_1d(
    ebm: Any,
    feature_idx: int,
    direction: int = 0,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Extract 1D log-odds shape function from an ExplainableBoostingClassifier."""
    global_exp = ebm.explain_global()
    data = global_exp.data(feature_idx)
    edges = np.asarray(data["names"], dtype=np.float64)
    scores = np.asarray(data["scores"], dtype=np.float64)
    midpoints = 0.5 * (edges[:-1] + edges[1:])

    if direction != 0 and len(scores) > 1:
        dir_diffs = direction * np.diff(scores)
        viol = dir_diffs < -tol
        step_viol_rate = float(viol.mean())
        total_drop = float(np.maximum(0.0, -dir_diffs).sum())
    else:
        step_viol_rate = 0.0
        total_drop = 0.0

    return {
        "edges": edges,
        "midpoints": midpoints,
        "scores": scores,
        "shape_step_violation_rate": step_viol_rate,
        "shape_total_drop": total_drop,
    }


def summarize_feature_monotonicity(
    model_or_fn: Any,
    X_ref: np.ndarray | torch.Tensor,
    X_eval: np.ndarray | torch.Tensor,
    feature_idx: int,
    feature_name: str,
    direction: int,
    n_grid: int = 50,
    n_ale_bins: int = 20,
    local_radius: float = 0.15,
    n_local: int = 21,
    tol: float = 1e-5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute PDP, ALE, global ICE/d-ICE and local ICE/d-ICE violation metrics."""
    if direction not in (-1, 1):
        raise ValueError(f"Expected direction in (-1, 1), got {direction} for {feature_name}")

    grid, fallback_minmax = make_feature_grid(X_ref, feature_idx, n_grid=n_grid)
    pdp_ice = compute_pdp_ice(model_or_fn, X_eval, feature_idx, grid)
    ale = compute_ale_1d(model_or_fn, X_eval, feature_idx, n_bins=n_ale_bins)
    local_metrics = compute_local_ice_and_dice(
        model_or_fn,
        X_eval,
        feature_idx,
        direction=direction,
        radius=local_radius,
        n_local=n_local,
        tol=tol,
    )

    # tol ignores floating-point jitter when flagging non-monotone steps
    pdp_dir_diffs = direction * np.diff(pdp_ice["pdp"])
    pdp_viol = pdp_dir_diffs < -tol
    pdp_drops = np.maximum(0.0, -pdp_dir_diffs)
    pdp_range = float(np.ptp(pdp_ice["pdp"]))

    ice_dir_diffs = direction * np.diff(pdp_ice["ice"], axis=1)
    ice_viol = ice_dir_diffs < -tol
    ice_drops = np.maximum(0.0, -ice_dir_diffs)
    ice_profile_drops = ice_drops.sum(axis=1)

    ale_local_diffs = ale["local_diffs"]
    ale_counts = ale["counts"]
    ale_dir_diffs = direction * ale_local_diffs
    ale_viol = ale_dir_diffs < -tol
    ale_drops = np.maximum(0.0, -ale_dir_diffs)
    ale_range = float(np.ptp(ale["ale_edges"])) if len(ale["ale_edges"]) > 1 else 0.0
    ale_sample_viol_rate = float(ale_counts[ale_viol].sum() / ale_counts.sum()) if ale_counts.sum() > 0 else 0.0

    # exact d-ICE via autograd only for PyTorch models
    if isinstance(model_or_fn, nn.Module):
        d_ice = compute_dice_torch(model_or_fn, X_eval, feature_idx, grid)
        dir_d = direction * d_ice
        d_viol = dir_d < -tol
        d_neg = np.maximum(0.0, -dir_d)
        dice_metrics = {
            "global_dice_point_violation_rate": float(d_viol.mean()),
            "global_dice_profile_violation_rate": float(d_viol.any(axis=1).mean()),
            "global_dice_mean_neg_deriv": float(d_neg.mean()),
            "global_dice_max_neg_deriv": float(d_neg.max()),
        }
    else:
        d_ice = None
        dice_metrics = {
            "global_dice_point_violation_rate": float("nan"),
            "global_dice_profile_violation_rate": float("nan"),
            "global_dice_mean_neg_deriv": float("nan"),
            "global_dice_max_neg_deriv": float("nan"),
        }

    summary = {
        "feature": feature_name,
        "feature_idx": int(feature_idx),
        "direction": int(direction),
        "grid_fallback_minmax": bool(fallback_minmax),
        "pdp_step_violation_rate": float(pdp_viol.mean()),
        "pdp_total_drop": float(pdp_drops.sum()),
        "pdp_max_step_drop": float(pdp_drops.max()),
        "pdp_range": pdp_range,
        "pdp_drop_to_range_ratio": float(pdp_drops.sum() / (pdp_range + 1e-12)),
        "ale_n_bins": int(ale["n_effective_bins"]),
        "ale_bin_violation_rate": float(ale_viol.mean()) if len(ale_viol) > 0 else 0.0,
        "ale_sample_weighted_violation_rate": ale_sample_viol_rate,
        "ale_total_drop": float(ale_drops.sum()),
        "ale_max_bin_drop": float(ale_drops.max()) if len(ale_drops) > 0 else 0.0,
        "ale_range": ale_range,
        "ale_drop_to_range_ratio": float(ale_drops.sum() / (ale_range + 1e-12)),
        "global_ice_step_violation_rate": float(ice_viol.mean()),
        "global_ice_profile_violation_rate": float(ice_viol.any(axis=1).mean()),
        "global_ice_mean_total_drop": float(ice_profile_drops.mean()),
        "global_ice_max_total_drop": float(ice_profile_drops.max()),
        "global_ice_max_step_drop": float(ice_drops.max()),
        **dice_metrics,
        **local_metrics,
    }

    curves = {
        "pdp_ice": pdp_ice,
        "ale": ale,
        "d_ice": d_ice,
    }
    return summary, curves

