import json
import os
from pathlib import Path
from typing import Any
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import torch

DATA_URLS = [
    "https://raw.githubusercontent.com/chriskhanhtran/fico-default-risk/master/data/heloc_dataset_v1.csv",
    "https://raw.githubusercontent.com/benoitparis/explainable-challenge/master/heloc_dataset_v1.csv",
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

# Monotonicity direction with respect to Good (y=1):
# +1 higher value implies lower risk, -1 higher value implies higher risk, 0 ambiguous/non-monotone.
FEATURE_MONOTONICITY: dict[str, dict[str, Any]] = {
    "ExternalRiskEstimate": {
        "direction": 1,
        "rationale": "Consolidated bureau risk score; higher indicates lower default risk",
    },
    "MSinceOldestTradeOpen": {
        "direction": 1,
        "rationale": "Longer credit history generally indicates lower risk",
    },
    "MSinceMostRecentTradeOpen": {
        "direction": 1,
        "rationale": "More time since opening a new trade implies less recent credit seeking",
    },
    "AverageMInFile": {
        "direction": 1,
        "rationale": "Older average account age indicates a more established credit file",
    },
    "NumSatisfactoryTrades": {
        "direction": 1,
        "rationale": "More accounts in good standing indicate lower risk",
    },
    "NumTrades60Ever2DerogPubRec": {
        "direction": -1,
        "rationale": "More trades 60+ days past due indicate higher risk",
    },
    "NumTrades90Ever2DerogPubRec": {
        "direction": -1,
        "rationale": "More trades 90+ days past due indicate higher risk",
    },
    "PercentTradesNeverDelq": {
        "direction": 1,
        "rationale": "Higher share of never-delinquent trades indicates lower risk",
    },
    "MSinceMostRecentDelq": {
        "direction": 1,
        "rationale": "More time since the last delinquency indicates lower risk (-7 mapped to max)",
    },
    "MaxDelq2PublicRecLast12M": {
        "direction": 1,
        "rationale": "Higher ordinal code means milder or no recent delinquency (0=derogatory, 7=never)",
    },
    "MaxDelqEver": {
        "direction": 1,
        "rationale": "Higher ordinal code means milder or no historical delinquency (2=derogatory, 8=never)",
    },
    "NumTotalTrades": {
        "direction": 0,
        "rationale": "Ambiguous: reflects both credit history depth and total debt exposure",
    },
    "NumTradesOpeninLast12M": {
        "direction": -1,
        "rationale": "More newly opened trades signal recent credit demand and higher risk",
    },
    "PercentInstallTrades": {
        "direction": 0,
        "rationale": "Credit mix ratio; not strictly monotonic with risk",
    },
    "MSinceMostRecentInqexcl7days": {
        "direction": 1,
        "rationale": "More time since the last inquiry indicates less recent credit seeking (-8 mapped to max)",
    },
    "NumInqLast6M": {
        "direction": -1,
        "rationale": "More recent credit inquiries indicate higher risk",
    },
    "NumInqLast6Mexcl7days": {
        "direction": -1,
        "rationale": "More recent credit inquiries (excluding last 7 days) indicate higher risk",
    },
    "NetFractionRevolvingBurden": {
        "direction": -1,
        "rationale": "Higher revolving balance-to-limit ratio indicates higher utilization risk",
    },
    "NetFractionInstallBurden": {
        "direction": -1,
        "rationale": "Higher installment balance relative to original loan indicates higher debt burden",
    },
    "NumRevolvingTradesWBalance": {
        "direction": -1,
        "rationale": "More revolving trades carrying active balances indicate higher risk",
    },
    "NumInstallTradesWBalance": {
        "direction": 0,
        "rationale": "Ambiguous mix of active installment accounts",
    },
    "NumBank2NatlTradesWHighUtilization": {
        "direction": -1,
        "rationale": "More bankcard/national accounts with high utilization indicate higher risk",
    },
    "PercentTradesWBalance": {
        "direction": -1,
        "rationale": "Higher percentage of trades carrying active balances indicates higher risk",
    },
}

FEATURE_METADATA: dict[str, dict[str, Any]] = {
    "ExternalRiskEstimate": {
        "index": 0,
        "group": "risk_score",
        "description": "Consolidated credit bureau risk score (higher indicates lower risk)",
        "unit": "score_points",
        "mutability": "consolidated_macro_score",
        "raw_range": [33, 94],
        "special_codes": [-9],
        "delta_raw_unit": 1.0,
    },
    "MSinceOldestTradeOpen": {
        "index": 1,
        "group": "credit_age_and_trades",
        "description": "Months since oldest trade account opened",
        "unit": "months",
        "mutability": "monotonic_aging",
        "raw_range": [2, 803],
        "special_codes": [-8],
        "delta_raw_unit": 12.0,
    },
    "MSinceMostRecentTradeOpen": {
        "index": 2,
        "group": "credit_age_and_trades",
        "description": "Months since most recent trade account opened",
        "unit": "months",
        "mutability": "monotonic_aging",
        "raw_range": [0, 383],
        "special_codes": [],
        "delta_raw_unit": 3.0,
    },
    "AverageMInFile": {
        "index": 3,
        "group": "credit_age_and_trades",
        "description": "Average months in file across all trade accounts",
        "unit": "months",
        "mutability": "monotonic_aging",
        "raw_range": [4, 383],
        "special_codes": [],
        "delta_raw_unit": 6.0,
    },
    "NumSatisfactoryTrades": {
        "index": 4,
        "group": "credit_age_and_trades",
        "description": "Number of satisfactory trade accounts",
        "unit": "count",
        "mutability": "historical_slow",
        "raw_range": [0, 79],
        "special_codes": [],
        "delta_raw_unit": 1.0,
    },
    "NumTrades60Ever2DerogPubRec": {
        "index": 5,
        "group": "delinquency",
        "description": "Number of trades 60+ days past due or derogatory public record",
        "unit": "count",
        "mutability": "historical_immutable",
        "raw_range": [0, 19],
        "special_codes": [],
        "delta_raw_unit": 1.0,
    },
    "NumTrades90Ever2DerogPubRec": {
        "index": 6,
        "group": "delinquency",
        "description": "Number of trades 90+ days past due",
        "unit": "count",
        "mutability": "historical_immutable",
        "raw_range": [0, 19],
        "special_codes": [],
        "delta_raw_unit": 1.0,
    },
    "PercentTradesNeverDelq": {
        "index": 7,
        "group": "delinquency",
        "description": "Percentage of trades never delinquent",
        "unit": "percentage",
        "mutability": "historical_immutable",
        "raw_range": [0, 100],
        "special_codes": [],
        "delta_raw_unit": 2.0,
    },
    "MSinceMostRecentDelq": {
        "index": 8,
        "group": "delinquency",
        "description": "Months since most recent delinquency (-7 means never delinquent)",
        "unit": "months",
        "mutability": "monotonic_aging",
        "raw_range": [0, 83],
        "special_codes": [-7, -8],
        "delta_raw_unit": 3.0,
    },
    "MaxDelq2PublicRecLast12M": {
        "index": 9,
        "group": "delinquency",
        "description": "Maximum delinquency in last 12 months (0=derogatory .. 7=never delinquent; 9 mapped to 7)",
        "unit": "ordinal_code",
        "mutability": "historical_immutable",
        "raw_range": [0, 7],
        "special_codes": [9],
        "delta_raw_unit": 1.0,
    },
    "MaxDelqEver": {
        "index": 10,
        "group": "delinquency",
        "description": "Maximum delinquency ever recorded (2=derogatory .. 8=never delinquent)",
        "unit": "ordinal_code",
        "mutability": "historical_immutable",
        "raw_range": [2, 8],
        "special_codes": [],
        "delta_raw_unit": 1.0,
    },
    "NumTotalTrades": {
        "index": 11,
        "group": "credit_age_and_trades",
        "description": "Total number of credit trades",
        "unit": "count",
        "mutability": "historical_slow",
        "raw_range": [0, 104],
        "special_codes": [],
        "delta_raw_unit": 1.0,
    },
    "NumTradesOpeninLast12M": {
        "index": 12,
        "group": "inquiries",
        "description": "Number of trades opened in last 12 months",
        "unit": "count",
        "mutability": "historical_slow",
        "raw_range": [0, 19],
        "special_codes": [],
        "delta_raw_unit": 1.0,
    },
    "PercentInstallTrades": {
        "index": 13,
        "group": "utilization_and_balances",
        "description": "Percentage of installment trades",
        "unit": "percentage",
        "mutability": "short_term_mutable",
        "raw_range": [0, 100],
        "special_codes": [],
        "delta_raw_unit": 2.0,
    },
    "MSinceMostRecentInqexcl7days": {
        "index": 14,
        "group": "inquiries",
        "description": "Months since most recent inquiry excluding last 7 days (-8 no inquiries, -7 last 7 days)",
        "unit": "months",
        "mutability": "monotonic_aging",
        "raw_range": [0, 24],
        "special_codes": [-7, -8],
        "delta_raw_unit": 1.0,
    },
    "NumInqLast6M": {
        "index": 15,
        "group": "inquiries",
        "description": "Number of inquiries in last 6 months",
        "unit": "count",
        "mutability": "short_term_mutable",
        "raw_range": [0, 66],
        "special_codes": [],
        "delta_raw_unit": 1.0,
    },
    "NumInqLast6Mexcl7days": {
        "index": 16,
        "group": "inquiries",
        "description": "Number of inquiries in last 6 months excluding last 7 days",
        "unit": "count",
        "mutability": "short_term_mutable",
        "raw_range": [0, 66],
        "special_codes": [],
        "delta_raw_unit": 1.0,
    },
    "NetFractionRevolvingBurden": {
        "index": 17,
        "group": "utilization_and_balances",
        "description": "Revolving balance divided by revolving credit limit percentage",
        "unit": "percentage",
        "mutability": "short_term_mutable",
        "raw_range": [0, 232],
        "special_codes": [-8],
        "delta_raw_unit": 3.0,
    },
    "NetFractionInstallBurden": {
        "index": 18,
        "group": "utilization_and_balances",
        "description": "Installment balance divided by original loan amount percentage",
        "unit": "percentage",
        "mutability": "short_term_mutable",
        "raw_range": [0, 471],
        "special_codes": [-8],
        "delta_raw_unit": 5.0,
    },
    "NumRevolvingTradesWBalance": {
        "index": 19,
        "group": "utilization_and_balances",
        "description": "Number of revolving trades with active balance",
        "unit": "count",
        "mutability": "short_term_mutable",
        "raw_range": [0, 32],
        "special_codes": [-8],
        "delta_raw_unit": 1.0,
    },
    "NumInstallTradesWBalance": {
        "index": 20,
        "group": "utilization_and_balances",
        "description": "Number of installment trades with active balance",
        "unit": "count",
        "mutability": "short_term_mutable",
        "raw_range": [0, 23],
        "special_codes": [-8],
        "delta_raw_unit": 1.0,
    },
    "NumBank2NatlTradesWHighUtilization": {
        "index": 21,
        "group": "utilization_and_balances",
        "description": "Number of bankcard or national trades with high utilization",
        "unit": "count",
        "mutability": "short_term_mutable",
        "raw_range": [0, 18],
        "special_codes": [-8],
        "delta_raw_unit": 1.0,
    },
    "PercentTradesWBalance": {
        "index": 22,
        "group": "utilization_and_balances",
        "description": "Percentage of trades with active balance",
        "unit": "percentage",
        "mutability": "short_term_mutable",
        "raw_range": [0, 100],
        "special_codes": [-8],
        "delta_raw_unit": 2.0,
    },
}

# Selected from baseline monotonicity diagnostics: directional features with real
# on-manifold violations on MLP-Shallow (wd=1e-3); 3 of 4 are short-term mutable.
DEFAULT_TARGET_MONOTONIC = [
    "PercentTradesWBalance",
    "NumInqLast6Mexcl7days",
    "NetFractionInstallBurden",
    "MaxDelqEver",
]
CORE_MONOTONE_GUARDRAILS = [
    "ExternalRiskEstimate",
    "NetFractionRevolvingBurden",
    "PercentTradesNeverDelq",
    "NumInqLast6M",
]
UNCONSTRAINED_CORRELATED_PROBE = "NumBank2NatlTradesWHighUtilization"


def download_heloc_dataset(output_path: str | Path = DEFAULT_DATA_DIR / "heloc_dataset_v1.csv") -> Path:
    """Download FICO HELOC CSV from public mirrors if not present locally."""
    out = Path(output_path)
    if out.exists():
        print(f"Dataset already present at {out}")
        return out

    out.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in DATA_URLS:
        try:
            print(f"Downloading FICO HELOC dataset from {url}...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            out.write_bytes(data)
            print(f"Dataset saved to {out} ({len(data)} bytes)")
            return out
        except Exception as exc:
            last_err = exc
            print(f"Download failed from {url}: {exc}")

    raise RuntimeError(f"Could not download HELOC dataset: {last_err}")


def build_domain_metadata(feature_names: list[str]) -> dict[str, Any]:
    groups: dict[str, list[str]] = {}
    mutability_groups: dict[str, list[str]] = {}
    for name in feature_names:
        meta = FEATURE_METADATA[name]
        groups.setdefault(meta["group"], []).append(name)
        mutability_groups.setdefault(meta["mutability"], []).append(name)

    short_term_mutable = mutability_groups.get("short_term_mutable", [])
    mutable_indices = sorted(FEATURE_METADATA[n]["index"] for n in short_term_mutable)
    immutable_indices = sorted(i for i in range(len(feature_names)) if i not in set(mutable_indices))

    return {
        "dataset": "FICO HELOC v1",
        "num_features": len(feature_names),
        "target_mapping": {"Good": 1, "Bad": 0},
        "feature_names": feature_names,
        "feature_indices": {name: i for i, name in enumerate(feature_names)},
        "semantic_groups": groups,
        "mutability_groups": mutability_groups,
        "short_term_mutable_features": short_term_mutable,
        "mutable_indices": mutable_indices,
        "immutable_indices": immutable_indices,
        "features": {name: FEATURE_METADATA[name] for name in feature_names},
    }


def build_monotonicity_metadata(domain_meta: dict[str, Any]) -> dict[str, Any]:
    feature_names = domain_meta["feature_names"]
    directions = {name: int(FEATURE_MONOTONICITY[name]["direction"]) for name in feature_names}
    directions_list = [directions[name] for name in feature_names]
    short_term_mutable = domain_meta["short_term_mutable_features"]

    return {
        "convention": {
            "1": "increasing feature improves P(Good)",
            "-1": "decreasing feature improves P(Good)",
            "0": "unconstrained / ambiguous",
        },
        "feature_names": feature_names,
        "directions": directions,
        "directions_list": directions_list,
        "target_monotonic_features": DEFAULT_TARGET_MONOTONIC,
        "target_monotonic_indices": [domain_meta["feature_indices"][n] for n in DEFAULT_TARGET_MONOTONIC],
        "core_monotone_guardrail_features": CORE_MONOTONE_GUARDRAILS,
        "core_monotone_guardrail_indices": [domain_meta["feature_indices"][n] for n in CORE_MONOTONE_GUARDRAILS],
        "unconstrained_correlated_probe": UNCONSTRAINED_CORRELATED_PROBE,
        "unconstrained_correlated_probe_index": domain_meta["feature_indices"][UNCONSTRAINED_CORRELATED_PROBE],
        "short_term_mutable_features": short_term_mutable,
        "short_term_mutable_indices": domain_meta["mutable_indices"],
        "immutable_features": [n for n in feature_names if n not in set(short_term_mutable)],
        "immutable_indices": domain_meta["immutable_indices"],
        "details": {name: FEATURE_MONOTONICITY[name] for name in feature_names},
    }


def load_and_preprocess_heloc(
    csv_path: str | Path = DEFAULT_DATA_DIR / "heloc_dataset_v1.csv",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any], dict[str, Any]]:
    df = pd.read_csv(csv_path)
    feature_names = [c for c in df.columns if c != "RiskPerformance"]
    y = (df["RiskPerformance"] == "Good").astype(int).values

    # drop records containing bureau missing sentinel -9
    features_df = df[feature_names].copy()
    any_minus_9 = (features_df == -9).any(axis=1)
    n_removed = int(any_minus_9.sum())
    clean_features = features_df[~any_minus_9].copy()
    clean_y = y[~any_minus_9]
    print(f"Removed {n_removed} records with -9; remaining {len(clean_features)} (Good={int(clean_y.sum())}, Bad={int((clean_y == 0).sum())})")

    val_test_size = val_ratio + test_ratio
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        clean_features,
        clean_y,
        test_size=val_test_size,
        random_state=random_state,
        stratify=clean_y,
    )
    test_share_of_temp = test_ratio / val_test_size
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw,
        y_temp,
        test_size=test_share_of_temp,
        random_state=random_state,
        stratify=y_temp,
    )
    print(f"Split sizes: train={len(X_train_raw)}, val={len(X_val_raw)}, test={len(X_test_raw)}")

    imputation_policy = {
        "MSinceMostRecentDelq": "-7 mapped to train max (never delinquent upper bound); -8 mapped to train median",
        "MSinceMostRecentInqexcl7days": "-8 mapped to train max (no usable inquiries); -7 mapped to train median (inquiry in last 7 days)",
        "NetFractionInstallBurden": "-8 mapped to 0.0 when NumInstallTradesWBalance == -8, otherwise to train median",
        "NumInstallTradesWBalance": "-8 mapped to 0.0 (no active installment loan)",
        "revolving_and_other_features": "-8 mapped to train median of valid values (>= 0)",
        "MaxDelq2PublicRecLast12M": "special code 9 mapped to 7.0 (never delinquent)",
    }

    # compute imputation statistics on train only
    imputation_values: dict[str, dict[str, float]] = {}
    for col in feature_names:
        train_vals = X_train_raw[col].values
        if col == "MaxDelq2PublicRecLast12M":
            valid_vals = train_vals[(train_vals >= 0) & (train_vals <= 7)]
        else:
            valid_vals = train_vals[train_vals >= 0]
        med = float(np.median(valid_vals))
        col_max = float(np.max(valid_vals))

        if col == "MSinceMostRecentDelq":
            imputation_values[col] = {"-7": col_max, "-8": med, "default_median": med}
        elif col == "MSinceMostRecentInqexcl7days":
            imputation_values[col] = {"-7": med, "-8": col_max, "default_median": med}
        elif col == "NetFractionInstallBurden":
            imputation_values[col] = {
                "-7": med,
                "-8_no_install": 0.0,
                "-8_has_install": med,
                "default_median": med,
            }
        elif col == "NumInstallTradesWBalance":
            imputation_values[col] = {"-7": med, "-8": 0.0, "default_median": med}
        elif col == "MaxDelq2PublicRecLast12M":
            imputation_values[col] = {"-7": med, "-8": med, "9": 7.0, "default_median": med}
        else:
            imputation_values[col] = {"-7": med, "-8": med, "default_median": med}

    def _apply_imputation(df_split: pd.DataFrame) -> pd.DataFrame:
        out = df_split.copy()
        raw_num_inst = df_split["NumInstallTradesWBalance"].values
        for col in feature_names:
            rules = imputation_values[col]
            vals = out[col].values.astype(float, copy=True)
            if col == "NetFractionInstallBurden":
                mask_m8 = vals == -8
                vals[mask_m8 & (raw_num_inst == -8)] = rules["-8_no_install"]
                vals[mask_m8 & (raw_num_inst != -8)] = rules["-8_has_install"]
                vals[vals == -7] = rules["-7"]
                vals[vals < 0] = rules["default_median"]
            elif col == "MaxDelq2PublicRecLast12M":
                vals[vals == 9] = rules["9"]
                vals[vals == -7] = rules["-7"]
                vals[vals == -8] = rules["-8"]
                vals[vals < 0] = rules["default_median"]
            else:
                vals[vals == -7] = rules["-7"]
                vals[vals == -8] = rules["-8"]
                vals[vals < 0] = rules["default_median"]
            out[col] = vals
        return out

    X_train_imp = _apply_imputation(X_train_raw)
    X_val_imp = _apply_imputation(X_val_raw)
    X_test_imp = _apply_imputation(X_test_raw)

    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    X_train_scaled = np.clip(scaler.fit_transform(X_train_imp), 0.0, 1.0)
    X_val_scaled = np.clip(scaler.transform(X_val_imp), 0.0, 1.0)
    X_test_scaled = np.clip(scaler.transform(X_test_imp), 0.0, 1.0)

    scaler_params = {
        "feature_names": feature_names,
        "data_min_": scaler.data_min_.tolist(),
        "data_max_": scaler.data_max_.tolist(),
        "data_range_": scaler.data_range_.tolist(),
        "scale_": scaler.scale_.tolist(),
        "min_": scaler.min_.tolist(),
        "imputation_policy": imputation_policy,
        "imputation_values": imputation_values,
    }

    tensors = {
        "X_train": torch.tensor(X_train_scaled, dtype=torch.float32),
        "y_train": torch.tensor(y_train, dtype=torch.long),
        "X_val": torch.tensor(X_val_scaled, dtype=torch.float32),
        "y_val": torch.tensor(y_val, dtype=torch.long),
        "X_test": torch.tensor(X_test_scaled, dtype=torch.float32),
        "y_test": torch.tensor(y_test, dtype=torch.long),
        "X_train_raw": torch.tensor(X_train_imp.values, dtype=torch.float32),
        "X_val_raw": torch.tensor(X_val_imp.values, dtype=torch.float32),
        "X_test_raw": torch.tensor(X_test_imp.values, dtype=torch.float32),
    }

    domain_meta = build_domain_metadata(feature_names)
    mono_meta = build_monotonicity_metadata(domain_meta)
    return tensors, scaler_params, domain_meta, mono_meta


def build_stratified_benchmarks(
    X_test: torch.Tensor,
    X_test_raw: torch.Tensor,
    y_test: torch.Tensor,
    feature_names: list[str],
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build nested class-stratified benchmark_100 and benchmark_30 from test set."""
    rng = np.random.default_rng(seed)
    y_np = y_test.cpu().numpy()
    idx_bad = np.where(y_np == 0)[0]
    idx_good = np.where(y_np == 1)[0]

    sel_bad_100 = np.sort(rng.choice(idx_bad, size=50, replace=False))
    sel_good_100 = np.sort(rng.choice(idx_good, size=50, replace=False))
    idx_100 = np.concatenate([sel_bad_100, sel_good_100])

    # benchmark_30 is a strict stratified subset of benchmark_100
    pos_bad_30 = np.sort(rng.choice(np.arange(50), size=15, replace=False))
    pos_good_30 = np.sort(rng.choice(np.arange(50, 100), size=15, replace=False))
    parent_pos_30 = np.concatenate([pos_bad_30, pos_good_30])
    idx_30 = idx_100[parent_pos_30]

    bench_100 = {
        "X": X_test[idx_100].clone(),
        "X_raw": X_test_raw[idx_100].clone(),
        "y_true": y_test[idx_100].clone(),
        "test_indices": torch.tensor(idx_100, dtype=torch.long),
        "feature_names": list(feature_names),
        "metadata": {
            "seed": seed,
            "n_samples": 100,
            "n_bad": 50,
            "n_good": 50,
            "selection": "class_stratified_test",
        },
    }
    bench_30 = {
        "X": X_test[idx_30].clone(),
        "X_raw": X_test_raw[idx_30].clone(),
        "y_true": y_test[idx_30].clone(),
        "test_indices": torch.tensor(idx_30, dtype=torch.long),
        "parent_benchmark_100_indices": torch.tensor(parent_pos_30, dtype=torch.long),
        "feature_names": list(feature_names),
        "metadata": {
            "seed": seed,
            "n_samples": 30,
            "n_bad": 15,
            "n_good": 15,
            "selection": "class_stratified_subset_of_benchmark_100",
        },
    }
    return bench_100, bench_30


def build_rejected_50(
    p_good_test: np.ndarray | torch.Tensor,
    X_test: torch.Tensor,
    X_test_raw: torch.Tensor,
    y_test: torch.Tensor,
    feature_names: list[str],
    output_path: str | Path | None = DEFAULT_DATA_DIR / "rejected_50.pt",
    seed: int = 0,
    near_low: float = 0.35,
    mid_low: float = 0.15,
) -> dict[str, Any]:
    """Select 50 test profiles predicted Bad (p_good < 0.5) near/moderately far from threshold."""
    probs = p_good_test.detach().cpu().numpy() if isinstance(p_good_test, torch.Tensor) else np.asarray(p_good_test)
    probs = probs.reshape(-1)
    rng = np.random.default_rng(seed)

    near_pool = np.where((probs >= near_low) & (probs < 0.5))[0]
    mid_pool = np.where((probs >= mid_low) & (probs < near_low))[0]
    fallback_pool = np.where(probs < 0.5)[0]

    n_near = min(25, len(near_pool))
    chosen_near = rng.choice(near_pool, size=n_near, replace=False) if n_near > 0 else np.array([], dtype=int)

    remaining = 50 - n_near
    n_mid = min(remaining, len(mid_pool))
    chosen_mid = rng.choice(mid_pool, size=n_mid, replace=False) if n_mid > 0 else np.array([], dtype=int)

    chosen = np.concatenate([chosen_near, chosen_mid])
    if len(chosen) < 50:
        used = set(chosen.tolist())
        extra_pool = np.array([i for i in fallback_pool if i not in used], dtype=int)
        extra_needed = 50 - len(chosen)
        if len(extra_pool) < extra_needed:
            raise ValueError(f"Only {len(fallback_pool)} rejected profiles available, need 50")
        extra = rng.choice(extra_pool, size=extra_needed, replace=False)
        chosen = np.concatenate([chosen, extra])

    chosen = np.sort(chosen)
    rejected = {
        "X": X_test[chosen].clone(),
        "X_raw": X_test_raw[chosen].clone(),
        "y_true": y_test[chosen].clone(),
        "p_good_baseline": torch.tensor(probs[chosen], dtype=torch.float32),
        "test_indices": torch.tensor(chosen, dtype=torch.long),
        "feature_names": list(feature_names),
        "metadata": {
            "seed": seed,
            "n_samples": 50,
            "near_band": [near_low, 0.5],
            "moderate_band": [mid_low, near_low],
            "n_near_selected": int(n_near),
            "n_moderate_selected": int(n_mid),
            "p_good_min": float(probs[chosen].min()),
            "p_good_max": float(probs[chosen].max()),
            "p_good_mean": float(probs[chosen].mean()),
        },
    }
    if output_path is not None:
        torch.save(rejected, Path(output_path))
        print(f"Saved rejected_50.pt to {output_path} (p_good in [{probs[chosen].min():.3f}, {probs[chosen].max():.3f}])")
    return rejected


def unscale_to_original(x_normalized: np.ndarray, scaler_params: dict[str, Any]) -> np.ndarray:
    scale = np.asarray(scaler_params["scale_"], dtype=np.float64)
    min_bias = np.asarray(scaler_params["min_"], dtype=np.float64)
    return (np.asarray(x_normalized, dtype=np.float64) - min_bias) / scale


def load_splits(data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, torch.Tensor]:
    d = Path(data_dir)
    names = ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test", "X_train_raw", "X_val_raw", "X_test_raw"]
    return {name: torch.load(d / f"{name}.pt", map_location="cpu", weights_only=True) for name in names}


def load_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_domain_meta(data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    return load_json(Path(data_dir) / "heloc_domain_meta.json")


def load_monotonicity_meta(data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    return load_json(Path(data_dir) / "feature_monotonicity.json")


def load_scaler_params(data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    return load_json(Path(data_dir) / "scaler_params.json")


def run_pipeline(data_dir: str | Path = DEFAULT_DATA_DIR, seed: int = 0) -> None:
    d = Path(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    csv_path = download_heloc_dataset(d / "heloc_dataset_v1.csv")

    tensors, scaler_params, domain_meta, mono_meta = load_and_preprocess_heloc(csv_path, random_state=seed)
    for name, tensor in tensors.items():
        torch.save(tensor, d / f"{name}.pt")
        print(f"Saved {name}.pt {list(tensor.shape)}")

    for fname, payload in [
        ("scaler_params.json", scaler_params),
        ("heloc_domain_meta.json", domain_meta),
        ("feature_monotonicity.json", mono_meta),
    ]:
        with open(d / fname, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved {fname}")

    bench_100, bench_30 = build_stratified_benchmarks(
        tensors["X_test"],
        tensors["X_test_raw"],
        tensors["y_test"],
        domain_meta["feature_names"],
        seed=seed,
    )
    torch.save(bench_100, d / "benchmark_100.pt")
    torch.save(bench_30, d / "benchmark_30.pt")
    print("Saved benchmark_100.pt (50 Bad / 50 Good) and benchmark_30.pt (15 Bad / 15 Good, nested subset)")
    print("Note: rejected_50.pt will be generated by build_rejected_50() after training MLP-Shallow.")


if __name__ == "__main__":
    run_pipeline()
