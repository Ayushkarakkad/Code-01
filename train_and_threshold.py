import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from test_public_datasets import (
    DEFAULT_PAYSIM_NROWS,
    LEAKAGE_BALANCE_COLS,
    PAYSIM_ID_COLS,
    build_rf_pipeline,
    find_local_paysim_file,
)

NUMERIC_FEATURES = ["order_value", "account_age_days", "return_rate"]
CATEGORICAL_FEATURES = ["payment_type"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
FALSE_POSITIVE_COST = 15.0
DEFAULT_THRESHOLD = 0.50


def evaluate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    order_values: np.ndarray,
    threshold: float,
    fp_cost: float = FALSE_POSITIVE_COST,
) -> dict:
    """Compute predictions, precision, recall, and total fraud/review cost at a threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))

    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_mask = (y_true == 0) & (y_pred == 1)
    fn_cost = float(order_values[fn_mask].sum())
    fp_total_cost = float(fp_mask.sum() * fp_cost)
    total_cost = fn_cost + fp_total_cost

    return {
        "threshold": round(float(threshold), 2),
        "y_pred": y_pred,
        "precision": precision,
        "recall": recall,
        "fn_count": int(fn_mask.sum()),
        "fp_count": int(fp_mask.sum()),
        "fn_cost": fn_cost,
        "fp_cost": fp_total_cost,
        "total_cost": total_cost,
    }


def measure_single_order_latency_ms(pipeline: Pipeline, sample_row: pd.DataFrame, n_runs: int = 50) -> float:
    """Measure average inference latency in milliseconds for a single order."""
    # Warm-up call
    pipeline.predict_proba(sample_row)

    start = time.perf_counter()
    for _ in range(n_runs):
        pipeline.predict_proba(sample_row)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / n_runs


def main() -> None:
    data_path = os.path.join("data", "orders_returns.csv")
    df = pd.read_csv(data_path)

    X = df[MODEL_FEATURES]
    y = df["fraud"].to_numpy()

    df_train, df_test = train_test_split(
        df,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    X_train = df_train[MODEL_FEATURES]
    y_train = df_train["fraud"].to_numpy()
    X_test = df_test[MODEL_FEATURES]
    y_test = df_test["fraud"].to_numpy()
    test_order_values = df_test["order_value"].to_numpy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    single_order_latency_ms = measure_single_order_latency_ms(pipeline, X_test.iloc[[0]])

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep_results = [
        evaluate_threshold(y_test, y_prob, test_order_values, thr)
        for thr in thresholds
    ]

    best_result = min(sweep_results, key=lambda r: r["total_cost"])
    default_result = evaluate_threshold(y_test, y_prob, test_order_values, DEFAULT_THRESHOLD)
    savings_vs_default = default_result["total_cost"] - best_result["total_cost"]

    os.makedirs("outputs", exist_ok=True)

    model_path = os.path.join("outputs", "model.joblib")
    joblib.dump(pipeline, model_path)

    test_predictions = df_test.copy()
    test_predictions["y_true"] = y_test
    test_predictions["y_prob"] = np.round(y_prob, 6)
    test_predictions["y_pred_default"] = default_result["y_pred"]
    test_predictions["y_pred_cost"] = best_result["y_pred"]

    predictions_path = os.path.join("outputs", "test_predictions.csv")
    test_predictions.to_csv(predictions_path, index=False)

    metrics_baseline = {
        "test_size": int(len(df_test)),
        "default_threshold": DEFAULT_THRESHOLD,
        "best_threshold": best_result["threshold"],
        "default_precision": round(default_result["precision"], 4),
        "default_recall": round(default_result["recall"], 4),
        "default_total_cost": round(default_result["total_cost"], 2),
        "cost_precision": round(best_result["precision"], 4),
        "cost_recall": round(best_result["recall"], 4),
        "cost_total_cost": round(best_result["total_cost"], 2),
        "savings_vs_default": round(savings_vs_default, 2),
        "single_order_latency_ms": round(single_order_latency_ms, 3),
    }

    metrics_path = os.path.join("outputs", "metrics_baseline.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_baseline, f, indent=2)

    print("=== RandomForest Baseline & Cost-Based Threshold Summary ===")
    print(f"Train size: {len(df_train):,} | Test size: {len(df_test):,}")
    print(f"Single-order inference latency: {metrics_baseline['single_order_latency_ms']:.3f} ms\n")

    comparison = pd.DataFrame(
        [
            {
                "Strategy": "Default (0.50)",
                "Threshold": metrics_baseline["default_threshold"],
                "Precision": metrics_baseline["default_precision"],
                "Recall": metrics_baseline["default_recall"],
                "FN": default_result["fn_count"],
                "FP": default_result["fp_count"],
                "Total Cost ($)": metrics_baseline["default_total_cost"],
            },
            {
                "Strategy": "Cost-Optimal",
                "Threshold": metrics_baseline["best_threshold"],
                "Precision": metrics_baseline["cost_precision"],
                "Recall": metrics_baseline["cost_recall"],
                "FN": best_result["fn_count"],
                "FP": best_result["fp_count"],
                "Total Cost ($)": metrics_baseline["cost_total_cost"],
            },
        ]
    )
    print(comparison.to_string(index=False))
    print(f"\nSavings vs. default threshold: ${metrics_baseline['savings_vs_default']:,.2f}")
    print(f"Saved model to       {model_path}")
    print(f"Saved predictions to {predictions_path}")
    print(f"Saved metrics to     {metrics_path}")

    paysim_path = find_local_paysim_file()
    if paysim_path:
        paysim_summary = run_paysim_threshold_benchmark(paysim_path)
        if paysim_summary is not None:
            paysim_out_path = os.path.join("outputs", "paysim_summary.json")
            with open(paysim_out_path, "w", encoding="utf-8") as f:
                json.dump(paysim_summary, f, indent=2)
            print(f"Saved PaySim audit to {paysim_out_path}")


def run_paysim_threshold_benchmark(
    paysim_path: str,
    nrows: int = DEFAULT_PAYSIM_NROWS,
) -> dict | None:
    """Evaluate PaySim (TRANSFER/CASH_OUT, balance leakage dropped) through cost thresholding."""
    from fairlearn.metrics import false_positive_rate

    df = pd.read_csv(paysim_path, nrows=nrows)
    if "type" in df.columns:
        df["type"] = df["type"].astype(str).str.strip()
        df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()

    dropped_leakage = [c for c in LEAKAGE_BALANCE_COLS if c in df.columns]
    dropped_ids = [c for c in PAYSIM_ID_COLS if c in df.columns]
    df = df.drop(columns=LEAKAGE_BALANCE_COLS, errors="ignore")
    df = df.drop(columns=PAYSIM_ID_COLS, errors="ignore")

    if "isFraud" not in df.columns or df.empty:
        return None

    y = df["isFraud"].astype(int)
    if y.nunique() < 2 or int(y.sum()) == 0:
        return None

    X = df.drop(columns=["isFraud"])
    stratify_y = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=stratify_y,
        random_state=42,
    )

    pipeline = build_rf_pipeline(class_weight="balanced")
    pipeline.fit(X_train, y_train)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred_default = (y_prob >= DEFAULT_THRESHOLD).astype(int)

    amounts = (
        pd.to_numeric(X_test["amount"], errors="coerce").fillna(0.0).to_numpy()
        if "amount" in X_test.columns
        else np.zeros(len(X_test), dtype=float)
    )
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep = [evaluate_threshold(y_test.to_numpy(), y_prob, amounts, thr) for thr in thresholds]
    best_res = min(sweep, key=lambda r: r["total_cost"])
    def_res = evaluate_threshold(y_test.to_numpy(), y_prob, amounts, DEFAULT_THRESHOLD)

    def_fpr = float(false_positive_rate(y_test, y_pred_default)) if (y_test == 0).sum() > 0 else 0.0
    cost_fpr = float(false_positive_rate(y_test, best_res["y_pred"])) if (y_test == 0).sum() > 0 else 0.0

    print("\n=== PaySim Fraud Benchmark (Local Dataset) ===")
    print(f"Source: {paysim_path} (nrows={nrows:,}) | TRANSFER/CASH_OUT rows: {len(df):,}")
    print(f"Dropped leakage columns: {dropped_leakage}")
    print(
        f"Default (0.50) -> Precision: {def_res['precision']:.4f} | "
        f"Recall: {def_res['recall']:.4f} | FPR: {def_fpr:.4f} | Cost: ${def_res['total_cost']:,.2f}"
    )
    print(
        f"Cost-Opt ({best_res['threshold']:.2f}) -> Precision: {best_res['precision']:.4f} | "
        f"Recall: {best_res['recall']:.4f} | FPR: {cost_fpr:.4f} | Cost: ${best_res['total_cost']:,.2f}"
    )

    return {
        "source_path": paysim_path,
        "nrows_loaded": int(nrows),
        "filtered_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "fraud_count": int(y.sum()),
        "test_fraud_count": int(y_test.sum()),
        "dropped_leakage_columns": dropped_leakage,
        "dropped_id_columns": dropped_ids,
        "features_used": list(X.columns),
        "default_threshold": DEFAULT_THRESHOLD,
        "default_precision": round(float(def_res["precision"]), 4),
        "default_recall": round(float(def_res["recall"]), 4),
        "default_fpr": round(def_fpr, 4),
        "default_total_cost": round(float(def_res["total_cost"]), 2),
        "best_threshold": float(best_res["threshold"]),
        "cost_precision": round(float(best_res["precision"]), 4),
        "cost_recall": round(float(best_res["recall"]), 4),
        "cost_fpr": round(cost_fpr, 4),
        "cost_total_cost": round(float(best_res["total_cost"]), 2),
        "savings_vs_default": round(float(def_res["total_cost"] - best_res["total_cost"]), 2),
    }


if __name__ == "__main__":
    main()
