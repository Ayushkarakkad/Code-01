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


if __name__ == "__main__":
    main()
