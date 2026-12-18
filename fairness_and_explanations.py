import json
import os

import joblib
import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, false_positive_rate
from sklearn.metrics import precision_score, recall_score

from test_public_datasets import evaluate_paysim, evaluate_uci_adult, find_local_adult_file, find_local_paysim_file

MODEL_FEATURES = ["order_value", "account_age_days", "return_rate", "payment_type"]
FALSE_POSITIVE_COST = 15.0
MAX_THRESHOLD_CAP = 0.85
MAX_THRESHOLD_BOOST = 0.20
THRESHOLD_STEP = 0.005
MAX_RECALL_DROP = 0.04


def compute_cost(df: pd.DataFrame, y_pred: np.ndarray, fp_cost: float = FALSE_POSITIVE_COST) -> float:
    y_true = df["y_true"].to_numpy()
    order_values = df["order_value"].to_numpy()
    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_mask = (y_true == 0) & (y_pred == 1)
    return float(order_values[fn_mask].sum() + fp_mask.sum() * fp_cost)


def build_metric_frame(df: pd.DataFrame, y_pred: np.ndarray) -> MetricFrame:
    return MetricFrame(
        metrics={
            "false_positive_rate": false_positive_rate,
            "recall_score": lambda yt, yp: recall_score(yt, yp, zero_division=0),
        },
        y_true=df["y_true"],
        y_pred=y_pred,
        sensitive_features=df["customer_group"],
    )


def apply_group_threshold_mitigation(
    df: pd.DataFrame,
    base_threshold: float,
    before_mf: MetricFrame,
) -> tuple[dict[str, float], np.ndarray]:
    """Raise thresholds for over-flagged groups to reduce FPR disparity within recall budget."""
    overall_fpr_before = float(before_mf.overall["false_positive_rate"])
    overall_recall_before = float(before_mf.overall["recall_score"])
    y_true = df["y_true"].to_numpy()
    y_prob = df["y_prob"].to_numpy()
    groups = sorted(df["customer_group"].unique().tolist())

    group_thresholds = {grp: round(float(base_threshold), 4) for grp in groups}
    over_flagged_groups = [
        grp
        for grp in groups
        if float(before_mf.by_group.loc[grp, "false_positive_rate"]) > overall_fpr_before + 0.03
    ]

    if not over_flagged_groups:
        return group_thresholds, df["y_pred_cost"].to_numpy().copy()

    max_allowed_thr = min(MAX_THRESHOLD_CAP, base_threshold + MAX_THRESHOLD_BOOST)
    candidate_thrs = np.round(
        np.arange(base_threshold, max_allowed_thr + 1e-9, THRESHOLD_STEP), 4
    )

    # Precompute valid single-group candidate outcomes (thr, fpr, recall_lost, fp_count)
    group_options: dict[str, list[tuple[float, float, int, int]]] = {}
    for grp in over_flagged_groups:
        grp_mask = (df["customer_group"] == grp).to_numpy()
        yt_g = y_true[grp_mask]
        yp_g = y_prob[grp_mask]
        base_tp = int(((yt_g == 1) & (yp_g >= base_threshold)).sum())

        seen_fpr_tp = set()
        opts = []
        for thr in candidate_thrs:
            pred_g = (yp_g >= thr).astype(int)
            fpr_g = float(false_positive_rate(yt_g, pred_g))
            tp_g = int(((yt_g == 1) & (pred_g == 1)).sum())
            fp_g = int(((yt_g == 0) & (pred_g == 1)).sum())
            recall_lost = base_tp - tp_g
            # Stop raising once group FPR drops well below the baseline overall average
            if fpr_g < overall_fpr_before - 0.05:
                break
            key = (round(fpr_g, 6), recall_lost)
            if key not in seen_fpr_tp:
                seen_fpr_tp.add(key)
                opts.append((float(thr), fpr_g, recall_lost, fp_g))
            else:
                # Keep the highest threshold that preserves the same FPR/TP if needed, or first
                pass
        group_options[grp] = opts

    # Search over combinations within the global recall-drop budget
    total_frauds = max(int((y_true == 1).sum()), 1)
    max_lost_frauds = int(np.floor(MAX_RECALL_DROP * total_frauds + 1e-9))

    non_adjusted_excess_fp = sum(
        max(0.0, float(before_mf.by_group.loc[g, "false_positive_rate"]) - overall_fpr_before)
        * int(((df["customer_group"] == g) & (df["y_true"] == 0)).sum())
        for g in groups
        if g not in over_flagged_groups
    )
    non_adjusted_fprs = [
        float(before_mf.by_group.loc[g, "false_positive_rate"])
        for g in groups
        if g not in over_flagged_groups
    ]
    group_neg_counts = {
        g: int(((df["customer_group"] == g) & (df["y_true"] == 0)).sum())
        for g in over_flagged_groups
    }

    best_score = None
    best_combo = {g: round(float(base_threshold), 4) for g in over_flagged_groups}

    def _search(idx: int, curr_lost: int, chosen: dict[str, tuple[float, float, int, int]]) -> None:
        nonlocal best_score, best_combo
        if idx == len(over_flagged_groups):
            all_fprs = non_adjusted_fprs + [v[1] for v in chosen.values()]
            excess_fp = non_adjusted_excess_fp + sum(
                max(0.0, v[1] - overall_fpr_before) * group_neg_counts[g]
                for g, v in chosen.items()
            )
            fp_gap = max(all_fprs) - min(all_fprs)
            total_fp = sum(v[3] for v in chosen.values())
            score = (round(excess_fp, 4), total_fp, round(fp_gap, 6), curr_lost)
            if best_score is None or score < best_score:
                best_score = score
                best_combo = {g: v[0] for g, v in chosen.items()}
            return

        grp = over_flagged_groups[idx]
        for opt in group_options[grp]:
            thr, fpr_g, lost_g, fp_g = opt
            if curr_lost + lost_g <= max_lost_frauds:
                chosen[grp] = opt
                _search(idx + 1, curr_lost + lost_g, chosen)
                del chosen[grp]

    _search(0, 0, {})
    group_thresholds.update(best_combo)

    y_pred_fair = (y_prob >= df["customer_group"].map(group_thresholds).to_numpy()).astype(int)
    return group_thresholds, y_pred_fair


def compute_feature_contributions(pipeline, df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Compute per-order contributions for the 4 raw features using SHAP with a safe fallback."""
    X = df[MODEL_FEATURES]
    try:
        import shap

        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        X_transformed = preprocessor.transform(X)
        if hasattr(X_transformed, "toarray"):
            X_transformed = X_transformed.toarray()
        feature_names = list(preprocessor.get_feature_names_out())

        explainer = shap.TreeExplainer(classifier)
        shap_vals = explainer.shap_values(X_transformed)

        if isinstance(shap_vals, list):
            fraud_shap = np.asarray(shap_vals[1])
        else:
            shap_arr = np.asarray(shap_vals)
            if shap_arr.ndim == 3:
                fraud_shap = shap_arr[:, :, 1]
            else:
                fraud_shap = shap_arr

        contrib = pd.DataFrame(0.0, index=df.index, columns=MODEL_FEATURES)
        for idx, fname in enumerate(feature_names):
            if fname.startswith("num__"):
                raw_name = fname.split("num__", 1)[1]
                if raw_name in contrib.columns:
                    contrib[raw_name] += fraud_shap[:, idx]
            elif fname.startswith("cat__payment_type_"):
                contrib["payment_type"] += fraud_shap[:, idx]

        return contrib, "shap.TreeExplainer"
    except Exception:
        # Deterministic feature-deviation fallback relative to test-set medians/risky patterns
        contrib = pd.DataFrame(index=df.index, columns=MODEL_FEATURES, dtype=float)
        rr_med = float(df["return_rate"].median())
        ov_med = float(df["order_value"].median())
        age_med = float(df["account_age_days"].median())

        contrib["return_rate"] = (df["return_rate"] - rr_med) / max(float(df["return_rate"].std()), 1e-6)
        contrib["order_value"] = (df["order_value"] - ov_med) / max(float(df["order_value"].std()), 1e-6)
        # Shorter account age increases fraud risk
        contrib["account_age_days"] = (age_med - df["account_age_days"]) / max(
            float(df["account_age_days"].std()), 1e-6
        )
        pay_risk_map = {"cod": 1.0, "wallet": 0.25, "upi": -0.1, "card": -0.3}
        contrib["payment_type"] = df["payment_type"].map(pay_risk_map).fillna(0.0)
        return contrib, "deterministic_deviation_fallback"


def _describe_feature_reason(feature: str, row: pd.Series) -> str:
    if feature == "return_rate":
        rr = float(row["return_rate"])
        level = "high" if rr >= 0.35 else ("elevated" if rr >= 0.20 else "notable")
        return f"return rate is {level} ({rr:.0%})"
    if feature == "account_age_days":
        age = int(row["account_age_days"])
        if age <= 90:
            return f"account age is short ({age} days)"
        return f"account tenure is {age} days"
    if feature == "order_value":
        val = float(row["order_value"])
        level = "high" if val >= 250.0 else "notable"
        return f"order value is {level} (${val:.2f})"
    pay = str(row["payment_type"])
    if pay == "cod":
        return "payment method is Cash on Delivery (COD)"
    if pay == "upi":
        return "payment method is UPI"
    return f"payment method is {pay}"


def format_agent_reason(row: pd.Series, contrib_row: pd.Series) -> str:
    ordered_features = sorted(
        MODEL_FEATURES,
        key=lambda f: float(contrib_row[f]),
        reverse=True,
    )
    positive_features = [f for f in ordered_features if float(contrib_row[f]) > 0]
    seen = set()
    unique_top = []
    for f in positive_features + ordered_features:
        if f not in seen:
            seen.add(f)
            unique_top.append(f)
        if len(unique_top) == 2:
            break

    phrase_1 = _describe_feature_reason(unique_top[0], row)
    phrase_2 = _describe_feature_reason(unique_top[1], row)

    if int(row["y_pred_fair"]) == 1:
        return (
            f"Flagged for review because {phrase_1} and {phrase_2}. "
            "Please check recent return history before taking action."
        )
    if int(row["y_pred_cost"]) == 1:
        return (
            f"Cleared after fairness calibration (previously flagged because {phrase_1} and {phrase_2}). "
            "No manual review is required unless the customer reaches out."
        )
    return (
        f"Cleared automatically: order value (${float(row['order_value']):.2f}), "
        f"return rate ({float(row['return_rate']):.0%}), and account age "
        f"({int(row['account_age_days'])} days) are within normal risk limits."
    )


def summarize_by_group(df: pd.DataFrame, mf: MetricFrame, pred_col: str) -> dict:
    result = {}
    for grp, metrics_row in mf.by_group.iterrows():
        sub = df[df["customer_group"] == grp]
        result[str(grp)] = {
            "count": int(len(sub)),
            "fraud_count": int(sub["y_true"].sum()),
            "flagged_count": int(sub[pred_col].sum()),
            "false_positive_rate": round(float(metrics_row["false_positive_rate"]), 4),
            "recall_score": round(float(metrics_row["recall_score"]), 4),
        }
    return result


def main() -> None:
    predictions_path = os.path.join("outputs", "test_predictions.csv")
    model_path = os.path.join("outputs", "model.joblib")
    baseline_metrics_path = os.path.join("outputs", "metrics_baseline.json")

    df = pd.read_csv(predictions_path)
    pipeline = joblib.load(model_path)
    with open(baseline_metrics_path, "r", encoding="utf-8") as f:
        baseline_metrics = json.load(f)

    best_threshold = float(baseline_metrics["best_threshold"])
    y_true = df["y_true"].to_numpy()
    y_pred_cost = df["y_pred_cost"].to_numpy()

    before_mf = build_metric_frame(df, y_pred_cost)
    group_thresholds, y_pred_fair = apply_group_threshold_mitigation(df, best_threshold, before_mf)
    df["y_pred_fair"] = y_pred_fair
    after_mf = build_metric_frame(df, y_pred_fair)

    before_precision = float(precision_score(y_true, y_pred_cost, zero_division=0))
    before_recall = float(recall_score(y_true, y_pred_cost, zero_division=0))
    before_cost = compute_cost(df, y_pred_cost)

    after_precision = float(precision_score(y_true, y_pred_fair, zero_division=0))
    after_recall = float(recall_score(y_true, y_pred_fair, zero_division=0))
    after_cost = compute_cost(df, y_pred_fair)

    fp_gap_before = float(before_mf.difference(method="between_groups")["false_positive_rate"])
    fp_gap_after = float(after_mf.difference(method="between_groups")["false_positive_rate"])

    contrib_df, explanation_backend = compute_feature_contributions(pipeline, df)
    df["agent_reason"] = [
        format_agent_reason(df.iloc[i], contrib_df.iloc[i]) for i in range(len(df))
    ]
    df["review_status"] = np.where(df["y_pred_fair"] == 1, "Pending Review", "Cleared")
    df["appeal_submitted"] = False
    df["appeal_note"] = ""

    os.makedirs("outputs", exist_ok=True)

    fairness_summary = {
        "explanation_backend": explanation_backend,
        "group_thresholds": group_thresholds,
        "before_by_group": summarize_by_group(df, before_mf, "y_pred_cost"),
        "after_by_group": summarize_by_group(df, after_mf, "y_pred_fair"),
        "before_overall": {
            "false_positive_rate": round(float(before_mf.overall["false_positive_rate"]), 4),
            "recall_score": round(before_recall, 4),
            "precision_score": round(before_precision, 4),
            "total_cost": round(before_cost, 2),
            "flagged_count": int(df["y_pred_cost"].sum()),
        },
        "after_overall": {
            "false_positive_rate": round(float(after_mf.overall["false_positive_rate"]), 4),
            "recall_score": round(after_recall, 4),
            "precision_score": round(after_precision, 4),
            "total_cost": round(after_cost, 2),
            "flagged_count": int(df["y_pred_fair"].sum()),
        },
        "false_positive_gap_before": round(fp_gap_before, 4),
        "false_positive_gap_after": round(fp_gap_after, 4),
    }

    fairness_path = os.path.join("outputs", "fairness_summary.json")
    with open(fairness_path, "w", encoding="utf-8") as f:
        json.dump(fairness_summary, f, indent=2)

    flagged_path = os.path.join("outputs", "flagged_explanations.csv")
    df.to_csv(flagged_path, index=False)

    appeal_log_path = os.path.join("outputs", "appeal_log.json")
    with open(appeal_log_path, "w", encoding="utf-8") as f:
        json.dump([], f, indent=2)

    # Print Before vs. After comparison table
    print("=== Fairness Mitigation & Agent Explanations Summary ===")
    print(f"Explanation backend: {explanation_backend}\n")

    rows = []
    for grp in sorted(group_thresholds.keys()):
        b = fairness_summary["before_by_group"][grp]
        a = fairness_summary["after_by_group"][grp]
        rows.append(
            {
                "customer_group": grp,
                "thr_before": best_threshold,
                "thr_after": group_thresholds[grp],
                "fpr_before": b["false_positive_rate"],
                "fpr_after": a["false_positive_rate"],
                "recall_before": b["recall_score"],
                "recall_after": a["recall_score"],
                "flagged_before": b["flagged_count"],
                "flagged_after": a["flagged_count"],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nOverall Comparison (Before vs. After):")
    overall_table = pd.DataFrame(
        [
            {
                "Stage": "Before (cost-only)",
                "FPR": fairness_summary["before_overall"]["false_positive_rate"],
                "FPR Gap": fairness_summary["false_positive_gap_before"],
                "Precision": fairness_summary["before_overall"]["precision_score"],
                "Recall": fairness_summary["before_overall"]["recall_score"],
                "Flagged": fairness_summary["before_overall"]["flagged_count"],
                "Total Cost ($)": fairness_summary["before_overall"]["total_cost"],
            },
            {
                "Stage": "After (group-fair)",
                "FPR": fairness_summary["after_overall"]["false_positive_rate"],
                "FPR Gap": fairness_summary["false_positive_gap_after"],
                "Precision": fairness_summary["after_overall"]["precision_score"],
                "Recall": fairness_summary["after_overall"]["recall_score"],
                "Flagged": fairness_summary["after_overall"]["flagged_count"],
                "Total Cost ($)": fairness_summary["after_overall"]["total_cost"],
            },
        ]
    )
    print(overall_table.to_string(index=False))
    print(f"\nSaved fairness summary to {fairness_path}")
    print(f"Saved explanations to     {flagged_path}")
    print(f"Initialized appeal log at {appeal_log_path}")

    # Evaluate uploaded public datasets (PaySim & UCI Adult) if present in folder
    public_benchmarks = {}
    paysim_summary_path = os.path.join("outputs", "paysim_summary.json")
    if os.path.exists(paysim_summary_path):
        with open(paysim_summary_path, "r", encoding="utf-8") as f:
            public_benchmarks["paysim"] = json.load(f)
    elif find_local_paysim_file():
        paysim_res = evaluate_paysim()
        if paysim_res is not None:
            public_benchmarks["paysim"] = paysim_res

    if find_local_adult_file():
        adult_res = evaluate_uci_adult()
        if adult_res is not None:
            public_benchmarks["uci_adult"] = adult_res

    if public_benchmarks:
        public_path = os.path.join("outputs", "public_benchmarks.json")
        with open(public_path, "w", encoding="utf-8") as f:
            json.dump(public_benchmarks, f, indent=2)
        print(f"Saved public dataset benchmarks to {public_path}")


if __name__ == "__main__":
    main()
