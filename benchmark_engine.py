"""Benchmark evaluation engine for CSV datasets in `datasets_reference/`.

Supports:
1. Directory scanning and automatic detection of UCI Adult (`adult.csv`) and PaySim CSVs.
2. UCI Adult cleaning, RandomForestClassifier pipeline training, overall metrics,
   and `fairlearn.metrics.MetricFrame` fairness breakdown by `sex`.
3. PaySim loading with configurable `nrows`, filtering to TRANSFER/CASH_OUT,
   explicit dropping of balance leakage columns, and safe fraud classification metrics.
"""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, false_positive_rate, selection_rate
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATASETS_DIR = "datasets_reference"

ADULT_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

ADULT_NUMERIC_COLS = {
    "age",
    "fnlwgt",
    "education-num",
    "education.num",
    "capital-gain",
    "capital.gain",
    "capital-loss",
    "capital.loss",
    "hours-per-week",
    "hours.per.week",
}

PAYSIM_LEAKAGE_COLS = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

PAYSIM_ID_COLS = ["nameOrig", "nameDest", "isFlaggedFraud"]


def _safe_false_positive_rate(y_true, y_pred) -> float:
    """Compute FPR safely even if a slice has zero negative samples."""
    y_true_arr = np.asarray(y_true)
    if (y_true_arr == 0).sum() == 0:
        return 0.0
    return float(false_positive_rate(y_true_arr, np.asarray(y_pred)))


def _peek_csv_columns(csv_path: str) -> list[str]:
    """Read only the header row of a CSV/data file without loading the full file."""
    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            first_line = f.readline().strip()
        if first_line.startswith("|"):
            return ["(UCI headerless with comment line)"]
        preview = pd.read_csv(csv_path, nrows=0)
        cols = [str(c).strip() for c in preview.columns]
        # Detect headerless UCI Adult data (first column looks like integer age and 15 columns)
        if len(cols) == 15:
            try:
                int(cols[0])
                return ["(UCI headerless: 15 columns)"]
            except ValueError:
                pass
        return cols
    except Exception:
        return []


def scan_datasets_folder(datasets_dir: str = DATASETS_DIR) -> dict[str, Any]:
    """Recursively inspect `datasets_dir` for CSV and UCI Adult (.data/.test) files."""
    abs_dir = os.path.abspath(datasets_dir)
    if not os.path.isdir(datasets_dir):
        return {
            "folder_exists": False,
            "datasets_dir": datasets_dir,
            "abs_dir": abs_dir,
            "csv_files": [],
            "adult_file": None,
            "paysim_file": None,
        }

    supported_exts = {".csv", ".data", ".test"}
    csv_files: list[dict[str, Any]] = []
    for root, dirs, files in os.walk(datasets_dir):
        dirs.sort(key=str.lower)
        for entry in sorted(files, key=str.lower):
            lower_entry = entry.lower()
            _, ext = os.path.splitext(lower_entry)
            if ext not in supported_exts:
                continue
            full_path = os.path.join(root, entry)
            rel_path = os.path.relpath(full_path, datasets_dir).replace("\\", "/")
            size_bytes = os.path.getsize(full_path)
            cols = _peek_csv_columns(full_path)
            csv_files.append(
                {
                    "filename": rel_path,
                    "basename": entry,
                    "path": full_path,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 2),
                    "columns": cols,
                }
            )

    csv_files.sort(key=lambda item: item["filename"].lower())
    adult_file = _detect_adult_file(csv_files)
    paysim_file = _detect_paysim_file(csv_files, exclude_path=adult_file["path"] if adult_file else None)

    return {
        "folder_exists": True,
        "datasets_dir": datasets_dir,
        "abs_dir": abs_dir,
        "csv_files": csv_files,
        "adult_file": adult_file,
        "paysim_file": paysim_file,
    }


def _detect_adult_file(csv_files: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Select the most likely UCI Adult file from discovered dataset files."""
    for target_name in ("adult.csv", "adult.data"):
        for item in csv_files:
            if item.get("basename", item["filename"]).lower() == target_name:
                return item
    for item in csv_files:
        if "adult" in item.get("basename", item["filename"]).lower():
            return item
    for item in csv_files:
        lower_cols = {c.lower() for c in item["columns"]}
        if "sex" in lower_cols and bool(lower_cols & {"income", "class", "target", "salary"}):
            return item
    return None


def _detect_paysim_file(
    csv_files: list[dict[str, Any]],
    exclude_path: str | None = None,
) -> dict[str, Any] | None:
    """Select the most likely PaySim CSV from discovered dataset files."""
    candidates = [item for item in csv_files if item["path"] != exclude_path]
    for item in candidates:
        lower_name = item.get("basename", item["filename"]).lower()
        if "paysim" in lower_name or lower_name.startswith("ps_"):
            return item
    for item in candidates:
        lower_cols = {c.lower() for c in item["columns"]}
        if "isfraud" in lower_cols and "type" in lower_cols:
            return item
    return None


def build_rf_pipeline(
    class_weight: str | dict | None = None,
    n_estimators: int = 100,
    random_state: int = 42,
) -> Pipeline:
    """Create a preprocessing + RandomForestClassifier pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                make_column_selector(dtype_include=["number"]),
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                make_column_selector(dtype_include=["object", "category", "string", "bool"]),
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    random_state=random_state,
                    class_weight=class_weight,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _extract_feature_importances(pipeline: Pipeline, top_n: int = 15) -> pd.DataFrame:
    """Extract top feature importances from a fitted preprocessing + RF pipeline."""
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        clf = pipeline.named_steps["classifier"]
        feature_names = preprocessor.get_feature_names_out()
        importances = clf.feature_importances_
        df_imp = pd.DataFrame(
            {
                "feature": [str(f).split("__", 1)[-1] for f in feature_names],
                "importance": importances.astype(float),
            }
        )
        return df_imp.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=["feature", "importance"])


def _has_adult_header(csv_path: str) -> bool:
    """Detect whether an Adult CSV has a header row or uses headerless UCI format."""
    sample = pd.read_csv(csv_path, nrows=3, header=None, dtype=str, comment="|")
    if sample.empty:
        return True
    first_row_tokens = {str(v).strip().lower() for v in sample.iloc[0].tolist()}
    known_headers = {"age", "workclass", "fnlwgt", "education", "sex", "income", "race", "class"}
    if len(first_row_tokens & known_headers) >= 2:
        return True
    if sample.shape[1] == 15:
        try:
            int(str(sample.iloc[0, 0]).strip())
            return False
        except ValueError:
            pass
    return True


def _find_column_case_insensitive(columns: list[str], candidates: list[str]) -> str | None:
    """Find the first matching column name ignoring case, underscores, hyphens, and dots."""
    def norm(name: str) -> str:
        return name.strip().lower().replace("_", "").replace("-", "").replace(".", "")

    lookup = {norm(c): c for c in columns}
    for cand in candidates:
        key = norm(cand)
        if key in lookup:
            return lookup[key]
    return None


def load_and_clean_adult(csv_path: str) -> tuple[pd.DataFrame, pd.Series, str, dict[str, Any]]:
    """Load `adult.csv`/`adult.data`, strip whitespace, replace `?` missing values, and parse target & `sex`."""
    has_header = _has_adult_header(csv_path)
    if has_header:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, comment="|")
        df.columns = [str(c).strip() for c in df.columns]
    else:
        df = pd.read_csv(
            csv_path,
            header=None,
            names=ADULT_COLUMNS,
            dtype=str,
            keep_default_na=False,
            comment="|",
        )

    rows_loaded = len(df)
    question_mark_count = 0
    missing_tokens = {"?", "", "na", "n/a", "nan", "none", "null"}

    for col in df.columns:
        cleaned = df[col].astype(str).str.strip()
        question_mark_count += int((cleaned == "?").sum())
        is_missing = cleaned.str.lower().isin(missing_tokens)
        cleaned = cleaned.mask(is_missing, other=np.nan)
        df[col] = cleaned

    sex_col = _find_column_case_insensitive(list(df.columns), ["sex", "gender"])
    if sex_col is None:
        raise ValueError(
            f"Could not find a 'sex' column in '{os.path.basename(csv_path)}'. "
            f"Available columns: {list(df.columns)}"
        )

    target_col = _find_column_case_insensitive(
        list(df.columns), ["income", "class", "target", "salary", "label"]
    )
    if target_col is None:
        target_col = df.columns[-1]

    # Convert numeric columns cleanly after stripping whitespace and `?`
    for col in df.columns:
        if col in {sex_col, target_col}:
            continue
        if col.lower() in ADULT_NUMERIC_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            # Attempt numeric coercion only if all non-null values parse cleanly as numbers
            non_null = df[col].dropna()
            if not non_null.empty:
                coerced = pd.to_numeric(non_null, errors="coerce")
                if coerced.notna().all():
                    df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with missing target or missing sensitive feature `sex`
    df = df.dropna(subset=[target_col, sex_col]).copy()
    if df.empty:
        raise ValueError("No valid rows remain after removing missing target or 'sex' values.")

    raw_target = df[target_col].astype(str).str.strip().str.rstrip(".")
    numeric_target = pd.to_numeric(raw_target, errors="coerce")
    if numeric_target.notna().all() and set(numeric_target.unique()).issubset({0, 1}):
        y = numeric_target.astype(int)
    else:
        positive_labels = {">50k", "1", "true", "yes", "high"}
        y = raw_target.str.lower().isin(positive_labels).astype(int)

    if y.nunique() < 2:
        raise ValueError(
            f"Target column '{target_col}' must contain at least 2 classes after cleaning; "
            f"found values: {raw_target.unique().tolist()[:10]}"
        )

    X = df.drop(columns=[target_col])
    info = {
        "file_name": os.path.basename(csv_path),
        "header_inferred": not has_header,
        "rows_loaded": int(rows_loaded),
        "rows_after_clean": int(len(X)),
        "rows_dropped_missing_target_or_sex": int(rows_loaded - len(X)),
        "question_marks_replaced": int(question_mark_count),
        "total_missing_cells": int(X.isna().sum().sum()),
        "target_column": target_col,
        "sex_column": sex_col,
        "positive_rate": float(y.mean()),
        "sex_groups": sorted(X[sex_col].astype(str).unique().tolist()),
    }
    return X, y, sex_col, info


def evaluate_uci_adult(
    csv_path: str,
    test_size: float = 0.2,
    n_estimators: int = 100,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run UCI Adult training, evaluation, and Fairlearn MetricFrame audit by `sex`."""
    t0 = time.perf_counter()
    try:
        X, y, sex_col, info = load_and_clean_adult(csv_path)

        stratify_y = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=stratify_y,
            random_state=random_state,
        )

        pipeline = build_rf_pipeline(
            class_weight=None,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        overall_metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "false_positive_rate": _safe_false_positive_rate(y_test, y_pred),
        }

        sensitive_sex = X_test[sex_col].astype(str)
        mf = MetricFrame(
            metrics={
                "false_positive_rate": _safe_false_positive_rate,
                "selection_rate": lambda yt, yp: float(selection_rate(yt, yp)),
                "precision": lambda yt, yp: float(precision_score(yt, yp, zero_division=0)),
                "recall": lambda yt, yp: float(recall_score(yt, yp, zero_division=0)),
                "count": lambda yt, yp: int(len(yt)),
            },
            y_true=y_test,
            y_pred=y_pred,
            sensitive_features=sensitive_sex,
        )

        by_group_df = mf.by_group.copy()
        by_group_df.index.name = "sex"
        by_group_df = by_group_df.reset_index()

        fpr_gap = float(mf.difference(method="between_groups")["false_positive_rate"])
        raw_ratio = mf.ratio(method="between_groups")["false_positive_rate"]
        fpr_ratio = float(raw_ratio) if pd.notna(raw_ratio) else None

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        feature_imp_df = _extract_feature_importances(pipeline, top_n=12)

        info.update(
            {
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "test_positive_count": int(y_test.sum()),
                "feature_count": int(X.shape[1]),
                "features": list(X.columns),
            }
        )

        return {
            "status": "ok",
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "dataset_info": info,
            "overall_metrics": overall_metrics,
            "fpr_gap": fpr_gap,
            "fpr_ratio": fpr_ratio,
            "by_group_df": by_group_df,
            "confusion_matrix": cm.tolist(),
            "feature_importances_df": feature_imp_df,
        }
    except Exception as exc:
        return {
            "status": "error",
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "error_message": str(exc),
        }


def evaluate_paysim(
    csv_path: str,
    nrows: int | None = 50000,
    test_size: float = 0.2,
    n_estimators: int = 100,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run PaySim fraud benchmark with configurable row limit, type filtering, and leakage removal."""
    t0 = time.perf_counter()
    warnings_list: list[str] = []

    try:
        read_limit = nrows if (nrows is not None and nrows > 0) else None
        df = pd.read_csv(csv_path, nrows=read_limit)
        df.columns = [str(c).strip() for c in df.columns]
        raw_rows = int(len(df))

        if df.empty:
            return {
                "status": "warning",
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "warning_message": "The PaySim CSV file is empty.",
            }

        type_counts_df = pd.DataFrame(columns=["type", "count"])
        if "type" in df.columns:
            df["type"] = df["type"].astype(str).str.strip()
            type_counts_df = (
                df["type"]
                .value_counts()
                .rename_axis("type")
                .reset_index(name="count")
            )
            df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()
        else:
            warnings_list.append("Column 'type' not found; skipped TRANSFER/CASH_OUT filtering.")

        filtered_rows = int(len(df))

        # Explicitly drop balance leakage columns and high-cardinality ID/flag columns if present
        present_leakage_cols = [c for c in PAYSIM_LEAKAGE_COLS if c in df.columns]
        present_id_cols = [c for c in PAYSIM_ID_COLS if c in df.columns]
        df = df.drop(columns=present_leakage_cols, errors="ignore")
        df = df.drop(columns=present_id_cols, errors="ignore")

        if "isFraud" not in df.columns:
            return {
                "status": "error",
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "error_message": (
                    f"Missing required target column 'isFraud' in '{os.path.basename(csv_path)}'."
                ),
            }

        if df.empty:
            return {
                "status": "warning",
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "warning_message": (
                    "No rows matched type in ['TRANSFER', 'CASH_OUT'] within the loaded sample "
                    f"({raw_rows:,} rows). Try increasing the row limit."
                ),
                "dataset_info": {
                    "file_name": os.path.basename(csv_path),
                    "nrows_requested": read_limit,
                    "raw_rows_loaded": raw_rows,
                    "filtered_rows": 0,
                    "dropped_leakage_cols": present_leakage_cols,
                    "dropped_id_cols": present_id_cols,
                },
                "type_counts_df": type_counts_df,
            }

        y = pd.to_numeric(df["isFraud"], errors="coerce").fillna(0).astype(int)
        X = df.drop(columns=["isFraud"])

        fraud_count = int((y == 1).sum())
        non_fraud_count = int((y == 0).sum())

        base_info = {
            "file_name": os.path.basename(csv_path),
            "nrows_requested": read_limit,
            "raw_rows_loaded": raw_rows,
            "filtered_rows": filtered_rows,
            "fraud_count": fraud_count,
            "non_fraud_count": non_fraud_count,
            "fraud_rate": float(y.mean()),
            "dropped_leakage_cols": present_leakage_cols,
            "dropped_id_cols": present_id_cols,
            "features_used": list(X.columns),
        }

        if fraud_count == 0 or non_fraud_count == 0 or len(df) < 10:
            return {
                "status": "warning",
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "warning_message": (
                    f"Sample has insufficient class diversity to train/evaluate a fraud classifier "
                    f"(fraud={fraud_count}, non-fraud={non_fraud_count} across {filtered_rows:,} "
                    "TRANSFER/CASH_OUT rows). Increase the row limit (`nrows`) or load the full dataset."
                ),
                "dataset_info": base_info,
                "type_counts_df": type_counts_df,
            }

        can_stratify = y.nunique() > 1 and int(y.value_counts().min()) >= 2
        if not can_stratify:
            warnings_list.append(
                f"Only {fraud_count} fraud sample(s) found; falling back to non-stratified train/test split."
            )
        elif fraud_count < 15:
            warnings_list.append(
                f"Small fraud sample ({fraud_count} fraud rows in {filtered_rows:,} filtered rows); "
                "precision/recall estimates may have higher variance. Increase `nrows` for a larger sample."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=y if can_stratify else None,
            random_state=random_state,
        )

        if y_train.nunique() < 2:
            return {
                "status": "warning",
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "warning_message": (
                    "After splitting, the training set contains only one class "
                    f"(fraud={int(y_train.sum())} in train, {int(y_test.sum())} in test). "
                    "Increase `nrows` so both splits include fraud examples."
                ),
                "dataset_info": base_info,
                "type_counts_df": type_counts_df,
                "warnings": warnings_list,
            }

        if int(y_test.sum()) == 0:
            warnings_list.append(
                "No positive fraud cases landed in the test split; recall and precision will read 0.00."
            )

        pipeline = build_rf_pipeline(
            class_weight="balanced",
            n_estimators=n_estimators,
            random_state=random_state,
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        overall_metrics = {
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "false_positive_rate": _safe_false_positive_rate(y_test, y_pred),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "accuracy": float(accuracy_score(y_test, y_pred)),
        }

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        feature_imp_df = _extract_feature_importances(pipeline, top_n=12)

        base_info.update(
            {
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "train_fraud_count": int(y_train.sum()),
                "test_fraud_count": int(y_test.sum()),
                "predicted_fraud_count": int((y_pred == 1).sum()),
            }
        )

        return {
            "status": "ok",
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "dataset_info": base_info,
            "overall_metrics": overall_metrics,
            "confusion_matrix": cm.tolist(),
            "type_counts_df": type_counts_df,
            "feature_importances_df": feature_imp_df,
            "warnings": warnings_list,
        }
    except Exception as exc:
        return {
            "status": "error",
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "error_message": str(exc),
        }
