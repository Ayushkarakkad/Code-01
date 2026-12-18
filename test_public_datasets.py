import os
from typing import Any

import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, false_positive_rate, selection_rate
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEARCH_ROOTS = ("datasets_reference", "data", ".")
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
LEAKAGE_BALANCE_COLS = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
PAYSIM_ID_COLS = ["nameOrig", "nameDest", "isFlaggedFraud"]
DEFAULT_PAYSIM_NROWS = 50000


def _iter_candidate_files(search_roots: tuple[str, ...] = SEARCH_ROOTS) -> list[str]:
    """List existing files in local workspace folders without downloading anything."""
    found: list[str] = []
    seen: set[str] = set()
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        if root == ".":
            entries = sorted(os.listdir(root), key=str.lower)
            for entry in entries:
                full = os.path.join(root, entry)
                norm = os.path.abspath(full)
                if os.path.isfile(full) and norm not in seen:
                    seen.add(norm)
                    found.append(full)
            continue

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort(key=str.lower)
            for fname in sorted(filenames, key=str.lower):
                full = os.path.join(dirpath, fname)
                norm = os.path.abspath(full)
                if norm not in seen:
                    seen.add(norm)
                    found.append(full)
    return found


def find_local_adult_file(search_roots: tuple[str, ...] = SEARCH_ROOTS) -> str | None:
    """Detect an uploaded UCI Adult dataset file already present in the project folder."""
    files = _iter_candidate_files(search_roots)
    for target in ("adult.csv", "adult.data"):
        for path in files:
            if os.path.basename(path).lower() == target:
                return path
    for path in files:
        base = os.path.basename(path).lower()
        if "adult" in base and base.endswith((".csv", ".data", ".test")):
            return path
    return None


def find_local_paysim_file(search_roots: tuple[str, ...] = SEARCH_ROOTS) -> str | None:
    """Detect an uploaded PaySim CSV file already present in the project folder."""
    files = _iter_candidate_files(search_roots)
    csv_files = [p for p in files if p.lower().endswith(".csv")]
    for path in csv_files:
        if os.path.basename(path).lower() == "paysim_sample.csv":
            return path
    for path in csv_files:
        base = os.path.basename(path).lower()
        if "paysim" in base or base.startswith("ps_"):
            return path
    for path in csv_files:
        try:
            cols = {c.strip().lower() for c in pd.read_csv(path, nrows=0).columns}
            if "isfraud" in cols and "type" in cols:
                return path
        except Exception:
            continue
    return None


def _safe_false_positive_rate(y_true, y_pred) -> float:
    y_arr = np.asarray(y_true)
    if (y_arr == 0).sum() == 0:
        return 0.0
    return float(false_positive_rate(y_arr, np.asarray(y_pred)))


def build_rf_pipeline(class_weight=None) -> Pipeline:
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
                    n_estimators=100,
                    random_state=42,
                    class_weight=class_weight,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _has_adult_header(adult_path: str) -> bool:
    sample = pd.read_csv(adult_path, nrows=3, header=None, dtype=str, comment="|")
    if sample.empty:
        return True
    first_tokens = {str(v).strip().lower() for v in sample.iloc[0].tolist()}
    if len(first_tokens & {"age", "workclass", "education", "sex", "income", "class"}) >= 2:
        return True
    if sample.shape[1] == 15:
        try:
            int(str(sample.iloc[0, 0]).strip())
            return False
        except ValueError:
            pass
    return True


def load_local_adult(adult_path: str) -> tuple[pd.DataFrame, pd.Series, str]:
    """Load and clean local UCI Adult CSV/data file without downloading."""
    has_header = _has_adult_header(adult_path)
    if has_header:
        df = pd.read_csv(adult_path, dtype=str, keep_default_na=False, comment="|")
        df.columns = [str(c).strip() for c in df.columns]
    else:
        df = pd.read_csv(
            adult_path,
            header=None,
            names=ADULT_COLUMNS,
            dtype=str,
            keep_default_na=False,
            comment="|",
        )

    for col in df.columns:
        cleaned = df[col].astype(str).str.strip()
        df[col] = cleaned.mask(cleaned.isin(["?", ""]), other=np.nan)

    sex_col = next((c for c in df.columns if c.strip().lower() == "sex"), "sex")
    target_col = next(
        (c for c in df.columns if c.strip().lower() in {"income", "class", "target", "salary"}),
        df.columns[-1],
    )

    for col in df.columns:
        if col in {sex_col, target_col}:
            continue
        if col.lower() in ADULT_NUMERIC_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[target_col, sex_col]).copy()
    raw_y = df[target_col].astype(str).str.strip().str.rstrip(".")
    numeric_y = pd.to_numeric(raw_y, errors="coerce")
    if numeric_y.notna().all() and set(numeric_y.unique()).issubset({0, 1}):
        y = numeric_y.astype(int)
    else:
        y = (raw_y.str.lower() == ">50k").astype(int)

    X = df.drop(columns=[target_col])
    return X, y, sex_col


def evaluate_uci_adult(adult_path: str | None = None) -> dict[str, Any] | None:
    resolved_path = adult_path or find_local_adult_file()
    print("=== 1. UCI Adult Fairness Check (Local Dataset) ===")
    if not resolved_path or not os.path.exists(resolved_path):
        print("Skipping UCI Adult evaluation: no local Adult dataset found in folder.")
        return None

    X, y, sex_col = load_local_adult(resolved_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    pipeline = build_rf_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    overall_acc = float(accuracy_score(y_test, y_pred))
    overall_prec = float(precision_score(y_test, y_pred, zero_division=0))
    overall_rec = float(recall_score(y_test, y_pred, zero_division=0))
    overall_fpr = _safe_false_positive_rate(y_test, y_pred)

    print(f"Source: {resolved_path}")
    print(f"Train rows: {len(X_train):,} | Test rows: {len(X_test):,}")
    print(
        f"Overall -> Accuracy: {overall_acc:.4f} | Precision: {overall_prec:.4f} | "
        f"Recall: {overall_rec:.4f} | FPR: {overall_fpr:.4f}"
    )

    mf = MetricFrame(
        metrics={
            "false_positive_rate": _safe_false_positive_rate,
            "selection_rate": lambda yt, yp: float(selection_rate(yt, yp)),
            "precision_score": lambda yt, yp: float(precision_score(yt, yp, zero_division=0)),
            "recall_score": lambda yt, yp: float(recall_score(yt, yp, zero_division=0)),
        },
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=X_test[sex_col].astype(str),
    )

    print("\nMetricFrame breakdown by sex:")
    print(mf.by_group.round(4).to_string())
    fpr_gap = float(mf.difference(method="between_groups")["false_positive_rate"])
    print(f"False-positive rate gap across sex: {fpr_gap:.4f}\n")

    by_group = {
        str(grp): {k: round(float(v), 4) for k, v in row.items()}
        for grp, row in mf.by_group.iterrows()
    }
    return {
        "source_path": resolved_path,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "overall": {
            "accuracy": round(overall_acc, 4),
            "precision_score": round(overall_prec, 4),
            "recall_score": round(overall_rec, 4),
            "false_positive_rate": round(overall_fpr, 4),
        },
        "fpr_gap_by_sex": round(fpr_gap, 4),
        "by_sex": by_group,
    }


def evaluate_paysim(
    paysim_path: str | None = None,
    nrows: int | None = DEFAULT_PAYSIM_NROWS,
) -> dict[str, Any] | None:
    resolved_path = paysim_path or find_local_paysim_file()
    print("=== 2. PaySim Fraud Check (Local Dataset) ===")
    if not resolved_path or not os.path.exists(resolved_path):
        print("Skipping PaySim evaluation: no local PaySim CSV found in folder.")
        return None

    df = pd.read_csv(resolved_path, nrows=nrows)
    raw_rows = int(len(df))
    if "type" in df.columns:
        df["type"] = df["type"].astype(str).str.strip()
        df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()

    # Explicitly drop balance leakage columns and high-cardinality ID columns
    dropped_leakage = [c for c in LEAKAGE_BALANCE_COLS if c in df.columns]
    dropped_ids = [c for c in PAYSIM_ID_COLS if c in df.columns]
    df = df.drop(columns=LEAKAGE_BALANCE_COLS, errors="ignore")
    df = df.drop(columns=PAYSIM_ID_COLS, errors="ignore")

    if "isFraud" not in df.columns or df.empty:
        print("Skipping PaySim evaluation: missing 'isFraud' column or no TRANSFER/CASH_OUT rows.")
        return None

    y = df["isFraud"].astype(int)
    X = df.drop(columns=["isFraud"])
    fraud_count = int(y.sum())

    if fraud_count == 0 or y.nunique() < 2:
        print(f"Skipping PaySim evaluation: only one class present in {len(df):,} filtered rows.")
        return None

    stratify_y = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=stratify_y,
        random_state=42,
    )

    pipeline = build_rf_pipeline(class_weight="balanced")
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    fpr = _safe_false_positive_rate(y_test, y_pred)

    print(f"Source: {resolved_path} (nrows={nrows})")
    print(f"Filtered TRANSFER/CASH_OUT rows: {len(df):,} | Fraud rows: {fraud_count:,} | Features used: {list(X.columns)}")
    print(f"Dropped leakage columns: {dropped_leakage}")
    print(f"Precision: {prec:.4f} | Recall: {rec:.4f} | False-Positive Rate: {fpr:.4f}")

    return {
        "source_path": resolved_path,
        "nrows_loaded": raw_rows,
        "filtered_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "fraud_count": fraud_count,
        "test_fraud_count": int(y_test.sum()),
        "dropped_leakage_columns": dropped_leakage,
        "dropped_id_columns": dropped_ids,
        "features_used": list(X.columns),
        "precision_score": round(prec, 4),
        "recall_score": round(rec, 4),
        "false_positive_rate": round(fpr, 4),
    }


def main() -> None:
    evaluate_uci_adult()
    evaluate_paysim()


if __name__ == "__main__":
    main()
