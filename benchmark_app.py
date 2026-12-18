"""Local web dashboard to run and inspect benchmark evaluations on `datasets_reference/`."""

from __future__ import annotations

from datetime import datetime
import os
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from benchmark_engine import (
    DATASETS_DIR,
    evaluate_paysim,
    evaluate_uci_adult,
    scan_datasets_folder,
)

PALETTE = {
    "primary": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "rose": "#E11D48",
    "slate": "#64748B",
    "indigo": "#4F46E5",
}


def inject_custom_css() -> None:
    """Apply clean, theme-friendly dashboard styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .hero-banner {
            padding: 1.15rem 1.4rem;
            border-radius: 14px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.09), rgba(13, 148, 136, 0.07));
            margin-bottom: 1rem;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            margin: 0;
            opacity: 0.85;
            font-size: 0.96rem;
        }
        .status-card {
            padding: 0.85rem 1rem;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            background: rgba(128, 128, 128, 0.04);
            margin-bottom: 0.75rem;
        }
        .badge {
            display: inline-block;
            padding: 0.18rem 0.58rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.4rem;
        }
        .badge-ok {
            background: rgba(13, 148, 136, 0.16);
            color: #0F766E;
            border: 1px solid rgba(13, 148, 136, 0.35);
        }
        .badge-warn {
            background: rgba(217, 119, 6, 0.16);
            color: #B45309;
            border: 1px solid rgba(217, 119, 6, 0.35);
        }
        .badge-miss {
            background: rgba(225, 29, 72, 0.14);
            color: #BE123C;
            border: 1px solid rgba(225, 29, 72, 0.35);
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(128, 128, 128, 0.20);
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
            background: rgba(128, 128, 128, 0.03);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_status_badge(found: bool, label: str) -> str:
    cls = "badge-ok" if found else "badge-miss"
    return f'<span class="badge {cls}">{label}</span>'


def render_dataset_status_panel(scan: dict[str, Any]) -> None:
    """Display the `datasets_reference/` file discovery status indicator."""
    csv_files = scan.get("csv_files", [])
    adult_file = scan.get("adult_file")
    paysim_file = scan.get("paysim_file")
    folder_exists = scan.get("folder_exists", False)

    if not folder_exists:
        folder_badge = '<span class="badge badge-miss">datasets_reference/ missing</span>'
    elif not csv_files:
        folder_badge = '<span class="badge badge-warn">0 CSV files in datasets_reference/</span>'
    else:
        folder_badge = (
            f'<span class="badge badge-ok">{len(csv_files)} CSV file(s) in datasets_reference/</span>'
        )

    adult_badge = _format_status_badge(
        adult_file is not None,
        f"UCI Adult: {adult_file['filename']} ({adult_file['size_mb']} MB)"
        if adult_file
        else "UCI Adult: Not found",
    )
    paysim_badge = _format_status_badge(
        paysim_file is not None,
        f"PaySim: {paysim_file['filename']} ({paysim_file['size_mb']} MB)"
        if paysim_file
        else "PaySim: Not found",
    )

    st.markdown(
        f"""
        <div class="status-card">
            <div style="margin-bottom: 0.45rem; font-weight: 600; font-size: 0.92rem;">
                Dataset Discovery Status (<code>{scan['datasets_dir']}/</code>)
            </div>
            <div>{folder_badge}{adult_badge}{paysim_badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander(f"Detected Files in `{scan['datasets_dir']}/` ({len(csv_files)})", expanded=False):
        if not folder_exists:
            st.warning(
                f"Directory `{scan['abs_dir']}` does not exist yet. Create `{scan['datasets_dir']}/` "
                "and place `adult.csv` and your PaySim `.csv` file inside it."
            )
        elif not csv_files:
            st.info(
                f"No `.csv` files found inside `{scan['abs_dir']}`. Add `adult.csv` and a PaySim "
                "`.csv` file, then click **Rescan Folder** or **Run / Refresh Benchmark Evaluation**."
            )
        else:
            file_rows = [
                {
                    "Filename": item["filename"],
                    "Size (MB)": item["size_mb"],
                    "Detected Role": (
                        "UCI Adult"
                        if adult_file and item["path"] == adult_file["path"]
                        else (
                            "PaySim"
                            if paysim_file and item["path"] == paysim_file["path"]
                            else "Unassigned CSV"
                        )
                    ),
                    "Header Preview": ", ".join(item["columns"][:8])
                    + (" ..." if len(item["columns"]) > 8 else ""),
                }
                for item in csv_files
            ]
            st.dataframe(pd.DataFrame(file_rows), width="stretch", hide_index=True)


def render_confusion_matrix_chart(cm: list[list[int]], labels: list[str], title: str) -> go.Figure:
    """Build a crisp annotated confusion matrix heatmap with Plotly."""
    fig = px.imshow(
        cm,
        x=[f"Pred {lbl}" for lbl in labels],
        y=[f"Actual {lbl}" for lbl in labels],
        text_auto=True,
        color_continuous_scale="Blues",
        title=title,
    )
    fig.update_layout(
        height=330,
        margin=dict(l=20, r=20, t=48, b=20),
        coloraxis_showscale=False,
    )
    return fig


def render_feature_importance_chart(df_imp: pd.DataFrame, title: str) -> go.Figure:
    """Build a horizontal bar chart for top Random Forest feature importances."""
    ordered = df_imp.sort_values("importance", ascending=True)
    fig = px.bar(
        ordered,
        x="importance",
        y="feature",
        orientation="h",
        title=title,
        color_discrete_sequence=[PALETTE["indigo"]],
    )
    fig.update_layout(
        height=330,
        margin=dict(l=20, r=20, t=48, b=20),
        xaxis_title="Gini Importance",
        yaxis_title="",
    )
    return fig


def render_adult_tab(adult_result: dict[str, Any] | None, adult_selected: dict[str, Any] | None) -> None:
    """Render UCI Adult benchmark metrics, Fairlearn MetricFrame table, and Plotly charts."""
    if adult_selected is None:
        st.warning(
            "No UCI Adult CSV (`adult.csv`) detected in `datasets_reference/`. "
            "Place `adult.csv` inside `datasets_reference/` and click **Run / Refresh Benchmark Evaluation**."
        )
        return

    if adult_result is None:
        st.info(
            f"Ready to evaluate `{adult_selected['filename']}`. "
            "Click **Run / Refresh Benchmark Evaluation** above to run the pipeline."
        )
        return

    if adult_result.get("status") == "error":
        st.error(f"UCI Adult evaluation failed: {adult_result.get('error_message')}")
        return

    info = adult_result["dataset_info"]
    m = adult_result["overall_metrics"]
    fpr_gap = adult_result["fpr_gap"]
    fpr_ratio = adult_result.get("fpr_ratio")
    by_group_df: pd.DataFrame = adult_result["by_group_df"].copy()

    st.caption(
        f"Source: `{info['file_name']}` | Rows loaded: **{info['rows_loaded']:,}** | "
        f"Cleaned rows: **{info['rows_after_clean']:,}** | "
        f"`?` missing values cleaned: **{info['question_marks_replaced']:,}** | "
        f"Train / Test: **{info['train_rows']:,} / {info['test_rows']:,}** | "
        f"Runtime: **{adult_result['elapsed_seconds']:.2f}s**"
    )
    if info.get("header_inferred"):
        st.info(
            "Headerless UCI format detected; assigned the 15 standard UCI Adult column names automatically."
        )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Accuracy", f"{m['accuracy']:.2%}")
    c2.metric("Precision", f"{m['precision']:.2%}")
    c3.metric("Recall", f"{m['recall']:.2%}")
    c4.metric("F1 Score", f"{m['f1']:.2%}")
    c5.metric("Overall FPR", f"{m['false_positive_rate']:.2%}")
    c6.metric(
        "FPR Gap (sex)",
        f"{fpr_gap:.2%}",
        delta=f"Ratio: {fpr_ratio:.2f}x" if fpr_ratio is not None else None,
        delta_color="off",
    )

    st.markdown("### Fairlearn `MetricFrame` Breakdown by `sex`")

    display_df = by_group_df.rename(
        columns={
            "sex": "Sex",
            "false_positive_rate": "False-Positive Rate",
            "selection_rate": "Selection Rate",
            "precision": "Precision",
            "recall": "Recall",
            "count": "Test Samples",
        }
    )
    st.dataframe(
        display_df.style.format(
            {
                "False-Positive Rate": "{:.4f}",
                "Selection Rate": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "Test Samples": "{:,}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        melted = by_group_df.melt(
            id_vars=["sex"],
            value_vars=["false_positive_rate", "selection_rate", "precision", "recall"],
            var_name="Metric",
            value_name="Score",
        )
        metric_labels = {
            "false_positive_rate": "False-Positive Rate",
            "selection_rate": "Selection Rate",
            "precision": "Precision",
            "recall": "Recall",
        }
        melted["Metric"] = melted["Metric"].map(metric_labels)
        fig_grouped = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="sex",
            barmode="group",
            text_auto=".3f",
            title="MetricFrame Fairness & Performance by Sex",
            color_discrete_sequence=[PALETTE["primary"], PALETTE["teal"], PALETTE["amber"]],
        )
        fig_grouped.update_layout(
            height=370,
            margin=dict(l=20, r=20, t=48, b=20),
            yaxis=dict(range=[0, min(1.08, max(0.3, float(melted["Score"].max()) * 1.18))]),
            legend_title="Sex",
        )
        st.plotly_chart(fig_grouped, width="stretch")

    with chart_col2:
        fig_fpr = px.bar(
            by_group_df,
            x="sex",
            y="false_positive_rate",
            color="sex",
            text_auto=".2%",
            title=f"False-Positive Rate by Sex (Gap = {fpr_gap:.2%})",
            color_discrete_sequence=[PALETTE["rose"], PALETTE["primary"], PALETTE["amber"]],
        )
        fig_fpr.add_hline(
            y=m["false_positive_rate"],
            line_dash="dash",
            line_color=PALETTE["slate"],
            annotation_text=f"Overall FPR ({m['false_positive_rate']:.2%})",
            annotation_position="top right",
        )
        fig_fpr.update_layout(
            height=370,
            margin=dict(l=20, r=20, t=48, b=20),
            xaxis_title="Sex",
            yaxis_title="False-Positive Rate",
            showlegend=False,
            yaxis=dict(
                range=[
                    0,
                    max(0.1, float(by_group_df["false_positive_rate"].max()) * 1.25),
                ]
            ),
        )
        st.plotly_chart(fig_fpr, width="stretch")

    diag_col1, diag_col2 = st.columns(2)
    with diag_col1:
        st.plotly_chart(
            render_confusion_matrix_chart(
                adult_result["confusion_matrix"],
                labels=["<=50K", ">50K"],
                title="UCI Adult Confusion Matrix (Test Split)",
            ),
            width="stretch",
        )
    with diag_col2:
        imp_df = adult_result.get("feature_importances_df", pd.DataFrame())
        if not imp_df.empty:
            st.plotly_chart(
                render_feature_importance_chart(
                    imp_df, title="Top 12 RandomForest Features (UCI Adult)"
                ),
                width="stretch",
            )


def render_paysim_tab(paysim_result: dict[str, Any] | None, paysim_selected: dict[str, Any] | None) -> None:
    """Render PaySim fraud detection metrics, leakage audit, and charts."""
    if paysim_selected is None:
        st.warning(
            "No PaySim `.csv` file detected in `datasets_reference/`. "
            "Place your PaySim CSV inside `datasets_reference/` and click **Run / Refresh Benchmark Evaluation**."
        )
        return

    if paysim_result is None:
        st.info(
            f"Ready to evaluate `{paysim_selected['filename']}`. "
            "Click **Run / Refresh Benchmark Evaluation** above to run the pipeline."
        )
        return

    if paysim_result.get("status") == "error":
        st.error(f"PaySim evaluation failed: {paysim_result.get('error_message')}")
        return

    info = paysim_result.get("dataset_info", {})
    if paysim_result.get("status") == "warning":
        st.warning(paysim_result.get("warning_message", "PaySim evaluation could not complete."))
        if info:
            st.json(info)
        type_df = paysim_result.get("type_counts_df", pd.DataFrame())
        if isinstance(type_df, pd.DataFrame) and not type_df.empty:
            fig_types = px.bar(
                type_df,
                x="type",
                y="count",
                text_auto=True,
                title="Transaction Types in Loaded Sample",
                color_discrete_sequence=[PALETTE["slate"]],
            )
            st.plotly_chart(fig_types, width="stretch")
        return

    for warn_msg in paysim_result.get("warnings", []):
        st.warning(warn_msg)

    m = paysim_result["overall_metrics"]
    row_limit_label = (
        f"{info['nrows_requested']:,}" if info.get("nrows_requested") else "All rows"
    )
    st.caption(
        f"Source: `{info['file_name']}` | Sample limit (`nrows`): **{row_limit_label}** | "
        f"Raw rows loaded: **{info['raw_rows_loaded']:,}** | "
        f"`TRANSFER` + `CASH_OUT` rows: **{info['filtered_rows']:,}** | "
        f"Fraud cases (train / test): **{info['train_fraud_count']:,} / {info['test_fraud_count']:,}** | "
        f"Runtime: **{paysim_result['elapsed_seconds']:.2f}s**"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Precision", f"{m['precision']:.2%}")
    c2.metric("Recall", f"{m['recall']:.2%}")
    c3.metric("False-Positive Rate", f"{m['false_positive_rate']:.4%}")
    c4.metric("F1 Score", f"{m['f1']:.2%}")
    c5.metric(
        "Sample Fraud Count",
        f"{info['fraud_count']:,}",
        delta=f"{info['fraud_rate']:.3%} of filtered",
        delta_color="off",
    )

    audit_col1, audit_col2 = st.columns([1.25, 1])
    with audit_col1:
        st.markdown("### Preprocessing & Leakage Guard Audit")
        audit_rows = [
            {"Step": "Filter Transaction Types", "Detail": "Kept `TRANSFER` and `CASH_OUT` only"},
            {
                "Step": "Dropped Leakage Balance Columns",
                "Detail": ", ".join(info["dropped_leakage_cols"]) or "None present",
            },
            {
                "Step": "Dropped High-Cardinality / Flag Columns",
                "Detail": ", ".join(info["dropped_id_cols"]) or "None present",
            },
            {
                "Step": "Model Features Used",
                "Detail": ", ".join(info["features_used"]) or "None",
            },
            {
                "Step": "Classifier",
                "Detail": "RandomForestClassifier (class_weight='balanced') + ColumnTransformer",
            },
        ]
        st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

    with audit_col2:
        metrics_df = pd.DataFrame(
            {
                "Metric": ["Precision", "Recall", "F1 Score", "False-Positive Rate"],
                "Score": [
                    m["precision"],
                    m["recall"],
                    m["f1"],
                    m["false_positive_rate"],
                ],
            }
        )
        fig_metrics = px.bar(
            metrics_df,
            x="Metric",
            y="Score",
            color="Metric",
            text_auto=".4f",
            title="PaySim Fraud Classification Metrics",
            color_discrete_sequence=[
                PALETTE["primary"],
                PALETTE["teal"],
                PALETTE["indigo"],
                PALETTE["rose"],
            ],
        )
        fig_metrics.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=48, b=20),
            showlegend=False,
            yaxis=dict(range=[0, 1.08]),
        )
        st.plotly_chart(fig_metrics, width="stretch")

    lower_col1, lower_col2 = st.columns(2)
    with lower_col1:
        st.plotly_chart(
            render_confusion_matrix_chart(
                paysim_result["confusion_matrix"],
                labels=["Legit (0)", "Fraud (1)"],
                title="PaySim Confusion Matrix (Test Split)",
            ),
            width="stretch",
        )
    with lower_col2:
        type_df = paysim_result.get("type_counts_df", pd.DataFrame())
        if isinstance(type_df, pd.DataFrame) and not type_df.empty:
            type_df = type_df.copy()
            type_df["Included"] = type_df["type"].isin(["TRANSFER", "CASH_OUT"]).map(
                {True: "Kept (TRANSFER/CASH_OUT)", False: "Filtered Out"}
            )
            fig_types = px.bar(
                type_df,
                x="type",
                y="count",
                color="Included",
                text_auto=True,
                title="Loaded Sample Transaction Types (Before Filter)",
                color_discrete_map={
                    "Kept (TRANSFER/CASH_OUT)": PALETTE["teal"],
                    "Filtered Out": PALETTE["slate"],
                },
            )
            fig_types.update_layout(height=330, margin=dict(l=20, r=20, t=48, b=20))
            st.plotly_chart(fig_types, width="stretch")

    imp_df = paysim_result.get("feature_importances_df", pd.DataFrame())
    if isinstance(imp_df, pd.DataFrame) and not imp_df.empty:
        st.plotly_chart(
            render_feature_importance_chart(imp_df, title="Top RandomForest Features (PaySim)"),
            width="stretch",
        )


def render_overview_tab(
    adult_result: dict[str, Any] | None,
    paysim_result: dict[str, Any] | None,
) -> None:
    """Render side-by-side summary metrics for both benchmarks."""
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. UCI Adult Benchmark")
        if adult_result and adult_result.get("status") == "ok":
            m = adult_result["overall_metrics"]
            info = adult_result["dataset_info"]
            st.success(f"Evaluated `{info['file_name']}` in {adult_result['elapsed_seconds']:.2f}s")
            summary = pd.DataFrame(
                [
                    {"Metric": "Accuracy", "Value": f"{m['accuracy']:.4f}"},
                    {"Metric": "Precision", "Value": f"{m['precision']:.4f}"},
                    {"Metric": "Recall", "Value": f"{m['recall']:.4f}"},
                    {"Metric": "F1 Score", "Value": f"{m['f1']:.4f}"},
                    {"Metric": "Overall FPR", "Value": f"{m['false_positive_rate']:.4f}"},
                    {"Metric": "FPR Gap across `sex`", "Value": f"{adult_result['fpr_gap']:.4f}"},
                ]
            )
            st.dataframe(summary, width="stretch", hide_index=True)
        elif adult_result and adult_result.get("status") == "error":
            st.error(adult_result.get("error_message"))
        else:
            st.info("No UCI Adult evaluation results yet.")

    with col2:
        st.subheader("2. PaySim Fraud Benchmark")
        if paysim_result and paysim_result.get("status") == "ok":
            m = paysim_result["overall_metrics"]
            info = paysim_result["dataset_info"]
            st.success(f"Evaluated `{info['file_name']}` in {paysim_result['elapsed_seconds']:.2f}s")
            summary = pd.DataFrame(
                [
                    {"Metric": "Precision", "Value": f"{m['precision']:.4f}"},
                    {"Metric": "Recall", "Value": f"{m['recall']:.4f}"},
                    {"Metric": "False-Positive Rate", "Value": f"{m['false_positive_rate']:.4f}"},
                    {"Metric": "F1 Score", "Value": f"{m['f1']:.4f}"},
                    {"Metric": "Filtered Rows (TRANSFER/CASH_OUT)", "Value": f"{info['filtered_rows']:,}"},
                    {"Metric": "Fraud Rows in Sample", "Value": f"{info['fraud_count']:,}"},
                ]
            )
            st.dataframe(summary, width="stretch", hide_index=True)
        elif paysim_result and paysim_result.get("status") in {"warning", "error"}:
            msg = paysim_result.get("warning_message") or paysim_result.get("error_message")
            st.warning(msg)
        else:
            st.info("No PaySim evaluation results yet.")


def main() -> None:
    st.set_page_config(
        page_title="Benchmark Evaluation Studio",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">📊 Dataset Benchmark Evaluation Dashboard</div>
            <p class="hero-subtitle">
                On-demand model performance &amp; fairness benchmarking for CSV datasets stored in
                <code>datasets_reference/</code> (UCI Adult &amp; PaySim Fraud).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    scan = scan_datasets_folder(DATASETS_DIR)
    csv_files = scan["csv_files"]
    csv_by_name = {item["filename"]: item for item in csv_files}
    all_filenames = list(csv_by_name.keys())

    with st.sidebar:
        st.header("Benchmark Controls")

        if all_filenames:
            default_adult = scan["adult_file"]["filename"] if scan["adult_file"] else "(None)"
            adult_choices = ["(None)"] + all_filenames
            selected_adult_name = st.selectbox(
                "UCI Adult CSV",
                options=adult_choices,
                index=adult_choices.index(default_adult) if default_adult in adult_choices else 0,
            )

            default_paysim = scan["paysim_file"]["filename"] if scan["paysim_file"] else "(None)"
            paysim_choices = ["(None)"] + all_filenames
            selected_paysim_name = st.selectbox(
                "PaySim CSV",
                options=paysim_choices,
                index=paysim_choices.index(default_paysim) if default_paysim in paysim_choices else 0,
            )
        else:
            selected_adult_name = "(None)"
            selected_paysim_name = "(None)"
            st.info(f"Add `.csv` files to `{DATASETS_DIR}/` to enable dataset selection.")

        st.markdown("---")
        st.subheader("PaySim Sampling")
        load_all_paysim = st.checkbox("Load entire PaySim CSV (disable `nrows` limit)", value=False)
        paysim_nrows = st.number_input(
            "PaySim row limit (`nrows`)",
            min_value=1000,
            max_value=5000000,
            value=50000,
            step=10000,
            disabled=load_all_paysim,
            help="Limits rows read from large PaySim files so browser runs stay fast.",
        )

        st.markdown("---")
        st.subheader("Model & Split Settings")
        test_size = st.slider("Test split ratio", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
        n_estimators = st.slider("RandomForest trees (`n_estimators`)", min_value=25, max_value=300, value=100, step=25)
        random_state = int(st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1))

    adult_selected = csv_by_name.get(selected_adult_name)
    paysim_selected = csv_by_name.get(selected_paysim_name)

    render_dataset_status_panel(scan)

    btn_col1, btn_col2, btn_col3 = st.columns([2.2, 1.2, 2.6])
    with btn_col1:
        run_clicked = st.button(
            "Run / Refresh Benchmark Evaluation",
            type="primary",
            width="stretch",
        )
    with btn_col2:
        if st.button("Rescan Folder", width="stretch"):
            st.rerun()
    with btn_col3:
        last_run = st.session_state.get("last_run_time")
        if last_run:
            st.caption(f"Last benchmark run: **{last_run}**")
        else:
            st.caption("Click **Run / Refresh Benchmark Evaluation** to start.")

    if "benchmark_results" not in st.session_state:
        st.session_state["benchmark_results"] = {"adult": None, "paysim": None}

    # Auto-run once on initial load if at least one dataset is detected, or run on demand when clicked.
    should_auto_run = (
        not st.session_state.get("initial_run_attempted", False)
        and (adult_selected is not None or paysim_selected is not None)
    )

    if run_clicked or should_auto_run:
        st.session_state["initial_run_attempted"] = True
        results: dict[str, Any] = {"adult": None, "paysim": None}
        effective_nrows = None if load_all_paysim else int(paysim_nrows)

        with st.spinner("Running benchmark evaluations..."):
            if adult_selected is not None:
                results["adult"] = evaluate_uci_adult(
                    adult_selected["path"],
                    test_size=float(test_size),
                    n_estimators=int(n_estimators),
                    random_state=random_state,
                )
            if paysim_selected is not None:
                results["paysim"] = evaluate_paysim(
                    paysim_selected["path"],
                    nrows=effective_nrows,
                    test_size=float(test_size),
                    n_estimators=int(n_estimators),
                    random_state=random_state,
                )

        st.session_state["benchmark_results"] = results
        st.session_state["last_run_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.rerun()

    stored = st.session_state["benchmark_results"]

    tab_overview, tab_adult, tab_paysim = st.tabs(
        [
            "Overview",
            "UCI Adult (Fairness & Metrics)",
            "PaySim (Fraud Evaluation)",
        ]
    )

    with tab_overview:
        render_overview_tab(stored.get("adult"), stored.get("paysim"))
    with tab_adult:
        render_adult_tab(stored.get("adult"), adult_selected)
    with tab_paysim:
        render_paysim_tab(stored.get("paysim"), paysim_selected)


if __name__ == "__main__":
    main()
