from datetime import datetime, timezone
import json
import os

import pandas as pd
import streamlit as st

FLAGGED_CSV_PATH = os.path.join("outputs", "flagged_explanations.csv")
FAIRNESS_JSON_PATH = os.path.join("outputs", "fairness_summary.json")
BASELINE_JSON_PATH = os.path.join("outputs", "metrics_baseline.json")
APPEAL_LOG_PATH = os.path.join("outputs", "appeal_log.json")

DISPLAY_COLUMNS = [
    "order_id",
    "customer_group",
    "order_value",
    "account_age_days",
    "return_rate",
    "payment_type",
    "y_prob",
    "y_pred_fair",
    "review_status",
]


def load_json_safe(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def load_orders_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    if "y_pred_fair" not in df.columns:
        df["y_pred_fair"] = df.get("y_pred_cost", 0)
    if "agent_reason" not in df.columns:
        df["agent_reason"] = "No automated explanation available; please review order details manually."
    if "review_status" not in df.columns:
        df["review_status"] = df["y_pred_fair"].apply(
            lambda x: "Pending Review" if int(x) == 1 else "Cleared"
        )
    if "appeal_submitted" not in df.columns:
        df["appeal_submitted"] = False
    else:
        df["appeal_submitted"] = df["appeal_submitted"].apply(
            lambda v: str(v).strip().lower() in {"true", "1", "yes"}
        )
    if "appeal_note" not in df.columns:
        df["appeal_note"] = ""
    else:
        df["appeal_note"] = df["appeal_note"].astype(str)
    return df


def save_review_update(
    df: pd.DataFrame,
    order_id: str,
    new_status: str,
    appeal_submitted: bool,
    appeal_note: str,
    action_label: str,
) -> None:
    mask = df["order_id"] == order_id
    if not mask.any():
        return

    df.loc[mask, "review_status"] = new_status
    df.loc[mask, "appeal_submitted"] = bool(appeal_submitted)
    df.loc[mask, "appeal_note"] = appeal_note.strip()

    os.makedirs("outputs", exist_ok=True)
    df.to_csv(FLAGGED_CSV_PATH, index=False)

    appeal_log = load_json_safe(APPEAL_LOG_PATH, [])
    if not isinstance(appeal_log, list):
        appeal_log = []

    row = df.loc[mask].iloc[0]
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "order_id": str(order_id),
        "customer_group": str(row.get("customer_group", "")),
        "action": action_label,
        "review_status": new_status,
        "appeal_submitted": bool(appeal_submitted),
        "appeal_note": appeal_note.strip(),
        "y_prob": float(row.get("y_prob", 0.0)),
    }
    appeal_log.append(entry)
    with open(APPEAL_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(appeal_log, f, indent=2)


def render_top_kpis(
    baseline: dict,
    fairness: dict,
    df: pd.DataFrame,
) -> None:
    before_overall = fairness.get("before_overall", {})
    after_overall = fairness.get("after_overall", {})

    cost_recall = float(baseline.get("cost_recall", before_overall.get("recall_score", 0.0)))
    cost_precision = float(baseline.get("cost_precision", before_overall.get("precision_score", 0.0)))
    fair_recall = float(after_overall.get("recall_score", cost_recall))
    fair_precision = float(after_overall.get("precision_score", cost_precision))

    fp_gap_before = float(fairness.get("false_positive_gap_before", 0.0))
    fp_gap_after = float(fairness.get("false_positive_gap_after", 0.0))
    fp_gap_delta = fp_gap_after - fp_gap_before

    default_cost = float(baseline.get("default_total_cost", 0.0))
    cost_thr_cost = float(baseline.get("cost_total_cost", before_overall.get("total_cost", 0.0)))
    fair_cost = float(after_overall.get("total_cost", cost_thr_cost))

    latency_ms = float(baseline.get("single_order_latency_ms", 0.0))
    pending_count = int((df["review_status"] == "Pending Review").sum())

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            label="Cost-Opt Recall / Precision",
            value=f"{cost_recall:.1%} / {cost_precision:.1%}",
            delta=f"Fair: {fair_recall:.1%} / {fair_precision:.1%}",
            delta_color="off",
        )
    with col2:
        st.metric(
            label="FPR Gap (Before → After)",
            value=f"{fp_gap_after:.1%}",
            delta=f"{fp_gap_delta:+.1%} vs. {fp_gap_before:.1%}",
            delta_color="inverse",
        )
    with col3:
        st.metric(
            label="Total Cost (Fair-Adjusted)",
            value=f"${fair_cost:,.2f}",
            delta=f"Default: ${default_cost:,.0f} | Cost-Thr: ${cost_thr_cost:,.0f}",
            delta_color="off",
        )
    with col4:
        st.metric(
            label="Single-Order Latency",
            value=f"{latency_ms:.2f} ms",
            delta=f"{pending_count} orders pending review",
            delta_color="off",
        )


def render_agent_console_tab(df: pd.DataFrame) -> None:
    st.subheader("Flagged Orders & Agent Review Console")

    fcol1, fcol2, fcol3 = st.columns([1.2, 1.2, 1.4])
    groups = ["All"] + sorted(df["customer_group"].astype(str).unique().tolist())
    statuses = ["All"] + sorted(df["review_status"].astype(str).unique().tolist())

    with fcol1:
        selected_group = st.selectbox("Filter by Customer Group", groups, index=0)
    with fcol2:
        selected_status = st.selectbox("Filter by Review Status", statuses, index=0)
    with fcol3:
        search_query = st.text_input("Search by Order ID", placeholder="e.g. ORD-10250").strip()

    filtered = df.copy()
    if selected_group != "All":
        filtered = filtered[filtered["customer_group"] == selected_group]
    if selected_status != "All":
        filtered = filtered[filtered["review_status"] == selected_status]
    if search_query:
        filtered = filtered[
            filtered["order_id"].astype(str).str.contains(search_query, case=False, na=False)
        ]

    # Sort flagged / pending items first so agents see actionable cases at the top
    filtered = filtered.sort_values(
        by=["y_pred_fair", "y_prob"],
        ascending=[False, False],
    )

    st.caption(f"Showing {len(filtered):,} of {len(df):,} test orders")

    if filtered.empty:
        st.warning("No orders match the current filters.")
        return

    st.dataframe(
        filtered[DISPLAY_COLUMNS],
        width="stretch",
        hide_index=True,
        height=260,
    )

    order_options = filtered["order_id"].tolist()
    selected_order_id = st.selectbox(
        "Select an Order to Inspect & Act",
        options=order_options,
        format_func=lambda oid: (
            f"{oid} — {filtered.loc[filtered['order_id'] == oid, 'customer_group'].iloc[0]} "
            f"(${float(filtered.loc[filtered['order_id'] == oid, 'order_value'].iloc[0]):.2f}, "
            f"prob={float(filtered.loc[filtered['order_id'] == oid, 'y_prob'].iloc[0]):.3f}, "
            f"{filtered.loc[filtered['order_id'] == oid, 'review_status'].iloc[0]})"
        ),
    )

    order_row = df[df["order_id"] == selected_order_id].iloc[0]

    st.markdown("---")
    st.markdown(f"### Order Detail: `{selected_order_id}`")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Customer Group", str(order_row["customer_group"]))
    m2.metric("Order Value", f"${float(order_row['order_value']):.2f}")
    m3.metric("Account Age", f"{int(order_row['account_age_days'])} days")
    m4.metric("Return Rate", f"{float(order_row['return_rate']):.1%}")
    m5.metric("Fraud Probability", f"{float(order_row['y_prob']):.3f}")

    st.caption(
        f"Payment Type: **{order_row['payment_type']}** | "
        f"Fair Model Flag (`y_pred_fair`): **{int(order_row['y_pred_fair'])}** | "
        f"Review Status: **{order_row['review_status']}** | "
        f"Appeal Submitted: **{bool(order_row['appeal_submitted'])}**"
    )

    st.info(f"**Read-Aloud Agent Reason:**\n\n{order_row['agent_reason']}")

    note_value = st.text_input(
        "Customer Appeal / Review Note",
        value=str(order_row.get("appeal_note", "")),
        key=f"note_input_{selected_order_id}",
        placeholder="e.g. Receipt uploaded / holiday return policy applies",
    )

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Submit Customer Appeal", type="primary", width="stretch"):
            appeal_text = note_value.strip() or "Customer submitted appeal for human review"
            save_review_update(
                df,
                selected_order_id,
                new_status="Appeal Submitted",
                appeal_submitted=True,
                appeal_note=appeal_text,
                action_label="Submit Customer Appeal",
            )
            st.success(f"Appeal recorded for {selected_order_id}.")
            st.rerun()
    with b2:
        if st.button("Approve / Clear Order", width="stretch"):
            save_review_update(
                df,
                selected_order_id,
                new_status="Cleared",
                appeal_submitted=bool(order_row["appeal_submitted"]),
                appeal_note=note_value.strip() or "Approved & cleared by human reviewer",
                action_label="Approve / Clear Order",
            )
            st.success(f"Order {selected_order_id} cleared.")
            st.rerun()
    with b3:
        if st.button("Confirm Fraud", width="stretch"):
            save_review_update(
                df,
                selected_order_id,
                new_status="Confirmed Fraud",
                appeal_submitted=bool(order_row["appeal_submitted"]),
                appeal_note=note_value.strip() or "Confirmed fraudulent after manual review",
                action_label="Confirm Fraud",
            )
            st.warning(f"Order {selected_order_id} marked Confirmed Fraud.")
            st.rerun()

    appeal_log = load_json_safe(APPEAL_LOG_PATH, [])
    with st.expander(f"Persisted Appeal & Review Audit Log ({len(appeal_log)} entries)"):
        if appeal_log:
            st.dataframe(pd.DataFrame(appeal_log[::-1]), width="stretch", hide_index=True)
        else:
            st.write("No review or appeal actions logged yet.")


def render_fairness_audit_tab(baseline: dict, fairness: dict) -> None:
    st.subheader("Fairness & Cost Audit (Before vs. After Calibration)")

    before_by_group = fairness.get("before_by_group", {})
    after_by_group = fairness.get("after_by_group", {})
    group_thresholds = fairness.get("group_thresholds", {})
    base_thr = float(baseline.get("best_threshold", 0.05))

    groups = sorted(set(before_by_group.keys()) | set(after_by_group.keys()))
    rows = []
    for grp in groups:
        b = before_by_group.get(grp, {})
        a = after_by_group.get(grp, {})
        rows.append(
            {
                "Customer Group": grp,
                "Orders": int(b.get("count", a.get("count", 0))),
                "Threshold Before": base_thr,
                "Threshold After": float(group_thresholds.get(grp, base_thr)),
                "FPR Before": float(b.get("false_positive_rate", 0.0)),
                "FPR After": float(a.get("false_positive_rate", 0.0)),
                "Recall Before": float(b.get("recall_score", 0.0)),
                "Recall After": float(a.get("recall_score", 0.0)),
                "Flagged Before": int(b.get("flagged_count", 0)),
                "Flagged After": int(a.get("flagged_count", 0)),
            }
        )

    if not rows:
        st.warning("Group fairness metrics are unavailable in outputs/fairness_summary.json.")
        return

    audit_df = pd.DataFrame(rows)
    st.dataframe(audit_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**False-Positive Rate by Group (Before vs. After)**")
        fpr_chart_df = audit_df.set_index("Customer Group")[["FPR Before", "FPR After"]]
        st.bar_chart(fpr_chart_df)
    with c2:
        st.markdown("**Fraud Recall by Group (Before vs. After)**")
        rec_chart_df = audit_df.set_index("Customer Group")[["Recall Before", "Recall After"]]
        st.bar_chart(rec_chart_df)

    before_overall = fairness.get("before_overall", {})
    after_overall = fairness.get("after_overall", {})
    cost_compare_df = pd.DataFrame(
        {
            "Strategy": ["Default (0.50)", "Cost Threshold", "Fairness-Adjusted"],
            "Total Cost ($)": [
                float(baseline.get("default_total_cost", 0.0)),
                float(baseline.get("cost_total_cost", before_overall.get("total_cost", 0.0))),
                float(after_overall.get("total_cost", 0.0)),
            ],
        }
    ).set_index("Strategy")
    st.markdown("**Total Financial Cost Comparison (Missed Fraud = Order Value, False Flag = $15)**")
    st.bar_chart(cost_compare_df)

    st.info(
        "**What was adjusted and why:** Under a single global cost-optimal threshold "
        f"({base_thr:.2f}), cold-start variance in `New_Shopper` return rates caused "
        "disproportionately high false flags. Group-aware post-processing raised thresholds "
        "moderately for over-flagged segments (e.g. `New_Shopper` and `High_Return_Segment`) "
        "while holding `Regular_Member` and `VIP_Member` at the baseline threshold. This narrows "
        "the false-positive gap across customer segments while preserving overall fraud recall "
        "within ~3.3 percentage points and lowering total review + fraud cost."
    )


def render_compliance_tab(fairness: dict) -> None:
    st.subheader("Compliance & Responsible AI Governance")
    st.markdown(
        """
- **100% Seeded Synthetic Data (Zero Real PII):** All 4,000 order-and-return records are synthetically generated with `np.random.seed(42)`. No real customer names, emails, addresses, card numbers, or government identifiers exist in this system.
- **Protected-Segment Separation During Inference:** `customer_group` is excluded from the classifier's training and scoring features (`order_value`, `account_age_days`, `return_rate`, `payment_type`). Segment labels are used strictly for post-hoc fairness auditing and false-positive calibration.
- **Human-in-the-Loop Appeal Protection:** No customer is automatically banned or penalized without recourse. Flagged orders enter `Pending Review` with a plain-English read-aloud reason (`{backend}`) so support agents can verify receipts, context, or holiday policies and record appeals or overrides to a persistent audit log.
- **Regulatory Alignment:**
  - **GDPR Article 22 (Automated Individual Decision-Making):** Supports meaningful information about decision logic (per-order reason codes), safeguards against solely automated adverse effects, and the right to obtain human intervention and contest decisions.
  - **India DPDP Act Principles:** Aligns with data minimization (only 4 behavioral/order features scored), purpose limitation, accuracy/fairness verification across shopper cohorts, and transparent grievance redressal via the persisted appeal workflow.
        """.format(backend=fairness.get("explanation_backend", "SHAP / feature attribution"))
    )


def main() -> None:
    st.set_page_config(
        page_title="FAIRFLAG",
        page_icon="🎯",
        layout="wide",
    )

    st.title("🎯 FAIRFLAG")
    st.caption(
        "HackNorth Problem 1.4 — Cost-Aware, Fair & Explainable Order-and-Returns Fraud Detection"
    )

    if not os.path.exists(FLAGGED_CSV_PATH):
        st.error(
            f"Missing `{FLAGGED_CSV_PATH}`. Run `generate_data.py`, `train_and_threshold.py`, "
            "and `fairness_and_explanations.py` first."
        )
        st.stop()

    df = load_orders_df(FLAGGED_CSV_PATH)
    fairness = load_json_safe(FAIRNESS_JSON_PATH, {})
    baseline = load_json_safe(BASELINE_JSON_PATH, {})

    render_top_kpis(baseline, fairness, df)
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(
        [
            "Flagged Orders & Agent Console",
            "Fairness & Cost Audit (Before vs. After)",
            "Compliance & Responsible AI Note",
        ]
    )

    with tab1:
        render_agent_console_tab(df)
    with tab2:
        render_fairness_audit_tab(baseline, fairness)
    with tab3:
        render_compliance_tab(fairness)


if __name__ == "__main__":
    main()
