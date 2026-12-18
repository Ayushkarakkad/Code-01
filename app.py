from datetime import datetime, timezone
import json
import os

import pandas as pd
import streamlit as st

FLAGGED_CSV_PATH = os.path.join("outputs", "flagged_explanations.csv")
FAIRNESS_JSON_PATH = os.path.join("outputs", "fairness_summary.json")
BASELINE_JSON_PATH = os.path.join("outputs", "metrics_baseline.json")
APPEAL_LOG_PATH = os.path.join("outputs", "appeal_log.json")
PUBLIC_BENCHMARKS_JSON_PATH = os.path.join("outputs", "public_benchmarks.json")

DEMO_AUTHORITY_PASSCODE = "fairflag-staff"

AUTHORITY_QUEUE_COLUMNS = [
    "order_id",
    "customer_group",
    "order_value",
    "return_rate",
    "y_prob",
    "fairness_flag",
    "review_status",
    "appeal_submitted",
    "agent_reason",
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
    if "y_pred_cost" not in df.columns:
        df["y_pred_cost"] = df["y_pred_fair"]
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


def compute_fairness_indicator(row: pd.Series) -> str:
    y_fair = int(row.get("y_pred_fair", 0))
    y_cost = int(row.get("y_pred_cost", y_fair))
    if y_fair == 1:
        return "Flagged (Fairness-Adjusted)"
    if y_cost == 1 and y_fair == 0:
        return "Protected (Mitigated False Flag)"
    return "Cleared"


def save_review_update(
    df: pd.DataFrame,
    order_id: str,
    new_status: str,
    appeal_submitted: bool,
    appeal_note: str,
    action_label: str,
    actor: str = "authority",
) -> None:
    mask = df["order_id"] == order_id
    if not mask.any():
        return

    existing_note = str(df.loc[mask, "appeal_note"].iloc[0]).strip()
    updated_note = appeal_note.strip() if appeal_note.strip() else existing_note

    df.loc[mask, "review_status"] = new_status
    df.loc[mask, "appeal_submitted"] = bool(appeal_submitted)
    df.loc[mask, "appeal_note"] = updated_note

    os.makedirs("outputs", exist_ok=True)
    df.to_csv(FLAGGED_CSV_PATH, index=False)

    appeal_log = load_json_safe(APPEAL_LOG_PATH, [])
    if not isinstance(appeal_log, list):
        appeal_log = []

    row = df.loc[mask].iloc[0]
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "actor": actor,
        "order_id": str(order_id),
        "customer_group": str(row.get("customer_group", "")),
        "action": action_label,
        "review_status": new_status,
        "appeal_submitted": bool(appeal_submitted),
        "appeal_note": updated_note,
        "y_prob": float(row.get("y_prob", 0.0)),
    }
    appeal_log.append(entry)
    with open(APPEAL_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(appeal_log, f, indent=2)


def logout_user() -> None:
    for key in (
        "auth_role",
        "auth_user",
        "customer_order_id",
        "login_role",
        "login_role_pill",
    ):
        st.session_state.pop(key, None)


def inject_login_card_css(role: str) -> None:
    accent = "#0D9488" if role == "customer" else "#2563EB"
    accent_hover = "#0F766E" if role == "customer" else "#1D4ED8"
    accent_soft = "rgba(13, 148, 136, 0.12)" if role == "customer" else "rgba(37, 99, 235, 0.12)"
    st.markdown(
        f"""
        <style>
        .st-key-login_card {{
            max-width: 28rem;
            margin: 1.25rem auto 2rem auto;
            padding: clamp(1.25rem, 3vw, 2rem);
            border-radius: 16px;
            border: 1px solid rgba(148, 163, 184, 0.30);
            box-shadow: 0 12px 32px -12px rgba(15, 23, 42, 0.14);
            transition: border-color 0.25s ease, box-shadow 0.25s ease;
        }}
        .st-key-login_card .login-role-pill {{
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            background: {accent_soft};
            color: {accent};
            margin-bottom: 0.35rem;
            transition: background-color 0.25s ease, color 0.25s ease;
        }}
        .st-key-login_card .login-card-title {{
            font-size: 1.35rem;
            font-weight: 700;
            margin: 0.15rem 0 0.2rem 0;
            letter-spacing: -0.015em;
        }}
        .st-key-login_card .login-card-sub {{
            font-size: 0.90rem;
            opacity: 0.78;
            margin: 0 0 0.9rem 0;
        }}
        .st-key-login_card button[kind="primary"] {{
            background-color: {accent};
            border-color: {accent};
            transition: background-color 0.25s ease, border-color 0.25s ease;
        }}
        .st-key-login_card button[kind="primary"]:hover {{
            background-color: {accent_hover};
            border-color: {accent_hover};
        }}
        .st-key-forgot_pwd_wrap {{
            display: flex;
            justify-content: flex-end;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def handle_login_submit(
    df: pd.DataFrame,
    role: str,
    identifier: str,
    password: str,
    remember_me: bool,
    default_customer_order_id: str,
) -> str | None:
    ident = identifier.strip()
    pwd = password.strip()

    if not ident:
        return (
            "Please enter your Email or Customer ID."
            if role == "customer"
            else "Please enter your Authority ID or Official Email."
        )
    if not pwd:
        return "Please enter your password."

    st.session_state["remember_me"] = bool(remember_me)

    if role == "authority":
        if pwd != DEMO_AUTHORITY_PASSCODE:
            return f"Invalid authority password. Use `{DEMO_AUTHORITY_PASSCODE}` for demo access."
        st.session_state["auth_role"] = "authority"
        st.session_state["auth_user"] = ident
        st.session_state.pop("customer_order_id", None)
        return None

    # Customer authentication: match exact Order ID, or map demo email/customer ID to a flagged return
    candidate = ident.upper()
    exact_match = df[df["order_id"].astype(str).str.upper() == candidate]
    if not exact_match.empty:
        resolved_id = str(exact_match.iloc[0]["order_id"])
    elif "@" in ident or not candidate.startswith("ORD-"):
        resolved_id = default_customer_order_id
    else:
        return f"Order ID `{candidate}` was not found in the return review records."

    st.session_state["auth_role"] = "customer"
    st.session_state["auth_user"] = resolved_id
    st.session_state["customer_order_id"] = resolved_id
    return None


def render_login_screen(df: pd.DataFrame) -> None:
    flagged_df = df[df["y_pred_fair"].astype(int) == 1].sort_values("y_prob", ascending=False)
    sample_flagged_ids = flagged_df["order_id"].astype(str).tolist()[:15]
    if not sample_flagged_ids:
        sample_flagged_ids = df["order_id"].astype(str).tolist()[:15]
    default_customer_order = sample_flagged_ids[0]

    if "login_role" not in st.session_state or st.session_state["login_role"] not in {"customer", "authority"}:
        st.session_state["login_role"] = "customer"

    current_role = st.session_state["login_role"]
    inject_login_card_css(current_role)

    with st.container(key="login_card", border=True):
        selected_role = st.segmented_control(
            "Sign-in role",
            options=["customer", "authority"],
            default=current_role,
            format_func=lambda r: "🛍️ Customer" if r == "customer" else "🛡️ Authority",
            label_visibility="collapsed",
            width="stretch",
            key="login_role_pill",
        )
        if selected_role in {"customer", "authority"} and selected_role != current_role:
            st.session_state["login_role"] = selected_role
            st.rerun()

        role = st.session_state["login_role"]
        role_ui = {
            "customer": {
                "badge": "Customer Return Portal",
                "title": "Welcome back",
                "subtitle": "Check if a return is suspected for review and submit an appeal.",
                "id_label": "Email or Customer ID",
                "id_placeholder": f"you@example.com or {default_customer_order}",
                "id_default": default_customer_order,
                "pwd_label": "Password",
                "pwd_placeholder": "Enter your password",
                "pwd_default": "demo-customer",
                "submit_label": "Login as Customer",
            },
            "authority": {
                "badge": "Authority Review Console",
                "title": "Staff sign in",
                "subtitle": "Review flagged returns, SHAP reasons, and Fairlearn group fairness.",
                "id_label": "Authority ID or Official Email",
                "id_placeholder": "analyst@fairflag.ai or Analyst-01",
                "id_default": "Analyst-01",
                "pwd_label": "Password",
                "pwd_placeholder": "Enter staff access code",
                "pwd_default": DEMO_AUTHORITY_PASSCODE,
                "submit_label": "Login as Authority",
            },
        }[role]

        st.markdown(
            f"""
            <span class="login-role-pill">{role_ui['badge']}</span>
            <div class="login-card-title">{role_ui['title']}</div>
            <div class="login-card-sub">{role_ui['subtitle']}</div>
            """,
            unsafe_allow_html=True,
        )

        identifier = st.text_input(
            role_ui["id_label"],
            value=role_ui["id_default"],
            placeholder=role_ui["id_placeholder"],
            key=f"login_identifier_{role}",
        )
        password = st.text_input(
            role_ui["pwd_label"],
            value=role_ui["pwd_default"],
            type="password",
            placeholder=role_ui["pwd_placeholder"],
            key=f"login_password_{role}",
        )

        opt_col1, opt_col2 = st.columns([1, 1], vertical_alignment="center")
        with opt_col1:
            remember_me = st.checkbox(
                "Remember me",
                value=bool(st.session_state.get("remember_me", True)),
                key="login_remember_me",
            )
        with opt_col2:
            with st.container(key="forgot_pwd_wrap"):
                with st.popover("Forgot password?", type="tertiary"):
                    if role == "customer":
                        st.markdown(
                            f"**Demo Customer Access**\n\n"
                            f"- Enter any email (e.g. `shopper@example.com`) or a flagged Order ID such as `{default_customer_order}`.\n"
                            f"- Use any non-empty password (pre-filled for demo)."
                        )
                    else:
                        st.markdown(
                            f"**Demo Authority Access**\n\n"
                            f"- Staff ID / Email: `Analyst-01` or `analyst@fairflag.ai`\n"
                            f"- Password: `{DEMO_AUTHORITY_PASSCODE}`"
                        )

        submit_clicked = st.button(
            role_ui["submit_label"],
            type="primary",
            width="stretch",
            key="login_submit_btn",
        )

        if submit_clicked:
            err = handle_login_submit(
                df=df,
                role=role,
                identifier=identifier,
                password=password,
                remember_me=remember_me,
                default_customer_order_id=default_customer_order,
            )
            if err:
                st.error(err)
            else:
                st.rerun()

        if role == "customer":
            st.caption(
                f"Demo Customer ID: `{default_customer_order}` (or enter any email / `ORD-...` ID)."
            )
        else:
            st.caption(
                f"Demo Authority credentials pre-filled (`Analyst-01` / `{DEMO_AUTHORITY_PASSCODE}`)."
            )


def render_session_header(role: str, user_label: str) -> None:
    role_text = (
        f"🛡️ **Authority View** · Signed in as `{user_label}`"
        if role == "authority"
        else f"🛍️ **Customer Return Portal** · Order `{user_label}`"
    )
    h1, h2 = st.columns([4, 1])
    with h1:
        st.caption(role_text)
    with h2:
        if st.button("Switch Role / Log Out", width="stretch"):
            logout_user()
            st.rerun()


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

    total_flagged = int((df["y_pred_fair"].astype(int) == 1).sum())
    pending_count = int((df["review_status"] == "Pending Review").sum())
    appealed_count = int((df["review_status"] == "Appeal Submitted").sum())

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            label="Total Flagged Returns",
            value=f"{total_flagged:,}",
            delta=f"{pending_count} pending · {appealed_count} appealed",
            delta_color="off",
        )
    with col2:
        st.metric(
            label="Precision / Recall (Fair)",
            value=f"{fair_precision:.1%} / {fair_recall:.1%}",
            delta=f"Cost-Opt: {cost_precision:.1%} / {cost_recall:.1%}",
            delta_color="off",
        )
    with col3:
        st.metric(
            label="Cost-Based Threshold Impact",
            value=f"${fair_cost:,.2f}",
            delta=f"Saved ${default_cost - fair_cost:,.0f} vs Default (${default_cost:,.0f})",
            delta_color="off",
        )
    with col4:
        st.metric(
            label="Group Fairness FPR Gap",
            value=f"{fp_gap_after:.1%}",
            delta=f"{fp_gap_delta:+.1%} vs. {fp_gap_before:.1%} before",
            delta_color="inverse",
        )


def render_agent_console_tab(df: pd.DataFrame, analyst_id: str) -> None:
    st.subheader("Flagged Orders & Returns Queue")

    queue_df = df.copy()
    queue_df["fairness_flag"] = queue_df.apply(compute_fairness_indicator, axis=1)

    fcol1, fcol2, fcol3 = st.columns([1.2, 1.2, 1.4])
    groups = ["All"] + sorted(queue_df["customer_group"].astype(str).unique().tolist())
    statuses = ["All"] + sorted(queue_df["review_status"].astype(str).unique().tolist())

    with fcol1:
        selected_group = st.selectbox("Filter by Customer Group", groups, index=0)
    with fcol2:
        selected_status = st.selectbox("Filter by Review Status", statuses, index=0)
    with fcol3:
        search_query = st.text_input("Search by Order ID", placeholder="e.g. ORD-10250").strip()

    filtered = queue_df.copy()
    if selected_group != "All":
        filtered = filtered[filtered["customer_group"] == selected_group]
    if selected_status != "All":
        filtered = filtered[filtered["review_status"] == selected_status]
    if search_query:
        filtered = filtered[
            filtered["order_id"].astype(str).str.contains(search_query, case=False, na=False)
        ]

    # Prioritize customer appeals and flagged/pending returns at the top of the queue
    filtered["is_appeal"] = (filtered["review_status"] == "Appeal Submitted").astype(int)
    filtered = filtered.sort_values(
        by=["is_appeal", "y_pred_fair", "y_prob"],
        ascending=[False, False, False],
    )

    st.caption(f"Showing {len(filtered):,} of {len(df):,} orders & returns")

    if filtered.empty:
        st.warning("No orders match the current filters.")
        return

    st.dataframe(
        filtered[AUTHORITY_QUEUE_COLUMNS],
        width="stretch",
        hide_index=True,
        height=280,
        column_config={
            "order_id": "Order ID",
            "customer_group": "Customer Group",
            "order_value": st.column_config.NumberColumn("Order Value", format="$%.2f"),
            "return_rate": st.column_config.NumberColumn("Return Rate", format="%.1%"),
            "y_prob": st.column_config.NumberColumn("Risk Score", format="%.3f"),
            "fairness_flag": "Fairness Indicator",
            "review_status": "Review Status",
            "appeal_submitted": "Customer Appealed",
            "agent_reason": "Plain-Language Reason (SHAP)",
        },
    )

    order_options = filtered["order_id"].tolist()
    selected_order_id = st.selectbox(
        "Select Order / Return for Authority Action",
        options=order_options,
        format_func=lambda oid: (
            f"{oid} — {filtered.loc[filtered['order_id'] == oid, 'customer_group'].iloc[0]} "
            f"(${float(filtered.loc[filtered['order_id'] == oid, 'order_value'].iloc[0]):.2f}, "
            f"risk={float(filtered.loc[filtered['order_id'] == oid, 'y_prob'].iloc[0]):.3f}, "
            f"{filtered.loc[filtered['order_id'] == oid, 'review_status'].iloc[0]})"
        ),
    )

    order_row = queue_df[queue_df["order_id"] == selected_order_id].iloc[0]

    st.markdown("---")
    st.markdown(f"### Authority Review: `{selected_order_id}`")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Customer Group", str(order_row["customer_group"]))
    m2.metric("Order Value", f"${float(order_row['order_value']):.2f}")
    m3.metric("Account Age", f"{int(order_row['account_age_days'])} days")
    m4.metric("Return Rate", f"{float(order_row['return_rate']):.1%}")
    m5.metric("Risk Score", f"{float(order_row['y_prob']):.3f}")

    st.caption(
        f"Payment Type: **{order_row['payment_type']}** | "
        f"Fairness Indicator: **{order_row['fairness_flag']}** | "
        f"Review Status: **{order_row['review_status']}**"
    )

    st.info(f"**Customer-Service Ready Reason (SHAP):**\n\n{order_row['agent_reason']}")

    if bool(order_row["appeal_submitted"]) or str(order_row.get("appeal_note", "")).strip():
        note_display = str(order_row.get("appeal_note", "")).strip() or "Customer submitted an appeal."
        st.warning(f"**Customer Appeal Note:** {note_display}")

    authority_note = st.text_input(
        "Authority Review Note (Optional)",
        value="",
        key=f"authority_note_{selected_order_id}",
        placeholder="e.g. Verified proof of purchase / escalated to fraud specialist",
    )

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Approve / Clear", type="primary", width="stretch"):
            save_review_update(
                df,
                selected_order_id,
                new_status="Cleared",
                appeal_submitted=bool(order_row["appeal_submitted"]),
                appeal_note=authority_note,
                action_label="Approve / Clear",
                actor=f"authority:{analyst_id}",
            )
            st.success(f"Order {selected_order_id} approved and cleared.")
            st.rerun()
    with b2:
        if st.button("Confirm Flag", width="stretch"):
            save_review_update(
                df,
                selected_order_id,
                new_status="Confirmed Fraud",
                appeal_submitted=bool(order_row["appeal_submitted"]),
                appeal_note=authority_note,
                action_label="Confirm Flag",
                actor=f"authority:{analyst_id}",
            )
            st.warning(f"Order {selected_order_id} confirmed as flagged fraud.")
            st.rerun()
    with b3:
        if st.button("Escalate", width="stretch"):
            save_review_update(
                df,
                selected_order_id,
                new_status="Escalated",
                appeal_submitted=bool(order_row["appeal_submitted"]),
                appeal_note=authority_note,
                action_label="Escalate",
                actor=f"authority:{analyst_id}",
            )
            st.info(f"Order {selected_order_id} escalated for specialist review.")
            st.rerun()

    appeal_log = load_json_safe(APPEAL_LOG_PATH, [])
    with st.expander(f"Persisted Review & Appeal Audit Log ({len(appeal_log)} entries)"):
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

    render_public_benchmarks_section(load_json_safe(PUBLIC_BENCHMARKS_JSON_PATH, {}))


def render_public_benchmarks_section(public_benchmarks: dict) -> None:
    if not public_benchmarks:
        return

    st.markdown("---")
    st.subheader("Uploaded Public Dataset Benchmarks (PaySim & UCI Adult)")

    paysim = public_benchmarks.get("paysim")
    if paysim:
        st.markdown("**PaySim Mobile Money Fraud (`TRANSFER` & `CASH_OUT`, Balance Leakage Dropped)**")
        st.caption(
            f"Source: `{paysim.get('source_path', '')}` | "
            f"Filtered rows: **{int(paysim.get('filtered_rows', 0)):,}** | "
            f"Dropped leakage columns: `{', '.join(paysim.get('dropped_leakage_columns', []))}` | "
            f"Features used: `{', '.join(paysim.get('features_used', []))}`"
        )
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Default Precision (0.50)", f"{float(paysim.get('default_precision', paysim.get('precision_score', 0.0))):.2%}")
        p2.metric("Default Recall (0.50)", f"{float(paysim.get('default_recall', paysim.get('recall_score', 0.0))):.2%}")
        p3.metric("Default FPR (0.50)", f"{float(paysim.get('default_fpr', paysim.get('false_positive_rate', 0.0))):.4%}")
        if "best_threshold" in paysim:
            p4.metric(
                f"Cost-Opt Recall ({float(paysim['best_threshold']):.2f})",
                f"{float(paysim.get('cost_recall', 0.0)):.2%}",
                delta=f"Saved ${float(paysim.get('savings_vs_default', 0.0)):,.2f}",
                delta_color="off",
            )
            paysim_table = pd.DataFrame(
                [
                    {
                        "Strategy": f"Default ({paysim.get('default_threshold', 0.50):.2f})",
                        "Precision": paysim.get("default_precision", 0.0),
                        "Recall": paysim.get("default_recall", 0.0),
                        "False-Positive Rate": paysim.get("default_fpr", 0.0),
                        "Total Cost ($)": paysim.get("default_total_cost", 0.0),
                    },
                    {
                        "Strategy": f"Cost-Optimal ({paysim.get('best_threshold', 0.05):.2f})",
                        "Precision": paysim.get("cost_precision", 0.0),
                        "Recall": paysim.get("cost_recall", 0.0),
                        "False-Positive Rate": paysim.get("cost_fpr", 0.0),
                        "Total Cost ($)": paysim.get("cost_total_cost", 0.0),
                    },
                ]
            )
            st.dataframe(paysim_table, width="stretch", hide_index=True)

    adult = public_benchmarks.get("uci_adult")
    if adult:
        overall = adult.get("overall", {})
        by_sex = adult.get("by_sex", {})
        st.markdown("**UCI Adult Fairness Audit (`fairlearn.metrics.MetricFrame` by `sex`)**")
        st.caption(
            f"Source: `{adult.get('source_path', '')}` | "
            f"Train / Test: **{int(adult.get('train_rows', 0)):,} / {int(adult.get('test_rows', 0)):,}**"
        )
        u1, u2, u3, u4 = st.columns(4)
        u1.metric("Overall Accuracy", f"{float(overall.get('accuracy', 0.0)):.2%}")
        u2.metric("Overall Precision", f"{float(overall.get('precision_score', 0.0)):.2%}")
        u3.metric("Overall Recall", f"{float(overall.get('recall_score', 0.0)):.2%}")
        u4.metric(
            "FPR Gap across sex",
            f"{float(adult.get('fpr_gap_by_sex', 0.0)):.2%}",
            delta=f"Overall FPR: {float(overall.get('false_positive_rate', 0.0)):.2%}",
            delta_color="off",
        )

        if by_sex:
            sex_df = pd.DataFrame.from_dict(by_sex, orient="index")
            sex_df.index.name = "sex"
            sex_df = sex_df.reset_index()
            st.dataframe(sex_df, width="stretch", hide_index=True)

            chart_df = sex_df.set_index("sex")[["false_positive_rate", "selection_rate"]]
            st.markdown("**UCI Adult False-Positive Rate & Selection Rate by `sex`**")
            st.bar_chart(chart_df)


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


def render_authority_portal(df: pd.DataFrame, baseline: dict, fairness: dict, analyst_id: str) -> None:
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
        render_agent_console_tab(df, analyst_id)
    with tab2:
        render_fairness_audit_tab(baseline, fairness)
    with tab3:
        render_compliance_tab(fairness)


def _customer_reason_summary(order_row: pd.Series) -> str:
    raw_reason = str(order_row.get("agent_reason", "")).strip()
    if raw_reason:
        return raw_reason
    return "Your return triggered an automated risk check and is awaiting verification."


def render_customer_portal(df: pd.DataFrame, order_id: str) -> None:
    match = df[df["order_id"] == order_id]
    if match.empty:
        st.error(f"Order `{order_id}` could not be found.")
        return

    order_row = match.iloc[0]
    review_status = str(order_row.get("review_status", "Pending Review"))
    is_flagged = int(order_row.get("y_pred_fair", 0)) == 1
    appeal_submitted = bool(order_row.get("appeal_submitted", False))
    existing_note = str(order_row.get("appeal_note", "")).strip()

    st.subheader(f"Return Status for Order `{order_id}`")

    if review_status == "Pending Review" or (is_flagged and review_status not in {"Cleared", "Appeal Submitted", "Escalated", "Confirmed Fraud"}):
        st.warning(
            "**Your return is suspected / flagged for extra review.**\n\n"
            "Before any action is taken, you can review the reason below and submit an appeal "
            "for a human specialist to check your return."
        )
    elif review_status == "Appeal Submitted":
        st.info(
            "**Your return appeal has been received.**\n\n"
            "Status: `Appeal Submitted` — Our review team has your explanation and will verify your return."
        )
    elif review_status == "Escalated":
        st.warning(
            "**Your suspected return has been escalated for specialist review.**\n\n"
            "Status: `Escalated` — A senior reviewer is checking the details."
        )
    elif review_status == "Confirmed Fraud":
        st.error(
            "**Your return remains flagged after review (`Confirmed Fraud`).**\n\n"
            "If you have additional supporting details or proof of purchase, you can still submit an appeal below."
        )
    else:
        st.success(
            "**Your return is cleared (`Cleared`).**\n\n"
            "No extra review or action is needed."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Order ID", str(order_row["order_id"]))
    c2.metric("Order Value", f"${float(order_row['order_value']):.2f}")
    c3.metric("Payment Method", str(order_row["payment_type"]).upper())
    c4.metric("Current Status", review_status)

    st.markdown("### Why This Status Was Assigned")
    st.info(_customer_reason_summary(order_row))

    if existing_note:
        st.caption(f"**Latest Recorded Appeal Note:** {existing_note}")

    st.markdown("---")
    st.markdown("### Appeal Return")
    st.caption(
        "If you believe this return was flagged by mistake, submit an appeal below so our team can review it."
    )

    appeal_reasons = [
        "Valid receipt / proof of purchase available",
        "Holiday or seasonal return policy applies",
        "Item arrived damaged or defective",
        "Account is new / infrequent return history",
        "Other supporting explanation",
    ]
    with st.form(f"customer_appeal_form_{order_id}"):
        chosen_reason = st.selectbox("Appeal Reason", options=appeal_reasons)
        supporting_note = st.text_area(
            "Supporting Note / Details",
            value=existing_note if appeal_submitted else "",
            placeholder="Share receipt details, tracking number, or context for the reviewer...",
            height=100,
        )
        submitted = st.form_submit_button("Submit Appeal Return", type="primary", width="stretch")

    if submitted:
        details = supporting_note.strip()
        combined_note = f"{chosen_reason}: {details}" if details else chosen_reason
        save_review_update(
            df,
            order_id,
            new_status="Appeal Submitted",
            appeal_submitted=True,
            appeal_note=combined_note,
            action_label="Customer Appeal Return",
            actor=f"customer:{order_id}",
        )
        st.success("Your appeal has been submitted and added to the review queue.")
        st.rerun()

    appeal_log = load_json_safe(APPEAL_LOG_PATH, [])
    order_history = [entry for entry in appeal_log if entry.get("order_id") == order_id]
    if order_history:
        with st.expander(f"Your Return Review Timeline ({len(order_history)} update(s))"):
            history_df = pd.DataFrame(order_history[::-1])[
                ["timestamp_utc", "action", "review_status", "appeal_note"]
            ]
            st.dataframe(history_df, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="FAIRFLAG",
        page_icon="🎯",
        layout="wide",
    )

    st.title("🎯 FAIRFLAG")
    st.caption(
        "Cost-Aware, Fair & Explainable Order-and-Returns Fraud Detection"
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

    auth_role = st.session_state.get("auth_role")
    if auth_role not in {"authority", "customer"}:
        render_login_screen(df)
        return

    render_session_header(auth_role, str(st.session_state.get("auth_user", "")))
    st.markdown("---")

    if auth_role == "authority":
        render_authority_portal(
            df,
            baseline,
            fairness,
            str(st.session_state.get("auth_user", "Analyst-01")),
        )
    else:
        render_customer_portal(df, str(st.session_state.get("customer_order_id", "")))


if __name__ == "__main__":
    main()
