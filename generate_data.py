import os
import numpy as np
import pandas as pd

np.random.seed(42)

N_RECORDS = 4000
CUSTOMER_GROUPS = [
    "New_Shopper",
    "Regular_Member",
    "High_Return_Segment",
    "VIP_Member",
]
GROUP_PROBS = [0.25, 0.45, 0.15, 0.15]
PAYMENT_TYPES = ["card", "upi", "cod", "wallet"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_orders_data(n_records: int = N_RECORDS) -> pd.DataFrame:
    order_ids = [f"ORD-{10001 + i}" for i in range(n_records)]
    customer_groups = np.random.choice(CUSTOMER_GROUPS, size=n_records, p=GROUP_PROBS)

    order_value = np.empty(n_records, dtype=float)
    account_age_days = np.empty(n_records, dtype=int)
    return_rate = np.empty(n_records, dtype=float)
    true_return_propensity = np.empty(n_records, dtype=float)
    payment_type = np.empty(n_records, dtype=object)

    for group in CUSTOMER_GROUPS:
        mask = customer_groups == group
        count = int(mask.sum())

        if group == "New_Shopper":
            # Mostly 1 to 60 days, with a small tail up to 120 days
            is_brand_new = np.random.rand(count) < 0.92
            ages = np.where(
                is_brand_new,
                np.random.randint(1, 61, size=count),
                np.random.randint(61, 121, size=count),
            )
            # Add jitter to age and noisy cold-start return_rate (small order history spikes)
            ages = np.clip(ages + np.random.randint(-3, 5, size=count), 1, 1500)
            base_prop = np.random.beta(2.0, 7.5, size=count)
            # Cold-start observation noise produces wide variance & occasional high spikes
            noise = np.random.normal(loc=0.06, scale=0.18, size=count)
            spike_mask = np.random.rand(count) < 0.22
            noise[spike_mask] += np.random.uniform(0.15, 0.35, size=spike_mask.sum())
            rr = np.clip(base_prop + noise, 0.0, 0.95)

            ov = np.random.gamma(shape=2.6, scale=65.0, size=count) + 25.0
            pay = np.random.choice(PAYMENT_TYPES, size=count, p=[0.28, 0.30, 0.28, 0.14])

        elif group == "Regular_Member":
            ages = np.random.randint(90, 950, size=count)
            base_prop = np.random.beta(2.0, 12.0, size=count)
            rr = np.clip(base_prop + np.random.normal(0.0, 0.025, size=count), 0.0, 0.95)

            ov = np.random.gamma(shape=3.0, scale=68.0, size=count) + 25.0
            pay = np.random.choice(PAYMENT_TYPES, size=count, p=[0.42, 0.32, 0.10, 0.16])

        elif group == "High_Return_Segment":
            ages = np.random.randint(30, 1000, size=count)
            base_prop = np.random.beta(5.2, 4.5, size=count)
            rr = np.clip(base_prop + np.random.normal(0.0, 0.04, size=count), 0.0, 0.95)

            ov = np.random.gamma(shape=3.4, scale=78.0, size=count) + 30.0
            pay = np.random.choice(PAYMENT_TYPES, size=count, p=[0.26, 0.22, 0.34, 0.18])

        else:  # VIP_Member
            ages = np.random.randint(365, 1501, size=count)
            base_prop = np.random.beta(1.6, 16.0, size=count)
            rr = np.clip(base_prop + np.random.normal(0.0, 0.015, size=count), 0.0, 0.95)

            ov = np.random.gamma(shape=3.8, scale=85.0, size=count) + 35.0
            pay = np.random.choice(PAYMENT_TYPES, size=count, p=[0.58, 0.25, 0.04, 0.13])

        account_age_days[mask] = ages
        true_return_propensity[mask] = base_prop
        return_rate[mask] = np.round(rr, 3)
        order_value[mask] = np.round(np.clip(ov, 25.0, 750.0), 2)
        payment_type[mask] = pay

    # Realistic fraud log-odds driven by return_rate, low account_age_days,
    # high order_value, and risky payment patterns (especially COD + high value).
    # For New_Shopper, part of observed return_rate is cold-start noise, so latent
    # risk blends true_return_propensity and observed return_rate.
    is_new = customer_groups == "New_Shopper"
    effective_return_signal = np.where(
        is_new,
        0.55 * true_return_propensity + 0.45 * return_rate,
        return_rate,
    )

    is_cod = (payment_type == "cod").astype(float)
    is_wallet = (payment_type == "wallet").astype(float)
    low_age_risk = np.exp(-account_age_days / 75.0)
    high_value_risk = (order_value - 200.0) / 250.0
    cod_high_val_interaction = is_cod * np.maximum(0.0, (order_value - 250.0) / 300.0)

    logits = (
        -3.80
        + 2.45 * effective_return_signal
        + 1.05 * low_age_risk
        + 0.70 * high_value_risk
        + 0.95 * is_cod
        + 0.30 * is_wallet
        + 0.85 * cod_high_val_interaction
        - 0.55 * is_new.astype(float)
    )

    fraud_probs = _sigmoid(logits)
    fraud = (np.random.rand(n_records) < fraud_probs).astype(int)

    df = pd.DataFrame(
        {
            "order_id": order_ids,
            "customer_group": customer_groups,
            "order_value": order_value,
            "account_age_days": account_age_days,
            "return_rate": return_rate,
            "payment_type": payment_type,
            "fraud": fraud,
        }
    )
    return df


def print_summary(df: pd.DataFrame) -> None:
    total_rows = len(df)
    overall_fraud_pct = df["fraud"].mean() * 100.0

    print("=== Synthetic E-Commerce Orders & Returns Summary ===")
    print(f"Total rows: {total_rows:,}")
    print(f"Overall fraud rate: {overall_fraud_pct:.2f}% ({int(df['fraud'].sum())} / {total_rows})")
    print("\nBreakdown by customer_group:")

    summary = (
        df.groupby("customer_group", observed=False)
        .agg(
            count=("order_id", "count"),
            fraud_rate_pct=("fraud", lambda s: s.mean() * 100.0),
            avg_return_rate=("return_rate", "mean"),
            avg_account_age_days=("account_age_days", "mean"),
        )
        .reindex(CUSTOMER_GROUPS)
    )
    summary["fraud_rate_pct"] = summary["fraud_rate_pct"].round(2)
    summary["avg_return_rate"] = summary["avg_return_rate"].round(3)
    summary["avg_account_age_days"] = summary["avg_account_age_days"].round(1)

    print(summary.to_string())


def main() -> None:
    os.makedirs("data", exist_ok=True)
    df = generate_orders_data(N_RECORDS)
    output_path = os.path.join("data", "orders_returns.csv")
    df.to_csv(output_path, index=False)
    print_summary(df)
    print(f"\nSaved dataset to {output_path}")


if __name__ == "__main__":
    main()
