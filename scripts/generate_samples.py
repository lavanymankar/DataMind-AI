"""Generate realistic business sample datasets for DataMind AI."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)


def generate_saas_revenue_dataset() -> Path:
    rng = np.random.default_rng(42)
    n = 240
    dates = pd.date_range("2025-01-01", periods=n, freq="2D")
    regions = rng.choice(["North America", "Europe", "APAC", "LATAM"], size=n, p=[0.4, 0.28, 0.2, 0.12])
    channels = rng.choice(["Organic", "Paid Search", "Partner", "Outbound"], size=n, p=[0.3, 0.35, 0.15, 0.2])
    products = rng.choice(["Enterprise Suite", "Growth Pro", "Starter Cloud"], size=n, p=[0.35, 0.4, 0.25])

    marketing_spend = rng.normal(4200, 1100, size=n).clip(800, 9500)
    discount_pct = rng.uniform(0.0, 28.0, size=n)
    support_tickets = rng.poisson(3.2, size=n)

    region_lift = np.where(regions == "North America", 4500, np.where(regions == "Europe", 3200, np.where(regions == "APAC", 2100, 900)))
    product_base = np.where(products == "Enterprise Suite", 14000, np.where(products == "Growth Pro", 7800, 3200))

    revenue = (
        product_base
        + region_lift
        + 2.4 * marketing_spend
        - 190.0 * discount_pct
        - 320.0 * support_tickets
        + rng.normal(0, 1200, size=n)
    ).clip(900, None)

    df = pd.DataFrame(
        {
            "transaction_id": [f"TXN-{1000 + i}" for i in range(n)],
            "order_date": dates.strftime("%Y-%m-%d"),
            "region": regions,
            "acquisition_channel": channels,
            "product_tier": products,
            "marketing_spend": np.round(marketing_spend, 2),
            "discount_pct": np.round(discount_pct, 2),
            "support_tickets": support_tickets,
            "revenue": np.round(revenue, 2),
        }
    )

    # Inject realistic data quality defects & anomalies for DataMind AI to uncover
    df.loc[5, "revenue"] = 68500.0  # extreme spike anomaly
    df.loc[44, "revenue"] = 72100.0  # extreme spike anomaly
    df.loc[110, "marketing_spend"] = 18500.0  # spend anomaly
    df.loc[[12, 57, 98, 145], "marketing_spend"] = np.nan
    df.loc[[19, 84, 175], "region"] = np.nan
    df.loc[25, "region"] = "north america "  # inconsistent casing/whitespace
    df.loc[63, "region"] = "EUROPE"
    # Duplicate 3 records
    df = pd.concat([df, df.iloc[[10, 20, 30]]], ignore_index=True)

    out = SAMPLE_DIR / "saas_revenue_operations.csv"
    df.to_csv(out, index=False)
    return out


def generate_customer_churn_dataset() -> Path:
    rng = np.random.default_rng(7)
    n = 260
    tenure_months = rng.integers(1, 60, size=n)
    monthly_charges = rng.normal(78, 24, size=n).clip(20, 160)
    contract_type = rng.choice(["Month-to-Month", "One Year", "Two Year"], size=n, p=[0.5, 0.28, 0.22])
    support_calls = rng.poisson(2.1, size=n)
    usage_hours = rng.normal(28, 10, size=n).clip(2, 65)

    logit = (
        -0.9
        - 0.055 * tenure_months
        + 0.025 * monthly_charges
        + 0.45 * support_calls
        - 0.04 * usage_hours
        + np.where(contract_type == "Month-to-Month", 1.35, -0.6)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.random(n) < prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{5000 + i}" for i in range(n)],
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "monthly_charges": np.round(monthly_charges, 2),
            "weekly_usage_hours": np.round(usage_hours, 1),
            "support_calls": support_calls,
            "churn": churn,
        }
    )
    df.loc[[8, 33, 91, 129, 201], "weekly_usage_hours"] = np.nan
    df.loc[15, "monthly_charges"] = 295.0  # outlier
    df.loc[88, "contract_type"] = "month-to-month "

    out = SAMPLE_DIR / "customer_churn_telemetry.csv"
    df.to_csv(out, index=False)
    return out


if __name__ == "__main__":
    p1 = generate_saas_revenue_dataset()
    p2 = generate_customer_churn_dataset()
    print(f"Generated samples: {p1.name}, {p2.name}")
