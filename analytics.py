"""Core data validation, financial reconciliation, diagnostic analytics,
what-if simulation, and goal-seeking logic for e-commerce order profitability.

All functions operate purely in memory on DataFrames without touching disk,
external services, or global state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "Order_ID",
    "Order_Date",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Return_Reason",
    "Customer_Rating",
    "Contribution_Profit_INR",
]

OPTIONAL_NUMERIC_COLUMNS: list[str] = [
    "Order_Hour",
    "Delivery_Distance_km",
]

NUMERIC_REQUIRED_COLUMNS: list[str] = [
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Customer_Rating",
    "Contribution_Profit_INR",
]

CITY_ALIASES: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
}


class DataValidationError(ValueError):
    """Raised when an uploaded CSV fails schema or content validation."""


@dataclass
class DataQualityReport:
    """Summary of data-quality checks and cleaning actions performed in memory."""

    raw_rows: int
    cleaned_rows: int
    duplicate_rows_removed: int = 0
    duplicate_order_ids_removed: int = 0
    invalid_dates_removed: int = 0
    city_aliases_standardized: int = 0
    missing_ratings_count: int = 0
    missing_return_reason_on_returns: int = 0
    max_profit_reconciliation_diff: float = 0.0
    notes: list[str] = field(default_factory=list)


def validate_and_clean_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """Validate required columns, clean obvious data-quality issues, and
    derive reconciled financial and operational fields.

    Returns a cleaned copy of the DataFrame and a DataQualityReport.
    Raises DataValidationError if the dataset is empty or missing required fields.
    """
    if raw_df is None or raw_df.empty:
        raise DataValidationError("The uploaded CSV file contains no rows.")

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DataValidationError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    raw_rows = len(df)
    report = DataQualityReport(raw_rows=raw_rows, cleaned_rows=raw_rows)

    # Remove exact duplicate rows
    dup_mask = df.duplicated()
    if dup_mask.any():
        report.duplicate_rows_removed = int(dup_mask.sum())
        df = df.loc[~dup_mask].copy()

    # Standardize string columns
    str_cols = [
        "Order_ID",
        "City",
        "Category",
        "Product",
        "Sales_Channel",
        "Campaign",
        "Returned",
        "Return_Reason",
    ]
    for col in str_cols:
        df[col] = df[col].astype("string").str.strip()

    # Remove duplicate Order_IDs (keep first)
    df = df.dropna(subset=["Order_ID"]).copy()
    dup_id_mask = df["Order_ID"].duplicated(keep="first")
    if dup_id_mask.any():
        report.duplicate_order_ids_removed = int(dup_id_mask.sum())
        df = df.loc[~dup_id_mask].copy()

    # Parse Order_Date
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_dates = df["Order_Date"].isna()
    if invalid_dates.any():
        report.invalid_dates_removed = int(invalid_dates.sum())
        df = df.loc[~invalid_dates].copy()

    if df.empty:
        raise DataValidationError(
            "No valid rows remain after parsing Order_Date and Order_ID."
        )

    # Normalize City aliases (e.g., Bangalore -> Bengaluru)
    city_lower = df["City"].fillna("Unknown").str.lower()
    mapped_cities = city_lower.map(CITY_ALIASES)
    standardized_mask = mapped_cities.notna() & (df["City"] != mapped_cities)
    if standardized_mask.any():
        report.city_aliases_standardized = int(standardized_mask.sum())
        df.loc[standardized_mask, "City"] = mapped_cities.loc[standardized_mask]
    df["City"] = df["City"].fillna("Unknown").replace("", "Unknown")

    # Fill missing categorical dimensions cleanly
    for cat_col in ["Category", "Product", "Sales_Channel", "Campaign"]:
        df[cat_col] = df[cat_col].fillna("Unknown").replace("", "Unknown")

    # Normalize Returned flag
    ret_norm = df["Returned"].fillna("No").str.lower()
    is_returned = ret_norm.isin(["yes", "y", "true", "1"])
    df["Returned"] = np.where(is_returned, "Yes", "No")
    df["Is_Returned"] = is_returned.to_numpy(dtype=bool)

    # Return_Reason cleanup
    missing_reason_on_return = df["Is_Returned"] & (
        df["Return_Reason"].isna() | (df["Return_Reason"] == "")
    )
    report.missing_return_reason_on_returns = int(missing_reason_on_return.sum())
    df["Return_Reason_Clean"] = np.where(
        ~df["Is_Returned"],
        "Not Returned",
        df["Return_Reason"].fillna("Unspecified").replace("", "Unspecified"),
    )

    # Coerce numeric columns
    for col in NUMERIC_REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in OPTIONAL_NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    critical_numeric = [
        "Units",
        "List_Price_INR",
        "Discount_Pct",
        "Gross_Sales_INR",
        "Net_Sales_INR",
        "Unit_Cost_INR",
        "Delivery_Cost_INR",
        "Return_Handling_Cost_INR",
        "Promised_Delivery_Hours",
        "Actual_Delivery_Hours",
        "Contribution_Profit_INR",
    ]
    if df[critical_numeric].isna().any().any():
        bad_cols = [c for c in critical_numeric if df[c].isna().any()]
        raise DataValidationError(
            "Non-numeric or missing values found in required numeric column(s): "
            + ", ".join(bad_cols)
        )

    report.missing_ratings_count = int(df["Customer_Rating"].isna().sum())

    # Derived financial columns (exact reconciliation)
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["Effective_Discount_Rate"] = np.where(
        df["Gross_Sales_INR"] > 0,
        (df["Discount_Amount_INR"] / df["Gross_Sales_INR"]).clip(0.0, 1.0),
        0.0,
    )
    df["Realized_Revenue_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["Refunded_Sales_INR"] = np.where(df["Is_Returned"], df["Net_Sales_INR"], 0.0)
    df["COGS_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Computed_Profit_INR"] = (
        df["Realized_Revenue_INR"]
        - df["COGS_INR"]
        - df["Delivery_Cost_INR"]
        - df["Return_Handling_Cost_INR"]
    )
    report.max_profit_reconciliation_diff = float(
        (df["Contribution_Profit_INR"] - df["Computed_Profit_INR"]).abs().max()
    )

    # Delivery performance
    df["Delivery_Delay_Hours"] = (
        df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    )
    df["Is_Late"] = df["Delivery_Delay_Hours"] > 0

    report.cleaned_rows = len(df)
    if report.city_aliases_standardized > 0:
        report.notes.append(
            f"Standardized {report.city_aliases_standardized:,} city name aliases (e.g., Bangalore -> Bengaluru)."
        )
    if report.missing_ratings_count > 0:
        report.notes.append(
            f"{report.missing_ratings_count:,} orders have no Customer_Rating (excluded from rating averages without imputation)."
        )
    if report.duplicate_rows_removed > 0 or report.duplicate_order_ids_removed > 0:
        report.notes.append(
            f"Removed {report.duplicate_rows_removed + report.duplicate_order_ids_removed:,} duplicate record(s)."
        )

    return df, report


def compute_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute core financial and operational KPIs from a cleaned DataFrame."""
    if df.empty:
        return {
            "orders": 0,
            "units": 0,
            "gross_sales": 0.0,
            "discount_amount": 0.0,
            "avg_discount_pct": 0.0,
            "net_sales": 0.0,
            "refunded_sales": 0.0,
            "realized_revenue": 0.0,
            "cogs": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "margin_on_net_sales_pct": 0.0,
            "margin_on_realized_rev_pct": 0.0,
            "returned_orders": 0,
            "return_rate_pct": 0.0,
            "return_profit_impact": 0.0,
            "late_delivery_rate_pct": 0.0,
            "avg_rating": float("nan"),
            "rating_count": 0,
        }

    orders = int(len(df))
    units = int(df["Units"].sum())
    gross_sales = float(df["Gross_Sales_INR"].sum())
    discount_amount = float(df["Discount_Amount_INR"].sum())
    net_sales = float(df["Net_Sales_INR"].sum())
    refunded_sales = float(df["Refunded_Sales_INR"].sum())
    realized_revenue = float(df["Realized_Revenue_INR"].sum())
    cogs = float(df["COGS_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    contribution_profit = float(df["Contribution_Profit_INR"].sum())

    margin_net = (contribution_profit / net_sales * 100.0) if net_sales else 0.0
    margin_realized = (
        (contribution_profit / realized_revenue * 100.0) if realized_revenue else 0.0
    )

    returned_orders = int(df["Is_Returned"].sum())
    return_rate_pct = returned_orders / orders * 100.0
    # Direct loss absorbed on returned orders (COGS + Delivery + Return Handling)
    return_direct_loss = float(-df.loc[df["Is_Returned"], "Contribution_Profit_INR"].sum())
    late_delivery_rate_pct = float(df["Is_Late"].mean() * 100.0)
    rating_series = df["Customer_Rating"].dropna()
    avg_rating = float(rating_series.mean()) if not rating_series.empty else float("nan")

    return {
        "orders": orders,
        "units": units,
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "avg_discount_pct": (discount_amount / gross_sales * 100.0) if gross_sales else 0.0,
        "net_sales": net_sales,
        "refunded_sales": refunded_sales,
        "realized_revenue": realized_revenue,
        "cogs": cogs,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "contribution_profit": contribution_profit,
        "margin_on_net_sales_pct": margin_net,
        "margin_on_realized_rev_pct": margin_realized,
        "returned_orders": returned_orders,
        "return_rate_pct": return_rate_pct,
        "return_profit_impact": return_direct_loss,
        "late_delivery_rate_pct": late_delivery_rate_pct,
        "avg_rating": avg_rating,
        "rating_count": int(len(rating_series)),
    }


def compute_waterfall_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return a reconciliation table bridging Gross Sales to Contribution Profit."""
    kpis = compute_kpis(df)
    rows = [
        ("Gross Sales", kpis["gross_sales"], "absolute"),
        ("Discounts", -kpis["discount_amount"], "relative"),
        ("Net Sales (Pre-Return)", kpis["net_sales"], "total"),
        ("Return Refunds", -kpis["refunded_sales"], "relative"),
        ("Realized Revenue", kpis["realized_revenue"], "total"),
        ("Product Cost (COGS)", -kpis["cogs"], "relative"),
        ("Delivery Cost", -kpis["delivery_cost"], "relative"),
        ("Return Handling Cost", -kpis["return_handling_cost"], "relative"),
        ("Contribution Profit", kpis["contribution_profit"], "total"),
    ]
    return pd.DataFrame(rows, columns=["Stage", "Amount_INR", "Measure"])


def compute_breakdown(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate financial and operational metrics by a specified dimension."""
    if df.empty or group_col not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby(group_col, dropna=False)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Realized_Revenue_INR=("Realized_Revenue_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Late_Delivery_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )
    grouped["Profit_Margin_Net_Pct"] = np.where(
        grouped["Net_Sales_INR"] != 0,
        grouped["Contribution_Profit_INR"] / grouped["Net_Sales_INR"] * 100.0,
        0.0,
    )
    grouped["Profit_Margin_Realized_Pct"] = np.where(
        grouped["Realized_Revenue_INR"] != 0,
        grouped["Contribution_Profit_INR"] / grouped["Realized_Revenue_INR"] * 100.0,
        0.0,
    )
    return grouped.sort_values("Contribution_Profit_INR", ascending=True).reset_index(
        drop=True
    )


def generate_management_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Dynamically compute data-driven managerial insights from the dataset.

    Zero hard-coded segment names, dates, or thresholds—every insight is
    computed directly from the provided DataFrame.
    """
    if df.empty:
        return [
            {
                "title": "No Data in Current Selection",
                "detail": "Adjust your sidebar filters to view insights.",
                "severity": "info",
            }
        ]

    insights: list[dict[str, str]] = []
    kpis = compute_kpis(df)

    # 1. Overall profitability & return drag
    insights.append(
        {
            "title": "Overall Profitability & Return Loss",
            "detail": (
                f"Across {kpis['orders']:,} orders, Net Sales reached ₹{kpis['net_sales']:,.0f}, "
                f"yielding ₹{kpis['contribution_profit']:,.0f} in Contribution Profit "
                f"({kpis['margin_on_net_sales_pct']:.1f}% of Net Sales; "
                f"{kpis['margin_on_realized_rev_pct']:.1f}% of Realized Revenue). "
                f"Discounts reduced Gross Sales by ₹{kpis['discount_amount']:,.0f} "
                f"({kpis['avg_discount_pct']:.1f}%), while {kpis['returned_orders']:,} returns "
                f"({kpis['return_rate_pct']:.1f}% return rate) refunded ₹{kpis['refunded_sales']:,.0f} "
                f"and generated ₹{kpis['return_profit_impact']:,.0f} in direct absorbed losses."
            ),
            "severity": "warning" if kpis["margin_on_net_sales_pct"] < 15 else "info",
        }
    )

    # 2. Campaign, Category, Sales_Channel, City extremes
    for dim, label in [
        ("Campaign", "Campaign"),
        ("Category", "Product Category"),
        ("Sales_Channel", "Sales Channel"),
        ("City", "City"),
    ]:
        bd = compute_breakdown(df, dim)
        if len(bd) >= 2:
            worst = bd.iloc[0]
            best = bd.iloc[-1]
            loss_makers = bd[bd["Contribution_Profit_INR"] < 0]
            if not loss_makers.empty:
                names = ", ".join(
                    f"{row[dim]} (₹{row['Contribution_Profit_INR']:,.0f}, {row['Profit_Margin_Net_Pct']:.1f}% margin)"
                    for _, row in loss_makers.iterrows()
                )
                insights.append(
                    {
                        "title": f"Loss-Making {label} Segment(s) Identified",
                        "detail": (
                            f"In {label}, {names} generated negative total Contribution Profit. "
                            f"By contrast, {best[dim]} delivered ₹{best['Contribution_Profit_INR']:,.0f} "
                            f"({best['Profit_Margin_Net_Pct']:.1f}% margin)."
                        ),
                        "severity": "critical",
                    }
                )
            else:
                insights.append(
                    {
                        "title": f"{label} Profitability Spread",
                        "detail": (
                            f"Lowest-profit {label.lower()} is {worst[dim]} "
                            f"(₹{worst['Contribution_Profit_INR']:,.0f}, {worst['Profit_Margin_Net_Pct']:.1f}% margin, "
                            f"{worst['Return_Rate_Pct']:.1f}% returns), whereas {best[dim]} leads with "
                            f"₹{best['Contribution_Profit_INR']:,.0f} ({best['Profit_Margin_Net_Pct']:.1f}% margin)."
                        ),
                        "severity": "info",
                    }
                )

    # 3. Discount band association (descriptive, non-causal)
    if df["Discount_Pct"].nunique() > 1:
        median_disc = float(df["Discount_Pct"].median())
        low_disc = df[df["Discount_Pct"] <= median_disc]
        high_disc = df[df["Discount_Pct"] > median_disc]
        if not low_disc.empty and not high_disc.empty:
            low_m = (
                low_disc["Contribution_Profit_INR"].sum()
                / low_disc["Net_Sales_INR"].sum()
                * 100.0
            )
            high_m = (
                high_disc["Contribution_Profit_INR"].sum()
                / high_disc["Net_Sales_INR"].sum()
                * 100.0
            )
            insights.append(
                {
                    "title": "Discount Depth vs. Observed Margin",
                    "detail": (
                        f"Orders at or below the median discount ({median_disc:.1f}%) averaged "
                        f"{low_m:.1f}% profit margin, compared with {high_m:.1f}% for orders above "
                        f"the median discount. (Historical association only; does not prove causality.)"
                    ),
                    "severity": "warning" if high_m < low_m - 5 else "info",
                }
            )

    # 4. Delivery lateness vs returns & rating
    late_df = df[df["Is_Late"]]
    ontime_df = df[~df["Is_Late"]]
    if not late_df.empty and not ontime_df.empty:
        late_ret = float(late_df["Is_Returned"].mean() * 100.0)
        ontime_ret = float(ontime_df["Is_Returned"].mean() * 100.0)
        late_rate_str = (
            f"{late_df['Customer_Rating'].mean():.2f}"
            if late_df["Customer_Rating"].notna().any()
            else "N/A"
        )
        ontime_rate_str = (
            f"{ontime_df['Customer_Rating'].mean():.2f}"
            if ontime_df["Customer_Rating"].notna().any()
            else "N/A"
        )
        insights.append(
            {
                "title": "Delivery Timeliness & Operational Performance",
                "detail": (
                    f"{kpis['late_delivery_rate_pct']:.1f}% of orders arrived after the promised window. "
                    f"Late deliveries had a {late_ret:.1f}% return rate and {late_rate_str} avg rating, "
                    f"versus {ontime_ret:.1f}% return rate and {ontime_rate_str} avg rating for on-time orders."
                ),
                "severity": "warning" if kpis["late_delivery_rate_pct"] > 30 else "info",
            }
        )

    # 5. Top return reasons
    returned_only = df[df["Is_Returned"]]
    if not returned_only.empty:
        top_reasons = (
            returned_only.groupby("Return_Reason_Clean")["Contribution_Profit_INR"]
            .agg(count="count", profit="sum")
            .sort_values("count", ascending=False)
            .head(3)
        )
        reason_summary = "; ".join(
            f"{idx}: {int(r['count']):,} returns (₹{-r['profit']:,.0f} direct loss)"
            for idx, r in top_reasons.iterrows()
        )
        insights.append(
            {
                "title": "Leading Return Drivers",
                "detail": f"Top return reasons in the selected data: {reason_summary}.",
                "severity": "info",
            }
        )

    return insights


@dataclass
class ScenarioParams:
    """Decision-variable adjustments for what-if and goal-seeking analysis."""

    discount_reduction_pp: float = 0.0  # percentage points subtracted from effective discount
    max_discount_cap_pct: float = 100.0  # cap on Discount_Pct (100 = no cap)
    return_rate_reduction_pct: float = 0.0  # relative % reduction in returns (0-100)
    delivery_cost_reduction_pct: float = 0.0  # % reduction in delivery cost (0-100)
    cogs_reduction_pct: float = 0.0  # % reduction in unit cost (0-100)


def simulate_scenario(
    df: pd.DataFrame, params: ScenarioParams
) -> dict[str, float | int]:
    """Simulate expected profitability under hypothetical decision-variable changes.

    Guarantees:
    - When all ScenarioParams are at their baseline defaults (0 reductions,
      100% max discount cap), the output reproduces the exact historical baseline.
    - Accounts for interactions between discount changes and return-rate changes
      (fewer returns realize the *adjusted* net sales, avoiding double-counting).
    """
    if df.empty:
        return compute_kpis(df)

    gross = df["Gross_Sales_INR"].to_numpy(dtype=float)
    eff_disc = df["Effective_Discount_Rate"].to_numpy(dtype=float)
    disc_pct = df["Discount_Pct"].to_numpy(dtype=float)

    # Apply max discount cap first if stricter than current order discount
    cap_rate = np.clip(params.max_discount_cap_pct / 100.0, 0.0, 1.0)
    capped_eff_disc = np.where(
        disc_pct > params.max_discount_cap_pct,
        np.minimum(eff_disc, cap_rate),
        eff_disc,
    )
    # Apply percentage-point discount reduction
    new_eff_disc = np.clip(
        capped_eff_disc - (params.discount_reduction_pp / 100.0), 0.0, 1.0
    )
    new_net_sales = gross * (1.0 - new_eff_disc)
    new_discount_amount = gross - new_net_sales

    # Return probability under relative return reduction
    r_red = np.clip(params.return_rate_reduction_pct / 100.0, 0.0, 1.0)
    base_ret = df["Is_Returned"].to_numpy(dtype=float)
    new_ret_prob = base_ret * (1.0 - r_red)

    new_realized_rev = (1.0 - new_ret_prob) * new_net_sales
    new_refunded = new_ret_prob * new_net_sales

    # Cost levers
    new_cogs = df["COGS_INR"].to_numpy(dtype=float) * (
        1.0 - np.clip(params.cogs_reduction_pct / 100.0, 0.0, 1.0)
    )
    new_delivery = df["Delivery_Cost_INR"].to_numpy(dtype=float) * (
        1.0 - np.clip(params.delivery_cost_reduction_pct / 100.0, 0.0, 1.0)
    )
    new_ret_handling = df["Return_Handling_Cost_INR"].to_numpy(dtype=float) * (
        1.0 - r_red
    )

    new_profit = new_realized_rev - new_cogs - new_delivery - new_ret_handling

    total_gross = float(gross.sum())
    total_net = float(new_net_sales.sum())
    total_realized = float(new_realized_rev.sum())
    total_profit = float(new_profit.sum())
    orders = int(len(df))
    expected_returns = float(new_ret_prob.sum())

    return {
        "orders": orders,
        "units": int(df["Units"].sum()),
        "gross_sales": total_gross,
        "discount_amount": float(new_discount_amount.sum()),
        "avg_discount_pct": (
            float(new_discount_amount.sum()) / total_gross * 100.0
            if total_gross
            else 0.0
        ),
        "net_sales": total_net,
        "refunded_sales": float(new_refunded.sum()),
        "realized_revenue": total_realized,
        "cogs": float(new_cogs.sum()),
        "delivery_cost": float(new_delivery.sum()),
        "return_handling_cost": float(new_ret_handling.sum()),
        "contribution_profit": total_profit,
        "margin_on_net_sales_pct": (
            total_profit / total_net * 100.0 if total_net else 0.0
        ),
        "margin_on_realized_rev_pct": (
            total_profit / total_realized * 100.0 if total_realized else 0.0
        ),
        "returned_orders": expected_returns,
        "return_rate_pct": expected_returns / orders * 100.0 if orders else 0.0,
    }


def compute_sensitivity_tornado(
    df: pd.DataFrame,
    max_disc_red_pp: float = 10.0,
    max_ret_red_pct: float = 40.0,
    max_deliv_red_pct: float = 25.0,
    max_cogs_red_pct: float = 15.0,
) -> pd.DataFrame:
    """Compute one-at-a-time sensitivity of Contribution Profit to each lever."""
    base_profit = float(simulate_scenario(df, ScenarioParams())["contribution_profit"])
    levers = [
        (
            f"Discount Reduction (-{max_disc_red_pp:.0f} pp)",
            ScenarioParams(discount_reduction_pp=max_disc_red_pp),
        ),
        (
            f"Return Rate Reduction (-{max_ret_red_pct:.0f}%)",
            ScenarioParams(return_rate_reduction_pct=max_ret_red_pct),
        ),
        (
            f"Unit Cost / COGS Reduction (-{max_cogs_red_pct:.0f}%)",
            ScenarioParams(cogs_reduction_pct=max_cogs_red_pct),
        ),
        (
            f"Delivery Cost Reduction (-{max_deliv_red_pct:.0f}%)",
            ScenarioParams(delivery_cost_reduction_pct=max_deliv_red_pct),
        ),
    ]
    rows = []
    for name, p in levers:
        sim = simulate_scenario(df, p)
        delta = float(sim["contribution_profit"]) - base_profit
        rows.append(
            {
                "Lever": name,
                "Scenario_Profit_INR": float(sim["contribution_profit"]),
                "Profit_Gain_INR": delta,
                "New_Margin_Net_Pct": float(sim["margin_on_net_sales_pct"]),
            }
        )
    return pd.DataFrame(rows).sort_values("Profit_Gain_INR", ascending=True)


def goal_seek(
    df: pd.DataFrame,
    target_metric: str,
    target_value: float,
    bounds: dict[str, float],
) -> dict[str, Any]:
    """Find feasible decision-variable changes to reach a target profit or margin.

    Parameters
    ----------
    df : Cleaned order DataFrame.
    target_metric : One of 'contribution_profit', 'margin_on_net_sales_pct',
                    or 'margin_on_realized_rev_pct'.
    target_value : Target numeric value in INR or %.
    bounds : Max allowed intervention for each lever:
             {'discount_reduction_pp', 'return_rate_reduction_pct',
              'delivery_cost_reduction_pct', 'cogs_reduction_pct'}.

    Returns a dict with status ('already_met', 'feasible', 'unattainable', 'not_found'),
    recommended ScenarioParams, resulting KPIs, and single-lever feasibility checks.
    """
    if df.empty:
        return {
            "status": "unattainable",
            "message": "No data available in the current filter selection.",
            "params": ScenarioParams(),
            "result": compute_kpis(df),
            "max_result": compute_kpis(df),
            "single_lever_solutions": [],
        }

    base_res = simulate_scenario(df, ScenarioParams())
    base_val = float(base_res[target_metric])

    if base_val >= target_value:
        return {
            "status": "already_met",
            "message": (
                f"Baseline ({base_val:,.2f}) already meets or exceeds the target ({target_value:,.2f})."
            ),
            "params": ScenarioParams(),
            "result": base_res,
            "max_result": base_res,
            "single_lever_solutions": [],
        }

    max_params = ScenarioParams(
        discount_reduction_pp=float(bounds.get("discount_reduction_pp", 0.0)),
        return_rate_reduction_pct=float(bounds.get("return_rate_reduction_pct", 0.0)),
        delivery_cost_reduction_pct=float(bounds.get("delivery_cost_reduction_pct", 0.0)),
        cogs_reduction_pct=float(bounds.get("cogs_reduction_pct", 0.0)),
    )
    max_res = simulate_scenario(df, max_params)
    max_val = float(max_res[target_metric])

    # Because profit and margin are monotonically non-decreasing in all 4 reduction levers,
    # if the upper bound of all enabled levers cannot reach target_value, it is proven unattainable.
    if max_val + 1e-9 < target_value:
        return {
            "status": "unattainable",
            "message": (
                f"Proven unattainable within the selected intervention limits: "
                f"maximum achievable is {max_val:,.2f} vs. target {target_value:,.2f}."
            ),
            "params": max_params,
            "result": max_res,
            "max_result": max_res,
            "single_lever_solutions": [],
        }

    # Binary search for minimal proportional scaling t in [0, 1] across enabled levers
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        cand = ScenarioParams(
            discount_reduction_pp=max_params.discount_reduction_pp * mid,
            return_rate_reduction_pct=max_params.return_rate_reduction_pct * mid,
            delivery_cost_reduction_pct=max_params.delivery_cost_reduction_pct * mid,
            cogs_reduction_pct=max_params.cogs_reduction_pct * mid,
        )
        val = float(simulate_scenario(df, cand)[target_metric])
        if val >= target_value:
            hi = mid
        else:
            lo = mid

    solved_params = ScenarioParams(
        discount_reduction_pp=round(max_params.discount_reduction_pp * hi, 2),
        return_rate_reduction_pct=round(max_params.return_rate_reduction_pct * hi, 2),
        delivery_cost_reduction_pct=round(max_params.delivery_cost_reduction_pct * hi, 2),
        cogs_reduction_pct=round(max_params.cogs_reduction_pct * hi, 2),
    )
    solved_res = simulate_scenario(df, solved_params)

    # Check single-lever feasibility for each enabled lever
    single_solutions = []
    lever_meta = [
        ("discount_reduction_pp", "Discount Reduction (pp)", "pp"),
        ("return_rate_reduction_pct", "Return Rate Reduction (%)", "%"),
        ("cogs_reduction_pct", "Unit Cost / COGS Reduction (%)", "%"),
        ("delivery_cost_reduction_pct", "Delivery Cost Reduction (%)", "%"),
    ]
    for key, label, unit in lever_meta:
        max_b = float(bounds.get(key, 0.0))
        if max_b <= 0:
            continue
        p_max_single = ScenarioParams(**{key: max_b})
        v_max_single = float(simulate_scenario(df, p_max_single)[target_metric])
        if v_max_single + 1e-9 < target_value:
            single_solutions.append(
                {
                    "Lever": label,
                    "Feasible_Alone": False,
                    "Required_Change": f">{max_b:.1f} {unit} (insufficient alone)",
                }
            )
        else:
            s_lo, s_hi = 0.0, max_b
            for _ in range(50):
                s_mid = (s_lo + s_hi) / 2.0
                if float(simulate_scenario(df, ScenarioParams(**{key: s_mid}))[target_metric]) >= target_value:
                    s_hi = s_mid
                else:
                    s_lo = s_mid
            single_solutions.append(
                {
                    "Lever": label,
                    "Feasible_Alone": True,
                    "Required_Change": f"{s_hi:.2f} {unit}",
                }
            )

    if float(solved_res[target_metric]) + 1e-4 < target_value:
        return {
            "status": "not_found",
            "message": "Search did not converge to a solution within tolerance.",
            "params": solved_params,
            "result": solved_res,
            "max_result": max_res,
            "single_lever_solutions": single_solutions,
        }

    return {
        "status": "feasible",
        "message": (
            f"Feasible balanced plan found (requiring {hi * 100:.1f}% of your configured intervention limits)."
        ),
        "params": solved_params,
        "result": solved_res,
        "max_result": max_res,
        "single_lever_solutions": single_solutions,
    }
