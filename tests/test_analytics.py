"""Automated tests for analytics.py and app.py."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from analytics import (
    DataValidationError,
    ScenarioParams,
    compute_breakdown,
    compute_kpis,
    compute_waterfall_data,
    generate_management_insights,
    goal_seek,
    simulate_scenario,
    validate_and_clean_df,
)


def _make_sample_df() -> pd.DataFrame:
    """Create a small, valid, in-memory order dataset for testing."""
    return pd.DataFrame(
        [
            {
                "Order_ID": "T001",
                "Order_Date": "2026-01-05",
                "Order_Hour": 10,
                "City": "Bangalore",
                "Category": "Gadgets",
                "Product": "Widget A",
                "Sales_Channel": "App",
                "Campaign": "SpringPromo",
                "Units": 2,
                "List_Price_INR": 1000,
                "Discount_Pct": 10.0,
                "Gross_Sales_INR": 2000,
                "Net_Sales_INR": 1800.0,
                "Unit_Cost_INR": 500.0,
                "Delivery_Cost_INR": 80.0,
                "Return_Handling_Cost_INR": 0.0,
                "Delivery_Distance_km": 4.0,
                "Promised_Delivery_Hours": 24,
                "Actual_Delivery_Hours": 20.0,
                "Returned": "No",
                "Return_Reason": None,
                "Customer_Rating": 4.5,
                "Contribution_Profit_INR": 720.0,  # 1800 - 1000 - 80
            },
            {
                "Order_ID": "T002",
                "Order_Date": "2026-01-06",
                "Order_Hour": 14,
                "City": "Jaipur",
                "Category": "Apparel",
                "Product": "Jacket Z",
                "Sales_Channel": "Website",
                "Campaign": "ClearanceX",
                "Units": 1,
                "List_Price_INR": 1500,
                "Discount_Pct": 40.0,
                "Gross_Sales_INR": 1500,
                "Net_Sales_INR": 900.0,
                "Unit_Cost_INR": 600.0,
                "Delivery_Cost_INR": 70.0,
                "Return_Handling_Cost_INR": 90.0,
                "Delivery_Distance_km": 6.0,
                "Promised_Delivery_Hours": 24,
                "Actual_Delivery_Hours": 36.0,
                "Returned": "Yes",
                "Return_Reason": "Size/Fit",
                "Customer_Rating": 2.0,
                "Contribution_Profit_INR": -760.0,  # -600 - 70 - 90
            },
        ]
    )


def test_validation_and_cleaning_in_memory():
    raw = _make_sample_df()
    cleaned, report = validate_and_clean_df(raw)
    assert report.cleaned_rows == 2
    assert report.city_aliases_standardized == 1
    assert "Bengaluru" in cleaned["City"].values
    assert "Bangalore" not in cleaned["City"].values
    assert report.max_profit_reconciliation_diff < 1e-9


def test_validation_missing_column_error():
    raw = _make_sample_df().drop(columns=["Net_Sales_INR"])
    with pytest.raises(DataValidationError, match="Net_Sales_INR"):
        validate_and_clean_df(raw)


def test_validation_empty_csv_error():
    with pytest.raises(DataValidationError, match="no rows"):
        validate_and_clean_df(pd.DataFrame())


def test_validation_bad_numeric_error():
    raw = _make_sample_df()
    raw["Net_Sales_INR"] = raw["Net_Sales_INR"].astype(object)
    raw.loc[0, "Net_Sales_INR"] = "not-a-number"
    with pytest.raises(DataValidationError, match="Net_Sales_INR"):
        validate_and_clean_df(raw)


def test_baseline_scenario_reproduces_actuals():
    cleaned, _ = validate_and_clean_df(_make_sample_df())
    kpis = compute_kpis(cleaned)
    base_sim = simulate_scenario(cleaned, ScenarioParams())
    assert base_sim["contribution_profit"] == pytest.approx(kpis["contribution_profit"], abs=1e-9)
    assert base_sim["net_sales"] == pytest.approx(kpis["net_sales"], abs=1e-9)
    assert base_sim["realized_revenue"] == pytest.approx(kpis["realized_revenue"], abs=1e-9)
    assert base_sim["return_rate_pct"] == pytest.approx(kpis["return_rate_pct"], abs=1e-9)


def test_what_if_no_double_counting():
    cleaned, _ = validate_and_clean_df(_make_sample_df())
    # If return rate is reduced by 100%, T002 is no longer returned and realizes Net_Sales_INR
    sim = simulate_scenario(cleaned, ScenarioParams(return_rate_reduction_pct=100.0))
    # T001 profit = 720; T002 profit becomes 900 - 600 - 70 = 230; total = 950
    assert sim["contribution_profit"] == pytest.approx(950.0, abs=1e-6)
    assert sim["return_rate_pct"] == pytest.approx(0.0, abs=1e-9)


def test_goal_seek_states():
    cleaned, _ = validate_and_clean_df(_make_sample_df())
    base_profit = compute_kpis(cleaned)["contribution_profit"]  # -40

    # 1. Already met
    gs_met = goal_seek(
        cleaned,
        "contribution_profit",
        base_profit - 10,
        {"discount_reduction_pp": 10.0, "return_rate_reduction_pct": 20.0},
    )
    assert gs_met["status"] == "already_met"

    # 2. Feasible
    gs_feas = goal_seek(
        cleaned,
        "contribution_profit",
        200.0,
        {
            "discount_reduction_pp": 10.0,
            "return_rate_reduction_pct": 50.0,
            "delivery_cost_reduction_pct": 10.0,
            "cogs_reduction_pct": 10.0,
        },
    )
    assert gs_feas["status"] == "feasible"
    assert gs_feas["result"]["contribution_profit"] >= 200.0 - 1e-2

    # 3. Proven unattainable
    gs_unatt = goal_seek(
        cleaned,
        "contribution_profit",
        50000.0,
        {"discount_reduction_pp": 5.0, "return_rate_reduction_pct": 10.0},
    )
    assert gs_unatt["status"] == "unattainable"
    assert "Proven unattainable" in gs_unatt["message"]


def test_dynamic_insights_not_hardcoded():
    cleaned, _ = validate_and_clean_df(_make_sample_df())
    insights = generate_management_insights(cleaned)
    joined = " ".join(i["detail"] for i in insights)
    assert "ClearanceX" in joined
    assert "SpringPromo" in joined
    assert "Jaipur" in joined


def test_empty_filtered_dataframe_handling():
    cleaned, _ = validate_and_clean_df(_make_sample_df())
    empty = cleaned.iloc[0:0]
    assert compute_kpis(empty)["orders"] == 0
    assert compute_breakdown(empty, "City").empty
    assert len(generate_management_insights(empty)) == 1
    assert goal_seek(empty, "contribution_profit", 100.0, {})["status"] == "unattainable"


def test_real_orders_csv_reconciliation():
    csv_path = Path("orders.csv")
    if not csv_path.exists():
        pytest.skip("Local orders.csv not present")
    raw = pd.read_csv(csv_path)
    cleaned, report = validate_and_clean_df(raw)
    assert report.cleaned_rows == 30000
    assert report.max_profit_reconciliation_diff < 1e-9
    wf = compute_waterfall_data(cleaned)
    assert wf.loc[wf["Stage"] == "Contribution Profit", "Amount_INR"].iloc[0] == pytest.approx(
        cleaned["Contribution_Profit_INR"].sum(), abs=1e-6
    )


def test_streamlit_app_renders_without_upload():
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path)
    at.run()
    assert not at.exception
    assert any("Public Classroom Application Notice" in info.value for info in at.info)
