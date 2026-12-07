"""Interactive E-Commerce Profitability & Management Decision-Support App."""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    REQUIRED_COLUMNS,
    DataValidationError,
    ScenarioParams,
    compute_breakdown,
    compute_kpis,
    compute_sensitivity_tornado,
    compute_waterfall_data,
    generate_management_insights,
    goal_seek,
    simulate_scenario,
    validate_and_clean_df,
)

st.set_page_config(
    page_title="Profitability Decision Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROFIT_GREEN = "#4ADE80"
PROFIT_GREEN_DARK = "#16A34A"
LOSS_RED = "#F87171"
LOSS_RED_DARK = "#DC2626"
ACCENT_LAVENDER = "#C4B5FD"
ACCENT_GOLD = "#FDE047"
WARN_AMBER = "#FBBF24"

# ----------------------------------------------------------------------
# Dark Bento-Grid Aesthetics (Inspired by Reference Dashboard)
# ----------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0A0B0E;
        color: #F3F4F6;
    }
    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 2.5rem;
        max-width: 1360px;
    }
    section[data-testid="stSidebar"] {
        background-color: #101116;
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }

    /* Top Bento Header Bar */
    .bento-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: radial-gradient(circle at top left, rgba(196, 181, 253, 0.14), rgba(20, 21, 27, 0.96) 55%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 1.15rem 1.5rem;
        margin-bottom: 1rem;
    }
    .brand-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #FFFFFF;
        margin: 0;
    }
    .brand-sub {
        font-size: 0.90rem;
        color: #9CA3AF;
        margin: 0.2rem 0 0 0;
    }

    /* Pill Navigation Tabs (White Active Pill) */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #14151B;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 999px;
        padding: 0.3rem;
        gap: 0.3rem;
        width: fit-content;
        margin-bottom: 1.1rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 999px !important;
        padding: 0.48rem 1.15rem !important;
        font-weight: 600;
        font-size: 0.88rem;
        color: #9CA3AF !important;
        background-color: transparent !important;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #0A0B0E !important;
        box-shadow: 0 2px 10px rgba(255, 255, 255, 0.12);
    }
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Bento Cards & KPIs */
    .bento-card {
        background: linear-gradient(180deg, #161821 0%, #13141A 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 1.15rem 1.25rem;
        height: 100%;
        transition: transform 0.16s ease, border-color 0.16s ease;
    }
    .bento-card:hover {
        transform: translateY(-2px);
        border-color: rgba(196, 181, 253, 0.28);
    }
    .bento-card-profit {
        background: radial-gradient(circle at top right, rgba(74, 222, 128, 0.10), #14151B 65%);
        border-color: rgba(74, 222, 128, 0.22);
    }
    .bento-card-loss {
        background: radial-gradient(circle at top right, rgba(248, 113, 113, 0.12), #14151B 65%);
        border-color: rgba(248, 113, 113, 0.25);
    }
    .bento-header-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.65rem;
    }
    .bento-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #9CA3AF;
        letter-spacing: 0.02em;
    }
    .bento-icon-btn {
        width: 28px;
        height: 28px;
        border-radius: 999px;
        border: 1px solid rgba(255, 255, 255, 0.10);
        background: rgba(255, 255, 255, 0.04);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.82rem;
    }
    .bento-value-row {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        flex-wrap: wrap;
        margin-bottom: 0.35rem;
    }
    .bento-value {
        font-size: 1.72rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .val-green { color: #4ADE80 !important; }
    .val-red   { color: #F87171 !important; }
    .pill-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.2rem;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .pill-green {
        background-color: #4ADE80;
        color: #052E16;
    }
    .pill-red {
        background-color: #F87171;
        color: #450A0A;
    }
    .pill-lavender {
        background-color: rgba(196, 181, 253, 0.18);
        color: #C4B5FD;
        border: 1px solid rgba(196, 181, 253, 0.30);
    }
    .bento-sub {
        font-size: 0.80rem;
        color: #9CA3AF;
    }

    /* Ranked Segment Row Cards (like reference Popular Workouts / Impressions) */
    .rank-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 14px;
        padding: 0.68rem 0.9rem;
        margin-bottom: 0.5rem;
    }
    .rank-name {
        font-weight: 600;
        font-size: 0.92rem;
        color: #F3F4F6;
    }
    .rank-meta {
        font-size: 0.78rem;
        color: #9CA3AF;
        margin-top: 0.15rem;
    }
    .rank-box {
        padding: 0.32rem 0.72rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 0.86rem;
        border: 1px solid rgba(255, 255, 255, 0.10);
        background: rgba(255, 255, 255, 0.04);
    }

    /* Insight Cards */
    .insight-card {
        border-radius: 16px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        background: #14151B;
    }
    .insight-critical {
        border-left: 4px solid #F87171;
        background: linear-gradient(90deg, rgba(248, 113, 113, 0.10), #14151B 40%);
    }
    .insight-warning {
        border-left: 4px solid #FBBF24;
        background: linear-gradient(90deg, rgba(251, 191, 36, 0.09), #14151B 40%);
    }
    .insight-info {
        border-left: 4px solid #4ADE80;
        background: linear-gradient(90deg, rgba(74, 222, 128, 0.09), #14151B 40%);
    }
    .insight-title {
        font-weight: 700;
        font-size: 0.98rem;
        color: #FFFFFF;
        margin-bottom: 0.28rem;
    }
    .insight-body {
        font-size: 0.90rem;
        line-height: 1.5;
        color: #D1D5DB;
    }
</style>
"""

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(20, 21, 27, 0.0)",
    plot_bgcolor="rgba(20, 21, 27, 0.0)",
    font=dict(size=12, color="#E5E7EB"),
    margin=dict(t=48, b=24, l=16, r=16),
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.12)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.12)"),
)


def clear_upload_state() -> None:
    """Clear session-specific dataset and derived state when upload is removed/replaced."""
    for key in ("uploaded_file_sig", "cleaned_df", "dq_report", "upload_error"):
        st.session_state.pop(key, None)


def format_inr(value: float) -> str:
    """Format a numeric value as INR currency."""
    if pd.isna(value):
        return "N/A"
    sign = "-" if value < 0 else ""
    return f"{sign}₹{abs(value):,.0f}"


def style_profit_loss_cell(val: float) -> str:
    """Color positive values green and negative values red in tables."""
    if pd.isna(val):
        return ""
    if val < 0:
        return "color: #F87171; font-weight: 700;"
    if val > 0:
        return "color: #4ADE80; font-weight: 700;"
    return ""


def render_bento_kpi(
    icon: str,
    label: str,
    value: str,
    badge_text: str,
    subtitle: str,
    tone: str = "neutral",
) -> None:
    """Render a sleek dark Bento KPI card with a pill delta badge."""
    card_cls = {
        "profit": "bento-card bento-card-profit",
        "loss": "bento-card bento-card-loss",
        "neutral": "bento-card",
    }.get(tone, "bento-card")
    val_cls = {"profit": "val-green", "loss": "val-red"}.get(tone, "")
    badge_cls = {
        "profit": "pill-badge pill-green",
        "loss": "pill-badge pill-red",
        "neutral": "pill-badge pill-lavender",
    }.get(tone, "pill-badge pill-lavender")

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="bento-header-row">
                <span class="bento-label">{html.escape(label)}</span>
                <span class="bento-icon-btn">{icon}</span>
            </div>
            <div class="bento-value-row">
                <span class="bento-value {val_cls}">{html.escape(value)}</span>
                <span class="{badge_cls}">{html.escape(badge_text)}</span>
            </div>
            <div class="bento-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_onboarding() -> None:
    """Render a dark Bento onboarding screen when no CSV is uploaded."""
    st.markdown("### 👋 Welcome — Upload an Order CSV to Launch Your Studio")
    st.caption(
        "Everything runs in memory for your current session only. "
        "No files are saved to disk or shared."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="bento-card">
                <div class="bento-header-row">
                    <span class="bento-label">STEP 1</span>
                    <span class="bento-icon-btn">📤</span>
                </div>
                <h4 style="margin:0 0 0.4rem 0;">Upload Any Order CSV</h4>
                <p class="bento-sub">Select your dataset in the sidebar. Schema and data quality are checked automatically.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="bento-card">
                <div class="bento-header-row">
                    <span class="bento-label">STEP 2</span>
                    <span class="bento-icon-btn">🔍</span>
                </div>
                <h4 style="margin:0 0 0.4rem 0;">Spot Profit & Loss Drivers</h4>
                <p class="bento-sub">Instantly separate <span class="val-green">green profit winners</span> from <span class="val-red">red loss leaks</span>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="bento-card">
                <div class="bento-header-row">
                    <span class="bento-label">STEP 3</span>
                    <span class="bento-icon-btn">🎯</span>
                </div>
                <h4 style="margin:0 0 0.4rem 0;">Simulate & Hit Targets</h4>
                <p class="bento-sub">Pull what-if levers and run Goal-Seeking to find feasible paths to your profit target.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.write("")
    with st.expander("📋 Expected CSV Columns", expanded=False):
        st.write(", ".join(f"`{c}`" for c in REQUIRED_COLUMNS))


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="bento-topbar">
            <div>
                <div class="brand-title">📊 Profitability Decision Studio</div>
                <p class="brand-sub">
                    Executive Bento Analytics · <span class="val-green">Green = Profit</span> · <span class="val-red">Red = Loss</span>
                </p>
            </div>
            <span class="pill-badge pill-lavender">🛡️ Session-Isolated Memory Mode</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "🛡️ **Public Classroom Application Notice:** Do not upload confidential, "
        "proprietary, or personal customer data. Uploaded CSV files are processed "
        "strictly in server memory for your current session only and are never "
        "written to disk, logged, cached globally, or shared across sessions."
    )

    with st.sidebar:
        st.header("📁 Data & Filters")
        uploaded_file = st.file_uploader(
            "📤 Upload order CSV",
            type=["csv"],
            help="Any compatible CSV filename is accepted. Processed in memory for this session only.",
        )

    if uploaded_file is None:
        if "uploaded_file_sig" in st.session_state:
            clear_upload_state()
        render_onboarding()
        return

    file_sig = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("uploaded_file_sig") != file_sig:
        clear_upload_state()
        st.session_state["uploaded_file_sig"] = file_sig
        try:
            raw_df = pd.read_csv(uploaded_file)
            cleaned_df, dq_report = validate_and_clean_df(raw_df)
            st.session_state["cleaned_df"] = cleaned_df
            st.session_state["dq_report"] = dq_report
        except (
            DataValidationError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
        ) as exc:
            st.session_state["upload_error"] = f"Invalid CSV dataset: {exc}"
        except Exception as exc:  # pragma: no cover - defensive UI guard
            st.session_state["upload_error"] = f"Could not process uploaded file: {exc}"

    if "upload_error" in st.session_state:
        st.error(f"❌ {st.session_state['upload_error']}")
        st.write("Please upload a valid CSV file containing all required columns.")
        return

    df: pd.DataFrame = st.session_state["cleaned_df"]
    dq_report = st.session_state["dq_report"]

    with st.sidebar:
        st.success(f"✅ **{dq_report.cleaned_rows:,} orders** (`{uploaded_file.name}`)")
        st.divider()
        st.subheader("🎛️ Segment Filters")
        min_date = df["Order_Date"].min().date()
        max_date = df["Order_Date"].max().date()
        date_range = st.date_input(
            "📅 Order Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        cities = sorted(df["City"].unique().tolist())
        sel_cities = st.multiselect("🏙️ Cities", cities, default=cities)

        categories = sorted(df["Category"].unique().tolist())
        sel_categories = st.multiselect("🏷️ Categories", categories, default=categories)

        campaigns = sorted(df["Campaign"].unique().tolist())
        sel_campaigns = st.multiselect("📣 Campaigns", campaigns, default=campaigns)

        channels = sorted(df["Sales_Channel"].unique().tolist())
        sel_channels = st.multiselect("🛒 Sales Channels", channels, default=channels)

        with st.expander("🔎 More Filters (Product & Returns)", expanded=False):
            products = sorted(df["Product"].unique().tolist())
            sel_products = st.multiselect("📦 Products", products, default=products)

            returned_opts = sorted(df["Returned"].unique().tolist())
            sel_returned = st.multiselect("↩️ Return Status", returned_opts, default=returned_opts)

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        single_d = date_range[0] if isinstance(date_range, tuple) else date_range
        start_d = end_d = pd.Timestamp(single_d)

    mask = (
        (df["Order_Date"] >= start_d)
        & (df["Order_Date"] <= end_d)
        & (df["City"].isin(sel_cities))
        & (df["Category"].isin(sel_categories))
        & (df["Product"].isin(sel_products))
        & (df["Sales_Channel"].isin(sel_channels))
        & (df["Campaign"].isin(sel_campaigns))
        & (df["Returned"].isin(sel_returned))
    )
    filtered_df = df.loc[mask].copy()

    if filtered_df.empty:
        st.warning(
            "⚠️ No orders match your current filter selection. Try adding back a "
            "city, category, or campaign in the sidebar."
        )
        return

    kpis = compute_kpis(filtered_df)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Overview",
            "Analytics",
            "Insights",
            "Simulator",
            "Goal-Seeking",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: OVERVIEW (Bento Grid)
    # ------------------------------------------------------------------
    with tab1:
        profit_tone = "profit" if kpis["contribution_profit"] >= 0 else "loss"
        profit_arrow = "↗" if kpis["contribution_profit"] >= 0 else "↘"
        ret_tone = "loss" if kpis["return_rate_pct"] >= 10 else "profit"

        r1 = st.columns(4)
        with r1[0]:
            render_bento_kpi(
                "💰",
                "Gross Sales",
                format_inr(kpis["gross_sales"]),
                f"{kpis['orders']:,} orders",
                f"Avg discount: {kpis['avg_discount_pct']:.1f}% (-{format_inr(kpis['discount_amount'])})",
                tone="neutral",
            )
        with r1[1]:
            render_bento_kpi(
                "🧾",
                "Net Sales (Pre-Return)",
                format_inr(kpis["net_sales"]),
                f"Realized {format_inr(kpis['realized_revenue'])}",
                f"{kpis['units']:,} units sold",
                tone="neutral",
            )
        with r1[2]:
            render_bento_kpi(
                "📈",
                "Contribution Profit",
                format_inr(kpis["contribution_profit"]),
                f"{profit_arrow} {kpis['margin_on_net_sales_pct']:.1f}%",
                f"Margin on Realized Rev: {kpis['margin_on_realized_rev_pct']:.1f}%",
                tone=profit_tone,
            )
        with r1[3]:
            rating_str = f"{kpis['avg_rating']:.2f}★" if not pd.isna(kpis["avg_rating"]) else "N/A"
            render_bento_kpi(
                "↩️",
                "Returns & Delivery",
                f"{kpis['return_rate_pct']:.1f}%",
                f"↘ -{format_inr(kpis['return_profit_impact'])}",
                f"Late: {kpis['late_delivery_rate_pct']:.1f}% · Rating: {rating_str}",
                tone=ret_tone,
            )

        st.write("")
        b_left, b_right = st.columns([1.65, 1.0], gap="medium")
        with b_left:
            wf_df = compute_waterfall_data(filtered_df)
            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=wf_df["Measure"],
                    x=wf_df["Stage"],
                    y=wf_df["Amount_INR"],
                    text=[format_inr(v) for v in wf_df["Amount_INR"]],
                    textposition="outside",
                    increasing={"marker": {"color": PROFIT_GREEN}},
                    decreasing={"marker": {"color": LOSS_RED}},
                    totals={"marker": {"color": ACCENT_LAVENDER}},
                    connector={"line": {"color": "rgba(255, 255, 255, 0.16)"}},
                )
            )
            fig_wf.update_layout(
                **PLOTLY_LAYOUT,
                title="💸 Revenue-to-Profit Bridge (Green = Inflow, Red = Cost/Loss)",
                height=400,
                yaxis_title="INR",
                showlegend=False,
            )
            st.plotly_chart(fig_wf, use_container_width=True)

        with b_right:
            st.markdown("#### 🏆 Campaign Leaderboard")
            camp_bd = compute_breakdown(filtered_df, "Campaign").sort_values(
                "Contribution_Profit_INR", ascending=False
            )
            for _, row in camp_bd.iterrows():
                prof = float(row["Contribution_Profit_INR"])
                marg = float(row["Profit_Margin_Net_Pct"])
                is_loss = prof < 0
                val_cls = "val-red" if is_loss else "val-green"
                dot = "🔴" if is_loss else "🟢"
                st.markdown(
                    f"""
                    <div class="rank-row">
                        <div>
                            <div class="rank-name">{dot} {html.escape(str(row['Campaign']))}</div>
                            <div class="rank-meta">{int(row['Orders']):,} orders · {row['Return_Rate_Pct']:.1f}% returns · {marg:.1f}% margin</div>
                        </div>
                        <div class="rank-box {val_cls}">{html.escape(format_inr(prof))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with st.expander("🧮 Financial Reconciliation & Data Quality Details"):
            st.markdown(
                f"""
                - **Gross Sales**: `Units × List_Price_INR` · **Discounts**: `Gross_Sales_INR − Net_Sales_INR`
                - **Realized Revenue**: `Net_Sales_INR` on kept orders; `₹0` on returned orders (full refund)
                - **Contribution Profit**: `Realized Revenue − (Units × Unit_Cost_INR) − Delivery_Cost_INR − Return_Handling_Cost_INR`
                - **Reconciliation**: Verified across {dq_report.cleaned_rows:,} cleaned rows (max discrepancy: **₹{dq_report.max_profit_reconciliation_diff:.6f}**)
                """
            )
            if dq_report.notes:
                for note in dq_report.notes:
                    st.write(f"- {note}")

    # ------------------------------------------------------------------
    # TAB 2: ANALYTICS
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("🔍 Segment Profitability & Leak Diagnostics")
        dim_choice = st.selectbox(
            "Group performance by:",
            ["Campaign", "Category", "Sales_Channel", "City", "Product"],
        )
        bd = compute_breakdown(filtered_df, dim_choice)
        bd["Profit_Status"] = np.where(
            bd["Contribution_Profit_INR"] < 0, "Loss (< ₹0)", "Profit (≥ ₹0)"
        )

        col_l, col_r = st.columns(2)
        with col_l:
            fig_prof = px.bar(
                bd,
                x="Contribution_Profit_INR",
                y=dim_choice,
                orientation="h",
                color="Profit_Status",
                color_discrete_map={"Loss (< ₹0)": LOSS_RED, "Profit (≥ ₹0)": PROFIT_GREEN},
                text=bd["Profit_Margin_Net_Pct"].map(lambda v: f"{v:.1f}%"),
                title=f"Contribution Profit by {dim_choice} (Green = Profit, Red = Loss)",
                labels={"Contribution_Profit_INR": "Contribution Profit (INR)"},
            )
            fig_prof.add_vline(x=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
            fig_prof.update_layout(**PLOTLY_LAYOUT, height=400, legend_title_text="")
            st.plotly_chart(fig_prof, use_container_width=True)

        with col_r:
            fig_ret = px.bar(
                bd.sort_values("Return_Rate_Pct", ascending=True),
                x="Return_Rate_Pct",
                y=dim_choice,
                orientation="h",
                color="Avg_Discount_Pct",
                color_continuous_scale=[[0, ACCENT_LAVENDER], [0.5, WARN_AMBER], [1, LOSS_RED]],
                title=f"Return Rate % & Avg Discount % by {dim_choice}",
                labels={
                    "Return_Rate_Pct": "Return Rate (%)",
                    "Avg_Discount_Pct": "Avg Discount (%)",
                },
            )
            fig_ret.update_layout(**PLOTLY_LAYOUT, height=400)
            st.plotly_chart(fig_ret, use_container_width=True)

        with st.expander(f"📋 Detailed {dim_choice} Scorecard", expanded=True):
            st.dataframe(
                bd.sort_values("Contribution_Profit_INR", ascending=False)
                .drop(columns=["Profit_Status"])
                .style.format(
                    {
                        "Orders": "{:,}",
                        "Units": "{:,}",
                        "Gross_Sales_INR": "₹{:,.0f}",
                        "Net_Sales_INR": "₹{:,.0f}",
                        "Realized_Revenue_INR": "₹{:,.0f}",
                        "Contribution_Profit_INR": "₹{:,.0f}",
                        "Profit_Margin_Net_Pct": "{:.1f}%",
                        "Profit_Margin_Realized_Pct": "{:.1f}%",
                        "Avg_Discount_Pct": "{:.1f}%",
                        "Return_Rate_Pct": "{:.1f}%",
                        "Late_Delivery_Pct": "{:.1f}%",
                        "Avg_Rating": "{:.2f}",
                    }
                )
                .map(
                    style_profit_loss_cell,
                    subset=[
                        "Contribution_Profit_INR",
                        "Profit_Margin_Net_Pct",
                        "Profit_Margin_Realized_Pct",
                    ],
                ),
                use_container_width=True,
            )

        col_a, col_b = st.columns(2)
        with col_a:
            disc_bins = pd.cut(
                filtered_df["Discount_Pct"],
                bins=[-0.01, 10, 20, 30, 40, 100],
                labels=["0–10%", "10–20%", "20–30%", "30–40%", "40%+"],
            )
            disc_df = (
                filtered_df.assign(Discount_Band=disc_bins)
                .groupby("Discount_Band", observed=True)
                .agg(
                    Net_Sales=("Net_Sales_INR", "sum"),
                    Profit=("Contribution_Profit_INR", "sum"),
                )
                .reset_index()
            )
            disc_df["Margin_Pct"] = np.where(
                disc_df["Net_Sales"] > 0,
                disc_df["Profit"] / disc_df["Net_Sales"] * 100.0,
                0.0,
            )
            disc_df["Band_Tone"] = np.where(
                disc_df["Margin_Pct"] < 0, "Loss (< 0%)", "Profit (≥ 0%)"
            )
            fig_disc = px.bar(
                disc_df,
                x="Discount_Band",
                y="Margin_Pct",
                color="Band_Tone",
                color_discrete_map={"Loss (< 0%)": LOSS_RED, "Profit (≥ 0%)": PROFIT_GREEN},
                text=disc_df["Margin_Pct"].map(lambda v: f"{v:.1f}%"),
                title="🏷️ Profit Margin % by Discount Band",
                labels={"Margin_Pct": "Margin (% Net Sales)", "Discount_Band": "Discount Band"},
            )
            fig_disc.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
            fig_disc.update_layout(**PLOTLY_LAYOUT, height=360, legend_title_text="")
            st.plotly_chart(fig_disc, use_container_width=True)

        with col_b:
            deliv_df = (
                filtered_df.assign(
                    Delivery_Status=np.where(
                        filtered_df["Is_Late"], "Late Delivery", "On-Time Delivery"
                    )
                )
                .groupby("Delivery_Status")
                .agg(
                    Return_Rate_Pct=("Is_Returned", lambda s: s.mean() * 100.0),
                    Profit_Margin_Pct=(
                        "Contribution_Profit_INR",
                        lambda s: (
                            s.sum() / filtered_df.loc[s.index, "Net_Sales_INR"].sum() * 100.0
                            if filtered_df.loc[s.index, "Net_Sales_INR"].sum() > 0
                            else 0.0
                        ),
                    ),
                )
                .reset_index()
            )
            fig_deliv = px.bar(
                deliv_df,
                x="Delivery_Status",
                y=["Return_Rate_Pct", "Profit_Margin_Pct"],
                barmode="group",
                color_discrete_map={
                    "Return_Rate_Pct": LOSS_RED,
                    "Profit_Margin_Pct": PROFIT_GREEN,
                },
                title="🚚 On-Time vs. Late Delivery: Return Rate & Margin %",
                labels={"value": "Percentage (%)", "variable": "Metric"},
            )
            fig_deliv.update_layout(**PLOTLY_LAYOUT, height=360, legend_title_text="")
            st.plotly_chart(fig_deliv, use_container_width=True)

        col_t, col_rr = st.columns(2)
        with col_t:
            daily = (
                filtered_df.groupby("Order_Date")
                .agg(
                    Net_Sales=("Net_Sales_INR", "sum"),
                    Profit=("Contribution_Profit_INR", "sum"),
                )
                .reset_index()
                .sort_values("Order_Date")
            )
            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Scatter(
                    x=daily["Order_Date"],
                    y=daily["Net_Sales"],
                    name="Net Sales",
                    mode="lines",
                    line=dict(color=ACCENT_LAVENDER, width=2.5, shape="spline"),
                    fill="tozeroy",
                    fillcolor="rgba(196, 181, 253, 0.12)",
                )
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=daily["Order_Date"],
                    y=daily["Profit"],
                    name="Contribution Profit",
                    mode="lines",
                    line=dict(color=PROFIT_GREEN, width=2.5, shape="spline"),
                    fill="tozeroy",
                    fillcolor="rgba(74, 222, 128, 0.14)",
                )
            )
            fig_trend.add_hline(y=0, line_dash="dash", line_color=LOSS_RED)
            fig_trend.update_layout(
                **PLOTLY_LAYOUT,
                title="📅 Daily Net Sales vs. Contribution Profit",
                height=350,
                yaxis_title="Amount (INR)",
                legend_title_text="",
            )
            st.plotly_chart(fig_trend, use_container_width=True)

        with col_rr:
            ret_only = filtered_df[filtered_df["Is_Returned"]]
            if not ret_only.empty:
                rr_df = (
                    ret_only.groupby("Return_Reason_Clean")
                    .agg(
                        Returns=("Order_ID", "count"),
                        Direct_Loss_INR=("Contribution_Profit_INR", lambda s: -s.sum()),
                    )
                    .reset_index()
                    .sort_values("Direct_Loss_INR", ascending=True)
                )
                fig_rr = px.bar(
                    rr_df,
                    x="Direct_Loss_INR",
                    y="Return_Reason_Clean",
                    orientation="h",
                    color_discrete_sequence=[LOSS_RED],
                    text=rr_df["Returns"].map(lambda v: f"{v:,} returns"),
                    title="↩️ Direct Loss Absorbed by Return Reason",
                    labels={
                        "Direct_Loss_INR": "Absorbed Loss (INR)",
                        "Return_Reason_Clean": "Return Reason",
                    },
                )
                fig_rr.update_layout(**PLOTLY_LAYOUT, height=350)
                st.plotly_chart(fig_rr, use_container_width=True)
            else:
                st.info("✅ No returned orders in the current filtered selection.")

    # ------------------------------------------------------------------
    # TAB 3: INSIGHTS
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("💡 Management Insights")
        st.caption(
            "Computed dynamically from your active selection (🔴 Loss / Critical · 🟡 Watch · 🟢 Healthy)."
        )
        for item in generate_management_insights(filtered_df):
            sev = item["severity"]
            if sev == "critical":
                css_cls, icon = "insight-critical", "🔴"
            elif sev == "warning":
                css_cls, icon = "insight-warning", "🟡"
            else:
                css_cls, icon = "insight-info", "🟢"
            st.markdown(
                f"""
                <div class="insight-card {css_cls}">
                    <div class="insight-title">{icon} {html.escape(item['title'])}</div>
                    <div class="insight-body">{html.escape(item['detail'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ------------------------------------------------------------------
    # TAB 4: SIMULATOR
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("🎛️ What-If & Sensitivity Simulator")
        st.caption(
            "Adjust decision levers to project hypothetical changes against your historical baseline. "
            "Volume and product mix are held constant; estimates are illustrative rather than guaranteed."
        )

        sc1, sc2 = st.columns([1, 2], gap="large")
        with sc1:
            st.markdown("#### 🔧 Decision Levers")
            disc_red_pp = st.slider(
                "🏷️ Trim Discount Depth (percentage points)",
                min_value=0.0,
                max_value=25.0,
                value=0.0,
                step=0.5,
            )
            max_disc_cap = st.slider(
                "🚧 Cap Maximum Discount (%)",
                min_value=0.0,
                max_value=100.0,
                value=100.0,
                step=5.0,
            )
            ret_red_pct = st.slider(
                "↩️ Cut Return Rate (% relative reduction)",
                min_value=0.0,
                max_value=60.0,
                value=0.0,
                step=2.5,
            )
            deliv_red_pct = st.slider(
                "🚚 Lower Delivery Cost (%)",
                min_value=0.0,
                max_value=40.0,
                value=0.0,
                step=2.0,
            )
            cogs_red_pct = st.slider(
                "🏭 Lower Unit Cost / COGS (%)",
                min_value=0.0,
                max_value=30.0,
                value=0.0,
                step=1.0,
            )

        params = ScenarioParams(
            discount_reduction_pp=disc_red_pp,
            max_discount_cap_pct=max_disc_cap,
            return_rate_reduction_pct=ret_red_pct,
            delivery_cost_reduction_pct=deliv_red_pct,
            cogs_reduction_pct=cogs_red_pct,
        )
        base_res = simulate_scenario(filtered_df, ScenarioParams())
        scen_res = simulate_scenario(filtered_df, params)

        with sc2:
            st.markdown("#### ⚖️ Baseline (Actual) vs. Scenario (Projected)")
            m1, m2, m3 = st.columns(3)
            profit_delta = scen_res["contribution_profit"] - base_res["contribution_profit"]
            margin_delta = (
                scen_res["margin_on_net_sales_pct"] - base_res["margin_on_net_sales_pct"]
            )
            ret_delta = scen_res["return_rate_pct"] - base_res["return_rate_pct"]

            with m1:
                render_bento_kpi(
                    "💰",
                    "Projected Profit",
                    format_inr(scen_res["contribution_profit"]),
                    f"{'↗' if profit_delta >= 0 else '↘'} {format_inr(profit_delta)}",
                    "vs. historical baseline",
                    tone="profit" if scen_res["contribution_profit"] >= 0 else "loss",
                )
            with m2:
                render_bento_kpi(
                    "📈",
                    "Projected Margin",
                    f"{scen_res['margin_on_net_sales_pct']:.2f}%",
                    f"{margin_delta:+.2f} pp",
                    "of Net Sales",
                    tone="profit" if margin_delta >= 0 else "loss",
                )
            with m3:
                render_bento_kpi(
                    "↩️",
                    "Projected Returns",
                    f"{scen_res['return_rate_pct']:.2f}%",
                    f"{ret_delta:+.2f} pp",
                    "order return rate",
                    tone="profit" if ret_delta <= 0 else "loss",
                )

            st.write("")
            comp_df = pd.DataFrame(
                [
                    ("Net Sales (Pre-Return)", base_res["net_sales"], scen_res["net_sales"]),
                    ("Realized Revenue", base_res["realized_revenue"], scen_res["realized_revenue"]),
                    ("Product Cost (COGS)", base_res["cogs"], scen_res["cogs"]),
                    ("Delivery Cost", base_res["delivery_cost"], scen_res["delivery_cost"]),
                    (
                        "Return Handling Cost",
                        base_res["return_handling_cost"],
                        scen_res["return_handling_cost"],
                    ),
                    (
                        "Contribution Profit",
                        base_res["contribution_profit"],
                        scen_res["contribution_profit"],
                    ),
                ],
                columns=["Metric", "Baseline (Actual)", "Scenario (Hypothetical)"],
            )
            comp_df["Change (INR)"] = (
                comp_df["Scenario (Hypothetical)"] - comp_df["Baseline (Actual)"]
            )
            st.dataframe(
                comp_df.style.format(
                    {
                        "Baseline (Actual)": "₹{:,.0f}",
                        "Scenario (Hypothetical)": "₹{:,.0f}",
                        "Change (INR)": "₹{:+,.0f}",
                    }
                ).map(style_profit_loss_cell, subset=["Change (INR)"]),
                use_container_width=True,
            )

        st.divider()
        st.markdown("#### 🏆 One-at-a-Time Sensitivity (Profit Leverage)")
        torn_df = compute_sensitivity_tornado(filtered_df)
        fig_torn = px.bar(
            torn_df,
            x="Profit_Gain_INR",
            y="Lever",
            orientation="h",
            color_discrete_sequence=[PROFIT_GREEN],
            text=torn_df["Profit_Gain_INR"].map(format_inr),
            title="Estimated Profit Gain per Individual Lever",
            labels={"Profit_Gain_INR": "Estimated Profit Gain (INR)"},
        )
        fig_torn.update_layout(**PLOTLY_LAYOUT, height=320)
        st.plotly_chart(fig_torn, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 5: GOAL-SEEKING
    # ------------------------------------------------------------------
    with tab5:
        st.subheader("🎯 Goal-Seeking & Action Plan")
        st.caption(
            "Set a target profit or margin and realistic intervention limits. "
            "The solver identifies a balanced plan or proves if the target is unattainable."
        )

        g1, g2 = st.columns([1, 2], gap="large")
        with g1:
            target_type = st.radio(
                "🎯 Target Metric",
                [
                    "Profit Margin (% of Net Sales)",
                    "Profit Margin (% of Realized Revenue)",
                    "Contribution Profit (INR)",
                ],
            )
            if target_type == "Contribution Profit (INR)":
                metric_key = "contribution_profit"
                default_val = float(round(kpis["contribution_profit"] * 1.25, -3))
                target_val = st.number_input(
                    "Target Contribution Profit (INR)",
                    min_value=0.0,
                    value=max(default_val, 1000.0),
                    step=100000.0,
                )
            elif target_type == "Profit Margin (% of Net Sales)":
                metric_key = "margin_on_net_sales_pct"
                target_val = st.number_input(
                    "Target Profit Margin (% of Net Sales)",
                    min_value=0.0,
                    max_value=80.0,
                    value=min(round(kpis["margin_on_net_sales_pct"] + 5.0, 1), 60.0),
                    step=0.5,
                )
            else:
                metric_key = "margin_on_realized_rev_pct"
                target_val = st.number_input(
                    "Target Profit Margin (% of Realized Revenue)",
                    min_value=0.0,
                    max_value=80.0,
                    value=min(round(kpis["margin_on_realized_rev_pct"] + 5.0, 1), 60.0),
                    step=0.5,
                )

            st.markdown("##### 🚧 Realistic Intervention Limits")
            b_disc = st.slider("Max Discount Reduction (pp)", 0.0, 25.0, 8.0, 0.5, key="gs_disc")
            b_ret = st.slider("Max Return Rate Reduction (%)", 0.0, 60.0, 30.0, 2.5, key="gs_ret")
            b_deliv = st.slider("Max Delivery Cost Reduction (%)", 0.0, 40.0, 15.0, 1.0, key="gs_deliv")
            b_cogs = st.slider("Max Unit Cost / COGS Reduction (%)", 0.0, 30.0, 10.0, 1.0, key="gs_cogs")

        gs = goal_seek(
            filtered_df,
            target_metric=metric_key,
            target_value=float(target_val),
            bounds={
                "discount_reduction_pp": b_disc,
                "return_rate_reduction_pct": b_ret,
                "delivery_cost_reduction_pct": b_deliv,
                "cogs_reduction_pct": b_cogs,
            },
        )

        with g2:
            status = gs["status"]
            if status == "already_met":
                st.success(f"🟢 {gs['message']}")
            elif status == "feasible":
                st.success(f"🟢 {gs['message']}")
                sp: ScenarioParams = gs["params"]
                res = gs["result"]
                st.markdown("##### ✅ Recommended Balanced Action Plan")
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("🏷️ Discount", f"-{sp.discount_reduction_pp:.2f} pp")
                p2.metric("↩️ Returns", f"-{sp.return_rate_reduction_pct:.2f}%")
                p3.metric("🚚 Delivery", f"-{sp.delivery_cost_reduction_pct:.2f}%")
                p4.metric("🏭 COGS", f"-{sp.cogs_reduction_pct:.2f}%")

                st.write(
                    f"**Projected Outcome:** Contribution Profit = **{format_inr(res['contribution_profit'])}** "
                    f"({res['margin_on_net_sales_pct']:.2f}% of Net Sales; "
                    f"{res['margin_on_realized_rev_pct']:.2f}% of Realized Revenue)."
                )

                if gs["single_lever_solutions"]:
                    st.markdown("##### 🔎 Single-Lever Feasibility")
                    st.dataframe(pd.DataFrame(gs["single_lever_solutions"]), use_container_width=True)
            elif status == "unattainable":
                st.error(f"🔴 {gs['message']}")
                st.info(
                    "💡 Widen the allowed intervention limits on the left or combine operational "
                    "improvements with segment-level changes."
                )
            else:
                st.warning(f"🟡 {gs['message']}")

        st.divider()
        st.markdown("#### 🚦 Prioritized Segment Action Matrix")
        action_dim = st.selectbox(
            "Prioritize segments by:",
            ["Campaign", "Category", "Product", "Sales_Channel", "City"],
            key="action_dim",
        )
        act_bd = compute_breakdown(filtered_df, action_dim)
        act_bd["Priority_Note"] = np.where(
            act_bd["Contribution_Profit_INR"] < 0,
            "🔴 Immediate Intervention (Loss-Making)",
            np.where(
                act_bd["Profit_Margin_Net_Pct"] < kpis["margin_on_net_sales_pct"],
                "🟡 Margin Recovery Priority",
                "🟢 Protect & Scale",
            ),
        )
        st.dataframe(
            act_bd[
                [
                    action_dim,
                    "Orders",
                    "Net_Sales_INR",
                    "Contribution_Profit_INR",
                    "Profit_Margin_Net_Pct",
                    "Avg_Discount_Pct",
                    "Return_Rate_Pct",
                    "Late_Delivery_Pct",
                    "Priority_Note",
                ]
            ]
            .style.format(
                {
                    "Orders": "{:,}",
                    "Net_Sales_INR": "₹{:,.0f}",
                    "Contribution_Profit_INR": "₹{:,.0f}",
                    "Profit_Margin_Net_Pct": "{:.1f}%",
                    "Avg_Discount_Pct": "{:.1f}%",
                    "Return_Rate_Pct": "{:.1f}%",
                    "Late_Delivery_Pct": "{:.1f}%",
                }
            )
            .map(
                style_profit_loss_cell,
                subset=["Contribution_Profit_INR", "Profit_Margin_Net_Pct"],
            ),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
