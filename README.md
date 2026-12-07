# E-Commerce Profitability & Management Decision Support

An interactive Streamlit web application for diagnosing e-commerce profitability drivers, reconciling financial performance, running what-if and sensitivity analyses, and goal-seeking operational interventions.

## Features

- **In-Memory Session-Isolated CSV Upload**: Upload any compatible order CSV regardless of filename. Data is validated, cleaned in memory, and never written to disk or shared across sessions.
- **Executive Overview & Financial Reconciliation**: Full P&L waterfall bridging Gross Sales → Discounts → Net Sales → Return Refunds → Realized Revenue → COGS → Delivery Cost → Return Handling Cost → Contribution Profit.
- **Profitability Diagnostics**: Interactive segment breakdowns across `Campaign`, `Category`, `Sales_Channel`, `City`, and `Product`, plus discount-band, delivery timeliness, daily trend, and return-reason analyses.
- **Dynamic Management Insights**: Data-driven findings computed directly from the uploaded and filtered dataset.
- **What-If & Sensitivity Analysis**: Interactive decision levers with baseline vs. hypothetical comparison and one-at-a-time profit sensitivity.
- **Goal-Seeking & Action Plan**: Target profit or margin solver with configurable intervention bounds, distinguishing achievable targets from proven unattainable ones.

## Local Setup & Execution

### Python Version
- Local development verified on **Python 3.14.10** (the host system's installed Python 3 interpreter).
- For cloud deployment (e.g., Streamlit Community Cloud), **Python 3.11, 3.12, or 3.13** (recommended: `3.12`) is supported.

### Run Locally

1. Create and activate a virtual environment (or use the project `.venv` interpreter directly):
   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```

2. Launch the Streamlit application:
   ```bash
   .venv/bin/python -m streamlit run app.py
   ```

3. Open the local URL shown in the terminal (typically `http://localhost:8501`) and upload a compatible order CSV file.

## Deploying to Streamlit Community Cloud

1. Push `app.py`, `analytics.py`, `requirements.txt`, `README.md`, and `.gitignore` to GitHub (do **not** commit datasets such as `orders.csv`).
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your GitHub repository, select `app.py` as the main file path, and choose Python `3.12` in Advanced Settings.
3. Click **Deploy**.
