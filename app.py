import streamlit as st
import pandas as pd
import plotly.express as px

from src.preprocessing import load_data, create_features
from src.prediction import predict_transaction
import joblib


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Banking Risk Analyzer",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# CUSTOM STYLING
# =========================================================

st.markdown(
    """
    <style>

    /* Main page */
    .main {
        padding-top: 1rem;
    }

    /* Header */
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .sub-header {
        color: #9ca3af;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    /* KPI cards */
    .metric-card {
        background: #171a21;
        border: 1px solid #2b303b;
        border-radius: 12px;
        padding: 18px;
        min-height: 120px;
    }

    .metric-title {
        color: #9ca3af;
        font-size: 0.85rem;
        margin-bottom: 8px;
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
    }

    /* Section headings */
    .section-title {
        font-size: 1.35rem;
        font-weight: 650;
        margin-top: 1rem;
        margin-bottom: 0.8rem;
    }

    /* Result boxes */
    .result-box {
        background: #171a21;
        border: 1px solid #2b303b;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }

    .result-label {
        color: #9ca3af;
        font-size: 0.85rem;
        margin-bottom: 6px;
    }

    .result-value {
        font-size: 1.5rem;
        font-weight: 700;
    }

    /* Risk factor box */
    .factor-box {
        background: #171a21;
        border-left: 3px solid #6b7280;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
        color: #e5e7eb;
    }

    /* Footer */
    .footer {
        color: #6b7280;
        font-size: 0.8rem;
        text-align: center;
        padding-top: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_historical_data():
    data = load_data()
    return create_features(data)


@st.cache_resource
def load_trained_model():
    return joblib.load("models/fraud_model.joblib")


historical_data = load_historical_data()


# =========================================================
# PREPARE DASHBOARD DATA
# =========================================================

@st.cache_data
def prepare_dashboard_data(data):

    model = load_trained_model()

    features = [
        "TransactionAmount",
        "AccountBalance",
        "CustomerAge",
        "TransactionDuration",
        "LoginAttempts",
        "TransactionHour",
        "IsNightTransaction",
        "AccountTransactionCount",
        "DeviceAccountCount",
        "LocationAccountCount",
        "TransactionType",
        "Channel",
        "CustomerOccupation",
    ]

    dashboard_data = data.copy()

    dashboard_data["Prediction"] = model.predict(
        dashboard_data[features]
    )

    dashboard_data["AnomalyScore"] = model.decision_function(
        dashboard_data[features]
    )

    dashboard_data["Status"] = dashboard_data["Prediction"].apply(
        lambda x: "Anomaly" if x == -1 else "Normal"
    )

    return dashboard_data


dashboard_data = prepare_dashboard_data(historical_data)


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-header">AI Banking Risk Analyzer</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="sub-header">'
    'AI-powered transaction anomaly detection and risk assessment'
    '</div>',
    unsafe_allow_html=True,
)


# =========================================================
# TABS
# =========================================================

analyzer_tab, dashboard_tab = st.tabs(
    [
        "Transaction Analyzer",
        "Analytics Dashboard",
    ]
)


# =========================================================
# TRANSACTION ANALYZER
# =========================================================

with analyzer_tab:

    st.markdown(
        '<div class="section-title">Transaction Details</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    # -----------------------------------------------------
    # COLUMN 1
    # -----------------------------------------------------

    with col1:

        transaction_amount = st.number_input(
            "Transaction Amount",
            min_value=0.01,
            value=250.00,
            step=10.00,
        )

        account_balance = st.number_input(
            "Account Balance",
            min_value=0.00,
            value=5000.00,
            step=100.00,
        )

        transaction_type = st.selectbox(
            "Transaction Type",
            ["Debit", "Credit"],
        )

        channel = st.selectbox(
            "Channel",
            ["Online", "ATM", "Branch"],
        )

    # -----------------------------------------------------
    # COLUMN 2
    # -----------------------------------------------------

    with col2:

        customer_age = st.number_input(
            "Customer Age",
            min_value=18,
            max_value=100,
            value=30,
            step=1,
        )

        customer_occupation = st.selectbox(
            "Customer Occupation",
            sorted(
                historical_data["CustomerOccupation"].unique()
            ),
        )

        transaction_duration = st.number_input(
            "Transaction Duration (seconds)",
            min_value=1,
            max_value=600,
            value=120,
            step=1,
        )

        login_attempts = st.number_input(
            "Login Attempts",
            min_value=1,
            max_value=10,
            value=1,
            step=1,
        )

    # -----------------------------------------------------
    # COLUMN 3
    # -----------------------------------------------------

    with col3:

        transaction_date = st.date_input(
            "Transaction Date",
            value=pd.Timestamp("2024-01-01"),
        )

        transaction_time = st.time_input(
            "Transaction Time",
            value=pd.Timestamp("12:00:00").time(),
        )

        account_id = st.selectbox(
            "Account",
            sorted(
                historical_data["AccountID"].unique()
            ),
        )

        device_id = st.selectbox(
            "Device",
            sorted(
                historical_data["DeviceID"].unique()
            ),
        )

        location = st.selectbox(
            "Location",
            sorted(
                historical_data["Location"].unique()
            ),
        )

    st.divider()

    # -----------------------------------------------------
    # ANALYZE BUTTON
    # -----------------------------------------------------

    analyze = st.button(
        "Analyze Transaction",
        type="primary",
        use_container_width=True,
    )

    if analyze:

        transaction_datetime = pd.Timestamp.combine(
            transaction_date,
            transaction_time,
        )

        transaction = {
            "TransactionID": "NEW_TRANSACTION",
            "AccountID": account_id,
            "TransactionAmount": transaction_amount,
            "TransactionDate": transaction_datetime,
            "TransactionType": transaction_type,
            "Location": location,
            "DeviceID": device_id,
            "IP Address": "0.0.0.0",
            "MerchantID": "NEW_MERCHANT",
            "Channel": channel,
            "CustomerAge": customer_age,
            "CustomerOccupation": customer_occupation,
            "TransactionDuration": transaction_duration,
            "LoginAttempts": login_attempts,
            "AccountBalance": account_balance,
            "PreviousTransactionDate": pd.Timestamp(
                "2023-01-01"
            ),
        }

        result = predict_transaction(
            transaction,
            historical_data,
        )

        st.divider()

        # -------------------------------------------------
        # RESULTS
        # -------------------------------------------------

        st.markdown(
            '<div class="section-title">'
            'AI Transaction Analysis'
            '</div>',
            unsafe_allow_html=True,
        )

        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:

            st.markdown(
                f"""
                <div class="result-box">
                    <div class="result-label">
                        Risk Level
                    </div>
                    <div class="result-value">
                        {result["risk_level"]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with result_col2:

            st.markdown(
                f"""
                <div class="result-box">
                    <div class="result-label">
                        Anomaly Score
                    </div>
                    <div class="result-value">
                        {result["anomaly_score"]:.4f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with result_col3:

            status = (
                "Anomaly Detected"
                if result["anomaly"]
                else "Normal Pattern"
            )

            st.markdown(
                f"""
                <div class="result-box">
                    <div class="result-label">
                        AI Classification
                    </div>
                    <div class="result-value">
                        {status}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # -------------------------------------------------
        # RECOMMENDATION
        # -------------------------------------------------

        st.markdown(
            '<div class="section-title">'
            'Recommended Banking Action'
            '</div>',
            unsafe_allow_html=True,
        )

        if result["risk_level"] == "HIGH":

            st.error(
                result["recommendation"]
            )

        elif result["risk_level"] == "MEDIUM":

            st.warning(
                result["recommendation"]
            )

        else:

            st.success(
                result["recommendation"]
            )

        # -------------------------------------------------
        # RISK FACTORS
        # -------------------------------------------------

        st.markdown(
            '<div class="section-title">'
            'Explainable Risk Factors'
            '</div>',
            unsafe_allow_html=True,
        )

        if result["risk_factors"]:

            for factor in result["risk_factors"]:

                st.markdown(
                    f"""
                    <div class="factor-box">
                        {factor}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        else:

            st.info(
                "No major risk factors detected."
            )

        st.caption(
            "The system uses unsupervised AI anomaly detection. "
            "A high-risk result indicates unusual transaction "
            "behavior and does not confirm fraud."
        )


# =========================================================
# ANALYTICS DASHBOARD
# =========================================================

with dashboard_tab:

    st.markdown(
        '<div class="section-title">'
        'Transaction Analytics'
        '</div>',
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------
    # KPI CALCULATIONS
    # -----------------------------------------------------

    total_transactions = len(dashboard_data)

    anomaly_count = (
        dashboard_data["Status"] == "Anomaly"
    ).sum()

    normal_count = (
        dashboard_data["Status"] == "Normal"
    ).sum()

    anomaly_percentage = (
        anomaly_count / total_transactions
    ) * 100

    average_amount = (
        dashboard_data["TransactionAmount"].mean()
    )

    # -----------------------------------------------------
    # KPI CARDS
    # -----------------------------------------------------

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    with kpi1:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">
                    Total Transactions
                </div>
                <div class="metric-value">
                    {total_transactions:,}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi2:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">
                    Normal Transactions
                </div>
                <div class="metric-value">
                    {normal_count:,}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi3:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">
                    Anomalies Detected
                </div>
                <div class="metric-value">
                    {anomaly_count:,}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi4:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">
                    Average Transaction
                </div>
                <div class="metric-value">
                    ₹{average_amount:,.2f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # -----------------------------------------------------
    # CHARTS
    # -----------------------------------------------------

    chart_col1, chart_col2 = st.columns(2)

    # -----------------------------------------------------
    # RISK DISTRIBUTION
    # -----------------------------------------------------

    with chart_col1:

        st.markdown(
            '<div class="section-title">'
            'Transaction Pattern Distribution'
            '</div>',
            unsafe_allow_html=True,
        )

        status_counts = (
            dashboard_data["Status"]
            .value_counts()
            .reset_index()
        )

        status_counts.columns = [
            "Status",
            "Count",
        ]

        fig_status = px.pie(
            status_counts,
            names="Status",
            values="Count",
            hole=0.55,
        )

        fig_status.update_layout(
            margin=dict(
                l=20,
                r=20,
                t=20,
                b=20,
            ),
            height=350,
            showlegend=True,
        )

        st.plotly_chart(
            fig_status,
            use_container_width=True,
        )

    # -----------------------------------------------------
    # CHANNEL DISTRIBUTION
    # -----------------------------------------------------

    with chart_col2:

        st.markdown(
            '<div class="section-title">'
            'Transactions by Channel'
            '</div>',
            unsafe_allow_html=True,
        )

        channel_counts = (
            dashboard_data["Channel"]
            .value_counts()
            .reset_index()
        )

        channel_counts.columns = [
            "Channel",
            "Count",
        ]

        fig_channel = px.bar(
            channel_counts,
            x="Channel",
            y="Count",
            text="Count",
        )

        fig_channel.update_layout(
            margin=dict(
                l=20,
                r=20,
                t=20,
                b=20,
            ),
            height=350,
            xaxis_title="Channel",
            yaxis_title="Transactions",
        )

        st.plotly_chart(
            fig_channel,
            use_container_width=True,
        )

    # -----------------------------------------------------
    # ANOMALY SCORES
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">'
        'Anomaly Score Distribution'
        '</div>',
        unsafe_allow_html=True,
    )

    fig_score = px.histogram(
        dashboard_data,
        x="AnomalyScore",
        nbins=40,
        labels={
            "AnomalyScore": "Anomaly Score"
        },
    )

    fig_score.update_layout(
        height=350,
        margin=dict(
            l=20,
            r=20,
            t=20,
            b=20,
        ),
        xaxis_title="Anomaly Score",
        yaxis_title="Number of Transactions",
    )

    st.plotly_chart(
        fig_score,
        use_container_width=True,
    )

    # -----------------------------------------------------
    # MOST SUSPICIOUS TRANSACTIONS
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-title">'
        'Most Suspicious Transactions'
        '</div>',
        unsafe_allow_html=True,
    )

    suspicious = (
        dashboard_data
        .sort_values("AnomalyScore")
        .head(10)
    )

    display_columns = [
        "TransactionID",
        "AccountID",
        "TransactionAmount",
        "TransactionType",
        "Channel",
        "LoginAttempts",
        "AnomalyScore",
        "Status",
    ]

    st.dataframe(
        suspicious[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    st.info(
        f"The model identified {anomaly_count:,} potentially "
        f"unusual transactions out of {total_transactions:,} "
        f"transactions ({anomaly_percentage:.2f}%). "
        "These are anomaly detections rather than confirmed "
        "fraud cases."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        AI Banking Risk Analyzer | Unsupervised Anomaly Detection |
        Educational FinTech Simulation
    </div>
    """,
    unsafe_allow_html=True,
)