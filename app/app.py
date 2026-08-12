import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"
SCHEMA_PATH = BASE_DIR / "models" / "feature_schema.pkl"


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        st.error(f"Model not found: {MODEL_PATH}")
        st.stop()

    return joblib.load(MODEL_PATH)


# ============================================================
# LOAD SCHEMA
# ============================================================

@st.cache_resource
def load_schema():

    if not SCHEMA_PATH.exists():
        st.error(f"Feature schema not found: {SCHEMA_PATH}")
        st.stop()

    return joblib.load(SCHEMA_PATH)


model = load_model()
schema = load_schema()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📊 Churn Analytics")

    st.markdown(
        """
        ### Customer Churn Prediction

        This application uses a **Random Forest machine
        learning model** to estimate customer churn risk.

        **Workflow**

        Customer Data  
        ↓  
        Data Processing  
        ↓  
        ML Model  
        ↓  
        Churn Probability  
        ↓  
        Business Recommendation
        """
    )

    st.divider()

    st.subheader("🤖 Model")

    st.write("Random Forest Classifier")

    st.subheader("🎯 Objective")

    st.write(
        "Identify customers who are at risk of leaving "
        "the telecom service."
    )

    st.divider()

    st.caption(
        "Customer Churn Prediction Project"
    )


# ============================================================
# MAIN HEADER
# ============================================================

st.title("📊 Customer Churn Prediction Dashboard")

st.markdown(
    """
    **Predict customer churn risk and identify opportunities
    for proactive customer retention.**
    """
)

st.divider()


# ============================================================
# CUSTOMER INFORMATION
# ============================================================

st.header("👤 Customer Profile")

col1, col2, col3 = st.columns(3)


# ------------------------------------------------------------
# COLUMN 1
# ------------------------------------------------------------

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )


# ------------------------------------------------------------
# COLUMN 2
# ------------------------------------------------------------

with col2:

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=100,
        value=12
    )

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        [
            "Yes",
            "No",
            "No phone service"
        ]
    )

    internet_service = st.selectbox(
        "Internet Service",
        [
            "DSL",
            "Fiber optic",
            "No"
        ]
    )


# ------------------------------------------------------------
# COLUMN 3
# ------------------------------------------------------------

with col3:

    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )


# ============================================================
# SERVICE INFORMATION
# ============================================================

st.header("🛠️ Service Information")

col4, col5, col6 = st.columns(3)


with col4:

    online_security = st.selectbox(
        "Online Security",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

    online_backup = st.selectbox(
        "Online Backup",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )


with col5:

    device_protection = st.selectbox(
        "Device Protection",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

    tech_support = st.selectbox(
        "Tech Support",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )


with col6:

    streaming_tv = st.selectbox(
        "Streaming TV",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )


# ============================================================
# BILLING INFORMATION
# ============================================================

st.header("💰 Billing Information")

col7, col8 = st.columns(2)


with col7:

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=500.0,
        value=70.0,
        step=1.0
    )


with col8:

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=1000.0,
        step=50.0
    )


st.divider()


# ============================================================
# PREDICTION BUTTON
# ============================================================

predict_button = st.button(
    "🔮 Analyze Customer Churn Risk",
    type="primary",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    # --------------------------------------------------------
    # CREATE INPUT DATAFRAME
    # --------------------------------------------------------

    input_data = pd.DataFrame({

        "Gender": [gender],

        "Senior Citizen": [senior_citizen],

        "Partner": [partner],

        "Dependents": [dependents],

        "Tenure Months": [tenure],

        "Phone Service": [phone_service],

        "Multiple Lines": [multiple_lines],

        "Internet Service": [internet_service],

        "Online Security": [online_security],

        "Online Backup": [online_backup],

        "Device Protection": [device_protection],

        "Tech Support": [tech_support],

        "Streaming TV": [streaming_tv],

        "Streaming Movies": [streaming_movies],

        "Contract": [contract],

        "Paperless Billing": [paperless_billing],

        "Payment Method": [payment_method],

        "Monthly Charges": [monthly_charges],

        "Total Charges": [total_charges]
    })


    # --------------------------------------------------------
    # EXPECTED COLUMNS
    # --------------------------------------------------------

    expected_columns = schema["columns"]


    # --------------------------------------------------------
    # ADD MISSING COLUMNS
    # --------------------------------------------------------

    for column in expected_columns:

        if column not in input_data.columns:

            if column in schema["numeric_features"]:

                input_data[column] = 0.0

            else:

                input_data[column] = "Unknown"


    # --------------------------------------------------------
    # CORRECT COLUMN ORDER
    # --------------------------------------------------------

    input_data = input_data[
        expected_columns
    ].copy()


    # --------------------------------------------------------
    # CORRECT NUMERIC TYPES
    # --------------------------------------------------------

    for column in schema["numeric_features"]:

        input_data[column] = pd.to_numeric(
            input_data[column],
            errors="coerce"
        )


    # --------------------------------------------------------
    # CORRECT CATEGORICAL TYPES
    # --------------------------------------------------------

    for column in schema["categorical_features"]:

        input_data[column] = (
            input_data[column]
            .astype(str)
        )


    # --------------------------------------------------------
    # CHECK MISSING VALUES
    # --------------------------------------------------------

    if input_data.isnull().any().any():

        st.error(
            "Some input values could not be processed."
        )

        st.stop()


    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    prediction = model.predict(
        input_data
    )[0]

    probability = model.predict_proba(
        input_data
    )[0][1]


    # ========================================================
    # RESULTS
    # ========================================================

    st.header("📈 Churn Risk Analysis")


    # --------------------------------------------------------
    # TOP METRICS
    # --------------------------------------------------------

    metric1, metric2, metric3 = st.columns(3)


    with metric1:

        st.metric(
            "Churn Probability",
            f"{probability:.1%}"
        )


    with metric2:

        st.metric(
            "Customer Tenure",
            f"{tenure} months"
        )


    with metric3:

        st.metric(
            "Monthly Charges",
            f"${monthly_charges:,.2f}"
        )


    st.divider()


    # ========================================================
    # RISK LEVEL
    # ========================================================

    if probability >= 0.70:

        risk_level = "HIGH"

        st.error(
            "🔴 HIGH CHURN RISK"
        )

        recommendation = (
            "This customer has a high estimated probability "
            "of churn. Prioritize this customer for retention "
            "campaigns, personalized offers, and proactive "
            "customer support."
        )


    elif probability >= 0.40:

        risk_level = "MEDIUM"

        st.warning(
            "🟡 MEDIUM CHURN RISK"
        )

        recommendation = (
            "This customer shows moderate churn risk. "
            "Consider targeted engagement, service improvements, "
            "or personalized retention offers."
        )


    else:

        risk_level = "LOW"

        st.success(
            "🟢 LOW CHURN RISK"
        )

        recommendation = (
            "This customer currently shows a low probability "
            "of churn. Continue normal engagement and monitor "
            "customer satisfaction."
        )


    # ========================================================
    # PROBABILITY BAR
    # ========================================================

    st.subheader("Churn Probability")

    st.progress(
        float(probability)
    )

    st.caption(
        f"Estimated probability: {probability:.2%}"
    )


    # ========================================================
    # BUSINESS RECOMMENDATION
    # ========================================================

    st.subheader("💡 Recommended Business Action")

    st.info(
        recommendation
    )


    # ========================================================
    # CUSTOMER SUMMARY
    # ========================================================

    st.subheader("📋 Customer Summary")

    summary_col1, summary_col2 = st.columns(2)


    with summary_col1:

        st.write(
            f"**Contract:** {contract}"
        )

        st.write(
            f"**Internet Service:** {internet_service}"
        )

        st.write(
            f"**Tenure:** {tenure} months"
        )

        st.write(
            f"**Payment Method:** {payment_method}"
        )


    with summary_col2:

        st.write(
            f"**Monthly Charges:** "
            f"${monthly_charges:,.2f}"
        )

        st.write(
            f"**Total Charges:** "
            f"${total_charges:,.2f}"
        )

        st.write(
            f"**Paperless Billing:** {paperless_billing}"
        )

        st.write(
            f"**Risk Level:** {risk_level}"


        )


    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    with st.expander("🤖 Model Information"):

        st.write(
            "Prediction Model: Random Forest Classifier"
        )

        st.write(
            "The model was trained using telecom customer "
            "demographic, service, contract, and billing data."
        )

        st.write(
            "SHAP explainability was used during model "
            "analysis to understand feature importance."
        )

# ============================================================
# MODEL PERFORMANCE
# ============================================================

st.header("🤖 Model Performance")

results_path = (
    BASE_DIR
    / "data"
    / "processed"
    / "model_results.csv"
)

if results_path.exists():

    results_df = pd.read_csv(
        results_path
    )

    # --------------------------------------------------------
    # Performance Metrics
    # --------------------------------------------------------

    best_f1 = results_df.loc[
        results_df["F1 Score"].idxmax()
    ]

    best_auc = results_df.loc[
        results_df["ROC-AUC"].idxmax()
    ]

    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.metric(
            "Best F1 Score",
            f"{best_f1['F1 Score']:.2%}",
            best_f1["Model"]
        )

    with metric2:

        st.metric(
            "Best ROC-AUC",
            f"{best_auc['ROC-AUC']:.2%}",
            best_auc["Model"]
        )

    with metric3:

        st.metric(
            "Best Recall",
            f"{results_df['Recall'].max():.2%}",
            results_df.loc[
                results_df["Recall"].idxmax(),
                "Model"
            ]
        )


    st.subheader("Model Comparison")

    # Format display table

    display_df = results_df.copy()

    for column in [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]:

        display_df[column] = (
            display_df[column] * 100
        ).round(2).astype(str) + "%"


    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------------
    # Model Comparison Chart
    # --------------------------------------------------------

    chart_df = results_df.set_index(
        "Model"
    )[
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ]
    ]

    st.bar_chart(
        chart_df
    )

else:

    st.info(
        "Model performance file not found."
    )

# ============================================================
# SHAP FEATURE IMPORTANCE
# ============================================================

st.header("🔍 Model Explainability")

shap_path = (
    BASE_DIR
    / "data"
    / "processed"
    / "shap_feature_importance.csv"
)

if shap_path.exists():

    shap_df = pd.read_csv(
        shap_path
    )

    shap_top = shap_df.head(10).copy()

    shap_top = shap_top.sort_values(
        "Mean_Absolute_SHAP"
    )

    st.subheader(
        "Top Features Influencing Churn Predictions"
    )

    st.bar_chart(
        shap_top.set_index(
            "Feature"
        )[
            "Mean_Absolute_SHAP"
        ]
    )

    st.caption(
        "Higher SHAP values indicate greater influence "
        "on the model's predictions."
    )

else:

    st.info(
        "SHAP results not found."
    )
# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Customer Churn Prediction • Machine Learning Project"
)