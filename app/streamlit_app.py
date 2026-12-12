from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Telecom Customer Churn Predictor",
    page_icon="📉",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent.parent
PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessor.joblib"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.joblib"
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_customer_churn.csv"


@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)
    return preprocessor, model


st.title("Telecom Customer Churn Predictor")
st.write("Enter customer subscription, service, and billing details to estimate churn risk.")

if not PREPROCESSOR_PATH.exists() or not MODEL_PATH.exists():
    st.error(
        "Missing preprocessor.joblib or best_churn_model.joblib inside models/. "
        "Run notebooks 02 and 03 first."
    )
    st.stop()

preprocessor, model = load_artifacts()
df_ref = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else None

with st.form("churn_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Account & Billing")
        tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=6)
        monthly_charges = st.number_input(
            "Monthly Charges", min_value=0.0, max_value=200.0, value=85.0, step=0.5
        )
        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            max_value=15000.0,
            value=round(tenure * monthly_charges, 2),
            step=1.0,
        )
        contract = st.selectbox(
            "Contract", ["Month-to-month", "One year", "Two year"]
        )
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    with col2:
        st.subheader("Customer Profile")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox(
            "Senior Citizen",
            options=[0, 1],
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
        )
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])

    with col3:
        st.subheader("Phone & Internet Add-Ons")
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Multiple Lines", ["No", "Yes", "No phone service"]
        )
        internet_service = st.selectbox(
            "Internet Service", ["Fiber optic", "DSL", "No"]
        )
        online_security = st.selectbox(
            "Online Security", ["No", "Yes", "No internet service"]
        )
        online_backup = st.selectbox(
            "Online Backup", ["No", "Yes", "No internet service"]
        )
        device_protection = st.selectbox(
            "Device Protection", ["No", "Yes", "No internet service"]
        )
        tech_support = st.selectbox(
            "Tech Support", ["No", "Yes", "No internet service"]
        )
        streaming_tv = st.selectbox(
            "Streaming TV", ["No", "Yes", "No internet service"]
        )
        streaming_movies = st.selectbox(
            "Streaming Movies", ["No", "Yes", "No internet service"]
        )

    submitted = st.form_submit_button("Predict Churn Risk", type="primary")

if submitted:
    tenure_group = (
        pd.cut(
            pd.Series([tenure]),
            bins=[-1, 12, 24, 48, 100],
            labels=["0-12m", "13-24m", "25-48m", "49m+"],
        )
        .astype(str)
        .iloc[0]
    )

    input_df = pd.DataFrame(
        [
            {
                "gender": str(gender),
                "SeniorCitizen": int(senior_citizen),
                "Partner": str(partner),
                "Dependents": str(dependents),
                "tenure": int(tenure),
                "PhoneService": str(phone_service),
                "MultipleLines": str(multiple_lines),
                "InternetService": str(internet_service),
                "OnlineSecurity": str(online_security),
                "OnlineBackup": str(online_backup),
                "DeviceProtection": str(device_protection),
                "TechSupport": str(tech_support),
                "StreamingTV": str(streaming_tv),
                "StreamingMovies": str(streaming_movies),
                "Contract": str(contract),
                "PaperlessBilling": str(paperless_billing),
                "PaymentMethod": str(payment_method),
                "MonthlyCharges": float(monthly_charges),
                "TotalCharges": float(total_charges),
                "TenureGroup": str(tenure_group),
            }
        ]
    )

    if df_ref is not None:
        expected_cols = [
            c for c in df_ref.columns if c not in ["customerID", "Churn", "Churn_Flag"]
        ] + ["TenureGroup"]
        input_df = input_df[expected_cols]

    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    for col in input_df.columns:
        if col not in numeric_cols:
            input_df[col] = input_df[col].astype(str)

    X_input_proc = preprocessor.transform(input_df)

    X_input_proc = preprocessor.transform(input_df)
    churn_prob = float(model.predict_proba(X_input_proc)[0, 1])

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Churn Probability", f"{churn_prob * 100:.1f}%")

    if churn_prob >= 0.50:
        risk_label = "High Risk"
    elif churn_prob >= 0.35:
        risk_label = "Medium Risk"
    else:
        risk_label = "Low Risk"

    m2.metric("Risk Tier", risk_label)
    m3.metric("Tenure Bucket", tenure_group)

    if churn_prob >= 0.50:
        st.warning(
            "High likelihood of churn — consider contract incentives, retention offers, "
            "or proactive tech support outreach."
        )
    elif churn_prob >= 0.35:
        st.info(
            "Moderate churn risk — worth checking billing or offering support/add-on options."
        )
    else:
        st.success("Low churn risk — customer profile looks relatively stable.")