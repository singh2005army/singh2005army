import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib

# Load assets
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

model = joblib.load(MODEL_DIR / "churn_model.pkl")
model_columns = joblib.load(MODEL_DIR / "model_columns.pkl")

st.set_page_config(page_title="Churn Predictor", layout="wide")

st.title("📊 Customer Churn Prediction System")
st.markdown("Enter customer details to predict the likelihood of them leaving the service.")

# Create two columns for input fields
col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    monthly_charges = st.number_input("Monthly Charges ($)", value=50.0)

with col2:
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
    total_charges = st.number_input("Total Charges ($)", value=500.0)

# Create a Dictionary for the raw input
input_dict = {
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "InternetService": internet,
    "PaymentMethod": payment
}

# Pre-processing function to match Training Data
def preprocess_input(data_dict, model_cols):
    df_input = pd.DataFrame([data_dict])
    df_processed = pd.get_dummies(df_input)

    final_df = pd.DataFrame(columns=model_cols)

    for col in model_cols:
        if col in df_processed.columns:
            final_df.loc[0, col] = df_processed.loc[0, col]
        else:
            final_df.loc[0, col] = 0

    # Convert all columns to numeric (float)
    final_df = final_df.astype(float)

    return final_df


if st.button("Analyze Customer"):
    processed_data = preprocess_input(input_dict, model_columns)

    # Make Prediction
    probability = model.predict_proba(processed_data)[0][1]

    st.divider()

    if probability >= 0.70:
        st.error("### ⚠️ High Risk: Customer likely to Churn")
    elif probability >= 0.40:
        st.warning("### 🟠 Medium Risk: Customer may Churn")
    else:
        st.success("### ✅ Low Risk: Customer likely to Stay")

    st.write(f"Churn Probability: **{probability:.2%}**")

    # Display some insights
    if contract == "Month-to-month":
        strategy = "Offer a long-term contract discount."
    else:
        strategy = "Maintain current relationship quality."

    st.info(f"💡 **Strategy:** {strategy}")