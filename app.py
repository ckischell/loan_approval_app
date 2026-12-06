# -*- coding: utf-8 -*-
"""
BUS 458: Analytics - From Data to Decisions
Streamlit Interactive Deployment Template: Loan Approval & Lender Evaluation
"""

import streamlit as st
import pickle
import pandas as pd
import sklearn 

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & MODEL LOADING
# ---------------------------------------------------------
st.set_page_config(page_title="Loan Approval Decision", page_icon="🏦", layout="wide")

# Updated way to load for performance (Essential for GitHub/Streamlit Cloud deployment)
@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

st.title("Loan Approval & Lender Scoring Dashboard")
st.write("BUS 458 Interactive Decision Tool")
st.divider()

# ---------------------------------------------------------
# 2. INPUT FORM (3-COLUMN LAYOUT)
# ---------------------------------------------------------
st.subheader("Applicant Financial Profile")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("##### Loan & Credit")
    req_amount = st.number_input("Requested Loan Amount ($)", min_value=1000, max_value=500000, value=20000, step=1000)
    fico = st.slider("FICO Score", min_value=300, max_value=850, value=680, step=5)
    bankrupt = st.selectbox("Ever Bankrupt or Foreclosed?", ["No", "Yes"])

with col2:
    st.markdown("##### Income & Housing")
    income = st.number_input("Monthly Gross Income ($)", min_value=500.0, max_value=50000.0, value=4500.0, step=250.0)
    housing = st.number_input("Monthly Housing Payment ($)", min_value=0.0, max_value=20000.0, value=1500.0, step=100.0)

with col3:
    st.markdown("##### Reason & Employment")
    reason = st.selectbox(
        "Reason for Loan",
        ["debt_conslidation", "credit_card_refinancing", "home_improvement", "major_purchase", "other", "auto"]
    )
    emp_status = st.selectbox("Employment Status", ["full_time", "part_time", "unemployed"])
    sector = st.selectbox(
        "Employment Sector",
        [
            "information_technology", "health_care", "financials", "consumer_discretionary",
            "consumer_staples", "communication_services", "industrials", "energy",
            "materials", "real_estate", "utilities", "other"
        ]
    )

# ---------------------------------------------------------
# 3. DATA PREPROCESSING
# ---------------------------------------------------------
# Standardize numeric columns to match StandardScaler used during training
req_amount_scaled = (req_amount - 74503.09) / 226485.6321002888
fico_scaled = (fico - 629.3381529411764) / 88.68420141534544
income_scaled = (income - 5808.783776470588) / 2988.185273809977
housing_scaled = (housing - 1888.90072) / 3431.9242822367564
bankrupt_num = 1 if bankrupt == "Yes" else 0

def prepare_lender_data(lender_choice):
    # Assemble the live user inputs into a 1-row DataFrame
    input_data = pd.DataFrame({
        "Requested_Loan_Amount": [req_amount_scaled],
        "FICO_score": [fico_scaled],
        "Monthly_Gross_Income": [income_scaled],
        "Monthly_Housing_Payment": [housing_scaled],
        "Ever_Bankrupt_or_Foreclose": [bankrupt_num],
        "Reason": [reason],
        "Employment_Status": [emp_status],
        "Employment_Sector": [sector],
        "Lender": [lender_choice]
    })

    # One-hot encode categorical variables
    input_data_encoded = pd.get_dummies(
        input_data,
        columns=["Reason", "Employment_Status", "Employment_Sector", "Lender"]
    )

    # Align columns to match the exact schema the model saw during training
    model_columns = model.feature_names_in_
    for col in model_columns:
        if col not in input_data_encoded.columns:
            input_data_encoded[col] = 0

    # Reorder columns to match training order exactly
    return input_data_encoded[model_columns]

# ---------------------------------------------------------
# 4. PREDICTION & BUSINESS LOGIC
# ---------------------------------------------------------
st.divider()

if st.button("Evaluate Loan Application", type="primary", use_container_width=True):
    bounties = {"A": 250, "B": 350, "C": 150}
    best_lender = None
    best_payout = -1.0

    for lender, bounty in bounties.items():
        input_data_encoded = prepare_lender_data(lender)

        # Get both the 0/1 prediction AND the raw probability
        prediction = model.predict(input_data_encoded)[0]
        probabilities = model.predict_proba(input_data_encoded)[0]

        # probabilities[1] is the exact probability of Approval (Class 1)
        approval_odds = probabilities[1]
        expected_payout = approval_odds * bounty

        st.write(
            f"**Lender {lender}:** {approval_odds*100:.1f}% Approval Odds | "
            f"${bounty} Bounty | **${expected_payout:.2f} Expected Payout**"
        )

        if expected_payout > best_payout:
            best_payout = expected_payout
            best_lender = lender

    st.divider()
    if best_payout > 0:
        st.success(f"Recommended Priority: **Lender {best_lender}** 💵 (Expected Payout: **${best_payout:.2f}**)")
    else:
        st.error("The prediction is: **Declined Across All Lenders** 🚫 (0% Approval Odds)")