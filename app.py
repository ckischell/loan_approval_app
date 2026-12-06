import streamlit as st
import pickle
import pandas as pd

# Load the trained model
with open("my_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("Loan Approval & Lender Optimizer")
st.header("Enter Loan Applicant's Details")

# Numeric & binary inputs matching model features
fico = st.slider("FICO Score", min_value=300, max_value=850, value=680, step=5)
req_amount = st.slider("Requested Loan Amount ($)", min_value=1000, max_value=100000, value=20000, step=500)
income = st.number_input("Monthly Gross Income ($)", min_value=500, max_value=50000, value=4500, step=250)
housing = st.number_input("Monthly Housing Payment ($)", min_value=0, max_value=20000, value=1500, step=100)
bankrupt = st.selectbox("Ever Bankrupt or Foreclosed?", ["No", "Yes"])

# Categorical inputs matching exact training categories
reason_map = {
    "Debt Consolidation": "Reason_debt_conslidation",
    "Credit Card Refinancing": "Reason_credit_card_refinancing",
    "Home Improvement": "Reason_home_improvement",
    "Major Purchase": "Reason_major_purchase",
    "Other": "Reason_other",
    "Auto / Baseline": None,
}
reason = st.selectbox("Reason for Loan", list(reason_map.keys()))

emp_status_map = {
    "Full-Time": None,
    "Part-Time": "Employment_Status_part_time",
    "Unemployed": "Employment_Status_unemployed",
}
emp_status = st.selectbox("Employment Status", list(emp_status_map.keys()))

sector_map = {
    "Information Technology": "Employment_Sector_information_technology",
    "Health Care": "Employment_Sector_health_care",
    "Financials": "Employment_Sector_financials",
    "Consumer Discretionary": "Employment_Sector_consumer_discretionary",
    "Consumer Staples": "Employment_Sector_consumer_staples",
    "Communication Services": "Employment_Sector_communication_services",
    "Industrials": "Employment_Sector_industrials",
    "Energy": "Employment_Sector_energy",
    "Materials": "Employment_Sector_materials",
    "Real Estate": "Employment_Sector_real_estate",
    "Utilities": "Employment_Sector_utilities",
    "Other / Baseline": None,
}
sector = st.selectbox("Employment Sector", list(sector_map.keys()))

bounties = {"Lender A": 250, "Lender B": 350, "Lender C": 150}
model_cols = list(model.feature_names_in_)

if st.button("Evaluate Loan & Recommend Lender"):
    best_lender = None
    best_ev = -1
    results = []

    for lender_name, bounty in bounties.items():
        # Start with all model columns initialized to 0
        row = {col: 0 for col in model_cols}

        # Set numeric and binary values
        # Set standardized numeric and binary values (matching StandardScaler training data)
        row["Requested_Loan_Amount"] = (req_amount - 74503.09) / 226485.6321002888
        row["FICO_score"] = (fico - 629.3381529411764) / 88.68420141534544
        row["Monthly_Gross_Income"] = (income - 5808.783776470588) / 2988.185273809977
        row["Monthly_Housing_Payment"] = (housing - 1888.90072) / 3431.9242822367564
        row["Ever_Bankrupt_or_Foreclose"] = 1 if bankrupt == "Yes" else 0

        # Set one-hot encoded categorical flags
        if reason_map[reason]:
            row[reason_map[reason]] = 1
        if emp_status_map[emp_status]:
            row[emp_status_map[emp_status]] = 1
        if sector_map[sector]:
            row[sector_map[sector]] = 1

        # Set Lender flag (Lender A is baseline where both Lender_B and Lender_C are 0)
        if lender_name == "Lender B":
            row["Lender_B"] = 1
        elif lender_name == "Lender C":
            row["Lender_C"] = 1

        input_df = pd.DataFrame([row])[model_cols]
        prob = float(model.predict_proba(input_df)[0][1])
        ev = prob * bounty
        results.append((lender_name, prob, bounty, ev))

        if ev > best_ev:
            best_ev = ev
            best_lender = lender_name

    st.success(f"Recommended Priority: **{best_lender}** (Expected Payout: **${best_ev:.2f}**)")
    for lender_name, prob, bounty, ev in results:
        st.write(f"**{lender_name}:** {prob*100:.1f}% Approval Odds | ${bounty} Bounty | **${ev:.2f} Expected Payout**")