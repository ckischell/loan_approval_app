import streamlit as st
import pickle
import pandas as pd
import sklearn

# Load the trained model from the same folder
with open("my_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("Loan Approval & Lender Optimizer")
st.header("Enter Loan Applicant's Details")

# Numeric inputs
fico = st.slider("FICO Score", min_value=300, max_value=850, value=700, step=5)
req_amount = st.slider("Requested Loan Amount ($)", min_value=1000, max_value=100000, value=15000, step=500)
income = st.number_input("Monthly Gross Income ($)", min_value=500, max_value=50000, value=5000, step=250)
housing = st.number_input("Monthly Housing Payment ($)", min_value=0, max_value=20000, value=1500, step=100)

# Categorical inputs
reason = st.selectbox("Reason for Loan", ["debt_consolidation", "home_improvement", "major_purchase", "medical", "other"])
emp_status = st.selectbox("Employment Status", ["full_time", "part_time", "self_employed", "unemployed"])
emp_sector = st.selectbox("Employment Sector", ["Healthcare", "Technology", "Finance", "Retail", "Education", "Unknown"])

# Match lender labels automatically to what the model was trained on
model_cols = list(getattr(model, "feature_names_in_", []))
if any("Lender_Lender A" in col for col in model_cols):
    bounties = {"Lender A": 250, "Lender B": 350, "Lender C": 150}
else:
    bounties = {"A": 250, "B": 350, "C": 150}

if st.button("Evaluate Loan & Recommend Lender"):
    best_lender = None
    best_ev = -1
    results = []

    for lender, bounty in bounties.items():
        input_data = pd.DataFrame({
            "Requested_Loan_Amount": [req_amount],
            "Granted_Loan_Amount": [req_amount],
            "FICO_score": [fico],
            "Monthly_Gross_Income": [income],
            "Monthly_Housing_Payment": [housing],
            "Reason": [reason],
            "Employment_Status": [emp_status],
            "Employment_Sector": [emp_sector],
            "Lender": [lender],
            "Housing_to_Income_Ratio": [housing / (income + 1)],
            "Loan_to_Income_Ratio": [req_amount / ((income * 12) + 1)]
        })

        if hasattr(model, "named_steps"):
            input_final = input_data
        else:
            input_encoded = pd.get_dummies(
                input_data, columns=["Reason", "Employment_Status", "Employment_Sector", "Lender"]
            )
            for col in model_cols:
                if col not in input_encoded.columns:
                    input_encoded[col] = 0
            input_final = input_encoded[model_cols]

        prob = float(model.predict_proba(input_final)[0][1])
        ev = prob * bounty
        display_name = lender if lender.startswith("Lender") else f"Lender {lender}"
        results.append((display_name, prob, bounty, ev))

        if ev > best_ev:
            best_ev = ev
            best_lender = display_name

    st.success(f"Recommended Priority: **{best_lender}** (Expected Payout: **${best_ev:.2f}**)")
    for display_name, prob, bounty, ev in results:
        st.write(f"**{display_name}:** {prob*100:.1f}% Approval Odds | ${bounty} Bounty | **${ev:.2f} Expected Payout**")