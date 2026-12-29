"""Loan approval dashboard."""
import json
from pathlib import Path
import numpy as np
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

FOLDER = Path(__file__).parent
QUESTIONS = {
    "person_age": "Age", "person_education": "Education", "person_income": "Income",
    "person_emp_exp": "Work experience", "person_home_ownership": "Home", "loan_amnt": "Loan amount",
    "loan_intent": "Loan purpose", "loan_int_rate": "Interest rate",
    "loan_percent_income": "Loan compared with income", "cb_person_cred_hist_length": "Credit history",
    "credit_score": "Credit score", "previous_loan_defaults_on_file": "Past default",
}

st.set_page_config(page_title="Bank of Kigali Loan Approval", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(FOLDER / "model.joblib")
    info = json.loads((FOLDER / "model_info.json").read_text())
    return model, info


model, info = load_model()

st.title("Loan approval demo")
st.caption(f"Model: {info['name']}, version {info['version']}. "
           "Internship exercise on public data. Not a real bank decision.")

left, right = st.columns(2)

with left:
    st.subheader("Applicant")
    with st.form("applicant"):
        age = st.number_input("Age", 18, 100, 27)
        education = st.selectbox("Education", ["High School", "Associate", "Bachelor", "Master", "Doctorate"], index=2)
        income = st.number_input("Yearly income", 5000, 5000000, 60000, step=1000)
        experience = st.number_input("Years of work experience", 0, 80, 5)
        home = st.selectbox("Home", ["RENT", "MORTGAGE", "OWN", "OTHER"])
        amount = st.number_input("Loan amount", 500, 100000, 10000, step=500)
        intent = st.selectbox("Loan purpose", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL",
                                               "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"])
        rate = st.slider("Interest rate (%)", 5.0, 22.0, 11.0, step=0.1)
        history = st.number_input("Years of credit history", 0, 60, 5)
        score = st.slider("Credit score", 300, 850, 630)
        past_default = st.radio("Failed to repay a loan before?", ["No", "Yes"], horizontal=True)
        submitted = st.form_submit_button("Check this application")

with right:
    st.subheader("Model's answer")
    if not submitted:
        st.info("Fill in the form and press the button.")
    else:
        applicant = pd.DataFrame([{
            "person_age": float(age), "person_education": education, "person_income": float(income),
            "person_emp_exp": experience, "person_home_ownership": home, "loan_amnt": float(amount),
            "loan_intent": intent, "loan_int_rate": rate,
            "loan_percent_income": round(amount / income, 2),
            "cb_person_cred_hist_length": float(history), "credit_score": score,
            "previous_loan_defaults_on_file": past_default,
        }])
        probability = float(model.predict_proba(applicant)[0, 1])
        approved = probability >= info["threshold"]

        if approved:
            st.success("Model suggests: APPROVE")
        else:
            st.error("Model suggests: REJECT")
        st.metric("Probability of approval", f"{probability:.0%}")
        st.caption(f"The model approves from {info['threshold']:.0%} upwards.")

        st.markdown("**Why?** Green pushes towards approval, orange towards rejection.")
        ready = model.named_steps["prepare"].transform(applicant)
        values = shap.TreeExplainer(model.named_steps["model"])(ready)[0]
        start = 1 / (1 + np.exp(-float(values.base_values)))

        # Add up the pushes that belong to the same question on the form
        pushes = pd.Series(values.values, index=ready.columns)
        reasons = pushes.groupby(lambda column: next(
            label for prefix, label in QUESTIONS.items() if column.startswith(prefix))).sum()
        reasons = reasons[reasons.abs().sort_values().index]

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(reasons.index, reasons.values, color=np.where(reasons > 0, "#1b7837", "#d95f02"))
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title("How each answer moved the decision")
        ax.set_xlabel("Towards rejection  <   strength of the push   >  Towards approval")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"The starting point is {start:.0%}. After adding every push, "
                   f"this applicant ends at {probability:.0%}. Approval needs {info['threshold']:.0%}.")
        st.warning(
    "This model learned from a public dataset where lower income and higher interest "
    "often lead to 'approved'. A real bank would usually expect the opposite, so the "
    "label may really mean 'defaulted'. Please don't use this for real decisions."
)