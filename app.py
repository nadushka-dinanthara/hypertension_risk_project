import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Hypertension Risk Dashboard",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Hypertension 6-Month Risk Prediction Dashboard")

# ----------------------------
# Load Model
# ----------------------------
if not os.path.exists("models/random_forest_model.pkl"):
    st.error("Model not found! Run main.py first.")
    st.stop()

rf = joblib.load("models/random_forest_model.pkl")

# ----------------------------
# Load Data
# ----------------------------
if os.path.exists("data/processed/features.csv"):
    df = pd.read_csv("data/processed/features.csv")
else:
    st.error("features.csv not found! Run main.py first.")
    st.stop()

# ----------------------------
# Predict Risk
# ----------------------------
X = df.drop(['patient_id'], axis=1, errors='ignore')
probs = rf.predict_proba(X)[:,1]
df['risk_score'] = probs
df['risk_level'] = pd.cut(
    probs,
    bins=[0,0.3,0.6,1],
    labels=['Low','Medium','High']
)

# ----------------------------
# KPI SECTION
# ----------------------------
total_patients = len(df)
high_risk = (df['risk_level'] == "High").sum()
medium_risk = (df['risk_level'] == "Medium").sum()
low_risk = (df['risk_level'] == "Low").sum()
avg_risk = df['risk_score'].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Patients", total_patients)
col2.metric("High Risk Patients", high_risk)
col3.metric("Medium Risk Patients", medium_risk)
col4.metric("Average Risk Score", f"{avg_risk:.2f}")

st.markdown("---")

# ----------------------------
# Risk Distribution Chart
# ----------------------------
st.subheader("📊 Risk Level Distribution")

fig, ax = plt.subplots()
df['risk_level'].value_counts().plot(kind='bar', ax=ax)
ax.set_xlabel("Risk Level")
ax.set_ylabel("Number of Patients")
st.pyplot(fig)

st.markdown("---")

# ----------------------------
# High Risk Filter Section
# ----------------------------
st.subheader("🔍 Patient Risk Table")

risk_filter = st.selectbox(
    "Filter by Risk Level",
    ["All", "High", "Medium", "Low"]
)

if risk_filter != "All":
    filtered_df = df[df['risk_level'] == risk_filter]
else:
    filtered_df = df

st.dataframe(
    filtered_df[['patient_id', 'risk_score', 'risk_level']],
    use_container_width=True
)

# ----------------------------
# Download Option
# ----------------------------
csv = df.to_csv(index=False).encode("utf-8")
st.download_button(
    "📥 Download Full Risk Report",
    data=csv,
    file_name="hypertension_risk_report.csv",
    mime="text/csv"
)