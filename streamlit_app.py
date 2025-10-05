import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px

st.set_page_config(page_title="Telecom Churn Dashboard", layout="wide")

ART_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
MODEL_PATH = os.path.join(ART_DIR, "model_pipeline.joblib")
SCHEMA_PATH = os.path.join(ART_DIR, "schema.joblib")

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    schema = joblib.load(SCHEMA_PATH)
    return model, schema

@st.cache_data
def load_data():
    # Expect notebook to have generated df_targets.csv for the app, else load the raw csv
    path_targets = os.path.join(os.path.dirname(__file__), "df_targets.csv")
    if os.path.exists(path_targets):
        return pd.read_csv(path_targets, parse_dates=["date"]) 
    raw = pd.read_csv(os.path.join(os.path.dirname(__file__), "telecom_data.csv"))
    return raw

st.title("Telecom Market Share Churn Prediction")
st.markdown("Predict churn probability per operator and circle; explore trends and recent risks.")

model, schema = load_model()
df = load_data()

if "churn_binary" in df.columns:
    st.metric("Total records", len(df))
else:
    st.warning("df_targets.csv not found; limited view of raw data.")

if "service_provider" in df.columns and "circle" in df.columns:
    col1, col2, col3 = st.columns(3)
    with col1:
        op = st.selectbox("Service Provider", sorted(df["service_provider"].dropna().unique().tolist()))
    with col2:
        circle = st.selectbox("Circle", sorted(df["circle"].dropna().unique().tolist()))
    with col3:
        n_recent = st.slider("Months to show", 6, 36, 12)

    subset = df[(df["service_provider"] == op) & (df["circle"] == circle)].copy()
    if not subset.empty and set(schema["feature_cols_num"] + schema["feature_cols_cat"]).issubset(subset.columns):
        X = subset[schema["feature_cols_num"] + schema["feature_cols_cat"]]
        subset["churn_prob"] = model.predict_proba(X)[:, 1]
        subset = subset.sort_values("date").tail(n_recent)
        fig = px.line(subset, x="date", y="churn_prob", title="Recent churn probability")
        st.plotly_chart(fig, use_container_width=True)
        if "value" in subset.columns:
            fig2 = px.line(subset, x="date", y="value", title="Subscribers")
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Insufficient engineered features; generate df_targets.csv from the notebook.")
