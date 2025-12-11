# Streamlit_App/app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO

st.set_page_config(page_title="Real Estate — EDA & Prediction", layout="wide", initial_sidebar_state="expanded")

# ---------- Config / paths ----------
MODEL_REG_PATH = "Models/rf_regressor_model.pkl"
MODEL_CLF_PATH = "Models/rf_classifier_model.pkl"
DATA_PATH = "Data/cleaned_real_estate.csv"
FEATURE_IMPORTANCES_REG = "Models/regressor_feature_importances.csv"
FEATURE_IMPORTANCES_CLF = "Models/classifier_feature_importances.csv"


# ---------- Styling ----------
def local_css():
    try:
        with open("Streamlit_App/style.css") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass

local_css()

# ---------- Caching loaders ----------
@st.cache_data(show_spinner=False)
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

@st.cache_resource
def load_models(reg_path=MODEL_REG_PATH, clf_path=MODEL_CLF_PATH):
    reg = None
    clf = None
    try:
        reg = joblib.load(reg_path)
    except Exception as e:
        st.error(f"Could not load regressor: {e}")
    try:
        clf = joblib.load(clf_path)
    except Exception as e:
        st.warning(f"Could not load classifier: {e}")
    return reg, clf

# ---------- Utility ----------
def df_to_bytes(df):
    b = BytesIO()
    df.to_csv(b, index=False)
    b.seek(0)
    return b

# ---------- Load ----------
df = load_data()
regressor, classifier = load_models()

# ---------- Sidebar: user inputs ----------
st.sidebar.header("Predictor — Input features")
with st.sidebar.form("predict_form"):
    price = st.number_input("Current Price (Lakhs)", value=float(df["Price_in_Lakhs"].median()), min_value=0.0, step=0.1, format="%.2f")
    size = st.number_input("Size (Sq Ft)", value=float(df["Size_in_SqFt"].median()), min_value=10.0, step=1.0)
    bhk = st.selectbox("BHK", options=sorted(df["BHK"].unique().tolist()), index=0)
    age = st.number_input("Age (years)", value=int(df["Age_of_Property"].median()), min_value=0, step=1)
    nearby_schools = st.slider("Nearby Schools", int(df["Nearby_Schools"].min()), int(df["Nearby_Schools"].max()), int(df["Nearby_Schools"].median()))
    nearby_hospitals = st.slider("Nearby Hospitals", int(df["Nearby_Hospitals"].min()), int(df["Nearby_Hospitals"].max()), int(df["Nearby_Hospitals"].median()))
    amenity_count = st.slider("Amenity Count", int(df["Amenity_Count"].min()), int(df["Amenity_Count"].max()), int(df["Amenity_Count"].median()))
    infra_score = st.slider("Infra Score", float(df["Infra_Score"].min()), float(df["Infra_Score"].max()), float(df["Infra_Score"].median()))
    floor_ratio = st.number_input("Floor Ratio", value=float(df["Floor_Ratio"].median()), min_value=0.01, step=0.01, format="%.2f")
    submit = st.form_submit_button("Predict")

# ---------- Header & summary metrics ----------
col1, col2, col3 = st.columns([1,1,1])
with col1:
    st.title("Real Estate — EDA & Prediction Dashboard")
with col2:
    st.markdown("")
with col3:
    st.markdown("")

c1, c2, c3 = st.columns(3)
c1.metric("Dataset shape", f"{df.shape[0]} rows, {df.shape[1]} cols")
c2.metric("Avg current price", f"{df['Price_in_Lakhs'].mean():.1f} Lakhs")
if "Future_Price_5Y" in df.columns:
    c3.metric("Avg predicted future (5Y)", f"{df['Future_Price_5Y'].mean():.1f} Lakhs")

st.markdown("---")

# ---------- EDA thumbnails ----------
st.header("EDA Thumbnails")
t1, t2 = st.columns(2)

with t1:
    st.subheader("Price Distribution")
    fig, ax = plt.subplots(figsize=(6,3))
    sns.histplot(df["Price_in_Lakhs"], bins=50, kde=True, ax=ax)
    ax.set_xlabel("Price (Lakhs)")
    st.pyplot(fig, use_container_width=True)

with t2:
    st.subheader("Size Distribution")
    fig2, ax2 = plt.subplots(figsize=(6,3))
    sns.histplot(df["Size_in_SqFt"], bins=50, kde=True, ax=ax2)
    ax2.set_xlabel("Size (Sq Ft)")
    st.pyplot(fig2, use_container_width=True)

st.markdown("---")

# ---------- Correlation heatmap ----------
st.subheader("Correlation heatmap (selected numeric features)")
corr_cols = ["Price_in_Lakhs","Size_in_SqFt","BHK","Age_of_Property","Nearby_Schools","Nearby_Hospitals","Amenity_Count","Infra_Score","Floor_Ratio"]
corr_df = df[corr_cols].corr()
fig3, ax3 = plt.subplots(figsize=(8,4))
sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", ax=ax3)
st.pyplot(fig3, use_container_width=True)

st.markdown("---")

# ---------- Feature importances (tables) ----------
st.header("Model Feature Importances")
imp_col1, imp_col2 = st.columns(2)

with imp_col1:
    st.subheader("Regressor importances")
    try:
        imp_reg = pd.read_csv(FEATURE_IMPORTANCES_REG)
        st.dataframe(imp_reg.sort_values("importance", ascending=False).reset_index(drop=True), height=220)
    except Exception:
        st.info("Regressor feature importances not found.")

with imp_col2:
    st.subheader("Classifier importances")
    try:
        imp_clf = pd.read_csv(FEATURE_IMPORTANCES_CLF)
        st.dataframe(imp_clf.sort_values("importance", ascending=False).reset_index(drop=True), height=220)
    except Exception:
        st.info("Classifier feature importances not found.")

st.markdown("---")

# ---------- Prediction logic ----------
def make_prediction(arr):
    if regressor is None:
        st.error("Regression model not loaded.")
        return None, None
    X = np.array(arr).reshape(1, -1)
    pred_price = float(regressor.predict(X)[0])
    pred_cls = None
    if classifier is not None:
        pred_cls = int(classifier.predict(X)[0])
    return pred_price, pred_cls

if submit:
    features_vector = [price, size, bhk, age, nearby_schools, nearby_hospitals, amenity_count, infra_score, floor_ratio]
    with st.spinner("Running model..."):
        pred_price, pred_cls = make_prediction(features_vector)

    if pred_price is not None:
        st.success(f"📊 **Predicted Future Price (5 years): ₹ {pred_price:.2f} Lakhs**")
        if pred_cls is not None:
            lbl = "✅ Good Investment" if pred_cls == 1 else "❌ Not Recommended"
            st.markdown(f"### Investment grade: **{lbl}**")
        # Show comparable range: +/- 10%
        low = pred_price * 0.9
        high = pred_price * 1.1
        st.info(f"Comparable predicted range (±10%): {low:.2f} — {high:.2f} Lakhs")

        # Save a small report to download
        out_df = pd.DataFrame([{
            "Price_in_Lakhs": price,
            "Size_in_SqFt": size,
            "BHK": bhk,
            "Age_of_Property": age,
            "Nearby_Schools": nearby_schools,
            "Nearby_Hospitals": nearby_hospitals,
            "Amenity_Count": amenity_count,
            "Infra_Score": infra_score,
            "Floor_Ratio": floor_ratio,
            "Pred_FuturePrice_5Y": pred_price,
            "Pred_Good_Investment": pred_cls
        }])
        btn = st.download_button("Download prediction (CSV)", data=df_to_bytes(out_df), file_name="prediction_record.csv", mime="text/csv")
else:
    st.info("Adjust inputs in the left panel and click Predict to get a forecast and investment suggestion.")

st.markdown("---")

# ---------- Additional utility panels ----------
st.header("Quick Data Export & Samples")
cA, cB = st.columns([1,2])
with cA:
    st.subheader("Sample rows")
    st.dataframe(df.sample(5).reset_index(drop=True), height=200)
with cB:
    st.subheader("Download cleaned dataset")
    st.download_button("Download CSV", data=df_to_bytes(df), file_name="cleaned_real_estate.csv", mime="text/csv")

st.markdown("---")
st.caption("Note: models are loaded from the local Models/ directory. If your app shows perfect R² or suspiciously low errors, please mention potential data leakage or target leakage in the project report (we can help with that note).")
