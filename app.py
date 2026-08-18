import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score, matthews_corrcoef,
                             confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Adult Income Classification - ML Assignment", layout="wide")

st.title("Adult Income Prediction - Classification Models Demo")
st.markdown("**BITS WILP NSP4 ML Assignment 2** | Dataset: UCI Adult Income (Binary Classification)")
st.markdown("---")

# Load pre-trained artifacts
@st.cache_resource
def load_artifacts():
    models = {
        "Logistic Regression": joblib.load("model/logistic_regression.pkl"),
        "Decision Tree": joblib.load("model/decision_tree.pkl"),
        "KNN": joblib.load("model/knn.pkl"),
        "Naive Bayes": joblib.load("model/naive_bayes.pkl"),
        "Random Forest": joblib.load("model/random_forest.pkl"),
    }
    scaler = joblib.load("model/scaler.pkl")
    feature_cols = joblib.load("model/feature_cols.pkl")
    return models, scaler, feature_cols

try:
    models, scaler, feature_cols = load_artifacts()
except Exception as e:
    st.error(f"Could not load models. Make sure model/ folder is present. Error: {e}")
    st.stop()

# Sidebar
st.sidebar.header("Controls")
uploaded_file = st.sidebar.file_uploader("Upload Test CSV (must have same 14 features + optional income column)", type=["csv"])
model_name = st.sidebar.selectbox("Select Model", list(models.keys()))

st.sidebar.markdown("---")
st.sidebar.info("If no file is uploaded, the app uses the built-in test set (12k samples) for demonstration.")

# Load data
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success(f"Uploaded file loaded: {df.shape[0]} rows")
else:
    df = pd.read_csv("test_data.csv")
    st.info("Using built-in test_data.csv (held-out set from training)")

# Check columns
required = set(feature_cols)
if not required.issubset(set(df.columns)):
    st.error(f"Uploaded CSV is missing required columns.\nRequired: {feature_cols}")
    st.stop()

X = df[feature_cols]
has_target = "income" in df.columns
y_true = df["income"] if has_target else None

# Predict
model = models[model_name]
if model_name in ["Logistic Regression", "KNN"]:
    X_proc = scaler.transform(X)
else:
    X_proc = X

y_pred = model.predict(X_proc)
y_proba = model.predict_proba(X_proc)[:, 1]

# Display metrics
st.subheader(f"Results for: **{model_name}**")

if has_target:
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)

    col1.metric("Accuracy", f"{acc:.4f}")
    col2.metric("AUC", f"{auc:.4f}")
    col3.metric("Precision", f"{prec:.4f}")
    col4.metric("Recall", f"{rec:.4f}")
    col5.metric("F1 Score", f"{f1:.4f}")
    col6.metric("MCC", f"{mcc:.4f}")

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["<=50K", ">50K"], yticklabels=["<=50K", ">50K"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    # Classification Report
    st.subheader("Classification Report")
    report = classification_report(y_true, y_pred, target_names=["<=50K", ">50K"], output_dict=False)
    st.text(report)
else:
    st.warning("No 'income' column found in uploaded file → only predictions are shown.")
    st.write("Predictions (first 20):")
    st.dataframe(pd.DataFrame({"prediction": y_pred[:20], "probability_>50K": y_proba[:20].round(4)}))

st.markdown("---")
st.caption("Models trained on UCI Adult dataset after Label Encoding of categorical features and Standard Scaling where required. Assignment prepared for BITS WILP.")
