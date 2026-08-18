import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score, matthews_corrcoef,
                             confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Adult Income Classifier | BITS WILP",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        color: #e2e8f0;
    }
    .glass-card {
        background: rgba(255, 255, 255, 0.07);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.12);
        padding: 1.5rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(12px);
        border-radius: 12px;
        padding: 12px 16px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-weight: 600;
    }
    section[data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.85);
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    h1, h2, h3 {
        color: #f1f5f9 !important;
        font-weight: 600;
    }
    .stAlert {
        background: rgba(255, 255, 255, 0.06) !important;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
    }
    [data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 8px;
    }
    .stSelectbox > div > div {
        background: rgba(255, 255, 255, 0.07);
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="glass-card" style="text-align:center; padding: 1.8rem 1.5rem;">
    <h1 style="margin:0; font-size:2.1rem; letter-spacing:-0.5px;">Adult Income Prediction</h1>
    <p style="margin:0.4rem 0 0 0; color:#94a3b8; font-size:1.05rem;">
        BITS WILP • NSP4 ML Assignment 2 • Binary Classification
    </p>
</div>
""", unsafe_allow_html=True)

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
    st.error(f"Could not load models. Make sure the model/ folder is present. Error: {e}")
    st.stop()

with st.sidebar:
    st.markdown("### Controls")
    uploaded_file = st.file_uploader(
        "Upload Test CSV",
        type=["csv"],
        help="Must contain the same 14 features. Target column 'income' is optional."
    )
    model_name = st.selectbox("Select Model", list(models.keys()))
    st.markdown("---")
    st.caption("If no file is uploaded, the built-in held-out test set is used.")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success(f"Uploaded file loaded • {df.shape[0]} rows")
else:
    df = pd.read_csv("test_data.csv")
    st.info("Using built-in test_data.csv (held-out set)")

required = set(feature_cols)
if not required.issubset(set(df.columns)):
    st.error(f"Missing required columns.\nRequired: {feature_cols}")
    st.stop()

X = df[feature_cols]
has_target = "income" in df.columns
y_true = df["income"] if has_target else None

model = models[model_name]
if model_name in ["Logistic Regression", "KNN"]:
    X_proc = scaler.transform(X)
else:
    X_proc = X

y_pred = model.predict(X_proc)
y_proba = model.predict_proba(X_proc)[:, 1]

st.markdown(f"### Results — **{model_name}**")

if has_target:
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Accuracy", f"{acc:.4f}")
    c2.metric("AUC", f"{auc:.4f}")
    c3.metric("Precision", f"{prec:.4f}")
    c4.metric("Recall", f"{rec:.4f}")
    c5.metric("F1 Score", f"{f1:.4f}")
    c6.metric("MCC", f"{mcc:.4f}")

    st.markdown("---")
    col_left, col_right = st.columns([1, 1.1])

    with col_left:
        st.markdown("#### Confusion Matrix")
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4), facecolor='none')
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["≤50K", ">50K"],
                    yticklabels=["≤50K", ">50K"],
                    ax=ax, cbar=False)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_facecolor('none')
        fig.patch.set_alpha(0)
        st.pyplot(fig, transparent=True)

    with col_right:
        st.markdown("#### Classification Report")
        report = classification_report(y_true, y_pred,
                                       target_names=["≤50K", ">50K"],
                                       output_dict=False)
        st.code(report, language=None)

else:
    st.warning("No 'income' column found → showing predictions only.")
    st.dataframe(
        pd.DataFrame({
            "prediction": y_pred[:25],
            "probability_>50K": y_proba[:25].round(4)
        }),
        use_container_width=True
    )

st.markdown("""
<div style="margin-top:2rem; text-align:center; color:#64748b; font-size:0.85rem;">
    Models trained on UCI Adult dataset • Label Encoding + Standard Scaling where required<br>
    Assignment prepared for BITS WILP NSP4
</div>
""", unsafe_allow_html=True)
