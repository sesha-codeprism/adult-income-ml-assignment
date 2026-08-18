"""
Run this script on BITS Virtual Lab to generate the required screenshot.
It trains all 5 models, prints the metrics table, and saves everything.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score, matthews_corrcoef)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("BITS WILP - NSP4 ML Assignment 2")
print("Adult Income Classification - Training Script")
print("="*60)

columns = ['age', 'workclass', 'fnlwgt', 'education', 'education-num',
           'marital-status', 'occupation', 'relationship', 'race', 'sex',
           'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income']

# Expect adult.data and adult.test in the same folder (download from UCI if needed)
train = pd.read_csv('adult.data', header=None, names=columns, na_values=' ?', skipinitialspace=True)
test = pd.read_csv('adult.test', header=None, names=columns, na_values=' ?', skipinitialspace=True, skiprows=1)
test['income'] = test['income'].str.replace('.', '', regex=False)

full = pd.concat([train, test], ignore_index=True).dropna()
full['income'] = (full['income'] == '>50K').astype(int)

feature_cols = [c for c in full.columns if c != 'income']
cat_cols = full[feature_cols].select_dtypes(include=['object']).columns.tolist()

encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    full[col] = le.fit_transform(full[col].astype(str))
    encoders[col] = le

X = full[feature_cols]
y = full['income']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=7),
    'Naive Bayes': GaussianNB(),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
}

print("\nTraining models and computing metrics...\n")
results = []
os.makedirs('model', exist_ok=True)

for name, model in models.items():
    if name in ['Logistic Regression', 'KNN']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)

    results.append([name, round(acc,4), round(auc,4), round(prec,4),
                    round(rec,4), round(f1,4), round(mcc,4)])
    
    safe = name.lower().replace(' ', '_')
    joblib.dump(model, f'model/{safe}.pkl')
    print(f"{name:22s} | Acc: {acc:.4f} | AUC: {auc:.4f} | F1: {f1:.4f} | MCC: {mcc:.4f}")

joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(encoders, 'model/encoders.pkl')
joblib.dump(feature_cols, 'model/feature_cols.pkl')

test_df = X_test.copy()
test_df['income'] = y_test.values
test_df.to_csv('test_data.csv', index=False)

print("\n" + "="*60)
print("FINAL METRICS TABLE")
print("="*60)
print(f"{'Model':<22} {'Acc':>8} {'AUC':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'MCC':>8}")
print("-"*70)
for r in results:
    print(f"{r[0]:<22} {r[1]:>8.4f} {r[2]:>8.4f} {r[3]:>8.4f} {r[4]:>8.4f} {r[5]:>8.4f} {r[6]:>8.4f}")

print("\nAll models saved in model/ folder.")
print("test_data.csv saved.")
print("Screenshot this terminal output for the assignment.")
print("="*60)
