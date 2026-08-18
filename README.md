# Adult Income Classification - ML Assignment (BITS WILP NSP4)

## a. Problem statement
Predict whether an individual's annual income exceeds $50,000 based on demographic and employment attributes using multiple classical machine learning classification models. This is a binary classification task on the well-known UCI Adult dataset. The goal is to compare five different classifiers on the same data and deploy an interactive Streamlit application that allows users to upload test data, select a model, and view evaluation metrics along with the confusion matrix.

## b. Dataset description
- **Source**: UCI Machine Learning Repository – Adult (Census Income) dataset  
  https://archive.ics.uci.edu/ml/datasets/adult
- **Original size**: 48,842 instances (train + test combined after cleaning)
- **Number of features used**: 14
  - age, workclass, fnlwgt, education, education-num, marital-status, occupation, relationship, race, sex, capital-gain, capital-loss, hours-per-week, native-country
- **Target**: income (binary) – `<=50K` (0) or `>50K` (1)
- **Preprocessing performed**:
  - Removed rows containing missing values (originally marked as `?`)
  - Label-encoded all categorical features
  - Stratified train-test split (75% / 25%)
  - StandardScaler applied for Logistic Regression and KNN
- **Final train set**: 36,631 samples  
- **Final test set**: 12,211 samples (saved as `test_data.csv`)

This dataset satisfies the assignment constraints (minimum 12 features and 500 instances).

## c. Github Repository Link
https://github.com/sesha-codeprism/adult-income-ml-assignment

*(Replace with your actual public repository link after pushing)*

## d. Models used

### Comparison Table of Evaluation Metrics (on held-out test set)

| ML Model Name          | Accuracy | AUC    | Precision | Recall | F1     | MCC    |
|------------------------|----------|--------|-----------|--------|--------|--------|
| Logistic Regression    | 0.8244   | 0.8505 | 0.7103    | 0.4497 | 0.5507 | 0.4665 |
| Decision Tree          | 0.8526   | 0.8894 | 0.7777    | 0.5376 | 0.6358 | 0.5619 |
| kNN                    | 0.8297   | 0.8615 | 0.6668    | 0.5767 | 0.6185 | 0.5119 |
| Naive Bayes            | 0.7944   | 0.8277 | 0.6443    | 0.3149 | 0.4230 | 0.3454 |
| Random Forest (Ensemble)| 0.8630  | 0.9171 | 0.8036    | 0.5657 | 0.6640 | 0.5953 |

### Observations on model performance

| ML Model Name          | Observation about model performance |
|------------------------|-------------------------------------|
| Logistic Regression    | Solid baseline. Good precision but relatively low recall. Interpretable linear model that benefits from scaling. |
| Decision Tree          | Strong improvement over logistic regression. Captures non-linear interactions well with limited depth (max_depth=10). Good balance of precision and recall. |
| kNN                    | Competitive accuracy and the highest recall among non-ensemble models. Sensitive to feature scaling and the choice of k=7. |
| Naive Bayes            | Weakest overall performance. Strong independence assumption does not hold well on this demographic data, leading to low recall. |
| Random Forest (Ensemble)| Clear overall winner. Highest Accuracy, AUC, F1 and MCC. Ensemble of trees reduces variance and handles mixed feature types effectively. |

**Overall Winner for this dataset?**  
**Random Forest** – it consistently outperforms all other models across almost every metric (especially AUC 0.9171 and MCC 0.5953).

## How to run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit App Features (as required)
- Dataset upload option (CSV) for test data
- Model selection dropdown
- Display of all six evaluation metrics
- Confusion matrix + classification report
