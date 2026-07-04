# Telco Customer Churn — Prediction & Segmentation

End-to-end ML project on the **IBM Telco Customer Churn** dataset: exploratory analysis, churn prediction with Random Forest, and customer segmentation using K-Means clustering.

## 📊 Project Overview

| Stage | What's done |
|---|---|
| **EDA** | Distribution of tenure & monthly charges, churn vs. contract type, internet service, payment method, tech support; correlation heatmap, crosstabs |
| **Data Cleaning** | Fixed `Total Charges` dtype, handled 11 missing values (customers with 0 tenure), dropped non-predictive columns (IDs, location fields, leakage columns like `Churn Score`/`CLTV`), one-hot encoding |
| **Modeling** | Random Forest baseline → class-weight balancing for imbalance → hyperparameter tuning (grid over `n_estimators` × `max_depth`) → feature selection via importance ranking |
| **Evaluation** | Accuracy, precision/recall, confusion matrix, 5-fold cross-validation, ROC-AUC |
| **Segmentation** | K-Means clustering (elbow method → k=3) on tenure, charges & predicted churn probability → labeled customer segments |

## 🧩 Customer Segments Identified

- **Budget Loyal Customer**
- **High Risk New Customer**
- **Loyal Premium Customer**

## 📁 Dataset

`Telco_customer_churn.xlsx` — 7,043 customers, IBM sample telecom churn dataset.

## 🛠️ Tech Stack

- Python 3
- pandas, numpy
- matplotlib, seaborn
- scikit-learn (RandomForestClassifier, KMeans, StandardScaler, train_test_split, cross_val_score)
- imbalanced-learn

## 📂 Project Structure

```
.
├── README.md
├── Telco_customer_churn.xlsx
└── churn_analysis.ipynb
```

## ▶️ How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
jupyter notebook churn_analysis.ipynb
```

## 📈 Key Results

- Baseline Random Forest: **~79% accuracy**
- Tuned model (balanced class weights, `n_estimators=300`, `max_depth=10`): improved recall on churned customers
- Cross-validated accuracy and recall reported via 5-fold CV
- ROC-AUC score computed for final model



