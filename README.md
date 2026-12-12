# Telecom Customer Churn Prediction

An end-to-end machine learning, SQL analytics, and interactive web application project predicting telecom customer churn and identifying high-risk retention segments.

- **Live Streamlit App:** [https://customer-churn-prediction-shifa.streamlit.app/](https://customer-churn-prediction-shifa.streamlit.app/)
- **GitHub Repository:** [https://github.com/shifa-husain/Customer_Churn_Prediction](https://github.com/shifa-husain/Customer_Churn_Prediction)

---

## Dataset Overview

- **Source:** IBM Telco Customer Churn dataset (`data/raw/customer_churn.csv`)
- **Size:** `7,043` customer records and `21` original columns (`22` after adding `Churn_Flag`)
- **Overall Churn Rate:** `26.54%` (`1,869` churned customers)
- **Data Cleaning (`01_Data_Inspection.ipynb`, `src/data_cleaning.py`):**
  - Converted `TotalCharges` to numeric and handled the `11` rows with `tenure = 0` by filling `0`
  - Checked for duplicate records (`0` duplicates found)
  - Added binary target `Churn_Flag` (`1` for `Yes`, `0` for `No`) and saved `data/processed/cleaned_customer_churn.csv`

---

## Key EDA & SQL Insights (`sql/run_queries.py`, `sql/churn.db`)

- **Contract Type:** Month-to-month contracts have the highest churn rate at **`42.71%`** (`1,655` / `3,875` customers, avg monthly charge `66.40`), compared to **`11.27%`** for one-year contracts and **`2.83%`** for two-year contracts.
- **Tenure Cohorts:** New customers in the **`0-12m`** tenure window churn at **`47.44%`** (`1,037` / `2,186` customers), dropping to **`28.71%`** (`13-24m`), **`20.39%`** (`25-48m`), and **`9.51%`** (`49m+`).
- **High-Risk Revenue Segment:** Month-to-month + Fiber optic customers without `TechSupport` (`TechSupport = 'No'`) show a **`57.52%`** churn rate (`1,033` / `1,796` customers), representing **`88,165.75`** in lost monthly charges.

---

## Feature Engineering & Model Performance (`02_Feature_Engineering.ipynb`, `03_Model_Training.ipynb`)

- Engineered `TenureGroup` buckets (`0-12m`, `13-24m`, `25-48m`, `49m+`), applied a stratified 80/20 train-test split (`5,634` train / `1,409` test, `33` processed features) saved to `data/processed/churn_splits.joblib`, and persisted `models/preprocessor.joblib`.
- Evaluated **Logistic Regression**, **Decision Tree**, and **Random Forest** on the held-out test set:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.8027** | **0.6690** | 0.5080 | 0.5775 | **0.8449** |
| Logistic Regression | 0.7991 | 0.6532 | **0.5187** | **0.5782** | 0.8424 |
| Decision Tree | 0.7999 | 0.6655 | 0.4947 | 0.5675 | 0.8268 |

- Saved the winning model to `models/best_churn_model.joblib`.
- Top Random Forest drivers include `tenure`, `TotalCharges`, `InternetService_Fiber optic`, `MonthlyCharges`, `PaymentMethod_Electronic check`, and contract/tenure cohort indicators.

---

## Project Structure

```text
Customer_Churn_Prediction/
├── app/
│   └── streamlit_app.py             # Interactive churn prediction web app
├── dashboard/                       # Power BI dashboard files
├── data/
│   ├── raw/
│   │   └── customer_churn.csv
│   └── processed/
│       ├── cleaned_customer_churn.csv
│       └── churn_splits.joblib
├── models/
│   ├── best_churn_model.joblib
│   └── preprocessor.joblib
├── notebooks/
│   ├── 01_Data_Inspection.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Training.ipynb
├── reports/                         # Evaluation outputs and figures
├── sql/
│   ├── churn.db
│   └── run_queries.py
├── src/
│   ├── data_cleaning.py
│   ├── eda.py
│   └── train_model.py
├── .gitignore
├── README.md
└── requirements.txt