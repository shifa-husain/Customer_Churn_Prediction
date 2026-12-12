from pathlib import Path
import sqlite3
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_customer_churn.csv")

sql_dir = Path("sql")
sql_dir.mkdir(exist_ok=True)
db_path = sql_dir / "churn.db"

# Store into SQLite table 'customers'
with sqlite3.connect(db_path) as conn:
    df.to_sql("customers", conn, if_exists="replace", index=False)

    queries = {
        "Overall Churn": """
            SELECT
                COUNT(*) AS total_customers,
                SUM(Churn_Flag) AS churned_customers,
                ROUND(100.0 * AVG(Churn_Flag), 2) AS churn_rate_pct
            FROM customers;
        """,
        "Churn by Contract": """
            SELECT
                Contract,
                COUNT(*) AS customers,
                SUM(Churn_Flag) AS churned,
                ROUND(100.0 * AVG(Churn_Flag), 2) AS churn_rate_pct,
                ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges
            FROM customers
            GROUP BY Contract
            ORDER BY churn_rate_pct DESC;
        """,
        "Churn by Tenure Cohort": """
            SELECT
                CASE
                    WHEN tenure <= 12 THEN '0-12m'
                    WHEN tenure <= 24 THEN '13-24m'
                    WHEN tenure <= 48 THEN '25-48m'
                    ELSE '49m+'
                END AS tenure_cohort,
                COUNT(*) AS customers,
                SUM(Churn_Flag) AS churned,
                ROUND(100.0 * AVG(Churn_Flag), 2) AS churn_rate_pct
            FROM customers
            GROUP BY tenure_cohort
            ORDER BY churn_rate_pct DESC;
        """,
        "Month-to-Month Fiber Without TechSupport": """
            SELECT
                TechSupport,
                COUNT(*) AS customers,
                SUM(Churn_Flag) AS churned,
                ROUND(100.0 * AVG(Churn_Flag), 2) AS churn_rate_pct,
                ROUND(SUM(CASE WHEN Churn_Flag = 1 THEN MonthlyCharges ELSE 0 END), 2) AS lost_monthly_revenue
            FROM customers
            WHERE Contract = 'Month-to-month'
              AND InternetService = 'Fiber optic'
            GROUP BY TechSupport
            ORDER BY churn_rate_pct DESC;
        """,
    }

    for title, sql in queries.items():
        print(f"\n--- {title} ---")
        print(pd.read_sql_query(sql, conn).to_string(index=False))