import pandas as pd

# Load your CSV
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Keep CustomerID separate
customer_ids = df['customerID']

# Ensure TotalCharges is numeric and missing values replaced
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(0)

# Optional: ensure all categorical columns are strings
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
for col in categorical_cols:
    df[col] = df[col].astype(str)

# Save cleaned CSV for FastAPI
df.to_csv("telco_cleaned.csv", index=False)