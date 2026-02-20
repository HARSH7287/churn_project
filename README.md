# Telco Customer Churn Prediction

## Project Overview
This project predicts customer churn for a telecom company using the **Telco Customer Churn dataset** from Kaggle.  
It is an **end-to-end pipeline** covering data cleaning, model training, hyperparameter tuning, threshold tuning for recall, and deployment via **FastAPI**.

---

## Dataset
- Source: [Kaggle: Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Size: 7043 rows, 21 columns
- Target: `Churn` (Yes/No)
- Key preprocessing:
  - Converted `TotalCharges` to numeric, handled missing values
  - Dropped `customerID` for training
  - Converted categorical variables to one-hot encoding
  - Scaled numerical features

---

## Machine Learning Pipeline
1. **Data preprocessing**
   - Handle missing values
   - One-hot encode categorical features (`handle_unknown='ignore'`)
   - Standard scaling for numerical features
2. **Models**
   - Logistic Regression (primary model)
   - Random Forest, XGBoost (comparison)
3. **Evaluation**
   - Train-test split with stratification
   - Cross-validation (StratifiedKFold)
   - Metrics: Precision, Recall, F1-score, ROC-AUC
4. **Threshold Tuning**
   - Default threshold = 0.5
   - Tuned threshold (~0.3) to maximize **recall** for churners
   - Ensures business impact (catch more potential churners)

---

## Deployment (FastAPI)
- Single customer prediction
- Batch CSV prediction (upload CSV → download predictions)
- Outputs:
  - `churn_probability` (float)
  - `churn_prediction` (0 = stay, 1 = churn)

**Example Single Customer Input (JSON):**
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 2,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 75.35,
  "TotalCharges": 150.5
}



Example Output:

{
  "churn_probability": 0.9931,
  "churn_prediction": 1
}
How to Run

Clone the repository:

git clone https://github.com/YOUR_USERNAME/telco-churn-prediction.git
cd telco-churn-prediction

Install dependencies:

pip install -r requirements.txt

Run FastAPI:

uvicorn app:app --reload

Open Swagger UI in browser: http://127.0.0.1:8000/docs

Test single or batch prediction endpoints.