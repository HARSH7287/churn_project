from fastapi import FastAPI, UploadFile, File
import pandas as pd
import joblib
from fastapi.responses import FileResponse
import tempfile
import os

app = FastAPI()

# Load model and threshold
model = joblib.load("churn_model.pkl")
threshold = joblib.load("churn_threshold.pkl")

@app.post("/predict_csv")
async def predict_csv(file: UploadFile = File(...)):
    # Read uploaded CSV
    df = pd.read_csv(file.file)
    
    # Save customer IDs if present
    if 'customerID' in df.columns:
        ids = df['customerID']
    else:
        ids = pd.Series(range(len(df)))
    
    # Predict probabilities
    probs = model.predict_proba(df)[:, 1]
    preds = (probs >= threshold).astype(int)
    
    df["churn_probability"] = probs
    df["churn_prediction"] = preds
    df["customerID"] = ids  # ensure IDs
    
    # Use temporary file
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    df.to_csv(tmp_file.name, index=False)
    tmp_file.close()  # close so FastAPI can read it
    
    return FileResponse(tmp_file.name, media_type='text/csv', filename="churn_predictions.csv")