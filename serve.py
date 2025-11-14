# serve.py

import uvicorn
import pandas as pd
import mlflow
import os
from fastapi import FastAPI
from schemas import ChurnInput
from contextlib import asynccontextmanager # <--- Import this

# --- 1. Define Model Cache ---
model_cache = {
    "model": None,
    "model_name": "churn_logistic_regression",
    "model_stage": "Staging"
}

# --- 2. NEW: Use the modern 'lifespan' event handler ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # This code runs when the server starts up
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    print(f"Tracking URI set to: {mlflow.get_tracking_uri()}")
    
    print(f"Loading model '{model_cache['model_name']}' from stage '{model_cache['model_stage']}'...")
    try:
        model_uri = f"models:/{model_cache['model_name']}/{model_cache['model_stage']}"
        model_cache["model"] = mlflow.pyfunc.load_model(model_uri)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"FATAL: Model could not be loaded. Error: {e}")
    
    yield
    
    # This code runs when the server shuts down
    print("Server shutting down.")
    model_cache["model"] = None

# --- 3. Initialize the FastAPI app ---
app = FastAPI(
    title="Customer Churn Prediction API",
    description="An API to predict customer churn using an MLflow model.",
    version="1.0",
    lifespan=lifespan  # <--- Use the lifespan handler
)

# --- 4. Create Endpoints ---
@app.get("/")
def read_root(): return {"message": "Welcome!"}

@app.get("/health")
def health_check():
    return {"status": "ok" if model_cache["model"] else "error", "model_loaded": model_cache["model"] is not None}

@app.post("/predict")
def predict_churn(data: ChurnInput):
    if not model_cache["model"]: return {"error": "Model not loaded"}
    input_df = pd.DataFrame([data.model_dump()])
    try:
        pred = int(model_cache["model"].predict(input_df)[0])
        status = "Churn" if pred == 1 else "No Churn"
        return {"prediction": pred, "status": status, "input_data": data.model_dump()}
    except Exception as e:
        return {"error": f"Prediction failed: {e}"}

# --- 5. Main function to run the server ---
# THIS IS THE PART THAT WAS MISSING
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)