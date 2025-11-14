# src/test_staging_model.py

import mlflow
import os
import pandas as pd

def run_test():
    # --- 1. Set up MLflow Client ---
    # This will read the $MLFLOW_TRACKING_URI set in the GitHub Action
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(tracking_uri)
    print(f"Tracking URI set to: {tracking_uri}")

    model_name = "churn_logistic_regression"
    stage = "Staging"
    
    print(f"Loading model '{model_name}' from stage '{stage}'...")

    try:
        # --- 2. Load the "Staging" model ---
        model_uri = f"models:/{model_name}/{stage}"
        model = mlflow.pyfunc.load_model(model_uri)
        
        print("Model loaded successfully.")
        
        # --- 3. Create sample data for prediction ---
        # These are the features our model expects:
        # ['tenure', 'MonthlyCharges', 'TotalCharges']
        sample_data = {
            'tenure': [10, 5],
            'MonthlyCharges': [100.0, 75.5],
            'TotalCharges': [1000.0, 375.5]
        }
        df = pd.DataFrame(sample_data)

        # --- 4. Run prediction ---
        print(f"Running prediction on sample data:\n{df}")
        predictions = model.predict(df)
        
        print(f"Predictions: {predictions}")
        
        # --- 5. Pass/Fail Check ---
        if predictions is not None and len(predictions) == 2:
            print("Test PASSED: Model returned predictions.")
            # In a real test, you'd check the prediction values
        else:
            print("Test FAILED: Model did not return expected predictions.")
            raise Exception("Staging model test failed.")

    except Exception as e:
        print(f"Test FAILED with error: {e}")
        raise

if __name__ == "__main__":
    run_test()