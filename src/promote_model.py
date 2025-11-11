# src/promote_model.py

import mlflow
import os
import argparse

def main():
    # --- 1. Set up MLflow Client ---
    
    # Get the tracking URI from the environment variable
    # We set this in the terminal: $env:MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if tracking_uri is None:
        print("MLFLOW_TRACKING_URI env var not set. Defaulting to 'sqlite:///../mlflow.db'")
        # Build a robust path to the db, assuming script is run from src/
        script_dir = os.path.dirname(os.path.abspath(__file__)) 
        db_path = os.path.join(script_dir, '../mlflow.db')
        tracking_uri = f"sqlite:///{db_path}"
        
    mlflow.set_tracking_uri(tracking_uri)
    print(f"Tracking URI set to: {tracking_uri}")

    client = mlflow.MlflowClient()
    
    # --- 2. Define Model ---
    model_name = "churn_logistic_regression"
    
    # --- 3. Find the Latest "Version" in "None" ---
    print(f"Checking for latest version of '{model_name}' in stage 'None'...")
    
    try:
        latest_versions = client.get_latest_versions(model_name, stages=["None"])
        
        if not latest_versions:
            print("No models found in stage 'None'. Exiting.")
            return

        # Get the first model found (should be the latest)
        model_version = latest_versions[0]
        print(f"Found Version: {model_version.version}, Run ID: {model_version.run_id}")

        # --- 4. Promote the Model to "Staging" ---
        print(f"Promoting Version {model_version.version} to 'Staging'...")
        
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Staging",
            archive_existing_versions=True # Archive any old "Staging" models
        )
        
        print("Promotion successful.")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        # This can happen if the model 'churn_logistic_regression' doesn't exist yet
        print(f"Ensure the model '{model_name}' exists and has at least one version.")

if __name__ == "__main__":
    main()