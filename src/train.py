# src/train.py

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from dotenv import load_dotenv
import os
import argparse # <--- NEW: Import argparse

# --- 1. Load Environment ---
load_dotenv()

# --- 2. Load and Preprocess Data ---
def get_data():
    script_dir = os.path.dirname(os.path.abspath(__file__)) 
    data_file_path = os.path.join(script_dir, '../data/customer_churn.csv')
    print(f"Loading data from: {data_file_path}")
    
    df = pd.read_csv(data_file_path) 
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(subset=['TotalCharges'], inplace=True)
    df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)
    features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    target = 'Churn'
    X = df[features]
    y = df[target]
    return train_test_split(X, y, test_size=0.2, random_state=42)

# --- 3. Main Training Function ---
def main():
    # <--- NEW: Add argument parsing
    parser = argparse.ArgumentParser()
    parser.add_argument("--C", type=float, default=1.0, help="Logistic Regression regularization parameter")
    args = parser.parse_args()
    
    X_train, X_test, y_train, y_test = get_data()

    # <--- UPDATED: Use the parameter from argparse
    C_param = args.C 
    solver = 'liblinear'
    model_name = "churn_logistic_regression"
    
    print("Starting run...")
    print(f"Using C={C_param}") # <--- NEW: Log the parameter value

    # --- 4. Log Parameters ---
    print("Logging parameters...")
    mlflow.log_param("C", C_param) # <--- UPDATED
    mlflow.log_param("solver", solver)
    
    # --- 5. Create and Train Model ---
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(C=C_param, solver=solver, random_state=42)) # <--- UPDATED
    ])
    
    print("Training model...")
    pipeline.fit(X_train, y_train)

    # --- 6. Log Metrics ---
    print("Evaluating and logging metrics...")
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("auc", auc)

    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  F1 Score: {f1:.4f}")
    print(f"  AUC: {auc:.4f}")

    # --- 7. Log and Register the Model ---
    print("Logging model...")
    mlflow.sklearn.log_model(pipeline, "model") 
    
    if auc > 0.79:
        print("Model meets threshold. Registering...")
        run_id = mlflow.active_run().info.run_id
        model_uri = f"runs:/{run_id}/model"
        
        mlflow.register_model(
            model_uri=model_uri,
            name=model_name
        )
        print(f"Model registered as '{model_name}'")
    else:
        print(f"Model AUC ({auc:.4f}) did not meet threshold (0.80). Not registering.")

    print("Run complete.")

if __name__ == "__main__":
    main()