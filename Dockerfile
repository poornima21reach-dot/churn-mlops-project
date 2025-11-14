# 1. Start from an official, lightweight Python image
FROM python:3.10-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy only the requirements file first
COPY requirements.txt .

# 4. Create venv and install requirements
RUN python -m venv /app/venv
RUN /app/venv/bin/pip install --no-cache-dir -r requirements.txt

# 5. Copy all your project files into the container
COPY . .

# 6. --- Build the model inside the container (ACTIVATING VENV) ---
# We must use "bash -c" to allow the "source" command
ENV MLFLOW_TRACKING_URI=sqlite:///mlflow.db
RUN ["/bin/bash", "-c", "source /app/venv/bin/activate && mlflow run . --env-manager=local --experiment-name 'Container-Build' -P C=0.5"]
RUN ["/bin/bash", "-c", "source /app/venv/bin/activate && python src/promote_model.py"]
# --- End of new steps ---

# 7. Tell Docker you want to open port 8000
EXPOSE 8000

# 8. The command to run your API when the container starts
CMD ["/app/venv/bin/uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]