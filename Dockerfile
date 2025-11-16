# 1. Start from an official, lightweight Python image
FROM python:3.10-slim

# 2. --- HUGGING FACE SETUP (NEW) ---
# Set up a new user named "user" with user ID 1000
RUN useradd -m -u 1000 user

# Switch to the "user" user
USER user

# Set home to the user's home directory
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# Set the working directory to the user's home directory
WORKDIR $HOME/app
# -----------------------------------

# 3. Copy requirements
# We use --chown=user to make sure the new user owns the files
COPY --chown=user requirements.txt .

# 4. Create venv and install requirements
RUN python -m venv $HOME/app/venv
RUN $HOME/app/venv/bin/pip install --no-cache-dir -r requirements.txt

# 5. Copy all your project files into the container
COPY --chown=user . .

# 6. --- Build the model inside the container ---
ENV MLFLOW_TRACKING_URI=sqlite:///mlflow.db
RUN ["/bin/bash", "-c", "source $HOME/app/venv/bin/activate && mlflow run . --env-manager=local --experiment-name 'Container-Build' -P C=0.5"]
RUN ["/bin/bash", "-c", "source $HOME/app/venv/bin/activate && python src/promote_model.py"]
# --- End of new steps ---

# 7. Tell Docker you want to open port 8000
EXPOSE 8000

# 8. The command to run your API when the container starts
CMD ["/home/user/app/venv/bin/uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]