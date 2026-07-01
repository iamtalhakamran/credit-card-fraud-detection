# Credit Card Fraud Detection — End-to-End ML Project

## Problem Statement
Detect fraudulent credit card transactions from anonymized transaction data,
addressing severe class imbalance (~0.17% fraud rate).

## Dataset
Kaggle: Credit Card Fraud Detection (MLG-ULB)
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Models
- v1: Logistic Regression baseline
- v2: MLP Classifier + SMOTE oversampling

## Project Structure
See repo tree.

## How to Run

### 1. Setup
\`\`\`bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
\`\`\`

### 2. Train models
Run notebooks in order: 01 → 02 → 03 → 04

### 3. View MLflow UI
\`\`\`bash
mlflow ui
\`\`\`

### 4. Run API locally
\`\`\`bash
uvicorn deployment.app:app --reload
\`\`\`

### 5. Docker
\`\`\`bash
docker build -t fraud-detection:v1 .
docker run -p 8000:8000 fraud-detection:v1
\`\`\`

### 6. Kubernetes (Minikube)
\`\`\`bash
minikube start
eval $(minikube docker-env)
docker build -t fraud-detection:v1 .
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml
\`\`\`

## Results
See notebooks/04_model_comparison.ipynb for full metric comparison.